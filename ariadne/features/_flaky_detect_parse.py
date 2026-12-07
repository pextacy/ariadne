"""Parsing and analysis helpers for ``ariadne flaky`` (see ``ariadne.features.flaky_detect``).

* :func:`parse_test_outcomes` reads the ``short test summary info`` section that ``pytest -rA``
  prints and returns ``{node_id: outcome}``.
* :func:`parse_durations` reads the ``slowest durations`` section (``--durations=0``) and sums the
  setup/call/teardown phases per node id.
* :func:`analyse` compares several runs and builds the flakiness report.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

# A node id seen twice in one run (e.g. PASSED then ERROR at teardown) keeps the worst outcome.
OUTCOME_RANK = {"passed": 0, "xfailed": 1, "xpassed": 2, "failed": 3, "error": 4}
_SHORT_SUMMARY_RE = re.compile(r"^=+ short test summary info =+$")
_DURATIONS_RE = re.compile(r"^=+ slowest(?: \d+)? durations =+$")
_OUTCOME_LINE_RE = re.compile(r"^(PASSED|FAILED|ERROR|XFAIL|XPASS) (.+?)(?: - .*)?$")
_DURATION_LINE_RE = re.compile(r"^([\d.]+)s (setup|call|teardown)\s+(.+)$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_WORD_TO_OUTCOME = {"PASSED": "passed", "FAILED": "failed", "ERROR": "error", "XFAIL": "xfailed",
                    "XPASS": "xpassed"}
MISSING = "missing"


def _lines(text: str) -> list[str]:
    return [ln.rstrip() for ln in _ANSI_RE.sub("", text).splitlines()]


def _section(lines: list[str], header: re.Pattern[str]) -> list[str]:
    """Lines after the last ``header`` rule up to the next ``=`` rule (or the end)."""
    start = max((i for i, ln in enumerate(lines) if header.match(ln.strip())), default=None)
    if start is None:
        return []
    out: list[str] = []
    for ln in lines[start + 1:]:
        if ln.startswith("="):
            break
        out.append(ln)
    return out


def parse_test_outcomes(text: str) -> dict[str, str]:
    """Per-test outcomes from pytest ``-rA`` output (skips have no node id and are not listed)."""
    outcomes: dict[str, str] = {}
    for ln in _section(_lines(text), _SHORT_SUMMARY_RE):
        m = _OUTCOME_LINE_RE.match(ln.strip())
        if not m:
            continue
        node, outcome = m.group(2).strip(), _WORD_TO_OUTCOME[m.group(1)]
        if OUTCOME_RANK[outcome] >= OUTCOME_RANK.get(outcomes.get(node, "passed"), 0):
            outcomes[node] = outcome
    return outcomes


def parse_durations(text: str) -> dict[str, float]:
    """Seconds per node id (setup + call + teardown) from pytest's ``slowest durations`` section."""
    durations: dict[str, float] = {}
    for ln in _section(_lines(text), _DURATIONS_RE):
        m = _DURATION_LINE_RE.match(ln.strip())
        if m:
            node = m.group(3).strip()
            durations[node] = round(durations.get(node, 0.0) + float(m.group(1)), 4)
    return durations


def stats(values: list[float]) -> dict[str, float]:
    """mean / population stdev / min / max / coefficient of variation of ``values`` (non-empty)."""
    n = len(values)
    mean = sum(values) / n
    stdev = math.sqrt(sum((v - mean) ** 2 for v in values) / n)
    return {"mean": round(mean, 4), "stdev": round(stdev, 4), "min": round(min(values), 4),
            "max": round(max(values), 4), "cv": round(stdev / mean, 4) if mean > 0 else 0.0}


def _per_test(usable: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Outcome sequence and durations of every node id seen in any usable run."""
    nodes = sorted({n for r in usable for n in r["outcomes"]})
    table: dict[str, dict[str, Any]] = {}
    for node in nodes:
        seq = [r["outcomes"].get(node, MISSING) for r in usable]
        durs = [r["durations"][node] for r in usable if node in r["durations"]]
        table[node] = {"outcomes": seq, "durations": durs}
    return table


def _flaky_tests(table: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for node, row in table.items():
        counts = Counter(row["outcomes"])
        if len(counts) > 1:
            out.append({"test": node, "outcomes": row["outcomes"], "counts": dict(counts),
                        "pass_rate": round(counts.get("passed", 0) / len(row["outcomes"]), 4)})
    return sorted(out, key=lambda t: (t["pass_rate"], t["test"]))


def _duration_outliers(table: dict[str, dict[str, Any]], n_runs: int, cv_threshold: float,
                       min_duration_s: float) -> list[dict[str, Any]]:
    """Tests timed in every run whose duration varies by at least ``cv_threshold`` (and is not noise)."""
    out = []
    for node, row in table.items():
        durs = row["durations"]
        if len(durs) < max(2, n_runs) or max(durs) < min_duration_s:
            continue
        s = stats(durs)
        if s["cv"] >= cv_threshold:
            out.append({"test": node, "durations_s": durs, **s})
    return sorted(out, key=lambda t: (-t["cv"], t["test"]))


def _suite(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in runs if not r["error"]]
    return {
        "passed": [r["passed"] for r in runs],
        "returncodes": [r["returncode"] for r in runs],
        "pass_fail_varies": len({r["passed"] for r in ok}) > 1,
        "returncode_varies": len({r["returncode"] for r in ok}) > 1,
        "counts_vary": len({(r["n_passed"], r["n_failed"], r["n_errors"], r["n_skipped"]) for r in ok}) > 1,
        "duration_s": stats([r["duration_s"] for r in ok]) if ok else None,
    }


def _verdict(runs: list[dict[str, Any]], suite: dict[str, Any], flaky: list[dict[str, Any]],
             min_runs: int) -> tuple[str, list[str]]:
    reasons: list[str] = []
    ok = [r for r in runs if not r["error"]]
    if len(ok) < min_runs:
        errors = sorted({r["error"] for r in runs if r["error"]})
        reasons.append(f"only {len(ok)} of {len(runs)} runs completed (need {min_runs})")
        reasons.extend(errors)
        return "inconclusive", reasons
    if flaky:
        reasons.append(f"{len(flaky)} test(s) changed outcome between runs")
    if suite["pass_fail_varies"]:
        reasons.append("the suite passed in some runs and failed in others")
    elif suite["counts_vary"]:
        reasons.append("pass/fail/error/skip counts differ between runs")
    if reasons:
        return "flaky", reasons
    if not any(r["tests_ran"] for r in ok):
        return "inconclusive", ["no tests ran"]
    reasons.append(f"{len(ok)} runs agree on every outcome")
    return "stable", reasons


def analyse(runs: list[dict[str, Any]], *, cv_threshold: float, min_duration_s: float,
            min_runs: int = 2) -> dict[str, Any]:
    """Flakiness report over ``runs`` (each from ``flaky_detect.run_once``)."""
    usable = [r for r in runs if not r["error"] and r["outcomes"]]
    table = _per_test(usable)
    flaky = _flaky_tests(table)
    suite = _suite(runs)
    verdict, reasons = _verdict(runs, suite, flaky, min_runs)
    always_failing = sorted(n for n, row in table.items()
                            if all(o in ("failed", "error") for o in row["outcomes"]))
    return {
        "verdict": verdict,
        "reasons": reasons,
        "per_test_outcomes": bool(usable),
        "n_tests": len(table),
        "n_flaky": len(flaky),
        "flaky_tests": flaky,
        "consistently_failing": always_failing,
        "duration_outliers": _duration_outliers(table, len(usable), cv_threshold, min_duration_s),
        "suite": suite,
    }
