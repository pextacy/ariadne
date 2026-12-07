"""Test-suite timing report from JUnit XML and/or pytest ``--durations`` output, with a baseline diff.

Usage::

    ariadne test-durations junit.xml                                   # JSON on stdout
    ariadne test-durations shard1.xml shard2.xml --format text --top 15
    ariadne test-durations pytest-output.txt --format md --out /tmp/durations.md
    ariadne test-durations junit.xml --baseline old-junit.xml --fail-on-regression
    ariadne test-durations new.xml --baseline old.xml --regress-ratio 0.5 --min-delta 0.2

Inputs are detected by content: XML (``<testsuites>``/``<testsuite>`` roots; pytest, unittest-xml,
Maven/Gradle style) or text with pytest's ``slowest durations`` section (``--durations=N``, the
setup/call/teardown phases are summed per test) and, when present, the ``short test summary info``
of ``-rA``/``-rfE`` for outcomes. Several files are merged; a test seen twice keeps its longest time
and worst outcome (so a JUnit file plus the text log of the same run do not double count).

Reported:

* **totals**       tests, summed time, outcomes (passed/failed/error/skipped/xfailed/xpassed), the
                   suite wall time JUnit records, and how many tests take at least ``--slow`` seconds;
* **percentiles**  p50/p75/p90/p95/p99/max of per-test time (nearest rank);
* **slowest**      the ``--top`` slowest tests, classes and files (sum, count, mean, share of total);
* **failures**     failed/errored tests with their (redacted, shortened) message;
* **comparison**   with ``--baseline FILE...``: total delta, regressions (slower by at least
                   ``--regress-ratio`` *and* ``--min-delta`` seconds), improvements, new and removed tests,
                   newly failing and fixed tests. ``--fail-on-regression`` exits 1 when there is a
                   regression or a newly failing test.

Exit codes: 0 ok; 1 with ``--fail-on-regression`` as above; 2 bad input. Config
(``features.test-durations``): ``top``, ``slow_s``, ``regress_ratio``, ``min_delta_s``, ``message_chars``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "test-durations",
    "summary": "timing report from JUnit XML and/or pytest --durations output: slowest tests/classes/files, "
               "totals, percentiles, failures; --baseline diff with regressions (json|text|md)",
    "commands": ["test-durations"],
}

DEFAULTS: dict[str, Any] = {"top": 10, "slow_s": 1.0, "regress_ratio": 0.25, "min_delta_s": 0.1,
                            "message_chars": 200}
FORMATS: tuple[str, ...] = ("json", "text", "md")
OUTCOME_RANK = {"passed": 0, "skipped": 1, "xfailed": 2, "xpassed": 3, "failed": 4, "error": 5}
OUTCOMES = tuple(OUTCOME_RANK)
PERCENTILES = (50, 75, 90, 95, 99)
_PY_NODE_RE = re.compile(r"^(?P<file>[^:]+\.py)(?:::(?P<rest>.+))?$")


@dataclass
class TestTime:
    id: str
    file: str | None
    cls: str | None
    name: str
    time: float
    outcome: str = "passed"
    message: str = ""
    source: str = ""


def _float(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) and f >= 0 else 0.0


def _split_classname(classname: str, file_attr: str | None) -> tuple[str | None, str | None]:
    """(file, class) from a JUnit ``classname`` like ``pkg.tests.test_api.TestX`` (pytest style)."""
    if not classname:
        return file_attr, None
    parts = classname.split(".")
    cls_parts: list[str] = []
    while len(parts) > 1 and parts[-1][:1].isupper():
        cls_parts.insert(0, parts.pop())
    file = file_attr or ("/".join(parts) + ".py" if parts and parts != [""] else None)
    if not cls_parts and file_attr is None and len(parts) == 1 and parts[0][:1].isupper():
        return None, parts[0]
    return file, ".".join(cls_parts) or None


def _outcome(case: ET.Element, msg_chars: int) -> tuple[str, str]:
    for tag, outcome in (("error", "error"), ("failure", "failed"), ("skipped", "skipped")):
        el = case.find(tag)
        if el is not None:
            text = el.get("message") or (el.text or "").strip().splitlines()[0:1]
            text = text if isinstance(text, str) else (text[0] if text else "")
            typ = el.get("type") or ""
            if outcome == "skipped" and ("xfail" in typ or "xfail" in text.lower()):
                outcome = "xfailed"
            return outcome, _short(f"{typ}: {text}" if typ and text and typ not in text else (text or typ),
                                   msg_chars)
    return "passed", ""


def _short(text: str, limit: int) -> str:
    from ariadne.guard.policy import redact

    s = " ".join(redact(str(text)).split())
    return s if len(s) <= limit else s[: limit - 3] + "..."


def parse_junit(text: str, source: str, msg_chars: int = 200) -> tuple[list[TestTime], dict[str, Any]]:
    """Test cases and suite metadata (wall time, counts) of one JUnit XML document."""
    if "<!ENTITY" in text:
        raise ValueError(f"{source}: entity declarations are not allowed in a JUnit report")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise ValueError(f"{source}: not valid XML: {e}") from e
    if root.tag not in ("testsuites", "testsuite"):
        raise ValueError(f"{source}: root element is <{root.tag}>, expected <testsuites> or <testsuite>")
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    wall = _float(root.get("time")) if root.tag == "testsuites" and root.get("time") else sum(
        _float(s.get("time")) for s in suites if not s.findall("testsuite"))
    out: list[TestTime] = []
    for case in root.iter("testcase"):
        name = case.get("name") or "?"
        file, cls = _split_classname(case.get("classname") or "", case.get("file"))
        outcome, message = _outcome(case, msg_chars)
        prefix = "::".join(p for p in (file, cls.replace(".", "::") if cls else None) if p) or (case.get("classname") or "")
        tid = f"{prefix}::{name}" if prefix else name
        out.append(TestTime(tid, file, cls, name, _float(case.get("time")), outcome, message, source))
    return out, {"source": source, "kind": "junit", "suites": len(suites), "wall_time_s": round(wall, 4),
                 "cases": len(out)}


def split_node_id(node: str) -> tuple[str | None, str | None, str]:
    """(file, class, name) of a pytest node id ``path.py::Class::test[param]``."""
    m = _PY_NODE_RE.match(node)
    if not m:
        return None, None, node
    rest = (m.group("rest") or "").split("::")
    name = rest[-1] if rest and rest[-1] else m.group("file")
    cls = "::".join(rest[:-1]) or None
    return m.group("file"), cls.replace("::", ".") if cls else None, name


def parse_durations_text(text: str, source: str) -> tuple[list[TestTime], dict[str, Any]]:
    """Per-test time (setup+call+teardown) and outcomes from pytest console output."""
    from ariadne.features._flaky_detect_parse import (_DURATION_LINE_RE, _DURATIONS_RE, _lines, _section,
                                                      parse_test_outcomes)

    lines = _lines(text)
    section = _section(lines, _DURATIONS_RE)
    if not section and not any(_DURATIONS_RE.match(ln.strip()) for ln in lines):
        raise ValueError(f"{source}: neither JUnit XML nor pytest output with a 'slowest durations' section "
                         "(run pytest with --durations=0)")
    phases: dict[str, dict[str, float]] = defaultdict(dict)
    for ln in section:
        m = _DURATION_LINE_RE.match(ln.strip())
        if m:
            node = m.group(3).strip()
            phases[node][m.group(2)] = phases[node].get(m.group(2), 0.0) + float(m.group(1))
    outcomes = parse_test_outcomes(text)
    out: list[TestTime] = []
    for node in sorted(set(phases) | set(outcomes)):
        file, cls, name = split_node_id(node)
        out.append(TestTime(node, file, cls, name, round(sum(phases.get(node, {}).values()), 4),
                            outcomes.get(node, "passed"), "", source))
    summary = next((ln.strip("= ").strip() for ln in reversed(lines)
                    if ln.startswith("=") and re.search(r"\d+ (passed|failed|error)", ln)), "")
    wall = re.search(r" in ([\d.]+)s", summary)
    return out, {"source": source, "kind": "pytest-durations", "cases": len(out),
                 "wall_time_s": float(wall.group(1)) if wall else None, "summary_line": summary}


def load_reports(paths: list[Path], msg_chars: int) -> tuple[dict[str, TestTime], list[dict[str, Any]]]:
    """Merge the tests of several files (longest time and worst outcome win for duplicates)."""
    merged: dict[str, TestTime] = {}
    meta: list[dict[str, Any]] = []
    for path in paths:
        p = path.expanduser()
        if not p.is_file():
            raise ValueError(f"report not found: {p}")
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        label = _short(p.name, 120)
        tests, info = (parse_junit(text, label, msg_chars) if text.lstrip().startswith("<")
                       else parse_durations_text(text, label))
        meta.append(info)
        for t in tests:
            cur = merged.get(t.id)
            if cur is None:
                merged[t.id] = t
                continue
            cur.time = max(cur.time, t.time)
            if OUTCOME_RANK[t.outcome] > OUTCOME_RANK[cur.outcome]:
                cur.outcome, cur.message = t.outcome, t.message or cur.message
    return merged, meta


def percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile of an ascending list (0 for an empty one)."""
    if not sorted_values:
        return 0.0
    k = max(1, math.ceil(pct / 100 * len(sorted_values)))
    return sorted_values[min(k, len(sorted_values)) - 1]


def _group(tests: list[TestTime], key: str, total: float, top: int) -> list[dict[str, Any]]:
    groups: dict[str, list[TestTime]] = defaultdict(list)
    for t in tests:
        if key == "file":
            k = t.file or "(unknown file)"
        else:
            if not t.cls:
                continue
            k = f"{t.file}::{t.cls}" if t.file else t.cls
        groups[k].append(t)
    rows = [{key: k, "time_s": round(sum(t.time for t in v), 4), "tests": len(v),
             "mean_s": round(sum(t.time for t in v) / len(v), 4),
             "failed": sum(t.outcome in ("failed", "error") for t in v),
             "share_pct": round(100 * sum(t.time for t in v) / total, 2) if total else 0.0}
            for k, v in groups.items()]
    return sorted(rows, key=lambda r: (-r["time_s"], r[key]))[:top]


def analyse(tests: dict[str, TestTime], opts: dict[str, Any]) -> dict[str, Any]:
    items = sorted(tests.values(), key=lambda t: (-t.time, t.id))
    total = sum(t.time for t in items)
    times = sorted(t.time for t in items)
    top = int(opts["top"])
    counts = {o: sum(t.outcome == o for t in items) for o in OUTCOMES}
    return {
        "totals": {"tests": len(items), "time_s": round(total, 4), **counts,
                   "slow_threshold_s": float(opts["slow_s"]),
                   "slow_tests": sum(t.time >= float(opts["slow_s"]) for t in items),
                   "mean_s": round(total / len(items), 4) if items else 0.0},
        "percentiles": {**{f"p{p}": round(percentile(times, p), 4) for p in PERCENTILES},
                        "max": round(times[-1], 4) if times else 0.0},
        "slowest_tests": [{"id": t.id, "time_s": round(t.time, 4), "outcome": t.outcome,
                           "share_pct": round(100 * t.time / total, 2) if total else 0.0} for t in items[:top]],
        "slowest_classes": _group(items, "class", total, top),
        "slowest_files": _group(items, "file", total, top),
        "failures": [{"id": t.id, "outcome": t.outcome, "message": t.message, "time_s": round(t.time, 4)}
                     for t in sorted(items, key=lambda t: t.id) if t.outcome in ("failed", "error")],
    }


def compare(current: dict[str, TestTime], baseline: dict[str, TestTime], opts: dict[str, Any]) -> dict[str, Any]:
    ratio, min_delta = float(opts["regress_ratio"]), float(opts["min_delta_s"])
    regressions, improvements = [], []
    for tid in sorted(set(current) & set(baseline)):
        new, old = current[tid].time, baseline[tid].time
        delta = new - old
        row = {"id": tid, "baseline_s": round(old, 4), "current_s": round(new, 4), "delta_s": round(delta, 4),
               "ratio": round(new / old, 3) if old > 0 else None}
        if delta >= min_delta and (old == 0 or delta >= ratio * old):
            regressions.append(row)
        elif -delta >= min_delta and (new == 0 or -delta >= ratio * old):
            improvements.append(row)
    bad = ("failed", "error")
    newly_failing = sorted(t for t in set(current) & set(baseline)
                           if current[t].outcome in bad and baseline[t].outcome not in bad)
    fixed = sorted(t for t in set(current) & set(baseline)
                   if baseline[t].outcome in bad and current[t].outcome not in bad)
    cur_total, base_total = sum(t.time for t in current.values()), sum(t.time for t in baseline.values())
    return {
        "baseline_tests": len(baseline), "baseline_time_s": round(base_total, 4),
        "current_time_s": round(cur_total, 4), "delta_s": round(cur_total - base_total, 4),
        "delta_pct": round(100 * (cur_total - base_total) / base_total, 2) if base_total else None,
        "thresholds": {"regress_ratio": ratio, "min_delta_s": min_delta},
        "regressions": sorted(regressions, key=lambda r: (-r["delta_s"], r["id"])),
        "improvements": sorted(improvements, key=lambda r: (r["delta_s"], r["id"])),
        "new_tests": sorted(set(current) - set(baseline)),
        "removed_tests": sorted(set(baseline) - set(current)),
        "newly_failing": newly_failing, "fixed": fixed,
    }


def _fmt(s: float) -> str:
    return f"{s:.3f}s"


def render_text(rep: dict[str, Any]) -> str:
    t, p = rep["totals"], rep["percentiles"]
    out = [f"{t['tests']} tests, {_fmt(t['time_s'])} total ({t['passed']} passed, {t['failed']} failed, "
           f"{t['error']} error, {t['skipped']} skipped); {t['slow_tests']} >= {t['slow_threshold_s']:g}s",
           "percentiles: " + "  ".join(f"{k}={_fmt(v)}" for k, v in p.items()), "", "slowest tests:"]
    out += [f"  {_fmt(r['time_s']):>10}  {r['share_pct']:5.1f}%  {r['id']}" for r in rep["slowest_tests"]]
    for title, key in (("slowest classes", "class"), ("slowest files", "file")):
        rows = rep[f"slowest_{key}es" if key == "class" else f"slowest_{key}s"]
        if rows:
            out += ["", f"{title}:"]
            out += [f"  {_fmt(r['time_s']):>10}  {r['tests']:4d} tests  {r[key]}" for r in rows]
    if rep["failures"]:
        out += ["", "failures:"] + [f"  {f['outcome'].upper():6} {f['id']}  {f['message']}" for f in rep["failures"]]
    c = rep.get("comparison")
    if c:
        pct = f" ({c['delta_pct']:+.1f}%)" if c["delta_pct"] is not None else ""
        out += ["", f"vs baseline: {_fmt(c['baseline_time_s'])} -> {_fmt(c['current_time_s'])} "
                    f"({c['delta_s']:+.3f}s{pct}); {len(c['regressions'])} regressions, "
                    f"{len(c['improvements'])} improvements, {len(c['new_tests'])} new, "
                    f"{len(c['removed_tests'])} removed, {len(c['newly_failing'])} newly failing"]
        out += [f"  REGRESSION {r['id']}: {_fmt(r['baseline_s'])} -> {_fmt(r['current_s'])} ({r['delta_s']:+.3f}s)"
                for r in c["regressions"]]
        out += [f"  NEWLY FAILING {tid}" for tid in c["newly_failing"]]
    return "\n".join(out) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    from ariadne.features._plan_ops_io import md_cell as _cell

    t, p = rep["totals"], rep["percentiles"]
    out = ["# Test durations", "",
           f"{t['tests']} tests, **{_fmt(t['time_s'])}** total: {t['passed']} passed, {t['failed']} failed, "
           f"{t['error']} error, {t['skipped']} skipped. {t['slow_tests']} tests take >= {t['slow_threshold_s']:g}s.",
           "", "| " + " | ".join(p) + " |", "|" + "---:|" * len(p), "| " + " | ".join(_fmt(v) for v in p.values()) + " |",
           "", "## Slowest tests", "", "| time | share | outcome | test |", "|---:|---:|---|---|"]
    out += [f"| {_fmt(r['time_s'])} | {r['share_pct']:.1f}% | {r['outcome']} | `{_cell(r['id'])}` |"
            for r in rep["slowest_tests"]]
    for title, rows, key in (("Slowest classes", rep["slowest_classes"], "class"),
                             ("Slowest files", rep["slowest_files"], "file")):
        if rows:
            out += ["", f"## {title}", "", f"| time | tests | mean | {key} |", "|---:|---:|---:|---|"]
            out += [f"| {_fmt(r['time_s'])} | {r['tests']} | {_fmt(r['mean_s'])} | `{_cell(r[key])}` |" for r in rows]
    if rep["failures"]:
        out += ["", "## Failures", "", "| outcome | test | message |", "|---|---|---|"]
        out += [f"| {f['outcome']} | `{_cell(f['id'])}` | {_cell(f['message'])} |" for f in rep["failures"]]
    c = rep.get("comparison")
    if c:
        out += ["", "## Compared with baseline", "",
                f"{_fmt(c['baseline_time_s'])} -> {_fmt(c['current_time_s'])} ({c['delta_s']:+.3f}s). "
                f"{len(c['new_tests'])} new, {len(c['removed_tests'])} removed, "
                f"{len(c['newly_failing'])} newly failing, {len(c['fixed'])} fixed."]
        if c["regressions"]:
            out += ["", "| test | baseline | current | delta |", "|---|---:|---:|---:|"]
            out += [f"| `{_cell(r['id'])}` | {_fmt(r['baseline_s'])} | {_fmt(r['current_s'])} | {r['delta_s']:+.3f}s |"
                    for r in c["regressions"]]
    return "\n".join(out) + "\n"


def cmd_test_durations(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    for key, val in (("top", args.top), ("slow_s", args.slow), ("regress_ratio", args.regress_ratio),
                     ("min_delta_s", args.min_delta)):
        if val is not None:
            opts[key] = val
    if int(opts["top"]) < 1:
        raise ValueError("--top must be >= 1")
    if not all(math.isfinite(float(opts[k])) and float(opts[k]) >= 0
               for k in ("slow_s", "regress_ratio", "min_delta_s")):
        raise ValueError("--slow, --regress-ratio and --min-delta must be finite and >= 0")
    tests, meta = load_reports(args.reports, int(opts["message_chars"]))
    rep: dict[str, Any] = {"inputs": meta, **analyse(tests, opts)}
    failing = False
    if args.baseline:
        base, base_meta = load_reports(args.baseline, int(opts["message_chars"]))
        rep["baseline_inputs"] = base_meta
        rep["comparison"] = compare(tests, base, opts)
        failing = bool(rep["comparison"]["regressions"] or rep["comparison"]["newly_failing"])
    rep["check"] = {"fail_on_regression": args.fail_on_regression,
                    "passed": not (args.fail_on_regression and failing)}
    rendered = (render_text(rep) if args.format == "text" else render_md(rep) if args.format == "md"
                else json.dumps(rep, indent=2) + "\n")
    if args.out:
        from ariadne.features._plan_ops_io import RUN_ARTIFACTS, is_run_dir

        out = args.out.expanduser().resolve()
        if (out.is_dir() or out in {p.expanduser().resolve() for p in args.reports + (args.baseline or [])}
                or out.name in RUN_ARTIFACTS or is_run_dir(out.parent)):
            raise ValueError(f"--out must be a new file path outside run directories, not {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        _emit({"out": str(out), "format": args.format, "totals": rep["totals"], "check": rep["check"]})
    else:
        print(rendered, end="")
    return 0 if rep["check"]["passed"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("test-durations", help="slowest tests/classes/files, percentiles and failures from JUnit "
                                              "XML or pytest --durations output; --baseline regressions",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reports", type=Path, nargs="+", help="JUnit XML files and/or pytest output with --durations")
    p.add_argument("--baseline", type=Path, nargs="+", default=None, help="earlier report(s) to compare with")
    p.add_argument("--top", type=int, default=None, help="rows per slowest table (default: config, 10)")
    p.add_argument("--slow", type=float, default=None, help="seconds a test must take to count as slow (default 1)")
    p.add_argument("--regress-ratio", type=float, default=None,
                   help="relative slowdown that counts as a regression (default 0.25 = +25%%)")
    p.add_argument("--min-delta", type=float, default=None, help="absolute slowdown in seconds needed too (default 0.1)")
    p.add_argument("--fail-on-regression", action="store_true",
                   help="exit 1 on a timing regression or a newly failing test (needs --baseline)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_test_durations)
