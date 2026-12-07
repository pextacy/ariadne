"""Export a run's batch test-gate results as JUnit XML for CI dashboards.

Every Ariadne batch is gated by the target repo's test suite (``act``): it is kept when
the gate passes, rolled back when it fails, or skipped when there was nothing safe to
apply. This feature turns ``plan.json`` (+ ``events.jsonl`` / ``summary.json`` when
present) of a run directory into one JUnit ``<testsuite>`` per run with one
``<testcase>`` per batch, so Jenkins, GitLab, GitHub test reporters, Azure DevOps and
friends can chart migrations next to ordinary test runs.

Mapping::

    kept                                -> passing testcase
    rolled_back after the test gate     -> <failure type="TestGateFailure">
    rolled_back while applying / crash  -> <error type="ApplyError" | "BatchCrash">
    skipped / blocked / never executed  -> <skipped message="...">

Each testcase carries ``time`` (``test_result.duration_s``, else the ``act.tests``
event of the batch, else the wall time between its ``act.batch.start`` and outcome
events), per-batch ``<properties>`` and a ``<system-out>`` summary (sites, files
edited, test summary, new failures). All repo text is passed through
``ariadne.guard.policy.redact``.

Usage::

    python -m ariadne junit --run runs/<id>                     # XML on stdout
    python -m ariadne junit --run runs/<id> --out junit.xml     # write file, JSON summary
    python -m ariadne junit --run runs/<id> --out j.xml --baseline --strict

``--strict`` exits 1 when any batch failed or errored (useful as a CI step).
Config (optional) under ``features.junit-export``: ``suite_prefix`` (default
"ariadne") and ``max_text_chars`` (default 20000, truncates long bodies).
"""
from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import read_json as _read_json

FEATURE = {
    "name": "junit-export",
    "summary": "export a run's batch test-gate results as JUnit XML (one testcase per batch) for CI dashboards",
    "commands": ["junit"],
}

DEFAULTS: dict[str, Any] = {"suite_prefix": "ariadne", "max_text_chars": 20000}

_OUTCOME_EVENTS = {"act.batch.kept", "act.batch.rolled_back", "act.batch.skipped",
                   "act.batch.blocked", "act.batch.error"}
# characters that are illegal in XML 1.0 even when escaped (lone surrogates cannot even be encoded)
_XML_ILLEGAL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


@dataclass
class BatchEvents:
    """Events of one batch, from its ``act.batch.start`` until the next batch starts."""
    start_ts: float | None = None
    end_ts: float | None = None
    outcome: dict[str, Any] = field(default_factory=dict)
    tests: list[dict[str, Any]] = field(default_factory=list)
    edits: list[dict[str, Any]] = field(default_factory=list)
    problems: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunData:
    """What a run directory holds that the export needs."""
    run_dir: Path
    plan: dict[str, Any]
    events: list[dict[str, Any]]
    summary: dict[str, Any]


def read_events(path: Path) -> list[dict[str, Any]]:
    """Parse events.jsonl, skipping blank or corrupt lines (a crashed run may truncate it)."""
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and isinstance(rec.get("event"), str):
            out.append(rec)
    return out


def load_run(run_dir: Path) -> RunData:
    """Load plan.json (required), events.jsonl and summary.json (optional) from ``run_dir``."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError(f"run directory not found: {run_dir}")
    plan_path = run_dir / "plan.json"
    if not plan_path.is_file():
        raise ValueError(f"{run_dir} has no plan.json (was the plan stage reached?)")
    plan = _read_json(plan_path)
    if not isinstance(plan, dict) or not isinstance(plan.get("batches"), list):
        raise ValueError(f"{plan_path} has no 'batches' list")
    summary_path = run_dir / "summary.json"
    summary = _read_json(summary_path) if summary_path.is_file() else {}
    return RunData(run_dir, plan, read_events(run_dir / "events.jsonl"),
                   summary if isinstance(summary, dict) else {})


def group_batch_events(events: list[dict[str, Any]]) -> dict[str, BatchEvents]:
    """Attribute act.* events to the batch whose window (start .. next start/act.done) holds them."""
    groups: dict[str, BatchEvents] = {}
    current: BatchEvents | None = None
    for ev in events:
        name = ev["event"]
        if name == "act.batch.start":
            current = groups.setdefault(str(ev.get("batch")), BatchEvents())
            current.start_ts = _num(ev.get("ts"))
        elif name == "act.done":
            current = None
        elif current is None:
            continue
        elif name in _OUTCOME_EVENTS:
            current.outcome = ev
            current.end_ts = _num(ev.get("ts"))
        elif name == "act.tests":
            current.tests.append(ev)
        elif name == "act.edit.applied":
            current.edits.append(ev)
        elif name.startswith("act.edit."):
            current.problems.append(ev)
    return groups


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def batch_time(batch: dict[str, Any], ev: BatchEvents | None) -> float:
    """Seconds for a testcase: gate duration, else act.tests duration, else wall time."""
    d = _num((batch.get("test_result") or {}).get("duration_s"))
    if d is not None:
        return max(d, 0.0)
    if ev is not None:
        tests = [t for t in (_num(e.get("duration_s")) for e in ev.tests) if t is not None]
        if tests:
            return max(sum(tests), 0.0)
        if ev.start_ts is not None and ev.end_ts is not None:
            return max(ev.end_ts - ev.start_ts, 0.0)
    return 0.0


def classify(batch: dict[str, Any], ev: BatchEvents | None) -> tuple[str, str]:
    """(kind, type) where kind is passed | failure | error | skipped."""
    status = batch.get("status", "pending")
    tr = batch.get("test_result") or {}
    outcome = ev.outcome if ev else {}
    if status == "kept":
        return "passed", ""
    if status == "rolled_back":
        stage = outcome.get("stage")
        if outcome.get("event") == "act.batch.error" or stage == "error":
            return "error", "BatchCrash"
        if stage == "apply":
            return "error", "ApplyError"
        if tr or stage == "tests":
            return "failure", "TestGateFailure"
        return "error", "RolledBack"
    if outcome.get("event") == "act.batch.blocked":
        return "skipped", "GuardBlocked"
    if status == "pending":
        return "skipped", "NotExecuted"
    return "skipped", "Skipped"


def _clean(text: Any, limit: int) -> str:
    """Redact secrets, strip XML-illegal characters and truncate to ``limit`` chars."""
    from ariadne.guard.policy import redact

    s = _XML_ILLEGAL.sub("?", redact(str(text)))
    return s if len(s) <= limit else s[: max(limit - 15, 0)] + "... [truncated]"


def _system_out(batch: dict[str, Any], ev: BatchEvents | None, kind: str, limit: int) -> str:
    tr = batch.get("test_result") or {}
    lines = [f"batch {batch.get('id')}: status={batch.get('status', 'pending')} outcome={kind} "
             f"risk={batch.get('risk', '?')} sites={len(batch.get('site_ids') or [])} "
             f"edits={len(batch.get('edits') or [])}"]
    if tr:
        lines.append(f"test gate: {tr.get('gate', '?')} passed={tr.get('gate_passed', tr.get('passed'))} "
                     f"returncode={tr.get('returncode')} duration_s={tr.get('duration_s')}")
        if tr.get("summary"):
            lines.append(f"tests: {tr['summary']}")
        for key in ("new_failures", "failed_ids"):
            if tr.get(key):
                lines.append(f"{key}:")
                lines.extend(f"  {t}" for t in tr[key])
    files = sorted({str(e.get("path")) for e in (ev.edits if ev else [])} |
                   {str(e.get("path")) for e in batch.get("edits") or [] if kind == "passed"})
    if files:
        lines.append("files touched: " + ", ".join(files))
    for p in ev.problems if ev else []:
        lines.append(f"{p['event']}: {p.get('path', '')} {p.get('reason') or p.get('msg') or ''}".rstrip())
    if batch.get("notes"):
        lines.append(f"notes: {batch['notes']}")
    lines.append("sites:")
    lines.extend(f"  {s}" for s in batch.get("site_ids") or [])
    return _clean("\n".join(lines), limit)


def _properties(parent: ET.Element, props: dict[str, Any], limit: int) -> None:
    items = [(k, v) for k, v in props.items() if v not in (None, "", [])]
    if not items:
        return
    el = ET.SubElement(parent, "properties")
    for k, v in items:
        ET.SubElement(el, "property", name=k, value=_clean(v, limit))


def build_testcase(batch: dict[str, Any], ev: BatchEvents | None, classname: str,
                   limit: int) -> tuple[ET.Element, str, float]:
    """One ``<testcase>`` for ``batch``; returns (element, kind, seconds)."""
    kind, etype = classify(batch, ev)
    seconds = batch_time(batch, ev)
    bid = str(batch.get("id", "?"))
    n_sites = len(batch.get("site_ids") or [])
    case = ET.Element("testcase", name=_clean(f"{bid} [{batch.get('risk', '?')}] {n_sites} site(s)", limit),
                      classname=_clean(f"{classname}.{batch.get('risk', 'unknown')}", limit),
                      time=f"{seconds:.3f}")
    tr = batch.get("test_result") or {}
    wall = (ev.end_ts - ev.start_ts) if ev and ev.start_ts is not None and ev.end_ts is not None else None
    _properties(case, {"batch": bid, "status": batch.get("status", "pending"), "risk": batch.get("risk"),
                       "gate": tr.get("gate"), "n_edits": len(batch.get("edits") or []),
                       "wall_s": None if wall is None else f"{max(wall, 0.0):.3f}"}, limit)
    message = _clean(batch.get("notes") or (ev.outcome.get("reason") if ev else "") or kind, limit)
    if kind in ("failure", "error"):
        body = "\n".join(str(x) for x in [tr.get("summary"), *(tr.get("new_failures") or []), tr.get("error")] if x)
        el = ET.SubElement(case, kind, message=message, type=etype)
        el.text = _clean(body or message, limit)
    elif kind == "skipped":
        ET.SubElement(case, "skipped", message=message, type=etype)
    ET.SubElement(case, "system-out").text = _system_out(batch, ev, kind, limit)
    return case, kind, seconds


def _baseline_case(events: list[dict[str, Any]], classname: str, limit: int) -> tuple[ET.Element, str, float] | None:
    """A testcase for the pre-migration baseline run (``act.baseline`` + its ``act.tests``)."""
    base = next((e for e in events if e["event"] == "act.baseline"), None)
    if base is None:
        return None
    idx = events.index(base)
    tests = next((e for e in reversed(events[:idx]) if e["event"] == "act.tests"), {})
    seconds = max(_num(tests.get("duration_s")) or 0.0, 0.0)
    case = ET.Element("testcase", name="baseline", classname=f"{classname}.baseline", time=f"{seconds:.3f}")
    kind = "passed"
    if base.get("error"):
        kind = "error"
        ET.SubElement(case, "error", message=_clean(base["error"], limit), type="BaselineUnusable")
    elif not base.get("passed"):
        kind = "failure"
        el = ET.SubElement(case, "failure", message=_clean(base.get("summary") or "baseline red", limit),
                           type="BaselineRed")
        el.text = _clean("\n".join(map(str, base.get("failed_ids") or [])), limit)
    ET.SubElement(case, "system-out").text = _clean(
        f"baseline: passed={base.get('passed')} returncode={base.get('returncode')}\n"
        f"tests: {base.get('summary', '')}", limit)
    return case, kind, seconds


def _iso(ts: float | None) -> str | None:
    return None if ts is None else time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts))


def build_junit(run: RunData, *, cfg: dict[str, Any] | None = None,
                include_baseline: bool = False) -> tuple[ET.Element, dict[str, Any]]:
    """Build the ``<testsuites>`` tree for ``run``; returns (root, counts)."""
    from ariadne.features import feature_config

    fc = feature_config(cfg, "junit-export", DEFAULTS)
    limit = max(int(fc["max_text_chars"]), 100)
    spec = run.plan.get("spec") or {}
    spec_id = str(spec.get("id") or run.summary.get("spec") or "migration")
    classname = f"{fc['suite_prefix']}.{spec_id}"
    groups = group_batch_events(run.events)

    cases: list[tuple[ET.Element, str, float]] = []
    if include_baseline and (b := _baseline_case(run.events, classname, limit)):
        cases.append(b)
    cases.extend(build_testcase(b, groups.get(str(b.get("id"))), classname, limit)
                 for b in run.plan["batches"] if isinstance(b, dict))

    counts = {k: sum(c[1] == k for c in cases) for k in ("passed", "failure", "error", "skipped")}
    total = round(sum(c[2] for c in cases), 3)
    start = next((e for e in run.events if e["event"] == "pipeline.start"), {})
    attrs = {"name": _clean(f"{classname}:{run.run_dir.name}", limit), "tests": str(len(cases)),
             "failures": str(counts["failure"]), "errors": str(counts["error"]),
             "skipped": str(counts["skipped"]), "time": f"{total:.3f}"}
    if ts := _iso(_num(start.get("ts"))):
        attrs["timestamp"] = ts
    root = ET.Element("testsuites", name=attrs["name"], tests=attrs["tests"], failures=attrs["failures"],
                      errors=attrs["errors"], skipped=attrs["skipped"], time=attrs["time"])
    suite = ET.SubElement(root, "testsuite", attrs)
    done = next((e for e in run.events if e["event"] == "pipeline.done"), {})
    _properties(suite, {"spec": spec_id, "title": spec.get("title"),
                        "planner": run.plan.get("planner") or run.summary.get("planner"),
                        "repo": run.summary.get("repo") or start.get("repo"),
                        "branch": run.summary.get("branch"), "sie_mode": run.summary.get("sie_mode"),
                        "dry_run": run.summary.get("dry_run", start.get("dry_run")),
                        "pipeline_total_s": done.get("total_s"),
                        "plan_notes": run.plan.get("notes")}, limit)
    for case, _, _ in cases:
        suite.append(case)
    return root, {"tests": len(cases), **counts, "time_s": total}


def to_xml(root: ET.Element) -> str:
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def cmd_junit(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit

    cfg = _config(args)
    run = load_run(args.run)
    root, counts = build_junit(run, cfg=cfg, include_baseline=args.baseline)
    xml = to_xml(root)
    problems = counts["failure"] + counts["error"]
    if args.out is None:
        print(xml, end="")
    else:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(xml, encoding="utf-8")
        _emit({"run": str(run.run_dir), "out": str(out), **counts,
               "ok": problems == 0, "strict": args.strict})
    return 1 if args.strict and problems else 0


def register(sub: Any) -> None:
    p = sub.add_parser("junit", help="export a run's batch test-gate results as JUnit XML for CI dashboards")
    p.add_argument("--run", type=Path, required=True, help="run directory (with plan.json, events.jsonl)")
    p.add_argument("--out", type=Path, default=None,
                   help="write the XML here and print a JSON summary (default: XML on stdout)")
    p.add_argument("--baseline", action="store_true",
                   help="add a 'baseline' testcase for the pre-migration test run")
    p.add_argument("--strict", action="store_true", help="exit 1 when any batch failed or errored")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. --set features.junit-export.suite_prefix=\"ci\"")
    p.set_defaults(func=cmd_junit)
