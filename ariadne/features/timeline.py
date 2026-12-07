"""Run timeline: where did the time of an Ariadne run go?

Reads a run's ``events.jsonl`` (read-only) and reports:

* **stages**   per-stage durations from ``pipeline.stage.start`` / ``pipeline.stage`` pairs
  (logged seconds, wall-clock span, offset from the run start, ok/failed/unfinished);
* **gantt**    an ASCII Gantt chart of the stages on the run's wall clock;
* **sie**      SIE call stats per capability (calls, items, live/offline/mixed counts,
  fallbacks, models, total ms and p50/p90/p99/max latency);
* **guard**    guard decisions (allowed/blocked by kind and policy, top reasons, blocked
  subjects) and guarded command runs (non-zero exits, errors, slowest commands);
* **tests**    every ``act.tests`` run with the batch it gated, duration and outcome;
* **batches**  outcome counts of the act stage (kept / rolled back / skipped);
* **slowest**  the slowest individual events (fields ``ms``, ``seconds``, ``duration_s``);
* **gaps**     silent stretches between consecutive events that the later event's own
  duration does not explain (laptop sleep, a hung subprocess, a stalled API call), plus the
  drift between the wall-clock span and the pipeline's own ``total_s``.

Usage::

    ariadne timeline --run runs/offline-migrate-final                 # JSON on stdout
    ariadne timeline --run runs/offline-migrate-final --format text   # human readable + Gantt
    ariadne timeline --run RUN --top 5 --gap 2 --width 80 --out /tmp/timeline.txt
    ariadne timeline --run RUN --check   # exit 1 if a stage failed/unfinished, the guard
                                         # blocked something, a test run failed or a gap exists

``--run`` may also point straight at an ``events.jsonl`` file. Malformed lines are counted
and skipped. Subjects and summaries copied from the log are passed through the guard's
secret redactor before they are printed.

Config (``features.timeline`` in config/ariadne.json, all optional): ``gap_threshold_s``,
``top``, ``gantt_width``.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import events_file as events_path

FEATURE = {
    "name": "timeline",
    "summary": "analyse a run's events.jsonl: stage durations, ASCII Gantt, SIE latency, guard, tests, gaps",
    "commands": ["timeline"],
}

DEFAULTS: dict[str, Any] = {"gap_threshold_s": 5.0, "top": 10, "gantt_width": 60}

# Fields that carry an event's own duration, with their factor to seconds.
_DURATION_FIELDS: tuple[tuple[str, float], ...] = (("duration_s", 1.0), ("seconds", 1.0), ("ms", 0.001))
# Aggregate events whose duration covers many others; excluded from "slowest events".
_AGGREGATE_EVENTS = frozenset({"pipeline.stage", "pipeline.done"})
_BATCH_OUTCOMES = {"act.batch.kept": "kept", "act.batch.rolled_back": "rolled_back",
                   "act.batch.skipped": "skipped"}
_TEXT_MAX = 160


def load_events(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Parse JSONL events with a numeric ``ts`` and a string ``event``; returns (events, n_bad_lines)."""
    events: list[dict[str, Any]] = []
    bad = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(rec, dict) and isinstance(rec.get("event"), str) and _num(rec.get("ts")) is not None:
                events.append(rec)
            else:
                bad += 1
    if not events:
        raise ValueError(f"{path} holds no valid events ({bad} malformed line(s))")
    return events, bad


def _clean(text: Any, limit: int = _TEXT_MAX) -> str:
    """``text`` as a single redacted line, truncated to ``limit`` characters."""
    from ariadne.guard.policy import redact

    s = " ".join(redact(str(text)).split())
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def event_duration(ev: dict[str, Any]) -> float | None:
    """The event's own duration in seconds, from ``duration_s``, ``seconds`` or ``ms``."""
    for field, factor in _DURATION_FIELDS:
        v = _num(ev.get(field))
        if v is not None and v >= 0:
            return v * factor
    return None


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (``q`` in 0..100) of a non-empty list."""
    if not values:
        raise ValueError("percentile of an empty list")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(x, nd)


def run_info(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Run metadata: span, spec, modes and the pipeline's own total (if it finished)."""
    t0, t1 = events[0]["ts"], max(e["ts"] for e in events)
    start = next((e for e in events if e["event"] == "pipeline.start"), {})
    done = next((e for e in reversed(events) if e["event"] == "pipeline.done"), None)
    sie_mode = next((e for e in events if e["event"] == "sie.mode"), {})
    planner = next((e for e in events if e["event"] == "planner.init"), {})
    wall = t1 - t0
    total = _num(done.get("total_s")) if done else None
    return {
        "spec": start.get("spec"),
        "dry_run": start.get("dry_run"),
        "requested_mode": start.get("requested_mode"),
        "sie_mode": sie_mode.get("mode"),
        "planner_mode": planner.get("mode"),
        "start_ts": t0,
        "end_ts": t1,
        "wall_s": _r(wall),
        "pipeline_total_s": _r(total),
        "clock_drift_s": _r(wall - total) if total is not None else None,
        "finished": done is not None,
        "ok": done.get("ok") if done else None,
        "n_events": len(events),
    }


def stage_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per stage, in start order; a stage with a start but no end is ``unfinished``."""
    t0 = events[0]["ts"]
    end_ts = max(e["ts"] for e in events)
    rows: list[dict[str, Any]] = []
    open_rows: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        name = ev.get("stage")
        if ev["event"] == "pipeline.stage.start" and isinstance(name, str):
            row = {"stage": name, "start_s": ev["ts"] - t0, "end_s": None, "seconds": None,
                   "wall_s": None, "status": "unfinished", "info": {}}
            rows.append(row)
            open_rows.setdefault(name, []).append(row)
        elif ev["event"] == "pipeline.stage" and isinstance(name, str):
            pending = open_rows.get(name)
            row = pending.pop() if pending else None
            secs = _num(ev.get("seconds"))
            if row is None:  # end without a logged start: back-date it by its own duration
                row = {"stage": name, "start_s": ev["ts"] - t0 - (secs or 0.0), "info": {}}
                rows.append(row)
            row.update(end_s=ev["ts"] - t0, seconds=secs, wall_s=ev["ts"] - t0 - row["start_s"],
                       status="ok" if ev.get("ok", True) else "failed",
                       info={k: v for k, v in ev.items() if k not in ("ts", "event", "stage", "seconds", "ok")})
    for row in rows:
        if row["status"] == "unfinished":
            row["wall_s"] = end_ts - t0 - row["start_s"]
    rows.sort(key=lambda r: r["start_s"])
    return [{**r, "start_s": _r(r["start_s"]), "end_s": _r(r["end_s"]), "seconds": _r(r["seconds"]),
             "wall_s": _r(r["wall_s"])} for r in rows]


def gantt(stages: list[dict[str, Any]], span_s: float, width: int) -> list[str]:
    """ASCII Gantt lines: ``#`` ok, ``x`` failed, ``>`` unfinished; one line per stage."""
    if not stages:
        return []
    width = max(10, width)
    span = span_s if span_s > 0 else 1.0
    label_w = max(len(s["stage"]) for s in stages)
    glyph = {"ok": "#", "failed": "x", "unfinished": ">"}
    lines = []
    for s in stages:
        start = max(0.0, s["start_s"] or 0.0)
        dur = s["wall_s"] or 0.0
        a = min(width - 1, int(start / span * width))
        b = max(a + 1, min(width, round((start + dur) / span * width)))
        bar = " " * a + glyph[s["status"]] * (b - a) + " " * (width - b)
        secs = s["seconds"] if s["seconds"] is not None else s["wall_s"]
        lines.append(f"{s['stage']:<{label_w}} |{bar}| {secs:.3f}s {s['status'] if s['status'] != 'ok' else ''}"
                     .rstrip())
    axis_right = f"{span_s:.1f}s"
    lines.append(f"{'':<{label_w}} +{'-' * width}+")
    lines.append(f"{'':<{label_w}}  0s{axis_right:>{width - 2}}")
    return lines


def sie_stats(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-capability SIE call stats from ``sie.<capability>`` events that carry ``ms``."""
    calls: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        parts = ev["event"].split(".")
        if len(parts) == 2 and parts[0] == "sie" and _num(ev.get("ms")) is not None:
            calls.setdefault(parts[1], []).append(ev)
    out: dict[str, dict[str, Any]] = {}
    for cap in sorted(calls):
        evs = calls[cap]
        ms = [float(e["ms"]) for e in evs]
        modes = Counter(str(e.get("mode", "unknown")) for e in evs)
        out[cap] = {
            "calls": len(evs),
            "items": sum(int(e["n"]) for e in evs if _num(e.get("n")) is not None),
            "live": modes.get("live", 0),
            "offline": modes.get("offline", 0),
            "mixed": modes.get("mixed", 0),
            "fallbacks": sum(1 for e in evs if e.get("fallback_from") or e.get("offline_items")),
            "errors": sum(1 for e in evs if e.get("error")),
            "models": sorted({str(e["model"]) for e in evs if e.get("model")}),
            "total_ms": round(sum(ms), 2),
            "mean_ms": round(sum(ms) / len(ms), 3),
            "p50_ms": round(percentile(ms, 50), 3),
            "p90_ms": round(percentile(ms, 90), 3),
            "p99_ms": round(percentile(ms, 99), 3),
            "max_ms": round(max(ms), 3),
        }
    return out


def guard_summary(events: list[dict[str, Any]], top: int) -> dict[str, Any]:
    """Guard decisions and guarded command runs."""
    decisions = [e for e in events if e["event"] == "guard.decision"]
    runs = [e for e in events if e["event"] == "guard.run"]
    blocked = [e for e in decisions if not e.get("allowed", True)]
    reasons = Counter(_clean(r, 100) for e in decisions for r in (e.get("reasons") or []))
    run_secs = [(_num(e.get("duration_s")) or 0.0, e) for e in runs]
    slow = sorted(run_secs, key=lambda p: -p[0])[:top]
    return {
        "decisions": len(decisions),
        "allowed": len(decisions) - len(blocked),
        "blocked": len(blocked),
        "by_kind": dict(Counter(str(e.get("kind", "unknown")) for e in decisions)),
        "by_policy": dict(Counter(str(e.get("policy", "unknown")) for e in decisions)),
        "top_reasons": [{"reason": r, "count": c} for r, c in reasons.most_common(top)],
        "blocked_subjects": [{"kind": e.get("kind"), "policy": e.get("policy"), "subject": _clean(e.get("subject", "")),
                              "reasons": [_clean(r, 100) for r in (e.get("reasons") or [])]} for e in blocked],
        "runs": len(runs),
        "runs_nonzero": sum(1 for e in runs if e.get("returncode") not in (0, None)),
        "runs_errored": sum(1 for e in runs if e.get("error")),
        "run_total_s": _r(sum(s for s, _ in run_secs)),
        "slowest_runs": [{"subject": _clean(e.get("subject", "")), "duration_s": _r(s),
                          "returncode": e.get("returncode")} for s, e in slow],
    }


def gate_runs(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Every ``act.tests`` run, attributed to the batch it gated (``baseline`` before any batch)."""
    t0 = events[0]["ts"]
    batch = "baseline"
    rows = []
    for ev in events:
        if ev["event"] == "act.batch.start":
            batch = str(ev.get("batch", "?"))
        elif ev["event"] == "act.tests":
            rows.append({
                "batch": batch,
                "at_s": _r(ev["ts"] - t0),
                "duration_s": _r(_num(ev.get("duration_s"))),
                "passed": bool(ev.get("passed")),
                "returncode": ev.get("returncode"),
                "n_failed": ev.get("n_failed"),
                "n_errors": ev.get("n_errors"),
                "summary": _clean(ev.get("summary", "")),
            })
    total = sum(r["duration_s"] or 0.0 for r in rows)
    return {"runs": len(rows), "passed": sum(r["passed"] for r in rows),
            "failed": sum(not r["passed"] for r in rows), "total_s": _r(total), "items": rows}


def batch_outcomes(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts of kept / rolled back / skipped batches and the rolled-back batch ids."""
    counts: Counter[str] = Counter()
    rolled: list[str] = []
    for ev in events:
        outcome = _BATCH_OUTCOMES.get(ev["event"])
        if outcome:
            counts[outcome] += 1
            if outcome == "rolled_back":
                rolled.append(str(ev.get("batch", "?")))
    return {"started": sum(1 for e in events if e["event"] == "act.batch.start"),
            "kept": counts["kept"], "rolled_back": counts["rolled_back"], "skipped": counts["skipped"],
            "rolled_back_batches": rolled}


def slowest_events(events: list[dict[str, Any]], top: int) -> list[dict[str, Any]]:
    """The ``top`` slowest non-aggregate events by their own duration."""
    t0 = events[0]["ts"]
    timed = [(d, e) for e in events if e["event"] not in _AGGREGATE_EVENTS
             and (d := event_duration(e)) is not None]
    timed.sort(key=lambda p: -p[0])
    out = []
    for d, e in timed[:top]:
        row: dict[str, Any] = {"event": e["event"], "at_s": _r(e["ts"] - t0), "seconds": _r(d)}
        for key in ("stage", "batch", "subject", "model", "summary"):
            if e.get(key) not in (None, ""):
                row[key] = _clean(e[key]) if isinstance(e[key], str) else e[key]
        out.append(row)
    return out


def gaps(events: list[dict[str, Any]], threshold_s: float, top: int) -> list[dict[str, Any]]:
    """Silent stretches longer than ``threshold_s`` that the later event's duration does not explain."""
    t0 = events[0]["ts"]
    found = []
    for prev, cur in zip(events, events[1:]):
        gap = cur["ts"] - prev["ts"]
        explained = min(gap, event_duration(cur) or 0.0)
        unexplained = gap - explained
        if unexplained > threshold_s:
            found.append({"after": prev["event"], "before": cur["event"], "at_s": _r(prev["ts"] - t0),
                          "gap_s": _r(gap), "explained_s": _r(explained), "unexplained_s": _r(unexplained)})
    found.sort(key=lambda g: -g["unexplained_s"])
    return found[:top]


def analyse(run: Path, *, gap_threshold_s: float = DEFAULTS["gap_threshold_s"], top: int = DEFAULTS["top"],
            width: int = DEFAULTS["gantt_width"]) -> dict[str, Any]:
    """Full timeline analysis of a run directory (or events.jsonl path)."""
    if top < 1:
        raise ValueError("--top must be >= 1")
    if gap_threshold_s < 0:
        raise ValueError("--gap must be >= 0")
    path = events_path(run)
    events, bad = load_events(path)
    events.sort(key=lambda e: e["ts"])  # stable: file order kept for equal timestamps
    info = run_info(events)
    stages = stage_rows(events)
    return {
        "events_file": str(path),
        "n_bad_lines": bad,
        "run": info,
        "stages": stages,
        "gantt": gantt(stages, info["wall_s"] or 0.0, width),
        "sie": sie_stats(events),
        "guard": guard_summary(events, top),
        "tests": gate_runs(events),
        "batches": batch_outcomes(events),
        "slowest": slowest_events(events, top),
        "gaps": gaps(events, gap_threshold_s, top),
        "event_counts": dict(Counter(e["event"] for e in events).most_common()),
    }


def problems(result: dict[str, Any]) -> list[str]:
    """What ``--check`` fails on."""
    out = [f"stage {s['stage']} {s['status']}" for s in result["stages"] if s["status"] != "ok"]
    if result["guard"]["blocked"]:
        out.append(f"guard blocked {result['guard']['blocked']} action(s)")
    if result["tests"]["failed"]:
        out.append(f"{result['tests']['failed']} test run(s) failed")
    if result["gaps"]:
        out.append(f"{len(result['gaps'])} unexplained gap(s), longest {result['gaps'][0]['unexplained_s']}s")
    if result["run"]["finished"] is False:
        out.append("pipeline did not finish (no pipeline.done)")
    return out


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    cells = [[("-" if c is None else str(c)) for c in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [fmt.format(*headers), fmt.format(*("-" * w for w in widths))] + [fmt.format(*r) for r in cells]
    return [line.rstrip() for line in lines]


def render_text(result: dict[str, Any]) -> str:
    """Human-readable report of :func:`analyse`'s result."""
    run = result["run"]
    out = [f"Timeline of {result['events_file']}",
           f"spec={run['spec']} sie={run['sie_mode']} planner={run['planner_mode']} dry_run={run['dry_run']} "
           f"events={run['n_events']} bad_lines={result['n_bad_lines']}",
           f"wall {run['wall_s']}s, pipeline total {run['pipeline_total_s']}s, drift {run['clock_drift_s']}s, "
           f"finished={run['finished']} ok={run['ok']}", ""]
    out += ["== Stages"] + _table(["stage", "start_s", "seconds", "wall_s", "status"],
                                   [[s["stage"], s["start_s"], s["seconds"], s["wall_s"], s["status"]]
                                    for s in result["stages"]])
    out += ["", "== Gantt (wall clock)"] + (result["gantt"] or ["(no stages)"])
    out += ["", "== SIE calls"] + _table(
        ["capability", "calls", "items", "live", "offline", "mixed", "fallbacks", "total_ms", "p50", "p90", "p99", "max"],
        [[c, s["calls"], s["items"], s["live"], s["offline"], s["mixed"], s["fallbacks"], s["total_ms"],
          s["p50_ms"], s["p90_ms"], s["p99_ms"], s["max_ms"]] for c, s in result["sie"].items()])
    g = result["guard"]
    out += ["", "== Guard",
            f"decisions {g['decisions']} (allowed {g['allowed']}, blocked {g['blocked']}) "
            f"by kind {g['by_kind']} by policy {g['by_policy']}",
            f"runs {g['runs']} (non-zero exit {g['runs_nonzero']}, errors {g['runs_errored']}), "
            f"total {g['run_total_s']}s"]
    out += [f"  BLOCKED [{b['kind']}/{b['policy']}] {b['subject']}: {'; '.join(b['reasons'])}"
            for b in g["blocked_subjects"]]
    out += [f"  {r['count']:>4}x {r['reason']}" for r in g["top_reasons"]]
    t = result["tests"]
    out += ["", f"== Test runs ({t['runs']}: {t['passed']} passed, {t['failed']} failed, {t['total_s']}s)"]
    out += _table(["batch", "at_s", "duration_s", "result", "summary"],
                  [[r["batch"], r["at_s"], r["duration_s"], "pass" if r["passed"] else "FAIL", r["summary"]]
                   for r in t["items"]])
    b = result["batches"]
    out += ["", f"== Batches: started {b['started']}, kept {b['kept']}, rolled back {b['rolled_back']} "
                f"{b['rolled_back_batches'] or ''}, skipped {b['skipped']}".rstrip()]
    out += ["", "== Slowest events"] + _table(
        ["event", "at_s", "seconds", "detail"],
        [[e["event"], e["at_s"], e["seconds"],
          e.get("subject") or e.get("summary") or e.get("model") or e.get("batch") or e.get("stage")]
         for e in result["slowest"]])
    out += ["", "== Gaps (unexplained silence)"]
    out += _table(["after", "before", "at_s", "gap_s", "unexplained_s"],
                  [[x["after"], x["before"], x["at_s"], x["gap_s"], x["unexplained_s"]] for x in result["gaps"]]) \
        if result["gaps"] else ["(none)"]
    return "\n".join(out) + "\n"


def cmd_timeline(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "timeline", DEFAULTS)
    result = analyse(
        args.run,
        gap_threshold_s=float(args.gap if args.gap is not None else conf["gap_threshold_s"]),
        top=int(args.top if args.top is not None else conf["top"]),
        width=int(args.width if args.width is not None else conf["gantt_width"]),
    )
    issues = problems(result)
    result["problems"] = issues
    if args.format == "text":
        text = render_text(result) + ("".join(f"PROBLEM: {p}\n" for p in issues) if args.check else "")
    else:
        text = json.dumps(result, indent=2, default=str) + "\n"
    if args.out:
        if args.out.expanduser().resolve() == Path(result["events_file"]).resolve():
            raise ValueError(f"--out {args.out} would overwrite the events file being analysed")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        _emit({"out": str(args.out), "format": args.format, "n_events": result["run"]["n_events"],
               "problems": issues})
    else:
        print(text, end="")
    return 1 if args.check and issues else 0


def register(sub: Any) -> None:
    p = sub.add_parser("timeline", help="analyse a run's events.jsonl: stage durations, Gantt, SIE latency, "
                                        "guard, tests, slowest events and gaps")
    p.add_argument("--run", type=Path, required=True, help="run directory (or its events.jsonl)")
    p.add_argument("--format", choices=("json", "text"), default="json", help="output format (default json)")
    p.add_argument("--top", type=int, default=None, help="rows in top-N lists (default: config, 10)")
    p.add_argument("--gap", type=float, default=None,
                   help="report unexplained silences longer than this many seconds (default: config, 5)")
    p.add_argument("--width", type=int, default=None, help="Gantt chart width in columns (default: config, 60)")
    p.add_argument("--out", type=Path, default=None, help="write the report here instead of stdout")
    p.add_argument("--check", action="store_true",
                   help="exit 1 if a stage failed, the guard blocked, a test run failed or a gap was found")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_timeline)
