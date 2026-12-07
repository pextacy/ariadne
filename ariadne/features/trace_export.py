"""Convert a run's ``events.jsonl`` into Chrome Trace Event Format (chrome://tracing, Perfetto).

Usage::

    python -m ariadne trace-export --run runs/offline-migrate-final                 # trace JSON on stdout
    python -m ariadne trace-export --run runs/R --out /tmp/R.trace.json             # summary JSON on stdout
    python -m ariadne trace-export --run runs/R/events.jsonl --min-ms 1 --out t.json

Open the file in https://ui.perfetto.dev or chrome://tracing. The trace has one process (the run) and
one ``pipeline`` thread holding properly nested complete (``X``) spans:

* ``pipeline``: ``pipeline.start`` to ``pipeline.done`` (to the last event if the run never finished);
* stages: ``pipeline.stage.start`` / ``pipeline.stage`` pairs (args: logged seconds, ok, stage stats);
* batches: ``act.batch.start`` to its ``act.batch.kept|rolled_back|skipped|blocked`` (args: risk, sites,
  outcome, reason);
* timed calls: every other event that logs its own duration (``ms``, ``seconds``, ``duration_s``) and is
  written when it ends: SIE calls (``sie.encode|score|extract|classify|guard`` with model, mode and
  item count), planner calls, test runs (``act.tests``), guarded commands (``guard.run``), search, ...

Spans are nested by time; a timed call whose logged duration reaches back before the frame (stage or
batch) it ended in, or a child the log places past its parent's end, is clamped to that frame (the
amount is kept in ``clamped_start_us`` / ``clamped_us``), so every viewer draws a clean tree. Guard decisions, applied edits and workspace snapshots/restores
are instant (``i``) events. Counter (``C``) tracks show sites processed per batch outcome (applied,
rolled back, skipped) and extract outcomes per chunk (confirmed, rejected, ...), both cumulative.

Timestamps are microseconds since the first event. Event args are copied as scalars and short lists,
with all text passed through ``guard.policy.redact``. The command only reads the run; ``--out`` is
its only write. Exit codes: 0 ok; 2 bad input (no events file, nothing parseable).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ariadne.features.timeline import _clean

FEATURE = {
    "name": "trace-export",
    "summary": "convert a run's events.jsonl into Chrome Trace Event Format (Perfetto / chrome://tracing): "
               "stage, batch, SIE, test spans, guard instants, site counters",
    "commands": ["trace-export"],
}

PID, TID = 1, 1
_PAIRED = frozenset({"pipeline.start", "pipeline.done", "pipeline.stage.start", "pipeline.stage", "act.batch.start"})
_BATCH_ENDS = {"act.batch.kept": "kept", "act.batch.rolled_back": "rolled_back",
               "act.batch.skipped": "skipped", "act.batch.blocked": "blocked"}
_SITE_SERIES = {"kept": "applied", "rolled_back": "rolled_back", "skipped": "skipped", "blocked": "skipped"}
_INSTANTS = frozenset({"guard.decision", "act.edit.applied", "act.workspace.snapshot", "act.workspace.restore",
                       "act.baseline", "index.store.cache_rejected"})
_SKIP_ARGS = frozenset({"ts", "event"})
_LIST_MAX = 10


@dataclass
class Span:
    name: str
    cat: str
    ts: int                     # microseconds since t0
    end: int
    args: dict[str, Any] = field(default_factory=dict)

    def to_event(self) -> dict[str, Any]:
        return {"name": self.name, "cat": self.cat, "ph": "X", "ts": self.ts, "dur": max(0, self.end - self.ts),
                "pid": PID, "tid": TID, "args": self.args}


def event_args(ev: dict[str, Any]) -> dict[str, Any]:
    """The event's fields as trace args: scalars kept, text redacted, lists capped, dicts as text."""
    out: dict[str, Any] = {}
    for k, v in ev.items():
        if k in _SKIP_ARGS:
            continue
        if isinstance(v, float) and not math.isfinite(v):
            out[k] = str(v)  # NaN/Infinity are not valid JSON for trace viewers
        elif v is None or isinstance(v, (bool, int, float)):
            out[k] = v
        elif isinstance(v, str):
            out[k] = _clean(v)
        elif isinstance(v, list):
            items = [x if isinstance(x, (bool, int)) or (isinstance(x, float) and math.isfinite(x))
                     else _clean(x, 120) for x in v[:_LIST_MAX]]
            out[k] = items + ([f"... {len(v) - _LIST_MAX} more"] if len(v) > _LIST_MAX else [])
        else:
            out[k] = _clean(json.dumps(v, default=str), 300)
    return out


def duration_us(ev: dict[str, Any]) -> int | None:
    """The event's own logged duration in microseconds (``duration_s``, ``seconds`` or ``ms``)."""
    from ariadne.features.timeline import event_duration

    seconds = event_duration(ev)
    return None if seconds is None else int(round(seconds * 1e6))


def _cat(event: str) -> str:
    return event.split(".", 1)[0]


def pipeline_span(events: list[dict[str, Any]], us: Any) -> Span | None:
    start = next((e for e in events if e["event"] == "pipeline.start"), None)
    if start is None:
        return None
    done = next((e for e in events if e["event"] == "pipeline.done"), None)
    end_ts = done["ts"] if done else max(e["ts"] for e in events)
    args = event_args(start)
    args["finished"] = done is not None
    if done:
        args.update({k: v for k, v in event_args(done).items() if k in ("ok", "total_s", "dry_run")})
    return Span("pipeline", "pipeline", us(start["ts"]), us(end_ts), args)


def stage_spans(events: list[dict[str, Any]], us: Any) -> list[Span]:
    """One span per ``pipeline.stage.start`` and its matching ``pipeline.stage`` (or the log's end)."""
    last = max(e["ts"] for e in events)
    spans: list[Span] = []
    open_: dict[str, dict[str, Any]] = {}
    for ev in events:
        stage = str(ev.get("stage") or "?")
        if ev["event"] == "pipeline.stage.start":
            open_[stage] = ev
        elif ev["event"] == "pipeline.stage" and stage in open_:
            start = open_.pop(stage)
            spans.append(Span(f"stage {stage}", "stage", us(start["ts"]), us(ev["ts"]), event_args(ev)))
    for stage, start in open_.items():
        spans.append(Span(f"stage {stage}", "stage", us(start["ts"]), us(last), {"stage": stage, "unfinished": True}))
    return spans


def batch_spans(events: list[dict[str, Any]], us: Any) -> list[Span]:
    """One span per batch: ``act.batch.start`` to its outcome event (or the log's end)."""
    last = max(e["ts"] for e in events)
    spans: list[Span] = []
    open_: dict[str, dict[str, Any]] = {}
    for ev in events:
        bid = str(ev.get("batch") or "")
        if ev["event"] == "act.batch.start":
            open_[bid] = ev
        elif ev["event"] in _BATCH_ENDS and bid in open_:
            start = open_.pop(bid)
            args = {**event_args(start), **event_args(ev), "outcome": _BATCH_ENDS[ev["event"]]}
            spans.append(Span(f"batch {bid} ({_BATCH_ENDS[ev['event']]})", "batch", us(start["ts"]), us(ev["ts"]), args))
    for bid, start in open_.items():
        spans.append(Span(f"batch {bid} (unfinished)", "batch", us(start["ts"]), us(last),
                          {**event_args(start), "outcome": "unfinished"}))
    return spans


def _call_name(ev: dict[str, Any]) -> str:
    name = ev["event"]
    if name == "act.tests":
        return "tests " + ("passed" if ev.get("passed") else "FAILED")
    if name == "guard.run":
        return f"run: {_clean(ev.get('subject', ''), 60)}"
    if name.startswith("sie.") and ev.get("mode"):
        return f"{name} ({ev['mode']})"
    if name == "planner.call" and ev.get("purpose"):
        return f"planner.call {ev['purpose']}"
    return name


def call_spans(events: list[dict[str, Any]], us: Any, min_us: int) -> list[Span]:
    """Spans for events that log their own duration when they end."""
    spans = []
    for ev in events:
        if ev["event"] in _PAIRED or ev["event"] in _BATCH_ENDS:
            continue
        dur = duration_us(ev)
        if dur is None or dur < min_us:
            continue
        end = us(ev["ts"])
        spans.append(Span(_call_name(ev), _cat(ev["event"]), end - dur, end, event_args(ev)))
    return spans


def anchor(calls: list[Span], frames: list[Span]) -> None:
    """Clamp each timed call's start to the innermost frame (pipeline, stage, batch) holding its end
    (or to the trace start, 0, when no frame holds it).

    A call is logged when it ends with its own duration, so a duration that is longer than the time
    since its frame began (clock skew, a gap) would otherwise start the call outside its frame.
    """
    for call in calls:
        holders = [f for f in frames if f.ts <= call.end <= f.end]
        floor = max(holders, key=lambda f: (f.ts, -(f.end - f.ts))).ts if holders else 0
        if call.ts < floor:
            call.args = {**call.args, "clamped_start_us": floor - call.ts}
            call.ts = floor


def nest(spans: list[Span]) -> list[Span]:
    """Sort spans and clamp each to its enclosing span so they form a proper tree on one thread."""
    spans = sorted(spans, key=lambda s: (s.ts, -(s.end - s.ts)))
    stack: list[Span] = []
    for s in spans:
        while stack and stack[-1].end <= s.ts:
            stack.pop()
        if stack and s.end > stack[-1].end:
            s.args = {**s.args, "clamped_us": s.end - stack[-1].end}
            s.end = stack[-1].end
        stack.append(s)
    return spans


def instant_events(events: list[dict[str, Any]], us: Any) -> list[dict[str, Any]]:
    out = []
    for ev in events:
        if ev["event"] not in _INSTANTS:
            continue
        name = ev["event"]
        if name == "guard.decision":
            name = f"guard {'allow' if ev.get('allowed') else 'BLOCK'} {ev.get('kind') or ''}".rstrip()
        out.append({"name": name, "cat": _cat(ev["event"]), "ph": "i", "s": "t", "ts": us(ev["ts"]),
                    "pid": PID, "tid": TID, "args": event_args(ev)})
    return out


def counter_events(events: list[dict[str, Any]], us: Any) -> list[dict[str, Any]]:
    """Cumulative 'sites processed' (by batch outcome) and 'extract chunks' (by outcome) counters."""
    out: list[dict[str, Any]] = []
    sizes: dict[str, int] = {}
    sites = Counter({"applied": 0, "rolled_back": 0, "skipped": 0})
    chunks: Counter[str] = Counter()
    for ev in events:
        name = ev["event"]
        if name == "act.batch.start":
            n = ev.get("n_sites")
            sizes[str(ev.get("batch"))] = n if isinstance(n, int) and n >= 0 else len(ev.get("site_ids") or [])
        elif name in _BATCH_ENDS:
            sites[_SITE_SERIES[_BATCH_ENDS[name]]] += sizes.get(str(ev.get("batch")), 0)
            out.append({"name": "sites processed", "ph": "C", "ts": us(ev["ts"]), "pid": PID, "args": dict(sites)})
        elif name == "extract.chunk":
            chunks[str(ev.get("outcome") or "unknown")] += 1
            out.append({"name": "extract chunks", "ph": "C", "ts": us(ev["ts"]), "pid": PID, "args": dict(chunks)})
    return out


def _metadata(run_name: str) -> list[dict[str, Any]]:
    return [
        {"name": "process_name", "ph": "M", "pid": PID, "tid": TID, "args": {"name": f"ariadne {run_name}"}},
        {"name": "thread_name", "ph": "M", "pid": PID, "tid": TID, "args": {"name": "pipeline"}},
    ]


def _utc(ts: float) -> str | None:
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def build_trace(run: Path, *, min_ms: float = 0.0) -> dict[str, Any]:
    """The Chrome trace (``{"traceEvents": [...], ...}``) for a run dir or an events.jsonl file."""
    from ariadne.features.timeline import events_path, load_events

    if min_ms < 0:
        raise ValueError("--min-ms must be >= 0")
    path = events_path(Path(run))
    events, bad = load_events(path)
    events.sort(key=lambda e: e["ts"])  # stable: equal timestamps keep log order
    t0 = events[0]["ts"]

    def us(ts: float) -> int:
        return int(round((ts - t0) * 1e6))

    top = pipeline_span(events, us)
    frames = ([top] if top else []) + stage_spans(events, us) + batch_spans(events, us)
    calls = call_spans(events, us, int(min_ms * 1000))
    anchor(calls, frames)
    spans = nest(frames + calls)
    run_name = path.parent.name if path.name == "events.jsonl" else path.stem
    start = next((e for e in events if e["event"] == "pipeline.start"), {})
    trace_events = (_metadata(run_name) + [s.to_event() for s in spans] + instant_events(events, us)
                    + counter_events(events, us))
    return {
        "traceEvents": trace_events,
        "displayTimeUnit": "ms",
        "otherData": {
            "run": run_name,
            "spec": _clean(start.get("spec", "")),
            "start_utc": _utc(t0),
            "n_log_events": len(events),
            "malformed_lines": bad,
            "generator": "ariadne trace-export",
        },
    }


def trace_summary(trace: dict[str, Any]) -> dict[str, Any]:
    evs = trace["traceEvents"]
    spans = [e for e in evs if e["ph"] == "X"]
    return {
        "n_trace_events": len(evs),
        "phases": dict(Counter(e["ph"] for e in evs)),
        "span_categories": dict(Counter(e["cat"] for e in spans).most_common()),
        "clamped_spans": sum("clamped_us" in e["args"] or "clamped_start_us" in e["args"] for e in spans),
        "duration_s": round(max((e["ts"] + e.get("dur", 0) for e in evs if "ts" in e), default=0) / 1e6, 3),
        **{k: trace["otherData"][k] for k in ("run", "n_log_events", "malformed_lines")},
    }


def cmd_trace_export(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    trace = build_trace(args.run, min_ms=args.min_ms)
    if args.out is None:
        print(json.dumps(trace, separators=(",", ":")))
        return 0
    from ariadne.features.timeline import events_path

    if args.out.expanduser().resolve() == events_path(Path(args.run)).resolve():
        raise ValueError(f"--out {args.out} would overwrite the events file being exported")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(trace, separators=(",", ":")) + "\n", encoding="utf-8")
    _emit({"out": str(args.out.resolve()), **trace_summary(trace)})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("trace-export", help="convert a run's events.jsonl to Chrome Trace Event Format "
                                            "(open in Perfetto or chrome://tracing)")
    p.add_argument("--run", type=Path, required=True, help="run directory (or its events.jsonl)")
    p.add_argument("--out", type=Path, default=None, help="write the trace here (default: stdout)")
    p.add_argument("--min-ms", type=float, default=0.0, help="drop timed calls shorter than this many ms (default 0)")
    p.set_defaults(func=cmd_trace_export)
