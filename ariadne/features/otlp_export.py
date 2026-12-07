"""``ariadne otlp-export``: a run's ``events.jsonl`` as OpenTelemetry traces in OTLP/JSON.

Usage::

    ariadne otlp-export --run runs/offline-migrate-final                  # OTLP/JSON on stdout
    ariadne otlp-export --run RUN --out /tmp/run.otlp.json                # write it; JSON summary on stdout
    ariadne otlp-export --run runs/R/events.jsonl --service-name ariadne-ci --max-events 200
    ariadne otlp-export --check /tmp/run.otlp.json                        # validate an OTLP/JSON file

The document is an ``ExportTraceServiceRequest`` in the protobuf JSON mapping
(``resourceSpans`` -> ``scopeSpans`` -> ``spans``), ready to POST to a collector's
``/v1/traces`` or to load in any OTLP-aware viewer. One trace per run:

* the root span ``ariadne.pipeline`` (``pipeline.start`` to ``pipeline.done``, else the last event);
* one child span per stage, ``ariadne.stage <name>`` (``pipeline.stage.start`` to ``pipeline.stage``),
  with the stage's logged ``seconds``, ``ok`` and stats as attributes;
* one span per batch, ``ariadne.batch <id>`` (``act.batch.start`` to its kept / rolled_back /
  skipped / blocked event), a child of the stage it ran in (normally ``act``);
* every other log event becomes a span event (``name`` = the event type, its fields as
  attributes) on the innermost span whose time range holds it.

IDs are deterministic: ``traceId`` is the first 16 bytes of ``sha256("ariadne:" + run id)`` and each
``spanId`` the first 8 bytes of ``sha256(run id + "/" + span key)``, so re-exporting a run gives the
same IDs (``--run-id`` overrides the run id, which defaults to the run directory's name). Times are
``ts`` from the log in Unix nanoseconds (decimal strings, as the JSON mapping wants for 64-bit
ints). A failed stage, a rolled-back or blocked batch and a pipeline that did not finish ``ok`` get
``STATUS_CODE_ERROR`` with the reason as the message; kept batches and finished stages ``OK``.

Attribute values are ``stringValue`` / ``boolValue`` / ``intValue`` / ``doubleValue`` /
``arrayValue``; text is secret-redacted with local paths anonymised, nested objects become JSON
strings and lists are capped. Before printing, the document is validated (hex id lengths, unique
span ids, parents present, start <= end, value shapes); a failure is exit 1. Exit codes: 0 ok,
1 invalid document (also for ``--check``), 2 bad input.

Config (``features.otlp-export``, optional): ``service_name`` (default ``ariadne``),
``max_events_per_span`` (default 2000; extra events are counted in ``droppedEventsCount``),
``max_list`` (default 20).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "otlp-export",
    "summary": "convert a run's events.jsonl into OTLP/JSON traces (deterministic trace/span ids, stage and "
               "batch spans, events, attributes), validated",
    "commands": ["otlp-export"],
}

DEFAULTS: dict[str, Any] = {"service_name": "ariadne", "max_events_per_span": 2000, "max_list": 20}
SCOPE_NAME = "ariadne.otlp-export"
SCOPE_VERSION = "1"
SPAN_KIND_INTERNAL = 1
STATUS_UNSET, STATUS_OK, STATUS_ERROR = 0, 1, 2
_BATCH_ENDS = {"act.batch.kept": "kept", "act.batch.rolled_back": "rolled_back",
               "act.batch.skipped": "skipped", "act.batch.blocked": "blocked"}
_SPAN_EVENTS = frozenset({"pipeline.start", "pipeline.done", "pipeline.stage.start", "pipeline.stage",
                          "act.batch.start", *_BATCH_ENDS})
_SKIP_FIELDS = frozenset({"ts", "event"})
_HEX = re.compile(r"^[0-9a-f]+$")
_DIGITS = re.compile(r"[0-9]+")
_TEXT_MAX = 500
_INT64 = 2 ** 63


@dataclass
class SpanRec:
    key: str
    name: str
    start: float
    end: float
    parent: SpanRec | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    status: int = STATUS_UNSET
    message: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    dropped: int = 0


def trace_id(run_id: str) -> str:
    """32 hex chars from ``run_id`` (never all zero)."""
    h = hashlib.sha256(f"ariadne:{run_id}".encode()).hexdigest()[:32]
    return h if h.strip("0") else "1".rjust(32, "0")


def span_id(run_id: str, key: str) -> str:
    """16 hex chars from ``run_id`` and the span's stable key (never all zero)."""
    h = hashlib.sha256(f"{run_id}/{key}".encode()).hexdigest()[:16]
    return h if h.strip("0") else "1".rjust(16, "0")


def nanos(ts: float) -> str:
    """Unix seconds -> Unix nanoseconds as a decimal string (rounded to microseconds first)."""
    return str(int(round(ts * 1e6)) * 1000)


def any_value(v: Any, max_list: int = DEFAULTS["max_list"]) -> dict[str, Any]:
    """A Python value as an OTLP ``AnyValue`` (text redacted, lists capped, objects as JSON text)."""
    from ariadne.features._run_present_data import scrub

    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)} if -_INT64 <= v < _INT64 else {"stringValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v} if v == v and v not in (float("inf"), float("-inf")) else {"stringValue": str(v)}
    if isinstance(v, str):
        return {"stringValue": scrub(v, _TEXT_MAX)}
    if isinstance(v, (list, tuple)):
        items = [any_value(x, max_list) if isinstance(x, (bool, int, float, str)) else
                 {"stringValue": scrub(json.dumps(x, default=str, sort_keys=True), _TEXT_MAX)} for x in v[:max_list]]
        if len(v) > max_list:
            items.append({"stringValue": f"... {len(v) - max_list} more"})
        return {"arrayValue": {"values": items}}
    if v is None:
        return {"stringValue": ""}
    return {"stringValue": scrub(json.dumps(v, default=str, sort_keys=True), _TEXT_MAX)}


def attributes(d: dict[str, Any], max_list: int = DEFAULTS["max_list"], prefix: str = "") -> list[dict[str, Any]]:
    from ariadne.features._run_present_data import scrub

    return [{"key": prefix + scrub(k, 120), "value": any_value(v, max_list)}
            for k, v in sorted(d.items()) if k not in _SKIP_FIELDS and v is not None]


def _fields(ev: dict[str, Any], *drop: str) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if k not in _SKIP_FIELDS and k not in drop}


def build_spans(events: list[dict[str, Any]], run_name: str) -> list[SpanRec]:
    """Root, stage and batch spans (parents set); log events are not yet attached."""
    from ariadne.features._run_present_data import scrub
    from ariadne.features.timeline import _num

    t0, t1 = events[0]["ts"], max(e["ts"] for e in events)
    start = next((e for e in events if e["event"] == "pipeline.start"), None)
    done = next((e for e in reversed(events) if e["event"] == "pipeline.done"), None)
    root = SpanRec("pipeline", "ariadne.pipeline", start["ts"] if start else t0, done["ts"] if done else t1)
    root.attrs = {"ariadne.run": run_name, "ariadne.finished": done is not None}
    if start:
        root.attrs.update({f"ariadne.{k}": v for k, v in _fields(start).items()})
    if done:
        root.attrs.update({f"ariadne.{k}": v for k, v in _fields(done, "timings").items()})
        ok = done.get("ok", True) is not False
        root.status, root.message = (STATUS_OK, "") if ok else (STATUS_ERROR, scrub(done.get("error") or "not ok", 200))
    else:
        root.status, root.message = STATUS_ERROR, "pipeline did not finish (no pipeline.done event)"

    spans: list[SpanRec] = [root]
    open_stages: dict[str, list[SpanRec]] = {}
    open_batches: dict[str, list[SpanRec]] = {}
    seen: dict[str, int] = {}

    def key(base: str) -> str:
        seen[base] = seen.get(base, 0) + 1
        return base if seen[base] == 1 else f"{base}#{seen[base]}"

    for ev in events:
        name = ev["event"]
        if name == "pipeline.stage.start" and isinstance(ev.get("stage"), str):
            sp = SpanRec(key(f"stage:{ev['stage']}"), f"ariadne.stage {ev['stage']}", ev["ts"], t1, root,
                         {"ariadne.stage": ev["stage"]}, STATUS_ERROR, "stage did not finish")
            spans.append(sp)
            open_stages.setdefault(ev["stage"], []).append(sp)
        elif name == "pipeline.stage" and isinstance(ev.get("stage"), str):
            pending = open_stages.get(ev["stage"])
            sp = pending.pop() if pending else None
            if sp is None:  # an end without a start: back-date by its own duration
                secs = _num(ev.get("seconds")) or 0.0
                sp = SpanRec(key(f"stage:{ev['stage']}"), f"ariadne.stage {ev['stage']}",
                             max(ev["ts"] - secs, root.start), ev["ts"], root, {"ariadne.stage": ev["stage"]})
                spans.append(sp)
            sp.end = ev["ts"]
            sp.attrs.update({f"ariadne.{k}": v for k, v in _fields(ev, "stage").items()})
            ok = ev.get("ok", True) is not False
            sp.status, sp.message = (STATUS_OK, "") if ok else (STATUS_ERROR, scrub(ev.get("error") or "stage failed",
                                                                                   200))
        elif name == "act.batch.start":
            bid = str(ev.get("batch", "?"))
            sp = SpanRec(key(f"batch:{bid}"), f"ariadne.batch {bid}", ev["ts"], t1, None,
                         {"ariadne.batch": bid, **{f"ariadne.{k}": v for k, v in _fields(ev, "batch").items()}},
                         STATUS_ERROR, "batch did not finish")
            spans.append(sp)
            open_batches.setdefault(bid, []).append(sp)
        elif name in _BATCH_ENDS:
            bid = str(ev.get("batch", "?"))
            pending = open_batches.get(bid)
            sp = pending.pop() if pending else None
            if sp is None:
                sp = SpanRec(key(f"batch:{bid}"), f"ariadne.batch {bid}", ev["ts"], ev["ts"], None,
                             {"ariadne.batch": bid})
                spans.append(sp)
            outcome = _BATCH_ENDS[name]
            sp.end = ev["ts"]
            sp.attrs["ariadne.outcome"] = outcome
            sp.attrs.update({f"ariadne.{k}": v for k, v in _fields(ev, "batch").items()})
            if outcome in ("rolled_back", "blocked"):
                sp.status, sp.message = STATUS_ERROR, scrub(ev.get("reason") or outcome, 200)
            else:
                sp.status, sp.message = STATUS_OK, ""
    # a batch is a child of the stage span that holds its start (else of the root)
    stages = [s for s in spans if s.key.startswith("stage:")]
    for sp in spans:
        if sp.key.startswith("batch:"):
            holders = [s for s in stages if s.start <= sp.start <= s.end]
            sp.parent = min(holders, key=lambda s: s.end - s.start) if holders else root
    for sp in spans:  # keep every child inside its parent's window
        if sp.parent is not None:
            sp.start = max(sp.start, sp.parent.start)
            sp.end = max(sp.end, sp.start)
            sp.parent.end = max(sp.parent.end, sp.end)
    root.end = max([root.end] + [s.end for s in spans])
    return spans


def attach_events(spans: list[SpanRec], events: list[dict[str, Any]], *, max_events: int, max_list: int) -> None:
    """Hang every non-span log event on the innermost span holding its timestamp."""
    depth: dict[str, int] = {}
    for sp in spans:
        d, p = 0, sp.parent
        while p is not None:
            d, p = d + 1, p.parent
        depth[sp.key] = d
    for ev in events:
        if ev["event"] in _SPAN_EVENTS:
            continue
        holders = [s for s in spans if s.start <= ev["ts"] <= s.end] or [spans[0]]
        sp = max(holders, key=lambda s: (depth[s.key], -(s.end - s.start)))
        if len(sp.events) >= max_events:
            sp.dropped += 1
            continue
        sp.events.append({"timeUnixNano": nanos(ev["ts"]), "name": ev["event"],
                          "attributes": attributes(ev, max_list)})


def build_document(run: Path, *, run_id: str | None = None, service_name: str = DEFAULTS["service_name"],
                   max_events: int = DEFAULTS["max_events_per_span"],
                   max_list: int = DEFAULTS["max_list"]) -> dict[str, Any]:
    """The OTLP/JSON ``ExportTraceServiceRequest`` for a run dir or an events.jsonl file."""
    from ariadne.features._run_present_data import scrub
    from ariadne.features.timeline import events_path, load_events

    if max_events < 0 or max_list < 1:
        raise ValueError("max_events_per_span must be >= 0 and max_list >= 1")
    path = events_path(Path(run))
    events, bad = load_events(path)
    events.sort(key=lambda e: e["ts"])  # stable: equal timestamps keep log order
    run_name = path.parent.name if path.name == "events.jsonl" else path.stem
    rid = run_id or run_name
    spans = build_spans(events, run_name)
    attach_events(spans, events, max_events=max_events, max_list=max_list)
    tid = trace_id(rid)
    out_spans = []
    for sp in spans:
        rec: dict[str, Any] = {
            "traceId": tid, "spanId": span_id(rid, sp.key), "name": scrub(sp.name, 200),
            "kind": SPAN_KIND_INTERNAL, "startTimeUnixNano": nanos(sp.start), "endTimeUnixNano": nanos(sp.end),
            "attributes": attributes(sp.attrs, max_list), "events": sp.events,
            "status": {"code": sp.status, **({"message": sp.message} if sp.message else {})},
        }
        if sp.parent is not None:
            rec["parentSpanId"] = span_id(rid, sp.parent.key)
        if sp.dropped:
            rec["droppedEventsCount"] = sp.dropped
        out_spans.append(rec)
    start = next((e for e in events if e["event"] == "pipeline.start"), {})
    resource = {"service.name": scrub(service_name, 120), "ariadne.run.id": rid, "ariadne.run": run_name,
                "ariadne.spec": start.get("spec"), "ariadne.malformed_lines": bad,
                "telemetry.sdk.name": "ariadne", "telemetry.sdk.language": "python"}
    return {"resourceSpans": [{
        "resource": {"attributes": attributes({k: v for k, v in resource.items() if v is not None}, max_list)},
        "scopeSpans": [{"scope": {"name": SCOPE_NAME, "version": SCOPE_VERSION}, "spans": out_spans}],
    }]}


_VALUE_KEYS = frozenset({"stringValue", "boolValue", "intValue", "doubleValue", "arrayValue", "kvlistValue",
                         "bytesValue"})


def _check_value(v: Any, where: str, errors: list[str]) -> None:
    if not isinstance(v, dict) or len(v) != 1 or next(iter(v)) not in _VALUE_KEYS:
        errors.append(f"{where}: AnyValue must have exactly one of {sorted(_VALUE_KEYS)}")
        return
    k, x = next(iter(v.items()))
    ok = {"stringValue": isinstance(x, str), "boolValue": isinstance(x, bool),
          "intValue": (isinstance(x, str) and re.fullmatch(r"-?[0-9]+", x) is not None)
          or (isinstance(x, int) and not isinstance(x, bool)),
          "doubleValue": isinstance(x, (int, float)) and not isinstance(x, bool),
          "bytesValue": isinstance(x, str), "kvlistValue": isinstance(x, dict),
          "arrayValue": isinstance(x, dict) and isinstance(x.get("values", []), list)}[k]
    if not ok:
        errors.append(f"{where}: bad {k}")
    elif k == "arrayValue":
        for i, item in enumerate(x.get("values", [])):
            _check_value(item, f"{where}[{i}]", errors)


def _check_attrs(attrs: Any, where: str, errors: list[str]) -> None:
    if not isinstance(attrs, list):
        errors.append(f"{where}: attributes must be a list")
        return
    keys = set()
    for a in attrs:
        if not isinstance(a, dict) or not isinstance(a.get("key"), str) or "value" not in a:
            errors.append(f"{where}: attribute must be {{key, value}}")
            continue
        if a["key"] in keys:
            errors.append(f"{where}: duplicate attribute {a['key']!r}")
        keys.add(a["key"])
        _check_value(a["value"], f"{where}.{a['key']}", errors)


def _is_hex(s: Any, n: int) -> bool:
    return isinstance(s, str) and len(s) == n and bool(_HEX.match(s)) and s.strip("0") != ""


def _nano(s: Any) -> int | None:
    if isinstance(s, str):
        return int(s) if _DIGITS.fullmatch(s) else None
    return s if isinstance(s, int) and not isinstance(s, bool) and s >= 0 else None


def validate(doc: Any) -> list[str]:
    """Structural problems of an OTLP/JSON trace document (empty list = valid)."""
    errors: list[str] = []
    if not isinstance(doc, dict) or not isinstance(doc.get("resourceSpans"), list):
        return ["top level must be an object with a resourceSpans list"]
    ids: set[str] = set()
    parents: list[tuple[str, str]] = []
    n_spans = 0
    for ri, rs in enumerate(doc["resourceSpans"]):
        where = f"resourceSpans[{ri}]"
        if not isinstance(rs, dict) or not isinstance(rs.get("scopeSpans"), list):
            errors.append(f"{where}: needs a scopeSpans list")
            continue
        resource = rs.get("resource") or {}
        if not isinstance(resource, dict):
            errors.append(f"{where}.resource: must be an object")
        else:
            _check_attrs(resource.get("attributes", []), f"{where}.resource", errors)
        for si, ss in enumerate(rs["scopeSpans"]):
            w2 = f"{where}.scopeSpans[{si}]"
            if not isinstance(ss, dict) or not isinstance(ss.get("spans"), list):
                errors.append(f"{w2}: needs a spans list")
                continue
            for pi, sp in enumerate(ss["spans"]):
                n_spans += 1
                w3 = f"{w2}.spans[{pi}]"
                if not isinstance(sp, dict):
                    errors.append(f"{w3}: must be an object")
                    continue
                if not _is_hex(sp.get("traceId"), 32):
                    errors.append(f"{w3}: traceId must be 32 lowercase hex chars, not all zero")
                if not _is_hex(sp.get("spanId"), 16):
                    errors.append(f"{w3}: spanId must be 16 lowercase hex chars, not all zero")
                elif sp["spanId"] in ids:
                    errors.append(f"{w3}: duplicate spanId {sp['spanId']}")
                else:
                    ids.add(sp["spanId"])
                if sp.get("parentSpanId") not in (None, ""):
                    if not _is_hex(sp["parentSpanId"], 16):
                        errors.append(f"{w3}: parentSpanId must be 16 hex chars")
                    else:
                        parents.append((w3, sp["parentSpanId"]))
                if not isinstance(sp.get("name"), str) or not sp["name"]:
                    errors.append(f"{w3}: name must be a non-empty string")
                if sp.get("kind", 0) not in range(6):
                    errors.append(f"{w3}: kind must be 0..5")
                t_start, t_end = _nano(sp.get("startTimeUnixNano")), _nano(sp.get("endTimeUnixNano"))
                if t_start is None or t_end is None:
                    errors.append(f"{w3}: start/endTimeUnixNano must be non-negative integers (decimal strings)")
                elif t_end < t_start:
                    errors.append(f"{w3}: ends before it starts")
                _check_attrs(sp.get("attributes", []), w3, errors)
                events = sp.get("events", [])
                if not isinstance(events, list):
                    errors.append(f"{w3}: events must be a list")
                    events = []
                for ei, ev in enumerate(events):
                    if not isinstance(ev, dict) or _nano(ev.get("timeUnixNano")) is None or not isinstance(
                            ev.get("name"), str):
                        errors.append(f"{w3}.events[{ei}]: needs timeUnixNano and name")
                        continue
                    _check_attrs(ev.get("attributes", []), f"{w3}.events[{ei}]", errors)
                status = sp.get("status", {})
                if not isinstance(status, dict) or status.get("code", 0) not in (0, 1, 2):
                    errors.append(f"{w3}: status.code must be 0, 1 or 2")
    for w3, parent in parents:
        if parent not in ids:
            errors.append(f"{w3}: parentSpanId {parent} not in the document")
    if n_spans == 0:
        errors.append("document holds no spans")
    return errors


def summary(doc: dict[str, Any]) -> dict[str, Any]:
    spans = [sp for rs in doc["resourceSpans"] for ss in rs["scopeSpans"] for sp in ss["spans"]]
    root = next((sp for sp in spans if not sp.get("parentSpanId")), spans[0])
    return {"trace_id": root["traceId"], "spans": len(spans), "events": sum(len(sp.get("events", [])) for sp in spans),
            "dropped_events": sum(_nano(sp.get("droppedEventsCount", 0)) or 0 for sp in spans),
            "error_spans": sum(sp.get("status", {}).get("code") == STATUS_ERROR for sp in spans),
            "duration_s": round((int(root["endTimeUnixNano"]) - int(root["startTimeUnixNano"])) / 1e9, 3)}


def cmd_otlp_export(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._run_present_data import check_out

    if args.check:
        try:
            doc = json.loads(Path(args.check).read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{args.check} is not valid JSON: {e}") from e
        errors = validate(doc)
        _emit({"file": str(args.check), "valid": not errors, "errors": errors[:50], "n_errors": len(errors),
               **(summary(doc) if not errors else {})})
        return 0 if not errors else 1
    if args.run is None:
        raise ValueError("give --run (or --check FILE)")
    conf = feature_config(_config(args), "otlp-export", DEFAULTS)
    out = check_out(args.out, args.run if args.run.is_dir() else args.run.parent) \
        if args.out and str(args.out) != "-" else None
    doc = build_document(args.run, run_id=args.run_id, service_name=args.service_name or str(conf["service_name"]),
                         max_events=int(args.max_events if args.max_events is not None
                                        else conf["max_events_per_span"]),
                         max_list=int(conf["max_list"]))
    errors = validate(doc)
    if errors:
        _emit({"valid": False, "errors": errors[:50], "n_errors": len(errors)})
        return 1
    text = json.dumps(doc, separators=(",", ":"))
    if out is None:
        print(text)
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    _emit({"written": str(out), "valid": True, **summary(doc)})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("otlp-export", help="convert a run's events.jsonl into OTLP/JSON traces (validated)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, default=None, help="run directory (or its events.jsonl)")
    p.add_argument("--out", type=Path, default=None, help="write the OTLP/JSON here (default or '-': stdout)")
    p.add_argument("--run-id", default=None, help="id the trace/span ids derive from (default: run dir name)")
    p.add_argument("--service-name", default=None, help="resource service.name (default ariadne)")
    p.add_argument("--max-events", type=int, default=None, help="max span events per span (default 2000)")
    p.add_argument("--check", type=Path, default=None, help="validate an existing OTLP/JSON file and exit")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_otlp_export)
