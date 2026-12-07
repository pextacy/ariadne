"""Tests for the ``trace-export`` command (ariadne/features/trace_export.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import trace_export as te

T0 = 1_800_000_000.0
SECRET = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"


def _ev(dt: float, event: str, **kw: Any) -> dict[str, Any]:
    return {"ts": T0 + dt, "event": event, **kw}


EVENTS = [
    _ev(0.0, "pipeline.start", spec="a-to-b", dry_run=False),
    _ev(0.0, "pipeline.stage.start", stage="index"),
    _ev(0.5, "sie.encode", mode="offline", model="m", n=4, ms=200.0),
    _ev(1.0, "pipeline.stage", stage="index", seconds=1.0, ok=True),
    _ev(1.0, "pipeline.stage.start", stage="extract"),
    _ev(1.2, "extract.chunk", outcome="confirmed"),
    _ev(1.3, "extract.chunk", outcome="rejected"),
    _ev(1.4, "extract.chunk", outcome="confirmed"),
    _ev(1.5, "pipeline.stage", stage="extract", seconds=0.5, ok=True),
    _ev(1.5, "pipeline.stage.start", stage="act"),
    _ev(1.6, "guard.decision", kind="command", allowed=True, subject=f"git push --token {SECRET}"),
    _ev(1.7, "guard.run", subject="git checkout -b x", returncode=0, duration_s=0.05),
    _ev(2.0, "act.batch.start", batch="b01", risk="low", n_sites=2),
    _ev(2.1, "act.edit.applied", path="a.py", n_edits=1, site_ids=["a.py#1"]),
    _ev(5.0, "act.tests", passed=True, duration_s=2.8, summary="3 passed"),
    _ev(5.0, "act.batch.kept", batch="b01", gate="green"),
    _ev(5.1, "act.batch.start", batch="b02", risk="high", n_sites=3),
    _ev(5.2, "guard.decision", kind="command", allowed=False, subject="rm -rf /"),
    _ev(5.3, "act.batch.rolled_back", batch="b02", reason="tests failed"),
    _ev(5.4, "act.batch.start", batch="b03", risk="high", n_sites=1),
    _ev(5.4, "act.batch.skipped", batch="b03", reason="no edits"),
    _ev(6.0, "act.tests", passed=False, duration_s=9.0, summary="1 failed"),  # longer than act's remainder
    _ev(6.0, "pipeline.stage", stage="act", seconds=4.5, ok=True),
    _ev(6.1, "pipeline.done", total_s=6.1, ok=True, dry_run=False),
]


def _run(tmp_path: Path, events: list[dict[str, Any]] = EVENTS, extra: str = "") -> Path:
    run = tmp_path / "run-1"
    run.mkdir(parents=True)
    lines = [json.dumps(e) for e in events]
    (run / "events.jsonl").write_text("\n".join(lines) + "\n" + extra)
    return run


def _spans(trace: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in trace["traceEvents"] if e["ph"] == "X"]


def _by_name(trace: dict[str, Any], name: str) -> dict[str, Any]:
    return next(e for e in trace["traceEvents"] if e.get("name") == name)


def test_pipeline_stage_and_batch_spans(tmp_path: Path) -> None:
    trace = te.build_trace(_run(tmp_path))
    pipe = _by_name(trace, "pipeline")
    assert pipe["ts"] == 0 and pipe["dur"] == 6_100_000 and pipe["args"]["finished"] is True
    index = _by_name(trace, "stage index")
    assert (index["ts"], index["dur"]) == (0, 1_000_000) and index["args"]["ok"] is True
    b01 = _by_name(trace, "batch b01 (kept)")
    assert (b01["ts"], b01["dur"]) == (2_000_000, 3_000_000) and b01["args"]["risk"] == "low"
    assert _by_name(trace, "batch b02 (rolled_back)")["args"]["reason"] == "tests failed"
    assert _by_name(trace, "batch b03 (skipped)")["dur"] == 0


def test_timed_calls_end_at_their_timestamp(tmp_path: Path) -> None:
    trace = te.build_trace(_run(tmp_path))
    sie = _by_name(trace, "sie.encode (offline)")
    assert (sie["ts"], sie["dur"], sie["cat"]) == (300_000, 200_000, "sie")
    assert sie["args"]["model"] == "m" and sie["args"]["n"] == 4
    tests = _by_name(trace, "tests passed")
    assert (tests["ts"], tests["dur"]) == (2_200_000, 2_800_000)
    assert _by_name(trace, "run: git checkout -b x")["cat"] == "guard"


def test_spans_nest_properly_and_overlong_children_are_clamped(tmp_path: Path) -> None:
    trace = te.build_trace(_run(tmp_path))
    failed = _by_name(trace, "tests FAILED")
    act = _by_name(trace, "stage act")
    assert failed["ts"] >= act["ts"] and failed["ts"] + failed["dur"] <= act["ts"] + act["dur"]
    assert failed["args"]["clamped_start_us"] == 4_500_000  # 9 s logged, act began 4.5 s before
    stack: list[int] = []
    for s in sorted(_spans(trace), key=lambda s: (s["ts"], -s["dur"])):
        while stack and stack[-1] <= s["ts"]:
            stack.pop()
        assert not stack or s["ts"] + s["dur"] <= stack[-1]
        stack.append(s["ts"] + s["dur"])


def test_instants_and_redaction(tmp_path: Path) -> None:
    trace = te.build_trace(_run(tmp_path))
    names = [e["name"] for e in trace["traceEvents"] if e["ph"] == "i"]
    assert names == ["guard allow command", "act.edit.applied", "guard BLOCK command"]
    assert all(e["s"] == "t" for e in trace["traceEvents"] if e["ph"] == "i")
    assert SECRET not in json.dumps(trace)


def test_counters_accumulate(tmp_path: Path) -> None:
    trace = te.build_trace(_run(tmp_path))
    sites = [e["args"] for e in trace["traceEvents"] if e["ph"] == "C" and e["name"] == "sites processed"]
    assert sites[-1] == {"applied": 2, "rolled_back": 3, "skipped": 1}
    chunks = [e["args"] for e in trace["traceEvents"] if e["ph"] == "C" and e["name"] == "extract chunks"]
    assert chunks[-1] == {"confirmed": 2, "rejected": 1}


def test_unfinished_run_and_malformed_lines(tmp_path: Path) -> None:
    events = EVENTS[:14]  # stops inside batch b01 and stage act
    trace = te.build_trace(_run(tmp_path, events, extra="not json\n[1]\n"))
    assert trace["otherData"]["malformed_lines"] == 2
    assert _by_name(trace, "pipeline")["args"]["finished"] is False
    assert _by_name(trace, "stage act")["args"]["unfinished"] is True
    assert _by_name(trace, "batch b01 (unfinished)")["args"]["outcome"] == "unfinished"


def test_min_ms_drops_short_calls(tmp_path: Path) -> None:
    trace = te.build_trace(_run(tmp_path), min_ms=500)
    names = {e["name"] for e in _spans(trace)}
    assert "sie.encode (offline)" not in names and "tests passed" in names
    with pytest.raises(ValueError):
        te.build_trace(_run(tmp_path / "x"), min_ms=-1)


def test_event_args_shapes() -> None:
    args = te.event_args({"ts": 1, "event": "e", "n": 3, "ok": None, "items": list(range(15)),
                          "usage": {"a": 1}, "text": "line\nbreak"})
    assert "ts" not in args and "event" not in args
    assert args["items"][-1] == "... 5 more" and len(args["items"]) == 11
    assert args["usage"] == '{"a": 1}' and args["text"] == "line break"


def test_cli_stdout_out_file_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run(tmp_path)
    assert main(["trace-export", "--run", str(run / "events.jsonl")]) == 0
    trace = json.loads(capsys.readouterr().out)
    assert trace["displayTimeUnit"] == "ms" and trace["otherData"]["run"] == "run-1"
    out = tmp_path / "o" / "t.json"
    assert main(["trace-export", "--run", str(run), "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["phases"]["M"] == 2 and summary["n_log_events"] == len(EVENTS)
    assert json.loads(out.read_text())["traceEvents"]
    assert main(["trace-export", "--run", str(tmp_path / "missing")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "events.jsonl").write_text("garbage\n")
    assert main(["trace-export", "--run", str(empty)]) == 2


def test_infinite_and_nan_values_do_not_break_the_trace(tmp_path: Path) -> None:
    events = [_ev(0, "pipeline.start"), _ev(1, "sie.encode", ms=1.0, score=float("nan")),
              _ev(2, "act.tests", duration_s=float("inf"), passed=True), _ev(3, "pipeline.done", ok=True)]
    run = tmp_path / "r"
    run.mkdir()
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    trace = te.build_trace(run)
    text = json.dumps(trace, allow_nan=False)  # strict JSON: no NaN/Infinity literals
    assert "tests passed" not in text  # an infinite duration is not a span
    assert any(e.get("args", {}).get("score") == "nan" for e in trace["traceEvents"])


def test_out_refuses_to_overwrite_the_events_file(tmp_path: Path) -> None:
    run = _run(tmp_path)
    before = (run / "events.jsonl").read_text()
    assert main(["trace-export", "--run", str(run), "--out", str(run / "events.jsonl")]) == 2
    assert (run / "events.jsonl").read_text() == before
