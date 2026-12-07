"""Tests for the ``otlp-export`` feature (ariadne/features/otlp_export.py). Offline, tmp_path only."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import otlp_export as ox

from _support import make_run, T0
FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"


def _doc(run: Path, **kw: object) -> dict:
    return ox.build_document(run, **kw)  # type: ignore[arg-type]


def _spans(doc: dict) -> list[dict]:
    return doc["resourceSpans"][0]["scopeSpans"][0]["spans"]


def _by_name(doc: dict) -> dict[str, dict]:
    return {sp["name"]: sp for sp in _spans(doc)}


def _attr(items: list[dict], key: str) -> object:
    for a in items:
        if a["key"] == key:
            return next(iter(a["value"].values()))
    raise KeyError(key)


def test_document_shape_and_valid(tmp_path: Path) -> None:
    doc = _doc(make_run(tmp_path))
    assert ox.validate(doc) == []
    rs = doc["resourceSpans"][0]
    assert _attr(rs["resource"]["attributes"], "service.name") == "ariadne"
    assert _attr(rs["resource"]["attributes"], "ariadne.spec") == "a-to-b"
    assert rs["scopeSpans"][0]["scope"] == {"name": ox.SCOPE_NAME, "version": ox.SCOPE_VERSION}


def test_deterministic_ids(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    a, b = _doc(run), _doc(run)
    assert a == b
    spans = _spans(a)
    assert {sp["traceId"] for sp in spans} == {ox.trace_id("run-a")}
    root = _by_name(a)["ariadne.pipeline"]
    assert root["spanId"] == ox.span_id("run-a", "pipeline") and "parentSpanId" not in root
    other = _doc(run, run_id="custom")
    assert _spans(other)[0]["traceId"] == ox.trace_id("custom") != ox.trace_id("run-a")


def test_id_formats() -> None:
    assert len(ox.trace_id("x")) == 32 and len(ox.span_id("x", "k")) == 16
    assert ox.trace_id("x") != ox.trace_id("y") and ox.span_id("x", "a") != ox.span_id("x", "b")
    int(ox.trace_id("x"), 16)


def test_span_tree(tmp_path: Path) -> None:
    named = _by_name(_doc(make_run(tmp_path)))
    root = named["ariadne.pipeline"]
    act, index = named["ariadne.stage act"], named["ariadne.stage index"]
    assert act["parentSpanId"] == root["spanId"] and index["parentSpanId"] == root["spanId"]
    for b in ("b01", "b02", "b03"):
        assert named[f"ariadne.batch {b}"]["parentSpanId"] == act["spanId"]
    assert int(act["startTimeUnixNano"]) <= int(named["ariadne.batch b01"]["startTimeUnixNano"])
    assert int(root["endTimeUnixNano"]) >= int(act["endTimeUnixNano"])
    assert index["startTimeUnixNano"] == ox.nanos(T0 + 0.1) and index["endTimeUnixNano"] == ox.nanos(T0 + 1.1)


def test_statuses(tmp_path: Path) -> None:
    named = _by_name(_doc(make_run(tmp_path)))
    assert named["ariadne.pipeline"]["status"] == {"code": ox.STATUS_OK}
    assert named["ariadne.batch b01"]["status"] == {"code": ox.STATUS_OK}
    rb = named["ariadne.batch b02"]["status"]
    assert rb["code"] == ox.STATUS_ERROR and "tests failed" in rb["message"]
    assert _attr(named["ariadne.batch b02"]["attributes"], "ariadne.outcome") == "rolled_back"
    assert _attr(named["ariadne.stage index"]["attributes"], "ariadne.seconds") == 1.0
    assert _attr(named["ariadne.stage index"]["attributes"], "ariadne.n_chunks") == "10"


def test_events_attached_to_innermost_span(tmp_path: Path) -> None:
    named = _by_name(_doc(make_run(tmp_path, blocked=1)))
    index_events = [e["name"] for e in named["ariadne.stage index"]["events"]]
    assert "sie.encode" in index_events
    act_events = [e["name"] for e in named["ariadne.stage act"]["events"]]
    assert act_events.count("guard.decision") == 2 and "act.tests" in act_events  # baseline test run
    assert [e["name"] for e in named["ariadne.batch b01"]["events"]] == ["act.tests"]
    assert [e["name"] for e in named["ariadne.batch b02"]["events"]] == ["act.tests"]
    root_events = [e["name"] for e in named["ariadne.pipeline"]["events"]]
    assert "sie.mode" in root_events
    span_types = {"pipeline.start", "pipeline.done", "pipeline.stage", "act.batch.kept"}
    assert not any(e["name"] in span_types for sp in named.values() for e in sp["events"])


def test_event_attributes(tmp_path: Path) -> None:
    named = _by_name(_doc(make_run(tmp_path)))
    enc = next(e for e in named["ariadne.stage index"]["events"] if e["name"] == "sie.encode")
    assert enc["timeUnixNano"] == ox.nanos(T0 + 0.2)
    assert _attr(enc["attributes"], "n") == "4"
    assert _attr(enc["attributes"], "ms") == 3.5
    assert _attr(enc["attributes"], "kinds") == {"values": [{"stringValue": "dense"}]}


def test_any_value_mapping() -> None:
    assert ox.any_value(True) == {"boolValue": True}
    assert ox.any_value(7) == {"intValue": "7"}
    assert ox.any_value(2 ** 70) == {"stringValue": str(2 ** 70)}
    assert ox.any_value(1.5) == {"doubleValue": 1.5}
    assert ox.any_value(float("nan")) == {"stringValue": "nan"}
    assert ox.any_value({"b": 1, "a": 2}) == {"stringValue": '{"a": 2, "b": 1}'}
    capped = ox.any_value(list(range(30)), 5)["arrayValue"]["values"]
    assert len(capped) == 6 and capped[-1] == {"stringValue": "... 25 more"}
    assert ox.any_value([{"x": 1}]) == {"arrayValue": {"values": [{"stringValue": '{"x": 1}'}]}}


def test_nanos() -> None:
    assert ox.nanos(1.5) == "1500000000"
    assert ox.nanos(T0 + 0.123456) == str(int(round((T0 + 0.123456) * 1e6)) * 1000)


def test_unfinished_run(tmp_path: Path) -> None:
    run = make_run(tmp_path, finished=False)
    lines = (run / "events.jsonl").read_text().splitlines()
    (run / "events.jsonl").write_text("\n".join(lines[:-1]) + "\n")  # drop the act stage end too
    doc = _doc(run)
    assert ox.validate(doc) == []
    named = _by_name(doc)
    assert named["ariadne.pipeline"]["status"]["code"] == ox.STATUS_ERROR
    assert named["ariadne.stage act"]["status"] == {"code": ox.STATUS_ERROR, "message": "stage did not finish"}


def test_stage_end_without_start(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    evs = [{"ts": T0, "event": "pipeline.start", "spec": "s"},
           {"ts": T0 + 5, "event": "pipeline.stage", "stage": "plan", "seconds": 2.0, "ok": False, "error": "boom"},
           {"ts": T0 + 6, "event": "pipeline.done", "ok": False, "error": "boom"}]
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
    doc = _doc(run)
    assert ox.validate(doc) == []
    plan = _by_name(doc)["ariadne.stage plan"]
    assert plan["startTimeUnixNano"] == ox.nanos(T0 + 3) and plan["status"]["code"] == ox.STATUS_ERROR
    assert _by_name(doc)["ariadne.pipeline"]["status"] == {"code": ox.STATUS_ERROR, "message": "boom"}


def test_max_events_drops(tmp_path: Path) -> None:
    doc = _doc(make_run(tmp_path, blocked=3), max_events=1)
    act = _by_name(doc)["ariadne.stage act"]
    assert len(act["events"]) == 1 and act["droppedEventsCount"] >= 3
    assert ox.validate(doc) == []


def test_redaction(tmp_path: Path) -> None:
    run = make_run(tmp_path, extra_reason=f" key {FAKE_KEY}", repo=str(Path.home() / "src" / "t"))
    text = json.dumps(_doc(run))
    assert FAKE_KEY not in text
    assert str(Path.home()) not in text and "~/src/t" in text


def test_validate_catches_problems(tmp_path: Path) -> None:
    good = _doc(make_run(tmp_path))
    assert ox.validate([]) and ox.validate({"resourceSpans": []}) == ["document holds no spans"]
    cases = []
    d = copy.deepcopy(good)
    _spans(d)[0]["traceId"] = "XYZ"
    cases.append(("traceId", d))
    d = copy.deepcopy(good)
    _spans(d)[1]["spanId"] = _spans(d)[0]["spanId"]
    cases.append(("duplicate spanId", d))
    d = copy.deepcopy(good)
    _spans(d)[1]["parentSpanId"] = "0123456789abcdef"
    cases.append(("not in the document", d))
    d = copy.deepcopy(good)
    _spans(d)[1]["endTimeUnixNano"] = "1"
    cases.append(("ends before it starts", d))
    d = copy.deepcopy(good)
    _spans(d)[1]["attributes"].append({"key": "x", "value": {"intValue": "abc"}})
    cases.append(("bad intValue", d))
    d = copy.deepcopy(good)
    _spans(d)[1]["attributes"].append({"key": "y", "value": {"stringValue": "a", "boolValue": True}})
    cases.append(("exactly one", d))
    d = copy.deepcopy(good)
    _spans(d)[0]["startTimeUnixNano"] = 1.5
    cases.append(("non-negative integers", d))
    d = copy.deepcopy(good)
    _spans(d)[0]["spanId"] = "0" * 16
    cases.append(("spanId must be", d))
    d = copy.deepcopy(good)
    _spans(d)[0]["status"] = {"code": 7}
    cases.append(("status.code", d))
    for needle, doc in cases:
        errs = ox.validate(doc)
        assert any(needle in e for e in errs), (needle, errs)


def test_cli_stdout_and_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["otlp-export", "--run", str(run)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert ox.validate(doc) == []
    out = tmp_path / "o" / "t.json"
    assert main(["otlp-export", "--run", str(run / "events.jsonl"), "--out", str(out),
                 "--service-name", "ci"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["valid"] is True and info["spans"] == 6 and info["error_spans"] == 1
    written = json.loads(out.read_text())
    assert [sp["spanId"] for sp in _spans(written)] == [sp["spanId"] for sp in _spans(doc)]
    assert _attr(written["resourceSpans"][0]["resource"]["attributes"], "service.name") == "ci"


def test_check_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_doc(make_run(tmp_path))))
    assert main(["otlp-export", "--check", str(good)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": "x"}]}]}]}))
    assert main(["otlp-export", "--check", str(bad)]) == 1
    assert json.loads(capsys.readouterr().out)["n_errors"] > 0
    junk = tmp_path / "junk.json"
    junk.write_text("{nope")
    assert main(["otlp-export", "--check", str(junk)]) == 2


def test_bad_inputs(tmp_path: Path) -> None:
    assert main(["otlp-export"]) == 2
    assert main(["otlp-export", "--run", str(tmp_path / "missing")]) == 2
    empty = tmp_path / "e"
    empty.mkdir()
    (empty / "events.jsonl").write_text("garbage\n")
    assert main(["otlp-export", "--run", str(empty)]) == 2
    run = make_run(tmp_path)
    assert main(["otlp-export", "--run", str(run), "--out", str(run / "events.jsonl")]) == 2
    assert main(["otlp-export", "--run", str(run), "--max-events", "-1"]) == 2


def test_dry_run_trace(tmp_path: Path) -> None:
    doc = _doc(make_run(tmp_path, dry_run=True))
    assert ox.validate(doc) == []
    assert sorted(_by_name(doc)) == ["ariadne.pipeline", "ariadne.stage index"]


def test_stage_end_with_nan_seconds_still_exports(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    (run / "events.jsonl").write_text(
        '{"ts": 100.0, "event": "pipeline.start"}\n'
        '{"ts": 101.0, "event": "pipeline.stage", "stage": "index", "seconds": NaN}\n'
        '{"ts": 102.0, "event": "pipeline.done", "ok": true}\n')
    doc = ox.build_document(run)
    assert ox.validate(doc) == []


@pytest.mark.parametrize("bad", [
    {"resourceSpans": [{"resource": "x", "scopeSpans": []}]},
    {"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": "1" * 32, "spanId": "1" * 16, "name": "n",
                                                    "startTimeUnixNano": "²", "endTimeUnixNano": "1",
                                                    "events": 5}]}]}]},
])
def test_validate_reports_malformed_documents_instead_of_crashing(bad: dict) -> None:
    assert ox.validate(bad)
