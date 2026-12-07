"""Tests for ariadne.features.junit_export: JUnit XML export of a run's batch gate results."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features.junit_export import (BatchEvents, batch_time, build_junit, classify,
                                           group_batch_events, load_run, read_events, to_xml)

SECRET = "sk-ant-api03-" + "A" * 40


def _tr(passed: bool, duration: float, summary: str, new: list[str] | None = None) -> dict[str, Any]:
    return {"passed": passed, "returncode": 0 if passed else 1, "duration_s": duration, "summary": summary,
            "collected": 3, "n_passed": 3 if passed else 2, "n_failed": 0 if passed else 1, "n_errors": 0,
            "failed_ids": new or [], "tests_ran": True, "error": "", "gate": "green",
            "gate_passed": passed, "new_failures": new or []}


def _plan() -> dict[str, Any]:
    return {
        "spec": {"id": "a-to-b", "title": "A to B", "description": "", "source_api": ["a"], "target_api": ["b"]},
        "planner": "offline-rules",
        "notes": "baseline tests: 3 passed",
        "batches": [
            {"id": "b01", "risk": "low", "site_ids": ["m.py::f::1#2"], "status": "kept",
             "edits": [{"path": "m.py", "start_line": 2, "end_line": 2, "old_text": "x", "new_text": "y"}],
             "test_result": _tr(True, 1.5, "3 passed"), "notes": ""},
            {"id": "b02", "risk": "medium", "site_ids": ["n.py::g::1#3", "n.py::g::1#4"], "status": "rolled_back",
             "edits": [], "test_result": _tr(False, 2.25, "1 failed, 2 passed", ["t.py::test_g"]),
             "notes": "tests failed after batch (green gate): new failures: t.py::test_g"},
            {"id": "b03", "risk": "high", "site_ids": ["o.py::h::1#5"], "status": "skipped",
             "edits": [], "test_result": {}, "notes": "no edits for any site in batch"},
            {"id": "b04", "risk": "medium", "site_ids": ["p.py::k::1#1"], "status": "rolled_back",
             "edits": [], "test_result": {}, "notes": "EditConflict: lines moved"},
        ],
    }


def _events() -> list[dict[str, Any]]:
    return [
        {"ts": 1000.0, "event": "pipeline.start", "repo": "/r", "spec": "a-to-b", "dry_run": False},
        {"ts": 1001.0, "event": "act.tests", "duration_s": 0.8, "passed": True},
        {"ts": 1001.0, "event": "act.baseline", "passed": True, "summary": "3 passed", "failed_ids": [],
         "returncode": 0, "error": ""},
        {"ts": 1002.0, "event": "act.batch.start", "batch": "b01"},
        {"ts": 1002.1, "event": "act.edit.applied", "path": "m.py", "n_edits": 1},
        {"ts": 1003.6, "event": "act.tests", "duration_s": 1.5},
        {"ts": 1003.6, "event": "act.batch.kept", "batch": "b01"},
        {"ts": 1004.0, "event": "act.batch.start", "batch": "b02"},
        {"ts": 1004.1, "event": "act.edit.applied", "path": "n.py", "n_edits": 2},
        {"ts": 1006.5, "event": "act.batch.rolled_back", "batch": "b02", "stage": "tests", "reason": "x"},
        {"ts": 1007.0, "event": "act.batch.start", "batch": "b03"},
        {"ts": 1007.5, "event": "act.batch.skipped", "batch": "b03", "reason": "no edits"},
        {"ts": 1008.0, "event": "act.batch.start", "batch": "b04"},
        {"ts": 1008.1, "event": "act.edit.conflict", "path": "p.py", "reason": "lines moved"},
        {"ts": 1008.25, "event": "act.batch.rolled_back", "batch": "b04", "stage": "apply", "reason": "conflict"},
        {"ts": 1009.0, "event": "act.done", "kept": 1},
        {"ts": 1010.0, "event": "pipeline.done", "total_s": 10.0},
    ]


def _make_run(tmp_path: Path, plan: dict[str, Any] | None = None,
              events: list[dict[str, Any]] | None = None, extra_lines: str = "") -> Path:
    run = tmp_path / "run1"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps(plan or _plan()))
    lines = "\n".join(json.dumps(e) for e in (events if events is not None else _events()))
    (run / "events.jsonl").write_text(lines + "\n" + extra_lines)
    (run / "summary.json").write_text(json.dumps({"spec": "a-to-b", "repo": "/r", "sie_mode": "offline"}))
    return run


def _cases(root: ET.Element) -> dict[str, ET.Element]:
    return {c.find("properties/property[@name='batch']").get("value") if c.get("name") != "baseline"
            else "baseline": c for c in root.iter("testcase")}


def test_build_junit_counts_and_outcomes(tmp_path: Path) -> None:
    root, counts = build_junit(load_run(_make_run(tmp_path)))
    assert counts == {"tests": 4, "passed": 1, "failure": 1, "error": 1, "skipped": 1, "time_s": 4.5}
    suite = root.find("testsuite")
    assert suite.get("tests") == "4" and suite.get("failures") == "1" and suite.get("errors") == "1"
    assert suite.get("skipped") == "1" and suite.get("timestamp") == "1970-01-01T00:16:40"
    cases = _cases(root)
    assert cases["b01"].find("failure") is None and cases["b01"].find("skipped") is None
    fail = cases["b02"].find("failure")
    assert fail.get("type") == "TestGateFailure" and "t.py::test_g" in fail.text
    assert cases["b03"].find("skipped").get("message") == "no edits for any site in batch"
    assert cases["b04"].find("error").get("type") == "ApplyError"


def test_timings_from_test_result_and_events(tmp_path: Path) -> None:
    root, _ = build_junit(load_run(_make_run(tmp_path)))
    cases = _cases(root)
    assert cases["b01"].get("time") == "1.500"
    assert cases["b02"].get("time") == "2.250"
    assert cases["b04"].get("time") == "0.250"  # no test_result: wall time from events
    wall = cases["b02"].find("properties/property[@name='wall_s']").get("value")
    assert wall == "2.500"


def test_batch_time_falls_back_to_act_tests_event() -> None:
    ev = BatchEvents(start_ts=1.0, end_ts=9.0, tests=[{"duration_s": 3.0}])
    assert batch_time({"test_result": {}}, ev) == 3.0
    assert batch_time({"test_result": {}}, BatchEvents(start_ts=1.0, end_ts=4.0)) == 3.0
    assert batch_time({}, None) == 0.0


def test_system_out_and_properties(tmp_path: Path) -> None:
    root, _ = build_junit(load_run(_make_run(tmp_path)))
    cases = _cases(root)
    out = cases["b02"].find("system-out").text
    assert "files touched: n.py" in out and "n.py::g::1#4" in out and "new_failures:" in out
    assert "act.edit.conflict: p.py lines moved" in cases["b04"].find("system-out").text
    props = {p.get("name"): p.get("value") for p in root.find("testsuite/properties")}
    assert props["spec"] == "a-to-b" and props["planner"] == "offline-rules" and props["pipeline_total_s"] == "10.0"


def test_classify_variants() -> None:
    assert classify({"status": "pending"}, None) == ("skipped", "NotExecuted")
    assert classify({"status": "skipped"}, BatchEvents(outcome={"event": "act.batch.blocked"})) == \
        ("skipped", "GuardBlocked")
    assert classify({"status": "rolled_back"}, BatchEvents(outcome={"event": "act.batch.error"})) == \
        ("error", "BatchCrash")
    assert classify({"status": "rolled_back", "test_result": {"passed": False}}, None) == \
        ("failure", "TestGateFailure")


def test_baseline_testcase_optional(tmp_path: Path) -> None:
    run = load_run(_make_run(tmp_path))
    root, counts = build_junit(run, include_baseline=True)
    assert counts["tests"] == 5 and counts["passed"] == 2
    base = _cases(root)["baseline"]
    assert base.get("time") == "0.800" and base.find("failure") is None


def test_redacts_secrets_and_strips_illegal_chars(tmp_path: Path) -> None:
    plan = _plan()
    plan["batches"][1]["notes"] = f"failed with token {SECRET} \x07bell"
    xml = to_xml(build_junit(load_run(_make_run(tmp_path, plan=plan)))[0])
    assert SECRET not in xml and "\x07" not in xml
    ET.fromstring(xml.encode())  # still well-formed


def test_read_events_skips_corrupt_lines(tmp_path: Path) -> None:
    run = _make_run(tmp_path, extra_lines='{"ts": 1, "event": "act.batch.st\nnot json\n[1,2]\n')
    events = read_events(run / "events.jsonl")
    assert len(events) == len(_events())
    assert set(group_batch_events(events)) == {"b01", "b02", "b03", "b04"}


def test_dry_run_plan_without_events(tmp_path: Path) -> None:
    plan = _plan()
    for b in plan["batches"]:
        b.update(status="pending", test_result={}, notes="")
    run = _make_run(tmp_path, plan=plan, events=[])
    root, counts = build_junit(load_run(run))
    assert counts["skipped"] == 4 and root.find("testsuite").get("timestamp") is None
    assert all(c.find("skipped").get("type") == "NotExecuted" for c in root.iter("testcase"))


def test_load_run_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        load_run(tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no plan.json"):
        load_run(tmp_path / "empty")
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "plan.json").write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_run(bad)


def test_suite_prefix_from_config(tmp_path: Path) -> None:
    cfg = {"features": {"junit-export": {"suite_prefix": "ci"}}}
    root, _ = build_junit(load_run(_make_run(tmp_path)), cfg=cfg)
    assert all(c.get("classname").startswith("ci.a-to-b.") for c in root.iter("testcase"))


def test_cli_stdout_xml(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["junit", "--run", str(_make_run(tmp_path))])
    assert rc == 0
    root = ET.fromstring(capsys.readouterr().out.encode())
    assert root.tag == "testsuites" and root.get("tests") == "4"


def test_cli_out_file_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    out = tmp_path / "reports" / "junit.xml"
    rc = main(["junit", "--run", str(run), "--out", str(out), "--strict", "--baseline"])
    assert rc == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["failure"] == 1 and summary["error"] == 1 and summary["ok"] is False
    assert ET.parse(out).getroot().find("testsuite").get("tests") == "5"


def test_cli_strict_green_run_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan = _plan()
    plan["batches"] = plan["batches"][:1]
    rc = main(["junit", "--run", str(_make_run(tmp_path, plan=plan)), "--out", str(tmp_path / "j.xml"),
               "--strict"])
    assert rc == 0 and json.loads(capsys.readouterr().out)["ok"] is True


def test_cli_bad_run_dir_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["junit", "--run", str(tmp_path / "missing")]) == 2
    assert "run directory not found" in capsys.readouterr().err


def test_lone_surrogates_and_non_string_failures_still_export(tmp_path: Path) -> None:
    plan = _plan()
    plan["batches"][1]["notes"] = "broken \ud83d half emoji"     # JSON "\ud83d" decodes to a lone surrogate
    plan["batches"][1]["test_result"]["new_failures"] = ["t::a", 42]
    xml = to_xml(build_junit(load_run(_make_run(tmp_path, plan=plan)))[0])
    ET.fromstring(xml.encode("utf-8"))   # used to raise UnicodeEncodeError (and TypeError on the int)
    assert "42" in xml
