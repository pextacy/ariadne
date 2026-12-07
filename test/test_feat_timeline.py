"""Tests for ariadne.features.timeline (events.jsonl analysis). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import timeline as tl

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"
T0 = 1_800_000_000.0


def _ev(dt: float, name: str, **fields) -> dict:
    return {"ts": T0 + dt, "event": name, **fields}


def _events() -> list[dict]:
    return [
        _ev(0.0, "pipeline.start", spec="demo", dry_run=False, requested_mode="offline"),
        _ev(0.0, "sie.mode", mode="offline"),
        _ev(0.0, "planner.init", mode="offline-rules"),
        _ev(0.0, "pipeline.stage.start", stage="index"),
        _ev(0.5, "sie.encode", mode="offline", model="m1", n=10, ms=10.0),
        _ev(0.6, "sie.encode", mode="live", model="m2", n=5, ms=30.0),
        _ev(0.7, "sie.encode", mode="mixed", model="m2", n=5, ms=20.0, offline_items=2),
        _ev(1.0, "pipeline.stage", stage="index", seconds=1.0, ok=True, n_chunks=3),
        _ev(1.0, "pipeline.stage.start", stage="act"),
        _ev(1.1, "sie.guard", mode="offline", model="rules", n=1, ms=0.1),
        _ev(1.1, "guard.decision", kind="command", allowed=True, policy="offline", reasons=["allow-list"],
            subject="pytest -q"),
        _ev(1.2, "guard.decision", kind="command", allowed=False, policy="offline", reasons=["destructive"],
            subject=f"curl -H {FAKE_KEY} x"),
        _ev(3.2, "guard.run", subject="pytest -q", returncode=0, duration_s=2.0),
        _ev(3.2, "act.tests", passed=True, returncode=0, duration_s=2.0, summary="3 passed"),
        _ev(3.3, "act.batch.start", batch="b01"),
        _ev(5.3, "act.tests", passed=False, returncode=1, duration_s=2.0, n_failed=1, summary="1 failed"),
        _ev(5.3, "act.batch.rolled_back", batch="b01"),
        _ev(5.4, "act.batch.start", batch="b02"),
        _ev(5.4, "act.batch.skipped", batch="b02"),
        # 30 s of silence that no duration explains (e.g. the laptop slept)
        _ev(35.4, "act.batch.start", batch="b03"),
        _ev(35.5, "act.batch.kept", batch="b03"),
        _ev(35.5, "pipeline.stage", stage="act", seconds=4.5, ok=True),
        _ev(35.6, "pipeline.done", total_s=5.6, ok=True),
    ]


def _write_run(tmp_path: Path, events: list[dict], extra_lines: list[str] | None = None) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    lines = [json.dumps(e) for e in events] + (extra_lines or [])
    (run / "events.jsonl").write_text("\n".join(lines) + "\n")
    return run


def test_percentile_and_duration_helpers() -> None:
    assert tl.percentile([1.0], 99) == 1.0
    assert tl.percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
    assert tl.percentile([4.0, 1.0, 3.0, 2.0], 100) == 4.0
    with pytest.raises(ValueError):
        tl.percentile([], 50)
    assert tl.event_duration({"ms": 250}) == pytest.approx(0.25)
    assert tl.event_duration({"duration_s": 2, "ms": 9}) == 2.0
    assert tl.event_duration({"seconds": True}) is None
    assert tl.event_duration({}) is None


def test_stages_and_run_info(tmp_path: Path) -> None:
    res = tl.analyse(_write_run(tmp_path, _events()))
    stages = {s["stage"]: s for s in res["stages"]}
    assert list(stages) == ["index", "act"]
    assert stages["index"]["seconds"] == 1.0 and stages["index"]["status"] == "ok"
    assert stages["index"]["info"] == {"n_chunks": 3}
    assert stages["act"]["wall_s"] == pytest.approx(34.5)
    run = res["run"]
    assert run["spec"] == "demo" and run["finished"] and run["ok"]
    assert run["wall_s"] == pytest.approx(35.6) and run["clock_drift_s"] == pytest.approx(30.0)


def test_sie_stats_per_capability(tmp_path: Path) -> None:
    sie = tl.analyse(_write_run(tmp_path, _events()))["sie"]
    assert set(sie) == {"encode", "guard"}
    enc = sie["encode"]
    assert (enc["calls"], enc["items"], enc["live"], enc["offline"], enc["mixed"]) == (3, 20, 1, 1, 1)
    assert enc["fallbacks"] == 1 and enc["models"] == ["m1", "m2"]
    assert enc["total_ms"] == 60.0 and enc["p50_ms"] == 20.0 and enc["max_ms"] == 30.0


def test_guard_summary_redacts_secrets(tmp_path: Path) -> None:
    res = tl.analyse(_write_run(tmp_path, _events()))
    g = res["guard"]
    assert (g["decisions"], g["allowed"], g["blocked"], g["runs"]) == (2, 1, 1, 1)
    assert g["by_kind"] == {"command": 2}
    assert FAKE_KEY not in json.dumps(res)
    assert "[REDACTED]" in g["blocked_subjects"][0]["subject"]


def test_tests_batches_slowest_and_gaps(tmp_path: Path) -> None:
    res = tl.analyse(_write_run(tmp_path, _events()), gap_threshold_s=5.0, top=3)
    t = res["tests"]
    assert [r["batch"] for r in t["items"]] == ["baseline", "b01"]
    assert (t["passed"], t["failed"], t["total_s"]) == (1, 1, 4.0)
    assert res["batches"] == {"started": 3, "kept": 1, "rolled_back": 1, "skipped": 1,
                              "rolled_back_batches": ["b01"]}
    assert len(res["slowest"]) == 3 and res["slowest"][0]["seconds"] == 2.0
    assert all(e["event"] not in ("pipeline.stage", "pipeline.done") for e in res["slowest"])
    # the 2 s gaps before the test events are explained by their durations; only the 30 s silence is left
    assert len(res["gaps"]) == 1
    gap = res["gaps"][0]
    assert gap["before"] == "act.batch.start" and gap["unexplained_s"] == pytest.approx(30.0)
    assert any("unexplained gap" in p for p in tl.problems(res))


def test_unfinished_and_failed_stages_and_bad_lines(tmp_path: Path) -> None:
    events = [
        _ev(0, "pipeline.stage.start", stage="index"),
        _ev(1, "pipeline.stage", stage="index", seconds=1.0, ok=False),
        _ev(1, "pipeline.stage.start", stage="act"),
        _ev(4, "act.batch.start", batch="b01"),
    ]
    res = tl.analyse(_write_run(tmp_path, events, ["{not json", "[1, 2]", '{"event": "x"}']))
    assert res["n_bad_lines"] == 3
    status = {s["stage"]: s["status"] for s in res["stages"]}
    assert status == {"index": "failed", "act": "unfinished"}
    act = next(s for s in res["stages"] if s["stage"] == "act")
    assert act["wall_s"] == pytest.approx(3.0) and act["seconds"] is None
    probs = tl.problems(res)
    assert "stage index failed" in probs and "stage act unfinished" in probs
    assert any("did not finish" in p for p in probs)
    assert any(">" in line for line in res["gantt"]) and any("x" in line.split("|")[1] for line in res["gantt"][:2])


def test_gantt_scaling() -> None:
    stages = [{"stage": "a", "start_s": 0.0, "wall_s": 5.0, "seconds": 5.0, "status": "ok"},
              {"stage": "bb", "start_s": 5.0, "wall_s": 5.0, "seconds": 5.0, "status": "ok"}]
    lines = tl.gantt(stages, 10.0, 20)
    bar_a = lines[0].split("|")[1]
    bar_b = lines[1].split("|")[1]
    assert len(bar_a) == 20 and bar_a == "#" * 10 + " " * 10
    assert bar_b == " " * 10 + "#" * 10
    assert lines[2].strip().startswith("+") and "10.0s" in lines[3]
    assert tl.gantt([], 1.0, 20) == []


def test_bad_input(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        tl.analyse(tmp_path / "missing")
    empty = tmp_path / "events.jsonl"
    empty.write_text("\n")
    with pytest.raises(ValueError):
        tl.analyse(empty)
    run = _write_run(tmp_path, _events())
    with pytest.raises(ValueError):
        tl.analyse(run, top=0)


def test_cli_json_and_events_file_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _write_run(tmp_path, _events())
    assert main(["timeline", "--run", str(run / "events.jsonl")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["run"]["n_events"] == len(_events()) and out["problems"]
    assert FAKE_KEY not in json.dumps(out)


def test_cli_text_check_and_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _write_run(tmp_path, _events())
    assert main(["timeline", "--run", str(run), "--format", "text", "--check"]) == 1
    text = capsys.readouterr().out
    for heading in ("== Stages", "== Gantt", "== SIE calls", "== Guard", "== Test runs", "== Gaps", "PROBLEM:"):
        assert heading in text
    assert FAKE_KEY not in text
    dest = tmp_path / "out" / "t.txt"
    assert main(["timeline", "--run", str(run), "--format", "text", "--gap", "100", "--out", str(dest)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["out"] == str(dest) and "== Gantt" in dest.read_text()
    assert "(none)" in dest.read_text()


def test_cli_config_defaults_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _write_run(tmp_path, _events())
    assert main(["timeline", "--run", str(run), "--set", "features.timeline.gap_threshold_s=100",
                 "--set", "features.timeline.top=1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gaps"] == [] and len(out["slowest"]) == 1
    assert main(["timeline", "--run", str(tmp_path / "nope")]) == 2
    assert "no events.jsonl" in capsys.readouterr().err


def test_clean_run_passes_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    events = [
        _ev(0, "pipeline.stage.start", stage="index"),
        _ev(0.2, "pipeline.stage", stage="index", seconds=0.2, ok=True),
        _ev(0.3, "pipeline.done", total_s=0.3, ok=True),
    ]
    assert main(["timeline", "--run", str(_write_run(tmp_path, events)), "--check"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["problems"] == [] and out["sie"] == {} and out["tests"]["runs"] == 0


def test_non_finite_timestamps_and_durations_are_ignored(tmp_path: Path) -> None:
    run = _write_run(tmp_path, [_ev(0, "pipeline.start"), _ev(1, "sie.encode", ms=1.0)],
                     ['{"ts": NaN, "event": "x"}', '{"ts": Infinity, "event": "y"}',
                      json.dumps({"ts": T0 + 2, "event": "act.tests", "duration_s": float("inf")})
                      .replace("Infinity", "1e999")])
    result = tl.analyse(run)
    assert result["n_bad_lines"] == 2
    assert all(e["seconds"] != float("inf") for e in result["slowest"])


def test_out_refuses_to_overwrite_the_events_file(tmp_path: Path) -> None:
    run = _write_run(tmp_path, _events())
    before = (run / "events.jsonl").read_text()
    assert main(["timeline", "--run", str(run), "--out", str(run / "events.jsonl")]) == 2
    assert (run / "events.jsonl").read_text() == before
