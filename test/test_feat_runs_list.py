"""Tests for the ``ariadne runs`` feature (ariadne/features/runs_list.py)."""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import runs_list as rl


def _summary(spec: str = "requests-to-httpx", **over: object) -> dict:
    base = {
        "spec": spec, "dry_run": False, "sie_mode": "offline", "planner": "offline-rules",
        "n_sites": 10, "n_batches": 4, "batches": {"kept": 2, "rolled_back": 1, "skipped": 1, "pending": 0},
        "eval": {"retrieval": {"recall": 0.9, "precision": 0.8}, "sites": {"recall": 0.75, "precision": 1.0}},
        "total_s": 12.5, "branch": "ariadne/x",
    }
    base.update(over)
    return base


def _events(*recs: dict) -> str:
    return "".join(json.dumps(r) + "\n" for r in recs)


def _make_run(root: Path, name: str, *, summary: dict | None = None, events: str | None = None,
              files: dict[str, str] | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    if summary is not None:
        (d / "summary.json").write_text(json.dumps(summary))
    if events is not None:
        (d / "events.jsonl").write_text(events)
    for fname, text in (files or {}).items():
        (d / fname).write_text(text)
    return d


def _start(ts: float, spec: str = "s1", dry_run: bool = False) -> dict:
    return {"ts": ts, "event": "pipeline.start", "spec": spec, "dry_run": dry_run}


def test_read_run_from_summary(tmp_path: Path) -> None:
    d = _make_run(tmp_path, "r1", summary=_summary(), events=_events(_start(1_700_000_000.0)))
    row = rl.read_run(d)
    assert row.status == "ok" and row.source == "summary"
    assert (row.spec, row.dry_run, row.sie_mode, row.planner) == ("requests-to-httpx", False, "offline",
                                                                  "offline-rules")
    assert (row.n_sites, row.kept, row.rolled_back, row.skipped) == (10, 2, 1, 1)
    assert row.recall == 0.75 and row.retrieval_recall == 0.9 and row.total_s == 12.5
    assert row.date == datetime.fromtimestamp(1_700_000_000.0).isoformat(timespec="seconds")


def test_incomplete_run_reconstructed_from_events_and_plan(tmp_path: Path) -> None:
    ev = _events(
        _start(100.0, spec="spec-a"),
        {"ts": 100.1, "event": "sie.mode", "mode": "live"},
        {"ts": 100.2, "event": "planner.init", "mode": "claude"},
        {"ts": 101.0, "event": "pipeline.stage", "stage": "extract", "ok": True, "n_sites": 7},
        {"ts": 102.0, "event": "pipeline.stage", "stage": "eval", "ok": True, "sites_recall": 0.5,
         "retrieval_recall": 1.0},
        {"ts": 103.0, "event": "act.batch.kept"},
        {"ts": 104.0, "event": "act.batch.rolled_back"},
        {"ts": 105.0, "event": "act.batch.rolled_back"},
    )
    plan = json.dumps({"spec": {"id": "spec-a"}, "planner": "claude", "batches": [{"status": "pending"}] * 3})
    row = rl.read_run(_make_run(tmp_path, "r", events=ev, files={"plan.json": plan}))
    assert row.status == "incomplete" and row.source == "events"
    assert (row.spec, row.sie_mode, row.planner, row.n_sites) == ("spec-a", "live", "claude", 7)
    assert (row.kept, row.rolled_back, row.skipped, row.n_batches) == (1, 2, 0, 3)
    assert row.recall == 0.5 and row.total_s == 5.0


def test_error_from_summary_is_redacted(tmp_path: Path) -> None:
    secret = "sk-ant-api03-" + "A" * 40
    d = _make_run(tmp_path, "bad", summary=_summary(error=f"RuntimeError: key {secret} rejected"))
    row = rl.read_run(d)
    assert row.status == "error"
    assert secret not in (row.error or "") and "RuntimeError" in (row.error or "")


def test_error_from_failed_stage_and_done_event(tmp_path: Path) -> None:
    ev = _events(_start(1.0), {"ts": 2.0, "event": "pipeline.stage", "stage": "index", "ok": False},
                 {"ts": 3.0, "event": "pipeline.done", "ok": False, "total_s": 2.0})
    row = rl.read_run(_make_run(tmp_path, "crash", events=ev))
    assert row.status == "error" and row.total_s == 2.0
    assert "pipeline reported failure" in (row.error or "")


def test_corrupt_files_tolerated_and_broken_status(tmp_path: Path) -> None:
    d = _make_run(tmp_path, "junk", files={"summary.json": "{not json", "plan.json": "[1,"})
    row = rl.read_run(d)
    assert row.status == "broken"
    assert any("summary.json" in p for p in row.problems)
    ev = _events(_start(5.0, spec="z")) + "garbage line\n[1, 2]\n"
    row2 = rl.read_run(_make_run(tmp_path, "half", events=ev))
    assert row2.status == "incomplete" and row2.spec == "z"
    assert any("2 malformed" in p for p in row2.problems)


def test_date_falls_back_to_dir_name_stamp(tmp_path: Path) -> None:
    d = _make_run(tmp_path, "spec-x-20261203-204756", summary=_summary())
    assert rl.read_run(d).date == "2026-12-03T20:47:56"


def test_collect_skips_non_run_dirs_and_missing_root(tmp_path: Path) -> None:
    _make_run(tmp_path, "a", summary=_summary())
    (tmp_path / "empty").mkdir()
    (tmp_path / "stray.txt").write_text("x")
    assert [r.name for r in rl.collect(tmp_path)] == ["a"]
    with pytest.raises(OSError):
        rl.collect(tmp_path / "nope")


def _rows(tmp_path: Path) -> list[rl.RunRow]:
    _make_run(tmp_path, "old", summary=_summary(spec="alpha", total_s=50.0),
              events=_events(_start(1_000.0)))
    _make_run(tmp_path, "mid", summary=_summary(spec="beta", dry_run=True, batches={}, total_s=2.0),
              events=_events(_start(2_000.0)))
    _make_run(tmp_path, "new", summary=_summary(spec="alpha-2", total_s=None),
              events=_events(_start(3_000.0)))
    return rl.collect(tmp_path)


def test_select_sort_filter_limit(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    assert [r.name for r in rl.select(rows, rl.Query())] == ["new", "mid", "old"]
    assert [r.name for r in rl.select(rows, rl.Query(reverse=True))] == ["old", "mid", "new"]
    assert [r.name for r in rl.select(rows, rl.Query(spec="alpha*"))] == ["new", "old"]
    assert [r.name for r in rl.select(rows, rl.Query(spec="alpha"))] == ["old"]
    assert [r.name for r in rl.select(rows, rl.Query(kind="plan"))] == ["mid"]
    assert [r.name for r in rl.select(rows, rl.Query(limit=1))] == ["new"]
    assert [r.name for r in rl.select(rows, rl.Query(since=1_500.0))] == ["new", "mid"]
    # Unknown values (new has no total_s) go last in both directions.
    assert [r.name for r in rl.select(rows, rl.Query(sort="total_s"))] == ["old", "mid", "new"]
    assert [r.name for r in rl.select(rows, rl.Query(sort="total_s", reverse=True))] == ["mid", "old", "new"]
    with pytest.raises(ValueError):
        rl.select(rows, rl.Query(limit=-1))


def test_table_rendering(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    text = rl.to_table(tmp_path, len(rows), rows)
    lines = text.splitlines()
    assert lines[0].startswith("RUN") and "RECALL" in lines[0]
    assert "migrate" in text and "plan" in text and "0.750" in text
    assert lines[-1] == f"3 of 3 run(s) under {tmp_path}"


def test_cli_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _rows(tmp_path)
    assert main(["runs", "--dir", str(tmp_path), "--spec", "alpha*", "--sort", "name"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_runs"] == 3 and out["n_listed"] == 2
    assert [r["name"] for r in out["runs"]] == ["new", "old"]
    assert "ts" not in out["runs"][0] and out["status_counts"]["ok"] == 2


def test_cli_table_check_and_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make_run(tmp_path, "good", summary=_summary())
    _make_run(tmp_path, "inc", events=_events(_start(1.0)))
    assert main(["runs", "--dir", str(tmp_path), "--format", "table", "--check"]) == 1
    assert "incomplete" in capsys.readouterr().out
    assert main(["runs", "--dir", str(tmp_path), "--status", "ok", "--check"]) == 0
    capsys.readouterr()
    assert main(["runs", "--dir", str(tmp_path / "missing")]) == 2
    assert main(["runs", "--dir", str(tmp_path), "--since", "yesterday"]) == 2


def test_cli_uses_config_out_dir_and_feature_defaults(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "myruns"
    _rows(root)
    rc = main(["runs", "--set", f"report.out_dir={json.dumps(str(root))}",
               "--set", 'features.runs={"limit": 1, "sort": "name"}'])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["root"] == str(root.resolve()) and [r["name"] for r in out["runs"]] == ["mid"]


def test_non_finite_numbers_are_unknown(tmp_path: Path) -> None:
    s = _summary(total_s=float("nan"), eval={"sites": {"recall": float("inf")}, "retrieval": {"recall": True}})
    row = rl.read_run(_make_run(tmp_path, "r1", summary=s, events=_events(_start(float("-inf")))))
    assert row.total_s is None and row.recall is None and row.retrieval_recall is None
    assert row.ts is not None and math.isfinite(row.ts)  # -inf rejected: falls back (dir mtime), never -inf
    assert (rl._num(float("nan")), rl._num(True), rl._num(3), rl._num(0.5)) == (None, None, 3.0, 0.5)
