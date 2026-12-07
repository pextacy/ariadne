"""Tests for the progress feature (ariadne/features/migration_progress.py)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import migration_progress as mp

SPEC = {"id": "req", "title": "t", "description": "d", "source_api": ["requests.get", "requests.post"],
        "target_api": ["httpx.get", "httpx.post"]}


def _repo(tmp_path: Path, n_calls: int) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    body = "".join(f"    requests.get('u{i}')\n" for i in range(n_calls))
    (repo / "mod.py").write_text("import requests\n# requests.get is legacy\n\ndef f():\n" + (body or "    pass\n"))
    return repo


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    return p


def _snap(at: str, total: int, label: str = "") -> dict:
    return {"at": at, "total": total, "label": label}


def test_sparkline_ascii():
    line = mp.sparkline([10, 5, 0])
    assert line == "@=_" and line.isascii()
    assert mp.sparkline([]) == "" and mp.sparkline([0, 0]) == "__"
    assert mp.sparkline([1, 100])[0] == "."  # tiny but non-zero never shows as zero


def test_burndown_velocity_and_projection():
    bd = mp.burndown([_snap("2026-01-01T00:00:00Z", 100), _snap("2026-01-11T00:00:00Z", 50),
                      _snap("2026-01-06T00:00:00Z", 75)])
    assert [r["total"] for r in bd["rows"]] == [100, 75, 50]  # sorted by time
    assert [r["delta"] for r in bd["rows"]] == [None, -25, -25]
    assert bd["velocity_per_day"] == pytest.approx(5.0) and bd["average_burn_per_day"] == pytest.approx(5.0)
    assert bd["status"] == "on track" and bd["days_left"] == 10.0
    assert bd["projected_completion"] == "2026-01-21T00:00:00Z"


def test_burndown_edge_cases():
    assert mp.burndown([])["status"] == "no data"
    one = mp.burndown([_snap("2026-01-01T00:00:00Z", 7)])
    assert one["velocity_per_day"] is None and "two snapshots" in one["status"]
    up = mp.burndown([_snap("2026-01-01T00:00:00Z", 5), _snap("2026-01-02T00:00:00Z", 9)])
    assert up["projected_completion"] is None and "not shrinking" in up["status"]
    done = mp.burndown([_snap("2026-01-01T00:00:00Z", 5), _snap("2026-01-03T00:00:00Z", 0),
                        _snap("2026-01-05T00:00:00Z", 0)])
    assert done["status"] == "complete" and done["projected_completion"] == "2026-01-03T00:00:00Z"


def test_parse_time():
    assert mp.parse_time("2026-01-01T10:00:00Z") == datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
    assert mp.parse_time("2026-01-01").tzinfo is not None
    with pytest.raises(ValueError):
        mp.parse_time("yesterday")


def test_snapshot_counts_code_only(tmp_path):
    from ariadne.core.types import MigrationSpec

    repo = _repo(tmp_path, 3)
    snap = mp.take_snapshot(repo, MigrationSpec.from_dict(SPEC), dict(mp.DEFAULTS),
                            datetime(2026, 1, 1, tzinfo=timezone.utc), "start")
    assert snap["total"] == 4 and snap["by_category"]["comment"] == 1  # 3 calls + the import statement
    assert snap["by_symbol"] == {"requests.get": 3, "requests": 1} and snap["at"] == "2026-01-01T00:00:00Z"


def test_history_validation(tmp_path):
    h = tmp_path / "h.json"
    assert mp.load_history(h, "req")["snapshots"] == []
    h.write_text(json.dumps({"spec": "other", "snapshots": []}))
    with pytest.raises(ValueError, match="tracks spec"):
        mp.load_history(h, "req")
    h.write_text(json.dumps({"spec": "req", "snapshots": [{"at": "2026-01-01", "total": "x"}]}))
    with pytest.raises(ValueError):
        mp.load_history(h, "req")
    h.write_text("not json")
    with pytest.raises(ValueError):
        mp.load_history(h, "req")


def test_cli_record_and_burndown(tmp_path, capsys):
    spec, hist = _spec(tmp_path), tmp_path / "state" / "progress.json"
    repo = _repo(tmp_path, 4)
    base = ["progress", "--repo", str(repo), "--spec", str(spec), "--history", str(hist)]
    assert main([*base, "--record", "--at", "2026-01-01T00:00:00Z", "--label", "start"]) == 0
    capsys.readouterr()
    _repo(tmp_path, 2)
    assert main([*base, "--record", "--at", "2026-01-03T00:00:00Z"]) == 0
    out = json.loads(capsys.readouterr().out)
    bd = out["burndown"]
    assert out["recorded"] and out["n_snapshots"] == 2 and [r["total"] for r in bd["rows"]] == [5, 3]
    assert bd["velocity_per_day"] == 1.0 and bd["projected_completion"] == "2026-01-06T00:00:00Z"
    doc = json.loads(hist.read_text())
    assert doc["spec"] == "req" and [s["label"] for s in doc["snapshots"]] == ["start", ""]


def test_cli_without_record_writes_nothing(tmp_path, capsys):
    hist = tmp_path / "progress.json"
    repo = _repo(tmp_path, 1)
    assert main(["progress", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--history", str(hist)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert not hist.exists() and out["burndown"]["rows"][-1]["recorded"] is False
    assert main(["progress", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--format", "md"]) == 0
    text = capsys.readouterr().out
    assert "# Migration progress: req" in text and "(not recorded)" in text


def test_cli_from_run_and_bad_input(tmp_path, capsys):
    repo = _repo(tmp_path, 2)
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": []}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    assert main(["progress", "--run", str(run)]) == 0
    assert json.loads(capsys.readouterr().out)["current"]["total"] == 3
    assert main(["progress", "--run", str(run), "--record"]) == 2  # --record without --history
    assert main(["progress", "--run", str(run), "--at", "soon"]) == 2
    assert main(["progress", "--repo", str(repo)]) == 2  # no spec


def test_burndown_near_flat_trend_does_not_overflow():
    bd = mp.burndown([_snap("2026-01-01T00:00:00Z", 10**9), _snap("2026-01-02T00:00:00Z", 10**9 - 1)])
    assert bd["projected_completion"] is None and bd["status"] == "shrinking too slowly to project"
