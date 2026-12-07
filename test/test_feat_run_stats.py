"""Tests for ariadne.features.run_stats (`ariadne stats`). Offline, tmp_path only."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_stats as rs
from ariadne.features.runs_list import collect

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"


def _ts(day: int) -> float:
    return datetime(2026, 12, day, 12, 0, 0).timestamp()


def _make_run(root: Path, name: str, *, spec: str = "a-to-b", day: int = 4, dry_run: bool = False,
              kept: int = 1, rolled: int = 0, skipped: int = 0, recall: float = 1.0, precision: float = 0.5,
              planner: str = "offline-rules", sie: str = "offline", error: str | None = None,
              risks: tuple[str, ...] = ("low", "medium", "high"), timings: dict | None = None,
              summary: bool = True) -> Path:
    run = root / name
    run.mkdir(parents=True)
    events = [{"ts": _ts(day), "event": "pipeline.start", "spec": spec, "dry_run": dry_run},
              {"ts": _ts(day), "event": "sie.mode", "mode": sie},
              {"ts": _ts(day) + 1, "event": "pipeline.stage", "stage": "index", "seconds": 1.0, "ok": True},
              {"ts": _ts(day) + 4, "event": "pipeline.stage", "stage": "act", "seconds": 3.0, "ok": True}]
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (run / "eval.json").write_text(json.dumps({"sites": {"recall": recall, "precision": precision},
                                               "retrieval": {"recall": 1.0, "precision": 0.25}}))
    (run / "sites.json").write_text(json.dumps([{"id": f"s{i}", "risk": r} for i, r in enumerate(risks)]))
    if summary:
        s = {"spec": spec, "dry_run": dry_run, "sie_mode": sie, "planner": planner, "n_sites": len(risks),
             "batches": {} if dry_run else {"kept": kept, "rolled_back": rolled, "skipped": skipped},
             "eval": {"sites": {"recall": recall}}, "total_s": 4.0,
             "timings": timings if timings is not None else {"index": 1.0, "act": 3.0}}
        if error:
            s["error"] = error
        (run / "summary.json").write_text(json.dumps(s))
    return run


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "runs"
    _make_run(r, "r1", kept=2, rolled=1, skipped=3, recall=1.0, precision=0.5, timings={"index": 1.0, "act": 10.0})
    _make_run(r, "r2", kept=1, rolled=1, recall=0.5, precision=1.0, sie="live", timings={"index": 3.0, "act": 20.0},
              error="RuntimeError: guard refused 3 commands")
    _make_run(r, "r3", dry_run=True, kept=0, risks=("high",), planner="claude-opus-5-5",
              timings={"index": 2.0})
    _make_run(r, "r4", spec="x-to-y", day=1, kept=0, rolled=2, error="RuntimeError: guard refused 7 commands")
    return r


def test_describe_and_rate() -> None:
    assert rs.describe([]) == {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    d = rs.describe([1.0, 2.0, 6.0])
    assert d == {"n": 3, "mean": 3.0, "median": 2.0, "min": 1.0, "max": 6.0}


def test_normalise_error_groups_and_redacts() -> None:
    a = rs.normalise_error("timeout after 12s\n  in batch 3")
    assert a == rs.normalise_error("timeout after 99s in batch 7") == "timeout after Ns in batch N"
    assert FAKE_KEY not in rs.normalise_error(f"bad key {FAKE_KEY}")


def test_overall_rates_and_mix(root: Path) -> None:
    stats = rs.build_stats(collect(root), spec=None, since=None, top_errors=10)
    o = stats["overall"]
    assert o["n_runs"] == 4 and o["n_migrate"] == 3 and o["n_plan"] == 1
    assert o["status_counts"] == {"ok": 2, "error": 2}
    assert o["success_rate"] == 0.5
    assert o["batches"] == {"kept": 3, "rolled_back": 4, "skipped": 3}
    assert o["rollback_rate"] == round(4 / 7, 4)
    assert o["runs_with_rollback_rate"] == 1.0
    assert o["planner_mix"] == {"offline-rules": 3, "claude-opus-5-5": 1}
    assert o["sie_mode_mix"] == {"offline": 3, "live": 1}


def test_quality_risk_and_stages(root: Path) -> None:
    o = rs.build_stats(collect(root), spec="a-to-b", since=None, top_errors=10)["overall"]
    assert o["quality"]["recall"]["mean"] == round((1.0 + 0.5 + 1.0) / 3, 4)
    assert o["quality"]["recall"]["median"] == 1.0
    assert o["quality"]["precision"]["min"] == 0.5
    assert o["quality"]["retrieval_precision"]["mean"] == 0.25
    assert o["sites_per_risk"]["high"] == {"total": 3, "mean": 1.0}
    assert o["sites_per_risk"]["low"]["total"] == 2
    assert o["stage_seconds"]["index"] == {"n": 3, "mean": 2.0, "median": 2.0, "min": 1.0, "max": 3.0}
    assert o["stage_seconds"]["act"]["n"] == 2 and o["stage_seconds"]["act"]["mean"] == 15.0


def test_errors_grouped_by_normalised_text(root: Path) -> None:
    o = rs.build_stats(collect(root), spec=None, since=None, top_errors=10)["overall"]
    assert o["errors"] == [{"error": "RuntimeError: guard refused N commands", "count": 2, "runs": ["r2", "r4"]}]


def test_by_spec_and_since_filter(root: Path) -> None:
    stats = rs.build_stats(collect(root), spec=None, since=None, top_errors=10)
    assert set(stats["by_spec"]) == {"a-to-b", "x-to-y"}
    assert stats["by_spec"]["x-to-y"]["rollback_rate"] == 1.0
    since = rs.build_stats(collect(root), spec=None, since=_ts(3), top_errors=10)
    assert sorted(since["runs"]) == ["r1", "r2", "r3"] and "x-to-y" not in since["by_spec"]
    glob = rs.build_stats(collect(root), spec="x-*", since=None, top_errors=10)
    assert glob["runs"] == ["r4"]


def test_stage_times_fall_back_to_events(tmp_path: Path) -> None:
    r = tmp_path / "runs"
    _make_run(r, "crashed", summary=False)
    stats = rs.build_stats(collect(r), spec=None, since=None, top_errors=10)
    o = stats["overall"]
    assert o["n_runs"] == 1 and o["status_counts"] == {"incomplete": 1}
    assert o["stage_seconds"]["act"]["mean"] == 3.0
    assert o["quality"]["precision"]["mean"] == 0.5


def test_empty_root(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    o = rs.build_stats(collect(tmp_path / "runs"), spec=None, since=None, top_errors=5)["overall"]
    assert o["n_runs"] == 0 and o["success_rate"] is None and o["rollback_rate"] is None
    assert o["sites_per_risk"]["low"] == {"total": 0, "mean": None}


def test_cli_json_and_md(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["stats", "--dir", str(root)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["overall"]["n_runs"] == 4 and out["root"] == str(root.resolve())
    assert main(["stats", "--dir", str(root), "--format", "md", "--spec", "a-to-b"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("# Ariadne run statistics") and "## Spec `a-to-b`" in md and "x-to-y" not in md
    assert "| recall | 3 |" in md and "rollback rate: 40.0%" in md


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["stats", "--dir", str(tmp_path / "missing")]) == 2
    (tmp_path / "runs").mkdir()
    assert main(["stats", "--dir", str(tmp_path / "runs"), "--since", "yesterday"]) == 2
    assert "--since" in capsys.readouterr().err


def test_non_finite_quality_is_rejected(tmp_path: Path) -> None:
    run = _make_run(tmp_path / "runs", "r1", recall=0.5)
    (run / "eval.json").write_text(json.dumps({"sites": {"recall": float("nan"), "precision": float("inf")},
                                               "retrieval": {"recall": True, "precision": 0.25}}))
    q = rs.build_stats(collect(tmp_path / "runs"), spec=None, since=None, top_errors=10)["overall"]["quality"]
    assert q["recall"]["mean"] == 0.5  # NaN in eval.json falls back to the summary's recall
    assert q["precision"]["n"] == 0 and q["retrieval_recall"]["n"] == 0  # inf and a bool are rejected
    assert q["retrieval_precision"]["mean"] == 0.25
    json.dumps(q, allow_nan=False)
