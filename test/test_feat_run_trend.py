"""Tests for the ``trend`` feature (ariadne.features.run_trend). Offline, tmp_path only."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_trend as rt
from ariadne.features.runs_list import collect


def _ts(day: int, hour: int = 12) -> float:
    return datetime(2026, 12, day, hour, 0, 0).timestamp()


def _make_run(root: Path, name: str, *, spec: str = "a-to-b", day: int = 4, hour: int = 12, dry_run: bool = False,
              kept: int = 1, rolled: int = 0, recall: float = 1.0, precision: float = 1.0, total_s: float = 10.0,
              n_sites: int = 5, summary: bool = True, error: str | None = None) -> Path:
    run = root / name
    run.mkdir(parents=True)
    events = [{"ts": _ts(day, hour), "event": "pipeline.start", "spec": spec, "dry_run": dry_run}]
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (run / "eval.json").write_text(json.dumps({"sites": {"recall": recall, "precision": precision},
                                               "retrieval": {"recall": 1.0, "precision": 0.5}}))
    if summary:
        s = {"spec": spec, "dry_run": dry_run, "sie_mode": "offline", "planner": "offline-rules", "n_sites": n_sites,
             "batches": {} if dry_run else {"kept": kept, "rolled_back": rolled, "skipped": 0}, "total_s": total_s}
        if error:
            s["error"] = error
        (run / "summary.json").write_text(json.dumps(s))
    return run


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "runs"
    _make_run(r, "m1", day=1, total_s=100.0)
    _make_run(r, "m2", day=2, total_s=110.0, recall=0.9)                 # recall drop
    _make_run(r, "m3", day=3, total_s=200.0, recall=0.9, rolled=2)       # slower + more rollbacks
    _make_run(r, "p1", day=1, dry_run=True, total_s=2.0)
    _make_run(r, "p2", day=2, dry_run=True, total_s=2.1, n_sites=6)      # sites changed only
    _make_run(r, "other", spec="x-to-y", day=2)
    return r


def _build(root: Path, **kw):
    return rt.build(collect(root), **kw)


def test_sparkline() -> None:
    assert rt.sparkline([0, 7]) == "▁█"
    assert rt.sparkline([1, None, 1]) == "▄ ▄"
    assert rt.sparkline([None]) == " "
    assert rt.sparkline([]) == ""
    assert len(rt.sparkline([1.0, 2.0, 3.0])) == 3


def test_series_grouping_and_order(root: Path) -> None:
    rep = _build(root)
    keys = [(s["spec"], s["kind"]) for s in rep["series"]]
    assert keys == [("a-to-b", "migrate"), ("a-to-b", "plan"), ("x-to-y", "migrate")]
    mig = rep["series"][0]
    assert [r["name"] for r in mig["runs"]] == ["m1", "m2", "m3"]
    assert rep["n_runs"] == 6


def test_deltas_and_flags(root: Path) -> None:
    runs = _build(root)["series"][0]["runs"]
    assert runs[0]["flags"] == [] and runs[0]["deltas"]["recall"] is None
    assert runs[1]["deltas"]["recall"] == -0.1 and "recall_drop" in runs[1]["flags"]
    assert set(runs[2]["flags"]) == {"slower", "more_rollbacks"} and runs[2]["regression"]
    assert runs[2]["deltas"]["total_s"] == 90.0


def test_sites_changed_is_informational(root: Path) -> None:
    plan = _build(root)["series"][1]
    assert plan["runs"][1]["flags"] == ["sites_changed"] and plan["runs"][1]["regression"] is False
    assert plan["latest_regression"] is False


def test_latest_regression_summary(root: Path) -> None:
    rep = _build(root)
    mig = rep["series"][0]
    assert mig["latest_regression"] and mig["n_regressions"] == 2
    assert mig["latest"]["rolled_back"] == 2
    assert rep["any_latest_regression"] is True
    assert mig["sparklines"]["total_s"][-1] == "█"


def test_filters(root: Path) -> None:
    assert _build(root, spec="x-*")["n_series"] == 1
    assert {s["kind"] for s in _build(root, kind="plan")["series"]} == {"plan"}
    assert _build(root, since=_ts(2, 0))["n_runs"] == 4


def test_last_n(root: Path) -> None:
    mig = _build(root, last=2)["series"][0]
    assert [r["name"] for r in mig["runs"]] == ["m2", "m3"] and len(mig["sparklines"]["recall"]) == 2
    with pytest.raises(ValueError):
        _build(root, last=-1)


def test_tolerances(root: Path) -> None:
    runs = _build(root, opts={"recall_tol": 0.2, "time_ratio": 2.0})["series"][0]["runs"]
    assert "recall_drop" not in runs[1]["flags"] and "slower" not in runs[2]["flags"]


def test_incomplete_run_never_becomes_baseline(tmp_path: Path) -> None:
    r = tmp_path / "runs"
    _make_run(r, "a", day=1, total_s=100.0)
    _make_run(r, "b", day=2, total_s=1.0, summary=False)  # crashed: incomplete
    _make_run(r, "c", day=3, total_s=105.0)
    runs = rt.build(collect(r))["series"][0]["runs"]
    assert runs[1]["status"] == "incomplete" and "status:incomplete" in runs[1]["flags"]
    assert "slower" not in runs[2]["flags"] and runs[2]["deltas"]["total_s"] == 5.0


def test_error_run_flagged(tmp_path: Path) -> None:
    r = tmp_path / "runs"
    _make_run(r, "a", day=1, error="RuntimeError: boom")
    runs = rt.build(collect(r))["series"][0]["runs"]
    assert runs[0]["flags"] == ["status:error"] and runs[0]["regression"]


def test_empty_root(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    rep = rt.build(collect(tmp_path / "runs"))
    assert rep["n_series"] == 0 and rep["any_latest_regression"] is False


def test_render_text_md(root: Path) -> None:
    rep = _build(root)
    text = rt.render_text(rep)
    assert "== a-to-b [migrate]" in text and "REGRESSION in latest run" in text and "slower" in text
    md = rt.render_md(rep)
    assert md.startswith("# Run trend") and "| recall |" in md and "**regression" in md


def test_cli_json(root: Path, capsys) -> None:
    assert main(["trend", "--dir", str(root)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["root"] == str(root.resolve()) and out["n_series"] == 3
    assert "▁" in json.dumps(out, ensure_ascii=False)


def test_cli_fail_on_regression(root: Path) -> None:
    assert main(["trend", "--dir", str(root), "--fail-on-regression"]) == 1
    assert main(["trend", "--dir", str(root), "--kind", "plan", "--fail-on-regression"]) == 0


def test_cli_text_out(root: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "t.md"
    assert main(["trend", "--dir", str(root), "--format", "md", "--out", str(out), "--last", "1"]) == 0
    assert out.read_text(encoding="utf-8") == capsys.readouterr().out


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["trend", "--dir", str(tmp_path / "nope")]) == 2
    (tmp_path / "r").mkdir()
    assert main(["trend", "--dir", str(tmp_path / "r"), "--since", "yesterday"]) == 2
    assert main(["trend", "--dir", str(tmp_path / "r"), "--recall-tol", "-1"]) == 2


def test_cli_config(root: Path, tmp_path: Path, capsys) -> None:
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"trend": {"recall_tol": 0.5, "time_ratio": 5, "format": "text"}}}))
    assert main(["trend", "--dir", str(root), "--config", str(cfg), "--kind", "migrate", "--spec", "a-*"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("trend:") and "REGRESSION" in text  # more_rollbacks still counts
    assert "recall_drop" not in text


def test_nan_and_infinite_values_are_unknown(tmp_path: Path) -> None:
    r = tmp_path / "runs"
    _make_run(r, "r1", day=4, total_s=10.0)
    _make_run(r, "r2", day=5, total_s=float("nan"), recall=float("inf"))
    rep = rt.build(collect(r))
    runs = rep["series"][0]["runs"]
    assert runs[1]["total_s"] is None and runs[1]["recall"] is None
    assert main(["trend", "--dir", str(r), "--format", "text"]) == 0


def test_nan_thresholds_rejected(tmp_path: Path) -> None:
    (tmp_path / "r").mkdir()
    assert main(["trend", "--dir", str(tmp_path / "r"), "--recall-tol", "nan"]) == 2


def test_out_refuses_run_directory(tmp_path: Path) -> None:
    r = tmp_path / "runs"
    run = _make_run(r, "r1")
    before = (run / "summary.json").read_text()
    assert main(["trend", "--dir", str(r), "--out", str(run / "summary.json")]) == 2
    assert (run / "summary.json").read_text() == before
