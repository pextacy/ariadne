"""Tests for the ``leaderboard`` feature. Offline, tmp_path only."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import leaderboard as lb
from ariadne.features.runs_list import collect


def _make_run(root: Path, name: str, *, spec: str = "a-to-b", day: int = 4, dry_run: bool = False, kept: int = 1,
              rolled: int = 0, recall: float | None = 1.0, precision: float | None = 1.0, rprec: float = 0.5,
              total_s: float = 10.0, summary: bool = True, error: str | None = None) -> Path:
    run = root / name
    run.mkdir(parents=True)
    ts = datetime(2026, 12, day, 12).timestamp()
    (run / "events.jsonl").write_text(json.dumps({"ts": ts, "event": "pipeline.start", "spec": spec,
                                                  "dry_run": dry_run}) + "\n")
    sites = {k: v for k, v in (("recall", recall), ("precision", precision)) if v is not None}
    (run / "eval.json").write_text(json.dumps({"sites": sites, "retrieval": {"recall": 1.0, "precision": rprec}}))
    if summary:
        s = {"spec": spec, "dry_run": dry_run, "n_sites": 3, "total_s": total_s,
             "batches": {} if dry_run else {"kept": kept, "rolled_back": rolled, "skipped": 0}}
        if error:
            s["error"] = error
        (run / "summary.json").write_text(json.dumps(s))
    return run


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "runs"
    _make_run(r, "best", recall=1.0, precision=1.0, total_s=50.0)
    _make_run(r, "fast", recall=1.0, precision=1.0, total_s=5.0)            # same F1, faster
    _make_run(r, "low", recall=0.5, precision=1.0, kept=1, rolled=3)
    _make_run(r, "twin-a", recall=0.8, precision=0.8, total_s=7.0)
    _make_run(r, "twin-b", recall=0.8, precision=0.8, total_s=7.0)           # exact tie with twin-a
    _make_run(r, "plan", dry_run=True, recall=0.9, precision=0.9, total_s=1.0)
    _make_run(r, "noeval", recall=None, precision=None)
    _make_run(r, "boom", error="RuntimeError: x", recall=1.0, precision=1.0)
    _make_run(r, "other", spec="x-to-y", recall=0.7, precision=0.7)
    return r


def _board(rep: dict, spec: str = "a-to-b") -> list[dict]:
    return next(b for b in rep["boards"] if b["spec"] == spec)["entries"]


def test_default_f1_ranking_with_tiebreak(root: Path) -> None:
    rep = lb.build(collect(root))
    names = [e["name"] for e in _board(rep)]
    assert names[:2] == ["fast", "best"]  # equal F1/recall/precision -> faster wins
    assert names[-1] == "noeval" and _board(rep)[-1]["rank"] is None
    assert "boom" not in names and rep["excluded_not_ok"] == 1


def test_competition_ranks_for_exact_ties(root: Path) -> None:
    entries = {e["name"]: e["rank"] for e in _board(lb.build(collect(root)))}
    assert entries["twin-a"] == entries["twin-b"]
    assert entries["plan"] == 3 and entries["twin-a"] == 4 and entries["low"] == 6


def test_time_metric_ascending(root: Path) -> None:
    rep = lb.build(collect(root), metric="time")
    assert rep["direction"] == "asc" and _board(rep)[0]["name"] == "plan"


def test_kept_ratio_migrate_only(root: Path) -> None:
    entries = _board(lb.build(collect(root), metric="kept_ratio"))
    by = {e["name"]: e for e in entries}
    assert by["low"]["kept_ratio"] == 0.25 and by["plan"]["kept_ratio"] is None and by["plan"]["rank"] is None
    assert entries[0]["kept_ratio"] == 1.0


def test_grouping_and_no_group(root: Path) -> None:
    rep = lb.build(collect(root))
    assert [b["spec"] for b in rep["boards"]] == ["a-to-b", "x-to-y"]
    assert rep["boards"][0]["leader"] == {"name": "fast", "f1": 1.0}
    flat = lb.build(collect(root), group=False)
    assert len(flat["boards"]) == 1 and flat["boards"][0]["spec"] == "(all)" and flat["grouped_by"] is None


def test_filters_and_include_failed(root: Path) -> None:
    assert [b["spec"] for b in lb.build(collect(root), spec="x-*")["boards"]] == ["x-to-y"]
    assert all(e["kind"] == "plan" for e in _board(lb.build(collect(root), kind="plan")))
    names = [e["name"] for e in _board(lb.build(collect(root), include_failed=True))]
    assert "boom" in names


def test_top(root: Path) -> None:
    entries = _board(lb.build(collect(root), top=4))
    ranked = [e for e in entries if e["rank"] is not None]
    assert [e["rank"] for e in ranked] == [1, 2, 3, 4, 4]
    with pytest.raises(ValueError):
        lb.build(collect(root), top=-1)


def test_rank_board_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError):
        lb.rank_board([], "speed")


def test_retrieval_precision_breaks_ties(tmp_path: Path) -> None:
    r = tmp_path / "runs"
    _make_run(r, "a", rprec=0.4, total_s=1.0)
    _make_run(r, "b", rprec=0.9, total_s=9.0)
    assert [e["name"] for e in _board(lb.build(collect(r)))] == ["b", "a"]


def test_render_text_md(root: Path) -> None:
    rep = lb.build(collect(root))
    text = lb.render_text(rep)
    assert text.startswith("leaderboard by f1") and "== a-to-b" in text and "25%" in text
    md = lb.render_md(rep)
    assert "| 1 | **fast** |" in md and "## x-to-y" in md


def test_cli_json(root: Path, capsys) -> None:
    assert main(["leaderboard", "--dir", str(root)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["metric"] == "f1" and out["root"] == str(root.resolve())
    assert out["tiebreakers"][0] == "recall"


def test_cli_text_md_out(root: Path, tmp_path: Path, capsys) -> None:
    dest = tmp_path / "lb.md"
    assert main(["leaderboard", "--dir", str(root), "--metric", "recall", "--format", "md", "--out", str(dest)]) == 0
    assert dest.read_text() == capsys.readouterr().out
    assert main(["leaderboard", "--dir", str(root), "--format", "text", "--no-group", "--top", "1"]) == 0
    assert "(all)" in capsys.readouterr().out


def test_cli_config_defaults(root: Path, tmp_path: Path, capsys) -> None:
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"leaderboard": {"metric": "time", "format": "text", "top": 2}}}))
    assert main(["leaderboard", "--dir", str(root), "--config", str(cfg)]) == 0
    assert capsys.readouterr().out.startswith("leaderboard by time (asc")


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["leaderboard", "--dir", str(tmp_path / "missing")]) == 2
    (tmp_path / "r").mkdir()
    assert main(["leaderboard", "--dir", str(tmp_path / "r"), "--top", "-2"]) == 2
    assert main(["leaderboard", "--dir", str(tmp_path / "r")]) == 0


def test_runs_untouched(root: Path, capsys) -> None:
    before = sorted((p.relative_to(root), p.read_bytes()) for p in root.rglob("*") if p.is_file())
    main(["leaderboard", "--dir", str(root), "--format", "md"])
    capsys.readouterr()
    assert sorted((p.relative_to(root), p.read_bytes()) for p in root.rglob("*") if p.is_file()) == before


def test_nan_and_infinite_values_count_as_missing(tmp_path: Path, capsys) -> None:
    r = tmp_path / "runs"
    _make_run(r, "ok", total_s=5.0)
    nan = _make_run(r, "nan")
    s = json.loads((nan / "summary.json").read_text())
    (nan / "summary.json").write_text(json.dumps({**s, "total_s": float("nan")}))
    (nan / "eval.json").write_text('{"sites": {"recall": Infinity, "precision": 1.0}}')
    board = _board(lb.build(collect(r), metric="time"))
    assert [(e["name"], e["rank"]) for e in board] == [("ok", 1), ("nan", None)]
    assert board[1]["recall"] is None and board[1]["f1"] is None
    assert main(["leaderboard", "--dir", str(r)]) == 0
    def reject(tok: str) -> None:
        raise AssertionError(f"non-standard JSON token {tok}")

    json.loads(capsys.readouterr().out, parse_constant=reject)


def test_bad_config_metric_rejected_even_without_runs(tmp_path: Path) -> None:
    (tmp_path / "r").mkdir()
    assert main(["leaderboard", "--dir", str(tmp_path / "r"), "--set", "features.leaderboard.metric=nope"]) == 2


def test_out_refuses_run_directory(root: Path) -> None:
    target = root / "best" / "summary.json"
    before = target.read_text()
    assert main(["leaderboard", "--dir", str(root), "--out", str(target)]) == 2
    assert main(["leaderboard", "--dir", str(root), "--out", str(root / "best" / "lb.json")]) == 2
    assert target.read_text() == before and not (root / "best" / "lb.json").exists()
