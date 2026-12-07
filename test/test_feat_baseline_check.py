"""Tests for the ``baseline-check`` feature: CI gate on run metrics vs a saved baseline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features.baseline_check import compare, parse_tolerance, render_md, run_metrics


def _run(tmp_path: Path, name: str = "run", *, recall: float = 1.0, precision: float = 0.9, kept: int = 3,
         rolled: int = 1, total_s: float = 100.0, dry_run: bool = False, residue: int | None = None) -> Path:
    run = tmp_path / name
    run.mkdir()
    batches = [{"id": f"b{i}", "risk": "low", "site_ids": [], "status": "kept"} for i in range(kept)]
    batches += [{"id": f"r{i}", "risk": "high", "site_ids": [], "status": "rolled_back"} for i in range(rolled)]
    (run / "plan.json").write_text(json.dumps({"spec": {"id": "s"}, "batches": batches, "planner": "offline-rules"}))
    (run / "eval.json").write_text(json.dumps({"sites": {"recall": recall, "precision": precision},
                                               "retrieval": {"recall": 1.0, "precision": 0.5}}))
    (run / "summary.json").write_text(json.dumps({"spec": "s", "dry_run": dry_run, "total_s": total_s}))
    if residue is not None:
        (run / "residue.json").write_text(json.dumps({"counts": {"unexpected": residue, "expected": 4}}))
    return run


def _cli(capsys: pytest.CaptureFixture, *argv: object) -> tuple[int, str, str]:
    rc = main(["baseline-check", *map(str, argv)])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_run_metrics_full(tmp_path: Path) -> None:
    m = run_metrics(_run(tmp_path, residue=2))
    assert m == {"sites_recall": 1.0, "sites_precision": 0.9, "retrieval_recall": 1.0, "retrieval_precision": 0.5,
                 "rollback_count": 1.0, "kept_batch_ratio": 0.75, "total_s": 100.0, "residue_count": 2.0}


def test_run_metrics_dry_run_has_no_batch_metrics(tmp_path: Path) -> None:
    m = run_metrics(_run(tmp_path, dry_run=True))
    assert "rollback_count" not in m and "kept_batch_ratio" not in m and "residue_count" not in m


def test_run_metrics_explicit_residue_file(tmp_path: Path) -> None:
    run = _run(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"x": 1}))
    with pytest.raises(ValueError, match="residue"):
        run_metrics(run, bad)
    good = tmp_path / "res.json"
    good.write_text(json.dumps({"counts": {"unexpected": 0}}))
    assert run_metrics(run, good)["residue_count"] == 0.0


def test_parse_tolerance() -> None:
    assert parse_tolerance("0.02") == (0.02, False) and parse_tolerance("25%") == (25.0, True)
    assert parse_tolerance(0) == (0.0, False)
    for bad in ("-1", "abc", True, "5%%"):
        with pytest.raises(ValueError):
            parse_tolerance(bad)


def test_compare_directions_and_tolerances() -> None:
    base = {"sites_recall": 1.0, "sites_precision": 0.9, "total_s": 100.0, "rollback_count": 1.0,
            "residue_count": 0.0}
    cur = {"sites_recall": 0.99, "sites_precision": 0.89, "total_s": 140.0, "rollback_count": 0.0,
           "kept_batch_ratio": 1.0}
    tol = {"sites_recall": "0", "sites_precision": "0.02", "total_s": "50%", "rollback_count": "0"}
    rows = {r["metric"]: r for r in compare(cur, base, tol)}
    assert rows["sites_recall"]["status"] == "regressed"
    assert rows["sites_precision"]["status"] == "ok" and rows["sites_precision"]["allowed"] == 0.02
    assert rows["total_s"]["status"] == "ok" and rows["total_s"]["allowed"] == 50.0
    assert rows["rollback_count"]["status"] == "improved"
    assert rows["residue_count"]["status"] == "missing" and rows["kept_batch_ratio"]["status"] == "new"
    rows = {r["metric"]: r for r in compare({"total_s": 151.0}, {"total_s": 100.0}, tol)}
    assert rows["total_s"]["status"] == "regressed"


def test_save_then_pass(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    run, base = _run(tmp_path), tmp_path / "baseline.json"
    rc, out, _ = _cli(capsys, "--run", run, "--baseline", base, "--save", "--tolerance", "total_s=10%")
    assert rc == 0 and json.loads(out)["tolerances"]["total_s"] == "10%"
    doc = json.loads(base.read_text())
    assert doc["format"] == "ariadne-baseline" and doc["metrics"]["kept_batch_ratio"] == 0.75
    rc, out, _ = _cli(capsys, "--run", run, "--baseline", base)
    assert rc == 0 and json.loads(out)["ok"] is True
    rc, _, err = _cli(capsys, "--run", run, "--baseline", base, "--save")
    assert rc == 2 and "already exists" in err
    assert _cli(capsys, "--run", run, "--baseline", base, "--save", "--force")[0] == 0
    # --save creates the baseline's parent directories (e.g. a fresh ci/ dir)
    nested = tmp_path / "ci" / "new" / "baseline.json"
    assert _cli(capsys, "--run", run, "--baseline", nested, "--save")[0] == 0 and nested.is_file()


def test_regression_fails_with_table(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    base = tmp_path / "baseline.json"
    _cli(capsys, "--run", _run(tmp_path, "good"), "--baseline", base, "--save")
    bad = _run(tmp_path, "bad", recall=0.95, kept=2, rolled=2, total_s=120.0)
    rc, out, err = _cli(capsys, "--run", bad, "--baseline", base)
    res = json.loads(out)
    assert rc == 1 and not res["ok"]
    assert set(res["regressions"]) == {"sites_recall", "kept_batch_ratio", "rollback_count"}
    assert "regressed" in err and "sites_recall" in err  # human table on stderr for CI logs
    rc, out, _ = _cli(capsys, "--run", bad, "--baseline", base, "--format", "md")
    assert rc == 1 and out.startswith("# Baseline check: **FAIL**") and "| sites_recall | higher |" in out
    # a looser CLI tolerance lets the same run pass
    rc, _, _ = _cli(capsys, "--run", bad, "--baseline", base, "--tolerance", "sites_recall=0.1",
                    "--tolerance", "kept_batch_ratio=0.5", "--tolerance", "rollback_count=1")
    assert rc == 0


def test_baseline_file_tolerances_apply(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    base = tmp_path / "baseline.json"
    base.write_text(json.dumps({"format": "ariadne-baseline", "version": 1,
                                "metrics": {"total_s": 10.0}, "tolerances": {"total_s": "1000%"}}))
    rc, out, _ = _cli(capsys, "--run", _run(tmp_path), "--baseline", base)
    assert rc == 0 and json.loads(out)["rows"][-1]["status"] == "ok"


def test_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    run = _run(tmp_path)
    rc, _, err = _cli(capsys, "--run", run, "--baseline", tmp_path / "missing.json")
    assert rc == 2 and "not found" in err
    junk = tmp_path / "junk.json"
    junk.write_text(json.dumps({"metrics": {}}))
    assert _cli(capsys, "--run", run, "--baseline", junk)[0] == 2
    junk.write_text(json.dumps({"format": "ariadne-baseline", "metrics": {"bogus": 1}}))
    rc, _, err = _cli(capsys, "--run", run, "--baseline", junk)
    assert rc == 2 and "bogus" in err
    rc, _, err = _cli(capsys, "--run", run, "--baseline", tmp_path / "b.json", "--save", "--tolerance", "nope=1")
    assert rc == 2 and "unknown metric" in err
    rc, _, err = _cli(capsys, "--run", tmp_path / "norun", "--baseline", tmp_path / "b.json", "--save")
    assert rc == 2


def test_render_md_pass() -> None:
    r = {"ok": True, "run": "r", "baseline": "b", "rows": [
        {"metric": "total_s", "better": "lower", "baseline": 1.0, "current": 1.0, "delta": 0.0, "allowed": 0.5,
         "status": "ok"}]}
    assert render_md(r).startswith("# Baseline check: **PASS**")
