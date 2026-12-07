"""Tests for ariadne.features.batch_bisect (`ariadne bisect`).

Offline: a tiny tmp repo with a pytest suite run by this interpreter through the Guard
(SIE offline), and a hand-written run directory (plan.json, summary.json, snapshots).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.core.types import Edit
from ariadne.features import batch_bisect as bb

CALC = (
    "X = 1\n"
    "Y = 1\n"
    "\n"
    "\n"
    "def add(a, b):\n"
    "    return a + b\n"
    "\n"
    "\n"
    "def mul(a, b):\n"
    "    return a * b\n"
    "\n"
    "\n"
    "def neg(a):\n"
    "    return -a\n"
)
TEST_CALC = (
    "import calc\n"
    "\n"
    "\n"
    "def test_add():\n"
    "    assert calc.add(2, 3) == 5\n"
    "\n"
    "\n"
    "def test_mul():\n"
    "    assert calc.mul(2, 3) == 6\n"
    "\n"
    "\n"
    "def test_budget():\n"
    "    assert calc.X + calc.Y < 4\n"
)
TEST_CMD = json.dumps([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"])


def _edit(line: int, old: str, new: str, site: str) -> dict[str, Any]:
    return Edit(path="calc.py", start_line=line, end_line=line, old_text=old, new_text=new,
                site_ids=[site], rationale=f"rewrite {site}").to_dict()


HARMLESS_ADD = _edit(6, "    return a + b", "    return b + a", "calc.py::add#6")
BREAK_MUL = _edit(10, "    return a * b", "    return a + b", "calc.py::mul#10")
HARMLESS_NEG = _edit(14, "    return -a", "    return 0 - a", "calc.py::neg#14")
BUMP_X = _edit(1, "X = 1", "X = 2", "calc.py::X#1")
BUMP_Y = _edit(2, "Y = 1", "Y = 2", "calc.py::Y#2")


def _repo(tmp_path: Path, calc: str = CALC) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text(calc)
    (repo / "test_calc.py").write_text(TEST_CALC)
    return repo


def _run(tmp_path: Path, repo: Path, batches: list[dict[str, Any]], *, snapshot: str | None = None) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    spec = {"id": "demo", "title": "t", "description": "d", "source_api": ["a"], "target_api": ["b"]}
    (run / "plan.json").write_text(json.dumps({"spec": spec, "batches": batches, "planner": "offline-rules"}))
    (run / "summary.json").write_text(json.dumps({"spec": "demo", "repo": str(repo), "dry_run": False}))
    if snapshot is not None:
        snap = run / "baseline" / "snapshots" / "s001"
        (snap / "files").mkdir(parents=True)
        (snap / "files" / "calc.py").write_text(snapshot)
        (snap / "manifest.json").write_text(json.dumps({"existing": ["calc.py"], "missing": [], "new_dirs": []}))
    return run


def _batch(bid: str, status: str, edits: list[dict[str, Any]], duration: float = 2.0) -> dict[str, Any]:
    return {"id": bid, "risk": "low", "site_ids": [s for e in edits for s in e["site_ids"]], "edits": edits,
            "status": status, "test_result": {"duration_s": duration} if edits else {}, "notes": ""}


def _bisect(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any]]:
    rc = main(["bisect", "--set", f"act.test_command={TEST_CMD}", *argv])
    return rc, json.loads(capsys.readouterr().out)


def test_run_bounds() -> None:
    assert bb.run_bounds(1) == {"min": 2, "max": 2}
    assert bb.run_bounds(8) == {"min": 6, "max": 31}


def test_pick_batch_and_errors(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [_batch("b01", "kept", [HARMLESS_ADD]), _batch("b02", "rolled_back", [BREAK_MUL]),
                                _batch("b03", "rolled_back", [HARMLESS_NEG]), _batch("b04", "skipped", [])])
    inp = bb.load_input(run, None, None)
    assert inp.batch.id == "b02" and inp.other_rolled_back == ["b03"] and inp.repo == repo.resolve()
    assert [b.id for b in bb.prior_kept(inp.plan, inp.batch)] == ["b01"]
    with pytest.raises(ValueError, match="not in plan.json"):
        bb.load_input(run, "b99", None)
    with pytest.raises(ValueError, match="no recorded edits"):
        bb.load_input(run, "b04", None)
    with pytest.raises(ValueError, match="not a directory"):
        bb.load_input(run, None, tmp_path / "missing")


def test_resolve_base(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [_batch("b01", "rolled_back", [BREAK_MUL])])
    assert bb.resolve_base(run, "auto") == "as-is"
    with pytest.raises(ValueError, match="no baseline snapshots"):
        bb.resolve_base(run, "snapshots")


def test_dry_run_prints_plan_and_touches_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [_batch("b01", "rolled_back", [HARMLESS_ADD, BREAK_MUL, HARMLESS_NEG])])
    before = sorted(p.name for p in tmp_path.rglob("*"))
    rc, out = _bisect(capsys, "--run", str(run))
    assert rc == 0 and out["dry_run"] and out["batch"] == "b01" and out["n_edits"] == 3
    plan = out["plan"]
    assert plan["base"] == "as-is" and plan["test_runs"] == {"min": 5, "max": 11}
    assert plan["estimated_seconds"] == {"min": 10.0, "max": 22.0}
    assert "apply edits [0, 1] and run the tests" in plan["steps"][2]
    assert sorted(p.name for p in tmp_path.rglob("*")) == before


def test_single_culprit_found(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [_batch("b01", "rolled_back", [HARMLESS_ADD, BREAK_MUL, HARMLESS_NEG])])
    rc, out = _bisect(capsys, "--run", str(run), "--yes", "--workdir", str(tmp_path / "work"))
    assert rc == 0 and out["outcome"] == "found"
    assert [c["index"] for c in out["culprits"]] == [1]
    assert out["culprit_site_ids"] == ["calc.py::mul#10"]
    assert out["other_site_ids"] == ["calc.py::add#6", "calc.py::neg#14"]
    assert out["rest_passes"] is True
    assert out["n_test_runs"] == len([t for t in out["trials"] if "summary" in t])
    assert out["baseline"]["passed"] is True
    assert (repo / "calc.py").read_text() == CALC  # original repo untouched
    assert list((tmp_path / "work").iterdir()) == []  # temp copy removed


def test_interacting_culprits(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [_batch("b01", "rolled_back", [BUMP_X, HARMLESS_ADD, BUMP_Y, HARMLESS_NEG])])
    rc, out = _bisect(capsys, "--run", str(run), "--yes")
    assert rc == 0 and out["outcome"] == "found"
    assert sorted(c["index"] for c in out["culprits"]) == [0, 2]
    assert out["rest_passes"] is True


def test_snapshot_base_replays_kept_batches(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The repo now holds the kept b01 edit plus junk; the snapshot holds the pre-run file.
    current = CALC.replace("    return a + b", "    return b + a").replace("    return -a", "    return -a  # later")
    repo = _repo(tmp_path, current)
    run = _run(tmp_path, repo, [_batch("b01", "kept", [HARMLESS_ADD]), _batch("b02", "rolled_back",
                                                                             [BREAK_MUL, HARMLESS_NEG])],
               snapshot=CALC)
    rc, out = _bisect(capsys, "--run", str(run), "--yes")
    assert rc == 0 and out["base"] == "snapshots" and out["replayed_batches"] == ["b01"]
    assert [c["index"] for c in out["culprits"]] == [0]
    assert (repo / "calc.py").read_text() == current


def test_not_reproduced_and_budget(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [_batch("b01", "rolled_back", [HARMLESS_ADD, HARMLESS_NEG])])
    rc, out = _bisect(capsys, "--run", str(run), "--yes")
    assert rc == 1 and out["outcome"] == "not_reproduced" and out["culprits"] == []
    (tmp_path / "run").rename(tmp_path / "run-old")
    run = _run(tmp_path, repo, [_batch("b01", "rolled_back", [HARMLESS_ADD, BREAK_MUL, HARMLESS_NEG])])
    rc, out = _bisect(capsys, "--run", str(run), "--yes", "--max-runs", "2")
    assert rc == 1 and out["outcome"] == "budget_exhausted" and out["n_test_runs"] == 2


def test_unappliable_edit_counts_as_failing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    drifted = _edit(14, "    return a", "    return 0", "calc.py::neg#14")  # old_text does not match
    run = _run(tmp_path, repo, [_batch("b01", "rolled_back", [HARMLESS_ADD, drifted])])
    rc, out = _bisect(capsys, "--run", str(run), "--yes")
    assert rc == 0 and [c["index"] for c in out["culprits"]] == [1]
    assert any("EditConflict" in t.get("apply_error", "") for t in out["trials"])


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [_batch("b01", "kept", [HARMLESS_ADD])])
    assert main(["bisect", "--run", str(run)]) == 2
    assert "no rolled-back batch" in capsys.readouterr().err
    assert main(["bisect", "--run", str(run), "--batch", "b01", "--max-runs", "1"]) == 2
    assert main(["bisect", "--run", str(run), "--batch", "b01", "--tests=-k"]) == 2
    assert main(["bisect", "--run", str(run), "--batch", "b01", "--keep"]) == 2
    assert main(["bisect", "--run", str(tmp_path / "nope")]) == 2
    (run / "plan.json").write_text(json.dumps({"spec": "x", "batches": []}))  # AttributeError in from_dict
    assert main(["bisect", "--run", str(run)]) == 2
    assert "not a valid plan" in capsys.readouterr().err
