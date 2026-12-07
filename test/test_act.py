"""Tests for ariadne.act: the editor and the batch executor's test gate / rollback.

Everything runs offline: the guard uses SIE in offline mode, the planner is a
stub that returns pre-built edits, and the test gate runs pytest in a tiny
temporary repo with this interpreter.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from ariadne.act.editor import EditConflict, EditSyntaxError, apply_edits
from ariadne.act.runner import execute_plan
from ariadne.core.log import EventLog
from ariadne.core.sie import SIE
from ariadne.core.types import Batch, Edit, GuardDecision, MigrationSpec, Plan, Site
from ariadne.guard.policy import Guard, GuardBlocked

CALC = (
    "def add(a, b):\n"
    "    return a + b\n"
    "\n"
    "\n"
    "def mul(a, b):\n"
    "    return a * b\n"
)
TEST_CALC = (
    "from calc import add, mul\n"
    "\n"
    "\n"
    "def test_add():\n"
    "    assert add(2, 3) == 5\n"
    "\n"
    "\n"
    "def test_mul():\n"
    "    assert mul(2, 3) == 6\n"
)
TEST_LEGACY = (
    "def test_legacy_is_broken():\n"
    "    assert 1 == 2\n"
)


def _cfg() -> dict[str, Any]:
    return {
        "sie": {"mode": "offline"},
        "act": {
            "test_command": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            "test_timeout_s": 60,
        },
        "guard": {
            "allow": [["python", "-m", "pytest"]],
            "deny_patterns": [r"rm\s+-rf", r"git\s+push"],
            "guard_model_threshold": 0.5,
        },
    }


class AllowAllGuard:
    """Edit guard that allows everything, to exercise the editor's own checks."""

    def check_edit(self, edit: Edit) -> GuardDecision:
        return GuardDecision(allowed=True, subject=edit.path, kind="edit", policy="test")


class StubPlanner:
    """Returns the edits prepared for each batch id."""

    def __init__(self, edits_by_batch: dict[str, list[Edit]]):
        self.edits_by_batch = edits_by_batch

    def edits_for_batch(self, batch: Batch, sites: dict[str, Site], repo: Path, spec: MigrationSpec) -> list[Edit]:
        return list(self.edits_by_batch[batch.id])


@pytest.fixture
def guard() -> AllowAllGuard:
    return AllowAllGuard()


@pytest.fixture
def mini_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text(CALC)
    (repo / "test_calc.py").write_text(TEST_CALC)
    return repo


# editor.apply_edits


def test_exact_match_edit_is_applied(mini_repo: Path, guard: AllowAllGuard) -> None:
    edit = Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b\n",
                new_text="    return b + a\n", site_ids=["s1"])
    changed = apply_edits(mini_repo, [edit], guard)
    assert changed == ["calc.py"]
    assert (mini_repo / "calc.py").read_text() == CALC.replace("a + b", "b + a")


def test_old_text_without_trailing_newline_still_matches(mini_repo: Path, guard: AllowAllGuard) -> None:
    edit = Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b", new_text="    return b + a")
    apply_edits(mini_repo, [edit], guard)
    assert (mini_repo / "calc.py").read_text() == CALC.replace("a + b", "b + a")


def test_mismatched_old_text_raises_and_leaves_file(mini_repo: Path, guard: AllowAllGuard) -> None:
    edit = Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a - b\n", new_text="    return 0\n")
    with pytest.raises(EditConflict, match="old_text does not match"):
        apply_edits(mini_repo, [edit], guard)
    assert (mini_repo / "calc.py").read_text() == CALC


def test_whitespace_difference_is_not_an_exact_match(mini_repo: Path, guard: AllowAllGuard) -> None:
    edit = Edit(path="calc.py", start_line=2, end_line=2, old_text="  return a + b\n", new_text="    return 0\n")
    with pytest.raises(EditConflict):
        apply_edits(mini_repo, [edit], guard)
    assert (mini_repo / "calc.py").read_text() == CALC


def test_multiple_edits_apply_bottom_up_with_original_line_numbers(mini_repo: Path, guard: AllowAllGuard) -> None:
    # The first edit grows the file by two lines; the second still uses pre-batch numbering.
    top = Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b\n",
               new_text="    total = a\n    total += b\n    return total\n")
    bottom = Edit(path="calc.py", start_line=5, end_line=6, old_text="def mul(a, b):\n    return a * b\n",
                  new_text="def mul(a, b):\n    return b * a\n")
    changed = apply_edits(mini_repo, [top, bottom], guard)
    assert changed == ["calc.py"]
    assert (mini_repo / "calc.py").read_text() == (
        "def add(a, b):\n"
        "    total = a\n"
        "    total += b\n"
        "    return total\n"
        "\n"
        "\n"
        "def mul(a, b):\n"
        "    return b * a\n"
    )


def test_edit_order_in_list_does_not_matter(tmp_path: Path, guard: AllowAllGuard) -> None:
    def run(order: list[int]) -> str:
        repo = tmp_path / f"r{''.join(map(str, order))}"
        repo.mkdir()
        (repo / "calc.py").write_text(CALC)
        edits = [
            Edit(path="calc.py", start_line=1, end_line=1, old_text="def add(a, b):\n", new_text="def plus(a, b):\n"),
            Edit(path="calc.py", start_line=4, end_line=3, old_text="", new_text="# inserted\n"),
            Edit(path="calc.py", start_line=6, end_line=6, old_text="    return a * b\n",
                 new_text="    result = a * b\n    return result\n"),
        ]
        apply_edits(repo, [edits[i] for i in order], guard)
        return (repo / "calc.py").read_text()

    expected = (
        "def plus(a, b):\n"
        "    return a + b\n"
        "\n"
        "# inserted\n"
        "\n"
        "def mul(a, b):\n"
        "    result = a * b\n"
        "    return result\n"
    )
    assert run([0, 1, 2]) == expected
    assert run([2, 1, 0]) == expected


def test_overlapping_edits_are_refused(mini_repo: Path, guard: AllowAllGuard) -> None:
    a = Edit(path="calc.py", start_line=1, end_line=2, old_text="def add(a, b):\n    return a + b\n",
             new_text="def add(a, b):\n    return b + a\n")
    b = Edit(path="calc.py", start_line=2, end_line=3, old_text="    return a + b\n\n", new_text="    return 0\n\n")
    with pytest.raises(EditConflict, match="overlapping"):
        apply_edits(mini_repo, [a, b], guard)
    assert (mini_repo / "calc.py").read_text() == CALC


def test_two_insertions_at_same_point_are_refused(mini_repo: Path, guard: AllowAllGuard) -> None:
    a = Edit(path="calc.py", start_line=3, end_line=2, old_text="", new_text="X = 1\n")
    b = Edit(path="calc.py", start_line=3, end_line=2, old_text="", new_text="Y = 2\n")
    with pytest.raises(EditConflict, match="overlapping"):
        apply_edits(mini_repo, [a, b], guard)
    assert (mini_repo / "calc.py").read_text() == CALC


def test_adjacent_edits_are_not_overlapping(mini_repo: Path, guard: AllowAllGuard) -> None:
    a = Edit(path="calc.py", start_line=1, end_line=1, old_text="def add(a, b):\n", new_text="def add(x, y):\n")
    b = Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b\n", new_text="    return x + y\n")
    apply_edits(mini_repo, [a, b], guard)
    assert (mini_repo / "calc.py").read_text().startswith("def add(x, y):\n    return x + y\n")


def test_syntax_error_raises_and_file_is_untouched(mini_repo: Path, guard: AllowAllGuard) -> None:
    before = (mini_repo / "calc.py").read_bytes()
    edit = Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b\n", new_text="    return a +\n")
    with pytest.raises(EditSyntaxError, match="calc.py"):
        apply_edits(mini_repo, [edit], guard)
    assert (mini_repo / "calc.py").read_bytes() == before


def test_syntax_error_in_one_file_writes_no_file(mini_repo: Path, guard: AllowAllGuard) -> None:
    good = Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b\n", new_text="    return b + a\n")
    bad = Edit(path="test_calc.py", start_line=1, end_line=1, old_text="from calc import add, mul\n",
               new_text="from calc import (add, mul\n")
    with pytest.raises(EditSyntaxError):
        apply_edits(mini_repo, [good, bad], guard)
    assert (mini_repo / "calc.py").read_text() == CALC
    assert (mini_repo / "test_calc.py").read_text() == TEST_CALC


def test_line_range_outside_file_is_a_conflict(mini_repo: Path, guard: AllowAllGuard) -> None:
    edit = Edit(path="calc.py", start_line=50, end_line=50, old_text="x\n", new_text="y\n")
    with pytest.raises(EditConflict, match="outside the file"):
        apply_edits(mini_repo, [edit], guard)


def test_path_escaping_repo_is_a_conflict(mini_repo: Path, guard: AllowAllGuard) -> None:
    (mini_repo.parent / "outside.py").write_text("x = 1\n")
    edit = Edit(path="../outside.py", start_line=1, end_line=1, old_text="x = 1\n", new_text="x = 2\n")
    with pytest.raises(EditConflict, match="outside the repo"):
        apply_edits(mini_repo, [edit], guard)
    assert (mini_repo.parent / "outside.py").read_text() == "x = 1\n"


def test_real_guard_blocks_dangerous_edit_before_writing(mini_repo: Path) -> None:
    cfg = _cfg()
    real_guard = Guard(cfg, SIE(cfg, mode="offline"), repo=mini_repo)
    edit = Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b\n",
                new_text="    import os\n    os.system('echo hi')\n    return a + b\n")
    with pytest.raises(GuardBlocked):
        apply_edits(mini_repo, [edit], real_guard)
    assert (mini_repo / "calc.py").read_text() == CALC


# runner.execute_plan


def _site(sid: str, line: int, snippet: str) -> Site:
    return Site(id=sid, chunk_id=f"calc.py::{sid}", path="calc.py", line=line, snippet=snippet)


def _plan_and_sites() -> tuple[Plan, dict[str, Site], StubPlanner]:
    spec = MigrationSpec(id="swap", title="swap operands", description="test", source_api=["a + b"], target_api=["b + a"])
    sites = {
        "s_add": _site("s_add", 2, "    return a + b"),
        "s_mul": _site("s_mul", 6, "    return a * b"),
    }
    plan = Plan(
        spec=spec,
        batches=[Batch(id="b01", risk="low", site_ids=["s_add"]),
                 Batch(id="b02", risk="high", site_ids=["s_mul"])],
        planner="test-stub",
    )
    planner = StubPlanner({
        # passes the tests
        "b01": [Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b\n",
                     new_text="    return b + a\n", site_ids=["s_add"])],
        # deliberately breaks test_mul
        "b02": [Edit(path="calc.py", start_line=6, end_line=6, old_text="    return a * b\n",
                     new_text="    return a * b + 1\n", site_ids=["s_mul"])],
    })
    return plan, sites, planner


def _run(repo: Path, tmp_path: Path, plan: Plan, sites: dict[str, Site], planner: StubPlanner) -> tuple[Plan, EventLog]:
    cfg = _cfg()
    log = EventLog(tmp_path / "run")
    real_guard = Guard(cfg, SIE(cfg, log, mode="offline"), log, repo=repo)
    return execute_plan(plan, sites, repo, planner, real_guard, cfg, log), log


def test_execute_plan_keeps_passing_batch_and_rolls_back_failing_one(mini_repo: Path, tmp_path: Path) -> None:
    plan, sites, planner = _plan_and_sites()
    out, log = _run(mini_repo, tmp_path, plan, sites, planner)

    b01, b02 = out.batches
    assert b01.status == "kept", b01.notes
    assert b01.test_result["passed"] is True
    assert b02.status == "rolled_back"
    assert b02.test_result["passed"] is False
    assert "tests failed" in b02.notes
    assert sites["s_add"].status == "applied"
    assert sites["s_mul"].status == "rolled_back"
    assert sites["s_mul"].skip_reason

    # Batch 1 stays on disk, batch 2 was restored.
    assert (mini_repo / "calc.py").read_text() == CALC.replace("a + b", "b + a")
    assert "baseline tests" in out.notes
    assert log.of("act.batch.rolled_back") and log.of("act.batch.kept")


def test_execute_plan_rolls_back_syntax_error_batch(mini_repo: Path, tmp_path: Path) -> None:
    plan, sites, planner = _plan_and_sites()
    planner.edits_by_batch["b02"] = [Edit(path="calc.py", start_line=6, end_line=6, old_text="    return a * b\n",
                                          new_text="    return a *\n", site_ids=["s_mul"])]
    out, _ = _run(mini_repo, tmp_path, plan, sites, planner)
    assert out.batches[0].status == "kept"
    assert out.batches[1].status == "rolled_back"
    assert "EditSyntaxError" in out.batches[1].notes
    assert (mini_repo / "calc.py").read_text() == CALC.replace("a + b", "b + a")


def test_baseline_failures_do_not_block_batches(mini_repo: Path, tmp_path: Path) -> None:
    (mini_repo / "test_legacy.py").write_text(TEST_LEGACY)
    plan, sites, planner = _plan_and_sites()
    out, log = _run(mini_repo, tmp_path, plan, sites, planner)

    baseline = log.of("act.baseline")[0]
    assert baseline["passed"] is False
    assert any("test_legacy_is_broken" in i for i in baseline["failed_ids"])
    assert "baseline tests red" in out.notes

    b01, b02 = out.batches
    assert b01.status == "kept", b01.notes
    assert b01.test_result["gate"] == "no-new-failures"
    assert b01.test_result["new_failures"] == []
    assert b02.status == "rolled_back"
    assert any("test_mul" in i for i in b02.test_result["new_failures"])
    assert (mini_repo / "calc.py").read_text() == CALC.replace("a + b", "b + a")
    assert (mini_repo / "test_legacy.py").read_text() == TEST_LEGACY


# regressions


def test_failed_write_rolls_back_the_file_it_truncated(mini_repo: Path, guard: AllowAllGuard,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    real_write = Path.write_bytes

    def flaky_write(self: Path, data: bytes) -> int:
        if self.name == "test_calc.py" and data != TEST_CALC.encode():
            real_write(self, data[:5])  # the file is truncated and half written, then the disk fails
            raise OSError(28, "No space left on device")
        return real_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky_write)
    edits = [Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b", new_text="    return b + a"),
             Edit(path="test_calc.py", start_line=5, end_line=5, old_text="    assert add(2, 3) == 5",
                  new_text="    assert add(3, 2) == 5")]
    with pytest.raises(OSError):
        apply_edits(mini_repo, edits, guard)
    assert (mini_repo / "calc.py").read_text() == CALC
    assert (mini_repo / "test_calc.py").read_text() == TEST_CALC


def test_restore_puts_back_every_file_it_can_and_reports_the_rest(mini_repo: Path, tmp_path: Path) -> None:
    from ariadne.act.workspace import Workspace, WorkspaceError

    ws = Workspace(mini_repo, guard=None, run_dir=tmp_path / "run")  # type: ignore[arg-type]
    token = ws.snapshot(["calc.py", "test_calc.py", "pkg/new.py"])
    (mini_repo / "calc.py").write_text("changed\n")
    (mini_repo / "test_calc.py").write_text("changed\n")
    (mini_repo / "pkg").mkdir()
    (mini_repo / "pkg" / "new.py").write_text("x = 1\n")
    (mini_repo / "calc.py").chmod(0o444)  # cannot be restored
    try:
        with pytest.raises(WorkspaceError, match="calc.py"):
            ws.restore(token)
    finally:
        (mini_repo / "calc.py").chmod(0o644)
    assert (mini_repo / "test_calc.py").read_text() == TEST_CALC
    assert not (mini_repo / "pkg").exists()


def test_batch_that_makes_the_suite_collect_nothing_is_rolled_back(mini_repo: Path, tmp_path: Path) -> None:
    plan, sites, planner = _plan_and_sites()
    plan.batches = plan.batches[:1]
    # A new conftest that ignores every test file: pytest exits 5 ("no tests ran"), which is not green.
    planner.edits_by_batch["b01"] = [Edit(path="conftest.py", start_line=1, end_line=0, old_text="",
                                          new_text='collect_ignore_glob = ["*"]\n', site_ids=["s_add"])]
    out, _ = _run(mini_repo, tmp_path, plan, sites, planner)
    b01 = out.batches[0]
    assert b01.status == "rolled_back", b01.notes
    assert b01.test_result["tests_ran"] is False
    assert not (mini_repo / "conftest.py").exists()


def test_full_run_strips_exitfirst_from_short_option_clusters() -> None:
    from ariadne.act.runner import _strip_exitfirst

    argv = ["python", "-m", "pytest", "-xq", "-rx", "-kx", "--sw", "-x", "--maxfail", "1", "-vx"]
    assert _strip_exitfirst(argv) == ["python", "-m", "pytest", "-q", "-rx", "-kx", "-v"]


def test_include_baseline_adds_files_only_the_batch_workspace_saw(mini_repo: Path, tmp_path: Path) -> None:
    from ariadne.act.workspace import Workspace

    sites_ws = Workspace(mini_repo, guard=None, run_dir=tmp_path / "baseline")  # type: ignore[arg-type]
    sites_ws.snapshot(["calc.py"])
    batch_ws = Workspace(mini_repo, guard=None, run_dir=tmp_path / "run")  # type: ignore[arg-type]
    batch_ws.snapshot(["test_calc.py"])
    (mini_repo / "test_calc.py").write_text(TEST_CALC.replace("(2, 3) == 5", "(3, 2) == 5"))
    assert "test_calc.py" not in sites_ws.diff()  # non-git target: only snapshotted paths are diffed
    sites_ws.include_baseline(batch_ws)
    assert "+    assert add(3, 2) == 5" in sites_ws.diff()


def test_cli_expands_user_in_path_arguments() -> None:
    from ariadne.cli import build_parser

    args = build_parser().parse_args(["index", "--repo=~/some-repo", "--config=~/cfg.json"])
    assert args.repo == Path.home() / "some-repo"
    assert args.config == Path.home() / "cfg.json"
