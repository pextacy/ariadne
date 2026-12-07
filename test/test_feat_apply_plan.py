"""Tests for ariadne.features.apply_plan (``ariadne apply``): replay a plan.json without re-planning.

Offline and tmp_path only: a tiny calc repo with pytest tests, a hand-built plan whose edits
are recorded in dry-run coordinates, the real guard on offline SIE and the real test gate.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.core.types import Batch, Edit, MigrationSpec, Plan, Site
from ariadne.features import apply_plan as ap
from ariadne.features._apply_plan_replay import NO_EDITS_REASON, RecordedEdits

CALC = (
    "def add(a, b):\n"
    "    return a + b\n"
    "\n"
    "\n"
    "def mul(a, b):\n"
    "    return a * b\n"
    "\n"
    "\n"
    "def sub(a, b):\n"
    "    return a - b\n"
)
TEST_CALC = (
    "from calc import add, mul, sub\n"
    "\n"
    "\n"
    "def test_add():\n"
    "    assert add(2, 3) == 5\n"
    "\n"
    "\n"
    "def test_mul():\n"
    "    assert mul(2, 3) == 6\n"
    "\n"
    "\n"
    "def test_sub():\n"
    "    assert sub(5, 3) == 2\n"
)
GROWN_ADD = "    total = a\n    total += b\n    return total"


def _cfg(out_dir: Path) -> dict[str, Any]:
    return {
        "sie": {"mode": "offline"},
        "act": {"test_command": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                "test_timeout_s": 60, "work_branch_prefix": "ariadne/"},
        "guard": {"allow": [["python", "-m", "pytest"], ["git", "status"], ["git", "diff"], ["git", "ls-files"],
                            ["git", "checkout", "-b"]],
                  "deny_patterns": [r"rm\s+-rf", r"git\s+push", r"git\s+commit"], "guard_model_threshold": 0.5},
        "report": {"out_dir": str(out_dir)},
    }


def _site(sid: str, line: int, snippet: str, status: str = "pending", reason: str = "") -> Site:
    return Site(id=sid, chunk_id=f"calc.py::{sid}", path="calc.py", line=line, snippet=snippet,
                status=status, skip_reason=reason)  # type: ignore[arg-type]


def _plan() -> Plan:
    """Three batches recorded against the unmodified file (``ariadne plan`` dry-run coordinates)."""
    spec = MigrationSpec(id="swap", title="swap", description="t", source_api=["calc"], target_api=["calc"])
    return Plan(spec=spec, planner="offline-rules", batches=[
        # grows the file by two lines: later batches must be mapped down
        Batch(id="b01", risk="low", site_ids=["s_add"], edits=[
            Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b", new_text=GROWN_ADD,
                 site_ids=["s_add"])]),
        Batch(id="b02", risk="medium", site_ids=["s_mul"], edits=[
            Edit(path="calc.py", start_line=6, end_line=6, old_text="    return a * b", new_text="    return b * a",
                 site_ids=["s_mul"])]),
        # breaks test_sub: rolled back by the gate
        Batch(id="b03", risk="high", site_ids=["s_sub"], edits=[
            Edit(path="calc.py", start_line=10, end_line=10, old_text="    return a - b", new_text="    return b - a",
                 site_ids=["s_sub"])]),
    ])


def _sites() -> list[Site]:
    return [_site("s_add", 2, "    return a + b"), _site("s_mul", 6, "    return a * b"),
            _site("s_sub", 10, "    return a - b")]


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text(CALC)
    (repo / "test_calc.py").write_text(TEST_CALC)
    src = tmp_path / "src-run"
    src.mkdir()
    (src / "plan.json").write_text(json.dumps(_plan().to_dict()))
    (src / "sites.json").write_text(json.dumps([s.to_dict() for s in _sites()]))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(_cfg(tmp_path / "runs")))
    return {"repo": repo, "src": src, "cfg": cfg, "tmp": tmp_path}


def _cli(env: dict[str, Path], capsys: pytest.CaptureFixture[str], *extra: str) -> tuple[int, dict[str, Any]]:
    rc = main(["apply", "--config", str(env["cfg"]), "--repo", str(env["repo"]), "--from", str(env["src"]), *extra])
    out = capsys.readouterr().out
    return rc, (json.loads(out) if out.strip() else {})


def test_locate_recorded_mapped_anchor_and_stale(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text(CALC)
    replay = RecordedEdits({})
    mul = Edit(path="calc.py", start_line=6, end_line=6, old_text="    return a * b\n", new_text="x")
    assert replay.locate(mul, tmp_path).how == "recorded"

    replay.note_kept([Edit(path="calc.py", start_line=2, end_line=2, old_text="", new_text=GROWN_ADD)])
    (tmp_path / "calc.py").write_text(CALC.replace("    return a + b", GROWN_ADD))
    loc = replay.locate(mul, tmp_path)
    assert (loc.how, loc.placed.start_line, loc.placed.end_line) == ("mapped", 8, 8)

    # unknown shift (e.g. the file was edited by hand): found by its unique old_text
    (tmp_path / "calc.py").write_text("# header\n# more\n# more\n" + CALC)
    loc = RecordedEdits({}).locate(mul, tmp_path)
    assert (loc.how, loc.placed.start_line) == ("anchor", 9)
    assert RecordedEdits({}, anchor_search=False).locate(mul, tmp_path).how == "stale"

    gone = Edit(path="calc.py", start_line=6, end_line=6, old_text="    return a ** b", new_text="x")
    assert RecordedEdits({}).locate(gone, tmp_path).how == "stale"


def test_locate_ambiguous_missing_file_creation_and_insertion(tmp_path: Path) -> None:
    (tmp_path / "dup.py").write_text("x = 1\ny = 2\nx = 1\n")
    replay = RecordedEdits({})
    amb = replay.locate(Edit(path="dup.py", start_line=2, end_line=2, old_text="x = 1", new_text="x = 3"), tmp_path)
    assert amb.how == "ambiguous" and not amb.ok and "2 times" in amb.detail
    assert replay.locate(Edit(path="nope.py", start_line=1, end_line=1, old_text="a", new_text="b"),
                         tmp_path).how == "missing-file"
    assert replay.locate(Edit(path="new.py", start_line=1, end_line=0, old_text="", new_text="a = 1"),
                         tmp_path).how == "creation"
    ins = replay.locate(Edit(path="dup.py", start_line=2, end_line=1, old_text="", new_text="z = 0"), tmp_path)
    assert ins.ok and (ins.placed.start_line, ins.placed.end_line) == (2, 1)
    far = replay.locate(Edit(path="dup.py", start_line=40, end_line=39, old_text="", new_text="z"), tmp_path)
    assert far.how == "stale"


def test_locate_refuses_paths_outside_the_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "secret.py").write_text("x = 1\n")
    (repo / "link.py").symlink_to(tmp_path / "secret.py")
    replay = RecordedEdits({})
    for path in ("../secret.py", "link.py"):
        loc = replay.locate(Edit(path=path, start_line=1, end_line=1, old_text="x = 1", new_text="x = 2"), repo)
        assert loc.how == "outside-repo" and not loc.ok


def test_locate_line_numbers_ignore_form_feeds_like_the_editor(tmp_path: Path) -> None:
    # str.splitlines() also breaks at \f and U+2028; the editor does not.
    (tmp_path / "ff.py").write_text("a = 1\x0c # page\nb = 'x\u2028y'\nc = 3\n")
    loc = RecordedEdits({}).locate(Edit(path="ff.py", start_line=3, end_line=3, old_text="c = 3\n", new_text="c = 4\n"),
                                   tmp_path)
    assert (loc.how, loc.placed.start_line) == ("recorded", 3)


def test_edits_for_batch_is_all_or_nothing_and_keeps_prior_reasons(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text(CALC)
    good = Edit(path="calc.py", start_line=2, end_line=2, old_text="    return a + b", new_text="    return b + a",
                site_ids=["s1"])
    bad = Edit(path="calc.py", start_line=6, end_line=6, old_text="nope", new_text="x", site_ids=["s2"])
    sites = {"s1": _site("s1", 2, ""), "s2": _site("s2", 6, ""), "s3": _site("s3", 10, "")}
    spec = _plan().spec
    replay = RecordedEdits({"b1": [good, bad], "b2": [good], "b3": []}, {"s3": "kept on source"})
    assert replay.edits_for_batch(Batch(id="b1", risk="low", site_ids=["s1", "s2"]), sites, tmp_path, spec) == []
    assert "cannot be placed" in sites["s1"].skip_reason and "cannot be placed" in sites["s2"].skip_reason

    sites["s1"].skip_reason = ""
    edits = replay.edits_for_batch(Batch(id="b2", risk="low", site_ids=["s1", "s3"]), sites, tmp_path, spec)
    assert [e.start_line for e in edits] == [2]
    assert sites["s3"].skip_reason == "kept on source"
    sites["s3"].skip_reason = ""
    replay.prior_reasons = {}
    assert replay.edits_for_batch(Batch(id="b3", risk="low", site_ids=["s3"]), sites, tmp_path, spec) == []
    assert sites["s3"].skip_reason == NO_EDITS_REASON


def test_select_batches_only_skip_status_and_errors() -> None:
    plan = _plan()
    plan.batches[1].status = "rolled_back"
    assert ap.select_batches(plan, None, None, None) == ["b01", "b02", "b03"]
    assert ap.select_batches(plan, "b03, b01", None, None) == ["b01", "b03"]
    assert ap.select_batches(plan, None, "b02", None) == ["b01", "b03"]
    assert ap.select_batches(plan, None, None, "rolled_back") == ["b02"]
    with pytest.raises(ValueError, match="unknown batch id"):
        ap.select_batches(plan, "b09", None, None)
    with pytest.raises(ValueError, match="--status"):
        ap.select_batches(plan, None, None, "done")


def test_prepare_resets_selected_and_skips_the_rest() -> None:
    plan = _plan()
    for b in plan.batches:
        b.status, b.notes, b.test_result = "kept", "old", {"passed": True}
    sites = {s.id: s for s in _sites()}
    sites["s_add"].status, sites["s_add"].skip_reason = "skipped", "kept on source"
    recorded, prior = ap.prepare(plan, sites, ["b01", "b02"])
    assert set(recorded) == {"b01", "b02"} and prior == {"s_add": "kept on source"}
    assert [b.status for b in plan.batches] == ["pending", "pending", "skipped"]
    assert plan.batches[0].test_result == {} and plan.batches[2].notes == ap.NOT_SELECTED
    assert sites["s_add"].status == "pending" and sites["s_sub"].skip_reason == ap.NOT_SELECTED


def test_load_plan_rejects_bad_input(tmp_path: Path) -> None:
    p = tmp_path / "plan.json"
    p.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        ap.load_plan(p)
    p.write_text(json.dumps({"spec": {}, "batches": "x"}))
    with pytest.raises(ValueError, match="batches"):
        ap.load_plan(p)
    data = _plan().to_dict()
    data["batches"][1]["id"] = "b01"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        ap.load_plan(p)
    data = _plan().to_dict()
    data["batches"][0]["bogus"] = 1
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="malformed"):
        ap.load_plan(p)
    with pytest.raises(ValueError, match="not found"):
        ap.load_plan(tmp_path / "missing.json")


def test_synthesize_missing_sites_from_edits() -> None:
    plan = _plan()
    sites = {"s_add": _sites()[0]}
    added = ap.synthesize_missing_sites(plan, sites)
    assert added == ["s_mul", "s_sub"]
    assert (sites["s_mul"].path, sites["s_mul"].line, sites["s_mul"].risk) == ("calc.py", 6, "medium")


def test_cli_dry_run_reports_and_touches_nothing(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _cli(env, capsys)
    assert rc == 0, out
    assert out["dry_run"] is True and out["selected"] == ["b01", "b02", "b03"]
    assert all(b["ready"] for b in out["batches"]) and out["n_problems"] == 0
    assert out["batches"][0]["edits"][0]["how"] == "recorded"
    assert out["batches"][0]["edits"][0]["guard"]["allowed"] is True
    assert out["test_command"]["allowed"] is True
    assert (env["repo"] / "calc.py").read_text() == CALC
    assert not (env["tmp"] / "runs").exists()


def test_cli_dry_run_flags_stale_edits(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    (env["repo"] / "calc.py").write_text(CALC.replace("a * b", "a*b"))
    rc, out = _cli(env, capsys, "--only", "b02")
    assert rc == 1
    assert out["not_selected"] == ["b01", "b03"]
    assert out["batches"][0]["ready"] is False and "stale" in out["batches"][0]["problems"][0]


def test_cli_yes_executes_with_gate_and_writes_new_run(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    src_before = {p.name: p.read_text() for p in env["src"].iterdir()}
    out_dir = env["tmp"] / "out"
    rc, out = _cli(env, capsys, "--yes", "--out", str(out_dir))
    assert rc == 1, out  # b03 rolled back
    assert out["batches"] == {"pending": 0, "kept": 2, "rolled_back": 1, "skipped": 0}
    assert out["site_status"]["applied"] == 2 and out["site_status"]["rolled_back"] == 1
    assert (env["repo"] / "calc.py").read_text() == CALC.replace("    return a + b", GROWN_ADD).replace("a * b", "b * a")

    plan = json.loads((out_dir / "plan.json").read_text())
    assert [b["status"] for b in plan["batches"]] == ["kept", "kept", "rolled_back"]
    assert plan["batches"][1]["edits"][0]["start_line"] == 8  # relocated past b01's growth
    diff = (out_dir / "diff.patch").read_text()
    assert "+    return b * a" in diff and "b - a" not in diff
    for name in ("sites.json", "summary.json", "events.jsonl", "report.md", "report.json"):
        assert (out_dir / name).is_file(), name
    events = [json.loads(ln)["event"] for ln in (out_dir / "events.jsonl").read_text().splitlines()]
    assert "apply.start" in events and "act.batch.kept" in events and "apply.relocate" in events
    assert {p.name: p.read_text() for p in env["src"].iterdir()} == src_before


def test_cli_yes_only_one_batch_without_sites_json(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    (env["src"] / "sites.json").unlink()
    out_dir = env["tmp"] / "out"
    rc, out = _cli(env, capsys, "--yes", "--only", "b02", "--out", str(out_dir))
    assert rc == 0, out
    assert out["synthesized_sites"] == ["s_add", "s_mul", "s_sub"]
    assert out["batches"]["kept"] == 1 and out["batches"]["skipped"] == 2
    assert [r["id"] for r in out["batch_results"]] == ["b02"]
    assert (env["repo"] / "calc.py").read_text() == CALC.replace("a * b", "b * a")
    sites = {s["id"]: s for s in json.loads((out_dir / "sites.json").read_text())}
    assert sites["s_mul"]["status"] == "applied" and sites["s_add"]["skip_reason"] == ap.NOT_SELECTED


def test_cli_yes_stale_batch_is_skipped_whole(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    plan = _plan()
    plan.batches[0].edits.append(Edit(path="calc.py", start_line=4, end_line=4, old_text="gone", new_text="x",
                                      site_ids=["s_add"]))
    (env["src"] / "plan.json").write_text(json.dumps(plan.to_dict()))
    rc, out = _cli(env, capsys, "--yes", "--only", "b01", "--out", str(env["tmp"] / "out"))
    assert rc == 0
    assert out["batch_results"][0]["status"] == "skipped"
    assert "cannot be placed" in out["batch_results"][0]["notes"]
    assert (env["repo"] / "calc.py").read_text() == CALC


def test_cli_default_run_dir_under_out_dir(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _cli(env, capsys, "--yes", "--only", "b01")
    assert rc == 0
    run_dir = Path(out["run_dir"])
    assert run_dir.parent == (env["tmp"] / "runs").resolve() and run_dir.name.startswith("swap-apply-")
    assert (run_dir / "summary.json").is_file()


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_cli_yes_creates_work_branch_in_git_repo(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    repo = env["repo"]
    git = ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    subprocess.run([*git, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-qm", "init"], cwd=repo, check=True)
    rc, out = _cli(env, capsys, "--yes", "--only", "b02", "--out", str(env["tmp"] / "out"))
    assert rc == 0, out
    assert out["branch"].startswith("ariadne/swap-apply-")
    assert "+    return b * a" in (env["tmp"] / "out" / "diff.patch").read_text()


def test_cli_input_errors_exit_2(env: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["apply", "--config", str(env["cfg"]), "--repo", str(env["repo"])]) == 2
    taken = env["tmp"] / "taken"
    taken.mkdir()
    (taken / "x").write_text("x")
    assert _cli(env, capsys, "--yes", "--out", str(taken))[0] == 2
    assert _cli(env, capsys, "--yes", "--out", str(env["repo"] / "run"))[0] == 2
    assert _cli(env, capsys, "--only", "b01", "--skip", "b01")[0] == 2
    capsys.readouterr()
    assert main(["apply", "--config", str(env["cfg"]), "--repo", str(env["repo"]), "--from", str(env["src"]),
                 "--only", "zz"]) == 2
    assert "unknown batch id" in capsys.readouterr().err
    assert (env["repo"] / "calc.py").read_text() == CALC
