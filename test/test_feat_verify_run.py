"""Tests for ariadne.features.verify_run (``ariadne verify-run``) and its patch applier.

Offline and tmp_path only: tiny fake repos, run dirs with snapshot manifests and hand-written
patches; the real guard on offline SIE runs the test command in the temporary copy.
"""
from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import _verify_run_patch as vp
from ariadne.features import verify_run as vr

OLD_CALC = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n"
NEW_CALC = "def add(a, b):\n    return b + a\n\n\ndef mul(a, b):\n    return a * b\n"
TEST_CALC = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def _diff(rel: str, old: str | None, new: str | None) -> str:
    a = f"a/{rel}" if old is not None else "/dev/null"
    b = f"b/{rel}" if new is not None else "/dev/null"
    out = []
    for line in difflib.unified_diff((old or "").splitlines(True), (new or "").splitlines(True), a, b):
        out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(out)


def _cfg_file(tmp_path: Path) -> Path:
    cfg: dict[str, Any] = {
        "sie": {"mode": "offline"},
        "act": {"test_command": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                "test_timeout_s": 60},
        "guard": {"allow": [["python", "-m", "pytest"]], "deny_patterns": [r"rm\s+-rf"],
                  "guard_model_threshold": 0.5},
        "features": {"verify-run": {"tmp_dir": str(tmp_path / "tmp")}},
    }
    (tmp_path / "tmp").mkdir(exist_ok=True)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    return path


def _make_run(tmp_path: Path, *, migrated: bool = True, patch: str | None = None) -> tuple[Path, Path]:
    """A repo in its post-run state (``migrated``) and a run dir with a baseline snapshot of calc.py."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text(NEW_CALC if migrated else OLD_CALC)
    (repo / "test_calc.py").write_text(TEST_CALC)
    run = tmp_path / "run"
    snap = run / "baseline" / "snapshots" / "s001"
    (snap / "files").mkdir(parents=True)
    (snap / "files" / "calc.py").write_text(OLD_CALC)
    (snap / "manifest.json").write_text(json.dumps({"existing": ["calc.py"], "missing": ["new_mod.py"],
                                                    "new_dirs": []}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    (run / "diff.patch").write_text(patch if patch is not None else _diff("calc.py", OLD_CALC, NEW_CALC))
    return repo, run


def _cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any]]:
    rc = main(["verify-run", *argv])
    return rc, json.loads(capsys.readouterr().out)


def test_parse_git_diff_with_create_delete_rename_and_binary() -> None:
    text = (
        "diff --git a/old.py b/new.py\nsimilarity index 100%\nrename from old.py\nrename to new.py\n"
        "diff --git a/img.png b/img.png\nBinary files a/img.png and b/img.png differ\n"
        + "diff --git a/n.py b/n.py\nnew file mode 100644\nindex 0000000..1111111\n" + _diff("n.py", None, "x = 1\n")
        + "diff --git a/d.py b/d.py\ndeleted file mode 100644\n" + _diff("d.py", "y = 2\n", None)
    )
    files = vp.parse_patch(text)
    assert [(f.path, f.change) for f in files] == [("new.py", "rename"), ("img.png", "modify"),
                                                   ("n.py", "create"), ("d.py", "delete")]
    assert files[1].binary and not files[0].hunks
    assert vp.apply_file(files[2], None).new_text == "x = 1\n"
    assert vp.apply_file(files[3], "y = 2\n").status == "applied"
    assert vp.apply_file(files[1], "png").status == "unsupported"


def test_hunk_applies_at_offset_and_reports_it() -> None:
    fp = vp.parse_patch(_diff("calc.py", OLD_CALC, NEW_CALC))[0]
    shifted = "import os\nimport sys\n" + OLD_CALC
    out = vp.apply_file(fp, shifted)
    assert out.status == "applied"
    assert out.new_text == "import os\nimport sys\n" + NEW_CALC
    assert out.hunks[0].offset == 2 and out.hunks[0].applied_line == out.hunks[0].expected_line + 2


def test_already_applied_and_failed_are_distinguished() -> None:
    fp = vp.parse_patch(_diff("calc.py", OLD_CALC, NEW_CALC))[0]
    assert vp.apply_file(fp, NEW_CALC).status == "already-applied"
    failed = vp.apply_file(fp, "def add(a, b):\n    return 42\n")
    assert failed.status == "failed" and failed.hunks[0].reason == "context does not match"
    assert vp.apply_file(fp, None).status == "failed"


def test_no_newline_marker_and_crlf_round_trip() -> None:
    old, new = "a\r\nb\r\nc", "a\r\nB\r\nc"
    fp = vp.parse_patch(_diff("f.txt", old, new))[0]
    assert vp.apply_file(fp, old).new_text == new
    raw = b"caf\xe9\n"   # not UTF-8: must survive decode/encode untouched
    assert vp.encode(vp.decode(raw)) == raw


@pytest.mark.parametrize("bad", ["@@ -1,2 +1,2 @@\n a\n", "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n",
                                 "--- a/x\n+++ b/x\n@@ -1 +1 @@\n?junk\n"])
def test_malformed_patches_raise(bad: str) -> None:
    with pytest.raises(ValueError):
        vp.parse_patch(bad)


def test_snapshot_baseline_first_copy_wins_and_rejects_unsafe_paths(tmp_path: Path) -> None:
    _, run = _make_run(tmp_path)
    later = run / "snapshots" / "s001"
    (later / "files").mkdir(parents=True)
    (later / "files" / "calc.py").write_text("later\n")
    (later / "manifest.json").write_text(json.dumps({"existing": ["calc.py"], "missing": []}))
    base = vr.snapshot_baseline(run)
    assert base["calc.py"].read_text() == OLD_CALC and base["new_mod.py"] is None
    (later / "manifest.json").write_text(json.dumps({"existing": [], "missing": ["../escape.py"]}))
    with pytest.raises(ValueError, match="unsafe path"):
        vr.snapshot_baseline(run)


def test_copy_skips_ignored_dirs_and_external_symlinks(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / ".git").mkdir(parents=True)
    (src / ".git" / "HEAD").write_text("ref")
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "x.pyc").write_bytes(b"0")
    (src / "pkg").mkdir()
    (src / "pkg" / "a.py").write_text("a = 1\n")
    (src / "inside").symlink_to("pkg/a.py")
    (tmp_path / "secret.txt").write_text("outside")
    (src / "outside").symlink_to(tmp_path / "secret.txt")
    stats = vr.copy_repo(src, tmp_path / "dst", {".git", "__pycache__"}, 10**6)
    dst = tmp_path / "dst"
    assert (dst / "pkg" / "a.py").read_text() == "a = 1\n"
    assert not (dst / ".git").exists() and not (dst / "__pycache__").exists()
    assert (dst / "inside").is_symlink() and (dst / "inside").resolve() == (dst / "pkg" / "a.py").resolve()
    assert stats["skipped_symlinks"] == ["outside"] and not (dst / "outside").exists()
    with pytest.raises(ValueError, match="limit"):
        vr.copy_repo(src, tmp_path / "dst2", set(), 1)


def test_cli_reproducible_from_snapshots_never_touches_original(tmp_path: Path, capsys) -> None:
    repo, run = _make_run(tmp_path)
    (repo / "new_mod.py").write_text("created by the run\n")
    before = {p.name: p.read_bytes() for p in repo.iterdir()}
    out_file = tmp_path / "out" / "verify.json"
    rc, out = _cli(capsys, "--run-dir", str(run), "--config", str(_cfg_file(tmp_path)), "--out", str(out_file))
    assert rc == 0 and out["verdict"] == "reproducible"
    assert out["baseline"] == {"mode": "auto", "source": "snapshots", "restored": 1, "removed": 1}
    assert out["files"][0]["matches_source"] is True and out["files"][0]["hunks"][0]["status"] == "applied"
    assert {p.name: p.read_bytes() for p in repo.iterdir()} == before
    assert json.loads(out_file.read_text())["verdict"] == "reproducible"
    assert list((tmp_path / "tmp").iterdir()) == []   # temporary copy cleaned up


def test_cli_as_is_on_migrated_repo_reports_already_applied(tmp_path: Path, capsys) -> None:
    _, run = _make_run(tmp_path)
    rc, out = _cli(capsys, "--run-dir", str(run), "--config", str(_cfg_file(tmp_path)), "--baseline", "as-is",
                   "--brief")
    assert rc == 1 and out["verdict"] == "patch-already-applied"
    assert "hunks" not in out["files"][0] and out["totals"]["files_already_applied"] == 1


def test_cli_failed_hunk_exit_1(tmp_path: Path, capsys) -> None:
    other = OLD_CALC.replace("a + b", "a - b")
    _, run = _make_run(tmp_path, patch=_diff("calc.py", other, NEW_CALC))
    rc, out = _cli(capsys, "--run-dir", str(run), "--config", str(_cfg_file(tmp_path)))
    assert rc == 1 and out["verdict"] == "patch-does-not-apply"
    assert out["totals"]["hunks_failed"] == 1 and out["files"][0]["status"] == "failed"


def test_cli_run_tests_and_baseline_tests_with_keep(tmp_path: Path, capsys) -> None:
    repo, run = _make_run(tmp_path, migrated=False)
    keep = tmp_path / "kept"
    rc, out = _cli(capsys, "--run-dir", str(run), "--repo", str(repo), "--config", str(_cfg_file(tmp_path)),
                   "--baseline-tests", "--keep", str(keep))
    assert rc == 0, out
    assert out["tests"]["passed"] and out["baseline_tests"]["passed"] and out["new_failures"] == []
    assert out["copy"]["kept"] == str(keep.resolve())
    assert (keep / "calc.py").read_text() == NEW_CALC and (repo / "calc.py").read_text() == OLD_CALC


def test_cli_tests_failing_after_patch(tmp_path: Path, capsys) -> None:
    broken = OLD_CALC.replace("a + b", "a * b")
    _, run = _make_run(tmp_path, patch=_diff("calc.py", OLD_CALC, broken))
    rc, out = _cli(capsys, "--run-dir", str(run), "--config", str(_cfg_file(tmp_path)), "--run-tests")
    assert rc == 1 and out["verdict"] == "tests-failed" and out["tests"]["n_failed"] == 1


def test_cli_git_check_blocked_by_guard_is_reported_not_fatal(tmp_path: Path, capsys) -> None:
    repo, run = _make_run(tmp_path)
    (repo / ".git").mkdir()
    rc, out = _cli(capsys, "--run-dir", str(run), "--config", str(_cfg_file(tmp_path)), "--git-check")
    assert rc == 0 and out["git_check"]["status"] == "blocked"


def test_cli_run_test_command_and_empty_patch(tmp_path: Path, capsys) -> None:
    _, run = _make_run(tmp_path, patch="")
    (run / "events.jsonl").write_text(json.dumps(
        {"event": "act.tests", "argv": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]}) + "\n")
    rc, out = _cli(capsys, "--run-dir", str(run), "--config", str(_cfg_file(tmp_path)), "--run-tests",
                   "--run-test-command")
    assert rc == 0 and out["verdict"] == "empty-patch"
    assert out["tests"]["argv"][:3] == [sys.executable, "-m", "pytest"] and out["tests"]["passed"]


def test_cli_bad_input_exit_2(tmp_path: Path, capsys) -> None:
    repo, run = _make_run(tmp_path)
    cfg = str(_cfg_file(tmp_path))
    assert main(["verify-run", "--run-dir", str(tmp_path / "nope"), "--config", cfg]) == 2
    assert main(["verify-run", "--run-dir", str(run), "--config", cfg, "--keep", str(repo / "sub")]) == 2
    assert main(["verify-run", "--run-dir", str(run), "--config", cfg, "--run-test-command", "--run-tests"]) == 2
    (run / "diff.patch").write_text("--- a/../../etc/passwd\n+++ b/../../etc/passwd\n@@ -1 +1 @@\n-a\n+b\n")
    assert main(["verify-run", "--run-dir", str(run), "--config", cfg]) == 2
    assert "error" in capsys.readouterr().err


def test_git_header_with_space_b_slash_in_an_unchanged_path() -> None:
    fp = vp.parse_patch("diff --git a/x b/y b/x b/y\nBinary files a/x b/y and b/x b/y differ\n")[0]
    assert fp.old_path == fp.new_path == "x b/y" and fp.binary


def test_snapshots_are_ordered_numerically(tmp_path: Path) -> None:
    for name, text in (("s999", "early\n"), ("s1000", "late\n")):
        snap = tmp_path / "snapshots" / name
        (snap / "files").mkdir(parents=True)
        (snap / "files" / "a.py").write_text(text)
        (snap / "manifest.json").write_text(json.dumps({"existing": ["a.py"]}))
    assert vr.snapshot_baseline(tmp_path)["a.py"].read_text() == "early\n"


def test_non_object_summary_is_bad_input(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text("[]")
    with pytest.raises(ValueError):
        vr.resolve_source(tmp_path, None)
