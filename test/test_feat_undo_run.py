"""Tests for ``ariadne undo`` (ariadne/features/undo_run.py): tiny tmp repos and run dirs."""
from __future__ import annotations

import difflib
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _undo_run_patch as P
from ariadne.features import undo_run as U

BASE_API = "import requests\n\n\ndef get(url):\n    return requests.get(url)\n"
POST_API = "import httpx\n\n\ndef get(url):\n    return httpx.get(url)\n"
BASE_UTIL = "def helper():\n    return 1\n"
NEW_FILE = "NEW = True\n"


def _diff(rel: str, before: str | None, after: str | None) -> str:
    a = f"a/{rel}" if before is not None else "/dev/null"
    b = f"b/{rel}" if after is not None else "/dev/null"
    lines = difflib.unified_diff(P.split_lines(before or ""), P.split_lines(after or ""), fromfile=a, tofile=b)
    return "".join(ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n" for ln in lines)


def _snapshot(root: Path, name: str, files: dict[str, str | None]) -> None:
    snap = root / name
    (snap / "files").mkdir(parents=True)
    existing = []
    for rel, text in files.items():
        if text is not None:
            (snap / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
            (snap / "files" / rel).write_text(text)
            existing.append(rel)
    missing = [rel for rel, text in files.items() if text is None]
    new_dirs = sorted({str(Path(r).parent) for r in missing if str(Path(r).parent) != "."})
    (snap / "manifest.json").write_text(json.dumps({"existing": existing, "missing": missing, "new_dirs": new_dirs}))


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Path, Path]:
    """A repo in post-run state (api.py migrated, pkg/new.py created) and its run dir."""
    repo, run = tmp_path / "repo", tmp_path / "run"
    (repo / "pkg").mkdir(parents=True)
    (repo / "api.py").write_text(POST_API)
    (repo / "util.py").write_text(BASE_UTIL)
    (repo / "pkg" / "new.py").write_text(NEW_FILE)
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"repo": str(repo), "dry_run": False, "branch": "ariadne/x"}))
    (run / "diff.patch").write_text(_diff("api.py", BASE_API, POST_API) + _diff("pkg/new.py", None, NEW_FILE))
    _snapshot(run / "baseline" / "snapshots", "s001", {"api.py": BASE_API, "util.py": BASE_UTIL})
    _snapshot(run / "snapshots", "s001", {"api.py": "stale later copy\n", "pkg/new.py": None})
    return repo, run


def _undo(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict]:
    rc = main(["undo", *argv])
    out = capsys.readouterr().out
    return rc, json.loads(out) if out.strip() else {}


def test_dry_run_lists_files_and_diff_without_writing(setup, capsys):
    repo, run = setup
    rc, out = _undo(capsys, "--run-dir", str(run))
    assert rc == 0 and out["dry_run"] is True and out["written"] == []
    files = {f["path"]: f for f in out["files"]}
    assert files["api.py"]["action"] == "restore" and files["api.py"]["state"] == "post-run"
    assert files["api.py"]["source"] == "snapshot baseline/s001"  # earliest snapshot wins
    assert files["pkg/new.py"]["action"] == "delete"
    assert "-import httpx" in out["diff"] and "+import requests" in out["diff"]
    assert (repo / "api.py").read_text() == POST_API and (repo / "pkg" / "new.py").exists()


def test_yes_restores_deletes_and_prunes_new_dirs(setup, capsys):
    repo, run = setup
    pyc = repo / "__pycache__" / "api.cpython-312.pyc"
    pyc.parent.mkdir()
    pyc.write_bytes(b"stale")
    rc, out = _undo(capsys, "--run-dir", str(run), "--yes", "--no-diff")
    assert rc == 0 and sorted(out["written"]) == ["api.py", "pkg/new.py"] and "diff" not in out
    assert (repo / "api.py").read_text() == BASE_API
    assert not (repo / "pkg").exists() and not pyc.exists()
    assert (repo / "util.py").read_text() == BASE_UTIL
    rc, again = _undo(capsys, "--run-dir", str(run))
    assert rc == 0 and again["states"] == {"already-undone": 2} and again["diff"] == ""


def test_refuses_drifted_file_unless_force(setup, capsys):
    repo, run = setup
    (repo / "api.py").write_text(POST_API + "# hand edit\n")
    rc, out = _undo(capsys, "--run-dir", str(run), "--yes")
    assert rc == 1 and out["refused"] and out["blocked"] == ["api.py"] and out["written"] == []
    assert (repo / "api.py").read_text().endswith("# hand edit\n")
    assert (repo / "pkg" / "new.py").exists()  # nothing written at all when refused
    rc, out = _undo(capsys, "--run-dir", str(run), "--yes", "--force")
    assert rc == 0 and (repo / "api.py").read_text() == BASE_API


def test_patch_strategy_reverse_applies_without_snapshots(setup, capsys):
    repo, run = setup
    rc, out = _undo(capsys, "--run-dir", str(run), "--strategy", "patch", "--yes")
    assert rc == 0 and {f["source"] for f in out["files"]} == {"patch"}
    assert any("only detected inside the patched hunks" in w for w in out["warnings"])
    assert (repo / "api.py").read_text() == BASE_API and not (repo / "pkg" / "new.py").exists()


def test_patch_strategy_conflict_is_unrestorable(setup, capsys):
    repo, run = setup
    (repo / "api.py").write_text("totally different\n")
    rc, out = _undo(capsys, "--run-dir", str(run), "--strategy", "patch", "--yes", "--force")
    assert rc == 1 and out["unrestorable"] == ["api.py"]
    assert (repo / "api.py").read_text() == "totally different\n"
    assert "pkg/new.py" in out["written"]  # --force still undoes what it can


def test_only_filter_and_unknown_path(setup, capsys):
    repo, run = setup
    rc, out = _undo(capsys, "--run-dir", str(run), "--only", "api.py", "--yes")
    assert rc == 0 and out["written"] == ["api.py"] and (repo / "pkg" / "new.py").exists()
    assert main(["undo", "--run-dir", str(run), "--only", "util.py"]) == 2
    assert main(["undo", "--run-dir", str(run), "--only", "../etc/passwd"]) == 2


def test_bad_inputs_exit_2(tmp_path, setup, capsys):
    _, run = setup
    assert main(["undo", "--run-dir", str(tmp_path / "nope")]) == 2
    dry = tmp_path / "dry"
    dry.mkdir()
    (dry / "summary.json").write_text(json.dumps({"repo": str(tmp_path), "dry_run": True}))
    assert main(["undo", "--run-dir", str(dry)]) == 2
    bare = tmp_path / "bare"
    bare.mkdir()
    assert main(["undo", "--run-dir", str(bare)]) == 2  # no summary, no --repo
    assert main(["undo", "--run-dir", str(bare), "--repo", str(tmp_path)]) == 2  # nothing to undo from
    (run / "diff.patch").write_text("--- a/../evil\n+++ b/../evil\n@@ -1 +1 @@\n-a\n+b\n")
    assert main(["undo", "--run-dir", str(run)]) == 2
    assert "unsafe path" in capsys.readouterr().err


def test_no_diff_patch_uses_snapshots_but_needs_force(setup, capsys):
    repo, run = setup
    (run / "diff.patch").unlink()
    rc, out = _undo(capsys, "--run-dir", str(run), "--yes")
    assert rc == 1 and out["refused"] and "api.py" in out["blocked"]
    rc, out = _undo(capsys, "--run-dir", str(run), "--yes", "--force")
    assert rc == 0 and (repo / "api.py").read_text() == BASE_API and not (repo / "pkg" / "new.py").exists()


def test_diff_out_and_secret_redaction(setup, tmp_path, capsys):
    repo, run = setup
    secret = "sk-ant-api03-" + "A" * 90
    base = BASE_API + f"KEY = '{secret}'\n"
    _snap = run / "baseline" / "snapshots" / "s001" / "files" / "api.py"
    _snap.write_text(base)
    (run / "diff.patch").write_text(_diff("api.py", base, POST_API))
    target = tmp_path / "out" / "undo.patch"
    rc, out = _undo(capsys, "--run-dir", str(run), "--diff-out", str(target))
    assert rc == 0 and out["diff_file"] == str(target)
    assert secret not in out["diff"] and secret not in target.read_text()
    assert "+import requests" in target.read_text()


def test_git_style_patch_parse_and_roundtrip():
    text = ("diff --git a/x.txt b/x.txt\nnew file mode 100644\nindex 0000000..1111111\n--- /dev/null\n+++ b/x.txt\n"
            "@@ -0,0 +1,2 @@\n+one\n+two\n\\ No newline at end of file\n"
            "diff --git a/old.bin b/old.bin\nBinary files a/old.bin and b/old.bin differ\n"
            "diff --git a/a.py b/c.py\nsimilarity index 100%\nrename from a.py\nrename to c.py\n")
    files = P.parse_patch(text)
    assert [(f.old_path, f.new_path, f.binary) for f in files] == [
        (None, "x.txt", False), ("old.bin", "old.bin", True), ("a.py", "c.py", False)]
    created = P.apply_hunks(None, files[0].hunks)
    assert created == "one\ntwo"
    assert P.apply_hunks(created, files[0].hunks, reverse=True) == ""


def test_apply_hunks_handles_offsets_and_crlf():
    before = "a\r\nb\r\nc\r\n"
    after = "a\r\nB\r\nc\r\n"
    hunks = P.parse_patch(_diff("f", before, after))[0].hunks
    shifted = "x\r\ny\r\n" + before
    assert P.apply_hunks(shifted, hunks) == "x\r\ny\r\n" + after
    with pytest.raises(P.PatchError):
        P.apply_hunks("unrelated\n", hunks)


def test_binary_with_snapshot_is_unverifiable(tmp_path):
    repo, run = tmp_path / "repo", tmp_path / "run"
    repo.mkdir()
    run.mkdir()
    (repo / "img.bin").write_bytes(b"\x00new")
    (run / "diff.patch").write_text("diff --git a/img.bin b/img.bin\nBinary files a/img.bin and b/img.bin differ\n")
    _snapshot(run / "snapshots", "s001", {"img.bin": "old"})
    entries = U.plan_undo(U.load_run(run, repo))
    assert [(e.path, e.state, e.action) for e in entries] == [("img.bin", "unverifiable", "restore")]
    assert U.undo_diff(entries).startswith("Binary files")


def test_git_header_with_space_b_slash_in_an_unchanged_path() -> None:
    fp = P.parse_patch("diff --git a/x b/y b/x b/y\nBinary files a/x b/y and b/x b/y differ\n")[0]
    assert fp.old_path == fp.new_path == "x b/y" and fp.binary


def test_prune_dirs_does_not_follow_a_symlinked_parent(tmp_path: Path) -> None:
    outside = tmp_path / "outside" / "empty"
    outside.mkdir(parents=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "link").symlink_to(tmp_path / "outside")
    assert U._prune_dirs(repo.resolve(), {"link/empty"}) == []
    assert outside.is_dir()
