"""Tests for the ``patch-split`` feature (ariadne/features/patch_split.py + _patch_split_parse.py).

Patches are checked with ``git apply --check`` (read-only, through the guard) against a temp copy of
the source tree when git is installed.
"""
from __future__ import annotations

import difflib
import json
import shutil
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import patch_split as ps
from ariadne.features import _blame_sites_git as bg
from ariadne.features._patch_split_parse import PatchParseError, parse, render_file

from _support import run_cli_text as cli

HAS_GIT = shutil.which("git") is not None
needs_git = pytest.mark.skipif(not HAS_GIT, reason="git is not installed")

API_OLD = [f"line {i}\n" for i in range(1, 41)]
API_OLD[2] = "import requests\n"
API_OLD[19] = "    r = requests.get(u)\n"
API_OLD[34] = "    s = requests.Session()\n"
API_NEW = list(API_OLD)
API_NEW[2] = "import httpx\n"
API_NEW[19] = "    r = httpx.get(u)\n"
API_NEW.insert(20, "    r.raise_for_status()\n")
API_NEW[35] = "    s = httpx.Client()\n"
UTIL_OLD = ["import requests\n", "\n", "def f():\n", "    return requests.post('u')\n"]
UTIL_NEW = ["import httpx\n", "\n", "def f():\n", "    return httpx.post('u')\n"]
README_NEW = ["# New\n", "docs\n"]


def udiff(path: str, old: list[str] | None, new: list[str] | None) -> str:
    a = f"a/{path}" if old is not None else "/dev/null"
    b = f"b/{path}" if new is not None else "/dev/null"
    head = [f"diff --git a/{path} b/{path}\n"]
    if old is None:
        head.append("new file mode 100644\n")
    if new is None:
        head.append("deleted file mode 100644\n")
    body = list(difflib.unified_diff(old or [], new or [], a, b, n=3))
    return "".join(head + body)


PATCH = (udiff("pkg/api.py", API_OLD, API_NEW) + udiff("pkg/sub/util.py", UTIL_OLD, UTIL_NEW)
         + udiff("README.md", None, README_NEW))

PLAN = {
    "spec": {"id": "req-httpx", "title": "t", "description": "d", "source_api": ["requests.get"],
             "target_api": ["httpx.get"]},
    "planner": "offline-rules",
    "batches": [
        {"id": "b01", "risk": "low", "status": "kept", "site_ids": ["pkg/api.py#3", "pkg/sub/util.py#1"],
         "edits": [{"path": "pkg/api.py", "start_line": 3, "end_line": 3, "old_text": "import requests",
                    "new_text": "import httpx", "site_ids": ["pkg/api.py#3"]},
                   {"path": "pkg/sub/util.py", "start_line": 1, "end_line": 4,
                    "old_text": "".join(UTIL_OLD), "new_text": "".join(UTIL_NEW), "site_ids": []}]},
        {"id": "b02", "risk": "medium", "status": "kept", "site_ids": ["pkg/api.py#20", "pkg/api.py#35"],
         "edits": [{"path": "pkg/api.py", "start_line": 20, "end_line": 20, "old_text": "    r = requests.get(u)",
                    "new_text": "    r = httpx.get(u)\n    r.raise_for_status()", "site_ids": ["pkg/api.py#20"]},
                   {"path": "pkg/api.py", "start_line": 35, "end_line": 35,
                    "old_text": "    s = requests.Session()", "new_text": "    s = httpx.Client()",
                    "site_ids": ["pkg/api.py#35"]}]},
    ],
}


def make_tree(root: Path) -> Path:
    tree = root / "tree"
    (tree / "pkg" / "sub").mkdir(parents=True)
    (tree / "pkg" / "api.py").write_text("".join(API_OLD))
    (tree / "pkg" / "sub" / "util.py").write_text("".join(UTIL_OLD))
    return tree


def make_run(root: Path, patch: str = PATCH, plan: dict | None = PLAN) -> Path:
    run = root / "run"
    run.mkdir()
    (run / "diff.patch").write_text(patch)
    if plan is not None:
        (run / "plan.json").write_text(json.dumps(plan))
    (run / "summary.json").write_text("{}")
    return run


def git_check(tree: Path, patch: Path) -> tuple[bool, str]:
    """Read-only ``git apply --check`` through the guard, in a fresh copy of ``tree``."""
    copy = tree.parent / f"copy-{patch.stem}"
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(tree, copy)
    proc = bg.run_git(bg.readonly_guard({}, copy), ["git", "apply", "--check", str(patch)], copy, 30)
    return proc.returncode == 0, proc.stderr


def test_parse_keeps_raw_sections() -> None:
    pre, files = parse(PATCH)
    assert pre == []
    assert [f.path for f in files] == ["pkg/api.py", "pkg/sub/util.py", "README.md"]
    assert [len(f.hunks) for f in files] == [3, 1, 1]
    assert files[2].status == "added" and not files[2].splittable
    assert files[0].insertions == 4 and files[0].deletions == 3


def test_render_all_hunks_is_lossless() -> None:
    _, files = parse(PATCH)
    assert "".join(render_file(f) for f in files) == PATCH


def test_render_subset_recomputes_new_start() -> None:
    _, files = parse(PATCH)
    api = files[0]
    assert [h.new_start for h in api.hunks] == [1, 17, 33]
    only_last = render_file(api, [2])
    assert "@@ -32,7 +32,7 @@" in only_last          # +1 offset from the dropped middle hunk removed
    _, again = parse(only_last)
    assert len(again[0].hunks) == 1


def test_parse_errors() -> None:
    with pytest.raises(PatchParseError):
        parse("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n")   # truncated
    with pytest.raises(PatchParseError):
        parse("@@ -1 +1 @@\n-a\n+b\n")                                     # no file header
    with pytest.raises(PatchParseError):
        parse("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,1 +1,1 @@\n?bad\n")


def test_no_newline_marker_and_bare_diff() -> None:
    text = "--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-old\n\\ No newline at end of file\n+new\n\\ No newline at end of file\n"
    _, files = parse(text)
    assert files[0].path == "f.txt" and len(files[0].hunks[0].body) == 4
    assert render_file(files[0]) == text


def test_binary_and_rename_sections() -> None:
    text = ("diff --git a/logo.png b/logo.png\nindex 1..2 100644\nBinary files a/logo.png and b/logo.png differ\n"
            "diff --git a/old.py b/new.py\nsimilarity index 100%\nrename from old.py\nrename to new.py\n")
    _, files = parse(text)
    assert files[0].binary and files[1].status == "renamed" and files[1].old_path == "old.py"
    assert "".join(render_file(f) for f in files) == text


def test_git_header_paths_with_spaces_and_quotes() -> None:
    text = ("diff --git a/my dir/logo.png b/my dir/logo.png\nBinary files differ\n"
            'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\nold mode 100644\nnew mode 100755\n'
            'diff --git a/x.py "b/t\\"q.py"\nsimilarity index 100%\nrename from x.py\nrename to "t\\"q.py"\n')
    _, files = parse(text)
    assert [f.path for f in files] == ["my dir/logo.png", "caf\u00e9.py", 't"q.py']
    assert files[2].old_path == "x.py"
    assert "".join(render_file(f) for f in files) == text


def test_quoted_minus_plus_paths_unquoted() -> None:
    text = '--- "a/caf\\303\\251.py"\n+++ "b/caf\\303\\251.py"\n@@ -1 +1 @@\n-a\n+b\n'
    _, files = parse(text)
    assert files[0].path == "caf\u00e9.py" and files[0].old_path is None


def test_split_by_file() -> None:
    res = ps.split_patch(PATCH, "file")
    assert [p["name"] for p in res["patches"]] == ["001-pkg__api.py.patch", "002-pkg__sub__util.py.patch",
                                                   "003-README.md.patch"]
    assert res["totals"] == {"files": 3, "hunks": 5, "insertions": 8, "deletions": 5}
    assert sum(p["insertions"] for p in res["patches"]) == 8


def test_split_by_dir_depth() -> None:
    full = ps.split_patch(PATCH, "dir")
    assert [p["key"] for p in full["patches"]] == [".", "pkg", "pkg/sub"]
    top = ps.split_patch(PATCH, "dir", depth=1)
    assert [p["key"] for p in top["patches"]] == [".", "pkg"]
    assert top["patches"][1]["files"] == ["pkg/api.py", "pkg/sub/util.py"]


def test_split_by_batch_splits_a_file_across_batches() -> None:
    res = ps.split_patch(PATCH, "batch", plan=PLAN)
    keys = [p["key"] for p in res["patches"]]
    assert keys == ["b01", "b02", "(unattributed)"]
    b01, b02, un = res["patches"]
    assert b01["files"] == ["pkg/api.py", "pkg/sub/util.py"] and b01["partial_files"] == ["pkg/api.py"]
    assert b02["files"] == ["pkg/api.py"] and b02["hunks"] == 2
    assert un["files"] == ["README.md"] and un["name"].endswith("unattributed.patch")
    assert res["split_files"] == [{"path": "pkg/api.py", "batches": ["b01", "b02"]}]
    assert any("split across batches" in n for n in res["notes"])


def test_batch_mode_needs_plan() -> None:
    with pytest.raises(ValueError, match="needs a plan"):
        ps.split_patch(PATCH, "batch")


def test_empty_patch_rejected() -> None:
    with pytest.raises(ValueError, match="no file sections"):
        ps.split_patch("just text\n", "file")


def test_preamble_dropped_with_note() -> None:
    res = ps.split_patch("From abc Mon Sep 17 00:00:00 2001\nSubject: x\n\n" + PATCH, "file")
    assert any("dropped" in n for n in res["notes"])
    assert not res["patches"][0]["text"].startswith("From")


def test_hunk_batch_tie_goes_to_plan_order() -> None:
    _, files = parse(udiff("pkg/sub/util.py", UTIL_OLD, UTIL_NEW))
    plan = {"batches": [{"id": "x2", "status": "kept", "edits": [
        {"path": "pkg/sub/util.py", "start_line": 1, "old_text": "import requests", "new_text": "import httpx"}]},
        {"id": "x1", "status": "kept", "edits": [
            {"path": "pkg/sub/util.py", "start_line": 4, "old_text": "    return requests.post('u')",
             "new_text": "    return httpx.post('u')"}]}]}
    from ariadne.features.diffstat import _edit_index
    assert ps.hunk_batch(files[0].hunks[0], _edit_index(plan)["pkg/sub/util.py"], ["x2", "x1"]) == "x2"


@needs_git
@pytest.mark.parametrize("by", ["file", "dir", "batch"])
def test_every_output_patch_passes_git_apply_check(tmp_path: Path, capsys, by: str) -> None:
    tree = make_tree(tmp_path)
    run = make_run(tmp_path)
    out = tmp_path / "out"
    rc, text = cli(capsys, "patch-split", "--run", str(run), "--by", by, "--out", str(out))
    assert rc == 0
    manifest = json.loads(text)
    assert json.loads((out / "manifest.json").read_text()) == manifest
    for p in manifest["patches"]:
        f = out / p["name"]
        ok, err = git_check(tree, f)
        assert ok, f"{p['name']}: {err}"
        _, files = parse(f.read_text())
        assert len(files) == len(p["files"])


@needs_git
def test_source_patch_itself_applies(tmp_path: Path) -> None:
    tree = make_tree(tmp_path)
    src = tmp_path / "src.patch"
    src.write_text(PATCH)
    assert git_check(tree, src)[0]


@needs_git
def test_cli_git_check_option(tmp_path: Path, capsys) -> None:
    tree = make_tree(tmp_path)
    run = make_run(tmp_path)
    rc, text = cli(capsys, "patch-split", "--run", str(run), "--by", "batch", "--out", str(tmp_path / "o"),
                   "--git-check", str(tree))
    data = json.loads(text)
    assert rc == 0 and all(c["ok"] for c in data["git_check"]) and len(data["git_check"]) == 3
    assert (tree / "pkg" / "api.py").read_text() == "".join(API_OLD)    # --check applied nothing


@needs_git
def test_cli_git_check_failure_exit_1(tmp_path: Path, capsys) -> None:
    tree = make_tree(tmp_path)
    (tree / "pkg" / "sub" / "util.py").write_text("something else entirely\n")
    run = make_run(tmp_path)
    rc, text = cli(capsys, "patch-split", "--run", str(run), "--out", str(tmp_path / "o"), "--git-check",
                   str(tree), "--format", "md")
    assert rc == 1 and "1 failed" in text


def test_cli_dry_run_writes_nothing(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    before = sorted(p.name for p in tmp_path.rglob("*"))
    rc, text = cli(capsys, "patch-split", "--run", str(run), "--dry-run", "--format", "text")
    assert rc == 0 and "(dry run)" in text and "003-README.md.patch" in text
    assert sorted(p.name for p in tmp_path.rglob("*")) == before


def test_cli_patch_and_plan_files(tmp_path: Path, capsys) -> None:
    p = tmp_path / "x.diff"
    p.write_text(PATCH)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(PLAN))
    rc, md = cli(capsys, "patch-split", "--patch", str(p), "--plan", str(plan), "--by", "batch", "--dry-run",
                 "--format", "md")
    assert rc == 0 and "| 1 | `001-b01.patch`" in md


def test_cli_refuses_non_empty_out_without_force(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    out = tmp_path / "o"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    assert main(["patch-split", "--run", str(run), "--out", str(out)]) == 2
    assert main(["patch-split", "--run", str(run), "--out", str(out), "--force"]) == 0
    assert (out / "keep.txt").exists() and (out / "manifest.json").exists()


@pytest.mark.parametrize("target", ["run", ".git/split"])
def test_cli_refuses_run_dir_and_git_dir(tmp_path: Path, target: str) -> None:
    run = make_run(tmp_path)
    out = run if target == "run" else tmp_path / target
    assert main(["patch-split", "--run", str(run), "--out", str(out), "--force"]) == 2
    assert not (tmp_path / ".git").exists()


@pytest.mark.parametrize("argv", [
    [],                                             # neither --run nor --patch
    ["--run", "RUN"],                               # no --out and no --dry-run
    ["--run", "RUN", "--dry-run", "--depth", "-1"],
    ["--run", "RUN", "--dry-run", "--git-check", "."],
    ["--patch", "missing.diff", "--dry-run"],
])
def test_cli_bad_input(tmp_path: Path, argv: list[str]) -> None:
    run = make_run(tmp_path)
    args = [str(run) if a == "RUN" else a for a in argv]
    assert main(["patch-split", *args]) == 2


def test_cli_batch_without_plan_is_bad_input(tmp_path: Path) -> None:
    run = make_run(tmp_path, plan=None)
    assert main(["patch-split", "--run", str(run), "--by", "batch", "--dry-run"]) == 2


def test_run_is_not_modified(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    cli(capsys, "patch-split", "--run", str(run), "--by", "batch", "--out", str(tmp_path / "o"))
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before


def test_feature_registered() -> None:
    from ariadne.features import catalog

    cat = catalog()
    assert any(f["name"] == "patch-split" for f in cat["features"]) and "patch_split" not in cat["errors"]


def test_non_utf8_patch_hashes_the_written_bytes(tmp_path: Path, capsys) -> None:
    import hashlib

    p = tmp_path / "x.diff"
    p.write_bytes(b"--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-caf\xe9\n+cafe\n")
    out = tmp_path / "o"
    rc, text = cli(capsys, "patch-split", "--patch", str(p), "--out", str(out))
    [patch] = json.loads(text)["patches"]
    assert rc == 0 and patch["sha256"] == hashlib.sha256((out / patch["name"]).read_bytes()).hexdigest()


def test_plan_with_non_list_batches_is_bad_input(tmp_path: Path) -> None:
    p = tmp_path / "x.diff"
    p.write_text(PATCH)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"batches": 5}))
    assert main(["patch-split", "--patch", str(p), "--plan", str(plan), "--by", "batch", "--dry-run"]) == 2


def test_cli_refuses_symlink_in_out(tmp_path: Path, capsys) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    out = tmp_path / "o"
    out.mkdir()
    (out / "manifest.json").symlink_to(victim)
    run = make_run(tmp_path)
    rc, _ = cli(capsys, "patch-split", "--run", str(run), "--out", str(out), "--force")
    assert rc == 2 and victim.read_text() == "keep"


def test_markdown_escapes_pipes_in_paths() -> None:
    md = ps.to_markdown({"by": "file", "source": "s", "out": None, "notes": [], "totals":
                         {"files": 1, "hunks": 1, "insertions": 1, "deletions": 0},
                         "patches": [{"name": "001-a.patch", "files": ["a|b.py"], "hunks": 1, "insertions": 1,
                                      "deletions": 0, "batches": None}]})
    assert "a\\|b.py" in md
