"""Tests for the ``gitignore-check`` feature (ariadne/features/gitignore_check.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import gitignore_check as gc

FULL = """\
.venv/
venv/
__pycache__/
*.py[cod]
build/
dist/
*.egg-info/
.pytest_cache/
.coverage
.env
.env.*
!.env.example
*.pem
*.key
"""


def matcher(text: str) -> gc.IgnoreMatcher:
    return gc.IgnoreMatcher(gc.parse_text(text))


@pytest.mark.parametrize("pattern,path,is_dir,expected", [
    ("*.pyc", "a/b/c.pyc", False, True),
    ("*.pyc", "a/b/c.py", False, False),
    ("build/", "build", True, True),
    ("build/", "build", False, False),             # dir-only does not match a file
    ("build/", "src/build", True, True),
    ("/build", "src/build", True, False),           # anchored
    ("/build", "build", True, True),
    ("doc/*.txt", "doc/a.txt", False, True),
    ("doc/*.txt", "doc/x/a.txt", False, False),     # * does not cross /
    ("doc/*.txt", "sub/doc/a.txt", False, False),   # inner slash anchors
    ("**/logs", "a/b/logs", True, True),
    ("**/logs", "logs", True, True),
    ("logs/**", "logs/a/b.txt", False, True),
    ("a/**/b", "a/b", False, True),
    ("a/**/b", "a/x/y/b", False, True),
    ("file?.txt", "file1.txt", False, True),
    ("file?.txt", "file10.txt", False, False),
    ("[abc].txt", "b.txt", False, True),
    ("[!abc].txt", "b.txt", False, False),
    ("[!abc].txt", "d.txt", False, True),
    ("\\#notcomment", "#notcomment", False, True),
    ("\\!bang", "!bang", False, True),
    ("trailing   ", "trailing", False, True),
])
def test_pattern_semantics(pattern: str, path: str, is_dir: bool, expected: bool) -> None:
    assert matcher(pattern).ignored(path, is_dir) is expected


def test_comments_and_blanks_are_not_rules() -> None:
    assert gc.parse_text("# c\n\n   \n") == []


def test_negation_last_match_wins() -> None:
    m = matcher("*.log\n!keep.log\n")
    assert m.ignored("a.log") and not m.ignored("keep.log")
    m = matcher("!keep.log\n*.log\n")
    assert m.ignored("keep.log")


def test_cannot_reinclude_inside_ignored_dir() -> None:
    m = matcher("logs/\n!logs/keep.txt\n")
    assert m.ignored("logs/keep.txt")
    m = matcher("logs/*\n!logs/keep.txt\n")          # contents ignored, dir not: re-include works
    assert not m.ignored("logs/keep.txt") and m.ignored("logs/other.txt")


def test_env_patterns_on_synthetic_paths() -> None:
    m = matcher(FULL)
    assert m.ignored(".env") and m.ignored("sub/.env.local") and not m.ignored(".env.example")


def test_nested_gitignore_is_relative(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / ".gitignore").write_text("*.tmp\n")
    (tmp_path / "sub" / ".gitignore").write_text("/only_here\n!keep.tmp\n")
    m, sources = gc.load_matcher(tmp_path)
    assert sources == [".gitignore", "sub/.gitignore"]
    assert m.ignored("sub/only_here") and not m.ignored("only_here")
    assert m.ignored("x.tmp") and not m.ignored("sub/keep.tmp")


def test_git_info_exclude_is_read(tmp_path: Path) -> None:
    (tmp_path / ".git" / "info").mkdir(parents=True)
    (tmp_path / ".git" / "info" / "exclude").write_text("secret_dir/\n")
    m, sources = gc.load_matcher(tmp_path)
    assert sources == [".git/info/exclude"] and m.ignored("secret_dir", True)


def make_repo(root: Path, gitignore: str | None) -> Path:
    repo = root / "repo"
    (repo / "pkg" / "__pycache__").mkdir(parents=True)
    (repo / "pkg" / "__pycache__" / "m.cpython-312.pyc").write_bytes(b"\0")
    (repo / "pkg" / "m.py").write_text("x = 1\n")
    (repo / "myenv").mkdir()
    (repo / "myenv" / "pyvenv.cfg").write_text("home = /x\n")
    (repo / "certs").mkdir()
    (repo / "certs" / "server.pem").write_text("not really a key\n")
    (repo / ".ruff_cache").mkdir()
    (repo / ".ruff_cache" / "x").write_text("")
    (repo / "runs" / "r1").mkdir(parents=True)
    (repo / "runs" / "r1" / "plan.json").write_text("{}")
    if gitignore is not None:
        (repo / ".gitignore").write_text(gitignore)
    return repo


def test_check_without_gitignore(tmp_path: Path) -> None:
    rep = gc.check(make_repo(tmp_path, None))
    assert rep["gitignore_files"] == [] and rep["summary"]["covered"] == 0
    paths = {o["path"]: o["category"] for o in rep["offenders"]}
    assert paths == {"myenv/": "virtualenv", "pkg/__pycache__/": "bytecode", "certs/server.pem": "secrets",
                     ".ruff_cache/": "tool-cache", "runs/": "ariadne"}
    assert {"__pycache__/", "*.py[cod]", ".ruff_cache/", "/runs/", "myenv/", "*.pem", ".env.*",
            "!.env.example"} <= set(rep["suggest"])
    assert ".tox/" not in rep["suggest"]           # conditional entry, nothing present
    assert rep["suggest"].index("!.env.example") == rep["suggest"].index(".env.*") + 1


def test_check_full_gitignore_only_conditional_gaps(tmp_path: Path) -> None:
    rep = gc.check(make_repo(tmp_path, FULL + "myenv/\n"))
    assert {o["path"] for o in rep["offenders"]} == {".ruff_cache/", "runs/"}
    assert set(rep["suggest"]) == {".ruff_cache/", "/runs/"}
    cov = {c["line"]: c for c in rep["coverage"]}
    assert cov["*.pem"]["covered"] and cov["*.pem"]["by"] == ".gitignore:13 *.pem"


def test_pycache_effectively_ignored_by_pyc_rule(tmp_path: Path) -> None:
    rep = gc.check(make_repo(tmp_path, "*.pyc\n"))
    assert "pkg/__pycache__/" not in {o["path"] for o in rep["offenders"]}
    assert "__pycache__/" in rep["suggest"]       # still recommended explicitly


def test_ignored_parent_hides_offenders(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, "certs/\n")
    assert "certs/server.pem" not in {o["path"] for o in gc.check(repo)["offenders"]}


def test_nested_venv_suggestion_is_anchored(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, FULL + "myenv/\n/runs/\n.ruff_cache/\n")
    (repo / "tools" / "env").mkdir(parents=True)
    (repo / "tools" / "env" / "pyvenv.cfg").write_text("")
    rep = gc.check(repo)
    assert rep["offenders"] == [{"path": "tools/env/", "category": "virtualenv", "suggest": "/tools/env/"}]


def test_extra_expected_lines(tmp_path: Path) -> None:
    rep = gc.check(make_repo(tmp_path, FULL), extra=["*.sqlite3"])
    assert any(c["line"] == "*.sqlite3" and not c["covered"] for c in rep["coverage"])
    assert "*.sqlite3" in rep["suggest"]


def test_offender_limit(tmp_path: Path) -> None:
    rep = gc.check(make_repo(tmp_path, None), limit=2)
    assert len(rep["offenders"]) == 2 and rep["offenders_truncated"]


def test_write_lines_appends_once(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("a\n*.pem")
    gc.write_lines(tmp_path, ["*.pem", "b/"])
    text = (tmp_path / ".gitignore").read_text()
    assert text == f"a\n*.pem\n\n{gc.MARKER}\nb/\n"
    gc.write_lines(tmp_path, ["b/"])
    assert (tmp_path / ".gitignore").read_text() == text


def test_cli_dry_run_does_not_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, None)
    assert main(["gitignore-check", "--repo", str(repo)]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["suggest"] and "written" not in data
    assert not (repo / ".gitignore").exists()
    assert main(["gitignore-check", "--repo", str(repo), "--no-fail"]) == 0


def test_cli_write_then_clean(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, None)
    assert main(["gitignore-check", "--repo", str(repo), "--write"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["written"]["path"] == str(repo / ".gitignore")
    assert gc.MARKER in (repo / ".gitignore").read_text()
    assert main(["gitignore-check", "--repo", str(repo)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["offenders"] == [] and data["suggest"] == []


def test_cli_md_and_expect(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, FULL)
    assert main(["gitignore-check", "--repo", str(repo), "--format", "md", "--expect", "*.db"]) == 1
    md = capsys.readouterr().out
    assert md.startswith("## .gitignore check") and "### Suggested lines" in md and "*.db" in md


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["gitignore-check", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["gitignore-check", "--repo", str(tmp_path), "--set", "features.gitignore-check.extra=\"x\""]) == 2


def test_write_lines_refuses_symlinked_gitignore(tmp_path: Path) -> None:
    # A .gitignore symlink planted in the repo made --write append to a file outside it.
    repo = tmp_path / "repo"
    repo.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("keep\n")
    (repo / ".gitignore").symlink_to(victim)
    with pytest.raises(ValueError, match="not a regular file"):
        gc.write_lines(repo, ["*.pem"])
    assert victim.read_text() == "keep\n"
