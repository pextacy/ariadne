"""Tests for ``ariadne format-check`` (ariadne/features/format_check.py + _format_check_rules.py)."""
from __future__ import annotations

import difflib
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _format_check_rules as R
from ariadne.features import format_check as FC

BASE = "import requests\n\n\ndef get(url):\n    return requests.get(url)\n"


def _kinds(before: bytes | None, after: bytes, max_len: int | None = 100, rel: str = "m.py") -> set[str]:
    return {f.check for f in R.compare(rel, before, after, max_len)}


def test_clean_change_has_no_findings() -> None:
    assert _kinds(BASE.encode(), BASE.replace("requests", "httpx").encode()) == set()


def test_trailing_whitespace_only_on_new_lines() -> None:
    before = b"a = 1   \nb = 2\n"
    assert _kinds(before, b"a = 1   \nb = 3\n") == set()
    [f] = R.compare("m.py", before, b"a = 1   \nb = 3 \n", 100)
    assert f.check == "trailing-whitespace" and f.lines == [2]


def test_line_endings_and_final_newline() -> None:
    assert _kinds(b"a\nb\n", b"a\r\nb\n") == {"line-endings"}
    assert _kinds(b"a\nb\n", b"a\r\nb\r\n") == {"line-endings"}
    assert _kinds(b"a\nb\n", b"a\nc") == {"final-newline"}
    assert _kinds(b"a\nb", b"a\nc") == set()  # it never had one


def test_indentation_checks() -> None:
    before = b"def f():\n    return 1\n"
    assert _kinds(before, b"def f():\n\treturn 2\n") == {"mixed-indent"}
    assert _kinds(before, b"def f():\n  \treturn 2\n") == {"mixed-indent"}
    assert _kinds(b"def f():\n\treturn 1\n", b"def f():\n\treturn 2\n") == set()


def test_line_length_only_python_and_new() -> None:
    long = "x = '" + "a" * 120 + "'\n"
    assert _kinds(b"y = 1\n", ("y = 1\n" + long).encode()) == {"line-length"}
    assert _kinds(long.encode(), (long + "z = 1\n").encode()) == set()           # already there
    assert _kinds(b"y = 1\n", ("y = 1\n" + long).encode(), rel="notes.txt") == set()
    assert _kinds(b"y = 1\n", ("y = 1\n" + long).encode(), max_len=None) == set()


def test_encoding_checks() -> None:
    assert _kinds(b"a = 1\n", b"\xef\xbb\xbfa = 1\n") == {"encoding"}
    assert _kinds(b"a = 1\n", b"a = '\xff'\n") == {"encoding"}


def _run(tmp_path: Path, after: str, *, pyproject: str | None = None) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.py").write_text(after)
    if pyproject is not None:
        (repo / "pyproject.toml").write_text(pyproject)
    run = tmp_path / "run"
    snap = run / "snapshots" / "s001"
    (snap / "files").mkdir(parents=True)
    (snap / "files" / "m.py").write_text(BASE)
    (snap / "manifest.json").write_text(json.dumps({"existing": ["m.py"], "missing": [], "new_dirs": []}))
    diff = difflib.unified_diff(BASE.splitlines(keepends=True), after.splitlines(keepends=True),
                                fromfile="a/m.py", tofile="b/m.py")
    (run / "diff.patch").write_text("".join(diff))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run, repo


def test_cli_patch_mode_regressions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    after = BASE.replace("return requests.get(url)", "return httpx.get(url)   ")
    run, repo = _run(tmp_path, after)
    (repo / "m.py").write_text(BASE)  # the repo was rolled back: patch mode still sees the run's output
    assert main(["format-check", "--run", str(run)]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["against"] == "patch" and data["by_check"] == {"trailing-whitespace": 1}
    assert data["files"][0]["findings"][0]["lines"] == [5]
    assert main(["format-check", "--run", str(run), "--against", "repo"]) == 0
    assert main(["format-check", "--run", str(run), "--ignore", "trailing-whitespace"]) == 0


def test_cli_line_length_from_pyproject(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    after = BASE.replace("return requests.get(url)", "return httpx.get(url, timeout=10.0, follow_redirects=True)")
    run, _ = _run(tmp_path, after, pyproject="[tool.ruff]\nline-length = 40\n")
    assert main(["format-check", "--run", str(run)]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["max_line_length"] == 40 and data["max_line_length_source"] == "pyproject [tool.ruff]"
    assert main(["format-check", "--run", str(run), "--max-line-length", "200"]) == 0


def test_cli_post_tree_and_out(tmp_path: Path) -> None:
    run, _ = _run(tmp_path, BASE.replace("requests", "httpx"))
    post = tmp_path / "post"
    post.mkdir()
    (post / "m.py").write_text(BASE.replace("requests", "httpx").rstrip("\n"))
    out = tmp_path / "fc.json"
    assert main(["format-check", "--run", str(run), "--post", str(post), "--out", str(out)]) == 1
    saved = json.loads(out.read_text())
    assert saved["against"] == "post" and saved["by_check"] == {"final-newline": 1}


def test_line_length_limit_fallbacks(tmp_path: Path) -> None:
    assert FC.line_length_limit(None, {}, None) == (100, "default")
    assert FC.line_length_limit(None, {"max_line_length": 79}, None) == (79, "config")
    (tmp_path / "pyproject.toml").write_text("[tool.black]\nline-length = 88\n")
    assert FC.line_length_limit(None, {}, tmp_path) == (88, "pyproject [tool.black]")


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["format-check", "--run", str(tmp_path / "nope")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["format-check", "--run", str(empty)]) == 2
    run, _ = _run(tmp_path, BASE)
    assert main(["format-check", "--run", str(run), "--ignore", "bogus"]) == 2
    assert "error" in capsys.readouterr().err
