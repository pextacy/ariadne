"""Tests for the ``loc`` feature (ariadne/features/loc_report.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import loc_report as loc

PY = '''"""Module docstring
spanning two lines."""
import os  # trailing comment makes it code

# a full comment line


class A:
    """Class doc."""

    def f(self):
        s = """not a docstring,
        a multi-line string in code"""
        return s  # code


"bare string statement"
x = "# not a comment"
'''


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "pkg" / "sub").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "mod.py").write_text(PY)
    (repo / "pkg" / "sub" / "util.js").write_text("// c\n/* block\n still */\nlet a = 1; /* x */\n\n")
    (repo / "tests" / "test_mod.py").write_text("def test_x():\n    assert True\n")
    (repo / "pkg" / "conftest.py").write_text("import pytest\n")
    (repo / "run").write_text("#!/usr/bin/env bash\n# hi\necho hi\n")
    (repo / "image.png").write_bytes(b"\x89PNG\0\0data")
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / ".venv" / "lib" / "big.py").write_text("x = 1\n" * 50)
    (repo / "pkg" / "__pycache__").mkdir()
    (repo / "pkg" / "__pycache__" / "mod.py").write_text("x = 1\n")
    return repo


def test_count_python_classifies_docstrings_comments_and_strings() -> None:
    c = loc.count_python(PY)
    assert c == {"code": 7, "comment": 1, "docstring": 4, "blank": 6}
    assert sum(c.values()) == len(PY.splitlines())


def test_count_python_raises_on_unterminated_string() -> None:
    with pytest.raises((SyntaxError, Exception)):
        loc.count_python('x = """never closed\n')


def test_count_generic_block_and_line_comments() -> None:
    c = loc.count_generic("// c\n/* block\n still */\nlet a = 1; /* x */\n\n", "JavaScript")
    assert c == {"code": 1, "comment": 3, "docstring": 0, "blank": 1}


def test_count_generic_one_line_block_and_trailing_code() -> None:
    c = loc.count_generic("/* a */\n/* b */ int x;\n<!-- no -->\n", "C")
    assert c["comment"] == 1 and c["code"] == 2


def test_count_generic_html_and_unknown_syntax() -> None:
    assert loc.count_generic("<!--\nx\n-->\n<p>\n", "HTML") == {"code": 1, "comment": 3, "docstring": 0, "blank": 0}
    assert loc.count_generic("a\n\nb\n", "Text")["code"] == 2


def test_detect_language_extension_name_and_shebang() -> None:
    assert loc.detect_language(Path("a.PY")) == "Python"
    assert loc.detect_language(Path("Makefile")) == "Makefile"
    assert loc.detect_language(Path("tool"), b"#!/usr/bin/env python3\n") == "Python"
    assert loc.detect_language(Path("tool"), b"#!/bin/sh\n") == "Shell"
    assert loc.detect_language(Path("tool"), b"plain") is None
    assert loc.detect_language(Path("x.unknownext")) is None


@pytest.mark.parametrize("path,expected", [
    ("tests/a.py", True), ("pkg/test_x.py", True), ("pkg/x_test.py", True), ("conftest.py", True),
    ("web/a.spec.ts", True), ("pkg/testing_utils.py", False), ("pkg/contest.py", False),
])
def test_is_test_path(path: str, expected: bool) -> None:
    assert loc.is_test_path(path) is expected


def test_analyse_totals_languages_dirs_and_skips(tmp_path: Path) -> None:
    rep = loc.analyse(make_repo(tmp_path), depth=1, top=2)
    langs = {r["language"]: r for r in rep["languages"]}
    assert set(langs) == {"Python", "JavaScript", "Shell"}
    assert langs["Python"]["files"] == 3              # .venv and __pycache__ skipped
    assert langs["Shell"]["code"] == 1 and langs["Shell"]["comment"] == 2
    assert {d["dir"] for d in rep["dirs"]} == {".", "pkg", "tests"}
    assert rep["skipped"]["unknown"] == 1             # the png
    assert len(rep["top_files"]) == 2 and rep["top_files"][0]["path"] == "pkg/mod.py"
    assert rep["totals"]["lines"] == sum(rep["totals"][k] for k in loc.KINDS)


def test_analyse_depth_zero_and_two(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert [d["dir"] for d in loc.analyse(repo, depth=0)["dirs"]] == ["."]
    assert "pkg/sub" in {d["dir"] for d in loc.analyse(repo, depth=2)["dirs"]}


def test_analyse_test_split_and_filters(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    rep = loc.analyse(repo)
    assert rep["tests"]["test"]["files"] == 2          # tests/test_mod.py + conftest.py
    only = loc.analyse(repo, tests="only")
    assert only["totals"]["files"] == 2
    none = loc.analyse(repo, tests="none", languages={"python"})
    assert [f["path"] for f in none["top_files"]] == ["pkg/mod.py"]


def test_analyse_max_bytes_and_tokenize_fallback(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "broken.py").write_text('x = """open\n# not closed\n')
    rep = loc.analyse(repo, max_bytes=10_000)
    assert rep["tokenize_errors"] == ["broken.py"]
    assert loc.analyse(repo, max_bytes=10)["skipped"]["too_large"] > 0


def test_cli_json_default(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["loc", "--repo", str(make_repo(tmp_path))]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["totals"]["files"] == 5 and "tests" in data


def test_cli_text_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["loc", "--repo", str(repo), "--format", "text", "--top", "1"]) == 0
    out = capsys.readouterr().out
    assert "By language" in out and "Largest files" in out and "test:code ratio" in out
    assert main(["loc", "--repo", str(repo), "--format", "md", "--lang", "Python"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("## Lines of code") and "| `Python` |" in md and "JavaScript" not in md


def test_cli_out_refuses_overwrite(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    out = tmp_path / "loc.md"
    assert main(["loc", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["out"] == str(out.resolve())
    assert out.read_text().startswith("## Lines of code")
    assert main(["loc", "--repo", str(repo), "--out", str(out)]) == 2
    assert main(["loc", "--repo", str(repo), "--out", str(out), "--force"]) == 0


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["loc", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["loc", "--repo", str(tmp_path), "--depth", "-1"]) == 2


def test_cli_config_defaults(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["loc", "--repo", str(repo), "--set", "features.loc.top=1", "--set", "features.loc.depth=0"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["top_files"]) == 1 and data["depth"] == 0


def test_virtualenv_with_any_name_is_skipped(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "myenv").mkdir()
    (repo / "myenv" / "pyvenv.cfg").write_text("home = /x\n")
    (repo / "myenv" / "a.py").write_text("x = 1\n")
    assert all(not f["path"].startswith("myenv") for f in loc.analyse(repo, top=100)["top_files"])


def test_python_counts_line_up_with_form_feeds() -> None:
    counts = loc.count_python("x = 1\n\x0c\n# c\ny = 2\n")
    assert counts == {"code": 2, "comment": 1, "docstring": 0, "blank": 1}   # 4 lines, not 5
