"""Tests for the tree-sitter chunker (ariadne/index/chunker.py).

Every test builds a tiny repository under pytest's ``tmp_path`` so the suite is
offline, fast and deterministic.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from ariadne.core.types import Chunk
from ariadne.index.chunker import chunk_file, chunk_repo


def _cfg(**index: object) -> dict:
    return {"index": dict(index)}


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return path


def _by_symbol(chunks: list[Chunk]) -> dict[str, Chunk]:
    out: dict[str, Chunk] = {}
    for c in chunks:
        assert c.symbol not in out, f"duplicate symbol {c.symbol}"
        out[c.symbol] = c
    return out


def _assert_exact_lines(chunk: Chunk, file_path: Path) -> None:
    lines = file_path.read_text(encoding="utf-8").split("\n")
    assert chunk.text == "\n".join(lines[chunk.start_line - 1:chunk.end_line]), chunk.id


SAMPLE = '''
"""Module docstring."""
import os
import requests as rq
from collections import OrderedDict

TIMEOUT = 5


def fetch(url):
    return rq.get(url, timeout=TIMEOUT)


# helper comment attached to the decorated function
@staticmethod
def decorated():
    return 1


async def afetch(url):
    return await something(url)


class Client:
    """Client docstring."""

    retries = 3

    def __init__(self, base):
        self.base = base

    # comment for get
    def get(self, path):
        return rq.get(self.base + path)

    class Inner:
        def deep(self):
            return OrderedDict()


AFTER = os.getcwd()
'''


@pytest.fixture()
def sample_repo(tmp_path: Path) -> Path:
    _write(tmp_path, "pkg/client.py", SAMPLE)
    return tmp_path


def test_python_symbols_and_kinds(sample_repo: Path) -> None:
    chunks = chunk_repo(sample_repo, _cfg())
    kinds = {(c.symbol, c.kind) for c in chunks}
    assert ("fetch", "function") in kinds
    assert ("decorated", "function") in kinds
    assert ("afetch", "function") in kinds
    assert ("Client", "class") in kinds
    assert ("Client.__init__", "method") in kinds
    assert ("Client.get", "method") in kinds
    assert ("Client.Inner", "class") in kinds
    assert ("Client.Inner.deep", "method") in kinds
    module_chunks = [c for c in chunks if c.symbol == "<module>"]
    assert [c.kind for c in module_chunks] == ["module", "module"]
    assert all(c.language == "python" and c.path == "pkg/client.py" for c in chunks)


def test_python_line_numbers_and_text(sample_repo: Path) -> None:
    path = sample_repo / "pkg/client.py"
    lines = path.read_text().split("\n")
    chunks = chunk_repo(sample_repo, _cfg())
    for c in chunks:
        _assert_exact_lines(c, path)
        assert c.id == f"{c.path}::{c.symbol}::{c.start_line}"
    by = {c.symbol: c for c in chunks if c.symbol != "<module>"}

    fetch = by["fetch"]
    assert lines[fetch.start_line - 1] == "def fetch(url):"
    assert fetch.end_line == fetch.start_line + 1

    # A comment directly above a (decorated) definition belongs to that definition.
    dec = by["decorated"]
    assert lines[dec.start_line - 1].startswith("# helper comment")
    assert "@staticmethod" in dec.text and dec.text.rstrip().endswith("return 1")

    get = by["Client.get"]
    assert get.text.lstrip().startswith("# comment for get")
    assert lines[get.end_line - 1].strip() == "return rq.get(self.base + path)"

    # Class chunk keeps header, docstring and class-level statements, not the methods.
    cls = by["Client"]
    assert cls.text.startswith("class Client:")
    assert '"""Client docstring."""' in cls.text and "retries = 3" in cls.text
    assert "def __init__" not in cls.text
    assert cls.end_line < by["Client.__init__"].start_line

    deep = by["Client.Inner.deep"]
    assert lines[deep.start_line - 1].strip() == "def deep(self):"


def test_module_chunks_hold_imports_and_globals(sample_repo: Path) -> None:
    chunks = chunk_repo(sample_repo, _cfg())
    head, tail = [c for c in chunks if c.symbol == "<module>"]
    assert head.start_line == 1
    assert "import os" in head.text and "from collections import OrderedDict" in head.text
    assert "TIMEOUT = 5" in head.text
    assert tail.text.strip() == "AFTER = os.getcwd()"
    for c in chunks:
        assert c.imports == ["os", "requests", "collections"]


def test_chunks_sorted_and_non_overlapping(sample_repo: Path) -> None:
    chunks = chunk_repo(sample_repo, _cfg())
    starts = [c.start_line for c in chunks]
    assert starts == sorted(starts)
    for a, b in zip(chunks, chunks[1:]):
        assert a.end_line < b.start_line, (a.id, b.id)
    assert len({c.id for c in chunks}) == len(chunks)


def test_deterministic_output(sample_repo: Path) -> None:
    _write(sample_repo, "a.py", "def a():\n    pass\n")
    first = [c.to_dict() for c in chunk_repo(sample_repo, _cfg())]
    second = [c.to_dict() for c in chunk_repo(sample_repo, _cfg())]
    assert first == second
    assert [c["path"] for c in first] == sorted(c["path"] for c in first)


def test_class_without_body_statements_and_empty_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "m.py", """
        class Empty:
            def only(self):
                return 0
        """)
    _write(tmp_path, "blank.py", "\n\n")
    chunks = chunk_repo(tmp_path, _cfg())
    by = _by_symbol(chunks)
    assert by["Empty"].start_line == 1 and by["Empty"].end_line == 1
    assert by["Empty.only"].start_line == 2 and by["Empty.only"].end_line == 3
    assert all(c.path == "m.py" for c in chunks)
    for c in chunks:
        _assert_exact_lines(c, path)


def test_oversize_chunk_split_at_line_boundaries(tmp_path: Path) -> None:
    body = "\n".join(f"    value_{i} = {i} * 1234567" for i in range(60))
    path = _write(tmp_path, "big.py", f"def big():\n{body}\n    return 0\n")
    chunks = chunk_repo(tmp_path, _cfg(max_chunk_chars=200))
    pieces = [c for c in chunks if c.symbol == "big"]
    assert len(pieces) > 1
    assert pieces[0].start_line == 1
    assert pieces[-1].end_line == 62
    for a, b in zip(pieces, pieces[1:]):
        assert b.start_line == a.end_line + 1
    for p in pieces:
        assert len(p.text) <= 200
        assert p.kind == "function"
        _assert_exact_lines(p, path)
    assert len({p.id for p in pieces}) == len(pieces)


def test_single_overlong_line_is_cut_with_unique_ids(tmp_path: Path) -> None:
    long_value = "x" * 950
    _write(tmp_path, "long.py", f'S = "{long_value}"\n')
    chunks = chunk_repo(tmp_path, _cfg(max_chunk_chars=200))
    assert len(chunks) == 5
    assert all(c.start_line == c.end_line == 1 for c in chunks)
    assert all(len(c.text) <= 200 for c in chunks)
    assert "".join(c.text for c in chunks) == f'S = "{long_value}"'
    ids = [c.id for c in chunks]
    assert ids[0] == "long.py::<module>::1"
    assert ids[1:] == [f"long.py::<module>::1~{n}" for n in range(1, 5)]


def test_invalid_settings_rejected(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "x = 1\n")
    with pytest.raises(ValueError, match="max_chunk_chars"):
        chunk_repo(tmp_path, _cfg(max_chunk_chars=50))
    with pytest.raises(ValueError, match="fallback_window_lines"):
        chunk_repo(tmp_path, _cfg(fallback_window_lines=0))


def test_pyproject_toml_section_chunks(tmp_path: Path) -> None:
    path = _write(tmp_path, "pyproject.toml", """
        # top comment
        [project]
        name = "demo"
        dependencies = [
            "requests>=2",
        ]

        [tool.pytest.ini_options]
        testpaths = ["test"]

        [[tool.mypy.overrides]]
        module = "x"
        """)
    chunks = chunk_repo(tmp_path, _cfg())
    assert [c.symbol for c in chunks] == ["<config>", "project", "tool.pytest.ini_options", "tool.mypy.overrides"]
    assert all(c.kind == "config" and c.language == "toml" for c in chunks)
    by = _by_symbol(chunks)
    assert by["<config>"].start_line == 1 and by["<config>"].end_line == 1
    assert by["project"].start_line == 2
    assert '"requests>=2",' in by["project"].text  # array lines are not mistaken for headers
    for c in chunks:
        _assert_exact_lines(c, path)


def test_ini_cfg_section_chunks(tmp_path: Path) -> None:
    path = _write(tmp_path, "setup.cfg", """
        [metadata]
        name = demo

        [options]
        install_requires =
            requests
            [not-a-section]
        """)
    chunks = chunk_repo(tmp_path, _cfg())
    assert [c.symbol for c in chunks] == ["metadata", "options"]
    assert all(c.language == "ini" for c in chunks)
    assert "[not-a-section]" in chunks[1].text
    for c in chunks:
        _assert_exact_lines(c, path)


def test_yaml_top_level_key_chunks(tmp_path: Path) -> None:
    path = _write(tmp_path, ".github/workflows/ci.yml", """
        name: CI
        on:
          push: {}
        jobs:
          test:
            runs-on: ubuntu-latest
        """)
    chunks = chunk_repo(tmp_path, _cfg())
    assert [c.symbol for c in chunks] == ["name", "on", "jobs"]
    assert all(c.language == "yaml" and c.kind == "config" for c in chunks)
    assert (chunks[2].start_line, chunks[2].end_line) == (4, 6)
    for c in chunks:
        _assert_exact_lines(c, path)


def test_json_requirements_and_setup_py_whole_file(tmp_path: Path) -> None:
    _write(tmp_path, "settings.json", '{\n  "a": 1\n}\n')
    _write(tmp_path, "requirements-dev.txt", "requests==2.31\npytest\n")
    _write(tmp_path, "requirements/base.txt", "httpx\n")
    _write(tmp_path, "setup.py", "from setuptools import setup\nimport os\nsetup(name='x')\n")
    _write(tmp_path, "notes.txt", "not a config\n")
    chunks = chunk_repo(tmp_path, _cfg())
    by_path = {c.path: c for c in chunks}
    assert set(by_path) == {"settings.json", "requirements-dev.txt", "requirements/base.txt", "setup.py"}
    assert all(c.kind == "config" and c.symbol == "<config>" for c in chunks)
    assert by_path["settings.json"].language == "json"
    assert by_path["settings.json"].start_line == 1 and by_path["settings.json"].end_line == 3
    assert by_path["requirements-dev.txt"].language == "text"
    assert by_path["requirements/base.txt"].language == "text"
    assert by_path["setup.py"].language == "python"
    assert by_path["setup.py"].imports == ["setuptools", "os"]


def test_lock_files_and_unsupported_files_skipped(tmp_path: Path) -> None:
    _write(tmp_path, "package-lock.json", "{}\n")
    _write(tmp_path, "README.md", "# hi\n")
    _write(tmp_path, "img.py", "x = 1\n")
    (tmp_path / "bin.py").write_bytes(b"x = 1\x00\x00\n")
    chunks = chunk_repo(tmp_path, _cfg())
    assert {c.path for c in chunks} == {"img.py"}


def test_parse_failure_falls_back_to_line_windows(tmp_path: Path) -> None:
    good = "\n".join(f"v{i} = {i}" for i in range(10))
    path = _write(tmp_path, "broken.py", f"import os\nfrom a.b import c\n{good}\ndef broken(:\n    pass\n")
    n_lines = len(path.read_text().split("\n")) - 1
    chunks = chunk_repo(tmp_path, _cfg(fallback_window_lines=5))
    assert all(c.kind == "module" and c.symbol == "<module>" for c in chunks)
    assert [(c.start_line, c.end_line) for c in chunks] == [
        (s, min(s + 4, n_lines)) for s in range(1, n_lines + 1, 5)
    ]
    for c in chunks:
        _assert_exact_lines(c, path)
        assert c.imports == ["os", "a.b"]


def test_default_and_always_excluded_dirs(tmp_path: Path) -> None:
    _write(tmp_path, "src/keep.py", "x = 1\n")
    for d in (".venv", "node_modules", "__pycache__", "build", ".git", ".pytest_cache",
              "lib/site-packages", "demo.egg-info"):
        _write(tmp_path, f"{d}/skip.py", "y = 2\n")
    chunks = chunk_repo(tmp_path, {})
    assert {c.path for c in chunks} == {"src/keep.py"}


def test_custom_exclude_dirs_by_name_and_path(tmp_path: Path) -> None:
    _write(tmp_path, "src/keep.py", "x = 1\n")
    _write(tmp_path, "vendor/skip.py", "x = 1\n")
    _write(tmp_path, "tests/fixtures/skip.py", "x = 1\n")
    _write(tmp_path, "tests/test_keep.py", "x = 1\n")
    _write(tmp_path, "other/fixtures/keep.py", "x = 1\n")
    chunks = chunk_repo(tmp_path, _cfg(exclude_dirs=["vendor", "tests/fixtures/"]))
    assert {c.path for c in chunks} == {"src/keep.py", "tests/test_keep.py", "other/fixtures/keep.py"}


def test_custom_exclude_list_replaces_defaults(tmp_path: Path) -> None:
    _write(tmp_path, "build/gen.py", "x = 1\n")
    _write(tmp_path, ".mypy_cache/c.json", "{}\n")
    chunks = chunk_repo(tmp_path, _cfg(exclude_dirs=["vendor"]))
    assert {c.path for c in chunks} == {"build/gen.py"}


def test_chunk_file_relative_absolute_and_errors(sample_repo: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    abs_chunks = chunk_file(sample_repo / "pkg/client.py", sample_repo, _cfg())
    rel_chunks = chunk_file(Path("pkg/client.py"), sample_repo, _cfg())
    assert [c.to_dict() for c in abs_chunks] == [c.to_dict() for c in rel_chunks]
    assert [c.to_dict() for c in abs_chunks] == [c.to_dict() for c in chunk_repo(sample_repo, _cfg())]

    outside = tmp_path_factory.mktemp("outside") / "o.py"
    outside.write_text("x = 1\n")
    with pytest.raises(ValueError, match="not inside repository"):
        chunk_file(outside, sample_repo, _cfg())

    _write(sample_repo, "doc.md", "# x\n")
    assert chunk_file(sample_repo / "doc.md", sample_repo, _cfg()) == []


def test_chunk_repo_requires_directory(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        chunk_repo(tmp_path / "missing", _cfg())
