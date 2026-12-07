"""Tests for the import-cycles feature (``ariadne cycles``)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import import_cycles as ic

from _support import write_file as _write


def _repo(tmp_path: Path) -> Path:
    """a <-> b (runtime, relative imports), c -> d -> e -> c (3-cycle), f <-> g only via TYPE_CHECKING,
    h <-> i only via a function-local import, plus an acyclic j."""
    r = tmp_path / "repo"
    _write(r, "pkg/__init__.py", "")
    _write(r, "pkg/a.py", "from . import b\n")
    _write(r, "pkg/b.py", "from .a import thing\n")
    _write(r, "pkg/c.py", "import pkg.d\n")
    _write(r, "pkg/d.py", "from pkg import e\n")
    _write(r, "pkg/e.py", "from pkg.c import x\n")
    _write(r, "pkg/f.py", "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pkg.g import G\n")
    _write(r, "pkg/g.py", "from pkg.f import F\n")
    _write(r, "pkg/h.py", "def run():\n    from pkg import i\n    return i\n")
    _write(r, "pkg/i.py", "import pkg.h\n")
    _write(r, "pkg/j.py", "import os\nfrom pkg import a\n")
    _write(r, "pkg/broken.py", "def oops(:\n")
    return r


def _opts(**kw: object) -> dict:
    return {**ic.DEFAULTS, **kw}


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = main(["cycles", *argv])
    return rc, capsys.readouterr().out


def _by_members(doc: dict) -> dict[tuple[str, ...], dict]:
    return {tuple(c["modules"]): c for c in doc["cycles"]}


def test_finds_all_sccs(tmp_path: Path) -> None:
    doc = ic.build(_repo(tmp_path), {}, _opts())
    cyc = _by_members(doc)
    assert set(cyc) == {("pkg.a", "pkg.b"), ("pkg.c", "pkg.d", "pkg.e"), ("pkg.f", "pkg.g"), ("pkg.h", "pkg.i")}
    assert doc["summary"]["n_cycles"] == 4


def test_cycles_sorted_largest_first(tmp_path: Path) -> None:
    doc = ic.build(_repo(tmp_path), {}, _opts())
    assert doc["cycles"][0]["size"] == 3
    assert [c["id"] for c in doc["cycles"]] == [1, 2, 3, 4]


def test_relative_imports_resolved(tmp_path: Path) -> None:
    c = _by_members(ic.build(_repo(tmp_path), {}, _opts()))[("pkg.a", "pkg.b")]
    assert c["kind"] == "runtime"
    assert {(e["src"], e["dst"]) for e in c["chain"]} == {("pkg.a", "pkg.b"), ("pkg.b", "pkg.a")}


def test_chain_has_file_and_line(tmp_path: Path) -> None:
    c = _by_members(ic.build(_repo(tmp_path), {}, _opts()))[("pkg.c", "pkg.d", "pkg.e")]
    assert c["shortest_cycle"] == ["pkg.c", "pkg.d", "pkg.e", "pkg.c"]
    assert c["cycle_length"] == 3
    assert c["chain"][0]["path"] == "pkg/c.py" and c["chain"][0]["lines"] == [1]


def test_type_checking_cycle_is_soft(tmp_path: Path) -> None:
    c = _by_members(ic.build(_repo(tmp_path), {}, _opts()))[("pkg.f", "pkg.g")]
    assert c["kind"] == "soft"
    assert any(e["type_only"] for e in c["chain"])


def test_lazy_cycle_is_soft(tmp_path: Path) -> None:
    c = _by_members(ic.build(_repo(tmp_path), {}, _opts()))[("pkg.h", "pkg.i")]
    assert c["kind"] == "soft"
    assert any(e["lazy"] for e in c["chain"])


def test_exclude_type_checking(tmp_path: Path) -> None:
    doc = ic.build(_repo(tmp_path), {}, _opts(exclude_type_checking=True))
    assert ("pkg.f", "pkg.g") not in _by_members(doc)
    assert ("pkg.h", "pkg.i") in _by_members(doc)


def test_exclude_lazy(tmp_path: Path) -> None:
    doc = ic.build(_repo(tmp_path), {}, _opts(exclude_lazy=True))
    assert ("pkg.h", "pkg.i") not in _by_members(doc)
    assert ("pkg.f", "pkg.g") in _by_members(doc)


def test_runtime_only_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--runtime-only")
    doc = json.loads(out)
    assert rc == 0
    assert doc["summary"]["n_cycles"] == 2 == doc["summary"]["n_runtime_cycles"]
    assert doc["options"] == {"exclude_type_checking": True, "exclude_lazy": True, "include_tests": True}


def test_break_suggestion_prefers_runtime_edge(tmp_path: Path) -> None:
    c = _by_members(ic.build(_repo(tmp_path), {}, _opts()))[("pkg.f", "pkg.g")]
    assert c["break_suggestion"]["src"] == "pkg.g" and c["break_suggestion"]["at"] == "pkg/g.py:1"


def test_parse_errors_reported(tmp_path: Path) -> None:
    doc = ic.build(_repo(tmp_path), {}, _opts())
    assert [e["path"] for e in doc["parse_errors"]] == ["pkg/broken.py"]


def test_no_cycles(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = tmp_path / "clean"
    _write(r, "m/__init__.py", "")
    _write(r, "m/x.py", "from m import y\n")
    _write(r, "m/y.py", "import json\n")
    rc, out = _run(capsys, "--repo", str(r), "--format", "text", "--fail-on-cycles")
    assert rc == 0 and "no import cycles" in out


def test_fail_on_cycles_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, _ = _run(capsys, "--repo", str(_repo(tmp_path)), "--fail-on-cycles")
    assert rc == 1


def test_shortest_cycle_picks_minimum() -> None:
    edges = {("a", "b"): 1, ("b", "c"): 1, ("c", "a"): 1, ("b", "a"): 1}
    assert ic.shortest_cycle(["a", "b", "c"], edges) == ["a", "b", "a"]


def test_shortest_cycle_long_ring() -> None:
    names = [f"n{i}" for i in range(6)]
    edges = {(names[i], names[(i + 1) % 6]): 1 for i in range(6)}
    cyc = ic.shortest_cycle(names, edges)
    assert len(cyc) == 7 and cyc[0] == cyc[-1] == "n0"


def test_no_tests_option(tmp_path: Path) -> None:
    r = tmp_path / "r"
    _write(r, "app/__init__.py", "")
    _write(r, "app/core.py", "import tests.helpers\n")
    _write(r, "tests/__init__.py", "")
    _write(r, "tests/helpers.py", "import app.core\n")
    assert ic.build(r, {}, _opts())["summary"]["n_cycles"] == 1
    doc = ic.build(r, {}, _opts(include_tests=False))
    assert doc["summary"]["n_cycles"] == 0
    assert ic.build(r, {}, _opts())["cycles"][0]["has_tests"] is True


def test_text_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--format", "text")
    assert rc == 0
    assert "shortest: pkg.c -> pkg.d -> pkg.e -> pkg.c" in out
    assert "(TYPE_CHECKING)" in out and "(lazy)" in out


def test_md_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--format", "md")
    assert out.startswith("# Import cycles")
    assert "| # | Kind | Size |" in out and "## Cycle 1" in out


def test_mermaid_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--format", "mermaid", "--fence", "--direction", "TB")
    assert out.startswith("```mermaid\nflowchart TB")
    assert "subgraph scc1" in out and "-.->" in out and "linkStyle" in out
    assert out.rstrip().endswith("```")


def test_out_writes_file_and_prints_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "o" / "cycles.md"
    rc, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--format", "md", "--out", str(out_file))
    assert rc == 0
    assert out_file.read_text(encoding="utf-8").startswith("# Import cycles")
    summary = json.loads(out)
    assert summary["n_cycles"] == 4 and summary["out"] == str(out_file)


def test_max_cycles_truncates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--max-cycles", "1")
    doc = json.loads(out)
    assert len(doc["cycles"]) == 1 and doc["summary"]["truncated"] is True


def test_config_section_applies(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--set", "features.import-cycles.exclude_lazy=true")
    assert json.loads(out)["options"]["exclude_lazy"] is True


def test_bad_repo_is_input_error(tmp_path: Path) -> None:
    rc = main(["cycles", "--repo", str(tmp_path / "missing")])
    assert rc == 2


def test_bad_max_cycles(tmp_path: Path) -> None:
    assert main(["cycles", "--repo", str(_repo(tmp_path)), "--max-cycles", "0"]) == 2


def test_repo_not_modified(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = _repo(tmp_path)
    before = sorted(p.relative_to(r).as_posix() for p in r.rglob("*"))
    _run(capsys, "--repo", str(r), "--format", "text")
    assert sorted(p.relative_to(r).as_posix() for p in r.rglob("*")) == before


def test_deterministic_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = _repo(tmp_path)
    _, a = _run(capsys, "--repo", str(r))
    _, b = _run(capsys, "--repo", str(r))
    assert a == b
