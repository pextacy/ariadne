"""Tests for the suppressions feature (``ariadne suppressions``)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import suppressions_audit as sa

from _support import write_file as _write

CODE = '''import os  # noqa: F401
import sys  # noqa
x: int = "a"  # type: ignore[assignment]
y = os.missing  # type: ignore
z = 1  # pyright: ignore[reportGeneralTypeIssues]
s = "# noqa  # type: ignore  inside a string"
"""docstring: # pylint: disable=all"""
def f():  # pragma: no cover
    return 1
w = 2  # pragma: no branch
eval("1")  # nosec B307
exec("1")  # nosec
v = 3  # noqa: E501  # type: ignore[misc]
# pylint: disable=invalid-name
Bad = 1
# pylint: enable=invalid-name
q = 4  # pylint: disable=protected-access
# pylint: disable-next=unused-variable
u = 5
# pylint: disable-msg=C0103
# fmt: off
M = [1,0,
     0,1]
# fmt: on
n = 6  # fmt: skip
# isort: skip
# a comment that only talks about type: ignore is fine
'''


def _repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    _write(r, "pkg/mod.py", CODE)
    _write(r, "pkg/flaky.py", "# flake8: noqa\nimport os\n")
    _write(r, "pkg/ruffed.py", "# ruff: noqa: F401\nimport os\n")
    _write(r, "pkg/typed.py", "# mypy: ignore-errors\nx = 1\n")
    _write(r, "pkg/typed2.py", "# mypy: disable-error-code=\"attr-defined, misc\"\nx = 1\n")
    _write(r, "pkg/head.py", "#!/usr/bin/env python\n# type: ignore\nx = 1\n")
    _write(r, "pkg/skip.py", "# pylint: skip-file\n# isort: skip_file\nx = 1\n")
    _write(r, "pkg/open_fmt.py", "x = 1\n# fmt: off\ny = [1,\n  2]\n")
    _write(r, "pkg/all.py", "x = 1  # pylint: disable=all\n")
    _write(r, "pkg/broken.py", 'x = """never closed\n# noqa\n')
    _write(r, "pkg/clean.py", "x = 1\n")
    _write(r, "tests/test_x.py", "import os  # noqa: F401\n")
    _write(r, "notes.txt", "# noqa\n")
    return r


def _opts(**kw: object) -> dict:
    return {**sa.DEFAULTS, **kw}


def _scan_text(text: str, kinds: tuple[str, ...] = sa.KINDS) -> list[sa.Finding]:
    return sa.scan_text(text, "m.py", set(kinds))[0]


def _mod() -> dict[int, list[sa.Finding]]:
    out: dict[int, list[sa.Finding]] = {}
    for f in _scan_text(CODE):
        out.setdefault(f.line, []).append(f)
    return out


def test_noqa_bare_vs_codes() -> None:
    m = _mod()
    assert m[1][0].kind == "noqa" and m[1][0].codes == ["F401"] and not m[1][0].blanket
    assert m[2][0].bare and m[2][0].blanket


def test_type_ignore_bare_vs_codes() -> None:
    m = _mod()
    assert m[3][0].codes == ["assignment"] and not m[3][0].blanket
    assert m[4][0].bare and m[4][0].blanket and m[4][0].reason


def test_pyright() -> None:
    f = _mod()[5][0]
    assert f.kind == "pyright-ignore" and f.codes == ["reportGeneralTypeIssues"]


def test_strings_and_docstrings_ignored() -> None:
    m = _mod()
    assert 6 not in m and 7 not in m


def test_no_cover_scopes() -> None:
    m = _mod()
    assert m[8][0].kind == "no-cover" and m[8][0].scope == "block" and m[8][0].codes == ["cover"]
    assert m[10][0].codes == ["branch"] and m[10][0].scope == "line"


def test_nosec() -> None:
    m = _mod()
    assert m[11][0].codes == ["B307"] and not m[11][0].blanket
    assert m[12][0].bare and m[12][0].blanket


def test_two_directives_on_one_line() -> None:
    assert [(f.kind, f.codes) for f in _mod()[13]] == [("noqa", ["E501"]), ("type-ignore", ["misc"])]


def test_pylint_block_closed_by_enable() -> None:
    m = _mod()
    f = m[14][0]
    assert f.kind == "pylint" and f.scope == "block" and f.codes == ["invalid-name"] and f.end_line == 16
    assert 16 not in m  # enable is not a suppression


def test_pylint_line_next_and_msg() -> None:
    m = _mod()
    assert m[17][0].scope == "line" and m[17][0].codes == ["protected-access"]
    assert m[18][0].scope == "next-line"
    assert m[20][0].codes == ["C0103"] and not m[20][0].bare


def test_fmt_region_and_skip() -> None:
    m = _mod()
    assert m[21][0].kind == "fmt" and m[21][0].scope == "region" and m[21][0].end_line == 24
    assert 24 not in m
    assert m[25][0].codes == ["skip"]


def test_isort_and_prose() -> None:
    m = _mod()
    assert m[26][0].kind == "isort" and m[26][0].codes == ["skip"]
    assert 27 not in m


def test_file_level_directives(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    rep = sa.scan(r, [r], _opts())
    by_path = {}
    for f in rep["findings"]:
        by_path.setdefault(f["path"], []).append(f)
    assert by_path["pkg/flaky.py"][0]["kind"] == "noqa-file" and by_path["pkg/flaky.py"][0]["blanket"]
    ruff = by_path["pkg/ruffed.py"][0]
    assert ruff["codes"] == ["F401"] and not ruff["blanket"] and ruff["scope"] == "file"
    assert by_path["pkg/typed.py"][0]["blanket"] and by_path["pkg/typed.py"][0]["kind"] == "mypy-file"
    assert by_path["pkg/typed2.py"][0]["codes"] == ["attr-defined", "misc"]
    head = by_path["pkg/head.py"][0]
    assert head["scope"] == "file" and head["blanket"]
    assert [f["blanket"] for f in by_path["pkg/skip.py"]] == [True, True]
    assert by_path["pkg/all.py"][0]["blanket"] and by_path["pkg/all.py"][0]["codes"] == ["all"]


def test_unclosed_fmt_off_is_blanket() -> None:
    f = _scan_text("x = 1\n# fmt: off\ny = 2\n")[0]
    assert f.blanket and f.end_line == 3


def test_tokenize_failure_fallback(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    rep = sa.scan(r, [r], _opts())
    assert any(e["path"] == "pkg/broken.py" for e in rep["errors"])


def test_summary_and_files(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    rep = sa.scan(r, [r], _opts())
    s = rep["summary"]
    assert s["n_findings"] == len(rep["findings"])
    assert s["by_code"]["noqa:F401"] == 2 and s["by_code"]["type-ignore (bare)"] >= 1
    assert s["n_blanket"] == sum(f["blanket"] for f in rep["findings"])
    assert rep["files"][0]["path"] == "pkg/mod.py"
    assert not any(f["path"] == "notes.txt" for f in rep["findings"])
    assert not any(f["path"] == "pkg/clean.py" for f in rep["files"])
    test_row = next(f for f in rep["files"] if f["path"] == "tests/test_x.py")
    assert test_row["is_test"] is True


def test_kind_filter(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    rep = sa.scan(r, [r], _opts(kinds=["nosec"]))
    assert {f["kind"] for f in rep["findings"]} == {"nosec"}


def test_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["suppressions", "--repo", str(_repo(tmp_path))])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and rep["summary"]["n_blanket"] > 0


def test_cli_fail_on_blanket(tmp_path: Path) -> None:
    assert main(["suppressions", "--repo", str(_repo(tmp_path)), "--fail-on-blanket"]) == 1
    clean = tmp_path / "c"
    _write(clean, "a.py", "import os  # noqa: F401\n")
    assert main(["suppressions", "--repo", str(clean), "--fail-on-blanket"]) == 0


def test_cli_blanket_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["suppressions", "--repo", str(_repo(tmp_path)), "--blanket-only"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["findings"] and all(f["blanket"] for f in rep["findings"])
    assert rep["summary"]["n_findings"] > len(rep["findings"])


def test_cli_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["suppressions", "--repo", str(_repo(tmp_path)), "--format", "text", "--kind", "noqa"])
    out = capsys.readouterr().out
    assert "pkg/mod.py:2: noqa BLANKET noqa" in out and "type-ignore" not in out


def test_cli_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["suppressions", "--repo", str(_repo(tmp_path)), "--format", "md"])
    out = capsys.readouterr().out
    assert out.startswith("# Suppressions") and "## Blanket suppressions" in out and "## Files" in out


def test_cli_include_exclude(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["suppressions", "--repo", str(_repo(tmp_path)), "--exclude", "tests/", "--include", "*.py"])
    rep = json.loads(capsys.readouterr().out)
    assert not any(f["path"].startswith("tests/") for f in rep["findings"])


def test_cli_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dest = tmp_path / "o" / "s.md"
    rc = main(["suppressions", "--repo", str(_repo(tmp_path)), "--format", "md", "--out", str(dest)])
    summary = json.loads(capsys.readouterr().out)
    assert rc == 0 and dest.exists() and summary["n_blanket"] > 0


def test_cli_bad_config_kind(tmp_path: Path) -> None:
    assert main(["suppressions", "--repo", str(_repo(tmp_path)), "--set", 'features.suppressions.kinds=["bogus"]']) == 2


def test_cli_max_findings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["suppressions", "--repo", str(_repo(tmp_path)), "--set", "features.suppressions.max_findings=3"])
    rep = json.loads(capsys.readouterr().out)
    assert len(rep["findings"]) == 3 and rep["summary"]["truncated"]


def test_deterministic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = _repo(tmp_path)
    main(["suppressions", "--repo", str(r)])
    a = capsys.readouterr().out
    main(["suppressions", "--repo", str(r)])
    assert a == capsys.readouterr().out


def test_code_excerpt_uses_tokenize_line_numbers() -> None:
    # str.splitlines() also breaks at the form feed, which shifted the excerpt / "before" text
    text = "x = 1  # \x0c page\ny = 2  # noqa: E501\nz = 3\n"
    [f] = _scan_text(text)
    assert f.line == 2 and f.code == "y = 2  # noqa: E501"
