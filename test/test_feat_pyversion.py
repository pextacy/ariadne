"""Tests for the ``pyversion`` feature (ariadne/features/pyversion.py + _pyversion_files/_pyversion_rules)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import pyversion as pv
from ariadne.features._pyversion_files import collect, parse_version


def features(src: str) -> dict[str, dict]:
    found = pv.scan_source(src, ast.parse(src))
    return {f["feature"]: f for f in found}


def need(src: str) -> str:
    row = pv.summarise_file("x.py", pv.scan_source(src, ast.parse(src)), (3, 0), 50)
    return row["minimum"]


def make_repo(root: Path, files: dict[str, str], requires: str | None = None) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    if requires is not None:
        (root / "pyproject.toml").write_text(f'[project]\nname = "x"\nrequires-python = "{requires}"\n')
    return root


@pytest.mark.parametrize("src,version", [
    ("if (n := 1):\n    pass\n", "3.8"),
    ("def f(a, /, b):\n    pass\n", "3.8"),
    ("match x:\n    case 1:\n        pass\n", "3.10"),
    ("try:\n    pass\nexcept* ValueError:\n    pass\n", "3.11"),
    ("def f[T](x: T) -> T:\n    return x\n", "3.12"),
    ("type A = int\n", "3.12"),
    ("x = f\"{d[\"k\"]}\"\n", "3.12"),
    ("x = f'{a!r}'\n", "3.6"),
    ("x = f'{a=}'\n", "3.8"),
    ("with (open('a') as f, open('b') as g):\n    pass\n", "3.10"),
    ("with (open('a')) as f:\n    pass\n", "3.0"),
    ("@buttons[0].clicked\ndef f():\n    pass\n", "3.9"),
    ("x = a[*b]\n", "3.11"),
    ("n = 1_000\n", "3.6"),
])
def test_syntax_versions(src: str, version: str) -> None:
    assert need(src) == version


def test_stdlib_apis_through_imports() -> None:
    src = ("import zoneinfo\nimport tomllib\nfrom functools import cache\nimport itertools as it\n"
           "import datetime\nx = it.pairwise([1])\ny = datetime.UTC\nz = s.removeprefix('a')\n")
    f = features(src)
    assert f["import zoneinfo"]["version"] == (3, 9)
    assert f["import tomllib"]["version"] == (3, 11)
    assert f["functools.cache"]["version"] == (3, 9)
    assert f["itertools.pairwise"]["version"] == (3, 10)
    assert f["datetime.UTC"]["version"] == (3, 11)
    assert f[".removeprefix()"]["kind"] == "method"


def test_runtime_annotations_and_future_import() -> None:
    assert need("def f(x: int | None) -> list[int]:\n    pass\n") == "3.10"
    assert need("from __future__ import annotations\ndef f(x: int | None) -> list[int]:\n    pass\n") == "3.0"
    assert need("def f():\n    x: int | None = None\n") == "3.6"          # local annotations are not evaluated
    assert need("isinstance(x, int | str)\n") == "3.10"
    assert need("Alias = int | None\n") == "3.10"


def test_guards_skip_runtime_but_not_syntax() -> None:
    src = ("import sys\ntry:\n    import tomllib\nexcept ImportError:\n    import tomli as tomllib\n"
           "if sys.version_info >= (3, 9):\n    from functools import cache\n"
           "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from typing import Self\n")
    assert need(src) == "3.5"
    found = pv.scan_source(src, ast.parse(src))
    assert {f["feature"] for f in found if f["guarded"]} >= {"import tomllib", "functools.cache", "typing.Self"}


def test_kwargs_and_builtins() -> None:
    f = features("from dataclasses import dataclass\n@dataclass(slots=True)\nclass A:\n    pass\n"
                 "z = zip(a, b, strict=True)\nanext(it)\n")
    assert f["dataclasses.dataclass(slots=...)"]["version"] == (3, 10)
    assert f["zip(strict=...)"]["version"] == (3, 10)
    assert f["builtin anext"]["version"] == (3, 10)
    assert "builtin anext" not in features("def anext(x):\n    return x\nanext(1)\n")


@pytest.mark.parametrize("spec,expected", [
    (">=3.8", (3, 8)), (">=3.8,<4", (3, 8)), ("~=3.9", (3, 9)), ("^3.7", (3, 7)), (">=3.6, !=3.7.*", (3, 6)),
    ("==3.10.*", (3, 10)), ("<3.12", None),
])
def test_lower_bound(spec: str, expected) -> None:
    assert pv.lower_bound(spec) == expected


def test_declared_sources(tmp_path: Path) -> None:
    (tmp_path / "setup.cfg").write_text("[options]\npython_requires = >=3.7\n")
    assert pv.declared_requirement(tmp_path)["source"] == "setup.cfg"
    (tmp_path / "setup.cfg").unlink()
    (tmp_path / "setup.py").write_text("from setuptools import setup\nsetup(name='x', python_requires='>=3.9')\n")
    assert pv.declared_requirement(tmp_path)["minimum"] == (3, 9)
    (tmp_path / "pyproject.toml").write_text('[tool.poetry.dependencies]\npython = "^3.10"\n')
    assert pv.declared_requirement(tmp_path) == {"spec": "^3.10", "source": "pyproject.toml", "minimum": (3, 10)}


def test_cli_mismatch_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, {"pkg/a.py": "match x:\n    case _:\n        pass\n", "pkg/b.py": "x = 1\n"}, ">=3.8")
    assert main(["pyversion", "--repo", str(repo)]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["minimum"] == "3.10" and rep["verdict"] == "mismatch"
    assert rep["blockers"][0]["path"] == "pkg/a.py"
    assert rep["files"][0]["path"] == "pkg/a.py"


def test_cli_ok_undeclared_and_override(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, {"a.py": "x = f'{y}'\n"})
    assert main(["pyversion", "--repo", str(repo)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "undeclared"
    assert main(["pyversion", "--repo", str(repo), "--declared", "3.9"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["verdict"] == "ok" and rep["note"]


def test_cli_md_and_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": "import tomllib\n"}, ">=3.11")
    out = tmp_path / "rep.md"
    assert main(["pyversion", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["minimum"] == "3.11"
    text = out.read_text()
    assert "## Minimum Python version" in text and "import tomllib" in text


def test_skips_venv_and_build_dirs_and_globs(tmp_path: Path) -> None:
    make_repo(tmp_path, {"a.py": "", "build/b.py": "", ".venv/c.py": "", "env2/pyvenv.cfg": "", "env2/d.py": "",
                         "tests/test_x.py": "", "pkg.egg-info/e.py": ""})
    _, srcs = collect(tmp_path, None)
    assert [s.rel for s in srcs] == ["a.py", "tests/test_x.py"]
    _, srcs = collect(tmp_path, None, exclude=["tests"])
    assert [s.rel for s in srcs] == ["a.py"]
    _, srcs = collect(tmp_path, None, include=["tests/*"])
    assert [s.rel for s in srcs] == ["tests/test_x.py"]


def test_unparsable_file_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, {"bad.py": "def (:\n", "ok.py": "x = 1\n"})
    assert main(["pyversion", "--repo", str(repo)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["errors"][0]["path"] == "bad.py" and rep["n_files"] == 1


def test_bad_input_exit_2(tmp_path: Path) -> None:
    assert main(["pyversion", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["pyversion", "--repo", str(tmp_path), "--declared", "three"]) == 2
    with pytest.raises(ValueError):
        parse_version("3")


def test_out_refuses_run_artifacts(tmp_path: Path) -> None:
    make_repo(tmp_path, {"a.py": ""})
    assert main(["pyversion", "--repo", str(tmp_path), "--out", str(tmp_path / "plan.json")]) == 2


def test_write_source_keeps_mode_and_refuses_symlinks(tmp_path: Path) -> None:
    # regression: --write rewrites (fstring-upgrade, typing-modernize) dropped the exec bit and
    # replaced symlinked sources with regular files
    import os
    import stat

    from ariadne.features._pyversion_files import write_source

    script = tmp_path / "tool.py"
    script.write_text("print(1)\n")
    os.chmod(script, 0o755)
    write_source(script, "print(2)\n")
    assert script.read_text() == "print(2)\n" and stat.S_IMODE(script.stat().st_mode) == 0o755
    assert [p.name for p in tmp_path.iterdir()] == ["tool.py"]
    link = tmp_path / "link.py"
    link.symlink_to(script)
    with pytest.raises(ValueError):
        write_source(link, "x = 1\n")
    assert script.read_text() == "print(2)\n"


def test_collect_skips_symlinked_files(tmp_path: Path) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("y = 2\n")
    (repo / "b.py").symlink_to(outside)
    assert [s.rel for s in collect(repo, [])[1]] == ["a.py"]
