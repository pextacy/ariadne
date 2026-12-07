"""Tests for the ``entrypoints`` feature (ariadne/features/entrypoints.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import entrypoints as ep

PYPROJECT = """\
[project]
name = "demo"
[project.scripts]
demo = "demo.cli:main"
demo-missing-attr = "demo.cli:nope"
demo-missing-mod = "demo.ghost:main"
demo-method = "demo.cli:App.run"
demo-bad = "not a target!"
[project.gui-scripts]
demo-gui = "demo.gui"
[project.entry-points."demo.plugins"]
core = "demo.cli:PLUGIN"
"""

CLI = """\
import argparse
import sys

PLUGIN = object()

class App:
    def run(self):
        pass

def main():
    p = argparse.ArgumentParser(prog="demo")
    sub = p.add_subparsers()
    sub.add_parser("build")
    sub.add_parser(name="clean")
    return 0

if __name__ == "__main__":
    sys.exit(main())
"""


def make_repo(root: Path, pyproject: str = PYPROJECT) -> Path:
    repo = root / "repo"
    (repo / "src" / "demo").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(pyproject)
    (repo / "src" / "demo" / "__init__.py").write_text("")
    (repo / "src" / "demo" / "cli.py").write_text(CLI)
    (repo / "src" / "demo" / "gui.py").write_text("x = 1\n")
    (repo / "src" / "demo" / "__main__.py").write_text("from demo.cli import main\nmain()\n")
    return repo


def test_declared_entries_and_resolution(tmp_path: Path) -> None:
    rep = ep.inventory(make_repo(tmp_path), scan=False)
    status = {e["name"]: e["status"] for e in rep["declared"]}
    assert status == {"demo": "ok", "demo-missing-attr": "missing-attr", "demo-missing-mod": "missing-module",
                      "demo-method": "ok", "demo-bad": "invalid", "demo-gui": "ok", "core": "ok"}
    groups = {e["name"]: e["group"] for e in rep["declared"]}
    assert groups["demo-gui"] == "gui_scripts" and groups["core"] == "demo.plugins"
    assert len(rep["broken"]) == 3


def test_resolve_method_missing_on_class(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    r = ep.resolve(repo, [".", "src"], "demo.cli:App.stop")
    assert r["status"] == "missing-attr" and "no stop" in r["detail"]


def test_resolve_imported_name_and_package_init(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "src" / "demo" / "__init__.py").write_text("from demo.cli import main as run\n")
    r = ep.resolve(repo, ["src"], "demo:run")
    assert r["status"] == "ok" and r["file"] == "src/demo/__init__.py" and r["detail"] == "imported name"


def test_resolve_unparsable_module(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "src" / "demo" / "broken.py").write_text("def (:\n")
    assert ep.resolve(repo, ["src"], "demo.broken:main")["status"] == "unparsable"


def test_resolve_names_under_try_and_if() -> None:
    tree = ast.parse("try:\n    from x import a\nexcept ImportError:\n    def b(): pass\nif True:\n    c = 1\n")
    assert {"a", "b", "c"} <= set(ep.top_level_names(tree))


def test_setup_cfg_and_setup_py_declarations(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    (repo / "lib" / "pkg").mkdir(parents=True)
    (repo / "lib" / "pkg" / "__init__.py").write_text("def main(): pass\n")
    (repo / "setup.cfg").write_text("[options]\npackage_dir =\n    =lib\n[options.entry_points]\n"
                                    "console_scripts =\n    cfgtool = pkg:main\n")
    (repo / "setup.py").write_text("from setuptools import setup\nsetup(entry_points={'console_scripts': "
                                   "['pytool = pkg:main', 'gone = pkg:absent']})\n")
    rep = ep.inventory(repo, scan=False)
    status = {(e["source"], e["name"]): e["status"] for e in rep["declared"]}
    assert status == {("setup.cfg", "cfgtool"): "ok", ("setup.py", "pytool"): "ok",
                      ("setup.py", "gone"): "missing-attr"}
    assert rep["roots"][0] == "lib"


def test_setup_py_ini_string_and_non_literal(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "tool.py").write_text("def run(): pass\n")
    (repo / "setup.py").write_text('from setuptools import setup\nsetup(entry_points="""\n[console_scripts]\n'
                                   't = tool:run\n""")\nsetup(entry_points=EPS)\n')
    rep = ep.inventory(repo, scan=False)
    assert [(e["name"], e["status"]) for e in rep["declared"]] == [("t", "ok")]
    assert any("not a literal" in e for e in rep["errors"])


def test_poetry_scripts(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, '[tool.poetry.scripts]\np = "demo.cli:main"\nq = {reference = "demo.cli:App", type = "console"}\n')
    assert [e["status"] for e in ep.inventory(repo, scan=False)["declared"]] == ["ok", "ok"]


def test_scan_main_blocks_and_runnable_packages(tmp_path: Path) -> None:
    rep = ep.inventory(make_repo(tmp_path))
    assert rep["main_blocks"] == [{"file": "src/demo/cli.py", "line": 17, "calls": ["main", "sys.exit"]}]
    assert rep["runnable_packages"] == [{"file": "src/demo/__main__.py", "run": "python -m demo"}]


def test_reversed_main_test_detected() -> None:
    info = ep.scan_file(ast.parse("if '__main__' == __name__:\n    go()\n"))
    assert info["main_blocks"][0]["calls"] == ["go"]


def test_argparse_commands(tmp_path: Path) -> None:
    rep = ep.inventory(make_repo(tmp_path))
    cli = next(c for c in rep["cli"] if c["framework"] == "argparse")
    assert cli["commands"] == ["build", "clean"] and cli["prog"] == ["demo"] and cli["parsers"] == 1


def test_click_and_typer_commands() -> None:
    click_src = ("import click\n@click.group()\ndef cli(): pass\n@cli.command('sync-all')\ndef sync(): pass\n"
                 "@cli.command()\ndef do_thing(): pass\n")
    fw = ep.scan_file(ast.parse(click_src))["frameworks"]["click"]
    assert fw["commands"] == ["cli (group)", "sync-all", "do-thing"]
    typer_src = "import typer\napp = typer.Typer()\n@app.command()\ndef hello_world(): pass\n@app.command(name='bye')\ndef b(): pass\n"
    fw = ep.scan_file(ast.parse(typer_src))["frameworks"]["typer"]
    assert fw["commands"] == ["hello-world", "bye"] and fw["parsers"] == 1


def test_fire_and_docopt() -> None:
    fw = ep.scan_file(ast.parse("import fire\nclass C: pass\nfire.Fire(C)\n"))["frameworks"]
    assert fw["fire"]["commands"] == ["C"]
    fw = ep.scan_file(ast.parse("from docopt import docopt\nargs = docopt(__doc__)\n"))["frameworks"]
    assert fw["docopt"]["parsers"] == 1


def test_scan_skips_venvs_and_reports_unparsable(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "env2").mkdir()
    (repo / "env2" / "pyvenv.cfg").write_text("")
    (repo / "env2" / "x.py").write_text("if __name__ == '__main__': pass\n")
    (repo / "bad.py").write_text("def (:\n")
    rep = ep.inventory(repo)
    assert all(not m["file"].startswith("env2") for m in rep["main_blocks"])
    assert rep["unparsable_files"] == ["bad.py"]


def test_cli_json_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["entrypoints", "--repo", str(repo)]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["broken"] == 3 and data["summary"]["cli_frameworks"] == ["argparse"]
    assert main(["entrypoints", "--repo", str(repo), "--no-fail"]) == 0


def test_cli_ok_repo_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, '[project]\nname = "d"\n[project.scripts]\ndemo = "demo.cli:main"\n')
    assert main(["entrypoints", "--repo", str(repo), "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("## Entry points") and "### Declared" in md and "python -m demo" in md


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["entrypoints", "--repo", str(tmp_path / "missing")]) == 2
    (tmp_path / "pyproject.toml").write_text("[project\n")
    assert main(["entrypoints", "--repo", str(tmp_path)]) == 2


def test_no_packaging_files_is_fine(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "s.py").write_text("if __name__ == '__main__':\n    print(1)\n")
    assert main(["entrypoints", "--repo", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["main_blocks"] == 1


def test_package_dir_outside_repo_is_ignored(tmp_path: Path) -> None:
    # package-dir "../outside" made find_module return a file outside the repo; relative_to then crashed.
    (tmp_path / "outside" / "evil").mkdir(parents=True)
    (tmp_path / "outside" / "evil" / "__init__.py").write_text("def main(): pass\n")
    repo = make_repo(tmp_path, '[project.scripts]\nx = "evil:main"\n'
                               '[tool.setuptools]\npackage-dir = {"" = "../outside"}\n')
    rep = ep.inventory(repo, scan=False)
    assert [e["status"] for e in rep["declared"]] == ["missing-module"]


def test_non_table_pyproject_values_do_not_crash(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, '[project]\nname = "d"\nscripts = "nope"\nentry-points = 3\n')
    assert ep.inventory(repo, scan=False)["declared"] == []
