"""Tests for the ``naming`` feature (ariadne/features/naming_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import naming_audit as na
from ariadne.features._docstring_audit_files import collect

CODE = '''\
import unittest
import ast
from collections import namedtuple

maxRetries = 3
default_timeout = 30
VERSION = "1.0"
counter = 0
counter += 1
Point = namedtuple("Point", "x y")
l = []


class my_client:
    def getData(self, userId, l=None):
        resultValue = userId
        Row = namedtuple("Row", "a")
        for O in range(3):
            pass
        return resultValue, Row


class Good(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def testSomething(self):
        pass


class Visitor(ast.NodeVisitor):
    def visit_Name(self, node):
        pass


class Base:
    def doThing(self):
        pass


class Child(Base):
    def doThing(self):
        pass


def snake_ok(arg_one, *args, **kwargs):
    global maxRetries
    maxRetries = 4
    return arg_one
'''


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    (repo / "mod.py").write_text(CODE)
    return repo


def audit(repo: Path, **over) -> dict:
    opts = {**na.DEFAULTS, "max_items": 500, **over}
    return na.audit(collect(repo), opts)


def by(rep: dict, rule: str) -> set[str]:
    return {f["name"] for f in rep["findings"] if f["rule"] == rule}


def test_name_converters() -> None:
    assert na.to_snake("getHTTPResponse") == "get_http_response"
    assert na.to_snake("_privateThing") == "_private_thing"
    assert na.to_capwords("my_client") == "MyClient"
    assert na.to_upper("defaultTimeout") == "DEFAULT_TIMEOUT"


def test_class_and_function_rules(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    assert by(rep, "class-name") == {"my_client"}
    assert "getData" in by(rep, "function-name")
    sugg = {f["name"]: f["suggestion"] for f in rep["findings"]}
    assert sugg["my_client"] == "MyClient" and sugg["getData"] == "get_data"


def test_argument_and_variable_rules(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    assert by(rep, "argument-name") == {"userId"}
    assert by(rep, "variable-name") == {"resultValue"}          # Row is a namedtuple factory


def test_module_level_rules(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    assert by(rep, "module-variable") == {"maxRetries"}
    # default_timeout is a once-bound literal; counter is rebound; VERSION already upper; Point is a factory
    assert by(rep, "constant-name") == {"default_timeout"}


def test_ambiguous_names(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    amb = [f for f in rep["findings"] if f["rule"] == "ambiguous-name"]
    assert {(f["name"], f["kind"]) for f in amb} == {("l", "variable"), ("l", "argument"), ("O", "variable")}
    assert {f["suggestion"] for f in amb} == {"line", "obj"}


def test_external_overrides_skipped(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    names = {f["name"] for f in rep["findings"]}
    assert not {"setUp", "tearDown", "visit_Name"} & names
    assert "testSomething" in names                     # not a known hook: still reported
    assert rep["counts"]["overrides_skipped"] >= 4


def test_local_override_reported_once(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    hits = [f for f in rep["findings"] if f["name"] == "doThing"]
    assert len(hits) == 1 and hits[0]["line"] == CODE.splitlines().index("    def doThing(self):") + 1


def test_override_names_config(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path), override_names=["test[A-Z]*"])
    assert "testSomething" not in {f["name"] for f in rep["findings"]}


def test_ignore_and_allowed(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path), ignore=["constant-name", "ambiguous-name"], allowed_names=["get*"])
    rules = {f["rule"] for f in rep["findings"]}
    assert "constant-name" not in rules and "ambiguous-name" not in rules
    assert "getData" not in {f["name"] for f in rep["findings"]}
    assert "constant-name" not in rep["counts"]["by_rule"]


def test_transitive_external_base(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "t.py").write_text("import unittest\nclass B(unittest.TestCase):\n    pass\n"
                               "class C(B):\n    def setUp(self):\n        pass\n")
    assert audit(repo)["findings"] == []


def test_cli_json_and_exit(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    code = main(["naming", "--repo", str(repo)])
    data = json.loads(capsys.readouterr().out)
    assert code == 1 and data["counts"]["violations"] == len(data["findings"]) > 0
    assert set(data["counts"]["by_rule"]) == set(na.RULES)
    code = main(["naming", "--repo", str(repo), "--max-violations", "1000"])
    capsys.readouterr()
    assert code == 0


def test_cli_ignore_and_md(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    main(["naming", "--repo", str(repo), "--ignore", "class-name", "--format", "md"])
    out = capsys.readouterr().out
    assert out.startswith("## Naming audit") and "my_client" not in out and "| function-name |" in out


def test_cli_text(tmp_path: Path, capsys) -> None:
    main(["naming", "--repo", str(make_repo(tmp_path)), "--format", "text"])
    out = capsys.readouterr().out
    assert "mod.py:" in out and "violation(s):" in out


def test_cli_clean_repo_ok(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "clean"
    repo.mkdir()
    (repo / "a.py").write_text("LIMIT = 3\n\n\nclass Thing:\n    def run(self, n_items):\n        total = n_items\n"
                               "        return total\n")
    assert main(["naming", "--repo", str(repo)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]


def test_cli_bad_rule_and_bad_max(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["naming", "--repo", str(repo), "--ignore", "nope"]) == 2
    assert main(["naming", "--repo", str(repo), "--max-violations", "-1"]) == 2


def test_cli_out(tmp_path: Path, capsys) -> None:
    out = tmp_path / "n.json"
    main(["naming", "--repo", str(make_repo(tmp_path)), "--out", str(out)])
    assert json.loads(out.read_text())["counts"]["violations"] > 0
    assert "violations" in json.loads(capsys.readouterr().out)


def test_help_renders(capsys) -> None:
    with pytest.raises(SystemExit) as e:
        main(["naming", "--help"])
    assert e.value.code == 0 and "ambiguous-name" in capsys.readouterr().out
