"""Tests for the ``assert-audit`` feature (ariadne/features/assert_audit.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _test_inventory_common as tc
from ariadne.features import assert_audit as aa

CONFTEST = """
import pytest

def check_shape(x):
    assert len(x) == 2

@pytest.fixture
def ready():
    assert True
    return 1
"""

TESTS = """
import unittest
from unittest import mock
import numpy as np
import pytest

def _verify(x):
    _deep(x)

def _deep(x):
    assert x

def test_plain():
    assert 1 + 1 == 2
    assert "a" in "abc"

def test_none():
    x = 1

def test_raises():
    with pytest.raises(ValueError):
        int("x")
    pytest.warns(UserWarning, lambda: None)

def test_mock():
    m = mock.Mock()
    m()
    m.assert_called_once_with()
    m.assert_not_called

def test_mock_typo():
    m = mock.Mock()
    assert m.called_once_with(1)

def test_library():
    np.testing.assert_allclose([1], [1])
    pytest.fail("never")

def test_indirect_helper():
    _verify(1)

def test_conftest_helper():
    check_shape((1, 2))

def test_trivial():
    assert True
    assert (1 == 2, "message")
    x = 3
    assert x == x
    assert 1 == 1
    assert "non-empty"
    assert not False

class TestUT(unittest.TestCase):
    def _assert_rejected(self, v):
        self.assertFalse(v)

    def test_ut(self):
        self.assertEqual(1, 1)
        self.assertTrue(True)
        self.assertEqual(self.x(), self.x())
        with self.assertRaises(KeyError):
            {}["k"]
        self._assert_rejected(False)

    def test_empty(self):
        pass
"""


def make_repo(root: Path, tests: str = TESTS) -> Path:
    repo = root / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "conftest.py").write_text(CONFTEST)
    (repo / "tests" / "test_a.py").write_text(tests)
    return repo


def run(repo: Path) -> dict:
    return aa.audit(tc.discover(repo), dict(aa.DEFAULTS))


def t(rep: dict, name: str) -> dict:
    return next(x for x in rep["tests"] if x["name"] == name)


def stmt(code: str) -> ast.AST:
    return ast.parse(code).body[0]


@pytest.mark.parametrize("code,trivial", [
    ("assert True", True), ("assert 1", True), ("assert 'x'", True), ("assert (a, 'msg')", True),
    ("assert x == x", True), ("assert x is x", True), ("assert 1 == 1", True), ("assert not False", True),
    ("assert m.called_once_with(1)", True), ("assert False", False), ("assert x == y", False),
    ("assert f() == f()", False), ("assert 1 == 2", False), ("assert ()", False), ("assert x", False),
])
def test_trivial_reason_assert(code: str, trivial: bool) -> None:
    assert (aa.trivial_reason(stmt(code)) is not None) is trivial


def test_trivial_reason_unittest_calls() -> None:
    call = lambda c: stmt(c).value  # noqa: E731
    assert aa.trivial_reason(call("self.assertTrue(True)"))
    assert aa.trivial_reason(call("self.assertFalse(0)"))
    assert aa.trivial_reason(call("self.assertEqual(a.b, a.b)"))
    assert aa.trivial_reason(call("self.assertEqual(a, b)")) is None
    assert aa.trivial_reason(call("self.assertEqual(f(), f())")) is None
    assert aa.trivial_reason(call("other.assertTrue(True)")) is None


def test_classify_call() -> None:
    call = lambda c: stmt(c).value  # noqa: E731
    p = ("assert_", "check_")
    assert aa.classify_call(call("pytest.raises(E)"), p) == "raises"
    assert aa.classify_call(call("self.assertIn(a, b)"), p) == "unittest"
    assert aa.classify_call(call("self.fail('x')"), p) == "unittest"
    assert aa.classify_call(call("m.assert_called_once()"), p) == "mock"
    assert aa.classify_call(call("np.testing.assert_allclose(a, b)"), p) == "library"
    assert aa.classify_call(call("pytest.fail('x')"), p) == "library"
    assert aa.classify_call(call("check_it(x)"), p) == "indirect"
    assert aa.classify_call(call("print(x)"), p) is None


def test_per_test_counts_by_kind(tmp_path: Path) -> None:
    rep = run(make_repo(tmp_path))
    assert t(rep, "test_plain")["by_kind"] == {"assert": 2}
    assert t(rep, "test_raises")["by_kind"] == {"raises": 2}
    assert t(rep, "test_mock")["by_kind"] == {"mock": 1}
    assert t(rep, "test_library")["by_kind"] == {"library": 2}
    ut = t(rep, "TestUT::test_ut")["by_kind"]
    assert ut == {"unittest": 4, "indirect": 1}


def test_indirect_helpers_transitive_and_conftest(tmp_path: Path) -> None:
    rep = run(make_repo(tmp_path))
    assert t(rep, "test_indirect_helper")["by_kind"] == {"indirect": 1}
    assert t(rep, "test_conftest_helper")["by_kind"] == {"indirect": 1}


def test_empty_tests(tmp_path: Path) -> None:
    rep = run(make_repo(tmp_path))
    assert {e["name"] for e in rep["empty_tests"]} == {"test_none", "TestUT::test_empty"}


def test_trivial_findings(tmp_path: Path) -> None:
    rep = run(make_repo(tmp_path))
    by_test: dict[str, int] = {}
    for x in rep["trivial"]:
        by_test[x["test"]] = by_test.get(x["test"], 0) + 1
    assert by_test["test_trivial"] == 6
    assert by_test["TestUT::test_ut"] == 2
    assert by_test["test_mock_typo"] == 1
    assert any("never called" in x["why"] for x in rep["trivial"] if x["test"] == "test_mock")


def test_helpers_and_fixtures_with_asserts(tmp_path: Path) -> None:
    rep = run(make_repo(tmp_path))
    helpers = {(h["file"], h["name"]): h for h in rep["helpers"]}
    assert helpers[("tests/conftest.py", "check_shape")]["kind"] == "helper"
    assert helpers[("tests/conftest.py", "ready")]["kind"] == "fixture"
    assert helpers[("tests/test_a.py", "TestUT::_assert_rejected")]["asserts"] == 1
    assert ("tests/test_a.py", "_verify") not in helpers  # only indirect


def test_density_and_files(tmp_path: Path) -> None:
    rep = run(make_repo(tmp_path))
    tot = rep["totals"]
    assert tot["tests"] == 11
    assert tot["density"] == round(tot["assertions"] / 11, 2)
    f = rep["files"][0]
    assert f["file"] == "tests/test_a.py" and f["empty_tests"] == 2 and f["tests"] == 11


def test_render_md(tmp_path: Path) -> None:
    md = aa.render_md(run(make_repo(tmp_path)), 5.0)
    assert md.startswith("## Assert audit") and "(below)" in md and "### Tests without assertions" in md
    assert "### Trivial assertions" in md and "### Assertions outside tests" in md


def test_cli_json_and_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["assert-audit", "--repo", str(repo)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gate"]["passed"] and out["gate"]["min_density"] is None
    assert main(["assert-audit", "--repo", str(repo), "--min-density", "50"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert not out["gate"]["passed"] and out["gate"]["files_below"] == ["tests/test_a.py"]
    assert main(["assert-audit", "--repo", str(repo), "--min-density", "0.5"]) == 0


def test_cli_fail_on_empty_and_trivial(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["assert-audit", "--repo", str(repo), "--fail-on-empty"]) == 1
    assert main(["assert-audit", "--repo", str(repo), "--fail-on-trivial"]) == 1
    clean = make_repo(tmp_path / "c", "def test_ok():\n    assert 1 + 1 == 2\n")
    assert main(["assert-audit", "--repo", str(clean), "--fail-on-empty", "--fail-on-trivial",
                 "--min-density", "1"]) == 0


def test_cli_config_min_density_and_bad_value(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["assert-audit", "--repo", str(repo), "--set", "features.assert-audit.min_density=99"]) == 1
    assert main(["assert-audit", "--repo", str(repo), "--min-density", "-1"]) == 2


def test_cli_out_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    out = tmp_path / "a.md"
    assert main(["assert-audit", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    assert out.read_text().startswith("## Assert audit")
    assert json.loads(capsys.readouterr().out)["totals"]["tests"] == 11


def test_no_tests_density_none(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, "def helper():\n    pass\n")
    assert main(["assert-audit", "--repo", str(repo), "--min-density", "1"]) == 1
    assert json.loads(capsys.readouterr().out)["totals"]["density"] is None


def test_help_works(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["assert-audit", "--help"])
    assert e.value.code == 0 and "--min-density" in capsys.readouterr().out
