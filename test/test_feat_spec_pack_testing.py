"""Tests for the testing spec pack (mock -> unittest.mock, deprecated asserts, nose -> pytest)."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.core.config import load_config
from ariadne.features import spec_pack_testing as pack
from ariadne.pipeline import run


def _repo(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = root / "repo" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root / "repo"


def _plan(tmp_path: Path, spec_name: str, files: dict[str, str]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Offline dry-run plan; returns (planned text per edited file, sites)."""
    repo = _repo(tmp_path, files)
    cfg = load_config()
    cfg.setdefault("index", {})["cache_dir"] = str(tmp_path / "idx")
    cfg.setdefault("act", {})["batch_size"] = 100
    run_dir = tmp_path / "run"
    spec = pack.load_specs()[spec_name]
    run(repo, spec, cfg, run_dir, mode="offline", dry_run=True)
    plan = json.loads((run_dir / "plan.json").read_text())
    texts = {rel: (repo / rel).read_text().split("\n") for rel in files}
    edits = sorted((e for b in plan["batches"] for e in b["edits"]),
                   key=lambda e: (e["path"], -e["start_line"]))
    for e in edits:  # bottom-up so earlier line numbers stay valid
        lines = texts[e["path"]]
        assert "\n".join(lines[e["start_line"] - 1:e["end_line"]]) == e["old_text"]
        lines[e["start_line"] - 1:e["end_line"]] = e["new_text"].split("\n")
    out = {rel: "\n".join(lines) for rel, lines in texts.items() if rel in {e["path"] for e in edits}}
    return out, json.loads((run_dir / "sites.json").read_text())


def _rules(spec_id: str) -> list[tuple[re.Pattern[str], str]]:
    spec = pack.load_specs()[spec_id]
    return [(re.compile(r["match"], re.MULTILINE), r["replace"]) for r in spec.rules
            if r.get("scope") in ("line", "file")]


def _apply(spec_id: str, text: str) -> str:
    for rx, tpl in _rules(spec_id):
        text = rx.sub(tpl, text)
    return text


def test_feature_contract_and_specs_load() -> None:
    assert pack.FEATURE["name"] == "spec-pack-testing" and pack.FEATURE["commands"] == []
    paths = pack.spec_paths()
    assert [p.name for p in paths] == pack.SPECS and all(p.is_file() for p in paths)
    specs = pack.load_specs()
    assert set(specs) == {"mock-to-unittest-mock", "unittest-deprecated-asserts", "nose-to-pytest"}
    for path in paths:
        data = json.loads(path.read_text())
        assert path.stem == data["id"]
        assert len(data["source_api"]) == len(data["target_api"])
        assert data["queries"] and len(data["description"]) > 200
        for rule in data["rules"]:
            re.compile(rule.get("match") or rule["file_match"])


def test_register_adds_no_commands() -> None:
    import argparse

    sub = argparse.ArgumentParser().add_subparsers()
    pack.register(sub)
    assert sub.choices == {}


def test_features_cli_lists_pack(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["features"]) == 0
    out = json.loads(capsys.readouterr().out)
    mine = [f for f in out["features"] if f["module"] == "spec_pack_testing"]
    assert mine and mine[0]["commands"] == [] and "spec_pack_testing" not in out["errors"]


def test_mock_plan_rewrites_imports_only(tmp_path: Path) -> None:
    files = {
        "tests/test_a.py": ("import mock\nimport os\n\n\n@mock.patch('os.getcwd')\ndef test_cwd(getcwd):\n"
                            "    m = mock.MagicMock()\n    m(1)\n    m.assert_called_once_with(mock.ANY)\n"),
        "tests/test_b.py": ("from mock import patch, call\nimport mock as m2\n\n\ndef test_p():\n"
                            "    with patch('os.sep', '/'):\n        pass\n    assert call(1) == m2.call(1)\n"),
    }
    texts, sites = _plan(tmp_path, "mock-to-unittest-mock", files)
    assert texts["tests/test_a.py"].startswith("from unittest import mock\nimport os\n")
    assert "@mock.patch('os.getcwd')" in texts["tests/test_a.py"]
    assert texts["tests/test_b.py"].startswith("from unittest.mock import patch, call\nfrom unittest import mock as m2\n")
    assert all(s["status"] == "pending" for s in sites) and len(sites) >= 6
    for text in texts.values():
        ast.parse(text)


def test_mock_rules_leave_unrelated_imports() -> None:
    spec = pack.load_specs()["mock-to-unittest-mock"]
    imports = [re.compile(r["match"], re.M) for r in spec.rules if r["scope"] == "import"]
    for line in ("import mockito", "from mocker import x", "from unittest import mock", "import mock, os"):
        assert not any(rx.search(line) for rx in imports), line
    assert _apply("mock-to-unittest-mock", "x = mock.mock.patch") == "x = mock.patch"


def test_deprecated_asserts_plan_renames_calls(tmp_path: Path) -> None:
    src = ("import unittest\n\n\nclass T(unittest.TestCase):\n    def test_it(self):\n"
           "        self.assertEquals(1, 1)\n        self.assertNotEquals(1, 2)\n        self.assert_(True)\n"
           "        self.failUnless(True)\n        self.failIf(False)\n        self.assertRegexpMatches('abc', 'b')\n"
           "        with self.assertRaisesRegexp(ValueError, 'x'):\n            raise ValueError('x')\n"
           "        self.assertAlmostEquals(1.0, 1.0)\n        self.failUnlessEqual(2, 2)\n"
           "        self.assertItemsEqual([1, 2], [2, 1])\n        self.assert_called = 1\n\n"
           "    def assertEquals(self, a, b):\n        return super().assertEqual(a, b)\n")
    texts, sites = _plan(tmp_path, "unittest-deprecated-asserts", {"tests/test_old.py": src})
    new = texts["tests/test_old.py"]
    for modern in ("self.assertEqual(1, 1)", "self.assertNotEqual(1, 2)", "self.assertTrue(True)",
                   "self.assertFalse(False)", "self.assertRegex('abc'", "self.assertRaisesRegex(ValueError",
                   "self.assertAlmostEqual(1.0", "self.assertEqual(2, 2)", "self.assertCountEqual("):
        assert modern in new, modern
    assert "def assertEquals(self, a, b):" in new  # definitions keep their name
    assert "self.assert_called = 1" in new
    assert sites and sites[0]["path"] == "tests/test_old.py"
    ast.parse(new)


def test_deprecated_asserts_no_change_without_aliases(tmp_path: Path) -> None:
    src = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_it(self):\n        self.assertEqual(1, 1)\n"
    texts, _ = _plan(tmp_path, "unittest-deprecated-asserts", {"tests/test_new.py": src})
    assert texts == {}


def test_nose_plan_rewrites_and_drops_unused_import(tmp_path: Path) -> None:
    files = {
        "pkg/__init__.py": "",
        "pkg/calc.py": "def add(a, b):\n    return a + b\n",
        "tests/test_simple.py": ("from nose.tools import assert_equal, ok_\nfrom pkg.calc import add\n\n\n"
                                 "def test_add():\n    assert_equal(add(2, 2), 4)\n    ok_(add(0, 0) == 0, 'zero')\n"),
        "tests/test_misc.py": ("from nose.tools import assert_equal, assert_raises, raises\n"
                               "from nose.plugins.skip import SkipTest\nfrom pkg.calc import add\n\n\n"
                               "def test_add():\n    assert_equal(add(1, 2) == 3, True)\n"
                               "    assert_raises(TypeError, add, 1)\n\n\n@raises(TypeError)\ndef test_deco():\n"
                               "    add(1)\n\n\ndef test_skip():\n    raise SkipTest('later')\n"),
    }
    texts, sites = _plan(tmp_path, "nose-to-pytest", files)
    simple = texts["tests/test_simple.py"]
    assert "nose" not in simple
    assert "    assert add(2, 2) == 4\n    assert add(0, 0) == 0, 'zero'" in simple
    misc = texts["tests/test_misc.py"]
    assert "from unittest import SkipTest" in misc and "import pytest" in misc
    assert "    pytest.raises(TypeError, add, 1)" in misc
    assert "from nose.tools import assert_equal, assert_raises, raises" in misc  # still used
    assert "assert_equal(add(1, 2) == 3, True)" in misc  # precedence-unsafe: left for review
    skipped = {s["line"]: s["skip_reason"] for s in sites if s["path"] == "tests/test_misc.py" and s["status"] == "skipped"}
    assert 7 in skipped and 11 in skipped
    for text in texts.values():
        ast.parse(text)


@pytest.mark.parametrize(("before", "after"), [
    ("    assert_equal(a, b)", "    assert a == b"),
    ("    eq_(f(x, y), [1, 2], 'm')  # note", "    assert f(x, y) == [1, 2], 'm'  # note"),
    ("    nose.tools.assert_not_equal(a, b)", "    assert a != b"),
    ("    assert_is_not(a, None)", "    assert a is not None"),
    ("    assert_not_in(k, d)", "    assert k not in d"),
    ("    assert_greater_equal(n, 3)", "    assert n >= 3"),
    ("    assert_is_none(f())", "    assert f() is None"),
    ("    assert_true(a and b)", "    assert a and b"),
    ("    assert_false(flag)", "    assert not flag"),
    ("    assert_false(a or b)", "    assert not (a or b)"),
    ("    assert_is_instance(x, (int, float))", "    assert isinstance(x, (int, float))"),
    ("    assert_not_is_instance(x, str)", "    assert not isinstance(x, str)"),
    ("    with assert_raises(KeyError):", "    with pytest.raises(KeyError):"),
    ("    nose.tools.set_trace()", "    breakpoint()"),
    ("@attr('slow')", "@pytest.mark.slow"),
    ("    raise nose.SkipTest('x')", "    raise unittest.SkipTest('x')"),
])
def test_nose_line_rules(before: str, after: str) -> None:
    assert _apply("nose-to-pytest", before) == after


@pytest.mark.parametrize("line", [
    "    assert_equal(a or b, c)",          # boolean operator would change precedence
    "    assert_equal(x == 1, True)",        # chained comparison
    "    assert_equal(a, b, msg='m')",       # keyword argument
    "    assert_equal(a,",                   # multi-line call
    "    assert_in(a if c else b, d)",       # conditional expression
    "    with assert_raises(E) as cm:",      # cm.exception -> excinfo.value needs review
    "    self.assert_equal(a, b)",           # not nose
    "@attr(speed='slow')",
])
def test_nose_rules_leave_unsafe_lines(line: str) -> None:
    assert _apply("nose-to-pytest", line) == line


def test_plan_cli_offline_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path, {"tests/test_x.py": "import mock\n\n\ndef test_x():\n    assert mock.ANY == 1\n"})
    code = main(["plan", "--repo", str(repo), "--spec", str(pack.spec_paths()[0]), "--offline",
                 "--run-dir", str(tmp_path / "run"), "--set", f"index.cache_dir={json.dumps(str(tmp_path / 'idx'))}"])
    summary = json.loads(capsys.readouterr().out)
    assert code == 0 and summary["spec"] == "mock-to-unittest-mock" and summary["n_sites"] == 2
    plan = json.loads((tmp_path / "run" / "plan.json").read_text())
    assert [e["new_text"] for b in plan["batches"] for e in b["edits"]] == ["from unittest import mock"]
