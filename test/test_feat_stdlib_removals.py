"""Tests for the ``stdlib-removals`` feature (ariadne/features/stdlib_removals.py + _stdlib_removals_table.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import stdlib_removals as sr

CODE = '''import imp
import asyncio, inspect, unittest
from collections import Mapping
from distutils.util import strtobool
import datetime
try:
    import cgi
except ImportError:
    cgi = None


@asyncio.coroutine
def f():
    inspect.getargspec(f)
    datetime.datetime.utcnow()
    conf.readfp(fh)


class T(unittest.TestCase):
    def test(self):
        self.assertEquals(1, 1)
        other.failUnless(True)
'''


def names(src: str, heuristic: bool = True) -> dict[str, dict]:
    return {h["name"]: h for h in sr.scan_tree(ast.parse(src), heuristic)}


def make_repo(root: Path, text: str = CODE) -> Path:
    (root / "pkg").mkdir(parents=True, exist_ok=True)
    (root / "pkg" / "m.py").write_text(text)
    return root


def make_specs(root: Path) -> Path:
    d = root / "specs"
    d.mkdir()
    (d / "imp-to-importlib.json").write_text(json.dumps({"id": "imp-to-importlib", "source_api": ["imp.reload"]}))
    (d / "broken.json").write_text("{not json")
    return d


def test_scan_finds_modules_apis_and_methods() -> None:
    n = names(CODE)
    assert n["imp"]["kind"] == "module" and n["imp"]["removed_in"] == "3.12"
    assert n["collections.Mapping"]["removed_in"] == "3.10"
    assert n["distutils"]["kind"] == "module"
    assert n["asyncio.coroutine"]["removed_in"] == "3.11"
    assert n["inspect.getargspec"]["replacement"].startswith("inspect.signature")
    assert n["datetime.datetime.utcnow"]["removed_in"] is None
    assert n["unittest.TestCase.assertEquals"]["confidence"] == "high"
    assert n["unittest.TestCase.failUnless"]["confidence"] == "heuristic"
    assert n["configparser.RawConfigParser.readfp"]["confidence"] == "heuristic"


def test_guarded_import() -> None:
    n = names(CODE)
    assert n["cgi"]["guarded"] is True and n["imp"]["guarded"] is False
    src = "import sys\nif sys.version_info < (3, 12):\n    import imp\nelse:\n    import importlib\n"
    assert names(src)["imp"]["guarded"] is True


def test_no_heuristic_keeps_self_aliases() -> None:
    n = names(CODE, heuristic=False)
    assert "unittest.TestCase.assertEquals" in n
    assert "configparser.RawConfigParser.readfp" not in n and "unittest.TestCase.failUnless" not in n


def test_resolved_receivers_not_heuristic_matches() -> None:
    n = names("import warnings\nwarnings.warn('x')\nimport logging\nlogging.warn('y')\n")
    assert list(n) == ["logging.warn"]


def test_aliases_and_submodule_imports() -> None:
    n = names("import collections as c\nx = c.MutableMapping\nimport xml.etree.cElementTree as ET\n"
              "from tkinter import tix\nimport distutils.core\n")
    assert {"collections.MutableMapping", "xml.etree.cElementTree", "tkinter.tix", "distutils"} <= set(n)


def test_collections_abc_is_fine() -> None:
    assert names("from collections.abc import Mapping\nimport collections.abc\nx = collections.abc.Sequence\n") == {}


@pytest.mark.parametrize("target,status", [("3.9", "future"), ("3.10", "deprecated"), ("3.12", "removed")])
def test_status_for(target: str, status: str) -> None:
    from ariadne.features._pyversion_files import parse_version

    row = {"deprecated_in": "3.10", "removed_in": "3.12"}
    assert sr.status_for(row, parse_version(target)) == status


def test_covering_spec_real_specs_dir() -> None:
    index = sr.load_spec_index(None)
    assert sr.covering_spec("imp", index) == "specs/imp-to-importlib.json"
    assert sr.covering_spec("distutils", index) == "specs/distutils-removal.json"
    assert sr.covering_spec("unittest.TestCase.assertEquals", index) == "specs/unittest-deprecated-asserts.json"
    assert sr.covering_spec("telnetlib", index) is None


def test_custom_specs_dir_skips_broken(tmp_path: Path) -> None:
    index = sr.load_spec_index(make_specs(tmp_path))
    assert [i[0] for i in index] == ["imp-to-importlib"]


def test_cli_exit_1_when_removed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["stdlib-removals", "--repo", str(repo), "--target-python", "3.12"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["verdict"] == "fail" and rep["target_python"] == "3.12"
    assert rep["totals"]["removed"] >= 6
    by = {a["name"]: a for a in rep["apis"]}
    assert by["imp"]["spec"] == "specs/imp-to-importlib.json"
    assert by["cgi"]["guarded"] == 1 and by["cgi"]["status"] == "deprecated"
    assert rep["findings"][0]["status"] == "removed" and rep["findings"][0]["text"]


def test_cli_old_target_is_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, "import cgi\nimport asyncore\n")
    assert main(["stdlib-removals", "--repo", str(repo), "--target-python", "3.11"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["blocking"] == 0 and rep["totals"]["deprecated"] == 2


def test_cli_only_filter_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    # --only filters what is listed, not the verdict: the unguarded `import imp` (removed in 3.12)
    # still blocks (regression: hiding the removed findings used to turn the exit code to 0).
    assert main(["stdlib-removals", "--repo", str(repo), "--only", "deprecated", "--target-python", "3.12"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert {f["status"] for f in rep["findings"]} == {"deprecated"} and rep["blocking"] >= 1
    out = tmp_path / "r.md"
    assert main(["stdlib-removals", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 1
    text = out.read_text()
    assert "## Stdlib removals (target Python 3.13)" in text and "`imp`" in text


def test_cli_specs_dir_option(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r")
    main(["stdlib-removals", "--repo", str(repo), "--specs-dir", str(make_specs(tmp_path))])
    rep = json.loads(capsys.readouterr().out)
    assert rep["specs_suggested"] == ["specs/imp-to-importlib.json"]


def test_cli_clean_repo_and_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, "import json\n")
    assert main(["stdlib-removals", "--repo", str(repo), "--format", "md"]) == 0
    assert "No deprecated" in capsys.readouterr().out
    assert main(["stdlib-removals", "--repo", str(repo), "--target-python", "x"]) == 2
    assert main(["stdlib-removals", "--repo", str(repo), "--specs-dir", str(tmp_path / "nope")]) == 2


def test_config_override_target(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, "import asyncore\n")
    assert main(["stdlib-removals", "--repo", str(repo), "--set",
                 'features.stdlib-removals.target_python="3.11"']) == 0
    assert json.loads(capsys.readouterr().out)["target_python"] == "3.11"
