"""Tests for the ``mock-targets`` feature (ariadne/features/mock_targets.py)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ariadne.cli import main
from ariadne.features import _test_inventory_common as tc
from ariadne.features import mock_targets as mt

API = """
import requests
import json as js
from requests import Session
from .util import helper
from os.path import *

logger = object()

class Client:
    timeout = 3

    def fetch(self):
        return requests.get("x")

class Sub(Client):
    pass

def top():
    pass

try:
    import ujson
except ImportError:
    ujson = None
"""

TESTS = """
import unittest
from unittest import mock
from unittest.mock import patch
import pytest
from pkg import api
from pkg.api import Client

MOD = "pkg.api"

@patch("pkg.api.requests")
def test_module_import(m):
    pass

@mock.patch("pkg.api.Session")
def test_from_import(m):
    pass

def test_ctx():
    with patch("pkg.api.missing_name"):
        pass
    with patch(f"{MOD}.top"):
        pass
    with patch(MOD + ".Client.fetch"):
        pass
    with patch("pkg.api.Client.nope"):
        pass
    with patch("pkg.api.Sub.inherited"):
        pass
    with patch("pkg.nomod.thing"):
        pass
    with patch("requests.get"):
        pass
    with patch("os.getcwd"):
        pass
    with patch.dict("os.environ", {"A": "1"}):
        pass
    with patch(compute()):
        pass
    with patch.multiple("pkg.api", top=mock.DEFAULT, logger=mock.DEFAULT):
        pass

def test_object(mocker, monkeypatch):
    mocker.patch("pkg.api.ujson")
    mocker.patch.object(api, "top")
    mock.patch.object(Client, "timeout")
    monkeypatch.setattr("pkg.api.js", None)
    monkeypatch.setattr(api, "nothing_here", 1)
    monkeypatch.delattr("pkg.util.helper")

class TestCase(unittest.TestCase):
    def setUp(self):
        p = patch("pkg.api.requests.get")
        self.m = p.start()
        self.addCleanup(p.stop)
"""


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "api.py").write_text(API)
    (repo / "pkg" / "util.py").write_text("def helper():\n    pass\n")
    (repo / "pkg" / "direct.py").write_text("from requests import get\n")
    (repo / "tests" / "test_m.py").write_text(TESTS)
    return repo


SPEC = SimpleNamespace(id="requests-to-httpx", source_api=["requests.get", "requests.Session", "requests.post"],
                       target_api=["httpx.get", "httpx.Client", "httpx.post"])


def analyse(repo: Path, spec=None) -> dict:
    return mt.analyse(tc.discover(repo), dict(mt.DEFAULTS), spec)


def rows(rep: dict, target: str) -> list[dict]:
    return [r for r in rep["patches"] if r["target"] == target]


def one(rep: dict, target: str) -> dict:
    found = rows(rep, target)
    assert found, f"{target} not collected: {[r['target'] for r in rep['patches']]}"
    return found[0]


def test_module_name_and_index(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert mt.module_name(repo, repo / "pkg" / "api.py") == "pkg.api"
    assert mt.module_name(repo, repo / "pkg" / "__init__.py") == "pkg"
    assert mt.module_name(repo, repo / "tests" / "test_m.py") == "test_m"
    idx = mt.ModuleIndex(repo)
    info = idx.get("pkg.api")
    assert info.imports["requests"] == ("requests", "import") and info.imports["Session"] == ("requests.Session", "from")
    assert info.imports["helper"] == ("pkg.util.helper", "from") and info.star
    assert info.defs["ujson"] == "assign" and info.imports["ujson"] == ("ujson", "import")


def test_resolution_statuses(tmp_path: Path) -> None:
    rep = analyse(make_repo(tmp_path))
    assert one(rep, "pkg.api.requests")["status"] == "ok"
    assert one(rep, "pkg.api.requests")["effective"] == "requests"
    assert one(rep, "pkg.api.top")["status"] == "ok"  # f-string with module constant
    assert one(rep, "pkg.api.Client.fetch")["status"] == "ok"  # MOD + "..."
    assert one(rep, "pkg.api.Client.nope")["status"] == "missing_attribute"
    assert one(rep, "pkg.api.Sub.inherited")["status"] == "unverified"
    assert one(rep, "pkg.nomod.thing")["status"] == "missing_module"
    assert one(rep, "requests.get")["status"] == "external"
    assert one(rep, "os.getcwd")["status"] == "stdlib" and one(rep, "os.environ")["api"] == "patch.dict"


def test_star_import_makes_unknown_names_unverified(tmp_path: Path) -> None:
    rep = analyse(make_repo(tmp_path))
    assert one(rep, "pkg.api.missing_name")["status"] == "unverified"
    repo = make_repo(tmp_path / "nostar")
    (repo / "pkg" / "api.py").write_text(API.replace("from os.path import *\n", ""))
    assert one(analyse(repo), "pkg.api.missing_name")["status"] == "missing_attribute"


def test_dynamic_and_multiple(tmp_path: Path) -> None:
    rep = analyse(make_repo(tmp_path))
    dyn = [r for r in rep["patches"] if r["status"] == "dynamic"]
    assert len(dyn) == 1 and dyn[0]["target"] is None
    multi = [r for r in rep["patches"] if r["api"] == "patch.multiple"]
    assert {r["target"] for r in multi} == {"pkg.api.top", "pkg.api.logger"}


def test_patch_object_and_monkeypatch_and_mocker(tmp_path: Path) -> None:
    rep = analyse(make_repo(tmp_path))
    assert one(rep, "pkg.api.ujson")["api"] == "mocker.patch"
    obj = [r for r in rep["patches"] if r["api"] == "mocker.patch.object"][0]
    assert obj["target"] == "pkg.api.top" and obj["status"] == "ok"
    assert one(rep, "pkg.api.Client.timeout")["status"] == "ok"
    assert one(rep, "pkg.api.js")["api"] == "monkeypatch.setattr"
    assert one(rep, "pkg.api.js")["via_import"]["imports"] == "json"
    assert one(rep, "pkg.api.nothing_here")["status"] == "unverified"  # star import in api
    assert one(rep, "pkg.util.helper")["api"] == "monkeypatch.delattr"


def test_binds_elsewhere_for_external_target(tmp_path: Path) -> None:
    rep = analyse(make_repo(tmp_path))
    assert one(rep, "requests.get")["binds_elsewhere"] == ["pkg.direct"]


def test_totals_and_unique_targets(tmp_path: Path) -> None:
    rep = analyse(make_repo(tmp_path))
    t = rep["totals"]
    assert t["patches"] == len(rep["patches"])
    assert t["problems"] == t["by_status"]["missing_attribute"] + t["by_status"]["missing_module"] == 2
    top = next(u for u in rep["targets"] if u["target"] == "pkg.api.top")
    assert top["uses"] == 3 and top["files"] == ["tests/test_m.py"]


def test_spec_rewrite_helpers() -> None:
    pairs, roots = mt.spec_map(SPEC.source_api, SPEC.target_api)
    assert roots == {"requests": "httpx"}
    assert mt.rewrite("requests.get", pairs, roots) == ("requests.get", "httpx.get")
    assert mt.rewrite("requests.Session.get", pairs, roots) == ("requests.Session", "httpx.Client.get")
    assert mt.rewrite("requests", pairs, roots) == ("requests.Session", "httpx")
    assert mt.rewrite("os.getcwd", pairs, roots) == (None, None)


def test_spec_breaking_targets(tmp_path: Path) -> None:
    rep = analyse(make_repo(tmp_path), SPEC)
    mod = one(rep, "pkg.api.requests")["spec"]
    assert mod["breaks"] and mod["suggestion"] == "pkg.api.httpx"
    inner = one(rep, "pkg.api.requests.get")["spec"]
    assert inner["breaks"] and inner["suggestion"] == "pkg.api.httpx.get"
    direct = one(rep, "requests.get")["spec"]
    assert direct["breaks"] and direct["suggestion"] == "httpx.get"
    sess = one(rep, "pkg.api.Session")["spec"]
    assert sess["breaks"] and sess["suggestion"] == "pkg.api.Client"
    assert "spec" not in one(rep, "os.getcwd")
    assert rep["totals"]["spec_breaks"] == 4 and rep["spec"] == "requests-to-httpx"


def test_spec_from_import_keeping_name_is_review_only(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "tests" / "test_n.py").write_text('from unittest.mock import patch\n@patch("pkg.direct.get")\n'
                                              'def test_x(m):\n    pass\n')
    sc = one(analyse(repo, SPEC), "pkg.direct.get")["spec"]
    assert sc["breaks"] is False and sc["suggestion"] == "pkg.direct.get"


def test_render_md(tmp_path: Path) -> None:
    md = mt.render_md(analyse(make_repo(tmp_path), SPEC))
    assert md.startswith("## Mock targets") and "breaks -> `pkg.api.httpx`" in md and "### Needs attention" in md


def test_cli_with_real_spec_file_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"id": "requests-to-httpx", "title": "t", "description": "d",
                                "source_api": SPEC.source_api, "target_api": SPEC.target_api}))
    assert main(["mock-targets", "--repo", str(repo), "--spec", str(spec)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["totals"]["spec_breaks"] == 4
    assert main(["mock-targets", "--repo", str(repo), "--spec", str(spec), "--strict"]) == 1


def test_cli_strict_clean_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "clean"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "m.py").write_text("def f():\n    pass\n")
    (repo / "tests" / "test_c.py").write_text('from unittest import mock\n@mock.patch("pkg.m.f")\ndef test_c(m):\n'
                                              '    pass\n')
    assert main(["mock-targets", "--repo", str(repo), "--strict", "--format", "md"]) == 0
    assert "| `pkg.m.f` | ok | 1 |" in capsys.readouterr().out


def test_cli_bad_spec_and_repo(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["mock-targets", "--repo", str(repo), "--spec", str(tmp_path / "missing.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert main(["mock-targets", "--repo", str(repo), "--spec", str(bad)]) == 2
    assert main(["mock-targets", "--repo", str(tmp_path / "nope")]) == 2


def test_target_redacted(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    (repo / "tests" / "test_sec.py").write_text(f'from unittest.mock import patch\n@patch("x.{secret}")\n'
                                                'def test_s(m):\n    pass\n')
    assert secret not in json.dumps(analyse(repo))


def test_help_works(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["mock-targets", "--help"])
    assert e.value.code == 0 and "--spec" in capsys.readouterr().out
