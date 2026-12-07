"""Tests for the dead-code feature (ariadne/features/dead_code.py + _dead_code_index.py)."""
from __future__ import annotations

import json
from pathlib import Path

from ariadne.cli import main
from ariadne.features import dead_code as dc
from ariadne.features._dead_code_index import module_name

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.Session"], "target_api": ["httpx.get", "httpx.Client"]}

UTIL = '''import os
import json
import re as regex
from typing import TYPE_CHECKING

try:
    import yaml
except ImportError:
    yaml = None

__all__ = ["exported"]


def used_helper():
    return json.dumps({})


def exported():
    return 1


def _private_orphan():
    return os.getcwd()


def public_orphan():
    return _private_orphan()


def recursive_only(n):
    return recursive_only(n - 1) if n else 0


def dynamic_target():
    return 2


def attr_named():
    return 3


class Orphan:
    pass


def main():
    return used_helper()
'''

APP = '''from flask import Flask
from . import util
from .util import exported
import requests

app = Flask(__name__)


@app.route("/")
def index():
    return util.used_helper()


def fetch(url):
    return requests.get(url)


def call_dynamic(obj):
    getattr(obj, "dynamic_target")()
    return obj.attr_named
'''

WRAP = '''import requests


def _get_json(url):
    return requests.get(url).json()


def _make_session():
    return requests.Session()
'''

TEST = '''import pytest
from pkg.app import fetch


@pytest.fixture
def client():
    return 1


def test_fetch(client):
    assert fetch


def helper_unused():
    return 0
'''


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "__init__.py").write_text("from .util import exported\n")
    (repo / "pkg" / "util.py").write_text(UTIL)
    (repo / "pkg" / "app.py").write_text(APP)
    (repo / "pkg" / "wrap.py").write_text(WRAP)
    (repo / "pkg" / "cli.py").write_text("def run():\n    pass\n\n\ndef unused_cli():\n    pass\n")
    (repo / "tests" / "test_app.py").write_text(TEST)
    (repo / "pyproject.toml").write_text('[project]\nname = "pkg"\n[project.scripts]\npkg = "pkg.cli:run"\n')
    return repo


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    return p


def _run(argv: list[str], capsys) -> tuple[int, str]:
    rc = main(argv)
    return rc, capsys.readouterr().out


def _by_name(report: dict) -> dict[str, dict]:
    return {f"{f['module']}:{f['name']}": f for f in report["findings"]}


def test_module_name():
    assert module_name("pkg/sub/mod.py") == "pkg.sub.mod"
    assert module_name("pkg/__init__.py") == "pkg"


def test_unused_definitions_and_confidence(tmp_path, capsys):
    rc, out = _run(["dead-code", "--repo", str(_repo(tmp_path))], capsys)
    assert rc == 0
    found = _by_name(json.loads(out))
    assert found["pkg.util:public_orphan"]["confidence"] == "medium"
    assert found["pkg.util:Orphan"]["kind"] == "class"
    assert found["pkg.util:recursive_only"]["confidence"] == "medium"   # self-recursion is not a use
    assert found["pkg.util:regex"]["confidence"] == "high"              # unused aliased import
    assert found["pkg.util:yaml"]["confidence"] == "medium"             # optional import inside try
    # used: own module, cross-module attr, from-import, __all__, main, decorator, pyproject script
    for used in ("used_helper", "exported", "_private_orphan", "main", "os", "json"):
        assert f"pkg.util:{used}" not in found
    for used in ("index", "fetch", "util", "requests"):
        assert f"pkg.app:{used}" not in found
    assert found["pkg.app:exported"]["confidence"] == "high"            # imported but never used there
    assert "pkg.cli:run" not in found and found["pkg.cli:unused_cli"]["confidence"] == "medium"


def test_weak_references_lower_confidence(tmp_path, capsys):
    _, out = _run(["dead-code", "--repo", str(_repo(tmp_path))], capsys)
    found = _by_name(json.loads(out))
    assert found["pkg.util:dynamic_target"]["confidence"] == "low"
    assert "string" in found["pkg.util:dynamic_target"]["reason"]
    assert found["pkg.util:attr_named"]["confidence"] == "low"
    assert found["pkg.util:TYPE_CHECKING"]["kind"] == "import"


def test_test_files_skipped_unless_included(tmp_path, capsys):
    repo = _repo(tmp_path)
    _, out = _run(["dead-code", "--repo", str(repo)], capsys)
    assert not any(f["path"].startswith("tests/") for f in json.loads(out)["findings"])
    _, out = _run(["dead-code", "--repo", str(repo), "--include-tests"], capsys)
    found = _by_name(json.loads(out))
    assert "tests.test_app:helper_unused" in found
    assert "tests.test_app:client" not in found and "tests.test_app:test_fetch" not in found


def test_declared_entry_points(tmp_path):
    repo = _repo(tmp_path)
    (repo / "setup.py").write_text("setup(entry_points={'console_scripts': ['x = pkg.cli:unused_cli']})\n")
    assert dc.declared_entry_points(repo) == {("pkg.cli", "run"), ("pkg.cli", "unused_cli")}


def test_wrappers_with_spec(tmp_path, capsys):
    repo = _repo(tmp_path)
    rc, out = _run(["dead-code", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--only-wrappers"], capsys)
    rep = json.loads(out)
    names = {w["name"]: w for w in rep["wrappers"]}
    assert set(names) == {"_get_json", "_make_session"}
    assert names["_make_session"]["apis"] == ["requests.Session"]
    assert names["_get_json"]["wrap_share"] == 0.5          # requests.get(...) and .json()
    assert all(f["wrapper"] for f in rep["findings"])
    assert rc == 0


def test_wrappers_from_run_sites(tmp_path, capsys):
    repo = _repo(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps([{"id": "s1", "path": "pkg/util.py", "line": 27, "snippet": "x"}]))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    _, out = _run(["dead-code", "--run", str(run), "--only-wrappers"], capsys)
    names = {w["name"]: w for w in json.loads(out)["wrappers"]}
    assert names["public_orphan"]["site_lines"] == [27]
    assert names["public_orphan"]["apis"] == []


def test_text_format_min_confidence_and_fail(tmp_path, capsys):
    repo = _repo(tmp_path)
    rc, out = _run(["dead-code", "--repo", str(repo), "--format", "text", "--min-confidence", "high", "--fail"],
                   capsys)
    assert rc == 1
    assert out.startswith("dead-code: ")
    body = out.splitlines()[1:]
    assert any(ln.startswith("pkg/util.py:3  high") for ln in body)
    assert all("  high " in ln for ln in body)


def test_clean_repo_and_bad_input(tmp_path, capsys):
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "m.py").write_text("import os\n\n\ndef main():\n    return os.sep\n")
    rc, out = _run(["dead-code", "--repo", str(clean), "--fail"], capsys)
    assert rc == 0 and json.loads(out)["counts"]["findings"] == 0
    assert main(["dead-code", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["dead-code", "--repo", str(clean), "--only-wrappers"]) == 2
    (clean / "pyproject.toml").write_text("not = [toml")
    assert main(["dead-code", "--repo", str(clean)]) == 2


def test_declared_entry_points_tolerates_empty_and_odd_tables(tmp_path):
    # "pkg.cli:" (no object) raised IndexError; a non-table entry-points value raised AttributeError.
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nentry-points = "x"\n[project.scripts]\nbad = "pkg.cli:"\ngood = "pkg.cli:main"\n')
    assert dc.declared_entry_points(tmp_path) == {("pkg.cli", "main")}
