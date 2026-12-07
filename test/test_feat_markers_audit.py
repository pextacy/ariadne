"""Tests for the ``markers`` feature (ariadne/features/markers_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _test_inventory_common as tc
from ariadne.features import markers_audit as ma

PYPROJECT = '''
[tool.pytest.ini_options]
addopts = ["-ra", "--strict-markers"]
markers = [
    "slow: marks tests as slow",
    "integration(name): needs a service",
    "network",
]
'''

CONFTEST = '''
import pytest

def pytest_configure(config):
    config.addinivalue_line("markers", "smoke: quick checks")
    config.addinivalue_line("markers", "slow: registered twice")
    config.addinivalue_line("filterwarnings", "ignore::DeprecationWarning")
'''

TEST_A = '''
import pytest
from pytest import mark

pytestmark = [pytest.mark.integration, pytest.mark.slwo]

@pytest.mark.slow
@pytest.mark.parametrise("x", [1])
def test_a(x):
    pass

@mark.smoke
@pytest.mark.skip(reason="later")
def test_b():
    pass

@pytest.mark.parametrize("v", [pytest.param(1, marks=pytest.mark.xfail), pytest.param(2, marks=[pytest.mark.gpu])])
def test_c(v, request):
    request.node.add_marker(pytest.mark.flaky)

@pytest.mark.asyncio
async def test_d():
    pass

class TestK:
    pytestmark = pytest.mark.slow
    def test_k(self):
        pass
'''


def _repo(tmp_path: Path, pyproject: str = PYPROJECT, conftest: str = CONFTEST, test: str = TEST_A) -> Path:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    if pyproject:
        (repo / "pyproject.toml").write_text(pyproject)
    if conftest:
        (repo / "tests" / "conftest.py").write_text(conftest)
    (repo / "tests" / "test_a.py").write_text(test)
    return repo


@pytest.fixture
def rep(tmp_path: Path) -> dict:
    return ma.audit(tc.discover(_repo(tmp_path)), dict(ma.DEFAULTS))


def test_feature_registered():
    assert ma.FEATURE["commands"] == ["markers"] and ma.FEATURE["name"] == "markers"


def test_marker_names():
    assert ma.marker_names("slow: x\n  integration(name): y\n\nnetwork\n") == ["slow", "integration", "network"]


def test_registrations_with_sources(rep):
    regs = {r["name"]: r["sources"] for r in rep["registered"]}
    assert set(regs) == {"slow", "integration", "network", "smoke"}
    assert regs["smoke"] == ["tests/conftest.py:5"]
    assert regs["slow"][0] == "pyproject.toml [tool.pytest.ini_options]"
    assert rep["duplicates"] == [{"name": "slow", "sources": regs["slow"]}] and len(regs["slow"]) == 2


def test_used_markers_and_status(rep):
    used = {u["name"]: u for u in rep["used"]}
    assert used["slow"]["count"] == 2 and used["slow"]["status"] == "registered"
    assert used["smoke"]["status"] == "registered"  # via `from pytest import mark`
    assert used["skip"]["status"] == "builtin" and used["xfail"]["status"] == "builtin"
    assert used["asyncio"]["status"] == "plugin" and used["flaky"]["status"] == "plugin"
    assert used["gpu"]["status"] == "unknown"
    assert used["parametrize"]["count"] == 1


def test_unknown_with_typo_suggestions(rep):
    unknown = {u["name"]: u for u in rep["unknown"]}
    assert set(unknown) == {"slwo", "parametrise", "gpu"}
    assert unknown["slwo"]["suggestions"][0] == "slow" and unknown["slwo"]["likely_typo"] is True
    assert unknown["parametrise"]["suggestions"][0] == "parametrize"
    assert unknown["gpu"]["likely_typo"] is False and unknown["gpu"]["suggestions"] == []
    assert unknown["slwo"]["locations"] == ["tests/test_a.py:5"]


def test_unused_registered(rep):
    assert [u["name"] for u in rep["unused"]] == ["network"]


def test_strict_status(rep):
    s = rep["strict_markers"]
    assert s["enabled"] is True and s["via"] == ["addopts"] and s["config_file"] == "pyproject.toml"
    assert s["ready"] is False and set(s["blocking"]) == {"slwo", "parametrise", "gpu"}


def test_totals(rep):
    t = rep["totals"]
    assert t["unknown"] == 3 and t["likely_typos"] == 2 and t["registered"] == 4 and t["unused_registered"] == 1


@pytest.mark.parametrize("fname,content", [
    ("pytest.ini", "[pytest]\nmarkers =\n    slow: s\n    gpu\naddopts = --strict-markers\n"),
    ("setup.cfg", "[tool:pytest]\nmarkers =\n    slow: s\n    gpu\naddopts = --strict-markers\n"),
    ("tox.ini", "[pytest]\nmarkers =\n    slow: s\n    gpu\naddopts = -q --strict-markers\n"),
])
def test_ini_sources(tmp_path, fname, content):
    repo = _repo(tmp_path, pyproject="", conftest="", test="import pytest\n@pytest.mark.gpu\n"
                 "@pytest.mark.slow\ndef test_x():\n    pass\n")
    (repo / fname).write_text(content)
    rep = ma.audit(tc.discover(repo), dict(ma.DEFAULTS))
    assert {r["name"] for r in rep["registered"]} == {"slow", "gpu"}
    assert rep["unknown"] == [] and rep["strict_markers"]["config_file"] == fname
    assert rep["strict_markers"]["enabled"] is True and rep["strict_markers"]["ready"] is True


def test_strict_markers_ini_option_and_off(tmp_path):
    repo = _repo(tmp_path, pyproject="[tool.pytest.ini_options]\nstrict_markers = true\n", conftest="")
    assert ma.strict_status(repo) == {"config_file": "pyproject.toml", "enabled": True, "via": ["strict_markers"]}
    repo2 = _repo(tmp_path / "b", pyproject="", conftest="")
    assert ma.strict_status(repo2) == {"config_file": None, "enabled": False, "via": []}


def test_pytest_ini_beats_pyproject(tmp_path):
    repo = _repo(tmp_path)
    (repo / "pytest.ini").write_text("[pytest]\naddopts = -q\n")
    assert ma.config_file(repo) == "pytest.ini"
    assert ma.strict_status(repo)["enabled"] is False


def test_extra_markers_config(tmp_path, capsys):
    repo = _repo(tmp_path)
    assert main(["markers", "--repo", str(repo), "--set", 'features.markers.extra_markers=["gpu"]']) == 0
    data = json.loads(capsys.readouterr().out)
    assert "gpu" not in {u["name"] for u in data["unknown"]}


def test_cutoff_config(tmp_path, capsys):
    repo = _repo(tmp_path)
    assert main(["markers", "--repo", str(repo), "--set", "features.markers.cutoff=0.99"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert all(not u["suggestions"] for u in data["unknown"])
    assert main(["markers", "--repo", str(repo), "--set", "features.markers.cutoff=0"]) == 2


def test_cli_fail_on_unknown(tmp_path, capsys):
    repo = _repo(tmp_path)
    assert main(["markers", "--repo", str(repo), "--fail-on-unknown"]) == 1
    assert json.loads(capsys.readouterr().out)["check"]["passed"] is False


def test_cli_clean_repo_passes_gate(tmp_path, capsys):
    repo = _repo(tmp_path, conftest="", test="import pytest\n@pytest.mark.slow\ndef test_x():\n    pass\n")
    assert main(["markers", "--repo", str(repo), "--fail-on-unknown"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["strict_markers"]["ready"] is True and data["check"]["passed"] is True


def test_cli_md_out(tmp_path, capsys):
    repo = _repo(tmp_path)
    out = tmp_path / "o" / "m.md"
    assert main(["markers", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["totals"]["unknown"] == 3
    md = out.read_text()
    assert md.startswith("# Pytest markers")
    assert "| `slwo` | 1 | `slow`" in md
    assert "## Registered but unused" in md and "## Registered more than once" in md
    assert "`--strict-markers`: on (via addopts); ready: **no**" in md


def test_cli_out_refuses_python_file(tmp_path):
    repo = _repo(tmp_path)
    assert main(["markers", "--repo", str(repo), "--out", str(tmp_path / "x.py")]) == 2


def test_cli_bad_repo(tmp_path):
    assert main(["markers", "--repo", str(tmp_path / "nope")]) == 2


def test_non_marker_attributes_ignored(tmp_path):
    repo = _repo(tmp_path, conftest="", test="import pytest\nx = obj.mark.thing\n"
                 "y = pytest.marker.z\ndef test_x():\n    pass\n")
    rep = ma.audit(tc.discover(repo), dict(ma.DEFAULTS))
    assert rep["used"] == []


@pytest.mark.parametrize("pyproject", ['tool = "x"\n', "[tool]\npytest = 3\n", "[[tool.pytest]]\na = 1\n"])
def test_malformed_pyproject_tool_table_does_not_crash(tmp_path, pyproject):
    (tmp_path / "pyproject.toml").write_text(pyproject)
    assert ma.strict_status(tmp_path)["config_file"] is None
    assert ma.ini_registrations(tmp_path) == []


def test_md_escapes_registration_sources(tmp_path):
    conftest = ('def pytest_configure(config):\n'
                '    config.addinivalue_line("markers", "zzz_unused: s")\n')
    repo = _repo(tmp_path, pyproject="", conftest="")
    weird = repo / "tests" / "a|b"
    weird.mkdir()
    (weird / "conftest.py").write_text(conftest)
    (weird / "test_x.py").write_text("def test_x():\n    pass\n")
    md = ma.render_md(ma.audit(tc.discover(repo), dict(ma.DEFAULTS)))
    line = next(x for x in md.splitlines() if x.startswith("- `zzz_unused`"))
    assert "a\\|b" in line
