"""Tests for ariadne.features.init_project (``ariadne init``). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import ariadne.core.config as core_config
from ariadne.cli import main
from ariadne.features import _init_project_detect as det
from ariadne.features import init_project as ip

BASE_CFG = {"act": {"test_command": ["python", "-m", "pytest", "-x", "-q"]},
            "index": {"exclude_dirs": [".git", ".venv", "venv", "__pycache__", ".tox"]}}
OPTS = dict(ip.DEFAULTS)


def _write(root: Path, rel: str, text: str = "") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def _spec(d: Path, sid: str, source: list[str]) -> None:
    _write(d, f"{sid}.json", json.dumps({"id": sid, "title": sid, "description": "d", "source_api": source,
                                         "target_api": [s.replace(source[0].split(".")[0], "new") for s in source]}))


@pytest.fixture
def specs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "specs"
    _spec(d, "requests-to-httpx", ["requests.get", "requests.Session"])
    _spec(d, "datetime-utcnow", ["datetime.datetime.utcnow"])
    _spec(d, "six-removal", ["six.text_type"])
    _write(d, "broken.json", "{not json")
    return d


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "demo-repo"
    _write(r, "pyproject.toml", '[project]\nname = "demo"\ndependencies = ["requests>=2"]\n'
                                '[project.optional-dependencies]\ntest = ["pytest>=7"]\n'
                                '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    _write(r, "requirements-dev.txt", "pytest\n")
    _write(r, "demo/__init__.py")
    _write(r, "demo/client.py", "import requests\nimport datetime\n\n"
                                "def get(u):\n    return requests.get(u, timeout=3)\n")
    _write(r, "demo/broken.py", "def (:\n")
    _write(r, "tests/conftest.py")
    _write(r, "tests/test_client.py", "from demo.client import get\n\ndef test_x():\n    assert get\n")
    _write(r, ".venv/bin/python", "")
    _write(r, ".venv/pyvenv.cfg", "home = /usr/bin\nversion = 3.12.4\n")
    (r / ".nox").mkdir()
    return r


def test_detect_test_runners_from_each_config_source(tmp_path: Path) -> None:
    r = tmp_path / "r"
    _write(r, "setup.cfg", "[tool:pytest]\naddopts = -q\n[tox:tox]\nenvlist = py312\n")
    _write(r, "noxfile.py", "import nox\n")
    found = det.detect_test_runners(r, {}, [])
    assert found == {"pytest": ["setup.cfg [tool:pytest]"], "tox": ["setup.cfg [tox:tox]"], "nox": ["noxfile.py"]}
    r2 = tmp_path / "r2"
    _write(r2, "tox.ini", "[tox]\nenvlist = py\n[testenv]\ncommands = python -m unittest discover\n")
    assert set(det.detect_test_runners(r2, {}, [])) == {"tox", "unittest"}
    _write(r2, "pytest.ini", "[pytest]\ntestpaths = t1 t2\n")
    assert det.detect_test_runners(r2, {}, ["conftest.py"])["pytest"] == ["pytest.ini", "conftest.py present"]
    assert det.pytest_testpaths(r2, {}) == ["t1", "t2"]


def test_interpreters_workspace_poetry_and_in_repo(tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    _write(ws, f"{repo.name}/bin/python")
    poetry = tmp_path / "poetry"
    _write(poetry, "demo-AbC123-py3.12/bin/python")
    _write(poetry, "other-xyz-py3.12/bin/python")
    monkeypatch.setenv("POETRY_VIRTUALENVS_PATH", str(poetry))
    _write(repo, "poetry.lock")
    found = det.detect_interpreters(repo, det.read_toml(repo / "pyproject.toml"), ws)
    assert [i["kind"] for i in found] == ["ariadne-workspace", "poetry", "in-repo-venv"]
    assert "demo-AbC123" in found[1]["path"]
    assert found[2]["inside_repo"] and found[2]["version"] == "3.12.4"
    assert not found[0]["inside_repo"]


def test_packages_flat_and_src_layouts(tmp_path: Path, repo: Path) -> None:
    _write(repo, "tool.py", "x = 1\n")
    _write(repo, "setup.py", "")
    assert det.detect_packages(repo) == {"layout": "flat", "packages": ["demo"], "modules": ["tool.py"]}
    src = tmp_path / "srcrepo"
    _write(src, "src/lib/__init__.py")
    _write(src, "tests/test_lib.py")
    assert det.detect_packages(src) == {"layout": "src", "packages": ["src/lib"], "modules": []}
    assert det.find_test_dirs(repo) == ["tests"]


def test_spec_applicability_yes_maybe_no(repo: Path, specs_dir: Path) -> None:
    rows, errors = ip.detect_specs(repo, BASE_CFG, specs_dir, 10)
    by_id = {r["id"]: r for r in rows}
    assert [r["id"] for r in rows] == ["requests-to-httpx", "datetime-utcnow", "six-removal"]
    assert by_id["requests-to-httpx"]["applies"] == "yes" and by_id["requests-to-httpx"]["n_uses"] >= 1
    assert by_id["requests-to-httpx"]["files"] == ["demo/client.py"]
    assert by_id["datetime-utcnow"]["applies"] == "maybe" and by_id["datetime-utcnow"]["n_importing_files"] == 1
    assert by_id["six-removal"]["applies"] == "no"
    assert errors == [{"path": "demo/broken.py", "error": "SyntaxError"}]


def test_overlay_only_sets_what_differs(repo: Path, specs_dir: Path) -> None:
    rep = ip.init_report(repo, BASE_CFG, OPTS, specs_dir)
    # pytest with testpaths -> default test command kept; in-repo venv refused -> no act.python
    assert "act" not in rep["overlay"]
    assert rep["overlay"]["index"]["exclude_dirs"] == BASE_CFG["index"]["exclude_dirs"] + [".nox"]
    assert rep["set_args"] == ['index.exclude_dirs=' + json.dumps(BASE_CFG["index"]["exclude_dirs"] + [".nox"])]
    assert any("inside the target repo" in w for w in rep["warnings"])
    assert any("could not be parsed" in w for w in rep["warnings"])
    assert rep["applicable_specs"] == ["requests-to-httpx"]
    assert rep["detected"]["manifests"] == [{"path": "pyproject.toml", "kind": "pyproject"},
                                            {"path": "requirements-dev.txt", "kind": "requirements"}]


def test_unittest_repo_and_workspace_venv(tmp_path: Path, specs_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = tmp_path / "plain"
    _write(r, "lib/__init__.py")
    _write(r, "test/test_lib.py", "import unittest\n")
    _write(r, "tox.ini", "[testenv]\ncommands = python -m unittest\n")
    monkeypatch.setattr(core_config, "ROOT", tmp_path / "ariadne-root")
    py = _write(tmp_path / "ariadne-root", "workspace/venvs/plain/bin/python")
    rep = ip.init_report(r, BASE_CFG, OPTS, specs_dir)
    assert rep["overlay"]["act"] == {"test_command": ["python", "-m", "pytest", "-x", "-q", "test"],
                                     "python": str(py)}
    assert any("no pytest config" in w for w in rep["warnings"])
    assert "index" not in rep["overlay"]


def test_write_config_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_default = _write(tmp_path, "config/ariadne.json", "{}")
    monkeypatch.setattr(core_config, "DEFAULT_CONFIG", fake_default)
    with pytest.raises(ValueError, match="refusing"):
        ip.write_config(fake_default, {"a": 1}, force=True)
    assert fake_default.read_text() == "{}"
    out = ip.write_config(tmp_path / "new" / "cfg.json", {"a": 1}, force=False)
    with pytest.raises(ValueError, match="--force"):
        ip.write_config(out, {"a": 2}, force=False)
    ip.write_config(out, {"a": 2}, force=True)
    assert json.loads(out.read_text()) == {"a": 2}
    with pytest.raises(ValueError, match="directory"):
        ip.write_config(tmp_path, {}, force=True)


def test_deep_merge_and_flatten() -> None:
    merged = ip.deep_merge({"act": {"a": 1, "b": [1]}, "x": 1}, {"act": {"b": [2], "c": "s"}})
    assert merged == {"act": {"a": 1, "b": [2], "c": "s"}, "x": 1}
    assert ip.flatten({"act": {"python": "/p y"}, "k": 1}) == ['act.python="/p y"', "k=1"]


def test_cli_dry_run_write_force_and_merged(repo: Path, specs_dir: Path, tmp_path: Path,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "cfg" / "demo.json"
    common = ["init", "--repo", str(repo), "--specs-dir", str(specs_dir)]
    assert main(common + ["--out", str(out)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["would_write"] == str(out.resolve()) and not out.exists()
    assert rep["next_steps"][0].startswith("ariadne doctor --repo")
    assert any("requests-to-httpx.json" in s for s in rep["next_steps"])
    assert main(common + ["--write"]) == 2
    assert "--write needs --out" in capsys.readouterr().err
    assert main(common + ["--write", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out)["overlay"]
    assert main(common + ["--write", "--out", str(out)]) == 2
    assert "exists" in capsys.readouterr().err
    assert main(common + ["--write", "--out", str(out), "--force", "--merged"]) == 0
    capsys.readouterr()
    full = json.loads(out.read_text())
    assert "guard" in full and ".nox" in full["index"]["exclude_dirs"]
    assert main(["init", "--repo", str(tmp_path / "nope")]) == 2


def test_pytest_testpaths_string_form(tmp_path: Path) -> None:
    pyproject = {"tool": {"pytest": {"ini_options": {"testpaths": "tests integration"}}}}
    assert det.pytest_testpaths(tmp_path, pyproject) == ["tests", "integration"]


@pytest.mark.parametrize("pyproject", [{"tool": "x"}, {"tool": {"pytest": 3}}, {"tool": {"pytest": {"ini_options": []}}},
                                       {"tool": {"pytest": {"ini_options": {"testpaths": 5}}}}])
def test_pytest_testpaths_tolerates_malformed_pyproject(tmp_path: Path, pyproject: dict) -> None:
    assert det.pytest_testpaths(tmp_path, pyproject) == []
    _write(tmp_path, "pytest.ini", "[pytest]\ntestpaths = t1\n")
    assert det.pytest_testpaths(tmp_path, pyproject) == ["t1"]
    assert det.pytest_testpaths(tmp_path, {"tool": {"pytest": {"ini_options": {"testpaths": ["a"]}}}}) == ["a"]
