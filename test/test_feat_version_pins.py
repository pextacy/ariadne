"""Tests for ``ariadne pins`` (ariadne/features/version_pins.py + _version_pins_pep440.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _version_pins_pep440 as V
from ariadne.features import version_pins as VP

FCFG = dict(VP.DEFAULTS)


@pytest.mark.parametrize("version,spec,ok", [
    ("2.31.0", ">=2.22,<3", True),
    ("3.0", ">=2.22,<3", False),
    ("3.0rc1", "<3", False),
    ("2.9", "<3", True),
    ("1.4.2", "~=1.4", True),
    ("2.0", "~=1.4", False),
    ("1.4.5", "~=1.4.2", True),
    ("1.5.0", "~=1.4.2", False),
    ("1.2.9", "==1.2.*", True),
    ("1.3", "!=1.2.*", True),
    ("1.0+local.7", "==1.0", True),
    ("1.0.post1", ">1.0", False),
    ("1.1", ">1.0", True),
    ("1!0.5", ">=2", True),
    ("2.0.dev1", ">=2.0", False),
    ("2.0", "", True),
])
def test_builtin_matches_packaging(version: str, spec: str, ok: bool) -> None:
    assert V.satisfies(version, spec, engine="builtin") is ok
    if V.ENGINE == "packaging":
        assert V.satisfies(version, spec, engine="packaging") is ok


def test_builtin_ordering_and_errors() -> None:
    order = ["1.0.dev0", "1.0a1", "1.0b2", "1.0rc1", "1.0", "1.0.post1", "1.1", "2"]
    parsed = [V.BuiltinVersion(v) for v in order]
    assert sorted(parsed) == parsed
    assert V.BuiltinVersion("1.0") == V.BuiltinVersion("1.0.0")
    with pytest.raises(V.InvalidSpec):
        V.satisfies("1.0", ">=banana", engine="builtin")
    with pytest.raises(V.InvalidSpec):
        V.satisfies("1.0", "~=1", engine="builtin")


def test_poetry_and_pipfile_translation() -> None:
    assert V.to_pep440("^2.22", "key") == ">=2.22,<3"
    assert V.to_pep440("^0.27.1", "key") == ">=0.27.1,<0.28"
    assert V.to_pep440("~2.22", "key") == ">=2.22,<2.23"
    assert V.to_pep440("*", "key") == ""
    assert V.to_pep440(">=2.0,<3.0", "key") == ">=2.0,<3.0"
    assert V.to_pep440("2.31.0", "key") == "==2.31.0"
    with pytest.raises(V.InvalidSpec):
        V.to_pep440("^1 || ^2", "key")


def test_bounds_and_suggest() -> None:
    assert V.bounds(">=2") == (True, False)
    assert V.bounds(">=2,<3") == (True, True)
    assert V.bounds("~=1.4") == (True, True)
    assert VP.suggest("2.31.0", "", "source") == ">=2.31.0,<3"
    assert VP.suggest("0.27.2", "", "target") == ">=0.27.2,<0.28"
    assert VP.suggest(None, ">=0.27", "target") == ">=0.27,<0.28"
    assert VP.suggest(None, "", "source") == ""


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "requirements.txt").write_text("requests>=2.22  # http\nhttpx\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "x"\ndependencies = [\n  "requests<2.0",\n]\n'
                                         '[tool.poetry.dependencies]\nrequests = "^2.25"\n')
    (repo / "setup.py").write_text("from setuptools import setup\nsetup(install_requires=['requests==2.31.0'])\n")
    (repo / "Pipfile").write_text('[packages]\nhttpx = "*"\n')
    return repo


def test_collect_constraints_across_manifests(tmp_path: Path) -> None:
    found, errors = VP.collect_constraints(_repo(tmp_path), ["requests", "httpx"], FCFG)
    assert errors == []
    req = sorted((c.path, c.spec) for c in found["requests"])
    assert req == [("pyproject.toml", "<2.0"), ("pyproject.toml", "^2.25"), ("requirements.txt", ">=2.22"),
                   ("setup.py", "==2.31.0")]
    assert sorted((c.path, c.spec) for c in found["httpx"]) == [("Pipfile", "*"), ("requirements.txt", "")]


@pytest.mark.parametrize("engine", ["builtin", None])
def test_report_findings(tmp_path: Path, engine: str | None) -> None:
    out = VP.build_report(_repo(tmp_path), [("requests", "source"), ("httpx", "target")],
                          {"requests": "2.31.0", "httpx": None}, "", FCFG, engine)
    pkgs = {p["name"]: p for p in out["packages"]}
    kinds = [f["kind"] for f in pkgs["requests"]["findings"]]
    assert "conflicting" in kinds and kinds.count("excludes-installed") == 1  # only "<2.0" excludes 2.31.0
    assert "too-loose" in kinds
    assert [f["kind"] for f in pkgs["httpx"]["findings"]] == ["not-installed", "unpinned", "unpinned"]
    assert pkgs["requests"]["suggested"] == ">=2.31.0,<3"
    assert out["n_errors"] == 2


def test_compatible_constraints_do_not_conflict(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "requirements.txt").write_text("requests>=2.22,<3\n")
    (repo / "requirements-dev.txt").write_text("requests~=2.31\n")
    out = VP.build_report(repo, [("requests", "cli")], None, "", FCFG, "builtin")
    assert out["packages"][0]["findings"] == [] and out["n_errors"] == 0


def test_installed_versions_subprocess() -> None:
    versions = VP.installed_versions(sys.executable, ["pytest", "surely-not-installed-pkg-xyz"], 30)
    assert versions["pytest"] and versions["surely-not-installed-pkg-xyz"] is None
    with pytest.raises(OSError):
        VP.installed_versions("/nonexistent/python", ["x"], 5)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"id": "s", "title": "t", "description": "d", "source_api": ["requests.get"],
                                "target_api": ["httpx.get"], "rules": []}))
    assert main(["pins", "--repo", str(repo), "--spec", str(spec), "--no-installed"]) == 1  # conflict
    data = json.loads(capsys.readouterr().out)
    assert [p["name"] for p in data["packages"]] == ["requests", "httpx"] and data["python"] is None
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "requirements.txt").write_text("pytest>=1\n")
    assert main(["pins", "--repo", str(clean), "--package", "pytest", "--python", sys.executable]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["packages"][0]["installed"] and data["n_warnings"] == 1
    assert main(["pins", "--repo", str(clean), "--package", "pytest", "--no-installed", "--strict"]) == 1


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["pins", "--repo", str(tmp_path / "nope"), "--package", "x"]) == 2
    assert main(["pins", "--repo", str(tmp_path)]) == 2                         # no spec, no package
    assert main(["pins", "--repo", str(tmp_path), "--package", "x", "--python", "/nonexistent/py"]) == 2
    assert "error" in capsys.readouterr().err


def test_suggest_keeps_epoch() -> None:
    assert VP.suggest("1!2.0", "", "installed") == ">=1!2.0,<1!3"
