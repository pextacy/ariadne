"""Tests for the `deps` feature (ariadne/features/deps_update.py)."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _deps_update_scan as scan_mod
from ariadne.features import deps_update as du

SPEC = {
    "id": "requests-to-httpx",
    "title": "requests -> httpx",
    "description": "Replace requests with httpx.",
    "source_api": ["requests.get", "requests.Session", "requests.exceptions.Timeout"],
    "target_api": ["httpx.get", "httpx.Client", "httpx.TimeoutException"],
    "rules": [{"scope": "line", "match": "^requests$", "replace": "requests\n\\1httpx>=0.27"}],
}

PYPROJECT = """\
[project]
name = "demo"
dependencies = [
    "requests[socks]>=2.22.0; python_version >= '3.8'",  # http client
    "click",
]

[project.optional-dependencies]
test = ["pytest", "requests-mock", "requests==2.31"]
lint = ["types-requests"]

[tool.poetry.dependencies]
python = "^3.9"
requests = { version = "^2.28", extras = ["socks"], optional = true }

[tool.poetry.group.dev.dependencies]
requests = "^2.0"
"""

SETUP_PY = """\
from setuptools import setup

REQUIRES = [
    "requests>=2.0",
    "six",
]

setup(
    name="demo",
    install_requires=REQUIRES,
    extras_require={"http": ["requests", "httpx"]},
)
"""

SETUP_CFG = """\
[metadata]
name = demo

[options]
install_requires =
    requests>=2  ; python_version > "3"
    six
tests_require = requests

[options.extras_require]
dev = pytest
"""

TOX_INI = """\
[tox]
envlist = py312

[testenv]
deps =
    pytest
    py38: requests<2.30
    -r requirements.txt
commands = pytest

[testenv:lint]
deps = requests
"""

PIPFILE = """\
[[source]]
url = "https://pypi.org/simple"
name = "pypi"

[packages]
requests = "*"

[dev-packages]
requests = {git = "https://github.com/psf/requests.git"}
"""

REQS = """\
# runtime
requests==2.31.0  # pinned
Requests_Toolbelt>=1.0
-r base.txt
requests==2.31 --hash=sha256:abc
"""


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    files = {"pyproject.toml": PYPROJECT, "setup.py": SETUP_PY, "setup.cfg": SETUP_CFG, "tox.ini": TOX_INI,
             "Pipfile": PIPFILE, "requirements.txt": REQS, "requirements/dev.in": "requests\n",
             ".venv/requirements.txt": "requests\n", "README.md": "requests\n"}
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    return repo


def _target(version: str = ">=0.27") -> du.Target:
    return du.Target("requests", "httpx", version)


def _by(report: dict, path: str) -> list[dict]:
    return [f for f in report["findings"] if f["path"] == path]


def test_parse_requirement_parts() -> None:
    req = scan_mod.parse_requirement("requests[socks] >= 2.0, <3 ; python_version < '3.8'")
    assert req is not None
    assert (req.name, req.extras, req.spec) == ("requests", "[socks]", ">= 2.0, <3")
    assert req.marker.strip() == "; python_version < '3.8'"
    assert scan_mod.parse_requirement("requests @ https://x/r.whl").url.startswith("@")
    assert scan_mod.parse_requirement("-r base.txt") is None
    assert scan_mod.parse_requirement("not a requirement at all") is None
    assert scan_mod.canonical("Requests_Toolbelt") == "requests-toolbelt"


def test_manifest_kind_detection() -> None:
    kinds = {p: scan_mod.manifest_kind(p) for p in
             ("requirements-dev.txt", "dev-requirements.txt", "constraints.txt", "requirements/base.in",
              "a/pyproject.toml", "Pipfile", "setup.cfg", "setup.py", "tox.ini", "notes.txt")}
    assert kinds["notes.txt"] is None
    assert all(v for k, v in kinds.items() if k != "notes.txt")


def test_resolve_target_from_spec_and_overrides() -> None:
    t = du.resolve_target(SPEC, None, None, None)
    assert (t.from_pkg, t.to_pkg, t.to_version) == ("requests", "httpx", ">=0.27")
    assert t.sources["to_version"] == "spec-rule"
    t2 = du.resolve_target({"source_api": ["yaml.load"], "target_api": ["ruamel.yaml.YAML"]}, None, None, "0.18")
    assert (t2.from_pkg, t2.to_pkg, t2.to_version) == ("PyYAML", "ruamel", ">=0.18")
    t3 = du.resolve_target(None, "requests", "niquests", "~= 3.0")
    assert t3.to_version == "~=3.0"
    with pytest.raises(ValueError):
        du.resolve_target(None, "requests", "Requests", None)
    with pytest.raises(ValueError):
        du.normalize_version("^0.27")
    with pytest.raises(ValueError):
        du.resolve_target({}, None, "httpx", None)


def test_replace_dry_run_covers_every_manifest(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    before = {p: p.read_text() for p in repo.rglob("*") if p.is_file()}
    report = du.run(repo, _target())
    assert report["dry_run"] and report["written"] == []
    assert {p: p.read_text() for p in repo.rglob("*") if p.is_file()} == before  # nothing written
    paths = {m["path"] for m in report["manifests"]}
    assert ".venv/requirements.txt" not in paths and "README.md" not in paths
    assert {"pyproject.toml", "setup.py", "setup.cfg", "tox.ini", "Pipfile", "requirements.txt",
            "requirements/dev.in"} <= paths

    py = _by(report, "pyproject.toml")
    main_dep = next(f for f in py if f["group"] == "project.dependencies")
    assert main_dep["proposed"] == ["\"httpx[socks]>=0.27; python_version >= '3.8'\",  # http client"]
    test_dep = next(f for f in py if f["group"] == "project.optional-dependencies.test")
    assert test_dep["proposed"] == ['test = ["pytest", "requests-mock", "httpx>=0.27"]']
    poetry = next(f for f in py if f["group"] == "tool.poetry.dependencies")
    assert poetry["proposed"] == ['httpx = { version = ">=0.27", extras = ["socks"], optional = true }']
    assert {r["name"] for r in report["related"]} >= {"requests-mock", "types-requests", "Requests_Toolbelt"}

    sp = _by(report, "setup.py")
    assert next(f for f in sp if f["group"] == "install_requires")["proposed"] == ['"httpx>=0.27",']
    assert next(f for f in sp if f["group"] == "extras_require.http")["action"] == "review"  # httpx inline

    cfg = _by(report, "setup.cfg")
    assert [f["proposed"] for f in cfg] == [['httpx>=0.27  ; python_version > "3"'],
                                            ["tests_require = httpx>=0.27"]]
    tox = _by(report, "tox.ini")
    assert [f["proposed"] for f in tox] == [["py38: httpx>=0.27"], ["deps = httpx>=0.27"]]
    pip = {f["group"]: f for f in _by(report, "Pipfile")}
    assert pip["packages"]["proposed"] == ['httpx = ">=0.27"'] and pip["dev-packages"]["action"] == "review"
    reqs = _by(report, "requirements.txt")
    assert reqs[0]["proposed"] == ["httpx>=0.27  # pinned"]
    assert reqs[1]["action"] == "review" and "hash" in reqs[1]["note"]
    assert "+httpx>=0.27  # pinned" in report["diff"]


def test_write_applies_and_keeps_files_valid(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    report = du.run(repo, _target(), write=True)
    assert set(report["written"]) == set(report["changed_files"])
    data = tomllib.loads((repo / "pyproject.toml").read_text())
    assert data["project"]["dependencies"][0] == "httpx[socks]>=0.27; python_version >= '3.8'"
    assert "httpx" in data["tool"]["poetry"]["dependencies"]
    assert "# http client" in (repo / "pyproject.toml").read_text()
    compile((repo / "setup.py").read_text(), "setup.py", "exec")
    assert "requests==2.31 --hash" in (repo / "requirements.txt").read_text()  # review line untouched
    assert (repo / "requirements/dev.in").read_text() == "httpx>=0.27\n"
    assert not list(repo.rglob("*.ariadne-deps.tmp"))
    again = du.run(repo, _target())
    assert again["summary"]["replace"] == 0  # idempotent: nothing left to rename


def test_add_strategy_keeps_source(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    report = du.run(repo, _target(), strategy="add", write=True)
    py = (repo / "pyproject.toml").read_text()
    assert '    "requests[socks]>=2.22.0; python_version >= \'3.8\'",  # http client\n' \
           '    "httpx[socks]>=0.27; python_version >= \'3.8\'",\n' in py
    assert 'test = ["pytest", "requests-mock", "requests==2.31", "httpx>=0.27"]' in py
    assert 'requests = "^2.0"\nhttpx = ">=0.27"\n' in py
    tomllib.loads(py)
    cfg = (repo / "setup.cfg").read_text()
    assert "tests_require = requests\n    httpx>=0.27\n" in cfg
    setup_py = (repo / "setup.py").read_text()
    assert '    "requests>=2.0",\n    "httpx>=0.27",\n' in setup_py
    assert next(f for f in report["findings"] if f["group"] == "extras_require.http")["action"] == "keep"


def test_replace_removes_source_when_target_present(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "requirements.txt").write_text("httpx\nrequests>=2\nsix\n")
    report = du.run(repo, _target(""), write=True)
    assert report["findings"][0]["action"] == "remove"
    assert (repo / "requirements.txt").read_text() == "httpx\nsix\n"


def test_invalid_manifest_is_reported_not_edited(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project\ndependencies = ['requests']\n")
    (repo / "setup.py").write_text("setup(install_requires=['requests'\n")
    report = du.run(repo, _target())
    assert {e["path"] for e in report["errors"]} == {"pyproject.toml", "setup.py"}
    assert report["findings"] == [] and report["diff"] == ""


def test_unpinned_target_notes_dropped_pin_and_crlf(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "requirements.txt").write_bytes(b"requests==2.0\r\nsix\r\n")
    report = du.run(repo, _target(""), write=True)
    assert "not carried over" in report["findings"][0]["note"]
    assert (repo / "requirements.txt").read_bytes() == b"httpx\r\nsix\r\n"


def test_secrets_are_redacted(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    (repo / "requirements.txt").write_text(f"requests @ https://user:{token}@example.com/r.whl\n")
    report = du.run(repo, _target())
    assert token not in json.dumps(report)
    assert "direct URL" in report["findings"][0]["note"]


def test_bad_strategy_and_repo(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        du.run(tmp_path, _target(), strategy="swap")
    with pytest.raises(ValueError):
        du.run(tmp_path / "missing", _target())


def test_cli_dry_run_json_and_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    rc = main(["deps", "--repo", str(repo), "--spec", str(spec)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["to_version"] == ">=0.27" and out["dry_run"]
    assert main(["deps", "--repo", str(repo), "--spec", str(spec), "--check"]) == 1


def test_cli_diff_format_file_filter_and_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    rc = main(["deps", "--repo", str(repo), "--from-pkg", "requests", "--to-pkg", "httpx", "--to-version", "0.27",
               "--file", "requirements/dev.in", "--format", "diff"])
    out = capsys.readouterr().out
    assert rc == 0 and out.startswith("--- a/requirements/dev.in") and "+httpx>=0.27" in out
    assert main(["deps", "--repo", str(repo), "--from-pkg", "requests", "--to-pkg", "httpx",
                 "--file", "requirements/dev.in", "--write", "--drop-extras"]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == ["requirements/dev.in"]
    assert (repo / "requirements/dev.in").read_text() == "httpx\n"


def test_cli_bad_input_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    assert main(["deps", "--repo", str(repo)]) == 2
    assert main(["deps", "--repo", str(repo), "--from-pkg", "a", "--to-pkg", "b", "--file", "README.md"]) == 2
    assert main(["deps", "--repo", str(repo), "--from-pkg", "a", "--to-pkg", "b", "--to-version", "^1"]) == 2
    assert "error" in capsys.readouterr().err


def test_write_does_not_follow_planted_symlinks(tmp_path: Path) -> None:
    # The fixed temp name used to be opened with write_bytes, following a symlink planted there;
    # a symlinked manifest was read (outside content in the diff) and rewritten.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "requirements.txt").write_text("requests>=2\n")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep\n")
    (repo / ".requirements.txt.ariadne-deps.tmp").symlink_to(victim)
    outside = tmp_path / "outside-reqs.txt"
    outside.write_text("requests==1\n")
    (repo / "dev-requirements.txt").symlink_to(outside)
    report = du.run(repo, _target(), write=True)
    assert report["written"] == ["requirements.txt"]
    assert (repo / "requirements.txt").read_text().startswith("httpx")
    assert victim.read_text() == "keep\n" and outside.read_text() == "requests==1\n"
