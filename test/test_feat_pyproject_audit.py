"""Tests for the ``pyproject-audit`` feature (ariadne/features/pyproject_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import pyproject_audit as pa

GOOD = """\
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "demo"
version = "1.0"
description = "A demo"
readme = "README.md"
license = "MIT"
requires-python = ">=3.10"
authors = [{name = "A"}]
classifiers = [
  "Programming Language :: Python :: 3.10",
  "Programming Language :: Python :: 3.11",
  "Programming Language :: Python :: 3.12",
]

[project.urls]
Homepage = "https://example.invalid"
"""


def write(root: Path, **files: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name).write_text(text)
    return root


def check(rep: dict, cid: str) -> dict:
    return next(c for c in rep["checks"] if c["id"] == cid)


def test_good_pyproject_scores_100(tmp_path: Path) -> None:
    rep = pa.audit(write(tmp_path, **{"pyproject.toml": GOOD}))
    assert rep["score"] == 100.0 and rep["failed"] == {"error": 0, "warning": 0, "info": 0}
    assert rep["fields"]["name"]["source"] == "pyproject.toml"


def test_missing_build_system_and_fields(tmp_path: Path) -> None:
    rep = pa.audit(write(tmp_path, **{"pyproject.toml": '[project]\nname = "x"\n'}))
    assert not check(rep, "build-system")["ok"]
    assert not check(rep, "field:version")["ok"] and check(rep, "field:version")["severity"] == "error"
    assert not check(rep, "field:license")["ok"]
    assert rep["failed"]["error"] == 2 and rep["score"] < 50


def test_dynamic_fields_resolved_and_unresolved(tmp_path: Path) -> None:
    text = GOOD.replace('version = "1.0"\n', 'dynamic = ["version", "readme"]\n').replace('readme = "README.md"\n', "")
    text += '\n[tool.setuptools.dynamic]\nversion = {attr = "demo.__version__"}\n'
    rep = pa.audit(write(tmp_path, **{"pyproject.toml": text}))
    dyn = {d["field"]: d["resolved_by"] for d in rep["dynamic"]}
    assert dyn == {"version": "[tool.setuptools.dynamic]", "readme": None}
    assert check(rep, "field:version")["ok"]
    assert not check(rep, "dynamic:readme")["ok"]


def test_setup_py_parsed_by_ast_never_executed(tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    setup = (f"import pathlib\npathlib.Path({str(marker)!r}).write_text('x')\nfrom setuptools import setup\n"
             "setup(name='legacy', version='0.1', setup_requires=['pbr'], test_suite='tests', "
             "python_requires='>=3.8', tests_require=['nose'])\n")
    rep = pa.audit(write(tmp_path / "p", **{"setup.py": setup}))
    assert not marker.exists()
    ids = {c["id"] for c in rep["checks"] if not c["ok"]}
    assert {"deprecated:setup_requires", "deprecated:test_suite", "deprecated:tests_require", "build-system"} <= ids
    assert rep["fields"]["name"]["value"] == "legacy" and rep["fields"]["name"]["source"] == "setup.py"


def test_setup_py_exec_and_kwargs_are_noted(tmp_path: Path) -> None:
    setup = "from setuptools import setup\nabout = {}\nexec(open('v.py').read(), about)\nsetup(**about)\n"
    rep = pa.audit(write(tmp_path, **{"setup.py": setup}))
    notes = [c["message"] for c in rep["checks"] if c["id"] == "setup.py:dynamic"]
    assert any("exec()" in n for n in notes) and any("**kwargs" in n for n in notes)


def test_setup_py_syntax_error_is_an_error_check(tmp_path: Path) -> None:
    rep = pa.audit(write(tmp_path, **{"setup.py": "setup(\n"}))
    assert not check(rep, "setup.py:parse")["ok"]


def test_setup_cfg_metadata(tmp_path: Path) -> None:
    cfg = ("[metadata]\nname = cfgpkg\nversion = 2.0\ndescription = d\nlicense = MIT\n"
           "classifiers =\n    License :: OSI Approved :: Apache Software License\n"
           "    Programming Language :: Python :: 3.7\n[options]\npython_requires = >=3.9\nsetup_requires = wheel\n")
    rep = pa.audit(write(tmp_path, **{"setup.cfg": cfg}))
    assert rep["fields"]["name"]["source"] == "setup.cfg"
    assert not check(rep, "license:classifier")["ok"]
    assert check(rep, "python:classifiers")["outside"] == ["3.7"]
    assert not check(rep, "deprecated:setup_requires")["ok"]


def test_license_classifier_match_and_pep639_note(tmp_path: Path) -> None:
    text = GOOD.replace("classifiers = [\n", 'classifiers = [\n  "License :: OSI Approved :: MIT License",\n')
    rep = pa.audit(write(tmp_path, **{"pyproject.toml": text}))
    assert check(rep, "license:classifier")["ok"]
    assert not check(rep, "license:pep639")["ok"]


def test_license_table_mismatch(tmp_path: Path) -> None:
    text = GOOD.replace('license = "MIT"', 'license = {text = "GPL-3.0"}').replace(
        "classifiers = [\n", 'classifiers = [\n  "License :: OSI Approved :: MIT License",\n')
    rep = pa.audit(write(tmp_path, **{"pyproject.toml": text}))
    assert not check(rep, "license:classifier")["ok"]


def test_python_classifiers_gaps(tmp_path: Path) -> None:
    text = GOOD.replace('  "Programming Language :: Python :: 3.11",\n', "")
    rep = pa.audit(write(tmp_path, **{"pyproject.toml": text}))
    assert check(rep, "python:classifiers")["ok"]
    assert "3.11" in check(rep, "python:gaps")["message"]


@pytest.mark.parametrize("spec,inside,outside", [
    (">=3.9", [(3, 9), (3, 13)], [(3, 8)]),
    (">=3.8,<3.11", [(3, 10)], [(3, 11), (3, 7)]),
    ("~=3.9", [(3, 9), (3, 12)], [(3, 8)]),
    ("==3.10.*", [(3, 10)], [(3, 11)]),
    (">3.9", [(3, 10)], [(3, 9)]),
    (">3.9.1", [(3, 9)], [(3, 8)]),
    ("!=3.10.*,>=3.9", [(3, 9), (3, 11)], [(3, 10)]),
])
def test_python_minors(spec: str, inside: list, outside: list) -> None:
    allowed = pa.python_minors(spec)
    assert allowed is not None
    assert all(v in allowed for v in inside) and not any(v in allowed for v in outside)


def test_python_minors_unreadable() -> None:
    assert pa.python_minors("whatever") is None


def test_duplicate_literal_metadata_noted(tmp_path: Path) -> None:
    setup = "from setuptools import setup\nsetup(name='other', version=v)\n"
    rep = pa.audit(write(tmp_path, **{"pyproject.toml": GOOD, "setup.py": setup}))
    assert not check(rep, "duplicate:name")["ok"]
    assert all(c["id"] != "duplicate:version" for c in rep["checks"])   # non-literal: not compared


def test_version_from_setup_without_dynamic_is_error(tmp_path: Path) -> None:
    text = GOOD.replace('version = "1.0"\n', "")
    rep = pa.audit(write(tmp_path, **{"pyproject.toml": text, "setup.py": "from setuptools import setup\nsetup(version='1')\n"}))
    assert not check(rep, "dynamic:version-undeclared")["ok"]


def test_no_packaging_files_is_bad_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        pa.audit(tmp_path)
    assert main(["pyproject-audit", "--repo", str(tmp_path)]) == 2


def test_invalid_toml_is_bad_input(tmp_path: Path) -> None:
    write(tmp_path, **{"pyproject.toml": "[project\n"})
    assert main(["pyproject-audit", "--repo", str(tmp_path)]) == 2


def test_cli_json_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = write(tmp_path / "good", **{"pyproject.toml": GOOD})
    bad = write(tmp_path / "bad", **{"pyproject.toml": '[project]\nname = "x"\n'})
    assert main(["pyproject-audit", "--repo", str(good), "--strict"]) == 0
    assert json.loads(capsys.readouterr().out)["score"] == 100.0
    assert main(["pyproject-audit", "--repo", str(bad)]) == 0
    capsys.readouterr()
    assert main(["pyproject-audit", "--repo", str(bad), "--strict"]) == 1


def test_cli_min_score(tmp_path: Path) -> None:
    repo = write(tmp_path, **{"pyproject.toml": GOOD.replace('readme = "README.md"\n', "")})
    assert main(["pyproject-audit", "--repo", str(repo), "--strict", "--min-score", "99"]) == 1
    assert main(["pyproject-audit", "--repo", str(repo), "--strict",
                 "--set", "features.pyproject-audit.min_score=50"]) == 0


def test_cli_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = GOOD.replace('version = "1.0"\n', 'dynamic = ["version"]\n')
    assert main(["pyproject-audit", "--repo", str(write(tmp_path, **{"pyproject.toml": text})), "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("## Packaging metadata audit") and "**Score:" in md and "### Dynamic fields" in md
    assert "**unresolved**" in md
