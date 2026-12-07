"""Tests for the ``requirements-diff`` feature (ariadne/features/requirements_diff.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import requirements_diff as rd

PYPROJECT = """\
[project]
name = "demo"
dependencies = ["Requests[socks]>=2.0, <3", "zeep", "typing_extensions; python_version < '3.11'"]

[project.optional-dependencies]
test = ["pytest>=8", "Responses"]

[dependency-groups]
lint = ["ruff", {include-group = "test"}]

[tool.poetry.dependencies]
python = "^3.10"
httpx = "^0.27"
"""


def test_parse_req_normalises_name_extras_spec_marker() -> None:
    r = rd.parse_req("Foo_Bar[B, a] < 3 , >=1.0 ; python_version<'3.8'")
    assert r is not None
    assert (r.key, r.extras, r.spec, r.marker) == ("foo-bar", ("a", "b"), "<3,>=1.0", 'python_version<"3.8"')


@pytest.mark.parametrize("text", ["-e .", "--index-url x", "./local", "https://x/y.whl", "", "foo bar", "{toxinidir}"])
def test_parse_req_rejects_non_requirements(text: str) -> None:
    assert rd.parse_req(text) is None


def test_parse_req_direct_reference() -> None:
    r = rd.parse_req("pkg @ https://example.invalid/pkg.whl")
    assert r is not None and r.url == "https://example.invalid/pkg.whl" and r.spec == ""


def test_requirements_includes_continuations_and_options(tmp_path: Path) -> None:
    (tmp_path / "base.txt").write_text("six==1.16  # pinned\n-r requirements.txt\n")
    (tmp_path / "requirements.txt").write_text(
        "-r base.txt\n--index-url https://x\nrequests>=2 \\\n  ,<3\n-e .\nattrs==23.1 --hash=sha256:abc\n")
    kind, groups, skipped = rd.read_manifest(tmp_path / "requirements.txt")
    names = {r.key: r.spec for r in groups["requirements"]}
    assert kind == "requirements" and names == {"six": "==1.16", "requests": "<3,>=2", "attrs": "==23.1"}
    assert any("--index-url" in s for s in skipped) and any("-e ." in s for s in skipped)


def test_pyproject_groups(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(PYPROJECT)
    kind, groups, _ = rd.read_manifest(tmp_path / "pyproject.toml")
    assert kind == "pyproject"
    assert set(groups) == {"dependencies", "extra:test", "group:lint", "poetry"}
    assert [r.key for r in groups["group:lint"]] == ["ruff"]
    assert groups["poetry"][0].spec == "<0.28,>=0.27"


def test_poetry_spec_translation() -> None:
    assert rd._poetry_spec("^1.2.3") == ">=1.2.3,<2"
    assert rd._poetry_spec("~1.2") == ">=1.2,<1.3"
    assert rd._poetry_spec("1.0") == "==1.0"
    assert rd._poetry_spec("*") == ""
    assert rd._poetry_spec({"version": ">=2", "extras": ["x"]}) == "[x]>=2"


def test_setup_cfg_setup_py_pipfile_tox(tmp_path: Path) -> None:
    (tmp_path / "setup.cfg").write_text("[options]\ninstall_requires =\n    requests>=2\n    six\n"
                                        "[options.extras_require]\ntest = pytest\n")
    (tmp_path / "setup.py").write_text("from setuptools import setup\nsetup(install_requires=['requests>=2.1'], "
                                       "extras_require={'test': ['pytest'], 'x:sys_platform==\"win32\"': 'pywin32'})\n")
    (tmp_path / "Pipfile").write_text('[packages]\nrequests = "*"\nzeep = {version = ">=4", extras = ["async"]}\n'
                                      'local = {path = "."}\n[dev-packages]\npytest = ">=7"\n')
    (tmp_path / "tox.ini").write_text("[tox]\nenvlist = py\n[testenv]\ndeps =\n    pytest\n    py39: mock\n"
                                      "    -r requirements.txt\n    .[test]\n[testenv:lint]\ndeps = ruff>=0.4\n")
    assert {r.key for r in rd.read_manifest(tmp_path / "setup.cfg")[1]["dependencies"]} == {"requests", "six"}
    sp = rd.read_manifest(tmp_path / "setup.py")[1]
    assert set(sp) == {"dependencies", "extra:test", "extra:x"}
    _, pipfile, skipped = rd.read_manifest(tmp_path / "Pipfile")
    assert {r.key: r.extras for r in pipfile["dependencies"]} == {"requests": (), "zeep": ("async",)}
    assert any("local" in s for s in skipped)
    tox = rd.read_manifest(tmp_path / "tox.ini")[1]
    assert {r.key for r in tox["tox:testenv"]} == {"pytest", "mock"} and tox["tox:lint"][0].spec == ">=0.4"


def test_setup_py_non_literal_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "setup.py").write_text("from setuptools import setup\nsetup(install_requires=REQS)\n")
    _, groups, skipped = rd.read_manifest(tmp_path / "setup.py")
    assert groups == {} and "not a literal" in skipped[0]


def test_diff_added_removed_changed() -> None:
    old = rd.merge({"g": [rd.parse_req(t) for t in ("a>=1", "B[x]", "c; os_name=='nt'", "gone")]})
    new = rd.merge({"g": [rd.parse_req(t) for t in ("A >= 1", "b[y]", "C ; os_name == \"posix\"", "new")]})
    d = rd.diff(old, new)
    assert [r["name"] for r in d["added"]] == ["new"] and [r["name"] for r in d["removed"]] == ["gone"]
    assert {c["package"]: c["changed"] for c in d["changed"]} == {"b": ["extras"], "c": ["marker"]}
    assert d["unchanged"] == 1 and not d["identical"]


def test_diff_spec_order_insensitive() -> None:
    a = rd.merge({"g": [rd.parse_req("x>=1,<2")]})
    b = rd.merge({"g": [rd.parse_req("x <2 , >=1")]})
    assert rd.diff(a, b)["identical"]


def test_merge_same_package_in_two_groups() -> None:
    m = rd.merge({"a": [rd.parse_req("x>=1")], "b": [rd.parse_req("x[s]<3")]})
    assert m["x"].spec == "<3,>=1" and m["x"].extras == ("s",) and m["x"].groups == ["a", "b"]


def test_merge_group_filter_with_wildcard() -> None:
    groups = {"tox:a": [rd.parse_req("x")], "tox:b": [rd.parse_req("y")], "dependencies": [rd.parse_req("z")]}
    assert set(rd.merge(groups, {"tox:*"})) == {"x", "y"}


def test_compare_files_with_group_selector(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(PYPROJECT)
    (tmp_path / "requirements.txt").write_text("requests[socks]<3,>=2.0\nzeep==4\n")
    rep = rd.compare_files(f"{tmp_path / 'pyproject.toml'}#dependencies", str(tmp_path / "requirements.txt"), None)
    d = rep["diff"]
    assert [r["name"] for r in d["removed"]] == ["typing_extensions"]
    assert [c["package"] for c in d["changed"]] == ["zeep"] and d["unchanged"] == 1
    with pytest.raises(ValueError):
        rd.compare_files(f"{tmp_path / 'pyproject.toml'}#nope", str(tmp_path / "requirements.txt"), None)


def test_role_of() -> None:
    assert rd.role_of("pyproject.toml#dependencies") == "runtime"
    assert rd.role_of("requirements.txt#requirements") == "runtime"
    assert rd.role_of("requirements-dev.txt#requirements") == "extra:dev"
    assert rd.role_of("requirements/tests.txt#requirements") == "extra:test"
    assert rd.role_of("setup.cfg#extra:Testing") == "extra:test"
    assert rd.role_of("Pipfile#dev") == "extra:dev"
    assert rd.role_of("tox.ini#tox:docs") == "extra:docs" and rd.role_of("tox.ini#tox:py39") == "tox:py39"


def test_compare_repo_pairs_roles(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="d"\ndependencies=["requests>=2","six"]\n'
                                             '[project.optional-dependencies]\ntest=["pytest"]\n')
    (tmp_path / "requirements.txt").write_text("requests>=2.1\n")
    (tmp_path / "requirements-test.txt").write_text("pytest\nmock\n")
    rep = rd.compare_repo(tmp_path, None)
    by = {(c["role"], c["source"]): c for c in rep["comparisons"]}
    runtime = by[("runtime", "requirements.txt#requirements")]
    assert runtime["base"] == "pyproject.toml#dependencies"
    assert [c["package"] for c in runtime["changed"]] == ["requests"] and runtime["removed"][0]["name"] == "six"
    assert [r["name"] for r in by[("extra:test", "requirements-test.txt#requirements")]["added"]] == ["mock"]
    assert rep["matrix"]["requests"] == {"pyproject.toml#dependencies": ">=2", "requirements.txt#requirements": ">=2.1"}


def test_compare_repo_explicit_base(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("a\n")
    (tmp_path / "requirements-dev.txt").write_text("a\nb\n")
    rep = rd.compare_repo(tmp_path, "requirements-dev.txt")
    assert rep["comparisons"][0]["base"] == "requirements-dev.txt#requirements"
    with pytest.raises(ValueError):
        rd.compare_repo(tmp_path, "nope.txt")


def test_cli_files_json_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "old.txt").write_text("a==1\n")
    (tmp_path / "new-requirements.txt").write_text("A==2\n")
    args = ["requirements-diff", "--old", str(tmp_path / "old.txt"), "--new", str(tmp_path / "new-requirements.txt")]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["diff"]["changed"][0]["changed"] == ["spec"]
    assert main([*args, "--check"]) == 1
    assert main(["requirements-diff", "--old", str(tmp_path / "old.txt"), "--new", str(tmp_path / "old.txt"),
                 "--check"]) == 0


def test_cli_repo_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="d"\ndependencies=["x|"]\n')
    (tmp_path / "requirements.txt").write_text("x>=1\n")
    assert main(["requirements-diff", "--repo", str(tmp_path), "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("## Requirements across manifests") and "### Matrix" in md


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["requirements-diff"]) == 2
    assert main(["requirements-diff", "--old", str(tmp_path / "nope.txt"), "--new", str(tmp_path / "x.txt")]) == 2
    (tmp_path / "data.csv").write_text("a\n")
    assert main(["requirements-diff", "--old", str(tmp_path / "data.csv"), "--new", str(tmp_path / "data.csv")]) == 2
    assert main(["requirements-diff", "--repo", str(tmp_path)]) == 2          # no manifests
    assert main(["requirements-diff", "--repo", str(tmp_path), "--old", "a"]) == 2


def test_merge_marker_is_order_independent() -> None:
    # regression: "a; marker" then "a" kept the marker, "a" then "a; marker" dropped it
    cond, plain = rd.parse_req('a; python_version<"3.8"'), rd.parse_req("a")
    assert rd.merge({"x": [cond, plain]})["a"].marker == rd.merge({"x": [plain, cond]})["a"].marker == ""
    other = rd.parse_req('a; sys_platform=="win32"')
    assert rd.merge({"x": [cond, other]})["a"].marker == 'python_version<"3.8" | sys_platform=="win32"'
