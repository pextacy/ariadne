"""Tests for ariadne.features.feature_info (``ariadne feature-info``). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import discover
from ariadne.features import feature_info as fi


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = main(["feature-info", *argv])
    return rc, capsys.readouterr().out


def _tests_dir(tmp_path: Path, files: dict[str, str]) -> Path:
    d = tmp_path / "tests"
    d.mkdir()
    for name, text in files.items():
        (d / name).write_text(text)
    return d


@pytest.mark.parametrize("name", ["residue_scan", "residue", "  residue  "])
def test_resolve_by_module_feature_or_command(name: str) -> None:
    mods, _ = discover()
    assert fi.resolve(name, mods) == "residue_scan"


def test_resolve_kebab_module_and_feature_name() -> None:
    mods, _ = discover()
    assert fi.resolve("run-cost", mods) == "run_cost"
    assert fi.resolve("config-tools", mods) == "config_tools"


def test_resolve_unknown_suggests() -> None:
    mods, _ = discover()
    with pytest.raises(ValueError, match="did you mean.*doctor"):
        fi.resolve("doctr", mods)
    with pytest.raises(ValueError, match="ariadne features"):
        fi.resolve("zzzzzzzzzz", mods)


def test_imported_feature_modules_all_import_forms() -> None:
    src = """
from ariadne.features._a_helper import x
from ariadne.features import _b_helper, other_feature
import ariadne.features._c_helper
from . import _d_helper
from ._e_helper import y
from ariadne.features import feature_config
from ariadne.core.config import ROOT
"""
    assert fi.imported_feature_modules(src) == ["_a_helper", "_b_helper", "other_feature", "_c_helper",
                                                "_d_helper", "_e_helper", "feature_config"]


def test_imported_feature_modules_syntax_error() -> None:
    assert fi.imported_feature_modules("def (:") == []


def test_helpers_of_real_module() -> None:
    mods, _ = discover()
    from ariadne.features._config_docs_keys import module_source

    deps = fi.helpers_of("doctor", module_source(mods["doctor"]), set(mods))
    assert deps["helpers"] == ["_doctor_checks", "_doctor_repo"]
    deps = fi.helpers_of("config_docs", module_source(mods["config_docs"]), set(mods))
    assert "_config_docs_keys" in deps["helpers"] and "config_tools" in deps["features"]


def test_tests_of_own_file_counts_tests(tmp_path: Path) -> None:
    d = _tests_dir(tmp_path, {"test_feat_foo.py": "def test_a():\n    pass\n\nasync def test_b():\n    pass\n"
                                                  "def helper():\n    pass\n"})
    t = fi.tests_of("foo", fi.test_index(d))
    assert t == {"test_file": "test/test_feat_foo.py", "n_tests": 2, "also_tested_in": [], "has_tests": True}


def test_tests_of_other_file_importing(tmp_path: Path) -> None:
    d = _tests_dir(tmp_path, {"test_feat_bar.py": "from ariadne.features import foo, baz\n",
                              "test_feat_qux.py": "import ariadne.features.foo_extra\n"})
    t = fi.tests_of("foo", fi.test_index(d))
    assert t["test_file"] is None and t["also_tested_in"] == ["test/test_feat_bar.py"] and t["has_tests"]


def test_tests_of_missing(tmp_path: Path) -> None:
    d = _tests_dir(tmp_path, {"test_feat_bar.py": "from ariadne.features import foobar\n"})
    assert fi.tests_of("foo", fi.test_index(d))["has_tests"] is False
    assert fi.test_index(tmp_path / "nope") == {}


def test_feature_details_doctor() -> None:
    info = fi.feature_details("doctor", {"features": {"doctor": {"git_timeout_s": 3, "bogus": 1}}})
    assert info["module"] == "doctor" and info["name"] == "doctor"
    assert info["docstring"].startswith("Environment health check")
    cmd = info["commands"][0]
    assert cmd["name"] == "doctor" and any(a["argument"].startswith("--repo") for a in cmd["arguments"])
    keys = {k["name"]: k for k in info["config"]["keys"]}
    assert keys["git_timeout_s"]["configured"] is True and keys["git_timeout_s"]["effective"] == 3
    assert keys["probe_timeout_s"]["configured"] is False and keys["probe_timeout_s"]["effective"] == 2.0
    assert info["config"]["unknown_configured"] == ["bogus"]
    assert info["helpers"] == ["_doctor_checks", "_doctor_repo"]
    assert info["loc"]["module"] > 50 and info["loc"]["helpers"] > 50


def test_feature_details_masks_secret_config() -> None:
    info = fi.feature_details("bug-report", {"features": {"bug-report": {"token": "abc"}}})
    assert info["config"]["unknown_configured"] == ["token"]
    info = fi.feature_details("doctor", {"features": {"doctor": {"min_python": [3, 11]}}})
    assert {k["name"]: k for k in info["config"]["keys"]}["min_python"]["effective"] == [3, 11]


def test_feature_details_without_defaults() -> None:
    info = fi.feature_details("cli-docs", {})
    assert info["config"] == {"sections": [], "keys": []}


def test_feature_details_nested_subcommands() -> None:
    info = fi.feature_details("config", {})
    subs = [s["name"] for s in info["commands"][0]["subcommands"]]
    assert subs == ["config show", "config get", "config validate", "config diff"]


def test_feature_details_uses_tests_dir(tmp_path: Path) -> None:
    d = _tests_dir(tmp_path, {})
    assert fi.feature_details("doctor", {}, d)["tests"]["has_tests"] is False


def test_missing_tests_lists_untested(tmp_path: Path) -> None:
    d = _tests_dir(tmp_path, {"test_feat_doctor.py": "def test_x(): pass\n"})
    rep = fi.missing_tests(d)
    mods = {m["module"] for m in rep["missing"]}
    assert "doctor" not in mods and "runs_list" in mods
    assert rep["n_missing"] == len(rep["missing"]) == rep["n_features"] - 1


def test_render_text_and_md() -> None:
    info = fi.feature_details("residue", {"features": {"residue": {"max_items": 5}}})
    text = fi.render_text(info)
    assert "command: ariadne residue" in text and "-> 5 (configured)" in text and "helpers: _shared, _residue_scan_ast" in text
    md = fi.render_md(info)
    assert md.startswith("# Feature `residue`") and "| `max_items` | int | 500 | 5 | yes |" in md


def test_render_missing_formats() -> None:
    rep = {"n_features": 2, "n_missing": 1, "missing": [{"module": "m", "name": "n", "commands": [],
                                                          "expected": "test/test_feat_m.py"}]}
    assert json.loads(fi.render_missing(rep, "json")) == rep
    assert "`test/test_feat_m.py`" in fi.render_missing(rep, "md")
    assert "1 of 2 feature(s) without tests" in fi.render_missing(rep, "text")


def test_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "feature-info")
    data = json.loads(out)
    assert rc == 0 and data["module"] == "feature_info" and data["tests"]["test_file"] == \
        "test/test_feat_feature_info.py"


def test_cli_text_with_set(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "runs", "--format", "text", "--set", "features.runs.limit=7")
    assert rc == 0 and "-> 7 (configured)" in out


def test_cli_unknown_feature(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["feature-info", "doctr"]) == 2
    assert "did you mean" in capsys.readouterr().err


def test_cli_requires_name() -> None:
    assert main(["feature-info"]) == 2


def test_cli_list_missing_tests(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = _tests_dir(tmp_path, {"test_feat_doctor.py": ""})
    rc, out = _run(capsys, "--list-missing-tests", "--tests-dir", str(d), "--format", "text")
    assert rc == 0 and not any(ln.startswith("doctor ") for ln in out.splitlines()) and "feature(s) without tests" in out
    rc, _ = _run(capsys, "--list-missing-tests", "--tests-dir", str(d), "--strict")
    assert rc == 1


def test_cli_list_missing_tests_json_strict_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mods, _ = discover()
    d = _tests_dir(tmp_path, {f"test_feat_{m}.py": "" for m in mods})
    rc, out = _run(capsys, "--list-missing-tests", "--tests-dir", str(d), "--strict", "--format", "json")
    assert rc == 0 and json.loads(out)["n_missing"] == 0


def test_cli_name_and_list_conflict() -> None:
    assert main(["feature-info", "doctor", "--list-missing-tests"]) == 2


def test_missing_tests_dir_is_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, _ = _run(capsys, "--list-missing-tests", "--strict", "--tests-dir", str(tmp_path / "nope"))
    assert rc == 2


def test_md_docstring_fence_survives_backticks() -> None:
    info = {"name": "x", "summary": "s", "file": "f", "loc": {"module": 1, "helpers": 0},
            "docstring": "a\n```\nb", "commands": [], "config": {"keys": [], "sections": []},
            "helpers": [], "tests": {"test_file": None, "n_tests": 0, "also_tested_in": []}}
    md = fi.render_md(info)
    assert "````text\na\n```\nb\n````" in md
