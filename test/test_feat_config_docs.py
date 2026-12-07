"""Tests for ariadne.features.config_docs and _config_docs_keys (``ariadne config-docs``). tmp_path only."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _config_docs_keys as keys
from ariadne.features import config_docs as cd


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = main(["config-docs", *argv])
    return rc, capsys.readouterr().out


def _cfg(tmp_path: Path, extra: dict | None = None) -> Path:
    cfg = json.loads((Path(__file__).resolve().parents[1] / "config" / "ariadne.json").read_text())
    cfg.update(extra or {})
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return p


@pytest.mark.parametrize("value,expected", [
    (None, "null"), (True, "bool"), (3, "int"), (2.5, "number"), ("x", "str"), ([], "list"),
    (["a", "b"], "list[str]"), ([1, "a"], "list[int|str]"), ({"a": 1}, "object"), (("a",), "list[str]"),
])
def test_type_name(value: object, expected: str) -> None:
    assert keys.type_name(value) == expected


def test_jsonable_handles_tuples_sets_and_objects() -> None:
    out = keys.jsonable({"t": (1, 2), "s": {"b", "a"}, "o": object})
    assert out["t"] == [1, 2] and out["s"] == ["a", "b"] and isinstance(out["o"], str)
    json.dumps(out)


def test_sections_from_source_variants() -> None:
    src = '''
from ariadne.features import feature_config
def a(cfg):
    feature_config(cfg, FEATURE["name"], DEFAULTS)
def b(cfg):
    feature_config(cfg, "custom_name", DEFAULTS)
def c(cfg):
    feature_config(cfg, "other", other_mod.DEFAULTS)
'''
    assert keys.sections_from_source(src, "feat") == ["feat", "custom_name"]


def test_sections_from_source_loose_fallback_and_syntax_error() -> None:
    assert keys.sections_from_source('feature_config(cfg, "run_cost", {})', "run-cost") == ["run_cost"]
    assert keys.sections_from_source("def broken(:", "x") == []


def test_feature_keys_of_fake_module() -> None:
    mod = types.ModuleType("fake")
    mod.FEATURE = {"name": "fake-feat", "commands": []}
    mod.DEFAULTS = {"limit": 3}
    fk = keys.feature_keys("fake", mod)
    assert fk is not None and fk.sections == ["fake-feat"] and fk.defaults == {"limit": 3}
    mod2 = types.ModuleType("nodefaults")
    mod2.FEATURE = {"name": "x"}
    assert keys.feature_keys("nodefaults", mod2) is None


def test_real_features_section_names() -> None:
    by_module = {fk.module: fk for fk in keys.all_feature_keys()}
    assert by_module["doctor"].sections == ["doctor"]
    assert by_module["run_cost"].sections == ["run_cost"]
    assert by_module["residue_scan"].sections == ["residue"]
    assert by_module["run_doctor"].notes  # reads features.run_doctor, not run-doctor


def test_describe_field() -> None:
    from ariadne.features._config_tools_schema import Field

    d = keys.describe_field(Field("number", lo=0, hi=1, lo_open=True, nullable=True))
    assert d == {"type": "number", "range": "> 0, <= 1", "nullable": True}
    assert keys.describe_field(Field("str", choices=("a", "b")))["choices"] == ["a", "b"]


def test_core_reference_has_schema_and_config_values() -> None:
    rows = {r["key"]: r for r in cd.core_reference({"sie": {"mode": "offline"}, "extra": {"k": [1]}})}
    assert rows["sie.mode"]["default"] == "offline" and rows["sie.mode"]["choices"] == ["auto", "live", "offline"]
    assert rows["sie.base_url"]["default"] is None and rows["sie.base_url"]["in_config"] is False
    assert rows["extra.k"]["in_schema"] is False and rows["extra.k"]["type"] == "list[int]"
    assert rows["search.rerank_threshold"]["range"] == ">= 0, <= 1"


def test_core_reference_masks_secrets() -> None:
    rows = {r["key"]: r for r in cd.core_reference({"planner": {"api_key": "sk-ant-" + "x" * 30}})}
    assert rows["planner.api_key"]["default"] == "[MASKED]"


def test_feature_reference_configured_values() -> None:
    feats = cd.feature_reference({"features": {"doctor": {"git_timeout_s": 3}}}, ["doctor"])
    assert len(feats) == 1
    rows = {k["name"]: k for k in feats[0]["keys"]}
    assert rows["git_timeout_s"]["configured"] == 3 and rows["git_timeout_s"]["default"] == 10
    assert "configured" not in rows["probe_timeout_s"]
    assert rows["min_python"]["type"] == "list[int]"


def test_example_snippet() -> None:
    feats = cd.feature_reference({}, ["doctor"])
    assert cd.example_snippet(feats) == {"features": {"doctor": {"probe_timeout_s": 2.0, "git_timeout_s": 10,
                                                                 "min_python": [3, 12]}}}


def test_only_unknown_and_no_defaults() -> None:
    with pytest.raises(ValueError, match="did you mean"):
        cd.build_reference({}, source="x", only=["doctr"])
    with pytest.raises(ValueError, match="no DEFAULTS"):
        cd.build_reference({}, source="x", only=["cli-docs"])


def test_check_unknown_reports_all_kinds() -> None:
    unknown = {u["key"]: u["message"] for u in cd.check_unknown({
        "sie": {"mode": "auto", "modee": 1}, "sei": {}, "features": {
            "doctr": {}, "doctor": {"probe_timeout": 1, "git_timeout_s": 2}, "runs": 5}})}
    assert "sie.modee" in unknown and "sei" in unknown
    assert "did you mean 'doctor'" in unknown["features.doctr"]
    assert "probe_timeout_s" in unknown["features.doctor.probe_timeout"]
    assert "features.doctor.git_timeout_s" not in unknown
    assert "must be an object" in unknown["features.runs"]


def test_check_unknown_clean_config_and_bad_features_type() -> None:
    assert cd.check_unknown({"sie": {"mode": "auto"}}) == []
    assert cd.check_unknown({"features": []})[0]["key"] == "features"


def test_render_md_tables() -> None:
    ref = cd.build_reference({"sie": {"mode": "auto"}}, source="cfg.json", only=["doctor"])
    md = cd.render_md(ref)
    assert "### `features.doctor`" in md and "| `git_timeout_s` | int | 10 |" in md
    assert "```json" in md and "## Core keys" not in md


def test_render_md_truncates_long_values() -> None:
    ref = cd.build_reference({}, source="c", only=["run-cost"])
    md = cd.render_md(ref, limit=30)
    row = next(line for line in md.splitlines() if line.startswith("| `prices`"))
    assert "..." in row


def test_cli_json_default(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys)
    data = json.loads(out)
    assert rc == 0 and data["n_core_keys"] > 20 and data["n_feature_keys"] > 100
    assert any(r["key"] == "act.batch_size" for r in data["core"])
    assert any(f["section"] == "config-docs" for f in data["features"])


def test_cli_core_only(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--core-only")
    data = json.loads(out)
    assert rc == 0 and data["features"] == [] and data["n_core_keys"] > 0


def test_cli_feature_md(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--feature", "runs", "--format", "md")
    assert rc == 0 and "features.runs" in out and "| `sort` | str |" in out


def test_cli_example_only(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--example", "--feature", "doctor")
    assert rc == 0 and json.loads(out) == {"features": {"doctor": {"git_timeout_s": 10, "min_python": [3, 12],
                                                                   "probe_timeout_s": 2.0}}}


def test_cli_conflicting_flags() -> None:
    assert main(["config-docs", "--core-only", "--feature", "doctor"]) == 2


def test_cli_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "docs" / "CONFIG.md"
    rc, text = _run(capsys, "--format", "md", "--out", str(out))
    assert rc == 0 and json.loads(text)["format"] == "md"
    assert out.read_text().startswith("# Ariadne configuration reference")


def test_cli_check_clean_repo_config(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--check")
    assert rc == 0 and json.loads(out)["ok"] is True


def test_cli_check_unknown_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _cfg(tmp_path, {"features": {"doctor": {"bogus": 1}}})
    rc, out = _run(capsys, "--check", "--config", str(cfg), "--set", "features.nosuch.x=1")
    data = json.loads(out)
    assert rc == 1 and {u["key"] for u in data["unknown"]} == {"features.doctor.bogus", "features.nosuch"}


def test_cli_check_md(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--check", "--format", "md", "--set", "sie.whatever=1")
    assert rc == 1 and "`sie.whatever`" in out


def test_cli_configured_value_from_set(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--feature", "doctor", "--set", "features.doctor.git_timeout_s=99")
    rows = {k["name"]: k for k in json.loads(out)["features"][0]["keys"]}
    assert rc == 0 and rows["git_timeout_s"]["configured"] == 99
