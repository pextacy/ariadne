"""Tests for the ``ariadne config`` feature (ariadne/features/config_tools.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import config_tools as ct
from ariadne.features._config_tools_schema import ERROR, WARNING, validate


def _good_cfg() -> dict[str, Any]:
    return {
        "sie": {"base_url": "http://localhost:8080", "mode": "auto", "timeout_s": 120,
                "models": {"dense": "BAAI/bge-m3", "rerank": "Qwen/Qwen3-Reranker-0.6B"}},
        "planner": {"model": "claude-opus-5-5", "effort": "high", "max_tokens": 16000},
        "index": {"languages": ["python"], "max_chunk_chars": 4000, "exclude_dirs": [".git", ".venv"]},
        "search": {"dense_k": 100, "sparse_k": 100, "rrf_k": 60, "rerank_top_n": 60, "rerank_threshold": 0.05},
        "risk": {"labels": ["low", "medium", "high"], "tags": ["touches-auth"]},
        "act": {"batch_size": 5, "test_command": ["python", "-m", "pytest", "-q"], "test_timeout_s": 900,
                "work_branch_prefix": "ariadne/"},
        "guard": {"allow": [["python", "-m", "pytest"], ["git", "status"]],
                  "deny_patterns": ["rm\\s+-rf", "git\\s+push"], "guard_model_threshold": 0.5},
        "report": {"out_dir": "runs"},
    }


def _write(tmp_path: Path, cfg: Any, name: str = "cfg.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(cfg))
    return p


def _run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, Any]:
    code = main(argv)
    out = capsys.readouterr().out
    try:
        return code, json.loads(out)
    except json.JSONDecodeError:
        return code, out


def _keys(issues: list[Any], level: str) -> set[str]:
    return {i.key for i in issues if i.level == level}


def test_good_config_has_no_issues() -> None:
    assert validate(_good_cfg(), feature_names=["config-tools"]) == []


def test_validate_types_choices_and_ranges() -> None:
    cfg = _good_cfg()
    cfg["sie"]["mode"] = "turbo"
    cfg["search"]["dense_k"] = 0
    cfg["search"]["rerank_threshold"] = 1.5
    cfg["search"]["rrf_k"] = True          # bool is not an int
    cfg["act"]["batch_size"] = "5"
    cfg["act"]["test_command"] = []
    cfg["sie"]["timeout_s"] = 0
    errors = _keys(validate(cfg), ERROR)
    assert {"sie.mode", "search.dense_k", "search.rerank_threshold", "search.rrf_k",
            "act.batch_size", "act.test_command", "sie.timeout_s"} <= errors


def test_validate_guard_regex_and_allow_entries() -> None:
    cfg = _good_cfg()
    cfg["guard"]["deny_patterns"] = ["rm\\s+-rf", "(unclosed", "git\\s+push"]
    cfg["guard"]["allow"] = [["git", "status"], ["git", "push"], ["git", "status"]]
    issues = validate(cfg)
    assert "guard.deny_patterns.1" in _keys(issues, ERROR)
    warnings = _keys(issues, WARNING)
    assert "guard.allow.1" in warnings          # always blocked by a deny pattern
    assert "guard.allow.2" in warnings          # duplicate
    assert "act.test_command" in warnings       # python -m pytest no longer allowed

    cfg["guard"]["allow"] = [["git", 3], "pytest"]
    assert "guard.allow" in _keys(validate(cfg), ERROR)


def test_validate_unknown_keys_suggest_and_sections() -> None:
    cfg = _good_cfg()
    cfg["serch"] = {}
    cfg["act"]["batchsize"] = 3
    cfg["index"]["languages"] = ["python", "rust"]
    cfg["sie"]["models"]["embed"] = "x"
    cfg["report"] = "runs"
    cfg["features"] = {"html-report": {}, "nope": 1, "config-tool": {}}
    issues = validate(cfg, feature_names=["html-report", "config-tools"])
    by_key = {i.key: i for i in issues}
    assert by_key["serch"].level == WARNING and "'search'" in by_key["serch"].message
    assert "'batch_size'" in by_key["act.batchsize"].message
    assert by_key["index.languages"].level == WARNING
    assert by_key["sie.models.embed"].level == WARNING
    assert by_key["report"].level == ERROR
    assert by_key["features.nope"].level == ERROR
    assert by_key["features.config-tool"].level == WARNING
    assert "features.html-report" not in by_key


def test_validate_semantic_checks() -> None:
    cfg = _good_cfg()
    cfg["sie"]["base_url"] = "localhost:8080"
    cfg["act"]["work_branch_prefix"] = "bad prefix.."
    cfg["risk"]["level_labels"] = {"weird": "critical"}
    cfg["index"]["exclude_dirs"] = ["node_modules"]
    cfg["guard"]["deny_patterns"] = ["x*"]
    issues = validate(cfg)
    assert {"sie.base_url", "act.work_branch_prefix", "risk.level_labels"} <= _keys(issues, ERROR)
    assert {"index.exclude_dirs", "guard.deny_patterns.0"} <= _keys(issues, WARNING)


def test_mask_hides_secret_keys_urls_and_keeps_numbers() -> None:
    cfg = {"planner": {"api_key": "sk-abc", "max_tokens": 100, "tokens": ["a", "b"]},
           "sie": {"base_url": "https://user:hunter2@host/x", "password": ""}}
    m = ct.mask(cfg)
    assert m["planner"]["api_key"] == ct.MASK
    assert m["planner"]["max_tokens"] == 100
    assert m["planner"]["tokens"] == [ct.MASK, ct.MASK]
    assert "hunter2" not in m["sie"]["base_url"] and m["sie"]["base_url"].endswith("@host/x")
    assert m["sie"]["password"] == ""
    assert ct.masked_keys(cfg) == ["planner.api_key", "planner.tokens"]
    assert cfg["planner"]["api_key"] == "sk-abc"      # input untouched


def test_nested_values_under_secret_keys_never_leak() -> None:
    cfg = {"features": {"x": {"credentials": {"prod": "hunter2", "n": 3}}}}
    m = ct.mask(cfg)
    assert m["features"]["x"]["credentials"] == {"prod": ct.MASK, "n": 3}
    assert ct.masked_keys(cfg) == ["features.x.credentials"]
    other = {"features": {"x": {"credentials": {"prod": "hunter3", "n": 3}}}}
    assert "hunter" not in json.dumps(ct.diff_configs(cfg, other))


def test_get_key_lists_and_missing() -> None:
    cfg = _good_cfg()
    assert ct.get_key(cfg, "guard.allow.1") == ["git", "status"]
    assert ct.get_key(cfg, "guard.allow.-1.0") == "git"
    with pytest.raises(ValueError, match="did you mean"):
        ct.get_key(cfg, "search.dense_kk")
    with pytest.raises(ValueError):
        ct.get_key(cfg, "guard.allow.9")
    with pytest.raises(ValueError):
        ct.get_key(cfg, "")


def test_flatten_and_diff() -> None:
    assert ct.flatten({}) == {}
    base = _good_cfg()
    other = _good_cfg()
    other["sie"]["mode"] = "offline"
    other["guard"]["allow"].append(["ruff"])
    del other["report"]
    other["planner"]["token"] = "secret-value"
    d = ct.diff_configs(base, other)
    assert {"key": "planner.token", "value": ct.MASK} in d["added"]
    assert [r["key"] for r in d["removed"]] == ["report.out_dir"]
    changed = {c["key"]: c for c in d["changed"]}
    assert changed["sie.mode"]["base"] == "auto" and changed["sie.mode"]["other"] == "offline"
    assert changed["guard.allow"]["items_added"] == [["ruff"]]
    assert changed["guard.allow"]["items_removed"] == []


def test_cli_show_applies_overrides_and_masks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, _good_cfg())
    code, out = _run(capsys, ["config", "show", "--config", str(path), "--set", "act.batch_size=2",
                              "--set", "sie.token=supersecretvalue123"])
    assert code == 0
    assert out["config"]["act"]["batch_size"] == 2
    assert out["config"]["sie"]["token"] == ct.MASK
    assert out["overrides"] == ["act.batch_size", "sie.token"]
    assert "supersecretvalue123" not in json.dumps(out)

    code, out = _run(capsys, ["config", "show", "--config", str(path), "--section", "search", "--flat"])
    assert code == 0 and out["config"] == {f"search.{k}": v for k, v in _good_cfg()["search"].items()}
    assert main(["config", "show", "--config", str(path), "--section", "nope"]) == 2


def test_cli_get(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, _good_cfg())
    code, out = _run(capsys, ["config", "get", "sie.mode", "--config", str(path)])
    assert code == 0 and out == {"key": "sie.mode", "value": "auto", "type": "str"}
    code, out = _run(capsys, ["config", "get", "sie.mode", "--config", str(path), "--raw"])
    assert code == 0 and out.strip() == "auto"
    code, out = _run(capsys, ["config", "get", "act.test_command", "--config", str(path), "--raw"])
    assert out == ["python", "-m", "pytest", "-q"]
    code, out = _run(capsys, ["config", "get", "sie.api_key", "--config", str(path), "--set", "sie.api_key=abc"])
    assert out["value"] == ct.MASK
    assert main(["config", "get", "nope.key", "--config", str(path)]) == 2


def test_cli_validate_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, _good_cfg())
    code, out = _run(capsys, ["config", "validate", "--config", str(path)])
    assert code == 0 and out["ok"] and out["n_errors"] == 0
    code, out = _run(capsys, ["config", "validate", "--config", str(path), "--set", "sie.mode=fast"])
    assert code == 1 and out["errors"][0]["key"] == "sie.mode"
    code, out = _run(capsys, ["config", "validate", "--config", str(path), "--set", "act.extra=1"])
    assert code == 0 and out["n_warnings"] == 1
    code, out = _run(capsys, ["config", "validate", "--config", str(path), "--set", "act.extra=1", "--strict"])
    assert code == 1 and not out["ok"]


def test_cli_bad_input(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert main(["config", "validate", "--config", str(bad)]) == 2
    assert main(["config", "show", "--config", str(_write(tmp_path, [1, 2], "list.json"))]) == 2
    assert main(["config", "show", "--config", str(tmp_path / "missing.json")]) == 2
    assert main(["config", "diff", str(tmp_path / "missing.json")]) == 2
    assert main(["config", "show", "--config", str(_write(tmp_path, _good_cfg())), "--set", "noequals"]) == 2


def test_cli_diff(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _write(tmp_path, _good_cfg(), "base.json")
    other_cfg = _good_cfg()
    other_cfg["act"]["batch_size"] = 9
    other = _write(tmp_path, other_cfg, "other.json")
    code, out = _run(capsys, ["config", "diff", str(other), "--base", str(base)])
    assert code == 0 and out["n_changes"] == 1 and out["changed"][0]["key"] == "act.batch_size"
    code, out = _run(capsys, ["config", "diff", str(other), "--base", str(base), "--exit-code"])
    assert code == 1
    code, out = _run(capsys, ["config", "diff", str(other), "--base", str(base), "--exit-code",
                              "--set", "act.batch_size=5"])
    assert code == 0 and out["identical"]


def test_cli_never_writes_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, _good_cfg())
    before = path.read_text()
    for argv in (["config", "show"], ["config", "validate"], ["config", "get", "sie.mode"]):
        main([*argv, "--config", str(path), "--set", "sie.mode=offline"])
    capsys.readouterr()
    assert path.read_text() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cfg.json"]


def test_default_repo_config_validates(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _run(capsys, ["config", "validate"])
    assert code == 0 and out["n_errors"] == 0


def test_huge_integers_do_not_crash_validation() -> None:
    issues = validate({"search": {"dense_k": 10 ** 400, "rerank_threshold": 10 ** 400}})
    assert [i.key for i in issues] == ["search.rerank_threshold"] and len(issues[0].message) < 120
