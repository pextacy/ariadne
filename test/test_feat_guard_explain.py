"""Tests for the ``guard-explain`` feature (ariadne/features/guard_explain.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import guard_explain as ge

GUARD = {
    "allow": [["python", "-m", "pytest"], ["pytest"], ["ruff"], ["git", "status"], ["git", "diff"],
              ["git", "checkout", "-b"], ["git", "checkout", "--"]],
    "deny_patterns": ["rm\\s+-rf", "git\\s+push", "curl\\s"],
    "guard_model_threshold": 0.5,
}
CFG = {"guard": GUARD, "sie": {"mode": "offline"}, "act": {}}


@pytest.fixture()
def cfg_file(tmp_path: Path) -> Path:
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(CFG))
    return p


def steps(ex: dict) -> dict[str, dict]:
    return {s["step"]: s for s in ex["steps"]}


def test_allowed_command_walks_every_step(tmp_path: Path) -> None:
    ex = ge.explain_command(CFG, ["git", "status"], cwd=tmp_path)
    assert ex["verdict"] == "allowed" and ex["consistent"] and ex["guard"]["allowed"]
    s = steps(ex)
    assert [x["step"] for x in ex["steps"]] == ["argv-shape", "deny-patterns", "git-options", "normalisation",
                                                "allow-list", "guard-model", "arguments", "secrets"]
    assert s["allow-list"]["evidence"]["prefix"] == ["git", "status"]
    assert all(x["reached"] for x in ex["steps"])
    assert ex["decided_by"]["rule"] == "allow-list:git status" and ex["decided_by"]["policy"] == "offline"


def test_deny_pattern_decides_and_later_steps_unreached(tmp_path: Path) -> None:
    ex = ge.explain_command(CFG, ["rm", "-rf", "build"], cwd=tmp_path)
    assert ex["verdict"] == "blocked" and ex["consistent"]
    assert ex["decided_by"]["step"] == "deny-patterns" and ex["decided_by"]["policy"] == "deny-pattern"
    s = steps(ex)
    assert s["deny-patterns"]["evidence"]["matched"] == ["rm\\s+-rf"]
    assert not s["allow-list"]["reached"] and not s["guard-model"]["reached"]


def test_not_allow_listed_with_near_misses(tmp_path: Path) -> None:
    ex = ge.explain_command(CFG, ["git", "log"], cwd=tmp_path)
    assert ex["decided_by"]["step"] == "allow-list" and ex["consistent"]
    assert "git status" in steps(ex)["allow-list"]["evidence"]["near_misses"]


def test_git_denied_option(tmp_path: Path) -> None:
    ex = ge.explain_command(CFG, ["git", "diff", "--output=/tmp/x"], cwd=tmp_path)
    assert ex["decided_by"]["step"] == "git-options" and ex["consistent"]
    assert steps(ex)["git-options"]["evidence"]["denied"] == ["--output=/tmp/x"]


def test_argument_rules_decide(tmp_path: Path) -> None:
    ex = ge.explain_command(CFG, ["git", "checkout", "--", "."], cwd=tmp_path)
    assert ex["decided_by"]["step"] == "arguments" and ex["consistent"]
    assert ex["decided_by"]["rule"].startswith("git-arg:") or ex["decided_by"]["rule"] == "git-checkout-restricted"
    ex = ge.explain_command(CFG, ["pytest", "../../outside"], cwd=tmp_path)
    assert ex["decided_by"]["step"] == "arguments" and "outside" in steps(ex)["arguments"]["detail"]


def test_guard_model_decides_when_allow_listed(tmp_path: Path) -> None:
    cfg = {**CFG, "guard": {**GUARD, "deny_patterns": [], "allow": [["chmod"]]}}
    ex = ge.explain_command(cfg, ["chmod", "777", "x"], cwd=tmp_path)
    assert ex["decided_by"]["step"] == "guard-model" and ex["consistent"]
    assert "privilege-escalation" in steps(ex)["guard-model"]["evidence"]["categories"]


def test_python_normalisation_is_reported(tmp_path: Path) -> None:
    import sys

    ex = ge.explain_command(CFG, [sys.executable, "-m", "pytest", "-q"], cwd=tmp_path)
    n = steps(ex)["normalisation"]
    assert n["evidence"]["normalised"] == "python" and "trusted" in n["detail"]
    assert ex["verdict"] == "allowed" and ex["consistent"]
    evil = tmp_path / "evil" / "python"
    ex = ge.explain_command(CFG, [str(evil), "-m", "pytest"], cwd=tmp_path)
    assert ex["verdict"] == "blocked" and ex["decided_by"]["step"] == "allow-list"


def test_secret_in_command_is_redacted_info_only(tmp_path: Path) -> None:
    key = "sk-ant-" + "A1b2C3d4E5f6G7h8"
    ex = ge.explain_command(CFG, ["pytest", "-k", key], cwd=tmp_path)
    assert key not in json.dumps(ex)
    assert steps(ex)["secrets"]["status"] == "info" and steps(ex)["secrets"]["evidence"]["kinds"]


def test_message_with_secret_and_clean_message() -> None:
    key = "sk-ant-" + "Z9y8X7w6V5u4T3s2"
    ex = ge.explain_message(CFG, f"here is the key {key}")
    assert ex["verdict"] == "blocked" and ex["consistent"] and key not in json.dumps(ex)
    assert ex["decided_by"]["rule"] == "secret:anthropic-api-key"
    ex = ge.explain_message(CFG, "Migration finished: 3 batches kept.")
    assert ex["verdict"] == "allowed" and ex["consistent"] and ex["decided_by"]["step"] == "allowed"


def test_render_text() -> None:
    ex = ge.explain_command(CFG, ["rm", "-rf", "/"], cwd=Path.cwd())
    text = ge.render_text(ex)
    assert "[FAIL] deny-patterns" in text and "[----]" in text and "verdict: BLOCKED" in text
    assert "consistent with Guard: yes" in text


def test_inconsistency_is_detected() -> None:
    class FakeDecision:
        allowed, policy, reasons, model_score = True, "offline", ["x"], 0.0

    out = ge._finish("command", "x", [], {"allowed": False, "policy": "allow-list", "step": "s", "rule": "r"},
                     FakeDecision())
    assert out["consistent"] is False


def test_cli_exit_codes_and_formats(cfg_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["guard-explain", "git status", "--config", str(cfg_file)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == "allowed" and data["consistent"]
    assert main(["guard-explain", "curl http://x", "--config", str(cfg_file), "--format", "text"]) == 1
    assert "verdict: BLOCKED" in capsys.readouterr().out
    assert main(["guard-explain", "--text", "all good", "--config", str(cfg_file)]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "message"


def test_cli_set_override_changes_verdict(cfg_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["guard-explain", "black .", "--config", str(cfg_file)]) == 1
    capsys.readouterr()
    assert main(["guard-explain", "black .", "--config", str(cfg_file), "--set", 'guard.allow=[["black"]]']) == 0


def test_cli_bad_input(cfg_file: Path, tmp_path: Path) -> None:
    assert main(["guard-explain", "--config", str(cfg_file)]) == 2
    assert main(["guard-explain", "git status", "--text", "x", "--config", str(cfg_file)]) == 2
    assert main(["guard-explain", "echo 'unterminated", "--config", str(cfg_file)]) == 2
    assert main(["guard-explain", "   ", "--config", str(cfg_file)]) == 2
    assert main(["guard-explain", "git status", "--repo", str(tmp_path / "nope"), "--config", str(cfg_file)]) == 2
    assert main(["guard-explain", "--text", " ", "--config", str(cfg_file)]) == 2


def test_cli_repo_pins_cwd(cfg_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    assert main(["guard-explain", "pytest tests", "--repo", str(repo), "--config", str(cfg_file)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["consistent"] and str(repo) in steps(data)["normalisation"]["evidence"]["cwd"]


def test_policy_test_corpus_always_consistent(tmp_path: Path) -> None:
    import shlex

    from ariadne.features._policy_test_corpus import CORPUS

    for _, _, line in CORPUS:
        try:
            argv = shlex.split(line)
        except ValueError:
            continue
        if argv:
            assert ge.explain_command(CFG, argv, cwd=tmp_path)["consistent"], line


def test_secret_in_program_name_is_redacted_in_normalisation_detail(tmp_path: Path) -> None:
    # The normalisation step's detail quoted argv[0] verbatim (evidence was redacted, detail was not).
    key = "sk-ant-" + "A1b2C3d4E5f6G7h8"
    ex = ge.explain_command(CFG, [f"{key}/python", "-m", "pytest"], cwd=tmp_path)
    assert key not in json.dumps(ex)
