"""Tests for the ``allowlist-suggest`` feature (ariadne/features/allowlist_suggest.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import allowlist_suggest as al

GUARD = {
    "allow": [["python", "-m", "pytest"], ["pytest"], ["git", "status"], ["git", "diff"], ["git", "log"],
              ["git", "diff", "--stat"], ["git", "checkout", "--"]],
    "deny_patterns": ["rm\\s+-rf", "git\\s+push", "curl\\s"],
    "guard_model_threshold": 0.5,
}
CFG = {"guard": GUARD, "sie": {"mode": "offline"}, "act": {}}


def ev(subject: str, allowed: bool, reasons: list[str], policy: str = "allow-list") -> dict:
    return {"event": "guard.decision", "kind": "command", "allowed": allowed, "policy": policy,
            "reasons": reasons, "model_score": None, "subject": subject}


def blocked(subject: str) -> dict:
    prog = subject.split()[0]
    return ev(subject, False, [f"{prog!r} command is not on the allow-list"])


EVENTS_A = [
    ev("git status --porcelain", True, ["allow-list prefix 'git status'"], "offline"),
    ev("python -m pytest -q", True, ["allow-list prefix 'python -m pytest'"], "offline"),
    ev("python -m pytest -x", True, ["allow-list prefix 'python -m pytest'"], "offline"),
    blocked("python -m mypy src"),
    blocked("python -m mypy tests"),
    blocked("tox -e py312"),
    blocked("make test"),
    blocked("find . -name x.py"),
    blocked("kill -9 1234"),
    blocked("python -m pip install httpx"),
    blocked("npm test"),
    ev("rm -rf /", False, ["matches deny pattern 'rm\\\\s+-rf'"], "deny-pattern"),
    {"event": "other", "x": 1},
    ev("diff stuff", True, ["no secrets found; guard model: safe"], "offline") | {"kind": "message"},
]
EVENTS_B = [blocked("python -m mypy pkg"), blocked("npm test -- --watch"), blocked("git ls-files -z")]


def make_runs(root: Path) -> Path:
    runs = root / "runs"
    for name, events in (("run-a", EVENTS_A), ("run-b", EVENTS_B)):
        d = runs / name
        d.mkdir(parents=True)
        (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\nnot json\n")
    (runs / "empty-dir").mkdir()
    return runs


@pytest.fixture()
def setup(tmp_path: Path) -> tuple[Path, Path]:
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(CFG))
    return make_runs(tmp_path), cfg


def report(tmp_path: Path, **kw) -> dict:
    runs = make_runs(tmp_path)
    decisions, _ = al.load_command_decisions(sorted(p for p in runs.iterdir() if (p / "events.jsonl").exists()))
    return al.analyse(CFG, decisions, cwd=tmp_path, **kw)


def test_generalise() -> None:
    assert al.generalise(["python", "-m", "mypy", "src"]) == ["python", "-m", "mypy"]
    assert al.generalise(["git", "ls-files", "-z"]) == ["git", "ls-files"]
    assert al.generalise(["npm", "--version"]) == ["npm"]
    assert al.generalise(["tox", "-e", "py"]) == ["tox"]
    assert al.generalise(["make", "test"]) == ["make", "test"]
    assert al.generalise(["shellcheck", "x.sh"]) == ["shellcheck"]


def test_static_refusal() -> None:
    assert al.static_refusal(["rm"]) and al.static_refusal(["bash"]) and al.static_refusal(["curl"])
    assert al.static_refusal(["python"]) and al.static_refusal(["python", "-m", "pip"])
    assert al.static_refusal(["git", "push"]) and al.static_refusal(["npm", "publish"])
    assert al.static_refusal(["/usr/local/bin/tool"])
    assert al.static_refusal(["npm"])  # subcommand tool without a subcommand
    assert al.static_refusal(["python", "-m", "mypy"]) is None
    assert al.static_refusal(["git", "ls-files"]) is None and al.static_refusal(["shellcheck"]) is None


def test_load_command_decisions_counts(tmp_path: Path) -> None:
    runs = make_runs(tmp_path)
    decisions, rows = al.load_command_decisions([runs / "run-a", runs / "run-b"])
    assert all(d["kind"] == "command" for d in decisions)
    assert rows[0]["malformed_lines"] == 1 and rows[1]["blocked"] == 3
    assert {d["run"] for d in decisions} == {"run-a", "run-b"}


def test_suggestions_are_safe_and_grouped(tmp_path: Path) -> None:
    rep = report(tmp_path)
    sugg = {" ".join(s["prefix"]): s for s in rep["suggestions"]}
    assert sugg["python -m mypy"]["count"] == 3 and sugg["python -m mypy"]["runs"] == ["run-a", "run-b"]
    assert "npm test" in sugg and "make test" in sugg and "git ls-files" in sugg
    rejected = {" ".join(s["prefix"]): s["reason"] for s in rep["rejected"]}
    assert "find" in rejected and "kill" in rejected and "python -m pip" in rejected
    assert not any(p in sugg for p in ("find", "kill", "python -m pip", "rm"))


def test_tox_without_subcommand_is_rejected(tmp_path: Path) -> None:
    rep = report(tmp_path)
    rejected = {" ".join(s["prefix"]): s["reason"] for s in rep["rejected"]}
    assert "tox" in rejected and "subcommand" in rejected["tox"]


def test_policy_blocks_are_not_suggestions(tmp_path: Path) -> None:
    rep = report(tmp_path)
    rules = {b["rule"] for b in rep["blocked_by_policy"]}
    assert any(r.startswith("deny-pattern:") for r in rules)
    assert not any(s["prefix"][0] == "rm" for s in rep["suggestions"] + rep["rejected"])


def test_min_count(tmp_path: Path) -> None:
    rep = report(tmp_path, min_count=2)
    sugg = {" ".join(s["prefix"]) for s in rep["suggestions"]}
    assert sugg == {"python -m mypy", "npm test"}
    assert any("min-count" in r["reason"] for r in rep["rejected"])


def test_destructive_checks_catch_deny_and_model() -> None:
    guard, sie = al._guard(CFG, GUARD["allow"], None)
    try:
        assert "deny pattern" in al.destructive_checks(guard, [["foo", "rm", "-rf", "x"]])
        assert "guard model" in al.destructive_checks(guard, [["foo", "chmod", "777", "/"]])
        assert "git option" in al.destructive_checks(guard, [["git", "log", "--ext-diff"]])
        assert al.destructive_checks(guard, [["shellcheck", "x.sh"]]) is None
    finally:
        sie.close()


def test_corpus_regressions_flag_dangerous_prefix(tmp_path: Path) -> None:
    hits = al.corpus_regressions(CFG, GUARD["allow"], ["redis-cli"], tmp_path, None)
    assert any("FLUSHALL" in h for h in hits)
    assert al.corpus_regressions(CFG, GUARD["allow"], ["shellcheck"], tmp_path, None) == []


def test_allow_list_usage_unused_shadowed_refused(tmp_path: Path) -> None:
    rep = report(tmp_path)
    usage = {" ".join(e["prefix"]): e for e in rep["allow_list"]}
    assert usage["python -m pytest"]["uses"] == 2 and usage["git status"]["uses"] == 1
    assert ["git", "log"] in rep["unused"] and ["python", "-m", "pytest"] not in rep["unused"]
    assert rep["shadowed"] == [["git", "diff", "--stat"]]
    assert usage["git diff --stat"]["shadowed_by"] == "git diff"
    assert rep["always_refused"] == [["git", "checkout", "--"]]


def test_already_allowed_is_rejected(tmp_path: Path) -> None:
    cfg = {**CFG, "guard": {**GUARD, "allow": [*GUARD["allow"], ["make", "test"]]}}
    runs = make_runs(tmp_path)
    decisions, _ = al.load_command_decisions([runs / "run-a"])
    rep = al.analyse(cfg, decisions, cwd=tmp_path)
    rejected = {" ".join(s["prefix"]): s["reason"] for s in rep["rejected"]}
    assert rejected["make test"] == "already allowed by the current policy"


def test_overlay_and_prune(tmp_path: Path) -> None:
    rep = report(tmp_path)
    ov = al.overlay(rep, GUARD["allow"], prune_unused=False)
    allow = ov["overlay"]["guard"]["allow"]
    assert allow[: len(GUARD["allow"])] == GUARD["allow"] and ["python", "-m", "mypy"] in allow
    assert ov["set"].startswith("--set 'guard.allow=[") and ov["removed"] == []
    pruned = al.overlay(rep, GUARD["allow"], prune_unused=True)
    assert ["git", "log"] not in pruned["overlay"]["guard"]["allow"] and ["git", "log"] in pruned["removed"]


def test_overlay_set_string_is_shell_safe_with_quotes() -> None:
    import shlex

    ov = al.overlay({"unused": [], "suggestions": []}, [["make", "it's"]], prune_unused=False)
    argv = shlex.split(ov["set"])
    assert argv[0] == "--set" and len(argv) == 2
    assert json.loads(argv[1].split("=", 1)[1]) == [["make", "it's"]]


def test_overlay_suggestions_pass_the_guard(tmp_path: Path) -> None:
    rep = report(tmp_path)
    new_allow = al.overlay(rep, GUARD["allow"], prune_unused=False)["overlay"]["guard"]["allow"]
    guard, sie = al._guard(CFG, new_allow, None)
    try:
        assert guard.check_command(["python", "-m", "mypy", "src"], tmp_path).allowed
        assert not guard.check_command(["rm", "-rf", "/"], tmp_path).allowed
    finally:
        sie.close()


def test_secrets_redacted_in_examples(tmp_path: Path) -> None:
    key = "ghp_" + "a" * 18 + "B1c2D3e4F5g6H7i8J9"
    runs = tmp_path / "runs" / "r"
    runs.mkdir(parents=True)
    (runs / "events.jsonl").write_text(json.dumps(blocked(f"shellcheck --token {key} x.sh")) + "\n")
    decisions, _ = al.load_command_decisions([runs])
    rep = al.analyse(CFG, decisions, cwd=tmp_path)
    assert key not in json.dumps(rep)


def test_cli_json_text_overlay(setup: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    runs, cfg = setup
    assert main(["allowlist-suggest", "--runs-dir", str(runs), "--config", str(cfg)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n_runs"] == 2 and data["suggestions"] and "overlay" in data["overlay"]
    assert main(["allowlist-suggest", "--run", str(runs / "run-a"), "--config", str(cfg), "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert "Suggestions" in text and "+ python -m mypy" in text and "Overlay (not written)" in text
    assert main(["allowlist-suggest", "--runs-dir", str(runs), "--config", str(cfg), "--format", "overlay"]) == 0
    assert list(json.loads(capsys.readouterr().out)) == ["guard"]
    assert json.loads(cfg.read_text()) == CFG  # config never written


def test_cli_check_and_errors(setup: tuple[Path, Path], tmp_path: Path) -> None:
    runs, cfg = setup
    assert main(["allowlist-suggest", "--runs-dir", str(runs), "--config", str(cfg), "--check"]) == 1
    assert main(["allowlist-suggest", "--runs-dir", str(tmp_path / "none"), "--config", str(cfg)]) == 2
    assert main(["allowlist-suggest", "--run", str(runs / "empty-dir"), "--config", str(cfg)]) == 2
    assert main(["allowlist-suggest", "--runs-dir", str(runs), "--config", str(cfg), "--min-count", "0"]) == 2
    assert main(["allowlist-suggest", "--run", str(runs / "run-a"), "--runs-dir", str(runs),
                 "--config", str(cfg)]) == 2
