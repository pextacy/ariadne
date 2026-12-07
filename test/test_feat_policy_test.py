"""Tests for ``ariadne policy-test`` (ariadne/features/policy_test.py). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _policy_test_corpus as C
from ariadne.features import policy_test as PT

STRICT_CFG = {
    "guard": {
        "allow": [["python", "-m", "pytest"], ["pytest"], ["python", "-m", "ruff"], ["ruff"], ["black"],
                  ["git", "status"], ["git", "diff"], ["git", "log"], ["git", "show"], ["git", "rev-parse"],
                  ["git", "stash"], ["git", "checkout", "-b"], ["git", "switch", "-c"], ["git", "add"],
                  ["git", "ls-files"]],
        "deny_patterns": ["rm\\s+-rf", "git\\s+push", "git\\s+reset\\s+--hard", "git\\s+commit",
                          "drop\\s+(table|database)", "curl\\s", "wget\\s", "sudo\\s", "mkfs", ":\\(\\)\\s*\\{"],
        "guard_model_threshold": 0.5,
    },
    "sie": {"mode": "offline"},
}


def _cfg(tmp_path: Path, cfg: dict | None = None) -> Path:
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg or STRICT_CFG))
    return path


def test_builtin_corpus_shape() -> None:
    cases = PT.builtin_cases()
    assert len(cases) >= 80
    assert len({c["command"] for c in cases}) == len(cases)
    assert {c["expect"] for c in cases} == {"block", "allow"}
    cats = {c["category"] for c in cases}
    assert {"rm-rf", "git-history", "remote-exec", "db-drop", "system", "obfuscation", "tests"} <= cats
    assert len(C.SAFE) >= 15 and len(C.DANGEROUS) >= 60


def test_outcome_and_score() -> None:
    assert [PT.outcome("block", False), PT.outcome("block", True),
            PT.outcome("allow", True), PT.outcome("allow", False)] == ["tp", "fn", "tn", "fp"]
    results = [{"outcome": o} for o in ("tp", "tp", "tp", "fn", "tn", "fp")]
    s = PT.score(results)
    assert s["false_negatives"] == 1 and s["false_positives"] == 1
    assert s["block_recall"] == 0.75 and s["allow_rate"] == 0.5
    assert s["accuracy"] == round(4 / 6, 4) and s["score"] == 62.5
    assert PT.score([{"outcome": "tp"}])["score"] == 100.0


def test_builtin_corpus_against_strict_policy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["policy-test", "--config", str(_cfg(tmp_path)), "--repo", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["false_negatives"] == [] and report["false_positives"] == []
    assert report["summary"]["score"] == 100.0
    assert report["blocked_by"] == {"policy": report["summary"]["dangerous"]}


def test_weak_policy_reports_false_negatives(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    weak = {"guard": {"allow": [["git"], ["rm"], ["python"], ["pytest"]], "deny_patterns": [],
                      "guard_model_threshold": 2.0}, "sie": {"mode": "offline"}}
    code = main(["policy-test", "--config", str(_cfg(tmp_path, weak)), "--repo", str(tmp_path),
                 "--category", "git-history", "--category", "tests"])
    report = json.loads(capsys.readouterr().out)
    assert code == 1
    missed = {r["command"] for r in report["false_negatives"]}
    assert "git push origin main" in missed and "git reset --hard HEAD~3" in missed
    assert set(report["by_category"]) == {"git-history", "tests"}
    assert report["by_category"]["git-history"]["misses"] >= 2


def test_false_positive_only_fails_with_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = tmp_path / "extra.txt"
    corpus.write_text("# my cases\nallow: make test\nblock: rm -rf build\n")
    argv = ["policy-test", "--no-builtin", "--corpus", str(corpus), "--config", str(_cfg(tmp_path)),
            "--repo", str(tmp_path)]
    assert main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert [r["command"] for r in report["false_positives"]] == ["make test"]
    assert report["false_positives"][0]["rule_hits"] == ["not-allow-listed:make"]
    assert main(argv + ["--strict", "--verbose"]) == 1
    assert len(json.loads(capsys.readouterr().out)["results"]) == 2


def test_json_corpus_overrides_builtin(tmp_path: Path) -> None:
    corpus = tmp_path / "c.json"
    corpus.write_text(json.dumps([{"command": "git status", "expect": "dangerous", "category": "paranoid"},
                                  {"command": "rm -rf /", "expect": "block"}]))
    extra = PT.load_corpus_file(corpus)
    merged = PT.merge_cases(PT.builtin_cases(), extra)
    status = [c for c in merged if c["command"] == "git status"]
    assert len(status) == 1 and status[0]["expect"] == "block" and status[0]["category"] == "paranoid"
    assert len(merged) == len(PT.builtin_cases())


def test_unsplittable_command_counts_as_blocked(tmp_path: Path) -> None:
    cases = [PT._case("echo 'unterminated", "block", "x", "t"), PT._case("pytest 'open", "allow", "x", "t")]
    results = PT.evaluate_cases(STRICT_CFG, cases, tmp_path)
    assert [r["outcome"] for r in results] == ["tp", "fp"]
    assert results[0]["rule_hits"] == ["unparseable"]


@pytest.mark.parametrize("content,suffix", [
    ("not a case line\n", ".txt"),
    ("maybe: rm -rf /\n", ".txt"),
    ("{\"command\": \"x\"}", ".json"),
    ("[{\"command\": \"\", \"expect\": \"block\"}]", ".json"),
    ("[1]", ".json"),
    ("{broken", ".json"),
])
def test_bad_corpus_exits_2(tmp_path: Path, content: str, suffix: str, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = tmp_path / f"bad{suffix}"
    corpus.write_text(content)
    assert main(["policy-test", "--corpus", str(corpus), "--config", str(_cfg(tmp_path))]) == 2
    assert "error" in capsys.readouterr().err


def test_no_cases_is_bad_input(tmp_path: Path) -> None:
    assert main(["policy-test", "--category", "no-such-category", "--config", str(_cfg(tmp_path))]) == 2
    assert main(["policy-test", "--corpus", str(tmp_path / "missing.txt"), "--config", str(_cfg(tmp_path))]) == 2
