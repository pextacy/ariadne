"""Tests for ariadne.features.risk_override (policy-based risk overrides)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features.risk_override import (
    apply_rules,
    glob_to_regex,
    parse_rules,
    site_symbol,
    unmatched_rules,
)


def _site(path: str, symbol: str, line: int, *, risk: str = "medium", score: float = 0.5,
          status: str = "pending", tags: list[str] | None = None) -> dict[str, Any]:
    chunk = f"{path}::{symbol}::1"
    return {"id": f"{chunk}#{line}", "chunk_id": chunk, "path": path, "line": line, "snippet": "x = 1",
            "facts": {}, "confirmed_by": ["ast"], "risk": risk, "risk_score": score,
            "tags": tags or [], "risk_source": "offline-heuristic", "status": status, "skip_reason": ""}


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    sites = [
        _site("pkg/login.py", "login", 10, risk="low", score=0.2),
        _site("pkg/billing/charge.py", "Charge.create", 5),
        _site("pkg/tests/test_api.py", "test_get", 3, risk="high", score=0.9),
        _site("pyproject.toml", "project", 14, status="applied"),
    ]
    (run / "sites.json").write_text(json.dumps(sites), encoding="utf-8")
    return run


def _rules_file(tmp_path: Path, rules: Any) -> Path:
    p = tmp_path / "rules.json"
    p.write_text(json.dumps(rules), encoding="utf-8")
    return p


def _parse(rules: list[dict[str, Any]]):
    parsed, errors, _ = parse_rules(rules)
    assert errors == []
    return parsed


@pytest.mark.parametrize(("glob", "path", "ok"), [
    ("*.py", "pkg/deep/a.py", True),             # no slash: basename anywhere
    ("pkg/*.py", "pkg/a.py", True),
    ("pkg/*.py", "pkg/sub/a.py", False),         # * does not cross /
    ("pkg/**/*.py", "pkg/a.py", True),           # ** matches zero dirs
    ("pkg/**/*.py", "pkg/x/y/a.py", True),
    ("**/tests/**", "a/tests/b/c.py", True),
    ("pkg/[ab].py", "pkg/b.py", True),
    ("pkg/[!ab].py", "pkg/b.py", False),
    ("login.py", "pkg/login.pyc", False),
])
def test_glob_semantics(glob: str, path: str, ok: bool) -> None:
    assert bool(glob_to_regex(glob).match(path)) is ok


def test_site_symbol() -> None:
    assert site_symbol(_site("a/b.py", "Client.get", 3)) == "Client.get"
    assert site_symbol(_site("a/b.py", "<module>", 3)) == "<module>"
    assert site_symbol({"path": "x.py", "chunk_id": ""}) == ""


def test_validation_reports_all_errors() -> None:
    rules, errors, warnings = parse_rules([
        {"glob": "*.py"},                                                  # no reason
        {"glob": "*.py", "reason": "r", "min_risk": "huge"},
        {"glob": "*.py", "reason": "r", "min_risk": "low", "set_risk": "high"},
        {"glob": "*.py", "reason": "r", "symbol_regex": "("},
        {"id": "a", "glob": "*.py", "reason": "r", "add_tags": "auth"},
        {"id": "b", "glob": "*.py", "reason": "r", "skip": "yes"},
        {"id": "c", "glob": "*.py", "reason": "r", "min_risk": "high", "colour": 1},
        {"id": "c", "glob": "*.py", "reason": "r", "min_risk": "high"},
        "not a rule",
        {"id": "noop", "glob": "*.py", "reason": "r"},
    ])
    joined = "\n".join(errors)
    for needle in ("reason is required", "min_risk must be one of", "not both", "symbol_regex",
                   "add_tags must be", "skip must be", "duplicate id 'c'", "must be an object"):
        assert needle in joined
    assert [r.id for r in rules] == ["c", "noop"]
    assert any("unknown key 'colour'" in w for w in warnings)
    assert any("has no effect" in w for w in warnings)


def test_rules_document_shape() -> None:
    assert parse_rules({"rules": []})[1] == []
    assert "no rules" in parse_rules([])[2][0]
    assert parse_rules({"items": []})[1]


def test_risk_only_raised_unless_set_explicitly(run_dir: Path) -> None:
    sites = json.loads((run_dir / "sites.json").read_text())
    rules = _parse([
        {"id": "floor", "glob": "**", "min_risk": "medium", "reason": "baseline"},
        {"id": "tests", "glob": "**/tests/**", "set_risk": "low", "reason": "test code"},
    ])
    out, audit, stats = apply_rules(sites, rules)
    by_path = {s["path"]: s for s in out}
    assert by_path["pkg/login.py"]["risk"] == "medium"
    assert by_path["pkg/login.py"]["risk_score"] == 0.5
    assert by_path["pkg/tests/test_api.py"]["risk"] == "low"           # explicit set lowers
    assert by_path["pkg/tests/test_api.py"]["risk_score"] == 0.49
    assert by_path["pkg/billing/charge.py"]["risk"] == "medium"       # min_risk never lowers
    assert stats["floor"] == {"matched": 4, "changed": 1}
    assert {e["rule"] for e in audit} == {"floor", "tests"}
    login = by_path["pkg/login.py"]
    assert login["risk_source"] == "offline-heuristic+policy"
    assert login["facts"]["risk_override"] == {"original_risk": "low", "rules": ["floor"]}
    assert sites[0]["risk"] == "low"                                  # input untouched


def test_symbol_regex_tags_and_stop(run_dir: Path) -> None:
    sites = json.loads((run_dir / "sites.json").read_text())
    rules = _parse([
        {"id": "money", "glob": "pkg/billing/*.py", "symbol_regex": r"\.create$", "min_risk": "high",
         "add_tags": ["touches-money", "touches-money"], "stop": True, "reason": "charges cards"},
        {"id": "after", "glob": "**", "add_tags": ["reviewed"], "reason": "all"},
        {"id": "nomatch", "glob": "pkg/billing/*.py", "symbol_regex": "^refund", "min_risk": "high",
         "reason": "x"},
    ])
    out, _, stats = apply_rules(sites, rules)
    charge = next(s for s in out if s["path"] == "pkg/billing/charge.py")
    assert charge["risk"] == "high" and charge["risk_score"] == 0.85
    assert charge["tags"] == ["touches-money"]                         # stop: 'after' not applied
    assert all("reviewed" in s["tags"] for s in out if s is not charge)
    assert stats["nomatch"]["matched"] == 0
    assert unmatched_rules(sites, rules) == ["nomatch"]


def test_skip_only_pending_and_lowering_disabled(run_dir: Path) -> None:
    sites = json.loads((run_dir / "sites.json").read_text())
    rules = _parse([
        {"id": "skip-all", "glob": "**", "skip": True, "reason": "frozen"},
        {"id": "lower", "glob": "**/tests/**", "set_risk": "low", "reason": "tests"},
    ])
    out, audit, _ = apply_rules(sites, rules, allow_lowering=False)
    by_path = {s["path"]: s for s in out}
    assert by_path["pkg/login.py"]["status"] == "skipped"
    assert by_path["pkg/login.py"]["skip_reason"] == "policy skip-all: frozen"
    assert by_path["pyproject.toml"]["status"] == "applied"
    assert by_path["pkg/tests/test_api.py"]["risk"] == "high"
    notes = {(e["rule"], e["path"]): e["changes"] for e in audit}
    assert "skip_ignored" in notes[("skip-all", "pyproject.toml")]
    assert "refused" in notes[("lower", "pkg/tests/test_api.py")]
    again, audit2, _ = apply_rules(out, rules[:1])                     # idempotent skip
    assert again[0]["status"] == "skipped" and not any(e["path"] == "pkg/login.py" for e in audit2)


def test_cli_apply_writes_outputs(run_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rules = _rules_file(tmp_path, {"rules": [
        {"id": "auth", "glob": "login.py", "min_risk": "high", "add_tags": ["touches-auth"],
         "reason": "token sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdef handled here"}]})
    out_dir = tmp_path / "out"
    before = (run_dir / "sites.json").read_text()
    assert main(["risk-override", "--run", str(run_dir), "--rules", str(rules), "--out-dir", str(out_dir)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_changed_sites"] == 1
    assert summary["risk_before"]["high"] == 1 and summary["risk_after"]["high"] == 2
    assert (run_dir / "sites.json").read_text() == before
    new_sites = json.loads((out_dir / "sites.overridden.json").read_text())
    assert next(s for s in new_sites if s["path"] == "pkg/login.py")["tags"] == ["touches-auth"]
    audit_text = (out_dir / "risk_overrides.audit.json").read_text()
    assert json.loads(audit_text)["n_entries"] == 1
    assert "sk-ant-api03-ABCDEF" not in audit_text


def test_cli_default_out_dir_is_run(run_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rules = _rules_file(tmp_path, [{"glob": "*.toml", "add_tags": ["config"], "reason": "cfg"}])
    assert main(["risk-override", "--run", str(run_dir), "--rules", str(rules)]) == 0
    capsys.readouterr()
    assert (run_dir / "sites.overridden.json").is_file()
    assert (run_dir / "risk_overrides.audit.json").is_file()


def test_cli_check(run_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = _rules_file(tmp_path, [{"id": "dead", "glob": "nope/*.py", "min_risk": "high", "reason": "x"}])
    assert main(["risk-override", "--check", "--rules", str(good), "--run", str(run_dir)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["unmatched_rules"] == ["dead"]
    bad = _rules_file(tmp_path, [{"glob": "*.py", "min_risk": "extreme", "reason": "x"}])
    assert main(["risk-override", "--check", "--rules", str(bad)]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_cli_bad_input(run_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = _rules_file(tmp_path, [{"glob": "*.py"}])
    assert main(["risk-override", "--run", str(run_dir), "--rules", str(bad)]) == 2
    assert "invalid rules file" in capsys.readouterr().err
    good = _rules_file(tmp_path, [{"glob": "*.py", "min_risk": "high", "reason": "x"}])
    assert main(["risk-override", "--rules", str(good)]) == 2                       # no --run
    assert main(["risk-override", "--run", str(tmp_path / "missing"), "--rules", str(good)]) == 2
    (tmp_path / "broken.json").write_text("{not json")
    assert main(["risk-override", "--check", "--rules", str(tmp_path / "broken.json")]) == 2
    (run_dir / "sites.json").write_text(json.dumps([{"id": "x", "path": "a.py", "risk": "extreme"}]))
    assert main(["risk-override", "--run", str(run_dir), "--rules", str(good)]) == 2
    assert "unknown risk" in capsys.readouterr().err


def test_cli_refuses_unsafe_output_names(run_dir: Path, tmp_path: Path) -> None:
    # regression: only output_name == sites.json was refused; audit_name=sites.json or a "../" name
    # overwrote the run's sites or wrote outside --out-dir
    rules = _rules_file(tmp_path, [{"glob": "*.py", "add_tags": ["x"], "reason": "r"}])
    before = (run_dir / "sites.json").read_text()
    for setting in ("features.risk-override.audit_name=sites.json", "features.risk-override.output_name=../esc.json",
                    "features.risk-override.output_name=plan.json"):
        assert main(["risk-override", "--run", str(run_dir), "--rules", str(rules), "--set", setting]) == 2
    assert (run_dir / "sites.json").read_text() == before and not (run_dir.parent / "esc.json").exists()
