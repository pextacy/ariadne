"""Tests for the owners feature (ariadne/features/owners_map.py)."""
from __future__ import annotations

import json
from pathlib import Path

from ariadne.cli import main
from ariadne.extract.schemas import parse_codeowners
from ariadne.features import owners_map as om

CODEOWNERS = """# global
*            @core
/pkg/auth.py @security @core
docs/        @writers
pkg/vendor/*
"""


def _site(path: str, line: int, risk: str = "medium", status: str = "pending") -> dict:
    return {"id": f"{path}#{line}", "path": path, "line": line, "snippet": "requests.get(u)", "risk": risk,
            "status": status, "tags": []}


SITES = [
    _site("pkg/auth.py", 3, "high"),
    _site("pkg/api.py", 10, "low"),
    _site("pkg/api.py", 20, "medium"),
    _site("pkg/vendor/lib.py", 5, "high"),
    _site("docs/conf.py", 1, "low"),
]
BATCHES = [
    {"id": "b01", "risk": "low", "site_ids": ["pkg/api.py#10", "docs/conf.py#1"], "status": "kept"},
    {"id": "b02", "risk": "medium", "site_ids": ["pkg/api.py#20"], "status": "skipped"},
    {"id": "b03", "risk": "high", "site_ids": ["pkg/auth.py#3"], "status": "pending"},
]


def _run(tmp_path: Path, codeowners_at: str | None = ".github/CODEOWNERS") -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    if codeowners_at:
        (repo / codeowners_at).parent.mkdir(parents=True, exist_ok=True)
        (repo / codeowners_at).write_text(CODEOWNERS)
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(SITES))
    (run / "plan.json").write_text(json.dumps({"spec": {"id": "req"}, "batches": BATCHES}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def test_deciding_rule_last_match_wins():
    rules = parse_codeowners(CODEOWNERS)
    assert om.deciding_rule("pkg/auth.py", rules).owners == ("@security", "@core")
    assert om.deciding_rule("pkg/api.py", rules).pattern == "*"
    vendor = om.deciding_rule("pkg/vendor/lib.py", rules)
    assert vendor.pattern == "pkg/vendor/*" and vendor.owners == ()  # ownerless rule clears ownership
    assert om.deciding_rule("x.py", []) is None


def test_map_sites_records_rule():
    rows = om.map_sites(SITES, parse_codeowners(CODEOWNERS))
    by = {r["id"]: r for r in rows}
    assert by["pkg/auth.py#3"]["owners"] == ["@security", "@core"]
    assert by["pkg/auth.py#3"]["rule"] == {"pattern": "/pkg/auth.py", "line": 3}
    assert by["docs/conf.py#1"]["owners"] == ["@writers"]
    assert by["pkg/vendor/lib.py#5"]["owners"] == []


def test_group_by_owner_shared_batches():
    rows = om.map_sites(SITES, parse_codeowners(CODEOWNERS))
    groups = {g["owner"]: g for g in om.group_by_owner(rows, BATCHES, 100)}
    assert set(groups) == {"@core", "@security", "@writers", om.UNOWNED}
    core = groups["@core"]
    assert core["n_sites"] == 3 and core["by_risk"] == {"high": 1, "medium": 1, "low": 1}
    b01 = next(b for b in core["batches"] if b["id"] == "b01")
    assert b01["shared"] and b01["co_owners"] == ["@writers"]
    b03 = next(b for b in groups["@security"]["batches"] if b["id"] == "b03")
    assert b03["shared"] and b03["co_owners"] == ["@core"]
    assert groups[om.UNOWNED]["batches"] == []  # the vendor site is in no batch
    assert core["sites"][0]["risk"] == "high"  # highest risk first


def test_group_cap_truncates():
    rows = om.map_sites(SITES, parse_codeowners(CODEOWNERS))
    core = next(g for g in om.group_by_owner(rows, BATCHES, 1) if g["owner"] == "@core")
    assert len(core["sites"]) == 1 and core["truncated"]


def test_report_flags_unowned_high(tmp_path):
    run = _run(tmp_path)
    report = om.build_report({}, run, None, None, None, dict(om.DEFAULTS))
    assert report["codeowners"].endswith(".github/CODEOWNERS") and report["n_rules"] == 4
    assert [r["id"] for r in report["unowned_high_risk"]] == ["pkg/vendor/lib.py#5"]
    assert report["unowned_files"] == ["pkg/vendor/lib.py"] and not report["ok"]
    assert report["owners"][-1]["owner"] == om.UNOWNED


def test_lookup_order_root_and_docs(tmp_path):
    run = _run(tmp_path, codeowners_at="docs/CODEOWNERS")
    report = om.build_report({}, run, None, None, None, dict(om.DEFAULTS))
    assert report["codeowners"].endswith("docs/CODEOWNERS")
    (tmp_path / "repo" / "CODEOWNERS").write_text("* @root-team\n")
    report = om.build_report({}, run, None, None, None, dict(om.DEFAULTS))
    assert report["codeowners"].endswith("repo/CODEOWNERS") and report["n_owners"] == 1


def test_no_codeowners_everything_unowned(tmp_path):
    run = _run(tmp_path, codeowners_at=None)
    report = om.build_report({}, run, None, None, None, dict(om.DEFAULTS))
    assert report["codeowners"] is None and report["n_unowned"] == len(SITES)
    assert any("no CODEOWNERS" in n for n in report["notes"])
    assert len(report["unowned_high_risk"]) == 2


def test_cli_explicit_codeowners_and_fail_flag(tmp_path, capsys):
    run = _run(tmp_path, codeowners_at=None)
    co = tmp_path / "CO"
    co.write_text(CODEOWNERS)
    assert main(["owners", "--run", str(run), "--codeowners", str(co)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["codeowners"] == str(co) and out["n_owned"] == 4
    assert main(["owners", "--run", str(run), "--codeowners", str(co), "--fail-unowned-high"]) == 1
    capsys.readouterr()
    assert main(["owners", "--run", str(run), "--codeowners", str(co), "--fail-unowned-high",
                 "--risk-level", "low"]) == 0


def test_cli_markdown(tmp_path, capsys):
    run = _run(tmp_path)
    out_file = tmp_path / "o" / "owners.md"
    assert main(["owners", "--run", str(run), "--format", "md", "--out", str(out_file)]) == 0
    text = capsys.readouterr().out
    assert "| owner | sites |" in text and "@security" in text and "b03*" in text
    assert "pkg/vendor/lib.py:5" in text and out_file.read_text().strip() == text.strip()


def test_cli_bad_input(tmp_path, capsys):
    run = _run(tmp_path)
    assert main(["owners", "--run", str(run), "--codeowners", str(tmp_path / "nope")]) == 2
    assert "CODEOWNERS file not found" in capsys.readouterr().err
    assert main(["owners"]) == 2
    assert main(["owners", "--run", str(run), "--spec", str(tmp_path / "s.json")]) == 2


def test_scan_mode(tmp_path, capsys):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_text("import requests\n\ndef f():\n    return requests.get('u')\n")
    (repo / "CODEOWNERS").write_text("pkg/ @pkg-team\n")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"id": "req", "title": "t", "description": "d", "source_api": ["requests.get"],
                                "target_api": ["httpx.get"]}))
    assert main(["owners", "--repo", str(repo), "--spec", str(spec)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "scan" and out["owners"][0]["owner"] == "@pkg-team" and out["n_unowned"] == 0
