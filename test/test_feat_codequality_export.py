"""Tests for the ``codequality`` command (ariadne/features/codequality_export.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import codequality_export as cq
from ariadne.features._codequality_export_findings import Finding, fingerprints, from_residue, from_sites

SPEC = {
    "id": "requests-to-httpx",
    "title": "requests to httpx",
    "description": "Replace requests with httpx.",
    "source_api": ["requests.get", "requests.Session"],
    "target_api": ["httpx.get", "httpx.Client"],
}


def _site(path: str, line: int, snippet: str, *, api: str = "", risk: str = "medium", status: str = "skipped",
          kind: str = "call", skip: str = "") -> dict[str, Any]:
    return {"id": f"{path}::f::1#{line}", "chunk_id": f"{path}::f::1", "path": path, "line": line,
            "snippet": snippet, "facts": {"api": api, "usage_kind": kind}, "confirmed_by": ["ast"],
            "risk": risk, "risk_score": 0.5, "tags": [], "risk_source": "offline-heuristic",
            "status": status, "skip_reason": skip}


SITES = [
    _site("pkg/api.py", 1, "import requests", risk="low", status="applied", kind="import"),
    _site("pkg/api.py", 4, "    return requests.get(url)", api="requests.get", risk="high", skip="tests failed"),
    _site("pkg/client.py", 2, "    s = requests.Session()", api="requests.Session"),
]


def _run(tmp_path: Path, sites: list[dict[str, Any]] = SITES) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": [], "planner": "offline-rules"}))
    return run


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "api.py").write_text("import requests\n\n\ndef f(url):\n    return requests.get(url)\n")
    (repo / "pkg" / "clean.py").write_text("import json\n")
    return repo


def _spec_file(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    return p


def test_sites_become_issues_with_severity_from_risk(tmp_path: Path) -> None:
    findings, ctx = from_sites(_run(tmp_path))
    issues = cq.build_issues(findings, dict(cq.DEFAULTS))
    assert ctx["spec"] == "requests-to-httpx"
    assert [i["severity"] for i in issues] == ["minor", "critical", "major"]
    assert issues[1]["check_name"] == "ariadne/requests.get"
    assert issues[1]["location"] == {"path": "pkg/api.py", "lines": {"begin": 4}}
    assert "migrate to httpx.get" in issues[1]["description"] and "tests failed" in issues[1]["description"]
    assert cq.validate_issues(issues) == []


def test_fingerprint_ignores_line_moves_but_not_text() -> None:
    a = Finding("p.py", 3, "requests.get", "requests.get(u)", "high", "call", "skipped", "m", "c", "sites")
    moved = Finding("p.py", 40, "requests.get", "requests.get(u)", "high", "call", "skipped", "m", "c", "sites")
    other = Finding("p.py", 3, "requests.get", "requests.get(v)", "high", "call", "skipped", "m", "c", "sites")
    assert fingerprints([a]) == fingerprints([moved])
    assert fingerprints([a]) != fingerprints([other])
    assert len(fingerprints([a])[0]) == 64


def test_duplicate_lines_get_distinct_fingerprints(tmp_path: Path) -> None:
    sites = [_site("a.py", 1, "requests.get(x)", api="requests.get"),
             _site("a.py", 9, "requests.get(x)", api="requests.get")]
    issues = cq.build_issues(from_sites(_run(tmp_path, sites))[0], dict(cq.DEFAULTS))
    assert issues[0]["fingerprint"] != issues[1]["fingerprint"]
    assert cq.validate_issues(issues) == []


def test_filters_by_status_and_min_risk(tmp_path: Path) -> None:
    run = _run(tmp_path)
    assert len(from_sites(run, statuses=["applied"])[0]) == 1
    assert [f.risk for f in from_sites(run, min_risk="medium")[0]] == ["high", "medium"]


def test_residue_scan_findings(tmp_path: Path) -> None:
    findings, ctx = from_residue(_repo(tmp_path), _spec_file(tmp_path), None, {})
    assert ctx["source"] == "residue" and ctx["residue_ok"] is False
    assert {f.path for f in findings} == {"pkg/api.py"}
    call = next(f for f in findings if f.kind == "call")
    assert call.line == 5 and call.risk == "high" and call.check_name == "ariadne/residue/call"


def test_validate_issues_catches_bad_fields() -> None:
    bad = [{"description": "", "check_name": "x", "fingerprint": "f", "severity": "huge",
            "location": {"path": "/abs.py", "lines": {"begin": 0}}},
           {"description": "d", "check_name": "x", "fingerprint": "f", "severity": "minor",
            "location": {"path": "a.py", "lines": {"begin": 1}}}]
    errs = cq.validate_issues(bad)
    assert any("description" in e for e in errs)
    assert any("severity" in e for e in errs)
    assert any("repo-relative" in e for e in errs)
    assert any("begin" in e for e in errs)
    assert any("duplicate fingerprint" in e for e in errs)
    assert cq.validate_issues({}) == ["report: must be a JSON array"]


def test_bad_severity_map_is_rejected() -> None:
    with pytest.raises(ValueError, match="severity"):
        cq.severity("high", {"high": "fatal"})


def test_secrets_in_snippets_are_redacted(tmp_path: Path) -> None:
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    sites = [_site("a.py", 2, f'requests.get(u, headers={{"Authorization": "token {secret}"}})', api="requests.get")]
    issues = cq.build_issues(from_sites(_run(tmp_path, sites))[0], dict(cq.DEFAULTS))
    assert secret not in json.dumps(issues)


def test_cli_stdout_and_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run(tmp_path)
    assert main(["codequality", "--run", str(run)]) == 0
    issues = json.loads(capsys.readouterr().out)
    assert len(issues) == 3
    out = tmp_path / "o" / "gl-code-quality-report.json"
    assert main(["codequality", "--run", str(run), "--out", str(out), "--check"]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_issues"] == 3 and summary["severities"]["critical"] == 1
    assert json.loads(out.read_text()) == issues


def test_cli_residue_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, spec = _repo(tmp_path), _spec_file(tmp_path)
    assert main(["codequality", "--repo", str(repo), "--spec", str(spec), "--min-risk", "high"]) == 0
    issues = json.loads(capsys.readouterr().out)
    assert issues and all(i["severity"] == "critical" for i in issues)
    assert main(["codequality"]) == 2
    assert "--run is required" in capsys.readouterr().err
    assert main(["codequality", "--run", str(tmp_path / "nope")]) == 2
    assert main(["codequality", "--repo", str(repo), "--spec", str(spec), "--status", "applied"]) == 2
