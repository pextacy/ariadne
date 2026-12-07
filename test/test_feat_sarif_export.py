"""Tests for the ``sarif`` command (ariadne/features/sarif_export.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import sarif_export as sx

SPEC = {
    "id": "requests-to-httpx",
    "title": "requests to httpx",
    "description": "Replace requests with httpx.",
    "source_api": ["requests.get", "requests.Session", "requests.Response"],
    "target_api": ["httpx.get", "httpx.Client", "httpx.Response"],
}


def _site(path: str, line: int, snippet: str, *, api: str = "", ast_api: str = "", kind: str = "call",
          risk: str = "medium", status: str = "skipped", skip: str = "", tags: list[str] | None = None) -> dict[str, Any]:
    return {
        "id": f"{path}::f::1#{line}", "chunk_id": f"{path}::f::1", "path": path, "line": line, "snippet": snippet,
        "facts": {"api": api, "ast_api": ast_api, "usage_kind": kind}, "confirmed_by": ["ast"],
        "risk": risk, "risk_score": 0.5, "tags": tags or ["pure-refactor"], "risk_source": "offline-heuristic",
        "status": status, "skip_reason": skip,
    }


SITES = [
    _site("pkg/api.py", 3, "import requests", ast_api="requests.get", kind="import", risk="low", status="applied"),
    _site("pkg/api.py", 10, "    r = requests.get(url)", api="requests.get", risk="high", tags=["touches-auth"],
          skip="tests failed"),
    _site("pkg/client.py", 5, "from requests import Session", kind="import", risk="low"),
    _site("pkg/client.py", 9, "    s: Session", ast_api="requests.Session", kind="reference"),
    _site("pyproject.toml", 7, '  "requests>=2",', kind="config", risk="low", status="rolled_back"),
]


def _run_dir(tmp_path: Path, sites: list[dict[str, Any]] = SITES, *, spec_in: str = "plan.json",
             events: bool = True) -> Path:
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "sites.json").write_text(json.dumps(sites))
    (run / spec_in).write_text(json.dumps({"spec": SPEC, "batches": [], "planner": "offline-rules"}))
    (run / "summary.json").write_text(json.dumps({"repo": str(tmp_path / "repo"), "dry_run": False,
                                                  "sie_mode": "offline", "planner": "offline-rules"}))
    if events:
        (run / "events.jsonl").write_text(
            json.dumps({"ts": 1_700_000_000.0, "event": "pipeline.start", "dry_run": False}) + "\n"
            + "not json\n"
            + json.dumps({"ts": 1_700_000_010.5, "event": "pipeline.done", "ok": True, "total_s": 10.5}) + "\n")
    return run


def test_build_sarif_has_required_fields_and_is_valid(tmp_path: Path) -> None:
    doc = sx.build_sarif(_run_dir(tmp_path))
    assert sx.validate_sarif(doc) == []
    assert doc["version"] == "2.1.0" and doc["$schema"].endswith("sarif-2.1.0.json")
    run = doc["runs"][0]
    assert run["tool"]["driver"]["name"] == "Ariadne"
    assert len(run["results"]) == len(SITES)
    for res in run["results"]:
        assert res["message"]["text"]
        rule = run["tool"]["driver"]["rules"][res["ruleIndex"]]
        assert rule["id"] == res["ruleId"]
        loc = res["locations"][0]["physicalLocation"]
        assert loc["artifactLocation"]["uriBaseId"] == "SRCROOT"
        assert loc["region"]["startLine"] >= 1
    assert run["originalUriBaseIds"]["SRCROOT"]["uri"].startswith("file://")
    assert run["originalUriBaseIds"]["SRCROOT"]["uri"].endswith("/")


def test_one_rule_per_source_symbol_and_symbol_resolution(tmp_path: Path) -> None:
    run = sx.build_sarif(_run_dir(tmp_path))["runs"][0]
    ids = [r["id"] for r in run["tool"]["driver"]["rules"]]
    assert ids == ["requests.get", "requests.Session", "requests.Response", "requests"]
    by_line = {(r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"],
                r["locations"][0]["physicalLocation"]["region"]["startLine"]): r["ruleId"] for r in run["results"]}
    assert by_line[("pkg/api.py", 3)] == "requests"          # bare import -> module rule, not ast_api
    assert by_line[("pkg/api.py", 10)] == "requests.get"
    assert by_line[("pkg/client.py", 5)] == "requests.Session"  # from-import parsed
    assert by_line[("pkg/client.py", 9)] == "requests.Session"  # ast_api for references
    assert by_line[("pyproject.toml", 7)] == "requests"
    session = run["tool"]["driver"]["rules"][1]
    assert "httpx.Client" in session["shortDescription"]["text"]
    assert session["properties"]["target_api"] == "httpx.Client"


def test_levels_follow_risk_and_rule_default_is_strongest(tmp_path: Path) -> None:
    run = sx.build_sarif(_run_dir(tmp_path))["runs"][0]
    levels = {r["properties"]["risk"]: r["level"] for r in run["results"]}
    assert levels == {"high": "error", "medium": "warning", "low": "note"}
    rules = {r["id"]: r["defaultConfiguration"]["level"] for r in run["tool"]["driver"]["rules"]}
    assert rules["requests.get"] == "error"
    assert rules["requests.Session"] == "warning"  # medium beats low
    assert rules["requests"] == "note"


def test_properties_carry_tags_status_and_skip_reason(tmp_path: Path) -> None:
    run = sx.build_sarif(_run_dir(tmp_path))["runs"][0]
    high = next(r for r in run["results"] if r["level"] == "error")
    assert high["properties"]["tags"] == ["touches-auth"]
    assert high["properties"]["status"] == "skipped"
    assert high["properties"]["skipReason"] == "tests failed"
    assert "tests failed" in high["message"]["text"]
    assert high["partialFingerprints"]["ariadneSite/v1"]


def test_invocation_from_events_and_summary(tmp_path: Path) -> None:
    inv = sx.build_sarif(_run_dir(tmp_path))["runs"][0]["invocations"][0]
    assert inv["executionSuccessful"] is True
    assert inv["startTimeUtc"] == "2023-11-14T22:13:20.000Z"
    assert inv["endTimeUtc"] == "2023-11-14T22:13:30.500Z"
    assert inv["properties"]["sieMode"] == "offline" and inv["properties"]["totalSeconds"] == 10.5


def test_invocation_without_events_and_spec_from_report(tmp_path: Path) -> None:
    doc = sx.build_sarif(_run_dir(tmp_path, spec_in="report.json", events=False))
    run = doc["runs"][0]
    assert run["invocations"][0]["executionSuccessful"] is True
    assert "startTimeUtc" not in run["invocations"][0]
    assert run["automationDetails"]["id"] == "ariadne/requests-to-httpx/run"
    assert sx.validate_sarif(doc) == []


def test_filters_by_status_and_min_risk(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    only = sx.build_sarif(run_dir, statuses=["skipped"], min_risk="medium")["runs"][0]
    assert [r["properties"]["risk"] for r in only["results"]] == ["high", "medium"]
    assert {a["location"]["uri"] for a in only["artifacts"]} == {"pkg/api.py", "pkg/client.py"}
    assert only["properties"]["nSites"] == len(SITES) and only["properties"]["nExported"] == 2


def test_fingerprints_unique_for_duplicate_lines_and_stable(tmp_path: Path) -> None:
    dup = [_site("a.py", 1, "requests.get(x)", api="requests.get"), _site("a.py", 2, "requests.get(x)", api="requests.get")]
    run_a = sx.build_sarif(_run_dir(tmp_path / "a", dup))["runs"][0]
    moved = [{**s, "line": s["line"] + 5} for s in dup]
    run_b = sx.build_sarif(_run_dir(tmp_path / "b", moved))["runs"][0]
    fp_a = [r["partialFingerprints"]["ariadneSite/v1"] for r in run_a["results"]]
    fp_b = [r["partialFingerprints"]["ariadneSite/v1"] for r in run_b["results"]]
    assert len(set(fp_a)) == 2 and fp_a == fp_b


def test_secrets_are_redacted(tmp_path: Path) -> None:
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    sites = [_site("cfg.py", 4, f'requests.get(u, headers={{"Authorization": "token {secret}"}})',
                   api="requests.get", skip=f"leaked {secret}")]
    text = json.dumps(sx.build_sarif(_run_dir(tmp_path, sites)))
    assert secret not in text


def test_no_snippets_option_and_bad_line(tmp_path: Path) -> None:
    sites = [_site("a.py", 0, "requests.get(x)", api="requests.get"), _site("b.py", 2, "requests.get(y)", api="requests.get")]
    run = sx.build_sarif(_run_dir(tmp_path, sites), opts={"include_snippets": False})["runs"][0]
    assert "region" not in run["results"][0]["locations"][0]["physicalLocation"]
    assert "snippet" not in run["results"][1]["locations"][0]["physicalLocation"]["region"]


def test_validate_sarif_reports_problems() -> None:
    assert sx.validate_sarif([]) == ["log: not a JSON object"]
    bad = {"version": "2.0", "runs": [{"tool": {"driver": {"rules": [{"id": "x"}, {"id": "x"}]}},
                                       "invocations": [{}],
                                       "results": [{"ruleId": "y", "ruleIndex": 5, "level": "fatal",
                                                    "locations": [{"physicalLocation": {
                                                        "artifactLocation": {}, "region": {"startLine": 0}}}]}]}]}
    problems = " | ".join(sx.validate_sarif(bad))
    for needle in ("version", "driver.name", "not unique", "executionSuccessful", "message.text", "ruleIndex",
                   "has no rule", "level", "artifactLocation.uri", "startLine"):
        assert needle in problems


def test_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        sx.build_sarif(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no sites.json"):
        sx.build_sarif(tmp_path / "empty")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "sites.json").write_text("{nope")
    with pytest.raises(ValueError, match="not valid JSON"):
        sx.build_sarif(tmp_path / "broken")
    with pytest.raises(ValueError, match="level"):
        sx.build_sarif(_run_dir(tmp_path), opts={"level_map": {"medium": "fatal"}})


def test_cli_stdout_and_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = _run_dir(tmp_path)
    assert main(["sarif", "--run", str(run_dir)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert sx.validate_sarif(doc) == [] and len(doc["runs"][0]["results"]) == len(SITES)

    out = tmp_path / "out" / "x.sarif"
    assert main(["sarif", "--run", str(run_dir), "--out", str(out), "--min-risk", "high",
                 "--set", 'features.sarif-export.level_map={"high": "warning"}']) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_results"] == 1 and summary["levels"] == {"warning": 1}
    assert sx.validate_sarif(json.loads(out.read_text())) == []


def test_cli_bad_run_dir_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sarif", "--run", str(tmp_path / "nope")]) == 2
    assert "run dir not found" in capsys.readouterr().err


def test_non_dict_facts_do_not_crash(tmp_path: Path) -> None:
    # Regression: a site whose "facts" was a list/string raised AttributeError on .get().
    run = _run_dir(tmp_path, [{"path": "a.py", "line": 1, "snippet": "requests.get(u)", "facts": ["x"]}])
    doc = sx.build_sarif(run)
    assert sx.validate_sarif(doc) == [] and len(doc["runs"][0]["results"]) == 1
