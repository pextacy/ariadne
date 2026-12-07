"""Tests for the site-coverage feature (ariadne/features/site_coverage.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import site_coverage as sc
from ariadne.features import _site_coverage_run as runner


def _site(path: str, line: int, risk: str = "medium", snippet: str = "requests.get(url)", **kw) -> dict:
    return {"id": f"{path}::f::1#{line}", "chunk_id": f"{path}::f::1", "path": path, "line": line,
            "snippet": snippet, "risk": risk, "tags": [], "status": "applied", "risk_source": "offline-heuristic",
            **kw}


def _make_run(tmp_path: Path, sites: list[dict], repo: Path | None = None) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    if repo is not None:
        (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def _coverage(tmp_path: Path, files: dict, name: str = "coverage.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps({"meta": {"version": "7.4.0", "branch_coverage": True},
                             "files": files, "totals": {"percent_covered": 75.0}}))
    return p


SITES = [
    _site("pkg/api.py", 10, "high"),                   # covered (partial branch)
    _site("pkg/api.py", 20, "medium"),                 # uncovered -> escalate to high
    _site("pkg/api.py", 30, "high"),                   # uncovered high -> manual review
    _site("pkg/api.py", 40, "low"),                    # uncovered low -> no escalation
    _site("pkg/api.py", 5, "medium", snippet="# comment"),  # not executable -> unknown
    _site("pyproject.toml", 3, "low", snippet='"requests>=2"'),  # not measured -> unknown
    _site("pkg/util.py", 7, "medium", snippet="x = (\n  requests.get(u))"),  # line 8 executed
]

FILES = {
    "pkg/api.py": {"executed_lines": [10, 11], "missing_lines": [20, 30, 40], "excluded_lines": [],
                   "missing_branches": [[10, 12]], "summary": {"percent_covered": 40.0}},
    "pkg/util.py": {"executed_lines": [8], "missing_lines": [], "excluded_lines": []},
}


def _run_cli(capsys, argv: list[str]) -> tuple[int, dict]:
    rc = main(["site-coverage", *argv])
    out = capsys.readouterr().out
    return rc, json.loads(out) if out.strip().startswith("{") else {"_text": out}


def test_classification_and_totals(tmp_path):
    result = sc.cross(SITES, json.loads(_coverage(tmp_path, FILES).read_text()), None, dict(sc.DEFAULTS))
    states = {(r["path"], r["line"]): r["coverage"] for r in result["sites"]}
    assert states[("pkg/api.py", 10)] == "covered"
    assert states[("pkg/api.py", 20)] == "uncovered"
    assert states[("pkg/api.py", 5)] == "unknown"
    assert states[("pyproject.toml", 3)] == "unknown"
    assert states[("pkg/util.py", 7)] == "covered"  # multi-line snippet: continuation line ran
    partial = next(r for r in result["sites"] if r["line"] == 10)
    assert partial["partial"] is True
    t = result["totals"]
    assert (t["covered"], t["uncovered"], t["unknown"], t["partial"]) == (2, 3, 2, 1)
    assert t["site_coverage_pct"] == 40.0
    assert t["by_risk"]["high"] == {"covered": 1, "uncovered": 1, "unknown": 0}
    assert result["coverage_meta"]["percent_covered"] == 75.0


def test_per_file_rows(tmp_path):
    result = sc.cross(SITES, json.loads(_coverage(tmp_path, FILES).read_text()), None, dict(sc.DEFAULTS))
    files = {f["path"]: f for f in result["files"]}
    api = files["pkg/api.py"]
    assert (api["n_sites"], api["covered"], api["uncovered"], api["unknown"]) == (5, 1, 3, 1)
    assert api["site_coverage_pct"] == 25.0 and api["file_coverage_pct"] == 40.0
    assert api["uncovered_lines"] == [20, 30, 40]
    assert files["pyproject.toml"]["in_report"] is False
    assert files["pyproject.toml"]["site_coverage_pct"] is None
    assert files["pkg/util.py"]["file_coverage_pct"] == 100.0  # computed when summary is absent


def test_escalations(tmp_path):
    result = sc.cross(SITES, json.loads(_coverage(tmp_path, FILES).read_text()), None, dict(sc.DEFAULTS))
    esc = {e["line"]: e for e in result["escalations"]}
    assert set(esc) == {20, 30}
    assert esc[20]["suggested_risk"] == "high"
    assert esc[30]["suggested_risk"] == "high" and "manual review" in esc[30]["action"]
    opts = {**sc.DEFAULTS, "escalate_unknown_high": True, "escalate_risks": ["high"]}
    unknown_high = sc.cross([_site("other.py", 1, "high")], {"files": {}}, None, opts)
    assert [e["line"] for e in unknown_high["escalations"]] == [1]


def test_path_matching_absolute_and_suffix(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    report = {"files": {
        str(repo / "pkg" / "api.py"): {"executed_lines": [10], "missing_lines": []},
        "src/deep/mod.py": {"executed_lines": [], "missing_lines": [3]},
        "a/dup.py": {"executed_lines": [1]}, "b/dup.py": {"executed_lines": [1]},
    }}
    index = sc.CoverageIndex(report, repo)
    assert index.find("pkg/api.py") is not None
    assert index.find("deep/mod.py") is not None      # unique suffix
    assert index.find("dup.py") is None               # ambiguous suffix is not guessed
    assert index.find("./pkg/api.py") is not None


def test_cli_happy_path_uses_run_repo_and_redacts(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    secret = "sk-ant-api03-" + "A1b2C3d4E5f6G7h8I9j0" * 3
    sites = [_site("pkg/api.py", 10, "high", snippet=f'key = "{secret}"'), _site("pkg/api.py", 20)]
    run = _make_run(tmp_path, sites, repo=repo)
    cov = _coverage(tmp_path, {str(repo / "pkg/api.py"): FILES["pkg/api.py"]})
    rc, out = _run_cli(capsys, ["--run", str(run), "--coverage", str(cov)])
    assert rc == 0
    assert out["repo"] == str(repo)
    assert out["totals"]["covered"] == 1 and out["totals"]["uncovered"] == 1
    assert secret not in json.dumps(out)
    assert out["check"]["passed"] is True


def test_cli_fail_on_uncovered_and_filters(tmp_path, capsys):
    run = _make_run(tmp_path, SITES)
    cov = _coverage(tmp_path, FILES)
    rc, out = _run_cli(capsys, ["--run", str(run), "--coverage", str(cov), "--fail-on-uncovered", "high"])
    assert rc == 1 and out["check"]["n_failing"] == 1
    rc, out = _run_cli(capsys, ["--run", str(run), "--coverage", str(cov), "--min-risk", "high",
                                "--fail-on-uncovered", "medium"])
    assert rc == 1 and out["totals"]["n_sites"] == 2
    rc, out = _run_cli(capsys, ["--run", str(run), "--coverage", str(cov), "--status", "skipped"])
    assert rc == 0 and out["totals"]["n_sites"] == 0


def test_cli_markdown_out_and_escalated_sites(tmp_path, capsys):
    run = _make_run(tmp_path, SITES)
    cov = _coverage(tmp_path, FILES)
    md, esc = tmp_path / "out" / "cov.md", tmp_path / "out" / "escalated.json"
    rc, out = _run_cli(capsys, ["--run", str(run), "--coverage", str(cov), "--format", "markdown",
                                "--out", str(md), "--escalated-sites", str(esc)])
    assert rc == 0 and out["n_escalations"] == 2
    text = md.read_text()
    assert "| `pkg/api.py` | 5 | 1 | 3 | 1 | 25.0% | 40.0% |" in text and "## Risk escalations" in text
    new = {s["line"]: s for s in json.loads(esc.read_text()) if s["path"] == "pkg/api.py"}
    assert len(json.loads(esc.read_text())) == len(SITES)
    assert new[20]["risk"] == "high" and "untested" in new[20]["tags"]
    assert new[20]["risk_source"] == "offline-heuristic+site-coverage"
    assert new[40]["risk"] == "low" and "untested" not in new[40]["tags"]
    assert json.loads((run / "sites.json").read_text())[1]["risk"] == "medium"  # run untouched


def test_cli_bad_input(tmp_path, capsys):
    run = _make_run(tmp_path, SITES)
    assert main(["site-coverage", "--run", str(run)]) == 2  # neither --coverage nor --run-coverage
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"totals": {}}))
    assert main(["site-coverage", "--run", str(run), "--coverage", str(bad)]) == 2
    bad.write_text("{not json")
    assert main(["site-coverage", "--run", str(run), "--coverage", str(bad)]) == 2
    assert main(["site-coverage", "--run", str(tmp_path / "nope"), "--coverage", str(bad)]) == 2
    cov = _coverage(tmp_path, FILES)
    assert main(["site-coverage", "--run", str(run), "--coverage", str(cov),
                 "--escalated-sites", str(run / "sites.json")]) == 2
    (run / "sites.json").write_text(json.dumps([{"path": "x.py"}]))
    assert main(["site-coverage", "--run", str(run), "--coverage", str(cov)]) == 2
    err = capsys.readouterr().err
    assert "site-coverage: error" in err


def test_report_json_fallback(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "report.json").write_text(json.dumps({"repo": "/x/repo", "sites": [_site("a.py", 1)]}))
    assert sc.load_sites(run)[0]["path"] == "a.py"
    assert sc.run_repo(run) == Path("/x/repo")


def test_run_coverage_dry_run_and_requirements(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    run = _make_run(tmp_path, SITES, repo=repo)
    rc, out = _run_cli(capsys, ["--run", str(run), "--run-coverage", "--coverage-dir", str(tmp_path / "cov")])
    assert rc == 0
    assert out["run_coverage"]["status"] == "dry-run"
    cmds = out["run_coverage"]["commands"]
    assert cmds[1][1:5] == ["-m", "coverage", "run", f"--data-file={(tmp_path / 'cov').resolve() / '.coverage'}"]
    assert out["totals"]["unknown"] == len(SITES)
    assert not (tmp_path / "cov").exists()
    run2 = tmp_path / "run2"
    run2.mkdir()
    (run2 / "sites.json").write_text("[]")
    assert main(["site-coverage", "--run", str(run2), "--run-coverage"]) == 2  # no repo known
    assert main(["site-coverage", "--run", str(run), "--run-coverage", "--yes",
                 "--pytest-arg=--rootdir=/"]) == 2  # pytest args go through guard rules


def test_run_coverage_executes_or_skips_gracefully(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mod.py").write_text("def f():\n    return 1\n")
    (repo / "test_mod.py").write_text("from mod import f\n\ndef test_f():\n    assert f() == 1\n")
    cfg = {"guard": {"allow": [["python", "-m", "pytest"]], "deny_patterns": []}}
    info = runner.run_coverage(repo, cfg, tmp_path / "cov", python=sys.executable, pytest_args=[], timeout=60)
    assert info["status"] in ("ok", "skipped")
    if info["status"] == "skipped":
        assert "coverage" in info["reason"]
    else:
        assert Path(info["coverage_json"]).is_file()
    assert cfg["guard"]["allow"] == [["python", "-m", "pytest"]]  # caller's config is not mutated


def test_parse_version():
    assert runner.parse_version("Coverage.py, version 7.4.0 with C extension") == (7, 4)
    assert runner.parse_version("No module named coverage") is None


def test_feature_listed(capsys):
    assert main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert "site_coverage" not in cat["errors"]
    assert any(f["name"] == "site-coverage" and f["commands"] == ["site-coverage"] for f in cat["features"])


@pytest.mark.parametrize("risk,expected", [("low", None), ("medium", "high"), ("high", "high")])
def test_escalation_levels(risk, expected):
    e = sc.escalation(_site("a.py", 1, risk), "uncovered", dict(sc.DEFAULTS))
    assert (e or {}).get("suggested_risk") == expected


def test_failed_coverage_run_fails_the_command(tmp_path, capsys, monkeypatch):
    # Regression: --run-coverage --yes whose tests timed out left every site "unknown" and exited 0.
    repo = tmp_path / "repo"
    repo.mkdir()
    run = _make_run(tmp_path, SITES, repo=repo)
    monkeypatch.setattr(runner, "run_coverage",
                        lambda *a, **k: {"status": "failed", "reason": "tests timed out after 1s", "commands": []})
    rc, out = _run_cli(capsys, ["--run", str(run), "--run-coverage", "--yes"])
    assert rc == 1 and out["check"]["coverage_failed"] and not out["check"]["passed"]
