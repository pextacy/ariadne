"""Tests for the hotspots feature (ariadne/features/churn_hotspots.py + _churn_hotspots_sites.py)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import churn_hotspots as ch
from ariadne.features._churn_hotspots_sites import load_site_set

COMPLEX = '''import requests


def busy(x, session):
    if x > 1:
        for i in range(x):
            if i % 2:
                session.get("u")
            elif i % 3:
                pass
    while x:
        x -= 1
    return requests.get("https://example.org")
'''

SIMPLE = '''import requests


def one():
    return requests.get("https://example.org")
'''

SPEC = {"id": "req", "title": "t", "description": "d", "source_api": ["requests.get", "requests.Session"],
        "target_api": ["httpx.get", "httpx.Client"]}


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "complex.py").write_text(COMPLEX)
    (repo / "pkg" / "simple.py").write_text(SIMPLE)
    (repo / "pkg" / "none.py").write_text("x = 1\n")
    return repo


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    return p


def _run(tmp_path: Path, repo: Path, sites: list[dict]) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def _site(path: str, line: int, risk: str = "medium", **kw) -> dict:
    return {"id": f"{path}#{line}", "path": path, "line": line, "snippet": "", "risk": risk, **kw}


class FakeGuard:
    def __init__(self, log_text: str, inside: bool = True):
        self.log_text, self.inside, self.calls = log_text, inside, []

    def run(self, argv, cwd, timeout):
        self.calls.append(argv)
        if argv[1] == "rev-parse":
            out = "true\n" if self.inside else ""
            return subprocess.CompletedProcess(argv, 0 if self.inside else 128, out, "")
        return subprocess.CompletedProcess(argv, 0, self.log_text, "")


NUMSTAT = (
    "@@commit\tabc\t1700000000\tAda\n\n10\t2\tpkg/simple.py\n3\t1\tpkg/complex.py\n"
    "@@commit\tdef\t1700100000\tBob\n\n5\t5\tpkg/simple.py\n-\t-\tlogo.png\n"
)


def test_parse_numstat_counts_commits_lines_authors():
    files, commits = ch.parse_numstat(NUMSTAT)
    assert commits == 2
    simple = files["pkg/simple.py"]
    assert (simple.commits, simple.added, simple.deleted, simple.lines) == (2, 15, 7, 22)
    assert simple.authors == {"Ada", "Bob"} and simple.last_ts == 1700100000
    assert files["logo.png"].lines == 0  # binary files count commits but no lines


def test_parse_numstat_unquotes_non_ascii_paths():
    files, _ = ch.parse_numstat('@@commit\tabc\t1\tAda\n\n1\t0\t"pkg/caf\\303\\251.py"\n')
    assert list(files) == ["pkg/café.py"]


def test_terms_are_monotonic():
    assert ch.churn_term(None, "commits") == 1.0
    fc_small, fc_big = ch.FileChurn(commits=1, added=1), ch.FileChurn(commits=9, added=900)
    assert ch.churn_term(fc_big, "commits") > ch.churn_term(fc_small, "commits") > 1
    assert ch.churn_term(fc_big, "lines") > ch.churn_term(fc_small, "lines")
    assert ch.complexity_term(1) == 1.0 and ch.complexity_term(10) > ch.complexity_term(2)
    dense, d1 = ch.site_term(4, 20)
    sparse, d2 = ch.site_term(4, 2000)
    assert dense > sparse and d1 > d2


def test_rank_uses_churn_and_complexity(tmp_path):
    repo = _repo(tmp_path)
    sites = [_site("pkg/complex.py", 13), _site("pkg/simple.py", 5)]
    files, _ = ch.parse_numstat(NUMSTAT)
    rows = ch.rank(repo, sites, files, ch.options({}))
    by_path = {r["path"]: r for r in rows}
    assert by_path["pkg/complex.py"]["max_cyclomatic"] > 1
    assert by_path["pkg/complex.py"]["function"] == "busy"
    assert by_path["pkg/simple.py"]["churn"]["commits"] == 2
    assert [r["rank"] for r in rows] == [1, 2]
    assert all(r["why"] for r in rows)
    # without churn every churn term is 1 and the reason says so
    rows_nc = ch.rank(repo, sites, None, ch.options({}))
    assert all(r["terms"]["churn"] == 1.0 and r["why"][0] == "no churn data" for r in rows_nc)


def test_risk_weights_raise_score(tmp_path):
    repo = _repo(tmp_path)
    low = ch.rank(repo, [_site("pkg/simple.py", 5, "low")], None, ch.options({}))[0]
    high = ch.rank(repo, [_site("pkg/simple.py", 5, "high")], None, ch.options({}))[0]
    assert high["score"] > low["score"]


def test_git_churn_through_guard(tmp_path, monkeypatch):
    import ariadne.features._doctor_repo as dr

    fake = FakeGuard(NUMSTAT)
    monkeypatch.setattr(dr, "make_guard", lambda cfg, repo: fake)
    files, status = ch.git_churn({}, tmp_path, "6 months ago", 5)
    assert status["available"] and status["commits"] == 2 and files["pkg/simple.py"].commits == 2
    log_argv = fake.calls[1]
    assert log_argv[:2] == ["git", "log"] and "--since=6 months ago" in log_argv and "--numstat" in log_argv


def test_git_churn_falls_back_when_not_a_repo(tmp_path, monkeypatch):
    import ariadne.features._doctor_repo as dr

    monkeypatch.setattr(dr, "make_guard", lambda cfg, repo: FakeGuard("", inside=False))
    files, status = ch.git_churn({}, tmp_path, "1 year ago", 5)
    assert files is None and not status["available"] and "not a git" in status["reason"]


def test_real_guard_non_git_dir_has_no_churn(tmp_path):
    repo = _repo(tmp_path)
    files, status = ch.git_churn({"guard": {"allow": [["git", "rev-parse"], ["git", "log"]]}}, repo, "1 year ago", 10)
    assert files is None and status["available"] is False and status["reason"]


def test_options_validation():
    with pytest.raises(ValueError):
        ch.options({"features": {"hotspots": {"churn_metric": "bytes"}}})
    with pytest.raises(ValueError):
        ch.options({"features": {"hotspots": {"risk_weights": {"high": -1}}}})
    assert ch.options({"features": {"hotspots": {"risk_weights": {"high": 9}}}})["risk_weights"]["low"] == 1.0


def test_scan_sites_are_classified(tmp_path):
    repo = _repo(tmp_path)
    ss = load_site_set({}, None, repo, _spec(tmp_path))
    assert ss.source == "scan" and ss.spec_id == "req"
    assert {s["path"] for s in ss.sites} == {"pkg/complex.py", "pkg/simple.py"}
    assert all(s["risk"] in ("low", "medium", "high") and s["risk_source"] for s in ss.sites)
    assert ss.batches and all(b["status"] == "proposed" for b in ss.batches)


def test_cli_run_json_and_md(tmp_path, capsys, monkeypatch):
    import ariadne.features._doctor_repo as dr

    monkeypatch.setattr(dr, "make_guard", lambda cfg, repo: FakeGuard(NUMSTAT))
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [_site("pkg/complex.py", 13, "high"), _site("pkg/simple.py", 5, "low")])
    assert main(["hotspots", "--run", str(run), "--top", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "run" and out["n_files"] == 2 and len(out["files"]) == 1 and out["truncated"]
    md_path = tmp_path / "out" / "h.md"
    assert main(["hotspots", "--run", str(run), "--format", "md", "--out", str(md_path)]) == 0
    text = capsys.readouterr().out
    assert "| # | file | score |" in text and "pkg/complex.py" in text and md_path.read_text().strip() == text.strip()


def test_cli_bad_input(tmp_path, capsys):
    assert main(["hotspots"]) == 2
    assert "pass --run" in capsys.readouterr().err
    assert main(["hotspots", "--run", str(tmp_path / "missing")]) == 2
    repo = _repo(tmp_path)
    assert main(["hotspots", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--since=-x"]) == 2
