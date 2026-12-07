"""Tests for ariadne.features.site_explain (``ariadne explain``). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import site_explain as se

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"
SRC = "\n".join([
    "import requests",                                    # 1
    "",                                                   # 2
    "def fetch(url):",                                    # 3
    f"    token = '{FAKE_KEY}'",                          # 4
    "    return requests.get(url, timeout=5)",            # 5
    "",                                                   # 6
    "def session():",                                     # 7
    "    return requests.Session()",                      # 8
]) + "\n"
S1 = "pkg/mod.py::fetch::3#5"
S2 = "pkg/mod.py::session::7#8"
S3 = "pkg/mod.py::<module>::1#1"


def _site(sid: str, line: int, snippet: str, **kw) -> dict:
    return {"id": sid, "chunk_id": sid.split("#")[0], "path": "pkg/mod.py", "line": line, "snippet": snippet,
            "facts": {"api": "requests.get", "usage_kind": "call",
                      "risk_evidence": {"signals": ["session"], "signal_level": "medium", "raised_by_signals": True}},
            "confirmed_by": ["ast"], "risk": "medium", "risk_score": 0.5, "tags": ["touches-io"],
            "risk_source": "offline-heuristic", "status": "applied", "skip_reason": "", **kw}


def _make_run(tmp_path: Path, *, baseline: bool = True) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    sites = [_site(S1, 5, "    return requests.get(url, timeout=5)"),
             _site(S2, 8, "    return requests.Session()", status="rolled_back", risk="high",
                   skip_reason="tests failed after batch b02"),
             _site(S3, 1, "import requests", status="skipped", skip_reason="import kept: still used")]
    (run / "sites.json").write_text(json.dumps(sites))
    plan = {"spec": {"id": "demo"}, "planner": "offline-rules", "batches": [
        {"id": "b01", "risk": "medium", "site_ids": [S1], "status": "kept", "notes": "",
         "edits": [{"path": "pkg/mod.py", "start_line": 5, "end_line": 5,
                    "old_text": "    return requests.get(url, timeout=5)",
                    "new_text": "    return httpx.get(url, timeout=5)", "site_ids": [S1],
                    "rationale": "requests.get -> httpx.get"}],
         "test_result": {"passed": True, "returncode": 0, "duration_s": 1.5, "summary": "3 passed in 1.5s",
                         "gate": "green", "gate_passed": True, "new_failures": []}},
        {"id": "b02", "risk": "high", "site_ids": [S2], "status": "rolled_back",
         "notes": "tests failed after batch", "edits": [
             {"path": "pkg/mod.py", "start_line": 8, "end_line": 8, "old_text": "    return requests.Session()",
              "new_text": "    return httpx.Client()", "site_ids": [S2], "rationale": "Session -> Client"}],
         "test_result": {"passed": False, "returncode": 1, "summary": "1 failed, 2 passed", "gate": "green",
                         "gate_passed": False, "new_failures": ["tests/test_mod.py::test_session"]}},
    ]}
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "candidates.json").write_text(json.dumps({"queries": ["q"], "candidates": [
        {"chunk_id": "pkg/mod.py::session::7", "path": "pkg/mod.py", "start_line": 7, "end_line": 8,
         "dense_score": 0.2, "sparse_score": 3.0, "fused_score": 0.9, "rerank_score": None,
         "matched_queries": ["requests.Session"]},
        {"chunk_id": "pkg/mod.py::fetch::3", "path": "pkg/mod.py", "start_line": 3, "end_line": 5,
         "dense_score": 0.5, "sparse_score": 6.5, "fused_score": 0.8, "rerank_score": 0.97,
         "matched_queries": ["requests.get(", "HTTP call", f"secret {FAKE_KEY}"]},
    ]}))
    events = [
        {"ts": 1.0, "event": "extract.chunk", "chunk_id": "pkg/mod.py::fetch::3", "outcome": "ast",
         "ast_lines": [5], "model_positive": True, "extract_mode": "offline"},
        {"ts": 2.0, "event": "act.batch.start", "batch": "b01"},
        {"ts": 2.1, "event": "act.edit.applied", "path": "pkg/mod.py", "n_edits": 1, "site_ids": [S1]},
        {"ts": 3.0, "event": "act.batch.kept", "batch": "b01"},
        {"ts": 4.0, "event": "act.batch.start", "batch": "b02"},
        {"ts": 5.0, "event": "act.batch.rolled_back", "batch": "b02", "stage": "tests", "reason": "tests failed"},
    ]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\nnot json\n")
    if baseline:
        f = run / "baseline" / "snapshots" / "s001" / "files" / "pkg" / "mod.py"
        f.parent.mkdir(parents=True)
        f.write_text(SRC)
    return run


def test_explain_collects_every_section(tmp_path: Path) -> None:
    d = se.explain(_make_run(tmp_path), S1, context=2)
    assert d["site"]["id"] == S1
    code = d["code"]
    assert code["source"] == "baseline:s001" and [ln["n"] for ln in code["lines"]] == [3, 4, 5, 6, 7]
    assert [ln["n"] for ln in code["lines"] if ln["site"]] == [5]
    r = d["retrieval"]
    assert r["found"] and r["rank"] == 2 and r["n_candidates"] == 2 and r["rerank_score"] == 0.97
    assert r["extract"]["outcome"] == "ast"
    assert d["risk"]["signals"] == ["session"] and d["risk"]["raised_by_signals"]
    assert "risk_evidence" not in d["facts"] and d["facts"]["api"] == "requests.get"
    assert d["batch"]["id"] == "b01" and d["batch"]["test_result"]["gate_passed"] is True
    assert d["edits"][0]["after"] == "    return httpx.get(url, timeout=5)"
    assert [e["event"] for e in d["outcome"]["events"]] == ["act.batch.start", "act.edit.applied", "act.batch.kept"]


def test_secrets_are_redacted_everywhere(tmp_path: Path) -> None:
    d = se.explain(_make_run(tmp_path), S1, context=3)
    blob = json.dumps(d) + se.render_text(d)
    assert FAKE_KEY not in blob


def test_rolled_back_site_shows_failed_gate_and_reason(tmp_path: Path) -> None:
    d = se.explain(_make_run(tmp_path), S2)
    assert d["batch"]["status"] == "rolled_back"
    assert d["batch"]["test_result"]["new_failures"] == ["tests/test_mod.py::test_session"]
    text = se.render_text(d)
    assert "FAILED - 1 failed, 2 passed" in text
    assert "new failure: tests/test_mod.py::test_session" in text
    assert "-     return requests.Session()" in text and "+     return httpx.Client()" in text
    assert "act.batch.rolled_back: tests failed" in text


def test_site_without_batch_or_candidate(tmp_path: Path) -> None:
    d = se.explain(_make_run(tmp_path), S3)
    assert d["batch"] is None and d["edits"] == []
    assert not d["retrieval"]["found"]
    text = se.render_text(d)
    assert "not planned in any batch" in text and "reason: import kept: still used" in text


def test_path_line_lookup_and_close_match_suggestions(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    assert se.explain(run, "pkg/mod.py:8")["site"]["id"] == S2
    with pytest.raises(ValueError) as e:
        se.explain(run, "pkg/mod.py::fetch::3#6")
    assert "did you mean" in str(e.value) and S1 in str(e.value)
    with pytest.raises(ValueError, match="has 3 site"):
        se.explain(run, "zzzzzz")


def test_code_falls_back_to_the_repo(tmp_path: Path) -> None:
    run = _make_run(tmp_path, baseline=False)
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text(SRC)
    assert se.explain(run, S1)["code"]["source"] is None
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    code = se.explain(run, S1, context=0)["code"]
    assert code["source"] == "repo" and [ln["text"] for ln in code["lines"]] == ["    return requests.get(url, timeout=5)"]


def test_report_json_fallback_for_sites_and_batches(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    plan = json.loads((run / "plan.json").read_text())
    (run / "report.json").write_text(json.dumps({"sites": json.loads((run / "sites.json").read_text()),
                                                 "batches": plan["batches"]}))
    (run / "sites.json").unlink()
    (run / "plan.json").unlink()
    d = se.explain(run, S2)
    assert d["batch"]["id"] == "b02" and d["outcome"]["status"] == "rolled_back"


def test_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run dir not found"):
        se.explain(tmp_path / "missing", S1)
    run = _make_run(tmp_path)
    with pytest.raises(ValueError, match="context"):
        se.explain(run, S1, context=-1)
    (run / "plan.json").write_text("{broken")
    with pytest.raises(ValueError, match="not valid JSON"):
        se.explain(run, S1)


def test_cli_text_json_and_unknown_site(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    assert main(["explain", "--run", str(run), "--site", S1]) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"site {S1}") and ">" in text and "rank 2/2" in text
    assert main(["explain", "--run", str(run), "--site", S1, "--format", "json", "--context", "1"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert len(d["code"]["lines"]) == 3
    assert main(["explain", "--run", str(run), "--site", "pkg/mod.py::fetch::3#9"]) == 2
    err = capsys.readouterr().err
    assert "unknown site" in err and "did you mean" in err


def test_site_path_cannot_escape_snapshot_dir(tmp_path: Path) -> None:
    # Regression: a site path such as ../../../secret.txt was joined onto snapshots/*/files/
    # and the file outside the run printed as "code context".
    run = _make_run(tmp_path)
    (tmp_path / "secret.txt").write_text("TOPSECRET\n")
    sites = [_site("x::f::1#1", 1, "x", path="../../../../../secret.txt", facts=["not", "a", "dict"],
                   status="pending")]
    (run / "sites.json").write_text(json.dumps(sites))
    d = se.explain(run, "x::f::1#1")
    assert d["code"]["source"] is None and "TOPSECRET" not in json.dumps(d)
    assert d["facts"] == {} and d["risk"]["signals"] == []
