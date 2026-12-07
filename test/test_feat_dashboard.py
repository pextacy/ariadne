"""Tests for ariadne.features.dashboard (static HTML dashboard over all runs)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import dashboard as dash
from ariadne.features._dashboard_svg import Segment, Series, line_chart, nice_ticks, stacked_bars

SECRET = "sk-ant-api03-" + "A" * 40


def _events(run: Path, ts: float, *, done: bool = True, failed_stage: str | None = None) -> None:
    evs = [{"ts": ts, "event": "pipeline.start", "spec": "demo", "dry_run": False, "repo": "/x/repo"},
           {"ts": ts, "event": "sie.mode", "mode": "offline"}]
    for i, st in enumerate(("index", "search", "act")):
        evs.append({"ts": ts + i + 1, "event": "pipeline.stage", "stage": st, "seconds": float(i + 1),
                    "ok": st != failed_stage})
    if done:
        evs.append({"ts": ts + 10, "event": "pipeline.done", "total_s": 10.0, "ok": failed_stage is None})
    lines = [json.dumps(e) for e in evs] + ["{not json"]
    (run / "events.jsonl").write_text("\n".join(lines) + "\n")


def make_run(root: Path, name: str, ts: float, *, recall: float = 1.0, summary: bool = True,
             error: str | None = None, sites: bool = True, done: bool = True) -> Path:
    run = root / name
    run.mkdir(parents=True)
    _events(run, ts, done=done)
    if summary:
        s = {"spec": "demo", "repo": "/x/repo", "dry_run": False, "sie_mode": "offline", "planner": "offline-rules",
             "timings": {"index": 0.5, "search": 0.25, "act": 4.0, "report": 0.1}, "n_candidates": 5,
             "n_sites": 3, "n_batches": 2, "batches": {"kept": 1, "rolled_back": 1, "skipped": 0, "pending": 0},
             "site_status": {"applied": 2, "rolled_back": 1}, "total_s": 5.0}
        if error:
            s["error"] = error
        (run / "summary.json").write_text(json.dumps(s))
    (run / "eval.json").write_text(json.dumps({"retrieval": {"recall": 1.0, "precision": 0.9},
                                               "sites": {"recall": recall, "precision": 0.95}}))
    if sites:
        (run / "sites.json").write_text(json.dumps([{"risk": "low", "status": "applied"},
                                                    {"risk": "high", "status": "applied"},
                                                    {"risk": "medium", "status": "rolled_back"}]))
    (run / "plan.json").write_text(json.dumps({"spec": {"id": "demo"}, "batches": [
        {"id": "b01", "risk": "low", "site_ids": ["a", "b"], "status": "kept"},
        {"id": "b02", "risk": "high", "site_ids": ["c"], "status": "rolled_back"}]}))
    return run


def test_collect_run_reads_summary_eval_and_sites(tmp_path: Path) -> None:
    run = make_run(tmp_path, "r1", 1000.0)
    info = dash.collect_run(run)
    assert info["status"] == "ok" and info["spec"] == "demo" and info["repo"] == "repo"
    assert info["timings"]["act"] == 4.0
    assert info["recall"] == {"retrieval": 1.0, "sites": 1.0}
    assert info["risk"] == {"low": 1, "medium": 1, "high": 1}
    assert info["batches"]["kept"] == 1 and info["total_s"] == 5.0
    assert {"summary.json", "events.jsonl", "plan.json"} <= set(info["files"])


def test_incomplete_run_falls_back_to_events_and_plan(tmp_path: Path) -> None:
    run = make_run(tmp_path, "r1", 1000.0, summary=False, sites=False, done=False)
    info = dash.collect_run(run)
    assert info["status"] == "incomplete"
    assert info["timings"] == {"index": 1.0, "search": 2.0, "act": 3.0}
    assert info["risk"] == {"low": 2, "medium": 0, "high": 1}  # counted from plan.json
    assert info["spec"] == "demo" and info["sie_mode"] == "offline"
    assert info["total_s"] == 3.0  # span of event timestamps


def test_failed_run_error_is_redacted(tmp_path: Path) -> None:
    run = make_run(tmp_path, "r1", 1000.0, error=f"RuntimeError: bad key {SECRET}")
    info = dash.collect_run(run)
    assert info["status"] == "failed"
    assert SECRET not in info["error"] and "REDACTED" in info["error"]


def test_failed_stage_event_marks_run_failed(tmp_path: Path) -> None:
    run = tmp_path / "r1"
    run.mkdir()
    _events(run, 5.0, failed_stage="act")
    info = dash.collect_run(run)
    assert info["status"] == "failed" and "act" in info["error"]


def test_collect_runs_orders_filters_and_limits(tmp_path: Path) -> None:
    make_run(tmp_path, "zz-old", 100.0)
    make_run(tmp_path, "aa-new", 200.0)
    (tmp_path / ".index").mkdir()
    (tmp_path / "not-a-run").mkdir()
    (tmp_path / "dashboard.html").write_text("x")
    runs = dash.collect_runs(tmp_path)
    assert [r["name"] for r in runs] == ["zz-old", "aa-new"] and [r["index"] for r in runs] == [1, 2]
    assert [r["name"] for r in dash.collect_runs(tmp_path, limit=1)] == ["aa-new"]
    assert dash.collect_runs(tmp_path, spec="other") == []


def test_find_problems_flags_regression_and_failures(tmp_path: Path) -> None:
    make_run(tmp_path, "a", 100.0, recall=1.0)
    make_run(tmp_path, "b", 200.0, recall=0.8)
    make_run(tmp_path, "c", 300.0, error="boom")
    problems = dash.find_problems(dash.collect_runs(tmp_path))
    assert any("sites recall regressed to 0.8000" in p for p in problems)
    assert any(p.startswith("run c: failed") for p in problems)


def test_build_dashboard_html_is_offline_and_linked(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    make_run(runs_dir, "r<1>", 100.0)
    make_run(runs_dir, "r2", 200.0)
    out = tmp_path / "out" / "d.html"
    html, summary = dash.build_dashboard(runs_dir, out, title="T & co")
    assert summary["n_runs"] == 2 and summary["problems"] == []
    assert html.startswith("<!DOCTYPE html>") and "T &amp; co" in html
    assert "r&lt;1&gt;" in html and "r<1>" not in html
    assert "<script" not in html and "http://" not in html.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert html.count("<svg") >= 4  # recall, risk, timings (seconds + share)
    assert 'href="../runs/r2/summary.json"' in html
    absolute, _ = dash.build_dashboard(runs_dir, out, title="T", absolute_links=True)
    assert "file://" in absolute


def test_empty_runs_dir_renders_placeholders(tmp_path: Path) -> None:
    html, summary = dash.build_dashboard(tmp_path, None, title="empty")
    assert summary["n_runs"] == 0 and "no recall data" in html


def test_svg_helpers() -> None:
    assert nice_ticks(9.3) == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    assert nice_ticks(0) == [0.0, 1.0]
    svg = line_chart(["a", "b", "c"], [Series("s", "c1", [0.5, None, 1.0])])
    assert svg.count("M") >= 2  # the None value breaks the line into two pieces
    bars = stacked_bars([("x", [1.0, 3.0])], [Segment("p", "c1"), Segment("q", "c2")], normalize=True)
    assert "q: 3s (75.0%)" in bars or "q: 3.0s (75.0%)" in bars


def test_cli_writes_file_and_prints_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs_dir = tmp_path / "runs"
    make_run(runs_dir, "r1", 100.0)
    out = tmp_path / "dash.html"
    assert main(["dashboard", "--runs", str(runs_dir), "--out", str(out)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["out"] == str(out.resolve()) and data["n_runs"] == 1
    assert out.read_text().startswith("<!DOCTYPE html>")


def test_cli_check_exit_codes_and_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs_dir = tmp_path / "runs"
    make_run(runs_dir, "r1", 100.0, error="boom")
    assert main(["dashboard", "--runs", str(runs_dir), "--out", "-", "--check"]) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("<!DOCTYPE html>") and json.loads(captured.err)["problems"]
    assert main(["dashboard", "--runs", str(runs_dir), "--out", "-"]) == 0


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["dashboard", "--runs", str(tmp_path / "missing")]) == 2
    assert main(["dashboard", "--runs", str(tmp_path), "--out", str(tmp_path)]) == 2
    assert main(["dashboard", "--runs", str(tmp_path), "--limit", "-1", "--out", "-"]) == 2
    assert "error" in capsys.readouterr().err


def test_non_finite_numbers_in_run_json_do_not_crash(tmp_path: Path) -> None:
    # json.loads accepts NaN/Infinity; they used to reach fmt_seconds/fromtimestamp and crash the page.
    run = tmp_path / "r1"
    run.mkdir()
    (run / "events.jsonl").write_text('{"ts": Infinity, "event": "pipeline.start"}\n')
    (run / "summary.json").write_text('{"spec": "demo", "total_s": NaN, "timings": {"act": Infinity, "index": 1.5}}')
    info = dash.collect_run(run)
    assert info["total_s"] is None and info["timings"] == {"index": 1.5}
    html, _ = dash.build_dashboard(tmp_path, tmp_path / "d.html", title="t")
    assert html.startswith("<!DOCTYPE html>") and "NaN" not in html


def test_out_of_range_timestamp_is_shown_as_unknown(tmp_path: Path) -> None:
    run = tmp_path / "r1"
    run.mkdir()
    (run / "events.jsonl").write_text('{"ts": 1e15, "event": "pipeline.start"}\n')
    (run / "summary.json").write_text('{"spec": "demo"}')
    assert dash.collect_run(run)["started_iso"] == "?"
