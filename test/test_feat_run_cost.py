"""Tests for the ``run-cost`` feature (ariadne/features/run_cost.py)."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_cost as rc

SUMMARY = {
    "spec": "demo", "dry_run": False, "timings": {"index": 1.0, "plan": 0.5, "act": 70.0}, "total_s": 72.0,
    "n_sites": 3,
    "planner_usage": {"mode": "claude", "model": "claude-opus-5-5", "calls": 3, "input_tokens": 1_000_000,
                      "output_tokens": 100_000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                      "est_input_tokens": 900_000},
    "sie_usage": {"encode": {"calls": 4, "items": 2000, "total_ms": 10.0, "live_calls": 2, "offline_calls": 2,
                             "fallbacks": 0, "mode": "mixed"},
                  "score": {"calls": 2, "items": 10, "total_ms": 1.0, "live_calls": 0, "offline_calls": 2,
                            "fallbacks": 0, "mode": "offline"}},
}
PLAN = {"spec": {"id": "demo"}, "batches": [
    {"id": "b01", "status": "kept", "site_ids": ["s1", "s2"], "edits": []},
    {"id": "b02", "status": "rolled_back", "site_ids": ["s3"], "edits": []},
    {"id": "b03", "status": "skipped", "site_ids": [], "edits": []},
]}
SITES = [{"id": "s1", "status": "applied"}, {"id": "s2", "status": "applied"}, {"id": "s3", "status": "rolled_back"}]


def _events() -> list[dict]:
    return [
        {"ts": 1.0, "event": "pipeline.start"},
        {"ts": 1.1, "event": "pipeline.stage.start", "stage": "plan"},
        {"ts": 1.2, "event": "planner.call", "purpose": "plan", "mode": "claude", "model": "claude-opus-5-5",
         "usage": {"input_tokens": 600_000, "output_tokens": 50_000}},
        {"ts": 1.3, "event": "pipeline.stage", "stage": "plan", "seconds": 0.5, "ok": True},
        {"ts": 2.0, "event": "pipeline.stage.start", "stage": "act"},
        {"ts": 2.1, "event": "act.tests", "duration_s": 10.0, "passed": True},
        {"ts": 3.0, "event": "act.batch.start", "batch": "b01"},
        {"ts": 3.1, "event": "planner.call", "purpose": "edits", "mode": "claude", "model": "claude-opus-5-5",
         "usage": {"input_tokens": 300_000, "output_tokens": 40_000}, "batch": "b01"},
        {"ts": 3.2, "event": "act.tests", "duration_s": 30.0, "passed": True},
        {"ts": 4.0, "event": "act.batch.start", "batch": "b02"},
        {"ts": 4.1, "event": "planner.call", "purpose": "edits", "mode": "claude", "model": "claude-opus-5-5",
         "usage": {"input_tokens": 100_000, "output_tokens": 10_000}, "batch": "b02"},
        {"ts": 4.2, "event": "act.tests", "duration_s": 25.0, "passed": False},
        {"ts": 5.0, "event": "pipeline.done", "total_s": 72.0},
    ]


def make_run(root: Path, name: str = "run1", *, summary: dict | None = SUMMARY, events: list | None = None,
             plan: dict | None = PLAN, sites: list | None = SITES) -> Path:
    run = root / name
    run.mkdir(parents=True)
    if summary is not None:
        (run / "summary.json").write_text(json.dumps(summary))
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in (events if events is not None else _events())))
    if plan is not None:
        (run / "plan.json").write_text(json.dumps(plan))
    if sites is not None:
        (run / "sites.json").write_text(json.dumps(sites))
    return run


PRICES = rc._merge(rc.DEFAULTS["prices"], {})


def test_llm_cost_uses_default_price_for_claude(tmp_path: Path) -> None:
    r = rc.account(make_run(tmp_path), PRICES)
    # 1M input * $4 + 0.1M output * $20 = $6
    assert r["cost"]["llm_usd"] == pytest.approx(6.0)
    assert r["llm"]["source"] == "summary" and r["llm"]["input_tokens"] == 1_000_000


def test_stage_and_batch_token_split(tmp_path: Path) -> None:
    r = rc.account(make_run(tmp_path), PRICES)
    assert r["llm"]["by_stage"]["plan"]["input_tokens"] == 600_000
    assert r["llm"]["by_stage"]["act"]["calls"] == 2
    b = {x["batch"]: x for x in r["batches"]}
    assert b["b01"]["input_tokens"] == 300_000 and b["b01"]["test_gate_s"] == 30.0
    assert b["b02"]["test_gate_s"] == 25.0 and b["b03"]["llm_calls"] == 0


def test_test_gate_includes_baseline(tmp_path: Path) -> None:
    r = rc.account(make_run(tmp_path), PRICES)
    assert r["time"]["test_gate_s"] == 65.0
    assert r["time"]["test_gate_runs"][0]["batch"] == "(baseline)"


def test_compute_cost_and_per_site(tmp_path: Path) -> None:
    r = rc.account(make_run(tmp_path), PRICES)
    assert r["cost"]["compute_usd"] == pytest.approx(72 / 3600 * 0.48, abs=1e-4)
    assert r["cost"]["usd_per_site"] == pytest.approx(r["cost"]["total_usd"] / 3, abs=1e-5)
    assert r["cost"]["usd_per_applied_site"] == pytest.approx(r["cost"]["total_usd"] / 2, abs=1e-5)
    assert r["cost"]["complete"] is True


def test_sie_priced_only_for_live_items(tmp_path: Path) -> None:
    prices = rc._merge(rc.DEFAULTS["prices"], {"sie_per_1k_items": {"encode": 1.0, "default": 5.0}})
    r = rc.account(make_run(tmp_path), prices)
    # encode: 2000 items, half live -> 1000 live items * $1/1k; score: no live calls
    assert r["cost"]["sie_usd"] == pytest.approx(1.0)


def test_offline_planner_is_zero_not_null(tmp_path: Path) -> None:
    s = {**SUMMARY, "planner_usage": {"mode": "offline-rules", "model": "offline-rules", "calls": 2,
                                      "input_tokens": 0, "output_tokens": 0, "est_input_tokens": 600}}
    r = rc.account(make_run(tmp_path, summary=s, events=[{"ts": 1, "event": "pipeline.start"}]), PRICES)
    assert r["llm"]["input_tokens"] == 0 and r["cost"]["llm_usd"] == 0
    assert r["llm"]["est_input_tokens"] == 600


def test_missing_usage_is_null(tmp_path: Path) -> None:
    s = {k: v for k, v in SUMMARY.items() if k not in ("planner_usage", "sie_usage", "total_s", "timings")}
    events = [{"ts": 1.0, "event": "planner.init", "mode": "claude", "model": "claude-opus-5-5"}]
    r = rc.account(make_run(tmp_path, summary=s, events=events), PRICES)
    assert r["llm"]["input_tokens"] is None and r["cost"]["llm_usd"] is None
    assert r["sie"] is None and r["cost"]["sie_usd"] is None
    assert r["cost"]["complete"] is False


def test_partial_event_usage_is_not_summed(tmp_path: Path) -> None:
    events = [{"ts": 1, "event": "planner.call", "mode": "claude", "model": "m", "usage": {"input_tokens": 5,
                                                                                          "output_tokens": 1}},
              {"ts": 2, "event": "planner.call", "mode": "claude", "model": "m", "usage": {}}]
    r = rc.account(make_run(tmp_path, summary=None, events=events), PRICES)
    assert r["llm"]["calls"] == 2 and r["llm"]["input_tokens"] is None


def test_events_fallback_without_summary(tmp_path: Path) -> None:
    events = _events() + [{"ts": 4.5, "event": "sie.encode", "mode": "live", "n": 3, "ms": 2.0},
                          {"ts": 4.6, "event": "sie.encode", "mode": "offline", "n": 2, "ms": 1.0}]
    r = rc.account(make_run(tmp_path, summary=None, events=events), PRICES)
    assert r["llm"]["source"] == "events" and r["llm"]["input_tokens"] == 1_000_000
    assert r["sie"]["encode"] == {"calls": 2, "items": 5, "total_ms": 3.0, "live_calls": 1, "offline_calls": 1,
                                  "fallbacks": 0, "mode": "mixed"}
    assert r["time"]["total_s"] == 72.0 and r["time"]["stages_s"] == {"plan": 0.5}


def test_event_span_total_when_unfinished(tmp_path: Path) -> None:
    events = [{"ts": 10.0, "event": "pipeline.start"}, {"ts": 25.5, "event": "act.batch.start", "batch": "b01"}]
    r = rc.account(make_run(tmp_path, summary=None, events=events), PRICES)
    assert r["time"]["total_s"] == 15.5 and r["time"]["total_source"] == "event-span"


def test_model_specific_price_override(tmp_path: Path) -> None:
    prices = rc._merge(rc.DEFAULTS["prices"], {"llm": {"claude-opus-5-5": {"input_per_mtok": 1.0}}})
    r = rc.account(make_run(tmp_path), prices)
    assert r["cost"]["llm_usd"] == pytest.approx(1.0 + 2.0)  # output price falls back to default


def test_cli_json_single_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["run-cost", "--run", str(run)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["n_runs"] == 1 and doc["runs"][0]["spec"] == "demo" and doc["runs_with_unknown_cost"] == []


def test_cli_set_override_price(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["run-cost", "--run", str(run), "--set", "features.run_cost.prices.compute_usd_per_hour=0"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["runs"][0]["cost"]["compute_usd"] == 0


def test_cli_all_csv_with_spec_filter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_run(tmp_path, "a")
    make_run(tmp_path, "b", summary={**SUMMARY, "spec": "other"})
    assert main(["run-cost", "--all", "--dir", str(tmp_path), "--format", "csv", "--spec", "dem*"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert [r["run"] for r in rows] == ["a"] and rows[0]["complete"] == "True"


def test_cli_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run-cost", "--run", str(make_run(tmp_path)), "--format", "md"]) == 0
    out = capsys.readouterr().out
    assert "## Run cost" in out and "### Batches" in out and "| b01 | kept |" in out


def test_cli_md_shows_na_for_unknown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, summary=None, events=[{"ts": 1, "event": "planner.init", "mode": "claude"}])
    assert main(["run-cost", "--run", str(run), "--format", "md"]) == 0
    assert "n/a" in capsys.readouterr().out


def test_cli_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "o" / "cost.csv"
    assert main(["run-cost", "--run", str(make_run(tmp_path)), "--format", "csv", "--out", str(out)]) == 0
    assert out.read_text().startswith("run,spec")
    assert json.loads(capsys.readouterr().out)["n_runs"] == 1


def test_cli_out_refuses_run_artifact(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    assert main(["run-cost", "--run", str(run), "--out", str(run / "summary.json")]) == 2


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["run-cost"]) == 2
    assert main(["run-cost", "--run", str(tmp_path / "nope")]) == 2
    assert main(["run-cost", "--run", str(tmp_path), "--all"]) == 2


def test_corrupt_files_reported_as_problems(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "plan.json").write_text("{nope")
    (run / "events.jsonl").write_text('{"ts": 1, "event": "x"}\nnot json\n')
    r = rc.account(run, PRICES)
    assert any("plan.json" in p for p in r["problems"]) and any("malformed" in p for p in r["problems"])
    assert r["batches"] == [] and r["counts"]["n_batches"] is None
