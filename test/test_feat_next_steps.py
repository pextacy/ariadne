"""Tests for ariadne.features.next_steps (``ariadne next-steps``). Offline, tmp_path only."""
from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import build_parser, main
from ariadne.features import next_steps as ns

GOOD_CFG = json.loads((Path(__file__).resolve().parents[1] / "config" / "ariadne.json").read_text())


def _spec(d: Path, sid: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{sid}.json"
    p.write_text(json.dumps({"id": sid, "title": sid}))
    return p


def _run_dir(root: Path, name: str, *, spec: str = "s1", dry: bool, ts: float, batches: dict | None = None,
             sites: dict | None = None, events: list[dict] | None = None, eval_recall: float | None = 1.0,
             report: bool = True, diff: bool = True, summary: bool = True, done: bool = True,
             repo: str = "/tmp/target") -> Path:
    d = root / name
    d.mkdir(parents=True)
    evs = [{"ts": ts, "event": "pipeline.start", "repo": repo, "spec": spec, "dry_run": dry}] + (events or [])
    if done:
        evs.append({"ts": ts + 1, "event": "pipeline.done", "total_s": 1.0, "dry_run": dry, "ok": True})
    (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))
    (d / "plan.json").write_text(json.dumps({"spec": {"id": spec}, "batches": []}))
    if summary:
        s: dict[str, Any] = {"spec": spec, "repo": repo, "run_dir": str(d), "dry_run": dry, "n_sites": 4,
                             "n_batches": 2, "planner": "offline-rules"}
        if batches is not None:
            s["batches"] = batches
        if sites is not None:
            s["site_status"] = sites
        (d / "summary.json").write_text(json.dumps(s))
    if eval_recall is not None:
        (d / "eval.json").write_text(json.dumps({"sites": {"recall": eval_recall, "precision": 1.0}}))
    if not dry and report:
        (d / "report.md").write_text("# r\n")
        (d / "report.json").write_text("{}")
    if not dry and diff:
        (d / "diff.patch").write_text("--- a\n+++ b\n")
    return d


def _state(tmp_path: Path, **kw: Any) -> ns.State:
    base = dict(cfg=dict(GOOD_CFG), cfg_error=None, runs_dir=tmp_path / "runs", specs_dir=tmp_path / "specs")
    base.update(kw)
    return ns.State(**base)


def _ids(steps: list[ns.Step]) -> list[str]:
    return [s.id for s in steps]


def _assert_parses(steps: list[ns.Step]) -> None:
    parser = build_parser()
    for s in steps:
        argv = shlex.split(s.command)
        assert argv[0] == "ariadne"
        parser.parse_args(argv[1:])  # SystemExit on a bad suggestion


def test_broken_config_first(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    steps = ns.recommend(_state(tmp_path, cfg=None, cfg_error="JSONDecodeError: x"))
    assert steps[0].id == "config-broken" and steps[0].level == "high" and "JSONDecodeError" in steps[0].reason
    _assert_parses(steps)


def test_config_errors_and_unknown_keys(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    cfg = json.loads(json.dumps(GOOD_CFG))
    cfg["sie"]["mode"] = "bogus"
    cfg["features"] = {"nosuch": {}}
    steps = ns.config_steps(cfg, None)
    assert _ids(steps) == ["config-errors", "config-unknown-keys"]
    assert "sie.mode" in steps[0].reason
    _assert_parses(steps)


def test_no_specs_and_no_runs(tmp_path: Path) -> None:
    steps = ns.recommend(_state(tmp_path))
    assert {"no-specs", "doctor", "first-plan"} <= set(_ids(steps))
    assert all(s.level == "high" for s in steps)
    _assert_parses(steps)


def test_no_runs_first_plan_uses_spec_and_repo(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    steps = ns.recommend(_state(tmp_path, repo="my/repo"))
    plan = next(s for s in steps if s.id == "first-plan")
    assert plan.argv[:4] == ["ariadne", "plan", "--repo", "my/repo"] and plan.argv[5].endswith("s1.json")


def test_plan_without_migrate(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    _run_dir(tmp_path / "runs", "p1", dry=True, ts=100)
    steps = ns.recommend(_state(tmp_path))
    assert _ids(steps)[0] == "apply-plan" and steps[0].level == "high"
    assert {"plan-check", "plan-review"} <= set(_ids(steps))
    assert "--from" in steps[0].argv and "migrate --repo" in steps[0].reason
    _assert_parses(steps)


def test_plan_followed_by_migrate_is_not_flagged(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    _run_dir(tmp_path / "runs", "p1", dry=True, ts=100)
    _run_dir(tmp_path / "runs", "m1", dry=False, ts=200, batches={"kept": 2, "rolled_back": 0, "pending": 0},
             sites={"applied": 4})
    steps = ns.recommend(_state(tmp_path, run=tmp_path / "runs" / "p1"))
    assert "apply-plan" not in _ids(steps)


def test_rollbacks_bisect_first_rolled_batch(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    evs = [{"ts": 101, "event": "act.batch.rolled_back", "batch": "b03"},
           {"ts": 102, "event": "act.batch.rolled_back", "batch": "b05"}]
    _run_dir(tmp_path / "runs", "m1", dry=False, ts=100, batches={"kept": 1, "rolled_back": 2, "pending": 0},
             sites={"applied": 1, "rolled_back": 3}, events=evs)
    steps = ns.recommend(_state(tmp_path))
    first = steps[0]
    assert first.id == "rollbacks" and first.argv[-2:] == ["--batch", "b03"] and first.extra["batches"] == ["b03", "b05"]
    assert {"retry-rolled-back", "residue", "verify", "checklist", "pr-body"} <= set(_ids(steps))
    _assert_parses(steps)


def test_pending_batches(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    _run_dir(tmp_path / "runs", "m1", dry=False, ts=100, batches={"kept": 0, "rolled_back": 0, "pending": 3})
    steps = ns.recommend(_state(tmp_path))
    st = next(s for s in steps if s.id == "pending-batches")
    assert st.level == "high" and st.argv[-2:] == ["--status", "pending"]


def test_missing_eval_and_report(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    _run_dir(tmp_path / "runs", "m1", dry=False, ts=100, batches={"kept": 0}, eval_recall=None, report=False)
    steps = ns.recommend(_state(tmp_path))
    ids = _ids(steps)
    assert "missing-eval" in ids and "missing-report" in ids
    ev = next(s for s in steps if s.id == "missing-eval")
    assert ev.argv[-1].endswith("m1/eval.json")
    _assert_parses(steps)


def test_low_recall_suggests_errors(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    _run_dir(tmp_path / "runs", "m1", dry=False, ts=100, batches={"kept": 0}, eval_recall=0.75)
    steps = ns.recommend(_state(tmp_path))
    st = next(s for s in steps if s.id == "missed-sites")
    assert "0.75" in st.reason and st.argv[:2] == ["ariadne", "errors"]


def test_incomplete_run_goes_to_run_doctor(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    _run_dir(tmp_path / "runs", "m1", dry=False, ts=100, summary=False, done=False)
    steps = ns.recommend(_state(tmp_path))
    assert steps[0].id == "run-failed" and "incomplete" in steps[0].reason
    assert "run-timeline" in _ids(steps)
    _assert_parses(steps)


def test_clean_complete_run_has_only_follow_ups(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    _run_dir(tmp_path / "runs", "m1", dry=False, ts=100, batches={"kept": 2, "rolled_back": 0, "pending": 0},
             sites={"applied": 4, "skipped": 0})
    steps = ns.recommend(_state(tmp_path))
    assert _ids(steps) == ["verify", "checklist", "pr-body"]


def test_other_spec_unapplied_plan_and_unrun_specs(tmp_path: Path) -> None:
    for sid in ("s1", "s2", "s3", "s4"):
        _spec(tmp_path / "specs", sid)
    _run_dir(tmp_path / "runs", "p2", spec="s2", dry=True, ts=50)
    _run_dir(tmp_path / "runs", "m1", dry=False, ts=100, batches={"kept": 1}, sites={"applied": 4})
    steps = ns.recommend(_state(tmp_path, max_unrun_specs=1))
    other = next(s for s in steps if s.id == "apply-plan")
    assert other.spec == "s2" and other.level == "medium"
    unrun = [s for s in steps if s.id == "unrun-spec"]
    assert len(unrun) == 1 and unrun[0].spec == "s3" and "2 unused" in unrun[0].reason
    _assert_parses(steps)


def test_order_levels_and_dedupe() -> None:
    steps = [ns.Step("low", "a", ["ariadne", "x"], "r"), ns.Step("high", "b", ["ariadne", "y"], "r"),
             ns.Step("medium", "c", ["ariadne", "x"], "r")]
    assert _ids(ns._order(steps)) == ["b", "c"]  # the higher-level duplicate wins


def test_show_path_relative_and_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert ns.show_path(tmp_path / "runs" / "x") == "runs/x"
    monkeypatch.setattr(ns.Path, "home", classmethod(lambda cls: Path("/fakehome")))
    assert ns.show_path("/fakehome/clone") == "~/clone"
    assert ns.show_path("/elsewhere/clone") == "/elsewhere/clone"


def test_step_to_dict_redacts() -> None:
    st = ns.Step("high", "x", ["ariadne", "doctor"], "token sk-ant-api03-" + "Q" * 40, run="r1")
    d = st.to_dict(1)
    assert d["priority"] == 1 and d["run"] == "r1" and "QQQQQQQQQQQQ" not in d["reason"]


def test_render_text_and_md() -> None:
    rep = {"n_steps": 2, "steps": [{"priority": 1, "level": "high", "command": "ariadne a | b", "reason": "why"}]}
    assert "1. [high] ariadne a | b" in ns.render_text(rep) and "1 more" in ns.render_text(rep)
    assert "\\|" in ns.render_md(rep)
    assert "Nothing to do" in ns.render_text({"n_steps": 0, "steps": []})


def test_cli_json_and_limit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _spec(tmp_path / "specs", "s1")
    _run_dir(tmp_path / "runs", "p1", dry=True, ts=100)
    rc = main(["next-steps", "--runs-dir", str(tmp_path / "runs"), "--specs-dir", str(tmp_path / "specs"),
               "--limit", "1"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["n_steps"] >= 3 and len(data["steps"]) == 1
    assert data["steps"][0]["id"] == "apply-plan" and data["counts"]["high"] == 1


def test_cli_fail_on_high(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["next-steps", "--runs-dir", str(tmp_path / "none"), "--specs-dir", str(tmp_path / "specs"),
               "--fail-on", "high", "--format", "text"])
    out = capsys.readouterr().out
    assert rc == 1 and "[high] ariadne doctor" in out


def test_cli_explicit_run_and_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _spec(tmp_path / "specs", "s1")
    run = _run_dir(tmp_path / "runs", "m1", dry=False, ts=100, batches={"kept": 0, "pending": 2})
    rc = main(["next-steps", "--run", str(run), "--runs-dir", str(tmp_path / "runs"), "--specs-dir",
               str(tmp_path / "specs"), "--repo", str(tmp_path / "clone"), "--format", "md"])
    out = capsys.readouterr().out
    assert rc == 0 and "| 1 | high |" in out and "--status pending" in out and "clone" in out


def test_cli_bad_run_and_limit(tmp_path: Path) -> None:
    _run_dir(tmp_path / "runs", "m1", dry=False, ts=100)
    assert main(["next-steps", "--run", str(tmp_path / "missing"), "--runs-dir", str(tmp_path / "runs")]) == 2
    assert main(["next-steps", "--limit", "-1"]) == 2


def test_cli_broken_config_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    rc = main(["next-steps", "--config", str(bad), "--runs-dir", str(tmp_path / "runs"),
               "--specs-dir", str(tmp_path / "specs")])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["steps"][0]["id"] == "config-broken"


def test_malformed_run_values_do_not_crash(tmp_path: Path) -> None:
    _spec(tmp_path / "specs", "s1")
    d = _run_dir(tmp_path / "runs", "m1", dry=False, ts=100,
                 batches={"kept": "lots", "rolled_back": 1e999, "pending": float("nan")},
                 sites={"skipped": "x", "failed": [1], "rolled_back": -2},
                 events=[{"ts": 101, "event": "act.batch.rolled_back", "batch": "b01"}])
    with (d / "events.jsonl").open("a") as fh:
        fh.write('["act.batch.rolled_back"]\n')
    steps = ns.recommend(_state(tmp_path))
    ids = _ids(steps)
    assert "pending-batches" not in ids and "residue" not in ids
    _assert_parses(steps)


def test_non_object_first_event_has_no_repo(tmp_path: Path) -> None:
    d = tmp_path / "r"
    d.mkdir()
    (d / "events.jsonl").write_text("[1, 2]\n")
    assert ns._repo_of(d, {}) is None
