"""Tests for the ``demo-script`` feature (ariadne/features/demo_script.py). Offline, tmp_path only."""
from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import demo_script as ds
from ariadne.features._run_present_data import load_view

from _support import make_run

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"


def _json(run: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> dict:
    assert main(["demo-script", "--run", str(run), "--format", "json", *extra]) == 0
    return json.loads(capsys.readouterr().out)


def test_allocate_sums_and_minimum() -> None:
    secs = ds.allocate([1.0, 1.5, 1.0, 0.5], 300)
    assert sum(secs) == 300 and all(s % 5 == 0 and s >= 5 for s in secs)
    assert secs[1] > secs[0] > secs[3]
    assert ds.allocate([1, 1, 1], 15) == [5, 5, 5]
    assert ds.allocate([], 60) == []


def test_allocate_too_small() -> None:
    with pytest.raises(ValueError):
        ds.allocate([1, 1, 1], 10)


def test_allocate_deterministic_remainder() -> None:
    assert ds.allocate([1, 1, 1], 20) == ds.allocate([1, 1, 1], 20) == [10, 5, 5]


def test_markdown_structure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["demo-script", "--run", str(run), "--minutes", "4"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("# Demo script: Migrate a to b")
    assert "| # | step | time | ends at |" in md and "| 4:00 |" in md
    assert "```bash" in md and "Expected output (from this run):" in md and "Say:" in md
    assert f"ariadne timeline --run {run} --format text" in md
    assert "(pre-recorded)" in md


def test_json_budget_matches_minutes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _json(make_run(tmp_path), capsys, "--minutes", "3")
    assert script["total_s"] == 180
    assert sum(s["seconds"] for s in script["steps"]) == 180
    keys = [s["key"] for s in script["steps"]]
    assert keys[0] == "problem" and keys[-1] == "close"
    assert {"plan", "migrate", "timeline", "outcome", "skips", "guard", "report"} <= set(keys)


def test_expected_snippets_come_from_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steps = {s["key"]: s for s in _json(make_run(tmp_path, blocked=1), capsys)["steps"]}
    assert "6 candidate chunks -> 4 confirmed sites in 2 files" in steps["plan"]["expected"]
    assert "1 kept, 1 rolled back, 1 skipped" in steps["migrate"]["expected"]
    assert "index" in steps["timeline"]["expected"] and "act" in steps["timeline"]["expected"]
    assert "1/4 sites migrated" in steps["outcome"]["expected"]  # the real digest text
    assert "2  type follows value" in steps["skips"]["expected"]
    assert "2 guard decisions, 1 blocked" in steps["guard"]["expected"]
    assert "recall 90.0%, precision 80.0%" in steps["report"]["expected"]


def test_timeline_snippet_keeps_columns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steps = {s["key"]: s for s in _json(make_run(tmp_path), capsys)["steps"]}
    lines = steps["timeline"]["expected"].splitlines()
    assert any(line.startswith("index     ") for line in lines)


def test_dry_run_skips_migration_steps(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    keys = [s["key"] for s in _json(make_run(tmp_path, dry_run=True), capsys)["steps"]]
    assert "migrate" not in keys and "outcome" not in keys
    assert "plan" in keys


def test_commands_use_real_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, repo="/Users/someone/src/target")
    steps = {s["key"]: s for s in _json(run, capsys)["steps"]}
    plan_cmd = steps["plan"]["commands"][0]
    assert "--repo /Users/<USER>/src/target" not in plan_cmd  # quoted: the placeholder has <>
    assert shlex.split(plan_cmd)[3] == "/Users/<USER>/src/target"
    assert "<SPEC.json>" in plan_cmd  # spec a-to-b has no file in specs/
    assert steps["timeline"]["commands"] == [f"ariadne timeline --run {run} --format text"]


def test_every_command_exists_in_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    available = ds.available_commands()
    assert {"slides", "card", "demo-script"} <= available
    for step in _json(make_run(tmp_path), capsys)["steps"]:
        for cmd in step["commands"]:
            assert shlex.split(cmd)[0] == "ariadne" and shlex.split(cmd)[1] in available


def test_commands_filtered_to_available(tmp_path: Path) -> None:
    view = load_view(make_run(tmp_path))
    script = ds.build_script(view, minutes=5, artifacts_dir="/tmp/x", snippet_lines=10, commands={"plan"})
    cmds = [c for s in script["steps"] for c in s["commands"]]
    assert cmds and all(c.startswith("ariadne plan ") for c in cmds)


def test_spec_file_lookup() -> None:
    assert ds.spec_file("requests-to-httpx") == "specs/requests-to-httpx.json"
    assert ds.spec_file("no-such-spec-xyz") == "<SPEC.json>"
    assert ds.spec_file("") == "<SPEC.json>"


def test_quote() -> None:
    assert ds._q("runs/a-b_c.1") == "runs/a-b_c.1"
    assert ds._q("/a b/c") == "'/a b/c'"
    assert ds._q("") == "''"


def test_secrets_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, description=f"uses {FAKE_KEY}", extra_reason=f" {FAKE_KEY}")
    assert main(["demo-script", "--run", str(run)]) == 0
    assert FAKE_KEY not in capsys.readouterr().out


def test_snippet_lines_cap(tmp_path: Path) -> None:
    view = load_view(make_run(tmp_path))
    script = ds.build_script(view, minutes=5, artifacts_dir="/tmp/x", snippet_lines=2)
    for step in script["steps"]:
        lines = step["expected"].splitlines()
        assert len(lines) <= 3
        if len(lines) == 3:
            assert lines[-1].startswith("... (")


def test_artifacts_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steps = {s["key"]: s for s in _json(make_run(tmp_path), capsys, "--artifacts-dir", "/tmp/talk/")["steps"]}
    assert any("--out /tmp/talk/deck.html" in c for c in steps["report"]["commands"])


def test_out_and_bad_minutes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    out = tmp_path / "demo.md"
    assert main(["demo-script", "--run", str(run), "--out", str(out)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["written"] == str(out.resolve()) and info["total_s"] == 300
    assert out.read_text().startswith("# Demo script")
    assert main(["demo-script", "--run", str(run), "--minutes", "0"]) == 2
    assert main(["demo-script", "--run", str(run), "--minutes", "0.5"]) == 2  # 30 s < 9 steps x 5 s
    assert main(["demo-script", "--run", str(run), "--minutes", "500"]) == 2
    assert main(["demo-script", "--run", str(run), "--out", str(run / "summary.json")]) == 2


def test_minutes_from_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _json(make_run(tmp_path), capsys, "--set", "features.demo-script.minutes=2")
    assert script["total_s"] == 120


def test_deterministic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["demo-script", "--run", str(run)]) == 0
    a = capsys.readouterr().out
    assert main(["demo-script", "--run", str(run)]) == 0
    assert capsys.readouterr().out == a


def test_missing_run(tmp_path: Path) -> None:
    assert main(["demo-script", "--run", str(tmp_path / "nope")]) == 2


def test_spec_file_refuses_path_traversal_from_run() -> None:
    assert ds.spec_file("../specs/requests-to-httpx") == "<SPEC.json>"
    assert ds.spec_file("/etc/passwd") == "<SPEC.json>"


def test_fence_survives_backticks_in_run_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, title="x ``` y")
    assert main(["demo-script", "--run", str(run)]) == 0
    md = capsys.readouterr().out
    assert "````text" in md and "\n````\n" in md


def test_total_matches_allocated_seconds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _json(make_run(tmp_path), capsys, "--minutes", "5.01")
    assert script["total_s"] == sum(s["seconds"] for s in script["steps"]) == 300
