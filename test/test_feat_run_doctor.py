"""Tests for the ``run-doctor`` feature (ariadne/features/run_doctor.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_doctor as rd

PATCH = """\
diff --git a/pkg/api.py b/pkg/api.py
--- a/pkg/api.py
+++ b/pkg/api.py
@@ -1,2 +1,2 @@
-import requests
+import httpx
 x = 1
"""


def make_run(root: Path, name: str = "run", *, dry: bool = False) -> Path:
    run = root / name
    run.mkdir(parents=True)
    sites = [{"id": "s1", "path": "pkg/api.py", "status": "pending" if dry else "applied", "risk": "low"},
             {"id": "s2", "path": "pkg/b.py", "status": "pending" if dry else "rolled_back", "risk": "high"}]
    plan = {"spec": {"id": "demo"}, "batches": [
        {"id": "b01", "status": "pending" if dry else "kept", "site_ids": ["s1"], "edits": [] if dry else [
            {"path": "pkg/api.py", "start_line": 1, "end_line": 1, "old_text": "import requests",
             "new_text": "import httpx", "site_ids": ["s1"]}]},
        {"id": "b02", "status": "pending" if dry else "rolled_back", "site_ids": ["s2"], "edits": [] if dry else [
            {"path": "pkg/b.py", "start_line": 3, "end_line": 3, "old_text": "a", "new_text": "b", "site_ids": ["s2"]}]},
    ]}
    summary = {"spec": "demo", "dry_run": dry, "n_sites": 2, "n_batches": 2, "n_candidates": 1,
               "batches": {"pending": 2} if dry else {"kept": 1, "rolled_back": 1},
               "site_status": {"pending": 2} if dry else {"applied": 1, "rolled_back": 1}}
    events = [{"ts": 1.0, "event": "pipeline.start", "dry_run": dry}]
    if not dry:
        events += [{"ts": 2.0, "event": "act.batch.start", "batch": "b01"},
                   {"ts": 3.0, "event": "act.batch.kept", "batch": "b01"},
                   {"ts": 4.0, "event": "act.batch.rolled_back", "batch": "b02"}]
    events.append({"ts": 5.0, "event": "pipeline.done"})
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps(summary))
    (run / "candidates.json").write_text(json.dumps({"queries": [], "candidates": [{"id": 1}]}))
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    if not dry:
        (run / "diff.patch").write_text(PATCH)
        (run / "report.md").write_text("# report\n")
        (run / "report.json").write_text(json.dumps({"summary": {"n_sites": 2, "n_batches": 2,
                                                                 "batch_status": {"kept": 1, "rolled_back": 1}},
                                                     "batches": plan["batches"], "sites": sites}))
        for sid, rel in (("s001", "pkg/api.py"), ("s002", "pkg/b.py")):
            d = run / "snapshots" / sid
            (d / "files" / rel).parent.mkdir(parents=True)
            (d / "files" / rel).write_text("old\n")
            (d / "manifest.json").write_text(json.dumps({"existing": [rel], "missing": [], "new_dirs": []}))
    return run


def checks(result: dict, severity: str = "error") -> list[str]:
    return [f["message"] for f in result["findings"] if f["severity"] == severity]


def test_clean_migrate_run(tmp_path: Path) -> None:
    r = rd.diagnose(make_run(tmp_path))
    assert r["ok"] and r["kind"] == "migrate" and r["findings"] == [] and r["n_snapshots"] == 2


def test_clean_dry_run(tmp_path: Path) -> None:
    r = rd.diagnose(make_run(tmp_path, dry=True))
    assert r["ok"] and r["kind"] == "dry" and r["findings"] == []


def test_missing_migrate_files(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "report.md").unlink()
    (run / "diff.patch").unlink()
    errs = checks(rd.diagnose(run))
    assert any("lacks report.md" in e for e in errs) and any("lacks diff.patch" in e for e in errs)


def test_missing_snapshots_dir(tmp_path: Path) -> None:
    import shutil

    run = make_run(tmp_path)
    shutil.rmtree(run / "snapshots")
    assert any("snapshots/ is missing" in e for e in checks(rd.diagnose(run)))


def test_unparsable_json(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "sites.json").write_text("[{")
    r = rd.diagnose(run)
    assert not r["ok"] and any(f["check"] == "json" and "sites.json" in f["message"] for f in r["findings"])


def test_unknown_site_reference(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    plan = json.loads((run / "plan.json").read_text())
    plan["batches"][0]["site_ids"].append("ghost")
    (run / "plan.json").write_text(json.dumps(plan))
    assert any("unknown site ghost" in e for e in checks(rd.diagnose(run)))


def test_invalid_batch_status_and_duplicate_id(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    plan = json.loads((run / "plan.json").read_text())
    plan["batches"][1]["status"] = "exploded"
    plan["batches"].append(dict(plan["batches"][0]))
    (run / "plan.json").write_text(json.dumps(plan))
    errs = checks(rd.diagnose(run))
    assert any("invalid status 'exploded'" in e for e in errs) and any("duplicate batch id b01" in e for e in errs)


def test_summary_count_mismatch(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    s = json.loads((run / "summary.json").read_text())
    s["n_sites"], s["batches"]["kept"] = 5, 3
    (run / "summary.json").write_text(json.dumps(s))
    errs = checks(rd.diagnose(run))
    assert any("n_sites=5" in e for e in errs) and any("batches.kept=3" in e for e in errs)


def test_report_count_mismatch(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    rep = json.loads((run / "report.json").read_text())
    rep["sites"] = rep["sites"][:1]
    (run / "report.json").write_text(json.dumps(rep))
    assert any("len(sites)=1" in e for e in checks(rd.diagnose(run)))


def test_applied_site_in_rolled_back_batch(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    sites = json.loads((run / "sites.json").read_text())
    sites[1]["status"] = "applied"
    (run / "sites.json").write_text(json.dumps(sites))
    assert any("s2 is applied but its batch b02" in e for e in checks(rd.diagnose(run)))


def test_events_malformed_and_backwards(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    lines = (run / "events.jsonl").read_text().splitlines()
    lines.insert(2, "garbage")
    lines.insert(3, json.dumps({"ts": 0.5, "event": "late"}))
    (run / "events.jsonl").write_text("\n".join(lines))
    r = rd.diagnose(run)
    assert any("not JSON" in e for e in checks(r))
    assert any("ts goes back" in w for w in checks(r, "warning"))


def test_event_outcome_disagrees_with_plan(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    with (run / "events.jsonl").open("a") as f:
        f.write(json.dumps({"ts": 9.0, "event": "act.batch.kept", "batch": "b02"}) + "\n")
    errs = checks(rd.diagnose(run))
    assert any("batch b02 as kept, plan.json says rolled_back" in e for e in errs)


def test_missing_pipeline_done_is_error_with_summary(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    lines = (run / "events.jsonl").read_text().splitlines()[:-1]
    (run / "events.jsonl").write_text("\n".join(lines) + "\n")
    assert any("no pipeline.done" in e for e in checks(rd.diagnose(run)))


def test_diff_unparsable_and_unexpected_file(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "diff.patch").write_text(PATCH.replace("pkg/api.py", "other.py"))
    r = rd.diagnose(run)
    assert any("other.py, which no kept batch edits" in e for e in checks(r))
    assert any("edits pkg/api.py but diff.patch" in w for w in checks(r, "warning"))
    (run / "diff.patch").write_text("@@ -1 +1 @@\n-a\n+b\n")
    assert any("does not parse" in e for e in checks(rd.diagnose(run)))


def test_snapshot_manifest_vs_files(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "snapshots" / "s001" / "files" / "pkg" / "api.py").unlink()
    (run / "snapshots" / "s002" / "files" / "extra.txt").write_text("x")
    r = rd.diagnose(run)
    assert any("copy is missing" in e for e in checks(r))
    assert any("extra.txt" in w for w in checks(r, "warning"))


def test_applied_batch_without_snapshot(tmp_path: Path) -> None:
    import shutil

    run = make_run(tmp_path)
    shutil.rmtree(run / "snapshots" / "s002")
    assert any("batch b02 has no snapshot" in e for e in checks(rd.diagnose(run)))


def test_kind_override_when_unknown(tmp_path: Path) -> None:
    run = make_run(tmp_path, dry=True)
    (run / "summary.json").unlink()
    (run / "events.jsonl").write_text(json.dumps({"ts": 1, "event": "x"}) + "\n")
    r = rd.diagnose(run)
    assert r["kind"] is None and any("run kind unknown" in w for w in checks(r, "warning"))
    assert rd.diagnose(run, kind="migrate")["kind"] == "migrate"


def test_findings_limit_per_check(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "events.jsonl").write_text("\n".join(["bad"] * 10))
    r = rd.diagnose(run, limit=3)
    assert sum(f["check"] == "events" for f in r["findings"]) == 3 and r["suppressed"]["events"] >= 7


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = make_run(tmp_path, "good")
    assert main(["run-doctor", "--run", str(good)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    bad = make_run(tmp_path, "bad")
    (bad / "plan.json").write_text("nope")
    assert main(["run-doctor", "--run", str(bad), "--format", "text"]) == 1
    assert "BAD bad" in capsys.readouterr().out


def test_cli_strict_on_warnings(tmp_path: Path) -> None:
    run = make_run(tmp_path, dry=True)
    sites = json.loads((run / "sites.json").read_text())
    sites[0]["risk"] = "spicy"
    (run / "sites.json").write_text(json.dumps(sites))
    assert main(["run-doctor", "--run", str(run)]) == 0
    assert main(["run-doctor", "--run", str(run), "--strict"]) == 1


def test_cli_all(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_run(tmp_path, "a")
    make_run(tmp_path, "b", dry=True)
    (tmp_path / "not-a-run").mkdir()
    assert main(["run-doctor", "--all", "--dir", str(tmp_path)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["n_runs"] == 2 and doc["n_bad"] == 0


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["run-doctor"]) == 2
    assert main(["run-doctor", "--run", str(tmp_path / "missing")]) == 2
    assert main(["run-doctor", "--run", str(make_run(tmp_path)), "--max-findings", "0"]) == 2


def test_non_object_count_maps_do_not_crash(tmp_path: Path) -> None:
    # regression: summary.batches / report.summary.batch_status holding a list raised AttributeError
    run = make_run(tmp_path)
    s = json.loads((run / "summary.json").read_text())
    s["batches"], s["site_status"] = ["kept"], "x"
    (run / "summary.json").write_text(json.dumps(s))
    r = json.loads((run / "report.json").read_text())
    r.setdefault("summary", {})["batch_status"] = [1]
    (run / "report.json").write_text(json.dumps(r))
    rd.diagnose(run)
