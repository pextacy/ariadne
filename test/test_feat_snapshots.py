"""Tests for the ``snapshots`` feature (ariadne/features/snapshots.py)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import snapshots as sn

API_V0 = "import requests\nx = 1\n"
API_V1 = "import httpx\nx = 1\n"


def _snap(root: Path, sid: str, files: dict[str, str], missing: list[str] | None = None) -> None:
    d = root / sid
    for rel, text in files.items():
        (d / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / "files" / rel).write_text(text)
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"existing": sorted(files), "missing": missing or [],
                                                 "new_dirs": []}))


def make_run(root: Path, *, repo: Path | None = None, snapshot_ids: bool = False) -> Path:
    """b01 (kept) edits pkg/api.py; b02 (rolled back) edits pkg/api.py again and creates pkg/new.py."""
    run = root / "run"
    run.mkdir(parents=True)
    _snap(run / "baseline" / "snapshots", "s001", {"pkg/api.py": API_V0, "pkg/util.py": "u = 1\n"})
    _snap(run / "snapshots", "s001", {"pkg/api.py": API_V0})
    _snap(run / "snapshots", "s002", {"pkg/api.py": API_V1}, missing=["pkg/new.py"])
    plan = {"batches": [
        {"id": "b01", "status": "kept", "edits": [{"path": "pkg/api.py", "old_text": "import requests",
                                                   "new_text": "import httpx"}]},
        {"id": "b02", "status": "rolled_back", "edits": [{"path": "pkg/api.py"}, {"path": "pkg/new.py"}]},
    ]}
    (run / "plan.json").write_text(json.dumps(plan))
    sid = (lambda s: {"snapshot_id": s}) if snapshot_ids else (lambda s: {"token": "[redacted]"})
    events = [
        {"ts": 1, "event": "act.workspace.snapshot", "files": ["pkg/api.py", "pkg/util.py"], "created_if_any": [],
         **({} if not snapshot_ids else {"snapshot_id": "s001"})},
        {"ts": 2, "event": "act.batch.start", "batch": "b01"},
        {"ts": 3, "event": "act.workspace.snapshot", "files": ["pkg/api.py"], "created_if_any": [], **sid("s001")},
        {"ts": 4, "event": "act.batch.kept", "batch": "b01"},
        {"ts": 5, "event": "act.batch.start", "batch": "b02"},
        {"ts": 6, "event": "act.workspace.snapshot", "files": ["pkg/api.py"], "created_if_any": ["pkg/new.py"],
         **sid("s002")},
        {"ts": 7, "event": "act.batch.rolled_back", "batch": "b02"},
    ]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    if repo is not None:
        (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "api.py").write_text(API_V1)
    (repo / "pkg" / "util.py").write_text("u = 1\n")
    return repo


def loaded(run: Path) -> list[dict]:
    snaps = sn.discover(run)
    sn.assign_batches(run, snaps)
    return snaps


def test_discover_order_and_ids(tmp_path: Path) -> None:
    assert [s["id"] for s in sn.discover(make_run(tmp_path))] == ["baseline/s001", "s001", "s002"]


def test_batches_from_events_by_file_set(tmp_path: Path) -> None:
    snaps = loaded(make_run(tmp_path))
    assert [(s["batch"], s["batch_source"]) for s in snaps] == [
        ("(baseline)", "events"), ("b01", "events"), ("b02", "events")]
    assert snaps[2]["batch_status"] == "rolled_back"


def test_batches_from_snapshot_id(tmp_path: Path) -> None:
    snaps = loaded(make_run(tmp_path, snapshot_ids=True))
    assert [s["batch"] for s in snaps] == ["(baseline)", "b01", "b02"]


def test_batches_fall_back_to_plan(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "events.jsonl").unlink()
    snaps = loaded(run)
    assert [(s["batch"], s["batch_source"]) for s in snaps] == [
        ("(baseline)", "layout"), ("b01", "plan"), ("b02", "plan")]


def test_plan_fallback_ambiguous_stays_unknown(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "events.jsonl").unlink()
    plan = json.loads((run / "plan.json").read_text())
    plan["batches"].append({"id": "b03", "status": "rolled_back", "edits": [{"path": "pkg/api.py"}]})
    (run / "plan.json").write_text(json.dumps(plan))
    assert loaded(run)[1]["batch"] is None


def test_describe_sizes_and_hashes(tmp_path: Path) -> None:
    d = sn.describe(loaded(make_run(tmp_path))[2])
    assert d["files"] == [{"path": "pkg/api.py", "bytes": len(API_V1), "lines": 2,
                           "sha256": hashlib.sha256(API_V1.encode()).hexdigest()}]
    assert d["missing"] == ["pkg/new.py"] and d["total_bytes"] == len(API_V1)


def test_find_and_file_guards(tmp_path: Path) -> None:
    snaps = loaded(make_run(tmp_path))
    with pytest.raises(ValueError, match="unknown snapshot"):
        sn.find(snaps, "s999")
    s = sn.find(snaps, "s001")
    assert sn._file(s, "pkg/api.py").read_text() == API_V0
    with pytest.raises(ValueError, match="not a file"):
        sn._file(s, "../manifest.json")


def test_diff_states(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "pkg" / "new.py").write_text("created\n")
    snaps = loaded(make_run(tmp_path))
    rows = {r["path"]: r for r in sn.diff_snapshot(sn.find(snaps, "s001"), repo)}
    assert rows["pkg/api.py"]["state"] == "modified" and rows["pkg/api.py"]["added"] == 1
    assert "-import requests" in rows["pkg/api.py"]["diff"]
    rows = {r["path"]: r for r in sn.diff_snapshot(sn.find(snaps, "s002"), repo)}
    assert rows["pkg/api.py"]["state"] == "unchanged" and rows["pkg/new.py"]["state"] == "created"


def test_diff_deleted_and_only(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "pkg" / "util.py").unlink()
    snaps = loaded(make_run(tmp_path))
    rows = sn.diff_snapshot(sn.find(snaps, "baseline/s001"), repo, only=["pkg/util.py"])
    assert [(r["path"], r["state"]) for r in rows] == [("pkg/util.py", "deleted")]


def test_verify_clean(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    assert sn.verify(run, loaded(run)) == []


def test_verify_detects_chain_break(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "snapshots" / "s001" / "files" / "pkg" / "api.py").write_text("tampered\n")
    probs = sn.verify(run, loaded(run))
    assert any("differs from baseline/s001" in p["problem"] for p in probs)


def test_verify_kept_batch_allows_change(tmp_path: Path) -> None:
    run = make_run(tmp_path)  # s002 differs from s001 but b01 (kept) edited pkg/api.py in between
    assert not any(p["snapshot"] == "s002" for p in sn.verify(run, loaded(run)))


def test_verify_manifest_problems(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "snapshots" / "s002" / "files" / "pkg" / "new.py").write_text("oops\n")
    (run / "snapshots" / "s002" / "files" / "pkg" / "api.py").unlink()
    (run / "snapshots" / "s003").mkdir()
    msgs = [p["problem"] for p in sn.verify(run, loaded(run))]
    assert any("copy is missing" in m for m in msgs)
    assert any("not listed in manifest" in m for m in msgs)
    assert any("recorded as missing" in m for m in msgs)
    assert any("no manifest.json" in m for m in msgs)


def test_cli_list_default_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["snapshots", "--run", str(make_run(tmp_path))]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["n_snapshots"] == 3 and doc["snapshots"][1]["batch"] == "b01"


def test_cli_list_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["snapshots", "--run", str(make_run(tmp_path)), "--list", "--format", "text"]) == 0
    out = capsys.readouterr().out
    assert "s002" in out and "batch=b02 [rolled_back]" in out and "(absent)" in out


def test_cli_show(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["snapshots", "--run", str(run), "--show", "s001:pkg/api.py"]) == 0
    assert capsys.readouterr().out == API_V0
    assert main(["snapshots", "--run", str(run), "--show", "s001"]) == 2
    assert main(["snapshots", "--run", str(run), "--show", "s001:pkg/nope.py"]) == 2


def test_cli_diff_uses_summary_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    run = make_run(tmp_path, repo=repo)
    assert main(["snapshots", "--run", str(run), "--diff", "s001", "--format", "text"]) == 0
    out = capsys.readouterr().out
    assert "+import httpx" in out and "1 of 1 file(s) differ" in out
    assert main(["snapshots", "--run", str(run), "--diff", "s001", "--exit-code"]) == 1


def test_cli_diff_needs_repo(tmp_path: Path) -> None:
    assert main(["snapshots", "--run", str(make_run(tmp_path)), "--diff", "s001"]) == 2


def test_cli_verify_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["snapshots", "--run", str(run), "--verify"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    (run / "snapshots" / "s001" / "manifest.json").write_text("{bad")
    assert main(["snapshots", "--run", str(run), "--verify", "--format", "text"]) == 1


def test_cli_rejects_two_actions_and_bad_run(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    assert main(["snapshots", "--run", str(run), "--list", "--verify"]) == 2
    assert main(["snapshots", "--run", str(tmp_path / "missing")]) == 2


def test_read_only(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    run = make_run(tmp_path, repo=repo)
    before = {p: p.read_bytes() for p in list(run.rglob("*")) + list(repo.rglob("*")) if p.is_file()}
    for argv in (["--list"], ["--verify"], ["--diff", "s002"], ["--show", "s001:pkg/api.py"]):
        main(["snapshots", "--run", str(run), *argv])
    after = {p: p.read_bytes() for p in list(run.rglob("*")) + list(repo.rglob("*")) if p.is_file()}
    assert before == after


def test_diff_counts_lines_that_look_like_headers(tmp_path: Path) -> None:
    # Regression: "--i;" removed / "++x" added lines render as "---i;" / "+++x" and were not counted.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.c").write_text("++x;\n")
    run = tmp_path / "run"
    _snap(run / "snapshots", "s001", {"a.c": "--i;\n"})
    row = sn.diff_snapshot(sn.find(sn.discover(run), "s001"), repo)[0]
    assert (row["state"], row["added"], row["removed"]) == ("modified", 1, 1)


def test_manifest_paths_cannot_escape(tmp_path: Path) -> None:
    # Regression: a manifest "missing"/"existing" entry like ../secret or /etc/passwd was read
    # from outside the repo (--diff) or the snapshot (--list hashed it).
    repo = make_repo(tmp_path)
    (tmp_path / "secret").write_text("s\n")
    run = tmp_path / "run"
    _snap(run / "snapshots", "s001", {})
    (run / "snapshots" / "s001" / "manifest.json").write_text(json.dumps(
        {"existing": [str(tmp_path / "secret")], "missing": ["../secret"]}))
    snap = sn.find(sn.discover(run), "s001")
    assert sn.describe(snap)["files"][0]["sha256"] is None
    with pytest.raises(ValueError, match="escapes"):
        sn.diff_snapshot({**snap, "manifest": {"existing": [], "missing": ["../secret"]}}, repo)


def test_non_list_manifest_and_event_fields(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _snap(run / "snapshots", "s001", {"a.py": "x\n"})
    (run / "snapshots" / "s001" / "manifest.json").write_text(json.dumps({"existing": ["a.py"], "missing": "b.py"}))
    (run / "events.jsonl").write_text(json.dumps({"event": "act.workspace.snapshot", "files": "a.py"}) + "\n")
    snaps = loaded(run)
    assert snaps[0]["manifest"] is None and "missing" in snaps[0]["error"]
