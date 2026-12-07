"""Tests for the ``ariadne gc`` feature (ariadne/features/gc_runs.py)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _gc_runs_fs as fs
from ariadne.features import gc_runs as gc

DAY = 86400.0
NOW = time.time()


def _run(root: Path, name: str, *, spec: str = "s1", dry_run: bool = False, age_days: float = 10.0,
         repo: str | None = None, summary: bool = True, payload: int = 100) -> Path:
    d = root / name
    d.mkdir(parents=True)
    ts = NOW - age_days * DAY
    start = {"ts": ts, "event": "pipeline.start", "spec": spec, "dry_run": dry_run, "repo": repo}
    (d / "events.jsonl").write_text(json.dumps(start) + "\n")
    if summary:
        (d / "summary.json").write_text(json.dumps({"spec": spec, "dry_run": dry_run, "repo": repo}))
    (d / "diff.patch").write_text("x" * payload)
    for p in (d, *d.iterdir()):
        os.utime(p, (ts, ts))
    return d


def _cache(cache_root: Path, repo: str | Path, *, manifest: bool = True, age_days: float = 5.0) -> Path:
    d = cache_root / gc.cache_name(repo)
    d.mkdir(parents=True)
    if manifest:
        (d / "manifest.json").write_text(json.dumps({"mode": "offline", "saved_at": NOW - age_days * DAY}))
    (d / "dense.npy").write_bytes(b"\0" * 64)
    ts = NOW - age_days * DAY
    for p in (d, *d.iterdir()):
        os.utime(p, (ts, ts))
    return d


def _report(root: Path, yes: bool = False, hints: list[Path] | None = None, **policy: object) -> dict:
    return gc.build_report(root, root / ".index", gc.Policy(**policy), repo_hints=hints or [], yes=yes, now=NOW)


def _actions(report: dict, key: str = "runs") -> dict[str, str]:
    return {e["name"]: e["action"] for e in report[key]}


def test_list_only_reports_sizes_and_ages_and_deletes_nothing(tmp_path: Path) -> None:
    _run(tmp_path, "a", payload=1000, age_days=3)
    report = _report(tmp_path)
    (row,) = report["runs"]
    assert row["action"] == "keep" and row["bytes"] >= 1000 and row["files"] == 3
    assert row["age_days"] == pytest.approx(3, abs=0.01) and row["spec"] == "s1"
    assert report["dry_run"] is True and report["totals"]["selected_bytes"] == 0
    assert (tmp_path / "a").is_dir()


def test_keep_last_per_spec(tmp_path: Path) -> None:
    for i in range(3):
        _run(tmp_path, f"a{i}", spec="alpha", age_days=10 - i)
    _run(tmp_path, "b0", spec="beta", age_days=20)
    report = _report(tmp_path, keep_last=1)
    assert _actions(report) == {"a0": "delete", "a1": "delete", "a2": "keep", "b0": "keep"}
    assert report["totals"]["run"]["selected"]["count"] == 2
    assert all((tmp_path / n).is_dir() for n in ("a0", "a1"))  # dry run


def test_older_than_and_only_dry_runs_combine(tmp_path: Path) -> None:
    _run(tmp_path, "old-plan", dry_run=True, age_days=30)
    _run(tmp_path, "old-migrate", dry_run=False, age_days=30)
    _run(tmp_path, "new-plan", dry_run=True, age_days=1)
    report = _report(tmp_path, older_than_days=7, only_dry_runs=True)
    assert _actions(report) == {"old-plan": "delete", "old-migrate": "keep", "new-plan": "keep"}


def test_keep_last_counts_within_dry_runs_and_spec_glob(tmp_path: Path) -> None:
    _run(tmp_path, "p1", spec="req-x", dry_run=True, age_days=5)
    _run(tmp_path, "p2", spec="req-x", dry_run=True, age_days=4)
    _run(tmp_path, "m1", spec="req-x", dry_run=False, age_days=1)
    _run(tmp_path, "o1", spec="other", dry_run=True, age_days=9)
    report = _report(tmp_path, keep_last=1, only_dry_runs=True, spec="req-*")
    assert _actions(report) == {"p1": "delete", "p2": "keep", "m1": "keep", "o1": "keep"}


def test_yes_deletes_and_reports_freed(tmp_path: Path) -> None:
    _run(tmp_path, "old", age_days=30, payload=500)
    _run(tmp_path, "new", age_days=1)
    report = _report(tmp_path, yes=True, older_than_days=7)
    assert _actions(report) == {"old": "deleted", "new": "keep"}
    assert not (tmp_path / "old").exists() and (tmp_path / "new").is_dir()
    assert report["totals"]["freed_bytes"] >= 500 and report["errors"] == []


def test_recent_incomplete_run_is_protected(tmp_path: Path) -> None:
    d = _run(tmp_path, "running", age_days=30, summary=False)
    os.utime(d / "events.jsonl", (NOW - 60, NOW - 60))
    report = _report(tmp_path, older_than_days=7)
    assert _actions(report) == {"running": "protected"}
    report = _report(tmp_path, older_than_days=7, active_grace_s=0)
    assert _actions(report) == {"running": "delete"}


def test_index_caches_orphaned_live_unknown_broken(tmp_path: Path) -> None:
    live_repo = tmp_path / "repos" / "live"
    live_repo.mkdir(parents=True)
    gone_repo = tmp_path / "repos" / "gone"
    _run(tmp_path / "runs", "r1", repo=str(live_repo))
    _run(tmp_path / "runs", "r2", repo=str(gone_repo))
    cache_root = tmp_path / "runs" / ".index"
    _cache(cache_root, live_repo)
    _cache(cache_root, gone_repo)
    _cache(cache_root, tmp_path / "mystery")
    broken = _cache(cache_root, tmp_path / "half", manifest=False)
    report = _report(tmp_path / "runs", index_caches=True)
    by = {c["name"]: (c["status"], c["action"]) for c in report["index_caches"]}
    assert by[gc.cache_name(live_repo)] == ("live", "keep")
    assert by[gc.cache_name(gone_repo)] == ("orphaned", "delete")
    assert by[gc.cache_name(tmp_path / "mystery")] == ("unknown", "keep")
    assert by[broken.name] == ("broken", "delete")
    assert all(r["action"] == "keep" for r in report["runs"])
    report = _report(tmp_path / "runs", yes=True, index_caches=True, include_unknown=True)
    assert sorted(p.name for p in cache_root.iterdir()) == [gc.cache_name(live_repo)]


def test_repo_hint_identifies_cache(tmp_path: Path) -> None:
    repo = tmp_path / "hinted"
    repo.mkdir()
    (tmp_path / "runs").mkdir()
    _cache(tmp_path / "runs" / ".index", repo)
    report = _report(tmp_path / "runs", hints=[repo])
    assert report["index_caches"][0]["status"] == "live"
    assert report["index_caches"][0]["repo"] == str(repo.resolve())


def test_symlinks_and_unknown_dirs_never_deleted(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    outside = _run(tmp_path / "elsewhere", "victim", age_days=100)
    root.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "notes").mkdir()
    (root / "notes" / "keep.txt").write_text("mine")
    _run(root, "old", age_days=100)
    report = _report(root, yes=True, older_than_days=1, keep_last=0)
    assert _actions(report) == {"old": "deleted"}
    assert {e["name"]: e["action"] for e in report["other"]} == {"link": "protected", "notes": "protected"}
    assert outside.is_dir() and (root / "notes" / "keep.txt").is_file() and (root / "link").is_symlink()


def test_cache_outside_out_dir_is_protected(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    ext = tmp_path / "ext-cache"
    d = _cache(ext, tmp_path / "half", manifest=False)
    report = gc.build_report(root, ext, gc.Policy(index_caches=True), repo_hints=[], yes=True, now=NOW)
    assert report["index_caches"][0]["action"] == "protected"
    assert d.is_dir()


def test_safe_rmtree_refuses_root_and_symlink(tmp_path: Path) -> None:
    inner = tmp_path / "a"
    inner.mkdir()
    (tmp_path / "ln").symlink_to(inner, target_is_directory=True)
    with pytest.raises(OSError):
        fs.safe_rmtree(tmp_path, tmp_path)
    with pytest.raises(OSError):
        fs.safe_rmtree(tmp_path / "ln", tmp_path)
    with pytest.raises(OSError):
        fs.safe_rmtree(inner / ".." / "..", tmp_path)
    assert inner.is_dir()
    assert fs.human_size(1536) == "1.5 KiB" and fs.human_size(10) == "10 B"


@pytest.mark.parametrize("policy", [{"keep_last": -1}, {"older_than_days": -2.0}, {"include_unknown": True}])
def test_invalid_policy_raises(tmp_path: Path, policy: dict) -> None:
    with pytest.raises(ValueError):
        _report(tmp_path, **policy)


def test_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        _report(tmp_path / "nope")


def test_cli_json_dry_run_and_yes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run(tmp_path, "old", age_days=30)
    _run(tmp_path, "new", age_days=1)
    assert main(["gc", "--dir", str(tmp_path), "--older-than", "7"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and _actions(out)["old"] == "delete"
    assert (tmp_path / "old").is_dir()
    assert main(["gc", "--dir", str(tmp_path), "--older-than", "7", "--yes"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert _actions(out)["old"] == "deleted" and not (tmp_path / "old").exists()


def test_cli_table_and_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run(tmp_path, "r", age_days=2)
    assert main(["gc", "--dir", str(tmp_path), "--format", "table", "--keep-last", "0"]) == 0
    text = capsys.readouterr().out
    assert "ACTION" in text and "would free" in text and "--yes" in text
    assert main(["gc", "--dir", str(tmp_path), "--keep-last", "-3"]) == 2
    assert main(["gc", "--dir", str(tmp_path / "missing")]) == 2
