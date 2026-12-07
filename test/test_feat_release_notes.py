"""Tests for the ``release-notes`` feature (ariadne/features/release_notes.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import release_notes as rn

SPEC_A = {"id": "req-to-httpx", "title": "requests to httpx",
          "description": "Swap requests for httpx. httpx does not follow redirects by default. Easy otherwise.",
          "source_api": ["requests.get", "requests.Session"], "target_api": ["httpx.get", "httpx.Client"],
          "rules": [{"scope": "keep", "note": "zeep needs a requests session"}]}
SPEC_B = {"id": "mock-to-unittest", "title": "mock to unittest.mock", "description": "Plain rename.",
          "source_api": ["mock.patch"], "target_api": ["unittest.mock.patch"]}


def _site(sid: str, path: str, line: int, snippet: str, status: str, reason: str = "") -> dict:
    return {"id": sid, "chunk_id": sid.split("#")[0], "path": path, "line": line, "snippet": snippet,
            "status": status, "skip_reason": reason, "risk": "low", "tags": [], "facts": {}}


def make_run(root: Path, name: str, spec: dict, sites: list[dict], *, diff: str | None = None,
             dry: bool = False) -> Path:
    run = root / name
    run.mkdir(parents=True)
    (run / "plan.json").write_text(json.dumps({"spec": spec, "batches": [], "planner": "offline-rules"}))
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"spec": spec["id"], "dry_run": dry}))
    if diff is not None:
        (run / "diff.patch").write_text(diff)
    return run


DIFF1 = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-requests.get(u)\n+httpx.get(u)\n"
DIFF2 = ("diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n-x\n+y\n-z\n+w\n"
         "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n@@ -3 +3 @@\n-requests.Session()\n+httpx.Client()\n")


@pytest.fixture()
def runs(tmp_path: Path) -> list[Path]:
    r1 = make_run(tmp_path, "r1-20261201-100000", SPEC_A, [
        _site("a.py::f::1#1", "a.py", 1, "requests.get(u)", "applied"),
        _site("b.py::g::1#3", "b.py", 3, "requests.Session()", "rolled_back", "tests failed"),
        _site("c.py::h::1#9", "c.py", 9, "requests.get(v)", "skipped", "kept by rule")], diff=DIFF1)
    r2 = make_run(tmp_path, "r2-20261202-100000", SPEC_A, [
        _site("a.py::f::1#1", "a.py", 1, "requests.get(u)", "skipped", "already done"),
        _site("b.py::g::1#3", "b.py", 3, "requests.Session()", "applied"),
        _site("c.py::h::1#9", "c.py", 9, "requests.get(v)", "skipped", "kept by rule")], diff=DIFF2)
    r3 = make_run(tmp_path, "r3-20261203-100000", SPEC_B, [
        _site("t.py::t::1#2", "t.py", 2, "mock.patch('x')", "pending")], dry=True)
    return [r1, r2, r3]


def test_select_runs_orders_and_skips_dry(runs: list[Path]) -> None:
    kept, skipped = rn.select_runs([runs[1], runs[0], runs[2]], None, None, include_dry=False)
    assert [r.name for r in kept] == [runs[0].name, runs[1].name]
    assert skipped == [{"run": runs[2].name, "reason": "dry run (use --include-dry-runs)"}]
    kept, _ = rn.select_runs(runs, None, None, include_dry=True)
    assert len(kept) == 3


def test_aggregate_merges_sites_across_runs(runs: list[Path]) -> None:
    kept, _ = rn.select_runs(runs[:2], None, None, include_dry=False)
    (sec,) = rn.aggregate(kept, dict(rn.DEFAULTS))
    assert sec["spec"] == "req-to-httpx" and sec["sites"] == {"total": 3, "migrated": 2}
    apis = {a["api"]: a for a in sec["migrated_apis"]}
    assert apis["requests.get"]["target"] == "httpx.get" and apis["requests.Session"]["target"] == "httpx.Client"
    files = {f["path"]: f for f in sec["files_touched"]}
    assert list(files) == ["a.py", "b.py"]
    assert files["a.py"]["runs"] == [runs[0].name, runs[1].name] and files["a.py"]["added"] == 2  # newest run wins
    assert sec["not_migrated"] == [{"status": "skipped", "reason": "kept by rule", "sites": 1, "examples": ["c.py:9"]}]
    assert any("does not follow redirects" in b for b in sec["breaking_notes"])
    assert "Kept on the old API by design: zeep needs a requests session" in sec["breaking_notes"]


def test_group_by_spec(runs: list[Path]) -> None:
    kept, _ = rn.select_runs(runs, None, None, include_dry=True)
    sections = rn.aggregate(kept, dict(rn.DEFAULTS))
    assert [s["spec"] for s in sections] == ["mock-to-unittest", "req-to-httpx"]
    assert sections[0]["sites"]["migrated"] == 0 and sections[0]["migrated_apis"] == []


def test_markdown_render(runs: list[Path]) -> None:
    kept, _ = rn.select_runs(runs, None, None, include_dry=True)
    md = rn.render_markdown(rn.aggregate(kept, dict(rn.DEFAULTS)), dict(rn.DEFAULTS), title="v2.0.0")
    assert md.startswith("# v2.0.0\n") and "## requests to httpx (`req-to-httpx`)" in md
    assert "- `requests.get` -> `httpx.get`: 1 site(s) in 1 file(s)" in md
    assert "### Files touched (2)" in md and "touched by 2 runs" in md
    assert "- _None: no site was applied._" in md and "## Contributors" in md and "_TODO" in md


def test_max_items_caps_lists(tmp_path: Path) -> None:
    sites = [_site(f"f{i}.py::x::1#1", f"f{i}.py", 1, "requests.get(u)", "skipped", f"reason {i}") for i in range(5)]
    run = make_run(tmp_path, "r", SPEC_A, sites)
    kept, _ = rn.select_runs([run], None, None, include_dry=False)
    opts = {**rn.DEFAULTS, "max_items": 2}
    md = rn.render_markdown(rn.aggregate(kept, opts), opts, title="t")
    assert "- ... and 3 more reasons" in md


def test_since_scans_runs_dir(runs: list[Path], tmp_path: Path) -> None:
    (tmp_path / "not-a-run").mkdir()
    kept, skipped = rn.select_runs(None, tmp_path, rn_since("2026-12-02"), include_dry=False)
    assert [r.name for r in kept] == [runs[1].name] and skipped[0]["run"] == runs[2].name
    with pytest.raises(ValueError):
        rn.select_runs(None, tmp_path / "missing", None, include_dry=False)


def rn_since(text: str) -> float | None:
    from ariadne.features.runs_list import parse_since

    return parse_since(text)


def test_cli_markdown_json_and_out(runs: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["release-notes", "--runs", str(runs[0]), str(runs[1]), "--title", "v1"]) == 0
    assert capsys.readouterr().out.startswith("# v1\n")
    assert main(["release-notes", "--since", "2026-12-01", "--runs-dir", str(tmp_path), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [s["spec"] for s in data["specs"]] == ["req-to-httpx"] and len(data["skipped_runs"]) == 1
    out = tmp_path / "notes" / "RELEASE.md"
    assert main(["release-notes", "--runs", *map(str, runs), "--include-dry-runs", "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["specs"] == ["mock-to-unittest", "req-to-httpx"] and out.read_text().startswith("# Release notes")


def test_cli_bad_input(runs: list[Path], tmp_path: Path) -> None:
    assert main(["release-notes"]) == 2
    assert main(["release-notes", "--runs", str(tmp_path / "nope")]) == 2
    assert main(["release-notes", "--since", "yesterday", "--runs-dir", str(tmp_path)]) == 2
    assert main(["release-notes", "--runs", str(runs[0]), "--out", str(runs[0] / "notes.md")]) == 2
