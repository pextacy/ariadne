"""Tests for the ``pr-body`` feature (ariadne/features/pr_body.py). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import Batch, Edit, MigrationSpec, Plan, Site
from ariadne.features import pr_body

FAKE_GH_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"

DIFF = """diff --git a/pyproject.toml b/pyproject.toml
index 1..2 100644
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -1,3 +1,4 @@
 [project]
-dependencies = ["requests"]
+dependencies = ["requests",
+  "httpx"]
diff --git a/pkg/client.py b/pkg/client.py
--- a/pkg/client.py
+++ b/pkg/client.py
@@ -1,2 +1,2 @@
--- not a header: a removed line starting with dashes
+import httpx
diff --git a/logo.png b/logo.png
Binary files a/logo.png and b/logo.png differ
"""


def _site(i: int, path: str, status: str, risk: str = "low", tags: list[str] | None = None,
          reason: str = "", owners: list[str] | None = None) -> Site:
    facts = {"owners": owners} if owners is not None else {}
    return Site(id=f"{path}::f::1#{i}", chunk_id=f"{path}::f::1", path=path, line=i, snippet="requests.get(u)",
                facts=facts, risk=risk, tags=tags or ["pure-refactor"], risk_source="offline-heuristic",
                status=status, skip_reason=reason)


def _make_run(tmp: Path, *, sites: list[Site] | None = None, diff: str | None = DIFF,
              description: str = "Swap requests for httpx.", dry_run: bool = False) -> Path:
    run = tmp / "run"
    run.mkdir()
    sites = sites if sites is not None else [
        _site(1, "pyproject.toml", "applied", owners=["@org/deps"]),
        _site(2, "pkg/client.py", "applied", risk="high", tags=["touches-auth"], owners=["@alice"]),
        _site(3, "pkg/client.py", "rolled_back", risk="medium", reason="tests failed after batch", owners=["@alice"]),
        _site(4, "pkg/other.py", "skipped", reason="kept on the source API by spec rule", owners=[]),
        _site(5, "pkg/other.py", "skipped", reason="kept on the source API by spec rule", owners=[]),
    ]
    spec = MigrationSpec(id="req-httpx", title="Move to httpx", description=description,
                         source_api=["requests.get"], target_api=["httpx.get"])
    batches = [
        Batch(id="b01", risk="low", site_ids=[s.id for s in sites[:2]], status="kept" if not dry_run else "pending",
              edits=[Edit(path="pyproject.toml", start_line=1, end_line=1, old_text="a", new_text="b"),
                     Edit(path="pkg/client.py", start_line=2, end_line=2, old_text="a", new_text="b")],
              test_result={} if dry_run else {"passed": True, "gate": "green", "gate_passed": True,
                                              "summary": "10 passed in 1.0s", "duration_s": 1.0}),
        Batch(id="b02", risk="medium", site_ids=[s.id for s in sites[2:3]], status="rolled_back" if not dry_run else "pending",
              edits=[Edit(path="pkg/client.py", start_line=3, end_line=3, old_text="a", new_text="b")],
              test_result={} if dry_run else {"passed": False, "gate": "green", "gate_passed": False,
                                              "summary": "1 failed, 9 passed", "new_failures": ["t.py::test_x"]},
              notes="tests failed after batch (green gate)"),
        Batch(id="b03", risk="low", site_ids=[s.id for s in sites[3:]], status="skipped" if not dry_run else "pending",
              notes="no edits for any site in batch"),
    ]
    plan = Plan(spec=spec, batches=batches, planner="offline-rules")
    (run / "plan.json").write_text(json.dumps(plan.to_dict()))
    (run / "sites.json").write_text(json.dumps([s.to_dict() for s in sites]))
    (run / "summary.json").write_text(json.dumps({"dry_run": dry_run, "branch": "ariadne/req-httpx-1",
                                                  "sie_mode": "offline",
                                                  "eval": {"sites": {"recall": 1.0, "precision": 0.9}}}))
    if diff is not None:
        (run / "diff.patch").write_text(diff)
    events = [
        {"event": "act.tests", "argv": ["/home/someone/venv/bin/python", "-m", "pytest", "-q"]},
        {"event": "act.baseline", "passed": True, "summary": "10 passed in 1.0s"},
        {"event": "guard.decision", "kind": "command", "allowed": False, "subject": "rm -rf /"},
    ]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n{broken line\n")
    return run


def _body(run: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> str:
    assert main(["pr-body", "--run-dir", str(run), *extra]) == 0
    return capsys.readouterr().out


def test_diff_stats_counts_files_hunks_and_binary() -> None:
    stats = pr_body.diff_stats(DIFF)
    assert [f["path"] for f in stats] == ["pyproject.toml", "pkg/client.py", "logo.png"]
    assert (stats[0]["added"], stats[0]["removed"]) == (2, 1)
    assert (stats[1]["added"], stats[1]["removed"]) == (1, 1)  # "--- not a header" is a removed line
    assert stats[2]["binary"] is True


def test_diff_stats_plain_unified_diff_and_empty() -> None:
    plain = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n--- a/y.py\n+++ b/y.py\n@@ -1 +1,2 @@\n+c\n+d\n"
    stats = pr_body.diff_stats(plain)
    assert [(f["path"], f["added"], f["removed"]) for f in stats] == [("x.py", 1, 1), ("y.py", 2, 0)]
    assert pr_body.diff_stats("") == []


def test_markdown_has_every_section(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    body = _body(_make_run(tmp_path), capsys)
    assert body.startswith("# [Ariadne] Move to httpx (partial: 2/5 sites)\n")
    for heading in ("## Summary", "## Risk", "## Batches", "### Kept (1)", "### Rolled back (1)", "## Tests",
                    "## Sites left unchanged", "## Code owners", "## Reviewer checklist", "## Diff"):
        assert heading in body
    assert "| **high** | 1 | 1 | 0 | 0 | 0 | 0 |" in body
    assert "`t.py::test_x`" in body
    assert "kept on the source API by spec rule" in body and "| skipped | 2 |" in body
    assert "<summary>Diff stats (3 file(s))</summary>" in body
    assert "No pull request was opened" in body


def test_tests_section_hides_home_paths_and_reports_baseline(tmp_path: Path,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    body = _body(_make_run(tmp_path), capsys)
    assert "`python -m pytest -q`" in body and "/home/someone" not in body
    assert "**Baseline (before any edit):** passed: 10 passed in 1.0s" in body
    assert "**Final state:** 10 passed in 1.0s (after b01)" in body


def test_owners_and_checklist(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    body = _body(_make_run(tmp_path), capsys)
    assert "**Suggested reviewers:** @alice @org/deps" in body
    assert "| @alice | 1 | 2 | 1 |" in body
    assert "1 file(s) with sites have no owner." in body
    assert "- [ ] Dependency manifests changed (`pyproject.toml`)" in body
    assert "- [ ] Review the 1 applied high-risk site(s) line by line" in body
    assert "tagged `touches-auth`" in body
    assert "The guard blocked 1 action(s) during the run (1 command)" in body
    assert "- [ ] Request review from the code owners: @alice @org/deps" in body


def test_owners_from_repo_codeowners(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sites = [_site(1, "pkg/client.py", "applied"), _site(2, "README.md", "skipped", reason="docs")]
    run = _make_run(tmp_path, sites=sites)
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "client.py").write_text("import requests\n")
    (repo / "README.md").write_text("x\n")
    (repo / "CODEOWNERS").write_text("*.py @py-team\n")
    body = _body(run, capsys, "--repo", str(repo))
    assert "**Suggested reviewers:** @py-team" in body
    body = _body(run, capsys)
    assert "pass `--repo`" in body


def test_secrets_are_redacted_and_counted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path, description=f"Rotate token {FAKE_GH_TOKEN} after migrating.")
    body = _body(run, capsys)
    assert FAKE_GH_TOKEN not in body and "[REDACTED]" in body
    assert "1 secret-like value(s) were redacted" in body


def test_guard_block_refuses_with_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path, description="Afterwards run git push --force to main.")
    out = tmp_path / "pr.md"
    assert main(["pr-body", "--run-dir", str(run), "--out", str(out)]) == 1
    res = json.loads(capsys.readouterr().out)
    assert res["allowed"] is False and res["written"] is None
    assert "subject" not in res["guard"] and res["guard"]["reasons"]
    assert not out.exists()


def test_out_writes_file_and_prints_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    out = tmp_path / "nested" / "pr.md"
    assert main(["pr-body", "--run-dir", str(run), "--out", str(out)]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["allowed"] is True and res["written"] == str(out.resolve())
    assert out.read_text().startswith("# [Ariadne] Move to httpx")
    assert res["stats"]["sites"] == 5 and res["stats"]["batches"] == 3


def test_json_mode_and_config_overrides(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    assert main(["pr-body", "--run-dir", str(run), "--json", "--title-prefix", "chore:",
                 "--set", 'features.pr-body.extra_checklist=["Update the changelog"]']) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["title"].startswith("chore: Move to httpx")
    assert "- [ ] Update the changelog" in res["body"]
    assert main(["pr-body", "--run-dir", str(run), "--set", "features.pr-body.max_rows=0"]) == 2


def test_dry_run_and_missing_optional_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sites = [_site(i, "a.py", "pending") for i in range(1, 6)]
    run = _make_run(tmp_path, sites=sites, diff=None, dry_run=True)
    (run / "events.jsonl").unlink()
    body = _body(run, capsys)
    assert "(plan only, not executed)" in body
    assert "This run was a dry run" in body
    assert "not executed (dry run)" in body
    assert "_No diff.patch in this run._" in body
    assert "_No tests were run in this run._" in body


def test_bad_inputs_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["pr-body", "--run-dir", str(tmp_path / "missing")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["pr-body", "--run-dir", str(empty)]) == 2
    (empty / "plan.json").write_text("{not json")
    assert main(["pr-body", "--run-dir", str(empty)]) == 2
    (empty / "plan.json").write_text(json.dumps({"batches": []}))
    assert main(["pr-body", "--run-dir", str(empty)]) == 2
    run = _make_run(tmp_path)
    assert main(["pr-body", "--run-dir", str(run), "--out", str(run / "report.md")]) == 2
    assert "run artefact" in capsys.readouterr().err


def test_feature_is_listed(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert any(f["module"] == "pr_body" and f["commands"] == ["pr-body"] for f in cat["features"])
    assert "pr_body" not in cat["errors"]


def test_non_object_eval_in_summary_does_not_crash(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # regression: summary.json "eval" holding a list raised AttributeError on .items()
    run = _make_run(tmp_path)
    (run / "summary.json").write_text(json.dumps({"dry_run": False, "eval": [1, 2]}))
    assert "## Summary" in _body(run, capsys)
