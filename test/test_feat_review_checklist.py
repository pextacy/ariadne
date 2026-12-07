"""Tests for the ``checklist`` feature (ariadne/features/review_checklist.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import review_checklist as rc
from ariadne.features._run_digest_data import load_view

SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
SPEC = {"id": "a-to-b", "title": "Move from a to b",
        "description": "Replace a with b. Note that b does not retry by default. Calls become b.call(). "
                       "Custom adapters must be ported by hand.",
        "source_api": ["a.get"], "target_api": ["b.get"],
        "rules": [{"scope": "keep", "file_match": "zeep", "note": "zeep files stay on a"},
                  {"scope": "line", "match": "a\\.get", "replace": "b.get", "note": "a.get -> b.get"}]}


def _site(sid: str, path: str, line: int, *, risk="low", tags=(), status="skipped", reason="", owners=None) -> dict:
    s = {"id": sid, "path": path, "line": line, "risk": risk, "risk_score": 0.5, "tags": list(tags), "status": status,
         "skip_reason": reason, "facts": {}}
    if owners is not None:
        s["facts"]["owners"] = owners
    return s


def make_run(root: Path, *, owners: bool = False, repo: Path | None = None) -> Path:
    run = root / "run1"
    run.mkdir(parents=True)
    o = (lambda *x: list(x)) if owners else (lambda *x: None)
    sites = [
        _site("s1", "pkg/a.py", 3, status="applied", owners=o("@core")),
        _site("s2", "pkg/auth.py", 9, risk="high", tags=["touches-auth"], status="rolled_back",
              reason="tests failed", owners=o("@sec")),
        _site("s3", "pkg/pay.py", 4, risk="medium", tags=["touches-money"], reason="no rule matched",
              owners=o("@billing", "@core")),
        _site("s4", "pkg/pay.py", 8, risk="medium", tags=["touches-money"], reason="no rule matched",
              owners=o("@billing", "@core")),
        _site("s5", "pkg/c.py", 1, reason=f"leaked {SECRET}"),
    ]
    plan = {"spec": SPEC, "planner": "offline-rules", "batches": [
        {"id": "b01", "risk": "low", "site_ids": ["s1"], "status": "kept",
         "edits": [{"path": "pkg/a.py", "start_line": 3, "end_line": 3, "old_text": "a.get()", "new_text": "b.get()"}],
         "test_result": {"passed": True, "gate": "green", "summary": "10 passed in 0.5s"}},
        {"id": "b02", "risk": "high", "site_ids": ["s2"], "status": "rolled_back",
         "edits": [{"path": "pkg/auth.py", "start_line": 9, "end_line": 9, "old_text": "x", "new_text": "y"}],
         "test_result": {"passed": False, "gate": "green", "summary": "1 failed, 9 passed",
                         "new_failures": ["tests/test_auth.py::test_login"]}, "notes": "notes reason"},
        {"id": "b03", "risk": "medium", "site_ids": ["s3", "s4"], "status": "skipped", "edits": [],
         "notes": "no edits for any site in batch"},
        {"id": "b04", "risk": "low", "site_ids": ["s5"], "status": "pending", "edits": []},
    ]}
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "sites.json").write_text(json.dumps(sites))
    summary = {"spec": "a-to-b", "branch": "ariadne/a-to-b-1"}
    if repo is not None:
        summary["repo"] = str(repo)
    (run / "summary.json").write_text(json.dumps(summary))
    events = [{"ts": 1, "event": "act.baseline", "passed": True, "summary": "10 passed"},
              {"ts": 2, "event": "act.tests", "passed": True, "summary": "10 passed"},
              {"ts": 3, "event": "act.tests", "passed": False, "summary": "1 failed"},
              {"ts": 4, "event": "act.batch.rolled_back", "batch": "b02", "reason": "tests failed after batch"}]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return run


def _build(run: Path, **kw):
    return rc.build(load_view(run), dict(rc.DEFAULTS), **kw)


def test_breaking_notes_from_description_and_rules() -> None:
    notes = rc.breaking_notes(SPEC, rc.DEFAULTS["note_keywords"])
    texts = [n["text"] for n in notes]
    assert "Note that b does not retry by default." in texts
    assert "Custom adapters must be ported by hand." in texts
    assert "zeep files stay on a" in texts
    assert "Replace a with b." not in texts and "a.get -> b.get" not in texts
    assert rc.breaking_notes({"description": ""}, ["note"]) == []


def test_sensitive_groups(tmp_path: Path) -> None:
    c = _build(make_run(tmp_path))
    s = c["sensitive"]
    assert s["high-risk"]["total"] == 1 and s["high-risk"]["sites"][0]["loc"] == "pkg/auth.py:9"
    assert s["touches-auth"]["sites"][0]["batch"] == "b02"
    assert [x["loc"] for x in s["touches-money"]["sites"]] == ["pkg/pay.py:4", "pkg/pay.py:8"]


def test_sensitive_cap(tmp_path: Path) -> None:
    c = rc.build(load_view(make_run(tmp_path)), {**rc.DEFAULTS, "max_sites": 1})
    assert c["sensitive"]["touches-money"]["total"] == 2 and len(c["sensitive"]["touches-money"]["sites"]) == 1
    assert "... and 1 more" in rc.render_md(c)


def test_batch_items_per_status(tmp_path: Path) -> None:
    b = {x["id"]: x for x in _build(make_run(tmp_path))["batches"]}
    assert b["b01"]["checks"][0] == "Read the 1 edit(s) in `pkg/a.py`"
    assert "10 passed" in b["b01"]["checks"][1]
    assert b["b02"]["reason"] == "tests failed after batch"  # event reason beats notes
    assert any("tests/test_auth.py::test_login" in c for c in b["b02"]["checks"])
    assert b["b02"]["sensitive"] == ["1 high-risk", "1 touches-auth"]
    assert b["b03"]["checks"][0].startswith("Skip accepted") and b["b03"]["files"] == ["pkg/pay.py"]
    assert "never ran" in b["b04"]["checks"][0]


def test_skips_grouped_and_redacted(tmp_path: Path) -> None:
    c = _build(make_run(tmp_path))
    groups = {g["reason"]: g for g in c["skips"]}
    assert groups["no rule matched"]["count"] == 2
    assert groups["no rule matched"]["examples"] == ["pkg/pay.py:4", "pkg/pay.py:8"]
    dumped = json.dumps(c)
    assert SECRET not in dumped and "[REDACTED]" in dumped
    assert [r["batch"] for r in c["rollbacks"]] == ["b02"]


def test_test_evidence(tmp_path: Path) -> None:
    t = _build(make_run(tmp_path))["tests"]
    assert t["baseline"] == {"passed": True, "summary": "10 passed"}
    assert t["test_runs"] == 2 and [g["batch"] for g in t["gates"]] == ["b01", "b02"]
    assert t["gates"][1]["new_failures"] == ["tests/test_auth.py::test_login"]
    assert t["final"]["passed"] is True


def test_markdown_sections(tmp_path: Path) -> None:
    md = rc.render_md(_build(make_run(tmp_path)))
    for heading in ("# Review checklist: Move from a to b", "## Breaking-change notes", "## Sensitive sites",
                    "## Batches", "## Rolled back and skipped", "## Test evidence", "## Sign-off"):
        assert heading in md
    assert "- [ ] **b01** · low · kept · 1 site(s) · 1 edit(s) · `pkg/a.py`" in md
    assert "  - [ ] Rollback reason understood: tests failed after batch" in md
    assert "| b02 | rolled_back | green | FAIL |" in md and "Reviewer:" in md
    assert "## By owner" not in md


def test_owner_split_from_facts(tmp_path: Path) -> None:
    c = _build(make_run(tmp_path, owners=True), owners=rc.owners_map(load_view(make_run(tmp_path / "x", owners=True)),
                                                                      None)[0])
    split = c["owner_split"]
    assert list(split)[-1] == rc.UNOWNED
    assert split["@billing"]["batches"] == ["b03"] and split["@core"]["batches"] == ["b01", "b03"]
    assert split["@sec"]["sensitive"] == ["pkg/auth.py:9"]
    assert split[rc.UNOWNED]["batches"] == ["b04"]
    md = rc.render_md(c)
    assert "### @billing" in md and "- [ ] Signed off by @sec" in md


def test_owner_split_from_codeowners(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".github").mkdir(parents=True)
    (repo / ".github" / "CODEOWNERS").write_text("*.py @everyone\npkg/pay.py @billing\n")
    view = load_view(make_run(tmp_path, repo=repo))
    owners, note = rc.owners_map(view, None)
    assert owners["pkg/pay.py"] == ["@billing"] and "CODEOWNERS" in note
    c = rc.build(view, dict(rc.DEFAULTS), owners=owners, owner_note=note)
    assert set(c["owner_split"]) == {"@billing", "@everyone"}


def test_owner_split_without_codeowners(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    owners, note = rc.owners_map(load_view(make_run(tmp_path, repo=repo)), None)
    assert owners is None and "no CODEOWNERS" in note


def test_cli_markdown_and_owner_note(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    assert main(["checklist", "--run", str(make_run(tmp_path)), "--owner-split", "--repo", str(repo)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Review checklist") and "_Owner split: no CODEOWNERS file" in out


def test_cli_json(tmp_path: Path, capsys) -> None:
    assert main(["checklist", "--run", str(make_run(tmp_path)), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["spec"] == "a-to-b" and data["n_checks"] == rc.count_checks(data) and data["owner_split"] is None


def test_cli_spec_override(tmp_path: Path, capsys) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({**SPEC, "description": "Everything is removed. Plain sentence.", "rules": []}))
    assert main(["checklist", "--run", str(make_run(tmp_path)), "--spec", str(spec), "--format", "json"]) == 0
    notes = json.loads(capsys.readouterr().out)["breaking_notes"]
    assert [n["text"] for n in notes] == ["Everything is removed."]


def test_cli_out_and_guards(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    out = tmp_path / "o" / "check.md"
    assert main(["checklist", "--run", str(run), "--out", str(out)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["written"] == str(out.resolve()) and out.read_text().startswith("# Review checklist")
    assert main(["checklist", "--run", str(run), "--out", str(run / "plan.json")]) == 2
    assert main(["checklist", "--run", str(run), "--max-sites", "0"]) == 2
    assert main(["checklist", "--run", str(tmp_path / "nope")]) == 2
    assert main(["checklist", "--run", str(run), "--repo", str(tmp_path / "nope")]) == 2
    assert main(["checklist", "--run", str(run), "--set", "features.checklist.examples=0"]) == 2
    assert main(["checklist", "--run", str(run), "--spec", str(tmp_path / "nope.json")]) == 2


def test_empty_run(tmp_path: Path) -> None:
    run = tmp_path / "empty"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"spec": "x"}))
    c = rc.build(load_view(run), dict(rc.DEFAULTS))
    md = rc.render_md(c)
    assert "_The run has no batches._" in md and "_Nothing was rolled back or skipped._" in md


@pytest.mark.parametrize("fmt", ["md", "json"])
def test_run_dir_untouched(tmp_path: Path, capsys, fmt: str) -> None:
    run = make_run(tmp_path)
    before = sorted(p.name for p in run.iterdir())
    assert main(["checklist", "--run", str(run), "--format", fmt]) == 0
    capsys.readouterr()
    assert sorted(p.name for p in run.iterdir()) == before
