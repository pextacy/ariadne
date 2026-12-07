"""Tests for the ``bundle`` feature (ariadne/features/report_bundle.py)."""
from __future__ import annotations

import hashlib
import json
from email import message_from_bytes, policy
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import report_bundle as rb

PATCH = """\
diff --git a/pkg/a.py b/pkg/a.py
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -1 +1 @@
-import requests
+import httpx
"""


def make_run(root: Path, *, diff: bool = True) -> Path:
    run = root / "run1"
    run.mkdir(parents=True)
    sites = [{"id": "pkg/a.py::<module>::1#1", "chunk_id": "pkg/a.py::<module>::1", "path": "pkg/a.py", "line": 1,
              "snippet": "import requests", "facts": {"usage_kind": "import"}, "confirmed_by": ["ast"],
              "risk": "low", "risk_score": 0.1, "tags": ["pure-refactor"], "status": "applied", "skip_reason": ""},
             {"id": "pkg/b.py::f::1#5", "chunk_id": "pkg/b.py::f::1", "path": "pkg/b.py", "line": 5,
              "snippet": "requests.get(u)", "facts": {}, "confirmed_by": ["ast"], "risk": "high", "risk_score": 0.9,
              "tags": ["touches-auth"], "status": "skipped", "skip_reason": "no rule matched"}]
    plan = {"spec": {"id": "requests-to-httpx", "title": "requests to httpx", "description": "Swap it.",
                     "source_api": ["requests.get"], "target_api": ["httpx.get"], "rules": [], "queries": []},
            "planner": "offline-rules", "notes": "", "batches": [
                {"id": "b01", "risk": "low", "site_ids": [sites[0]["id"]], "status": "kept", "notes": "",
                 "edits": [{"path": "pkg/a.py", "start_line": 1, "end_line": 1, "old_text": "import requests",
                            "new_text": "import httpx", "site_ids": [sites[0]["id"]], "rationale": "rule"}],
                 "test_result": {"passed": True, "summary": "3 passed in 0.1s", "duration_s": 0.2}},
                {"id": "b02", "risk": "high", "site_ids": [sites[1]["id"]], "status": "skipped", "edits": [],
                 "test_result": {}, "notes": "no edits"}]}
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"spec": "requests-to-httpx", "dry_run": False,
                                                  "sie_mode": "offline", "planner": "offline-rules"}))
    events = [{"ts": 1.0, "event": "pipeline.start", "dry_run": False},
              {"ts": 2.0, "event": "act.batch.start", "batch": "b01"},
              {"ts": 3.0, "event": "act.tests", "passed": True, "summary": "3 passed"},
              {"ts": 3.5, "event": "act.batch.kept", "batch": "b01"},
              {"ts": 4.0, "event": "pipeline.done", "ok": True}]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    if diff:
        (run / "diff.patch").write_text(PATCH)
    return run


def _snapshot(run: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir() if p.is_file()}


def _bundle(run: Path, out: Path, **kw) -> dict:
    only = kw.pop("only", [n for n in rb.EXPORTERS if n not in rb.OPTIONAL])
    o, prev = rb.check_out_dir(out, run, kw.pop("force", False))
    return rb.build_bundle(run, o, only=only, cfg={}, previous=prev, **kw)


def test_full_bundle_files_and_manifest(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    before = _snapshot(run)
    out = tmp_path / "bundle"
    man = _bundle(run, out)
    statuses = {n: r["status"] for n, r in man["exporters"].items()}
    assert set(statuses.values()) == {"ok"}, man["exporters"]
    for rel in ("report.html", "ariadne.sarif", "junit.xml", "pr-body.md", "diffstat.md", "csv/sites.csv",
                "checklist.md", "summary.eml", "digest.txt", "changelog.md", "index.md", "manifest.json"):
        assert (out / rel).is_file(), rel
    for f in man["files"]:
        data = (out / f["path"]).read_bytes()
        assert f["sha256"] == hashlib.sha256(data).hexdigest() and f["bytes"] == len(data)
    assert json.loads((out / "manifest.json").read_text())["tool"] == "ariadne bundle"
    assert _snapshot(run) == before and not (run / "report.html").exists()


def test_exported_contents_are_valid(tmp_path: Path) -> None:
    out = tmp_path / "b"
    _bundle(make_run(tmp_path), out)
    sarif = json.loads((out / "ariadne.sarif").read_text())
    assert sarif["version"] == "2.1.0" and len(sarif["runs"][0]["results"]) == 2
    assert (out / "junit.xml").read_text().startswith("<?xml")
    assert "1 file changed" in (out / "diffstat.md").read_text()
    assert message_from_bytes((out / "summary.eml").read_bytes(), policy=policy.default)["X-Ariadne-Run"] == "run1"
    assert (out / "checklist.md").read_text().startswith("# Review checklist")
    assert (out / "changelog.md").read_text().startswith("## [Unreleased]")


def test_index_lists_files_and_statuses(tmp_path: Path) -> None:
    out = tmp_path / "b"
    _bundle(make_run(tmp_path), out, only=["sarif", "digest"])
    index = (out / "index.md").read_text()
    assert index.startswith("# Ariadne bundle: run1") and "[ariadne.sarif](ariadne.sarif)" in index
    assert "| digest | ok | cli |" in index and "| sarif | ok | in-process |" in index
    assert "Sites: 1/2 migrated, 1 left" in index


def test_missing_diff_is_skipped(tmp_path: Path) -> None:
    man = _bundle(make_run(tmp_path, diff=False), tmp_path / "b", only=["diffstat", "junit"])
    assert man["exporters"]["diffstat"]["status"] == "skipped" and man["exporters"]["junit"]["status"] == "ok"
    assert not (tmp_path / "b" / "diffstat.md").exists()


def test_failing_exporter_is_isolated(tmp_path: Path, monkeypatch) -> None:
    def boom(ctx):
        raise RuntimeError("kaputt")

    monkeypatch.setitem(rb.EXPORTERS, "sarif", (boom, "ariadne.sarif", "x", "in-process"))
    man = _bundle(make_run(tmp_path), tmp_path / "b", only=["sarif", "junit"])
    assert man["exporters"]["sarif"] == {"status": "error", "error": "RuntimeError: kaputt", "files": [],
                                         "seconds": man["exporters"]["sarif"]["seconds"]}
    assert man["exporters"]["junit"]["status"] == "ok"


def test_guard_block_withholds_text(tmp_path: Path, monkeypatch) -> None:
    import ariadne.features.pr_body as pb

    monkeypatch.setattr(pb, "screen", lambda cfg, text: {"allowed": False, "reasons": ["secret found"]})
    man = _bundle(make_run(tmp_path), tmp_path / "b", only=["pr-body", "email"])
    assert {r["status"] for r in man["exporters"].values()} == {"blocked"}
    assert not (tmp_path / "b" / "pr-body.md").exists() and not (tmp_path / "b" / "summary.eml").exists()


def test_report_lang_optional(tmp_path: Path) -> None:
    assert "report-lang" not in rb.parse_only(None, None)
    assert rb.parse_only(None, "tr")[-1] == "report-lang"
    assert rb.parse_only(["junit,sarif", "csv"], None) == ["sarif", "junit", "csv"]
    with pytest.raises(ValueError):
        rb.parse_only(["nope"], None)
    man = _bundle(make_run(tmp_path), tmp_path / "b", only=["report-lang"], lang="de")
    assert man["files"][0]["path"] == "report.de.md"
    assert (tmp_path / "b" / "report.de.md").read_text().startswith("# Ariadne-Migrationsbericht")


def test_out_dir_rules(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    with pytest.raises(ValueError, match="inside the run"):
        rb.check_out_dir(run, run, False)
    with pytest.raises(ValueError, match="inside the run"):
        rb.check_out_dir(run / "bundle", run, True)
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "notes.txt").write_text("keep me")
    with pytest.raises(ValueError, match="not empty"):
        rb.check_out_dir(busy, run, False)
    assert rb.check_out_dir(busy, run, True) == (busy.resolve(), None)
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises(ValueError, match="not a directory"):
        rb.check_out_dir(f, run, True)


def test_rebundle_removes_stale_files(tmp_path: Path) -> None:
    run, out = make_run(tmp_path), tmp_path / "b"
    _bundle(run, out, only=["csv", "sarif"])
    assert (out / "csv" / "sites.csv").is_file()
    man = _bundle(run, out, only=["sarif"])
    assert set(man["removed_stale"]) == {"csv/sites.csv", "csv/batches.csv", "csv/edits.csv"}
    assert not (out / "csv").exists() and (out / "ariadne.sarif").is_file()
    assert [f["path"] for f in man["files"]] == ["ariadne.sarif", "index.md"]


def test_forced_dir_keeps_foreign_files(tmp_path: Path) -> None:
    run, out = make_run(tmp_path), tmp_path / "b"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    _bundle(run, out, only=["junit"], force=True)
    _bundle(run, out, only=["sarif"])  # now an earlier bundle exists, no --force needed
    assert (out / "notes.txt").read_text() == "mine" and not (out / "junit.xml").exists()


def test_cli_bundle(tmp_path: Path, capsys) -> None:
    out = tmp_path / "b"
    assert main(["bundle", "--run", str(make_run(tmp_path)), "--out-dir", str(out), "--only", "sarif,digest"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["exporters"] == {"sarif": "ok", "digest": "ok"} and res["files"] == 3 and res["problems"] == {}


def test_cli_list(capsys) -> None:
    assert main(["bundle", "--list"]) == 0
    rows = json.loads(capsys.readouterr().out)["exporters"]
    assert {r["name"] for r in rows} == set(rb.EXPORTERS)
    assert {r["via"] for r in rows if r["name"] in ("digest", "changelog")} == {"cli"}


def test_cli_exit_1_on_problem(tmp_path: Path, capsys, monkeypatch) -> None:
    import ariadne.features.pr_body as pb

    monkeypatch.setattr(pb, "screen", lambda cfg, text: {"allowed": False, "reasons": ["no"]})
    assert main(["bundle", "--run", str(make_run(tmp_path)), "--out-dir", str(tmp_path / "b"),
                 "--only", "pr-body"]) == 1
    assert json.loads(capsys.readouterr().out)["problems"]["pr-body"].startswith("guard refused")


def test_cli_bad_input(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    assert main(["bundle", "--run", str(run)]) == 2
    assert main(["bundle", "--run", str(tmp_path / "nope"), "--out-dir", str(tmp_path / "b")]) == 2
    assert main(["bundle", "--run", str(run), "--out-dir", str(run / "b")]) == 2
    assert main(["bundle", "--run", str(run), "--out-dir", str(tmp_path / "b"), "--only", "bogus"]) == 2
    assert main(["bundle", "--run", str(run), "--out-dir", str(tmp_path / "b"), "--lang", "fr"]) == 2
    capsys.readouterr()
    assert not (run / "b").exists()


def test_rebundle_does_not_write_through_planted_symlinks(tmp_path: Path) -> None:
    # regression: a symlink left in a reused bundle dir redirected writes outside it
    run, out = make_run(tmp_path), tmp_path / "b"
    _bundle(run, out, only=["junit"])
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    for name in ("junit.xml", "index.md"):
        (out / name).unlink()
        (out / name).symlink_to(victim)
    _bundle(run, out, only=["junit"])
    assert victim.read_text() == "keep"
    assert not any((out / n).is_symlink() for n in ("junit.xml", "index.md"))
