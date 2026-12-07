"""Tests for the ``run-search`` feature (ariadne/features/run_search.py)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_search as rs

PATCH = """\
diff --git a/pkg/api.py b/pkg/api.py
--- a/pkg/api.py
+++ b/pkg/api.py
@@ -1,3 +1,3 @@
-import requests
+import httpx
 x = 1
 y = 2
diff --git a/setup.py b/setup.py
--- a/setup.py
+++ b/setup.py
@@ -1 +1 @@
-deps = ["requests"]
+deps = ["httpx"]
"""


def make_run(root: Path, name: str = "run-a", *, spec: str = "requests-to-httpx", ts: float = 1_800_000_000.0) -> Path:
    run = root / name
    run.mkdir(parents=True)
    events = [{"ts": ts, "event": "pipeline.start", "spec": spec},
              {"ts": ts + 1, "event": "act.batch.start", "batch": "b01"},
              {"ts": ts + 2, "event": "act.batch.rolled_back", "batch": "b02", "reason": "tests failed: Timeout"},
              {"ts": ts + 3, "event": "pipeline.done"}]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\nnot json\n")
    (run / "sites.json").write_text(json.dumps([
        {"id": "pkg/api.py::f::1#1", "path": "pkg/api.py", "line": 1, "snippet": "import requests",
         "status": "applied", "risk": "low", "tags": ["pure-refactor"]},
        {"id": "pkg/api.py::g::5#9", "path": "pkg/api.py", "line": 9, "snippet": "s = requests.Session()",
         "status": "rolled_back", "risk": "high", "tags": []},
    ]))
    (run / "plan.json").write_text(json.dumps({"spec": {"id": spec}, "batches": [
        {"id": "b01", "status": "kept", "risk": "low", "edits": [
            {"path": "pkg/api.py", "start_line": 1, "end_line": 1, "old_text": "import requests",
             "new_text": "import httpx", "rationale": "module swap"}]},
        {"id": "b02", "status": "rolled_back", "risk": "high", "edits": [
            {"path": "pkg/api.py", "start_line": 9, "end_line": 9, "old_text": "s = requests.Session()",
             "new_text": "s = httpx.Client()", "rationale": "Session -> Client"}]},
    ]}))
    (run / "summary.json").write_text(json.dumps({"spec": spec, "dry_run": False}))
    (run / "report.md").write_text("# Report\n\nline two\nBatch b02 rolled back: Timeout\nthe end\n")
    (run / "diff.patch").write_text(PATCH)
    return run


def rx(p: str) -> re.Pattern[str]:
    return rs.compile_pattern(p, fixed=False, ignore_case=False)


def test_sites_hit_once_per_site(tmp_path: Path) -> None:
    hits = list(rs.search_sites(make_run(tmp_path), rx("requests"), [], 200))
    assert [h["site"] for h in hits] == ["pkg/api.py::f::1#1", "pkg/api.py::g::5#9"]
    assert hits[1]["field"] == "snippet" and hits[1]["status"] == "rolled_back"


def test_sites_field_filter(tmp_path: Path) -> None:
    hits = list(rs.search_sites(make_run(tmp_path), rx("requests"), [("risk", "high")], 200))
    assert len(hits) == 1 and hits[0]["risk"] == "high"


def test_edits_carry_batch_and_field(tmp_path: Path) -> None:
    hits = list(rs.search_edits(make_run(tmp_path), rx(r"httpx\.Client"), [], 200))
    assert hits == [{"batch": "b02", "batch_status": "rolled_back", "edit": 0, "path": "pkg/api.py",
                     "start_line": 9, "field": "new_text", "text": "s = httpx.Client()", "match": "httpx.Client"}]


def test_edits_filter_by_batch_status(tmp_path: Path) -> None:
    hits = list(rs.search_edits(make_run(tmp_path), rx("import"), [("status", "kept")], 200))
    assert [h["batch"] for h in hits] == ["b01"]


def test_events_with_event_filter(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    hits = list(rs.search_events(run, rx("b0"), [("event", "act.batch.rolled_*")], 0, 200))
    assert len(hits) == 1 and hits[0]["event"] == "act.batch.rolled_back" and hits[0]["line"] == 3


def test_events_context_lines(tmp_path: Path) -> None:
    hits = list(rs.search_events(make_run(tmp_path), rx("rolled_back"), [], 1, 200))
    assert len(hits[0]["before"]) == 1 and "act.batch.start" in hits[0]["before"][0]
    assert "pipeline.done" in hits[0]["after"][0]


def test_report_lines_and_context(tmp_path: Path) -> None:
    hits = list(rs.search_report(make_run(tmp_path), rx("Timeout"), 1, 200))
    assert hits[0]["line"] == 4 and hits[0]["before"] == ["line two"] and hits[0]["after"] == ["the end"]


def test_diff_hits_know_their_file(tmp_path: Path) -> None:
    hits = list(rs.search_diff(make_run(tmp_path), rx(r"^\+.*httpx"), 0, 200))
    assert [h["file"] for h in hits] == ["pkg/api.py", "setup.py"]


def test_long_lines_clipped_and_redacted(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    secret = "sk-ant-" + "a1" * 30
    (run / "report.md").write_text(f"token {secret} " + "x" * 500 + "\n")
    hit = next(rs.search_report(run, rx("token"), 0, 60))
    assert secret not in hit["text"] and len(hit["text"]) <= 60 and hit["text"].endswith("...")


def test_search_run_max_per_run(tmp_path: Path) -> None:
    res = rs.search_run(make_run(tmp_path), rx("requests|httpx"), rs.SOURCES, filters=[], context=0,
                        max_line=200, max_per_run=3)
    assert res["n_hits"] == 3 and res["truncated"]


def test_field_filters_skip_line_sources(tmp_path: Path) -> None:
    res = rs.search_run(make_run(tmp_path), rx("httpx"), rs.SOURCES, filters=[("status", "kept")], context=0,
                        max_line=200, max_per_run=100)
    assert set(res["hits"]) == {"edits"}


def test_parse_fields_and_pattern_errors() -> None:
    assert rs.parse_fields(["risk=high", "event=act.*"]) == [("risk", "high"), ("event", "act.*")]
    with pytest.raises(ValueError):
        rs.parse_fields(["nokey"])
    with pytest.raises(ValueError):
        rs.compile_pattern("(", fixed=False, ignore_case=False)
    with pytest.raises(ValueError):
        rs.compile_pattern("", fixed=False, ignore_case=False)
    assert rs.compile_pattern("a.b", fixed=True, ignore_case=True).search("A.B")


def test_cli_grouped_by_run_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_run(tmp_path, "run-a")
    make_run(tmp_path, "run-b")
    assert main(["run-search", "Session", "--dir", str(tmp_path), "--in", "sites", "--in", "edits"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["n_runs_matched"] == 2 and [r["run"] for r in doc["runs"]] == ["run-a", "run-b"]
    assert set(doc["runs"][0]["hits"]) == {"sites", "edits"}


def test_cli_spec_and_since_filters(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_run(tmp_path, "old", ts=1_000_000_000.0)
    make_run(tmp_path, "other", spec="six-removal")
    make_run(tmp_path, "new")
    assert main(["run-search", "httpx", "--dir", str(tmp_path), "--spec", "requests-*", "--since", "2020-01-01"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r["run"] for r in doc["runs"]] == ["new"] and doc["n_runs_searched"] == 1


def test_cli_no_match_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run-search", "zzz-nothing", "--run", str(make_run(tmp_path))]) == 1
    assert json.loads(capsys.readouterr().out)["n_hits"] == 0


def test_cli_text_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["run-search", "TIMEOUT", "-i", "--run", str(run), "--format", "text", "-C", "1"]) == 0
    out = capsys.readouterr().out
    assert "== run-a" in out and "report" in out and "events" in out and "hit(s) in 1 of 1 run(s)" in out


def test_cli_limit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_run(tmp_path, "a")
    make_run(tmp_path, "b")
    assert main(["run-search", "httpx", "--dir", str(tmp_path), "--limit", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["n_hits"] == 2


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["run-search", "(", "--dir", str(tmp_path)]) == 2
    assert main(["run-search", "x", "--run", str(tmp_path / "missing")]) == 2
    assert main(["run-search", "x", "--dir", str(tmp_path), "--field", "bad"]) == 2
    assert main(["run-search", "x", "--dir", str(tmp_path), "-C", "-1"]) == 2


def test_missing_artifacts_are_fine(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = tmp_path / "bare"
    run.mkdir()
    (run / "plan.json").write_text("{broken")
    (run / "events.jsonl").write_text('{"ts": 1, "event": "pipeline.start"}\n')
    assert main(["run-search", "pipeline", "--run", str(run)]) == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["hits"]["events"][0]["event"] == "pipeline.start"
