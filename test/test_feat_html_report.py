"""Tests for the html-report feature (ariadne/features/html_report.py)."""
from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import html_report
from ariadne.features._html_report_render import highlight

SECRET = "sk-ant-api03-" + "Zq9xW2vB7nK4mR8tY1uP3sD6fG0hJ5lA"

DIFF = """diff --git a/pkg/api.py b/pkg/api.py
index 1111111..2222222 100644
--- a/pkg/api.py
+++ b/pkg/api.py
@@ -1,3 +1,3 @@
-import requests
+import httpx
 def get(url):  # fetch
-    return requests.get(url, timeout=5)
+    return httpx.get(url, timeout=5)
diff --git a/pyproject.toml b/pyproject.toml
index 3333333..4444444 100644
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -1,2 +1,3 @@
 dependencies = [
+    "httpx>=0.27",
 ]
"""


def _site(i: int, status: str, risk: str, reason: str = "", snippet: str = "requests.get(url)") -> dict[str, Any]:
    return {"id": f"pkg/api.py::f::1#{i}", "path": "pkg/api.py", "line": i, "snippet": snippet,
            "risk": risk, "risk_score": 0.5, "tags": ["touches-io"], "status": status, "skip_reason": reason}


def _batches() -> list[dict[str, Any]]:
    return [
        {"id": "b01", "risk": "low", "site_ids": ["pkg/api.py::f::1#1"], "status": "kept",
         "edits": [{"path": "pkg/api.py", "start_line": 1, "end_line": 1, "old_text": "import requests",
                    "new_text": "import httpx", "rationale": "rule"}],
         "test_result": {"passed": True, "gate": "green", "gate_passed": True, "summary": "3 passed",
                         "duration_s": 1.5, "new_failures": []}, "notes": ""},
        {"id": "b02", "risk": "medium", "site_ids": ["pkg/api.py::f::1#2"], "status": "rolled_back",
         "edits": [], "test_result": {"passed": False, "gate": "green", "gate_passed": False,
                                      "summary": "1 failed", "new_failures": ["test_x.py::test_get"]},
         "notes": "tests failed"},
    ]


def make_run(root: Path, *, report: bool = True) -> Path:
    run = root / "run"
    run.mkdir()
    sites = [_site(1, "applied", "low"), _site(2, "rolled_back", "medium", "tests failed after batch"),
             _site(3, "skipped", "high", f"token={SECRET} <script>alert(1)</script>",
                   snippet="requests.get('<b>x</b>')")]
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "plan.json").write_text(json.dumps({"spec": {"id": "r2h", "title": "Requests to httpx"},
                                               "batches": _batches(), "planner": "offline-rules"}))
    (run / "eval.json").write_text(json.dumps({
        "ground_truth": {"method": "ast", "n_sites": 3},
        "retrieval": {"recall": 1.0, "precision": 0.75, "tp": 3, "fp": 1, "fn": 0, "unit": "span",
                      "missed": [], "false_positives": [{"path": "pkg/x.py", "start_line": 4, "end_line": 9}]},
        "sites": {"recall": 0.6667, "precision": 1.0, "tp": 2, "fp": 0, "fn": 1, "unit": "line",
                  "missed": [{"path": "pkg/y.py", "start_line": 7, "end_line": 7}], "false_positives": []}}))
    (run / "summary.json").write_text(json.dumps({
        "spec": "r2h", "sie_mode": "offline", "branch": "ariadne/r2h", "total_s": 12.5,
        "timings": {"index": 0.1, "act": 10.0},
        "sie_usage": {"encode": {"calls": 3, "items": 9, "total_ms": 4.2, "mode": "offline"}}}))
    (run / "diff.patch").write_text(DIFF)
    if report:
        (run / "report.json").write_text(json.dumps({
            "generated_at": "2026-12-04T00:00:00", "spec": {"id": "r2h", "title": "Requests to httpx"},
            "planner": "offline-rules",
            "capabilities": [{"capability": "encode", "mode": "offline", "calls": 3, "items": 9, "total_ms": 4.2,
                              "models": [{"model": "offline-hash", "calls": 3}]},
                             {"capability": "guard", "mode": "live", "calls": 2, "items": 2, "total_ms": 1.0}],
            "limitations": ["offline fallbacks only"], "guard_blocks": [],
            "baseline_tests": {"passed": True, "summary": "3 passed"}}))
    return run


def render(tmp_path: Path, run: Path, *extra: str) -> tuple[str, dict[str, Any], int]:
    out = tmp_path / "out" / "r.html"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["html-report", "--run", str(run), "--out", str(out), *extra])
    return (out.read_text() if out.exists() else ""), json.loads(buf.getvalue() or "{}"), rc


def test_cli_renders_all_sections(tmp_path: Path) -> None:
    page, info, rc = render(tmp_path, make_run(tmp_path))
    assert rc == 0
    assert page.startswith("<!DOCTYPE html>")
    for sid in ("overview", "eval", "risk", "batches", "diff", "skipped", "sie", "notes"):
        assert f'id="{sid}"' in page
    assert info["sections"] == {"sites": 3, "batches": 2, "diff_files": 2, "skipped_sites": 2, "capabilities": 2}
    assert info["missing"] == [] and info["warnings"] == []
    assert "Requests to httpx" in page and "75.0%" in page and "66.7%" in page
    assert "test_x.py::test_get" in page and "offline fallbacks only" in page


def test_secrets_redacted_and_html_escaped(tmp_path: Path) -> None:
    page, _, rc = render(tmp_path, make_run(tmp_path))
    assert rc == 0
    assert SECRET not in page and "[REDACTED]" in page
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<b>x</b>" not in page
    # only the page's own script block exists
    assert page.count("<script>") == 1


def test_page_is_standalone_offline(tmp_path: Path) -> None:
    page, _, _ = render(tmp_path, make_run(tmp_path))
    assert "Content-Security-Policy" in page and "default-src 'none'" in page
    assert not re.search(r"""(src|href)=["']https?://""", page)


def test_risk_filters_and_rows(tmp_path: Path) -> None:
    page, _, _ = render(tmp_path, make_run(tmp_path))
    for ctl in ("f-risk", "f-status", "f-tag", "f-q"):
        assert f'id="{ctl}"' in page
    rows = re.findall(r'<tr data-risk="(\w+)" data-status="(\w+)"', page)
    assert sorted(rows) == [("high", "skipped"), ("low", "applied"), ("medium", "rolled_back")]


def test_diff_per_file_collapse_and_coloring(tmp_path: Path) -> None:
    page, _, _ = render(tmp_path, make_run(tmp_path))
    assert re.search(r"<details open><summary>pkg/api.py <span class=\"plus\">\+2</span> "
                     r"<span class=\"minus\">-2</span>", page)
    assert "pyproject.toml <span class=\"plus\">+1</span>" in page
    assert 'id="diff-collapse"' in page and 'class="l add"' in page and 'class="l del"' in page
    assert '<span class="tk-kw">import</span>' in page


def test_falls_back_without_report_json(tmp_path: Path) -> None:
    page, info, rc = render(tmp_path, make_run(tmp_path, report=False))
    assert rc == 0 and "report.json" in info["missing"]
    assert info["sections"]["batches"] == 2  # from plan.json
    assert info["sections"]["capabilities"] == 1  # from summary.sie_usage
    assert "Requests to httpx" in page and "b02" in page


def test_default_out_is_run_report_html(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["html-report", "--run", str(run)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["out"] == str((run / "report.html").resolve())
    assert (run / "report.html").is_file()


def test_stdout_mode_and_title(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["html-report", "--run", str(run), "--out", "-", "--title", "My <Run>"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("<!DOCTYPE html>") and "<title>My &lt;Run&gt;</title>" in out
    assert not (run / "report.html").exists()


def test_missing_run_dir_is_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["html-report", "--run", str(tmp_path / "nope")]) == 2
    assert "run directory not found" in capsys.readouterr().err


def test_empty_run_dir_is_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "empty").mkdir()
    assert main(["html-report", "--run", str(tmp_path / "empty")]) == 2
    assert "none of the run artifacts" in capsys.readouterr().err


def test_corrupt_artifact_is_warning_not_crash(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run / "eval.json").write_text("{not json")
    (run / "report.json").unlink()
    page, info, rc = render(tmp_path, run)
    assert rc == 0
    assert any("eval.json" in w for w in info["warnings"])
    assert "No evaluation in this run" in page


def test_diff_truncation(tmp_path: Path) -> None:
    page, info, _ = render(tmp_path, make_run(tmp_path), "--max-diff-lines", "6")
    assert info["diff_truncated"] is True and info["sections"]["diff_files"] == 1
    assert "Diff truncated to 6 lines" in page


def test_parse_diff_plain_unified() -> None:
    text = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n--- a/y.py\n+++ b/y.py\n@@ -1 +1,2 @@\n c\n+d\n"
    files, truncated = html_report.parse_diff(text, 1000)
    assert not truncated
    assert [(f["path"], f["added"], f["removed"]) for f in files] == [("x.py", 1, 1), ("y.py", 1, 0)]


def test_highlight_escapes_and_tokens() -> None:
    out = highlight("x = '<a>'  # if 3", "m.py")
    assert '<span class="tk-str">&#x27;&lt;a&gt;&#x27;</span>' in out
    assert '<span class="tk-com"># if 3</span>' in out
    assert highlight("<b>", "notes.txt") == "&lt;b&gt;"


def test_feature_catalog_entry() -> None:
    from ariadne.features import catalog

    cat = catalog()
    assert "html_report" not in cat["errors"]
    assert any(f["name"] == "html-report" and f["commands"] == ["html-report"] for f in cat["features"])


def test_malformed_nested_run_json_renders(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    report = json.loads((run / "report.json").read_text())
    report["capabilities"][0]["models"] = ["not-a-dict"]
    report["capabilities"][0]["calls"] = "3"
    report["risk_table"] = {"high": "oops"}
    (run / "report.json").write_text(json.dumps(report))
    plan = json.loads((run / "plan.json").read_text())
    plan["batches"][0]["test_result"] = "green"
    plan["batches"][0]["edits"] = ["x"]
    (run / "plan.json").write_text(json.dumps(plan))
    sites = json.loads((run / "sites.json").read_text())
    sites[0]["tags"] = "io"
    (run / "sites.json").write_text(json.dumps(sites))
    ev = json.loads((run / "eval.json").read_text())
    ev["ground_truth"] = "ast"
    ev["sites"]["missed"] = ["pkg/y.py:7"]
    (run / "eval.json").write_text(json.dumps(ev))
    page, info, rc = render(tmp_path, run)
    assert rc == 0 and "<table" in page and info["sections"]["batches"] == 2
    assert not [p for p in (tmp_path / "out").iterdir() if p.name != "r.html"]   # no temp file left behind
