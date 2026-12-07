"""Tests for spec-docs: Markdown/HTML migration guides from specs and runs."""
from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_docs as docs

SPEC: dict[str, Any] = {
    "id": "req-mini",
    "title": "requests to httpx (mini)",
    "description": ("Replace requests with httpx. Module helpers keep their names. Sessions become clients. "
                    "SEMANTIC DIFFERENCES, review every site: (1) httpx does not follow redirects by default. "
                    "(2) Timeouts are on by default (e.g. 5 seconds) in httpx. Retries must be reviewed by hand."),
    "source_api": ["requests.get", "requests.Session", "requests.exceptions.HTTPError"],
    "target_api": ["httpx.get", "httpx.Client", "httpx.HTTPStatusError"],
    "rules": [
        {"scope": "keep", "file_match": "^import zeep", "note": "zeep needs a requests.Session"},
        {"scope": "line", "match": r"\brequests\.get\(", "replace": "httpx.get(", "note": "get"},
        {"scope": "line", "match": r"\brequests\.Session\b", "replace": "httpx.Client", "note": "session | client"},
        {"scope": "line", "match": r"\brequests\.exceptions\.HTTPError\b", "replace": "httpx.HTTPStatusError",
         "note": "errors"},
        {"scope": "import", "match": r"^import requests$", "replace": "import httpx", "note": "import"},
    ],
    "queries": ["requests.get(url)", "import requests"],
}

DIFF = """diff --git a/app/client.py b/app/client.py
index 111..222 100644
--- a/app/client.py
+++ b/app/client.py
@@ -1,4 +1,4 @@
-import requests
+import httpx

 def make():
-    return requests.Session()
+    return httpx.Client()
"""


def _spec(tmp_path: Path, data: dict[str, Any] | None = None, name: str = "spec.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(data or SPEC))
    return p


def _run(tmp_path: Path, spec_id: str = "req-mini") -> Path:
    run = tmp_path / "run-1"
    run.mkdir(parents=True)
    (run / "diff.patch").write_text(DIFF)
    (run / "summary.json").write_text(json.dumps({"spec": spec_id, "n_sites": 3, "planner": "offline-rules"}))
    plan = {"spec": {**SPEC, "id": spec_id}, "planner": "offline-rules", "batches": [
        {"id": "b01", "status": "kept", "edits": [{"path": "app/client.py", "start_line": 1, "end_line": 1,
                                                    "old_text": "import requests", "new_text": "import httpx"}]},
        {"id": "b02", "status": "rolled_back", "edits": [
            {"path": "app/api.py", "start_line": 9, "end_line": 9, "rationale": "offline-rules: get",
             "old_text": "    r = requests.get(url, auth=('u', 'p'))", "new_text": "    r = httpx.get(url, auth=('u', 'p'))"}]},
    ]}
    (run / "plan.json").write_text(json.dumps(plan))
    return run


class _Checker(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        self.tags.append(tag)
        if tag not in ("meta", "br"):
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack and self.stack.pop() == tag, f"unbalanced </{tag}>"


def test_split_description_overview_and_numbered_notes() -> None:
    overview, notes = docs.split_description(SPEC["description"], 2)
    assert overview == ["Replace requests with httpx.", "Module helpers keep their names."]
    assert "(1) httpx does not follow redirects by default." in notes
    assert "(2) Timeouts are on by default (e.g. 5 seconds) in httpx." in notes
    assert "Retries must be reviewed by hand." in notes
    assert "Sessions become clients." not in notes  # no caveat words: overview material, not a note


@pytest.mark.parametrize("src,dst,kind", [
    ("requests.get", "httpx.get", "module change"),
    ("requests.Session", "httpx.Client", "replaced"),
    ("unittest.TestCase.assertEquals", "unittest.TestCase.assertEqual", "renamed"),
    ("pkg.a.thing", "pkg.b.thing", "moved"),
    ("pkg.a.old", "pkg.b.new", "renamed and moved"),
])
def test_change_kind(src: str, dst: str, kind: str) -> None:
    assert docs.change_kind(src, dst) == kind


def test_rule_examples_prefer_run_lines_then_synthesise() -> None:
    rule = SPEC["rules"][1]
    real = docs.rule_example(rule, [("r = requests.get(url, auth=a)", "r = httpx.get(url, auth=a)")],
                             docs.sample_lines(SPEC))
    assert real == ("r = requests.get(url, auth=a)", "r = httpx.get(url, auth=a)", "from the run")
    synth = docs.rule_example(SPEC["rules"][3], [], docs.sample_lines(SPEC))
    assert synth is not None and synth[2] == "synthesised" and "httpx.HTTPStatusError" in synth[1]
    assert docs.rule_example({"match": "(", "replace": "x"}, [], ["x"]) is None


def test_load_run_hunks_pairs_and_unkept(tmp_path: Path) -> None:
    run = docs.load_run(_run(tmp_path), max_lines=40)
    assert run.spec_id == "req-mini" and run.counts["batches_by_status"] == {"kept": 1, "rolled_back": 1}
    assert [p for p, _ in run.hunks] == ["app/client.py"]
    assert ("return requests.Session()", "return httpx.Client()") in run.changed_lines
    assert [e["batch"] for e in run.unkept] == ["b02"]
    short = docs.load_run(_run(tmp_path / "x"), max_lines=2)
    assert short.hunks[0][1].endswith("more lines)")


def test_markdown_guide_sections(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-docs", str(_spec(tmp_path))]) == 0
    md = capsys.readouterr().out
    assert md.startswith("# Migration guide: requests to httpx (mini)")
    for heading in ("## Overview", "## Reviewer notes", "## Symbol mapping", "## How the offline planner rewrites code",
                    "## Retrieval queries", "### Files that stay on the source API"):
        assert heading in md
    assert "| `requests.Session` | `httpx.Client` | replaced |" in md
    assert "session \\| client" in md  # table cells escape pipes
    assert "Rule 1 example (synthesised): get" in md and "- result = requests.get(value)" in md
    assert "From run" not in md


def test_markdown_guide_with_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-docs", str(_spec(tmp_path)), "--run", str(_run(tmp_path))]) == 0
    md = capsys.readouterr().out
    assert "### From run `run-1`" in md and "1 kept, 1 rolled\\_back" in md
    assert "+    return httpx.Client()" in md
    assert "Rule 2 example (from the run): session" in md
    assert "batch b02 (rolled\\_back)" in md


def test_html_guide_is_well_formed_and_escaped(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = {**SPEC, "title": "Swap <script>alert(1)</script> & co"}
    out = tmp_path / "g" / "guide.html"
    rc = cli.main(["spec-docs", str(_spec(tmp_path, data)), "--run", str(_run(tmp_path)), "--format", "html",
                   "--out", str(out)])
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["written"] == str(out) and receipt["format"] == "html" and receipt["warnings"] == []
    page = out.read_text()
    assert "<script>" not in page and "&lt;script&gt;" in page
    checker = _Checker()
    checker.feed(page)
    assert not checker.stack and {"table", "pre", "h1", "h2", "ul"} <= set(checker.tags)
    assert '<span class="add">+    return httpx.Client()</span>' in page


def test_several_specs_and_foreign_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    other = {**SPEC, "id": "other-mini", "title": "Other migration"}
    a, b = _spec(tmp_path), _spec(tmp_path, other, "other.json")
    assert cli.main(["spec-docs", str(a), str(b)]) == 0
    md = capsys.readouterr().out
    assert md.startswith("# Migration guide: req-mini, other-mini") and "## Other migration" in md
    assert cli.main(["spec-docs", str(b), "--run", str(_run(tmp_path))]) == 0
    captured = capsys.readouterr()
    assert "not among the inputs" in captured.err and "### From run `run-1`" in captured.out


def test_secrets_in_run_are_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    key = "AKIA" + "ABCDEFGHIJ234567"
    run = _run(tmp_path)
    (run / "diff.patch").write_text(DIFF + f"@@ -9,1 +9,1 @@\n-KEY = '{key}'\n+KEY = '{key}'\n")
    assert cli.main(["spec-docs", str(_spec(tmp_path)), "--run", str(run)]) == 0
    md = capsys.readouterr().out
    assert key not in md and "[REDACTED]" in md


def test_bad_inputs_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = _spec(tmp_path)
    assert cli.main(["spec-docs", str(spec), "--run", str(tmp_path / "missing")]) == 2
    empty = tmp_path / "empty-run"
    empty.mkdir()
    capsys.readouterr()
    assert cli.main(["spec-docs", str(spec), "--run", str(empty)]) == 2
    assert "neither plan.json nor diff.patch" in capsys.readouterr().err
    assert cli.main(["spec-docs", str(tmp_path / "nope.json")]) == 2


def test_load_run_tolerates_odd_shapes(tmp_path: Path) -> None:
    # Regression: a plan.json whose spec/batches/edits had the wrong JSON type crashed with
    # AttributeError/TypeError instead of producing a guide.
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps({"spec": "x", "batches": ["b", {"id": "b1", "status": "skipped",
                                                                            "edits": [1, {"old_text": 5}]}]}))
    info = docs.load_run(run, 10)
    assert info.spec_id is None and len(info.unkept) == 1 and info.counts["batches_by_status"] == {"skipped": 1}
