"""Tests for the ``plan-md`` feature (ariadne/features/plan_md.py). Hermetic: tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_md as pm

SPEC = {"id": "requests-to-httpx", "title": "Requests to httpx", "description": "d", "source_api": ["requests"],
        "target_api": ["httpx"], "rules": [], "queries": []}
S1, S2, S3, S4 = "pkg/a.py::<module>::1#1", "pkg/a.py::f::3#4", "setup.cfg::x::1#2", "pkg/c.py::h::1#9"


def _edit(path, line, old, new, sites, rationale="offline-rules: requests.get -> httpx.get", end=None):
    return {"path": path, "start_line": line, "end_line": end if end is not None else line + max(old.count("\n"), 0),
            "old_text": old, "new_text": new, "site_ids": sites, "rationale": rationale}


def make_plan():
    long_old = "\n".join(f"line{i} = requests.x" for i in range(30))
    return {"spec": dict(SPEC), "planner": "offline-rules", "notes": "plan notes here", "batches": [
        {"id": "b01", "risk": "low", "site_ids": [S1, S3], "status": "kept",
         "test_result": {"passed": True, "summary": "3 passed"}, "notes": "",
         "edits": [_edit("pkg/a.py", 1, "import requests", "import httpx", [S1]),
                   _edit("setup.cfg", 2, "    requests", "    requests\n    httpx", [S3])]},
        {"id": "b02", "risk": "high", "site_ids": [S2], "status": "pending", "test_result": {}, "notes": "careful",
         "edits": [_edit("pkg/a.py", 3, long_old, long_old.replace("requests", "httpx"), [S2]),
                   _edit("pkg/a.py", 40, "", "# added\n", [], "manual insert", end=39)]},
        {"id": "b03", "risk": "medium", "site_ids": [S4], "status": "skipped", "test_result": {}, "notes": "",
         "edits": []},
    ]}


def make_sites():
    return [{"id": S1, "path": "pkg/a.py", "line": 1, "risk": "low", "tags": ["pure-refactor"]},
            {"id": S2, "path": "pkg/a.py", "line": 4, "risk": "high", "tags": ["touches-auth", "touches-io"]},
            {"id": S3, "path": "setup.cfg", "line": 2, "risk": "low", "tags": []},
            {"id": S4, "path": "pkg/c.py", "line": 9, "risk": "medium", "tags": [], "skip_reason": "kept on purpose"}]


def write_run(root: Path, plan=None, sites=True) -> Path:
    run = root / "run"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps(plan or make_plan()))
    if sites:
        (run / "sites.json").write_text(json.dumps(make_sites()))
    (run / "events.jsonl").write_text("")
    return run


def _render(**kw) -> str:
    doc = make_plan()
    sites = {s["id"]: s for s in make_sites()}
    return pm.render(doc, doc["batches"], sites=sites, **kw)


def test_header_and_summary() -> None:
    md = _render()
    assert md.startswith("# Migration plan review: Requests to httpx")
    assert "spec `requests-to-httpx`" in md and "> plan notes here" in md
    assert "| Batches | 3 |" in md and "| Edits | 4 |" in md and "| Files | 3 |" in md
    assert "| **`HIGH`** batches / edits | 1 / 2 |" in md and "| Status `kept` | 1 |" in md


def test_batch_table_and_anchors() -> None:
    md = _render()
    assert "| [b01](#batch-b01) | `LOW` | kept | 2 | 2 |" in md
    assert "## Batch b02" in md and "**`HIGH`** status `pending`" in md


def test_checklist_items_with_tags_and_rationale() -> None:
    md = _render()
    assert "- [ ] **Batch b01 reviewed**" in md
    assert "- [ ] 1. `pkg/a.py:1` `pure-refactor` -- offline-rules: requests.get -> httpx.get" in md
    assert "`pkg/a.py:3-32` `touches-auth` `touches-io`" in md


def test_test_result_and_notes() -> None:
    md = _render()
    assert "tests passed: 3 passed" in md and "> careful" in md


def test_before_after_blocks_and_languages() -> None:
    md = _render()
    assert "  Before:" in md and "  After:" in md
    assert "  ```python\n  import requests\n  ```" in md
    assert "  ```ini\n      requests\n      httpx\n  ```" in md
    assert "Before (insertion):" in md and "(empty)" in md


def test_truncation() -> None:
    md = _render(max_lines=5)
    assert "... (25 more line(s))" in md
    assert "line29" not in md
    assert "line29" in _render(max_lines=0)


def test_diff_style() -> None:
    md = _render(style="diff")
    assert "```diff" in md and "- import requests" in md and "+ import httpx" in md
    assert "Before:" not in md


def test_no_code_and_max_edits() -> None:
    md = _render(code=False)
    assert "```" not in md and "- [ ] 1. `pkg/a.py:1`" in md
    md = _render(max_edits=1)
    assert "_1 more edit(s) not shown (--max-edits 1)_" in md


def test_sites_without_edit_listed() -> None:
    md = _render()
    assert "Sites without an edit:" in md and f"`{S4}` -- kept on purpose" in md


def test_fence_longer_than_backticks() -> None:
    assert pm.fence_for("a ``` b") == "````"
    assert pm.fence_for("plain") == "```"
    block = pm.code_block("x = '```'", "python", 10)
    assert block[0] == "````python" and block[-1] == "````"


def test_lang_of() -> None:
    assert pm.lang_of("a/b.py") == "python" and pm.lang_of("pyproject.toml") == "toml"
    assert pm.lang_of("requirements-dev.txt") == "text" and pm.lang_of("Makefile") == ""


def test_select_filters() -> None:
    doc = make_plan()
    assert [b["id"] for b in pm.select(doc, ["b02"], [], [])] == ["b02"]
    assert [b["id"] for b in pm.select(doc, [], ["low", "medium"], [])] == ["b01", "b03"]
    assert [b["id"] for b in pm.select(doc, [], [], ["skipped"])] == ["b03"]
    with pytest.raises(ValueError):
        pm.select(doc, ["b99"], [], [])


def test_redaction() -> None:
    doc = make_plan()
    secret = "AKIA" + "ABCDEFGHIJKLMNOP"
    doc["batches"][0]["edits"][0]["new_text"] = f"KEY = '{secret}'"
    md = pm.render(doc, doc["batches"])
    assert secret not in md


def test_cli_prints_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-md", "--run", str(run)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Migration plan review") and "`touches-auth`" in out


def test_cli_filters_and_showing_note(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-md", "--run", str(run), "--risk", "high", "--no-code"]) == 0
    out = capsys.readouterr().out
    assert "_Showing 1 of 3 batch(es)._" in out and "## Batch b01" not in out and "## Batch b02" in out


def test_cli_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    out = tmp_path / "review.md"
    assert main(["plan-md", "--run", str(run), "--out", str(out), "--style", "diff"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["batches"] == 3 and summary["edits"] == 4 and "```diff" in out.read_text()
    assert main(["plan-md", "--run", str(run), "--out", str(out)]) == 2
    assert main(["plan-md", "--run", str(run), "--out", str(out), "--force"]) == 0
    assert main(["plan-md", "--run", str(run), "--out", str(run / "review.md")]) == 2


def test_cli_config_defaults(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"plan-md": {"max_lines": 2, "style": "diff"}}}))
    assert main(["plan-md", "--run", str(run), "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "```diff" in out and "more line(s)" in out
    cfg.write_text(json.dumps({"features": {"plan-md": {"style": "fancy"}}}))
    assert main(["plan-md", "--run", str(run), "--config", str(cfg)]) == 2


def test_cli_without_sites(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path, sites=False)
    assert main(["plan-md", "--run", str(run)]) == 0
    out = capsys.readouterr().out
    assert "`pure-refactor`" not in out and "- [ ] 1. `pkg/a.py:1` --" in out


def test_cli_bad_input(tmp_path: Path) -> None:
    run = write_run(tmp_path)
    assert main(["plan-md", "--run", str(run), "--batch", "b42"]) == 2
    assert main(["plan-md", "--run", str(run), "--risk", "extreme"]) == 2
    assert main(["plan-md", "--run", str(run), "--max-lines", "-1"]) == 2
    assert main(["plan-md"]) == 2


def test_malformed_site_tags_do_not_crash() -> None:
    doc = make_plan()
    sites = {S1: {"id": S1, "tags": ["b", 1]}, S3: {"id": S3, "tags": "not-a-list"}}
    md = pm.render(doc, doc["batches"], sites=sites)
    assert "`pkg/a.py:1` `1` `b`" in md


def test_batch_id_and_risk_markdown_is_escaped() -> None:
    doc = make_plan()
    b = doc["batches"][0]
    b["id"], b["risk"], b["status"] = "x](http://evil)|y\n# H", "odd`|", "kept|`"
    md = pm.render(doc, [b])
    assert "](http://evil)" not in md and "\n# H" not in md
    assert "[x\\]\\(http://evil\\)\\|y \\# H](#batch-xhttpevily-h)" in md
    assert "`ODD'\\|`" in md and "status `kept\\|'`" in md and "| Status `kept\\|'` | 1 |" in md
