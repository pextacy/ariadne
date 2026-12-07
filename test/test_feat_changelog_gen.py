"""Tests for the `changelog` feature (ariadne/features/changelog_gen.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import changelog_gen as cg

SPEC = {
    "id": "requests-to-httpx",
    "title": "Migrate HTTP client from requests to httpx",
    "description": "Replace requests with httpx. Note that httpx does not follow redirects by default. "
                   "Adapters must be reviewed by hand.",
    "source_api": ["requests.get", "requests.Session"],
    "target_api": ["httpx.get", "httpx.Client"],
    "rules": [{"scope": "keep", "file_match": "zeep", "note": "zeep needs a requests.Session"}],
}

DIFF = """diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -1,3 +1,4 @@
 dependencies = [
     "requests>=2.22.0",
+    "httpx>=0.27",
 ]
diff --git a/pkg/client.py b/pkg/client.py
--- a/pkg/client.py
+++ b/pkg/client.py
@@ -1,2 +1,2 @@
-r = requests.get(url)
+r = httpx.get(url)
"""


def _site(sid: str, path: str, line: int, snippet: str, api: str, status: str, risk: str = "low",
          reason: str = "", tags: list[str] | None = None) -> dict:
    return {"id": sid, "chunk_id": sid.split("#")[0], "path": path, "line": line, "snippet": snippet,
            "facts": {"api": api}, "risk": risk, "status": status, "skip_reason": reason, "tags": tags or []}


def _make_run(root: Path, *, diff: str | None = DIFF, dry_run: bool = False) -> Path:
    run = root / "run1"
    run.mkdir()
    sites = [
        _site("a#1", "pkg/client.py", 1, "r = requests.get(url)", "requests.get", "applied"),
        _site("b#5", "pkg/session.py", 5, "s = requests.Session()", "requests.Session", "skipped", "high",
              "kept on the source API by spec rule", ["touches-auth"]),
        _site("c#2", "pkg/session.py", 2, "s2 = requests.Session()", "requests.Session", "rolled_back", "medium",
              "tests failed"),
        _site("d#2", "pyproject.toml", 2, '    "requests>=2.22.0",', "", "applied"),
    ]
    batches = [
        {"id": "b01", "risk": "low", "site_ids": ["a#1", "d#2"], "status": "kept",
         "edits": [{"path": "pkg/client.py", "start_line": 1, "end_line": 1, "old_text": "r = requests.get(url)",
                    "new_text": "r = httpx.get(url)", "site_ids": ["a#1"]}],
         "test_result": {"passed": True, "summary": "3 passed"}},
        {"id": "b02", "risk": "medium", "site_ids": ["c#2"], "status": "rolled_back", "edits": [],
         "test_result": {"passed": False, "summary": "1 failed, 2 passed"}, "notes": "new failures: t::x"},
    ]
    (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": batches, "planner": "offline-rules"}))
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"dry_run": dry_run}))
    if diff is not None:
        (run / "diff.patch").write_text(diff)
    return run


def _entry(run: Path) -> dict:
    return cg.build_entry(cg.load_run(run), dict(cg.DEFAULTS), version="Unreleased", day="2026-12-05")


def test_sections_from_run(tmp_path: Path) -> None:
    entry = _entry(_make_run(tmp_path))
    sec = entry["sections"]
    assert any("httpx>=0.27" in x for x in sec["Added"])
    assert any("`requests.get` -> `httpx.get`" in x for x in sec["Changed"])
    assert any("`pkg/client.py` (+1/-1)" in x for x in sec["Changed"])
    assert any("`requests.Session`; use `httpx.Client`" in x and "2 site(s)" in x for x in sec["Deprecated"])
    assert any("Last use of `requests.get`" in x for x in sec["Removed"])
    notes = "\n".join(sec["Notes"])
    assert "does not follow redirects" in notes and "reviewed by hand" in notes
    assert "zeep needs a requests.Session" in notes
    assert "High-risk site `pkg/session.py:5`" in notes
    assert "Batch `b02`" in notes and "new failures: t::x" in notes
    assert "Skipped 1 site(s) deliberately: kept on the source API by spec rule" in notes
    assert entry["stats"]["apis_migrated"] == ["requests.get"]
    assert entry["stats"]["apis_remaining"] == ["requests.Session"]


def test_render_markdown_order_and_heading(tmp_path: Path) -> None:
    run = cg.load_run(_make_run(tmp_path))
    md = cg.render_markdown(cg.build_entry(run, dict(cg.DEFAULTS), version="2.0.0", day="2026-12-05"))
    assert md.startswith("## [2.0.0] - 2026-12-05\n<!-- ariadne-changelog run=run1 spec=requests-to-httpx -->")
    order = [md.index(f"### {s}") for s in ("Added", "Changed", "Deprecated", "Removed", "Notes")]
    assert order == sorted(order)


def test_files_fallback_to_kept_edits_without_diff(tmp_path: Path) -> None:
    entry = _entry(_make_run(tmp_path, diff=None))
    assert entry["stats"]["n_files_touched"] == 1
    assert any("`pkg/client.py` (+1/-1)" in x for x in entry["sections"]["Changed"])


def test_dry_run_and_nothing_applied(tmp_path: Path) -> None:
    run = _make_run(tmp_path, diff="", dry_run=True)
    sites = json.loads((run / "sites.json").read_text())
    for s in sites:
        s["status"] = "pending"
    (run / "sites.json").write_text(json.dumps(sites))
    entry = _entry(run)
    assert "Changed" not in entry["sections"] and "Removed" not in entry["sections"]
    assert entry["sections"]["Notes"][0].startswith("This run was a dry run")


def test_dependency_parsing_and_breaking_notes() -> None:
    files = cg.diff_files(DIFF)
    added, removed = cg.dependency_changes(files)
    assert added == [("httpx>=0.27", "pyproject.toml")] and removed == []
    assert cg._dependency('name = "x"') == "" and cg._dependency("requests==2.0  # pin") == "requests==2.0"
    notes = cg.breaking_notes("Swap libs. It no longer retries. Fine.", ["no longer"])
    assert notes == ["It no longer retries."]


def test_insertion_index_and_prepend() -> None:
    assert cg.insertion_index(["no heading"]) == 0
    assert cg.insertion_index(["# Changelog", "intro", "```", "# not a heading", "```", "## [1.0]"]) == 5
    assert cg.insertion_index(["# Changelog", "intro"]) == 2
    existing = "# Changelog\n\nIntro.\n\n## [1.0.0] - 2020-01-01\n- old\n"
    marker = "<!-- ariadne-changelog run=r spec=s -->"
    new, line, present = cg.prepend_entry(existing, f"## [Unreleased]\n{marker}\n", marker)
    assert not present and line == 5
    assert new.index("## [Unreleased]") < new.index("## [1.0.0]") and new.index("Intro.") < new.index("Unreleased")
    again, _, present2 = cg.prepend_entry(new, f"## [Unreleased]\n{marker}\n", marker)
    assert present2 and again == new



def test_marker_keeps_run_names_with_spaces_apart() -> None:
    # "nightly run a" and "nightly run b" used to share the marker id "nightly"
    a = f"<!-- ariadne-changelog run={cg._marker_token('nightly run a')} spec=s -->"
    b = f"<!-- ariadne-changelog run={cg._marker_token('nightly run b')} spec=s -->"
    first, _, _ = cg.prepend_entry(None, f"## [Unreleased]\n{a}\n", a)
    _, _, present = cg.prepend_entry(first, f"## [Unreleased]\n{b}\n", b)
    assert not present
    assert "-->" not in cg._marker_token("x --> y")


def test_secrets_are_redacted(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    sites = json.loads((run / "sites.json").read_text())
    sites[1]["snippet"] = 's = requests.Session(); key = "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"'
    (run / "sites.json").write_text(json.dumps(sites))
    md = cg.render_markdown(_entry(run))
    assert "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789" not in md


def test_cli_markdown_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    assert main(["changelog", "--run", str(run)]) == 0
    assert capsys.readouterr().out.startswith("## [Unreleased]")
    assert main(["changelog", "--run", str(run), "--format", "json", "--version", "1.2.3",
                 "--date", "2026-01-02"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["heading"] == "## [1.2.3] - 2026-01-02" and data["markdown"].startswith("## [1.2.3]")


def test_cli_prepend_dry_run_then_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    target = tmp_path / "CHANGELOG.md"
    target.write_text("# Changelog\n\n## [0.1.0] - 2020-01-01\n- first\n")
    before = target.read_text()
    assert main(["changelog", "--run", str(run), "--prepend", str(target)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] and not out["written"] and "+## [Unreleased]" in out["preview"]
    assert target.read_text() == before
    assert main(["changelog", "--run", str(run), "--prepend", str(target), "--write"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["written"] and target.read_text().index("[Unreleased]") < target.read_text().index("[0.1.0]")
    assert main(["changelog", "--run", str(run), "--prepend", str(target), "--write"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["already_present"] and not out["written"]
    assert target.read_text().count("ariadne-changelog run=run1") == 1


def test_cli_prepend_creates_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    target = tmp_path / "NEW.md"
    assert main(["changelog", "--run", str(run), "--prepend", str(target), "--write"]) == 0
    assert json.loads(capsys.readouterr().out)["created"]
    assert target.read_text().startswith("# Changelog\n")


@pytest.mark.parametrize("argv", [
    ["--run", "MISSING"],
    ["--write"],
    ["--date", "05/12/2026"],
    ["--prepend", "RUN/CHANGELOG.md"],
])
def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]) -> None:
    run = _make_run(tmp_path)
    args = [a.replace("RUN", str(run)) for a in argv]
    if args[0] != "--run":
        args = ["--run", str(run), *args]
    else:
        args[1] = str(tmp_path / "missing")
    assert main(["changelog", *args]) == 2
    assert "error" in capsys.readouterr().err


def test_bad_run_dir_without_plan(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="plan.json"):
        cg.load_run(tmp_path / "empty")
