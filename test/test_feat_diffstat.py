"""Tests for the ``diffstat`` feature (ariadne/features/diffstat.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import diffstat as ds

PATCH = """\
diff --git a/pkg/api.py b/pkg/api.py
index 1111111..2222222 100644
--- a/pkg/api.py
+++ b/pkg/api.py
@@ -1,4 +1,4 @@
-import requests
+import httpx

 def f():
-    return requests.get(url)
+    return httpx.get(url)
@@ -20,2 +20,3 @@ def g():
     x = 1
+--- not a header, an added line
     y = 2
diff --git a/pkg/sub/new.py b/pkg/sub/new.py
new file mode 100644
--- /dev/null
+++ b/pkg/sub/new.py
@@ -0,0 +1,2 @@
+a = 1
+b = 2
\\ No newline at end of file
diff --git a/old.txt b/old.txt
deleted file mode 100644
--- a/old.txt
+++ /dev/null
@@ -1 +0,0 @@
-gone
diff --git a/img.png b/img.png
index 3333333..4444444 100644
Binary files a/img.png and b/img.png differ
"""

PLAN = {"spec": {"id": "x"}, "planner": "p", "batches": [
    {"id": "b01", "risk": "low", "site_ids": [], "status": "kept", "edits": [
        {"path": "pkg/api.py", "start_line": 1, "end_line": 1, "old_text": "import requests", "new_text": "import httpx"}]},
    {"id": "b02", "risk": "medium", "site_ids": [], "status": "kept", "edits": [
        {"path": "pkg/api.py", "start_line": 4, "end_line": 4, "old_text": "    return requests.get(url)",
         "new_text": "    return httpx.get(url)"}]},
    {"id": "b03", "risk": "medium", "site_ids": [], "status": "rolled_back", "edits": [
        {"path": "pkg/api.py", "start_line": 4, "end_line": 4, "old_text": "    return requests.get(url)",
         "new_text": "    return httpx.get(url)"}]},
]}


def make_run(root: Path, patch: str = PATCH, plan: dict | None = PLAN) -> Path:
    run = root / "run"
    run.mkdir(parents=True)
    (run / "diff.patch").write_text(patch)
    if plan is not None:
        (run / "plan.json").write_text(json.dumps(plan))
    return run


def test_parse_patch_files_statuses_and_counts() -> None:
    files = {f.path: f for f in ds.parse_patch(PATCH)}
    assert list(files) == ["pkg/api.py", "pkg/sub/new.py", "old.txt", "img.png"]
    api = files["pkg/api.py"]
    assert (api.insertions, api.deletions, len(api.hunks)) == (3, 2, 2)
    assert api.hunks[1].added == [(21, "--- not a header, an added line")]
    assert files["pkg/sub/new.py"].status == "added" and files["pkg/sub/new.py"].insertions == 2
    assert files["old.txt"].status == "deleted" and files["old.txt"].deletions == 1
    assert files["img.png"].binary and not files["img.png"].hunks


def test_parse_plain_unified_diff_and_rename() -> None:
    plain = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n--- y.py\t2026-01-01\n+++ y.py\t2026-01-02\n@@ -1,0 +2 @@\n+c\n"
    files = ds.parse_patch(plain)
    assert [(f.path, f.insertions, f.deletions) for f in files] == [("x.py", 1, 1), ("y.py", 1, 0)]
    renamed = ds.parse_patch("diff --git a/o.py b/n.py\nsimilarity index 100%\nrename from o.py\nrename to n.py\n")
    assert renamed[0].status == "renamed" and renamed[0].old_path == "o.py" and renamed[0].path == "n.py"


def test_malformed_hunk_raises() -> None:
    with pytest.raises(ValueError):
        ds.parse_patch("diff --git a/x b/x\n@@ -1,2 +1,2 @@\n*bad\n")
    with pytest.raises(ValueError):
        ds.parse_patch("@@ -1 +1 @@\n-a\n+b\n")


def test_summary_line_matches_git() -> None:
    assert ds.summary_line({"files": 1, "insertions": 1, "deletions": 0}) == "1 file changed, 1 insertion(+)"
    assert ds.summary_line({"files": 2, "insertions": 5, "deletions": 4}) == \
        "2 files changed, 5 insertions(+), 4 deletions(-)"
    assert ds.summary_line({"files": 1, "insertions": 0, "deletions": 0}) == \
        "1 file changed, 0 insertions(+), 0 deletions(-)"


def test_bar_scaling() -> None:
    assert ds.bar(3, 2, 5, 40) == "+++--"
    scaled = ds.bar(1000, 10, 1010, 20)
    assert len(scaled) <= 20 and scaled.endswith("-") and scaled.startswith("+")
    assert ds.bar(0, 0, 10, 10) == "" and ds.bar(1, 0, 1000, 10) == "+"


def test_summarise_dirs_and_batches() -> None:
    stats = ds.summarise(ds.parse_patch(PATCH), PLAN, depth=0)
    assert stats["totals"] == {"files": 4, "insertions": 5, "deletions": 3}
    dirs = {d["dir"]: d for d in stats["dirs"]}
    assert dirs["pkg"]["insertions"] == 3 and dirs["pkg/sub"]["files"] == 1 and dirs["."]["files"] == 2
    assert ds.summarise(ds.parse_patch(PATCH), None, depth=1)["batches"] is None
    batches = {b["batch"]: b for b in stats["batches"]}
    assert (batches["b01"]["insertions"], batches["b01"]["deletions"]) == (1, 1)
    assert (batches["b02"]["insertions"], batches["b02"]["deletions"]) == (1, 1)  # kept beats rolled back
    assert "b03" not in batches
    assert batches[ds.UNATTRIBUTED]["insertions"] == 3 and stats["batches"][-1]["batch"] == ds.UNATTRIBUTED


def test_render_text_and_md() -> None:
    stats = ds.summarise(ds.parse_patch(PATCH), PLAN)
    text = ds.render_text(stats, 60)
    assert " pkg/api.py     | 5 +++--" in text and " img.png        | Bin" in text
    assert " 4 files changed, 5 insertions(+), 3 deletions(-)" in text
    assert "By directory:" in text and "By batch:" in text and "b01 [kept]" in text
    md = ds.render_md(stats)
    assert "| `pkg/api.py` | modified | 3 | 2 | 2 |" in md and "### By batch" in md


def test_cli_run_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["diffstat", "--run", str(run)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"].startswith("4 files changed") and data["batches"][0]["batch"] == "b01"
    assert main(["diffstat", "--run", str(run), "--format", "text", "--width", "40"]) == 0
    assert "files changed" in capsys.readouterr().out
    out = tmp_path / "o" / "stat.md"
    assert main(["diffstat", "--run", str(run), "--format", "md", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["out"] == str(out.resolve()) and out.read_text().startswith("## Diffstat")


def test_cli_patch_mode_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    patch = tmp_path / "p.diff"
    patch.write_text(PATCH)
    assert main(["diffstat", "--patch", str(patch)]) == 0
    assert json.loads(capsys.readouterr().out)["batches"] is None
    assert main(["diffstat"]) == 2
    assert main(["diffstat", "--patch", str(patch), "--plan", str(tmp_path / "missing.json")]) == 2
    assert main(["diffstat", "--patch", str(patch), "--width", "5"]) == 2
    (tmp_path / "dry").mkdir()
    assert main(["diffstat", "--run", str(tmp_path / "dry")]) == 2


def test_git_header_path_with_spaces() -> None:
    # A binary diff has no ---/+++ lines; the path came from the header, cut at its first space.
    files = ds.parse_patch("diff --git a/assets/x y.bin b/assets/x y.bin\nindex 1..2 100644\n"
                           "Binary files a/assets/x y.bin and b/assets/x y.bin differ\n")
    assert [f.path for f in files] == ["assets/x y.bin"] and files[0].binary


def test_non_int_start_line_is_unknown_not_a_crash() -> None:
    plan = json.loads(json.dumps(PLAN))
    for b, bad in zip(plan["batches"], ("four", True, 2.5)):
        b["edits"][0]["start_line"] = bad
    assert {e["start"] for es in ds._edit_index(plan).values() for e in es} == {0}
    batches = {b["batch"]: b for b in ds.summarise(ds.parse_patch(PATCH), plan, depth=0)["batches"]}
    assert (batches["b01"]["insertions"], batches["b01"]["deletions"]) == (1, 1)
