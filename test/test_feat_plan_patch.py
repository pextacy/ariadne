"""Tests for the ``plan-patch`` feature (ariadne/features/plan_patch.py). Hermetic: tmp_path only."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_patch as pp

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d", "source_api": ["requests"],
        "target_api": ["httpx"], "rules": [], "queries": []}

CLIENT = "import requests\n\n\ndef fetch(u):\n    return requests.get(u)\n"
UTIL = "import os\nimport requests\n\nx = requests.get\n"


def _edit(path, line, old, new, sites=(), end=None):
    return {"path": path, "start_line": line, "end_line": line - 1 if end == "ins" else (end or line),
            "old_text": old, "new_text": new, "site_ids": list(sites), "rationale": "r"}


def _batch(bid, edits, risk="low", status="pending", sites=None):
    return {"id": bid, "risk": risk, "site_ids": sites if sites is not None else [f"{bid}::s::1#1"],
            "edits": edits, "status": status, "test_result": {}, "notes": ""}


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "client.py").write_text(CLIENT)
    (repo / "pkg" / "util.py").write_text(UTIL)
    return repo


def make_plan(**over):
    batches = [
        _batch("b01", [_edit("pkg/client.py", 1, "import requests", "import httpx"),
                       _edit("pkg/client.py", 5, "    return requests.get(u)", "    return httpx.get(u)")]),
        _batch("b02", [_edit("pkg/util.py", 4, "x = requests.get", "x = httpx.get")], risk="medium"),
    ]
    return {"spec": dict(SPEC), "planner": "offline-rules", "notes": "", "batches": over.get("batches", batches)}


def write_plan(root: Path, plan=None, summary_repo: Path | None = None) -> Path:
    run = root / "run"
    run.mkdir(parents=True, exist_ok=True)
    (run / "plan.json").write_text(json.dumps(plan or make_plan()))
    if summary_repo is not None:
        (run / "summary.json").write_text(json.dumps({"repo": str(summary_repo)}))
    return run


def test_combined_diff_basic(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    rep = pp.build(make_plan(), repo)
    assert rep["edits_placed"] == 3 and rep["edits_not_placed"] == 0
    assert "diff --git a/pkg/client.py b/pkg/client.py" in rep["patch"]
    assert "-import requests\n+import httpx\n" in rep["patch"]
    assert "+x = httpx.get" in rep["patch"]
    assert {f["path"] for f in rep["files"]} == {"pkg/client.py", "pkg/util.py"}
    assert rep["lines_added"] == 3 and rep["lines_removed"] == 3


def test_repo_not_modified(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    pp.build(make_plan(), repo)
    assert (repo / "pkg" / "client.py").read_text() == CLIENT
    assert (repo / "pkg" / "util.py").read_text() == UTIL


def test_patch_applies_with_git_apply(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    rep = pp.build(make_plan(), repo)
    patch = tmp_path / "p.patch"
    patch.write_text(rep["patch"])
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    r = subprocess.run(["git", "apply", str(patch)], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (repo / "pkg" / "client.py").read_text() == CLIENT.replace("requests", "httpx")


def test_stale_edit_skips_whole_batch(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    plan = make_plan()
    plan["batches"][0]["edits"][1]["old_text"] = "    return requests.post(u)"
    rep = pp.build(plan, repo)
    assert rep["edits_not_placed"] == 1
    assert rep["problems"][0]["how"] == "stale" and rep["problems"][0]["batch"] == "b01"
    assert "pkg/client.py" not in rep["patch"]
    b01 = rep["batches"][0]
    assert not b01["landed"] and "cannot be placed" in b01["reason"]
    assert "pkg/util.py" in rep["patch"]


def test_partial_renders_placeable_edits(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    plan = make_plan()
    plan["batches"][0]["edits"][1]["old_text"] = "nope"
    rep = pp.build(plan, repo, partial=True)
    assert "+import httpx" in rep["patch"] and "httpx.get(u)" not in rep["patch"]
    assert rep["batches"][0]["reason"].startswith("partial")


def test_anchor_relocation_and_no_anchor(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    plan = make_plan(batches=[_batch("b01", [_edit("pkg/util.py", 3, "x = requests.get", "x = httpx.get")])])
    rep = pp.build(plan, repo)
    assert rep["placement"] == {"anchor": 1} and rep["relocated"][0]["line"] == 4
    rep = pp.build(plan, repo, anchor_search=False)
    assert rep["edits_not_placed"] == 1 and rep["problems"][0]["how"] == "stale"


def test_ambiguous_old_text(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "dup.py").write_text("a = 1\nb = 2\na = 1\n")
    plan = make_plan(batches=[_batch("b01", [_edit("dup.py", 2, "a = 1", "a = 3")])])
    rep = pp.build(plan, repo)
    assert rep["problems"][0]["how"] == "ambiguous"


def test_mapped_lines_for_dry_run_plans(tmp_path: Path) -> None:
    """Two batches planned against the untouched file: the second is mapped past the first's insertion."""
    repo = make_repo(tmp_path)
    plan = make_plan(batches=[
        _batch("b01", [_edit("pkg/util.py", 2, "import requests", "import requests\nimport httpx")]),
        _batch("b02", [_edit("pkg/util.py", 4, "x = requests.get", "x = httpx.get")]),
    ])
    rep = pp.build(plan, repo)
    assert rep["edits_not_placed"] == 0 and rep["placement"] == {"mapped": 1, "recorded": 1}
    assert "+import httpx" in rep["patch"] and "+x = httpx.get" in rep["patch"]


def test_per_batch_sections(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    rep = pp.build(make_plan(), repo, per_batch=True)
    assert rep["mode"] == "per-batch"
    assert rep["patch"].index("# batch b01") < rep["patch"].index("# batch b02")
    assert rep["batches"][0]["added"] == 2 and rep["batches"][1]["added"] == 1


def test_batch_and_status_selection(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    rep = pp.build(make_plan(), repo, batches=["b02"])
    assert rep["batches_selected"] == 1 and "client.py" not in rep["patch"]
    plan = make_plan()
    plan["batches"][0]["status"] = "rolled_back"
    rep = pp.build(plan, repo, statuses=["rolled_back"])
    assert [b["id"] for b in rep["batches"]] == ["b01"]
    with pytest.raises(ValueError):
        pp.build(make_plan(), repo, batches=["b99"])


def test_file_creation_and_missing_file(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    plan = make_plan(batches=[_batch("b01", [_edit("pkg/new.py", 1, "", "print('hi')\n", end="ins")]),
                              _batch("b02", [_edit("pkg/gone.py", 1, "x", "y")])])
    rep = pp.build(plan, repo)
    assert "--- /dev/null" in rep["patch"] and "new file mode" in rep["patch"]
    assert any(f["new_file"] for f in rep["files"])
    assert rep["problems"][0]["how"] == "missing-file"


def test_bad_path_reported(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    plan = make_plan(batches=[_batch("b01", [_edit("../escape.py", 1, "x", "y")])])
    rep = pp.build(plan, repo)
    assert rep["problems"][0]["how"] == "bad-path"


def test_overlapping_edits_conflict(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    plan = make_plan(batches=[_batch("b01", [_edit("pkg/util.py", 4, "x = requests.get", "x = httpx.get"),
                                             _edit("pkg/util.py", 4, "x = requests.get", "x = other")])])
    rep = pp.build(plan, repo)
    assert {p["how"] for p in rep["problems"]} == {"conflict"} and rep["patch"] == ""


def test_no_newline_at_eof(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "n.py").write_text("a = 1\nb = 2")
    plan = make_plan(batches=[_batch("b01", [_edit("n.py", 2, "b = 2", "b = 3")])])
    rep = pp.build(plan, repo)
    assert pp.NO_EOL in rep["patch"]


def test_snapshot_overlay_used(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "pkg" / "util.py").write_text(UTIL.replace("requests.get", "httpx.get"))  # already migrated
    snap = tmp_path / "run" / "snapshots" / "s001"
    (snap / "files" / "pkg").mkdir(parents=True)
    (snap / "files" / "pkg" / "util.py").write_text(UTIL)
    (snap / "manifest.json").write_text(json.dumps({"existing": ["pkg/util.py"], "missing": []}))
    plan = make_plan(batches=[_batch("b01", [_edit("pkg/util.py", 4, "x = requests.get", "x = httpx.get")], status="kept")])
    run = write_plan(tmp_path, plan, summary_repo=repo)
    (run / "events.jsonl").write_text("")
    assert main(["plan-patch", "--run", str(run), "--format", "json"]) == 0
    assert main(["plan-patch", "--run", str(run), "--format", "json", "--no-snapshots"]) == 1


def test_cli_default_prints_patch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    run = write_plan(tmp_path, summary_repo=repo)
    assert main(["plan-patch", "--run", str(run)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("diff --git a/pkg/client.py")


def test_cli_json_and_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    run = write_plan(tmp_path)
    assert main(["plan-patch", "--plan", str(run / "plan.json"), "--repo", str(repo), "--format", "json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["edits"] == 3 and "patch" in rep and rep["snapshot_files"] == 0
    assert main(["plan-patch", "--plan", str(run), "--repo", str(repo), "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("plan-patch (combined): 3/3 edit(s) placed")


def test_cli_exit_1_on_unplaced(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    plan = make_plan()
    plan["batches"][1]["edits"][0]["old_text"] = "zzz"
    run = write_plan(tmp_path, plan, summary_repo=repo)
    assert main(["plan-patch", "--run", str(run)]) == 1
    captured = capsys.readouterr()
    assert "stale" in captured.err


def test_cli_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    run = write_plan(tmp_path, summary_repo=repo)
    out = tmp_path / "o" / "plan.patch"
    assert main(["plan-patch", "--run", str(run), "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["out"] == str(out.resolve()) and "patch" not in summary
    assert out.read_text().startswith("diff --git")
    assert main(["plan-patch", "--run", str(run), "--out", str(out)]) == 2  # exists
    assert main(["plan-patch", "--run", str(run), "--out", str(out), "--force"]) == 0


def test_cli_refuses_run_dir_out(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    run = write_plan(tmp_path, summary_repo=repo)
    (run / "events.jsonl").write_text("")
    assert main(["plan-patch", "--run", str(run), "--out", str(run / "x.patch")]) == 2


def test_cli_bad_input(tmp_path: Path) -> None:
    run = write_plan(tmp_path)
    assert main(["plan-patch", "--run", str(run)]) == 2  # no repo
    assert main(["plan-patch", "--run", str(run), "--repo", str(tmp_path / "none")]) == 2
    repo = make_repo(tmp_path)
    assert main(["plan-patch", "--run", str(run), "--repo", str(repo), "--status", "bogus"]) == 2
    assert main(["plan-patch", "--run", str(run), "--repo", str(repo), "--context", "-1"]) == 2
    assert main(["plan-patch"]) == 2


def test_context_option(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    run = write_plan(tmp_path, summary_repo=repo)
    assert main(["plan-patch", "--run", str(run), "--context", "0", "--batch", "b02"]) == 0
    out = capsys.readouterr().out
    assert "@@ -4 +4 @@" in out and "import os" not in out


def test_redaction_in_patch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    secret = "AKIA" + "ABCDEFGHIJKLMNOP"
    (repo / "k.py").write_text("key = 'x'\n")
    plan = make_plan(batches=[_batch("b01", [_edit("k.py", 1, "key = 'x'", f"key = '{secret}'")])])
    run = write_plan(tmp_path, plan, summary_repo=repo)
    assert main(["plan-patch", "--run", str(run)]) == 0
    assert secret not in capsys.readouterr().out
    assert main(["plan-patch", "--run", str(run), "--no-redact"]) == 0
    assert secret in capsys.readouterr().out


def test_render_diff_unit() -> None:
    d = pp.render_diff("a.txt", "x\ny\n", "x\nz\n", 3)
    assert d.splitlines()[:3] == ["diff --git a/a.txt b/a.txt", "--- a/a.txt", "+++ b/a.txt"]
    assert pp.render_diff("a.txt", "same\n", "same\n", 3) == ""
    assert pp.diff_stat(d) == (1, 1)


def test_form_feed_line_does_not_break_patch(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "pkg" / "util.py").write_text("import os\n\x0c\nimport requests\n\nx = requests.get\n")
    plan = make_plan(batches=[_batch("b02", [_edit("pkg/util.py", 5, "x = requests.get", "x = httpx.get")])])
    rep = pp.build(plan, repo)
    assert pp.NO_EOL not in rep["patch"]
    assert rep["lines_added"] == 1 and rep["lines_removed"] == 1
    patch = tmp_path / "p.patch"
    patch.write_text(rep["patch"])
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    r = subprocess.run(["git", "apply", str(patch)], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_git_path_quotes_newlines_and_quotes() -> None:
    assert pp.git_path("a/", "pkg/plain name.py") == "a/pkg/plain name.py"
    quoted = pp.git_path("b/", 'x\n+++ evil"\\.py')
    assert "\n" not in quoted and quoted == '"b/x\\n+++ evil\\"\\\\.py"'
    assert "\n+++ evil" not in pp.render_diff("x\n+++ evil", None, "new\n", 3)
