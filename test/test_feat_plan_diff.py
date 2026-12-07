"""Tests for the ``plan-diff`` feature (ariadne/features/plan_diff.py). Hermetic: tmp_path only."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_diff as pd

from _support import _batch, _edit, make_plan, S_GET, S_IMP, S_UTIL, write_run


def _write(tmp: Path, name: str, plan: dict) -> Path:
    p = tmp / name
    p.write_text(json.dumps(plan))
    return p


def test_identical() -> None:
    rep = pd.diff_plans(make_plan(), make_plan())
    assert rep["identical"] and rep["edits"]["unchanged"] == 6
    assert all(v == 0 for k, v in rep["summary"].items() if k != "edits_unchanged")


def test_batches_added_removed_reordered() -> None:
    new = make_plan()
    new["batches"] = [new["batches"][i] for i in (0, 2, 1, 3)] + [_batch("b09", "low", ["z"], [])]
    rep = pd.diff_plans(make_plan(), new)
    b = rep["batches"]
    assert [x["batch"] for x in b["added"]] == ["b09"] and [x["batch"] for x in b["removed"]] == ["b05"]
    assert len(b["reordered"]) == 1 and b["reordered"][0]["batch"] in ("b02", "b03")
    assert [x["batch"] for x in rep["edits"]["removed"]] == ["b05"]
    assert not rep["identical"]


def test_batch_field_changes() -> None:
    new = make_plan()
    new["batches"][1].update(risk="high", status="kept", test_result={"passed": True}, notes="n")
    new["batches"][1]["site_ids"] = [S_IMP, "new-site"]
    rep = pd.diff_plans(make_plan(), new)
    ch = rep["batches"]["changed"][0]
    assert ch["batch"] == "b02"
    assert ch["changes"]["risk"] == {"old": "medium", "new": "high"}
    assert ch["changes"]["test_passed"] == {"old": False, "new": True}
    assert ch["changes"]["site_ids"] == {"added": ["new-site"], "removed": [S_GET, S_UTIL]}
    rep2 = pd.diff_plans(make_plan(), new, ignore_notes=True)
    assert "notes" not in rep2["batches"]["changed"][0]["changes"]


def test_edit_changed_with_text_diff() -> None:
    new = make_plan()
    new["batches"][1]["edits"][1]["new_text"] = "    return httpx.get(u, timeout=5)"
    rep = pd.diff_plans(make_plan(), new)
    ch = rep["edits"]["changed"]
    assert len(ch) == 1 and ch[0]["fields"] == ["new_text"] and ch[0]["path"] == "pkg/client.py"
    assert "-    return httpx.get(u)" in ch[0]["text_diff"] and "+    return httpx.get(u, timeout=5)" in ch[0]["text_diff"]


def test_edit_moved_between_batches_and_relocated() -> None:
    new = make_plan()
    moved = new["batches"][1]["edits"].pop(2)
    new["batches"][2]["edits"].append(moved)
    new["batches"][4]["edits"][0]["start_line"] = 7
    new["batches"][4]["edits"][0]["end_line"] = 7
    rep = pd.diff_plans(make_plan(), new)
    ch = rep["edits"]["changed"]
    assert ch[0]["fields"] == ["batch"] and ch[0]["old_batch"] == "b02" and ch[0]["batch"] == "b03"
    rel = rep["edits"]["relocated"]
    assert len(rel) == 1 and rel[0]["changes"]["start_line"] == {"old": 4, "new": 7}
    assert "end_line" in rel[0]["fields"]


def test_edits_added_removed_and_repeated_keys() -> None:
    old = make_plan()
    old["batches"][0]["edits"].append(copy.deepcopy(old["batches"][0]["edits"][0]))
    new = make_plan()
    new["batches"][3]["edits"].append(_edit("new.py", 1, "a", "b", []))
    rep = pd.diff_plans(old, new)
    assert [(e["path"], e["batch"]) for e in rep["edits"]["added"]] == [("new.py", "b04")]
    assert [e["path"] for e in rep["edits"]["removed"]] == ["setup.cfg"]  # the repeated copy
    assert rep["edits"]["unchanged"] == 6


def test_meta_changes() -> None:
    new = make_plan()
    new["spec"]["target_api"] = ["httpx", "anyio"]
    new["planner"] = "claude"
    rep = pd.diff_plans(make_plan(), new)
    fields = {m["field"] for m in rep["plan"]}
    assert fields == {"spec.target_api", "planner"}


def test_match_content_for_renumbered_plan() -> None:
    new = make_plan()
    new["batches"] = new["batches"][1:3]
    for i, b in enumerate(new["batches"], 1):
        b["id"] = f"b{i:02d}"
    rep = pd.diff_plans(make_plan(), new, match="content")
    assert rep["batches"]["renamed"] == [{"new": "b01", "old": "b02"}, {"new": "b02", "old": "b03"}]
    assert rep["edits"]["changed"] == [] and rep["edits"]["unchanged"] == 4
    by_id = pd.diff_plans(make_plan(), new)
    assert by_id["edits"]["changed"]  # matched by id the edits look moved
    with pytest.raises(ValueError):
        pd.diff_plans(make_plan(), new, match="fuzzy")


def test_lcs_and_text_diff_clip() -> None:
    assert pd.lcs_ids(["a", "b", "c", "d"], ["a", "c", "b", "d"]) in ({"a", "b", "d"}, {"a", "c", "d"})
    lines = pd.text_diff("\n".join(map(str, range(50))), "\n".join(map(str, range(1, 51))), 3, 5)
    assert len(lines) == 6 and lines[-1].startswith("...")


def test_redaction_in_output() -> None:
    new = make_plan()
    new["batches"][0]["edits"][0]["new_text"] = 'token = "ghp_' + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8" + '"'
    rep = pd.diff_plans(make_plan(), new)
    assert "ghp_a1B2" not in json.dumps(rep)


def test_cli_formats_and_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    new = make_plan()
    new["batches"][1]["edits"][0]["new_text"] = "import httpx as requests"
    other = _write(tmp_path, "new.json", new)
    assert main(["plan-diff", str(run), str(other)]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["edits_changed"] == 1
    assert main(["plan-diff", str(run), str(other), "--exit-code", "--format", "text"]) == 1
    text = capsys.readouterr().out
    assert "~ edit b02 pkg/client.py:1 [new_text]" in text and "+import httpx as requests" in text
    assert main(["plan-diff", str(run / "plan.json"), str(run), "--exit-code", "--format", "text"]) == 0
    assert "identical" in capsys.readouterr().out
    assert main(["plan-diff", str(run), str(other), "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("## Plan diff") and "```diff" in md


def test_cli_out_and_refusals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    other = _write(tmp_path, "same.json", make_plan())
    out = tmp_path / "r" / "diff.md"
    assert main(["plan-diff", str(run), str(other), "--format", "md", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["identical"] is True and out.read_text().startswith("## Plan diff")
    assert main(["plan-diff", str(run), str(other), "--out", str(run / "d.json")]) == 2
    assert main(["plan-diff", str(run), str(tmp_path / "missing.json")]) == 2
    assert main(["plan-diff", str(run), str(other), "--context", "-1"]) == 2
