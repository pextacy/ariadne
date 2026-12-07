"""Tests for the ``plan-rebatch`` feature (ariadne/features/plan_rebatch.py). Hermetic: tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_rebatch as rb

from _support import _batch, _edit, load_like_apply, make_plan, S_IMP, S_T1, S_U3, sites_by_id as _sites, SPEC, write_run


def _paths(b: dict) -> list[str]:
    return [e["path"] for e in b["edits"]]


def test_low_risk_first_and_homogeneous() -> None:
    new, rep = rb.rebatch(make_plan(), 5)
    risks = [b["risk"] for b in new["batches"]]
    assert risks == sorted(risks, key=lambda r: ("low", "medium", "high").index(r))
    assert [b["id"] for b in new["batches"]] == [f"b{i:02d}" for i in range(1, len(new["batches"]) + 1)]
    assert sum(len(b["edits"]) for b in new["batches"]) == 6
    assert all(b["status"] == "pending" and b["test_result"] == {} for b in new["batches"])
    assert rep["dropped_editless"] == [{"batch": "b04", "risk": "high", "status": "skipped", "sites": 1}]


def test_size_limit_and_file_grouping() -> None:
    new, _ = rb.rebatch(make_plan(), 2)
    assert all(len(b["edits"]) <= 2 for b in new["batches"])
    med = [b for b in new["batches"] if b["risk"] == "medium"]
    # client.py's two edits stay together; util.py / tests file go elsewhere
    assert any(_paths(b) == ["pkg/client.py", "pkg/client.py"] for b in med)


def test_whole_file_moves_to_fresh_batch_instead_of_splitting() -> None:
    plan = make_plan()
    plan["batches"] = [_batch("b01", "low", ["a", "b", "c"], [
        _edit("x.py", 1, "a", "A", ["a"]), _edit("y.py", 1, "b", "B", ["b"]), _edit("y.py", 20, "c", "C", ["c"])])]
    new, _ = rb.rebatch(plan, 2)
    assert [_paths(b) for b in new["batches"]] == [["x.py"], ["y.py", "y.py"]]


def test_overlapping_edits_never_split_and_oversized_reported() -> None:
    plan = make_plan()
    plan["batches"] = [
        _batch("b01", "low", ["a"], [_edit("x.py", 1, "a\nb\nc", "A", ["a"], end=3)]),
        _batch("b02", "low", ["b"], [_edit("x.py", 3, "c\nd", "C", ["b"], end=4)]),
        _batch("b03", "low", ["c"], [_edit("x.py", 5, "e", "E", ["c"])]),   # touches line 4: same unit
        _batch("b04", "low", ["d"], [_edit("x.py", 40, "z", "Z", ["d"])]),
    ]
    new, rep = rb.rebatch(plan, 2)
    assert len(new["batches"][0]["edits"]) == 3 and rep["oversized"] == [{"path": "x.py", "edits": 3, "size": 2}]
    assert _paths(new["batches"][1]) == ["x.py"] and new["batches"][1]["edits"][0]["start_line"] == 40


def test_unit_takes_highest_risk() -> None:
    plan = make_plan()
    plan["batches"] = [
        _batch("b01", "low", ["a"], [_edit("x.py", 1, "a", "A", ["a"])]),
        _batch("b02", "high", ["b"], [_edit("x.py", 1, "a", "AA", ["b"])]),
    ]
    new, _ = rb.rebatch(plan, 5)
    assert len(new["batches"]) == 1 and new["batches"][0]["risk"] == "high"


def test_duplicates_merged_and_provenance() -> None:
    plan = make_plan()
    dup = _edit("pkg/client.py", 1, "import requests", "import httpx", ["extra"])
    plan["batches"][4]["edits"].append(dup)
    plan["batches"][4]["site_ids"].append("extra")
    new, rep = rb.rebatch(plan, 5, source="src.json")
    assert rep["duplicates_merged"] == 1
    edits = [e for b in new["batches"] for e in b["edits"] if e["path"] == "pkg/client.py" and e["start_line"] == 1]
    assert len(edits) == 1 and edits[0]["site_ids"] == [S_IMP, "extra"]
    assert edits[0]["provenance"] == {"batch": "b02", "index": 0, "merged_from": ["b05"]}
    prov = new["provenance"][-1]
    assert prov["tool"] == "plan-rebatch" and prov["size"] == 5 and prov["source"] == "src.json"
    assert all(set(v) <= {"b01", "b02", "b03", "b05"} for v in prov["batches"].values())
    assert all(b["notes"].startswith("plan-rebatch from ") for b in new["batches"])
    assert "b02 (rolled_back)" in " ".join(b["notes"] for b in new["batches"])


def test_uncovered_site_attached_and_keep_editless() -> None:
    new, _ = rb.rebatch(make_plan(), 5, keep_editless=True)
    holder = [b for b in new["batches"] if S_U3 in b["site_ids"]]
    assert len(holder) == 1 and "pkg/util.py" in _paths(holder[0])
    assert new["batches"][-1]["site_ids"] == [S_T1] and new["batches"][-1]["edits"] == []
    assert "carried over by plan-rebatch from b04" in new["batches"][-1]["notes"]
    all_sites = [s for b in new["batches"] for s in b["site_ids"]]
    assert len(all_sites) == len(set(all_sites)) == 8


def test_risk_source_sites() -> None:
    new, _ = rb.rebatch(make_plan(), 5, risk_source="sites", sites=_sites())
    by_edit = {(e["path"], e["start_line"]): b["risk"] for b in new["batches"] for e in b["edits"]}
    assert by_edit[("pkg/util.py", 10)] == "high"   # S_U2 is high in sites.json
    assert by_edit[("setup.cfg", 2)] == "low"
    with pytest.raises(ValueError):
        rb.rebatch(make_plan(), 5, risk_source="sites", sites=None)
    with pytest.raises(ValueError):
        rb.rebatch(make_plan(), 0)


def test_deterministic() -> None:
    a, _ = rb.rebatch(make_plan(), 2)
    b, _ = rb.rebatch(make_plan(), 2)
    for d in (a, b):
        d.pop("provenance")
    assert a == b


def test_cli_write_and_loadable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    out = tmp_path / "rb.json"
    assert main(["plan-rebatch", "--run", str(run), "--size", "2", "--out", str(out)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["size"] == 2 and rep["out"] == str(out.resolve())
    plan = load_like_apply(out)
    assert all(len(b.edits) <= 2 for b in plan.batches)
    assert json.loads(out.read_text())["spec"] == SPEC


def test_cli_size_from_act_batch_size(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-rebatch", "--run", str(run), "--set", "act.batch_size=1"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["size"] == 1 and all(b["edits"] <= 1 for b in rep["batches"])
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"features": {"plan-rebatch": {"size": 3}}}))
    assert main(["plan-rebatch", "--run", str(run), "--config", str(cfg)]) == 0
    assert json.loads(capsys.readouterr().out)["size"] == 3


def test_cli_fail_oversized_and_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan = make_plan()
    plan["batches"][1]["edits"][1]["start_line"] = 2  # client.py edits now touch: one unit of 2
    plan["batches"][1]["edits"][1]["end_line"] = 2
    run = write_run(tmp_path, plan=plan)
    assert main(["plan-rebatch", "--run", str(run), "--size", "1", "--fail-oversized", "--format", "text"]) == 1
    assert "oversized: pkg/client.py unit of 2 edits > size 1" in capsys.readouterr().out
    assert main(["plan-rebatch", "--run", str(run), "--size", "1", "--format", "md"]) == 0
    assert capsys.readouterr().out.startswith("## Plan rebatch (size 1)")


def test_cli_bad_input(tmp_path: Path) -> None:
    run = write_run(tmp_path, sites=False)
    assert main(["plan-rebatch", "--run", str(run), "--size", "0"]) == 2
    assert main(["plan-rebatch", "--run", str(run), "--risk-source", "sites"]) == 2
    assert main(["plan-rebatch", "--run", str(run), "--prefix", "../x"]) == 2
    assert main(["plan-rebatch", "--run", str(run), "--out", str(run / "x.json")]) == 2
