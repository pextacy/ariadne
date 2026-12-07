"""Tests for the ``plan-merge`` feature (ariadne/features/plan_merge.py). Hermetic: tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_merge as pmg

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d", "source_api": ["requests"],
        "target_api": ["httpx"], "rules": [], "queries": []}
SA1, SA2, SB1, SB2, SC1 = ("pkg/a.py::<module>::1#1", "pkg/a.py::f::3#5", "pkg/b.py::<module>::1#1",
                           "pkg/b.py::g::4#6", "setup.cfg::x::1#2")


def _edit(path, line, old, new, sites, end=None):
    return {"path": path, "start_line": line, "end_line": end if end is not None else line, "old_text": old,
            "new_text": new, "site_ids": sites, "rationale": "r"}


def _batch(bid, risk, sites, edits, status="pending"):
    return {"id": bid, "risk": risk, "site_ids": sites, "edits": edits, "status": status, "test_result": {}, "notes": ""}


def _plan(batches, spec=None, planner="offline-rules"):
    return {"spec": dict(spec or SPEC), "planner": planner, "notes": "", "batches": batches}


def plan_a():
    return _plan([
        _batch("b01", "low", [SA1], [_edit("pkg/a.py", 1, "import requests", "import httpx", [SA1])], "kept"),
        _batch("b02", "high", [SA2], [_edit("pkg/a.py", 5, "requests.get(u)", "httpx.get(u)", [SA2])]),
    ])


def plan_b():
    return _plan([
        _batch("b01", "medium", [SB1, "pkg/a.py::<module>::1#1b"],
               [_edit("./pkg/a.py", 1, "import requests", "import httpx", ["pkg/a.py::<module>::1#1b"]),
                _edit("pkg/b.py", 1, "import requests", "import httpx", [SB1])]),
        _batch("b02", "low", [SC1], [_edit("setup.cfg", 2, "requests", "requests\nhttpx", [SC1])]),
    ])


def plan_c_conflict():
    return _plan([
        _batch("b01", "medium", [SA2], [_edit("pkg/a.py", 4, "x\nrequests.get(u)", "x\nhttpx.request(u)", [SA2], end=5)]),
        _batch("b02", "low", [SB2], [_edit("pkg/b.py", 6, "y", "z", [SB2])]),
    ])


def write(root: Path, name: str, plan: dict, sites: list | None = None, run: bool = False) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "plan.json").write_text(json.dumps(plan))
    if sites is not None:
        (d / "sites.json").write_text(json.dumps(sites))
    if run:
        (d / "events.jsonl").write_text("")
    return d / "plan.json"


def test_duplicate_edits_merged_with_sites() -> None:
    new, rep = pmg.merge([plan_a(), plan_b()], ["A", "B"])
    assert new is not None
    assert len(rep["duplicates"]) == 1 and rep["duplicates"][0] == {"path": "pkg/a.py", "start_line": 1,
                                                                    "kept": "P1:b01#0", "duplicate": "P2:b01#0"}
    b01 = new["batches"][0]
    assert b01["edits"][0]["site_ids"] == [SA1, "pkg/a.py::<module>::1#1b"]
    assert "pkg/a.py::<module>::1#1b" in b01["site_ids"]
    b03 = new["batches"][2]  # from P2:b01, without the duplicate edit and its site
    assert [e["path"] for e in b03["edits"]] == ["pkg/b.py"] and b03["site_ids"] == [SB1]
    assert rep["after"]["edits"] == 4


def test_renumber_and_provenance() -> None:
    new, rep = pmg.merge([plan_a(), plan_b()], ["A", "B"])
    assert [b["id"] for b in new["batches"]] == ["b01", "b02", "b03", "b04"]
    assert rep["batches"] == {"b01": "P1:b01", "b02": "P1:b02", "b03": "P2:b01", "b04": "P2:b02"}
    assert "plan-merge: from P2:b01" in new["batches"][2]["notes"]
    e = new["batches"][0]["edits"][0]
    assert e["provenance"] == {"plan": 1, "source": "A", "batch": "b01", "index": 0, "duplicates": ["P2:b01#0"]}
    prov = new["provenance"][-1]
    assert prov["tool"] == "plan-merge" and prov["batches"]["b04"] == "P2:b02" and prov["duplicates"] == 1


def test_conflict_fail_blocks() -> None:
    new, rep = pmg.merge([plan_a(), plan_c_conflict()], ["A", "C"])
    assert new is None and len(rep["conflicts"]) == 1 and "blocked" in rep
    c = rep["conflicts"][0]
    assert c["path"] == "pkg/a.py" and c["a"]["plan"] == 1 and c["b"]["plan"] == 2 and c["b"]["lines"] == "4-5"


def test_conflict_first_keeps_earlier() -> None:
    new, rep = pmg.merge([plan_a(), plan_c_conflict()], ["A", "C"], on_conflict="first")
    texts = [e["new_text"] for b in new["batches"] for e in b["edits"]]
    assert "httpx.get(u)" in texts and "x\nhttpx.request(u)" not in texts
    assert rep["conflicts"][0]["resolution"] == "kept P1:b02"
    assert {d["batch"] for d in rep["dropped_batches"]} == {"P2:b01"}
    assert rep["dropped_edits"][0]["reason"].startswith("conflicts with P1:b02#0")


def test_conflict_skip_drops_both() -> None:
    new, rep = pmg.merge([plan_a(), plan_c_conflict()], ["A", "C"], on_conflict="skip")
    texts = [e["new_text"] for b in new["batches"] for e in b["edits"]]
    assert "httpx.get(u)" not in texts and "x\nhttpx.request(u)" not in texts
    assert rep["conflicts"][0]["resolution"] == "dropped both"
    assert [rep["batches"][k] for k in rep["batches"]] == ["P1:b01", "P2:b02"]


def test_order_matters_for_first() -> None:
    new, rep = pmg.merge([plan_c_conflict(), plan_a()], ["C", "A"], on_conflict="first")
    texts = [e["new_text"] for b in new["batches"] for e in b["edits"]]
    assert "x\nhttpx.request(u)" in texts and "httpx.get(u)" not in texts


def test_insertions_at_same_point_conflict() -> None:
    a = _plan([_batch("b01", "low", [SA1], [_edit("pkg/a.py", 3, "", "import httpx", [SA1], end=2)])])
    b = _plan([_batch("b01", "low", [SB1], [_edit("pkg/a.py", 3, "", "import json", [SB1], end=2)])])
    _, rep = pmg.merge([a, b], ["A", "B"])
    assert len(rep["conflicts"]) == 1
    c = _plan([_batch("b01", "low", [SB1], [_edit("pkg/a.py", 4, "", "import json", [SB1], end=3)])])
    _, rep = pmg.merge([a, c], ["A", "C"])
    assert rep["conflicts"] == []


def test_adjacent_edits_do_not_conflict() -> None:
    a = _plan([_batch("b01", "low", [SA1], [_edit("pkg/a.py", 1, "a", "A", [SA1])])])
    b = _plan([_batch("b01", "low", [SB1], [_edit("pkg/a.py", 2, "b", "B", [SB1])])])
    new, rep = pmg.merge([a, b], ["A", "B"])
    assert rep["conflicts"] == [] and rep["after"]["edits"] == 2


def test_same_plan_overlaps_left_alone() -> None:
    a = _plan([_batch("b01", "low", [SA1], [_edit("pkg/a.py", 1, "a", "A", [SA1])]),
               _batch("b02", "low", [SA2], [_edit("pkg/a.py", 1, "a", "AA", [SA2])])])
    b = _plan([_batch("b01", "low", [SB1], [_edit("pkg/b.py", 1, "b", "B", [SB1])])])
    new, rep = pmg.merge([a, b], ["A", "B"])
    assert rep["conflicts"] == [] and rep["after"]["edits"] == 3


def test_multiset_union_of_repeated_edits() -> None:
    e = _edit("pkg/a.py", 2, "", "import httpx", [], end=1)
    a = _plan([_batch("b01", "low", [SA1], [dict(e)]), _batch("b02", "low", [SA2], [dict(e)])])
    b = _plan([_batch("b01", "low", [SB1], [dict(e)])])
    new, rep = pmg.merge([a, b], ["A", "B"])
    assert rep["after"]["edits"] == 2 and len(rep["duplicates"]) == 1 and rep["conflicts"] == []


def test_order_risk_and_reset_status() -> None:
    new, rep = pmg.merge([plan_a(), plan_b()], ["A", "B"], order="risk", reset_status=True)
    assert [b["risk"] for b in new["batches"]] == ["low", "low", "medium", "high"]
    assert rep["batches"]["b01"] == "P1:b01" and rep["batches"]["b02"] == "P2:b02"
    assert {b["status"] for b in new["batches"]} == {"pending"}


def test_sites_not_repeated_across_batches() -> None:
    a = _plan([_batch("b01", "low", [SA1, SC1], [_edit("pkg/a.py", 1, "a", "A", [SA1])])])
    b = _plan([_batch("b01", "low", [SC1], [])])
    new, rep = pmg.merge([a, b], ["A", "B"])
    assert len(new["batches"]) == 1 and rep["dropped_batches"][0]["reason"] == "all sites already in earlier batches"


def test_planner_label_and_inputs_not_mutated() -> None:
    a, b = plan_a(), plan_b()
    b["planner"] = "claude"
    before = json.dumps([a, b], sort_keys=True)
    new, _ = pmg.merge([a, b], ["A", "B"])
    assert new["planner"] == "merged(offline-rules, claude)"
    assert json.dumps([a, b], sort_keys=True) == before


def test_bad_options() -> None:
    with pytest.raises(ValueError):
        pmg.merge([plan_a(), plan_b()], ["A", "B"], on_conflict="maybe")
    with pytest.raises(ValueError):
        pmg.merge([plan_a(), plan_b()], ["A", "B"], order="random")


def test_cli_report_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pa, pb = write(tmp_path, "a", plan_a(), run=True), write(tmp_path, "b", plan_b())
    assert main(["plan-merge", str(pa.parent), str(pb)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["after"]["batches"] == 4 and "out" not in rep and len(rep["inputs"]) == 2


def test_cli_write_loads_like_apply_and_sites_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from ariadne.features.apply_plan import load_plan
    sites_a = [{"id": SA1, "path": "pkg/a.py", "line": 1}, {"id": SA2, "path": "pkg/a.py", "line": 5},
               {"id": "unused", "path": "z", "line": 1}]
    sites_b = [{"id": SB1, "path": "pkg/b.py", "line": 1}, {"id": SA1, "path": "OTHER", "line": 9},
               {"id": SC1, "path": "setup.cfg", "line": 2}]
    pa, pb = write(tmp_path, "a", plan_a(), sites_a), write(tmp_path, "b", plan_b(), sites_b)
    out, sout = tmp_path / "out" / "merged.json", tmp_path / "out" / "msites.json"
    assert main(["plan-merge", str(pa), str(pb), "--out", str(out), "--sites-out", str(sout)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert [b.id for b in load_plan(out).batches] == ["b01", "b02", "b03", "b04"]
    sites = {s["id"]: s for s in json.loads(sout.read_text())}
    assert set(sites) == {SA1, SA2, SB1, SC1} and sites[SA1]["path"] == "pkg/a.py"
    assert rep["out"] == str(out.resolve())


def test_cli_conflict_exit_1_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pa, pc = write(tmp_path, "a", plan_a()), write(tmp_path, "c", plan_c_conflict())
    out = tmp_path / "m.json"
    assert main(["plan-merge", str(pa), str(pc), "--out", str(out)]) == 1
    assert not out.exists()
    assert main(["plan-merge", str(pa), str(pc), "--out", str(out), "--on-conflict", "first", "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert "conflicts: 1 (on-conflict first)" in text and "-> kept P1:b02" in text and out.exists()


def test_cli_config_on_conflict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pa, pc = write(tmp_path, "a", plan_a()), write(tmp_path, "c", plan_c_conflict())
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"plan-merge": {"on_conflict": "skip"}}}))
    assert main(["plan-merge", str(pa), str(pc), "--config", str(cfg)]) == 0
    assert json.loads(capsys.readouterr().out)["on_conflict"] == "skip"


def test_cli_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pa, pc = write(tmp_path, "a", plan_a()), write(tmp_path, "c", plan_c_conflict())
    assert main(["plan-merge", str(pa), str(pc), "--format", "md"]) == 1
    md = capsys.readouterr().out
    assert md.startswith("## Plan merge") and "### Conflicts" in md and "blocked" in md


def test_cli_spec_mismatch(tmp_path: Path) -> None:
    other = dict(SPEC, id="other-spec")
    pa, pb = write(tmp_path, "a", plan_a()), write(tmp_path, "b", _plan(plan_b()["batches"], spec=other))
    assert main(["plan-merge", str(pa), str(pb)]) == 2
    assert main(["plan-merge", str(pa), str(pb), "--allow-spec-mismatch"]) == 0


def test_cli_bad_input(tmp_path: Path) -> None:
    pa, pb = write(tmp_path, "a", plan_a(), run=True), write(tmp_path, "b", plan_b())
    assert main(["plan-merge", str(pa)]) == 2                                   # one plan
    assert main(["plan-merge", str(pa), str(pa.parent)]) == 2                   # same plan twice
    assert main(["plan-merge", str(pa), str(tmp_path / "nope.json")]) == 2
    assert main(["plan-merge", str(pa), str(pb), "--out", str(pa.parent / "m.json")]) == 2   # run dir
    assert main(["plan-merge", str(pa), str(pb), "--out", str(pb)]) == 2       # over an input
    assert main(["plan-merge", str(pa), str(pb), "--sites-out", str(tmp_path / "s.json")]) == 2  # needs --out
    assert main(["plan-merge", str(pa), str(pb), "--prefix", "b/"]) == 2


def test_md_escapes_batch_ids() -> None:
    a = _plan([_batch("x|y", "low", [SA1], [_edit("pkg/a.py", 1, "import requests", "import httpx", [SA1])])])
    b = _plan([_batch("b|1", "low", [SB1], [_edit("pkg/b.py", 1, "import requests", "import httpx", [SB1])])])
    new, rep = pmg.merge([a, b], ["a", "b"])
    md = pmg.render_md(rep)
    rows = [ln for ln in md.splitlines() if ln.startswith("| b0")]
    assert rows == ["| b01 | P1:x\\|y |", "| b02 | P2:b\\|1 |"]
