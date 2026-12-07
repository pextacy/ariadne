"""Tests for the ``plan-filter`` feature (ariadne/features/plan_filter.py). Hermetic: tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_filter as pf

from _support import batch_ids as _ids, load_like_apply, make_plan, S_IMP, S_U2, S_U3, S_UTIL, sites_by_id as _sites, write_run


def test_exclude_glob_drops_edits_sites_and_emptied_batches() -> None:
    new, rep = pf.filter_plan(make_plan(), pf.Criteria(exclude=["tests/**"]))
    assert _ids(new) == ["b01", "b02", "b03"]
    assert {r["batch"] for r in rep["removed_batches"]} == {"b04", "b05"}
    assert rep["removed_edits"][0]["path"] == "tests/test_client.py"
    assert "emptied" in rep["removed_batches"][0]["reason"]


def test_include_glob_keeps_matching_edits_only() -> None:
    new, rep = pf.filter_plan(make_plan(), pf.Criteria(include=["pkg/util.py"]))
    assert _ids(new) == ["b02", "b03"]
    b02 = new["batches"][0]
    assert [e["path"] for e in b02["edits"]] == ["pkg/util.py"] and b02["site_ids"] == [S_UTIL]
    assert new["batches"][1]["site_ids"] == [S_U2, S_U3]
    assert "plan-filter removed 2 edit(s), 2 site(s)" in b02["notes"]
    assert rep["after"]["edits"] == 2 and rep["before"]["edits"] == 6


def test_glob_semantics_no_slash_matches_any_depth() -> None:
    new, _ = pf.filter_plan(make_plan(), pf.Criteria(include=["*.cfg"]))
    assert _ids(new) == ["b01"]
    new, _ = pf.filter_plan(make_plan(), pf.Criteria(include=["./pkg/*.py"]))
    assert _ids(new) == ["b02", "b03"]


def test_batch_level_filters() -> None:
    assert _ids(pf.filter_plan(make_plan(), pf.Criteria(risks=["low"]))[0]) == ["b01", "b03"]
    assert _ids(pf.filter_plan(make_plan(), pf.Criteria(statuses=["pending"]))[0]) == ["b03", "b05"]
    assert _ids(pf.filter_plan(make_plan(), pf.Criteria(batches=["b02", "b04"]))[0]) == ["b02", "b04"]
    new, rep = pf.filter_plan(make_plan(), pf.Criteria(skip_batches=["b02"]))
    assert "b02" not in _ids(new) and rep["removed_batches"] == [
        {"batch": "b02", "reason": "batch in --skip-batch", "edits": 3, "sites": 3}]
    with pytest.raises(ValueError):
        pf.filter_plan(make_plan(), pf.Criteria(batches=["b99"]))


def test_tag_filters_use_sites() -> None:
    new, _ = pf.filter_plan(make_plan(), pf.Criteria(tags=["touches-auth"], sites=_sites()))
    assert _ids(new) == ["b03", "b05"]
    assert new["batches"][0]["site_ids"] == [S_U2]  # S_U3 has no tags
    new, _ = pf.filter_plan(make_plan(), pf.Criteria(exclude_tags=["touches-io"], sites=_sites()))
    b02 = next(b for b in new["batches"] if b["id"] == "b02")
    assert [e["site_ids"] for e in b02["edits"]] == [[S_IMP]]
    with pytest.raises(ValueError):
        pf.Criteria(tags=["x"], sites=None)


def test_keep_empty_renumber_and_reset_status() -> None:
    new, rep = pf.filter_plan(make_plan(), pf.Criteria(exclude=["tests/**"]), keep_empty=True)
    assert _ids(new) == ["b01", "b02", "b03", "b04", "b05"] and new["batches"][4]["edits"] == []
    new, rep = pf.filter_plan(make_plan(), pf.Criteria(risks=["medium", "high"]), renumber=True, reset_status=True)
    assert _ids(new) == ["b01", "b02", "b03"] and rep["renumbered"] == {"b02": "b01", "b04": "b02", "b05": "b03"}
    assert {b["status"] for b in new["batches"]} == {"pending"} and new["batches"][0]["test_result"] == {}


def test_input_not_mutated() -> None:
    doc = make_plan()
    before = json.dumps(doc, sort_keys=True)
    pf.filter_plan(doc, pf.Criteria(include=["pkg/**"]), renumber=True)
    assert json.dumps(doc, sort_keys=True) == before


def test_cli_dry_run_and_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-filter", "--run", str(run), "--exclude", "tests/**"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["after"]["batches"] == 3 and "out" not in rep
    out = tmp_path / "f.json"
    assert main(["plan-filter", "--run", str(run), "--tag", "touches-io,pure-refactor", "--renumber",
                 "--out", str(out)]) == 0
    capsys.readouterr()
    plan = load_like_apply(out)
    assert [b.id for b in plan.batches] == ["b01", "b02"]
    raw = json.loads(out.read_text())
    assert raw["provenance"][-1]["tool"] == "plan-filter" and raw["provenance"][-1]["tags"] == ["touches-io", "pure-refactor"]


def test_cli_empty_result_exit_1_and_allow_empty(tmp_path: Path) -> None:
    run = write_run(tmp_path)
    out = tmp_path / "e.json"
    assert main(["plan-filter", "--run", str(run), "--include", "nothing/**", "--out", str(out)]) == 1
    assert not out.exists()
    assert main(["plan-filter", "--run", str(run), "--include", "nothing/**", "--out", str(out), "--allow-empty"]) == 1
    assert load_like_apply(out).batches == []


def test_cli_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-filter", "--run", str(run), "--exclude", "pkg/client.py", "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert "- edit b02 pkg/client.py:1: path matches --exclude pkg/client.py" in text
    assert main(["plan-filter", "--run", str(run), "--risk", "high", "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("## Plan filter") and "### Removed batches" in md


def test_cli_bad_input(tmp_path: Path) -> None:
    run = write_run(tmp_path, sites=False)
    assert main(["plan-filter", "--run", str(run), "--risk", "extreme"]) == 2
    assert main(["plan-filter", "--run", str(run), "--status", "done"]) == 2
    assert main(["plan-filter", "--run", str(run), "--tag", "x"]) == 2  # no sites.json
    assert main(["plan-filter", "--run", str(run), "--sites", str(tmp_path / "none.json")]) == 2
    assert main(["plan-filter", "--run", str(run), "--out", str(run / "plan.json")]) == 2
    assert main(["plan-filter"]) == 2


def test_cli_max_listed_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"plan-filter": {"max_listed": 1}}}))
    assert main(["plan-filter", "--run", str(run), "--include", "setup.cfg", "--config", str(cfg)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert len(rep["removed_edits"]) == 1 and rep["removed_edits_truncated"] == 4
