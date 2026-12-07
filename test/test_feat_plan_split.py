"""Tests for the ``plan-split`` feature (ariadne/features/plan_split.py). Hermetic: tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_split as ps

from _support import _batch, load_like_apply, make_plan, S_GET, S_IMP, S_U2, S_U3, SPEC, write_run


def test_balance_keeps_batches_whole_and_order() -> None:
    batches = [{"id": f"b{i}", "edits": [{}] * n, "site_ids": ["s"] * max(n, 1)} for i, n in enumerate([5, 1, 3, 2, 0])]
    parts = ps.balance(batches, 2)
    assert sorted(i for p in parts for i in p) == [0, 1, 2, 3, 4]
    loads = [sum(len(batches[i]["edits"]) for i in p) for p in parts]
    assert sorted(loads) == [5, 6] and all(p == sorted(p) for p in parts)
    assert ps.balance(batches, 2) == parts  # deterministic


def test_balance_more_parts_than_batches_and_bad_n() -> None:
    batches = [{"id": "a", "edits": [{}], "site_ids": []}, {"id": "b", "edits": [], "site_ids": []}]
    assert len(ps.balance(batches, 5)) == 2
    assert ps.balance([], 3) == []
    with pytest.raises(ValueError):
        ps.balance(batches, 0)


def test_group_by_batch_and_risk() -> None:
    doc = make_plan()
    assert [k for k, _ in ps.group(doc, by="batch", parts=None)] == ["b01", "b02", "b03", "b04", "b05"]
    risk = dict(ps.group(doc, by="risk", parts=None))
    assert [b["id"] for b in risk["low"]] == ["b01", "b03"] and [b["id"] for b in risk["high"]] == ["b04"]


def test_group_by_file_splits_multi_file_batch() -> None:
    groups = dict(ps.group(make_plan(), by="file", parts=None))
    assert set(groups) == {"setup.cfg", "pkg/client.py", "pkg/util.py", "tests/test_client.py"}
    client = groups["pkg/client.py"]
    assert [b["id"] for b in client] == ["b02"] and len(client[0]["edits"]) == 2
    assert client[0]["site_ids"] == [S_IMP, S_GET]
    util = groups["pkg/util.py"]
    assert [b["id"] for b in util] == ["b02", "b03"]
    assert util[1]["site_ids"] == [S_U2, S_U3]  # edit-less site follows its path
    assert [b["id"] for b in groups["tests/test_client.py"]] == ["b04", "b05"]


def test_group_by_dir_depth() -> None:
    assert [k for k, _ in ps.group(make_plan(), by="dir", parts=None)] == [".", "pkg", "tests"]
    assert ps.dir_of("a/b/c/d.py", 1) == "a" and ps.dir_of("a/b/c/d.py", 0) == "a/b/c" and ps.dir_of("x.py", 2) == "."


def test_group_by_owner() -> None:
    from ariadne.extract.schemas import parse_codeowners

    rules = parse_codeowners("* @all\npkg/ @core\ntests/ @qa @core\n")
    groups = dict(ps.group(make_plan(), by="owner", parts=None, rules=rules))
    assert set(groups) == {"@all", "@core", "@qa @core"}
    assert sum(len(b["edits"]) for b in groups["@core"]) == 4


def test_build_parts_metadata_and_provenance(tmp_path: Path) -> None:
    doc = make_plan()
    parts = ps.build_parts(doc, ps.group(doc, by="risk", parts=None), source=tmp_path / "plan.json", mode="by risk")
    assert len(parts) == 3
    for i, p in enumerate(parts, 1):
        assert p["spec"] == doc["spec"] and p["planner"] == "offline-rules"
        assert f"part {i}/3" in p["notes"] and p["notes"].startswith("base notes")
        assert p["provenance"][-1]["tool"] == "plan-split" and p["provenance"][-1]["part"] == i


def test_cli_preview_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-split", "--run", str(run), "--parts", "2"]) == 0
    idx = json.loads(capsys.readouterr().out)
    assert idx["n_parts"] == 2 and idx["written"] == [] and sum(p["edits"] for p in idx["parts"]) == 6
    assert sorted(run.iterdir()) == sorted([run / "plan.json", run / "sites.json", run / "events.jsonl"])


def test_cli_writes_parts_loadable_by_apply(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    out = tmp_path / "parts"
    assert main(["plan-split", "--run", str(run), "--by", "file", "--out-dir", str(out)]) == 0
    idx = json.loads(capsys.readouterr().out)
    assert idx["n_parts"] == 4
    files = sorted(p.name for p in out.iterdir())
    assert "plan.split-index.json" in files and "plan.part-01.json" in files and "sites.part-04.json" in files
    for i in range(1, 5):
        plan = load_like_apply(out / f"plan.part-{i:02d}.json")
        sites = json.loads((out / f"sites.part-{i:02d}.json").read_text())
        ids = {s for b in plan.batches for s in b.site_ids}
        assert ids == {s["id"] for s in sites}
    written_idx = json.loads((out / "plan.split-index.json").read_text())
    assert written_idx["parts"][0]["file"] == "plan.part-01.json" and "written" not in written_idx


def test_cli_parts_cover_every_edit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    out = tmp_path / "p"
    assert main(["plan-split", "--plan", str(run / "plan.json"), "--parts", "3", "--out-dir", str(out)]) == 0
    capsys.readouterr()
    ids = [b.id for i in range(1, 4) for b in load_like_apply(out / f"plan.part-{i:02d}.json").batches]
    assert sorted(ids) == ["b01", "b02", "b03", "b04", "b05"]


def test_cli_refuses_run_dir_and_existing(tmp_path: Path) -> None:
    run = write_run(tmp_path)
    assert main(["plan-split", "--run", str(run), "--parts", "2", "--out-dir", str(run)]) == 2
    out = tmp_path / "o"
    assert main(["plan-split", "--run", str(run), "--parts", "2", "--out-dir", str(out)]) == 0
    assert main(["plan-split", "--run", str(run), "--parts", "2", "--out-dir", str(out)]) == 2
    assert main(["plan-split", "--run", str(run), "--parts", "2", "--out-dir", str(out), "--force"]) == 0


def test_cli_input_errors(tmp_path: Path) -> None:
    run = write_run(tmp_path)
    assert main(["plan-split", "--run", str(run)]) == 2
    assert main(["plan-split", "--run", str(run), "--by", "risk", "--parts", "2"]) == 2
    assert main(["plan-split", "--run", str(run), "--by", "owner"]) == 2  # no CODEOWNERS
    assert main(["plan-split", "--run", str(tmp_path / "nope"), "--parts", "2"]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"spec": SPEC, "batches": [{"id": "b1", "risk": "low", "site_ids": [], "status": "weird"}]}))
    assert main(["plan-split", "--plan", str(bad), "--parts", "1"]) == 2


def test_cli_owner_with_codeowners_and_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    co = tmp_path / "CODEOWNERS"
    co.write_text("pkg/ @core\n")
    assert main(["plan-split", "--run", str(run), "--by", "owner", "--codeowners", str(co), "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert "@core" in text and ps.UNOWNED in text
    assert main(["plan-split", "--run", str(run), "--by", "dir", "--format", "md"]) == 0
    assert capsys.readouterr().out.startswith("## Plan split (by dir)")


def test_group_by_risk_keeps_unknown_risks() -> None:
    # regression: batches whose risk is not low/medium/high silently vanished from --by risk
    doc = {"spec": SPEC, "batches": [_batch("b1", "low", [], []), _batch("b2", "critical", [], [])]}
    groups = ps.group(doc, by="risk", parts=None)
    assert [(k, [b["id"] for b in bs]) for k, bs in groups] == [("low", ["b1"]), ("critical", ["b2"])]


def test_cli_refuses_symlinked_targets(tmp_path: Path) -> None:
    # regression: a (dangling) symlink in --out-dir redirected the part file outside it
    run = write_run(tmp_path)
    out = tmp_path / "o"
    out.mkdir()
    victim = tmp_path / "elsewhere.json"
    (out / "plan.part-01.json").symlink_to(victim)
    assert main(["plan-split", "--run", str(run), "--parts", "2", "--out-dir", str(out), "--force"]) == 2
    assert not victim.exists()
