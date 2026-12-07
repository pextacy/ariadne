"""Tests for the ``plan-sample`` feature (ariadne/features/plan_sample.py). Hermetic: tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_sample as psm

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d", "source_api": ["requests"],
        "target_api": ["httpx"], "rules": [], "queries": []}
RISKS = ["low", "medium", "medium", "high"]
FILES = ["pkg/a.py", "pkg/b.py", "tests/test_a.py"]
TAGS = [["pure-refactor"], ["touches-io"], ["touches-io", "touches-auth"], []]


def _sid(b, k):
    return f"{FILES[k % 3]}::f{b}_{k}::1#{k + 1}"


def make_plan():
    batches = []
    for b in range(4):
        edits = [{"path": FILES[k % 3], "start_line": k + 1, "end_line": k + 1, "old_text": f"old {b} {k}",
                  "new_text": f"new {b} {k}", "site_ids": [_sid(b, k)], "rationale": "r"} for k in range(5)]
        batches.append({"id": f"b{b + 1:02d}", "risk": RISKS[b], "site_ids": [_sid(b, k) for k in range(5)] + [f"x::{b}::1#1"],
                        "edits": edits, "status": "kept" if b == 0 else "pending", "test_result": {}, "notes": ""})
    batches.append({"id": "b05", "risk": "low", "site_ids": ["y::1::1#1"], "edits": [], "status": "skipped",
                    "test_result": {}, "notes": ""})
    return {"spec": dict(SPEC), "planner": "offline-rules", "notes": "", "batches": batches}


def make_sites():
    out = []
    for b in range(4):
        for k in range(5):
            out.append({"id": _sid(b, k), "path": FILES[k % 3], "line": k + 1, "risk": "high" if k == 4 else RISKS[b],
                        "tags": TAGS[(b + k) % 4]})
    return out


def write_run(root: Path, plan=None, sites=True) -> Path:
    run = root / "run"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps(plan or make_plan()))
    if sites:
        (run / "sites.json").write_text(json.dumps(make_sites()))
    (run / "events.jsonl").write_text("")
    return run


def _sites():
    return {s["id"]: s for s in make_sites()}


def _items(dims=("risk",), source="batch"):
    items = psm.population(make_plan(), _sites(), source)
    psm.assign_strata(items, list(dims))
    return items


def test_population() -> None:
    items = psm.population(make_plan(), _sites())
    assert len(items) == 20 and items[0]["batch"] == "b01" and items[0]["index"] == 0
    assert items[0]["tags"] == ["pure-refactor"]


def test_allocate_proportional_and_min() -> None:
    assert psm.allocate({"a": 10, "b": 10}, 4) == {"a": 2, "b": 2}
    assert psm.allocate({"a": 18, "b": 1, "c": 1}, 5) == {"a": 3, "b": 1, "c": 1}
    assert psm.allocate({"a": 18, "b": 1, "c": 1}, 5, min_per=0) == {"a": 5, "b": 0, "c": 0}
    assert psm.allocate({"a": 2, "b": 3}, 100) == {"a": 2, "b": 3}
    assert psm.allocate({"a": 5, "b": 5, "c": 5}, 2) == {"a": 1, "b": 1, "c": 0}
    assert psm.allocate({}, 3) == {}


def test_allocate_sum_property() -> None:
    sizes = {"x": 7, "y": 3, "z": 11, "w": 1}
    for n in range(0, 25):
        a = psm.allocate(sizes, n)
        assert sum(a.values()) == min(n, 22) and all(a[k] <= sizes[k] for k in sizes)


def test_sample_deterministic_and_seed_changes() -> None:
    a, _ = psm.sample(_items(), 6, seed=1)
    b, _ = psm.sample(_items(), 6, seed=1)
    assert [(i["batch"], i["index"]) for i in a] == [(i["batch"], i["index"]) for i in b]
    seeds = {tuple((i["batch"], i["index"]) for i in psm.sample(_items(), 6, seed=s)[0]) for s in range(6)}
    assert len(seeds) > 1


def test_sample_stratified_by_risk() -> None:
    chosen, strata = psm.sample(_items(), 6, seed=0)
    assert strata == {"high": {"population": 5, "sampled": 2}, "low": {"population": 5, "sampled": 2},
                      "medium": {"population": 10, "sampled": 2}}
    assert {i["risk"] for i in chosen} == {"low", "medium", "high"}
    order = [(i["batch"], i["index"]) for i in chosen]
    assert order == sorted(order)


def test_strata_by_file_and_dir_and_batch() -> None:
    items = _items(("file",))
    assert {i["stratum"] for i in items} == set(FILES)
    items = _items(("dir",))
    assert {i["stratum"] for i in items} == {"pkg", "tests"}
    items = _items(("batch", "risk"))
    assert items[0]["stratum"] == "b01 | low"


def test_tag_stratum_uses_rarest_tag() -> None:
    items = _items(("tag",))
    multi = [i for i in items if i["tags"] == ["touches-auth", "touches-io"]]
    assert multi and all(i["stratum"] == "touches-auth" for i in multi)
    assert any(i["stratum"] == psm.UNTAGGED for i in items)


def test_risk_source_sites() -> None:
    items = psm.population(make_plan(), _sites(), "sites")
    assert items[4]["risk"] == "high" and items[0]["risk"] == "low"


def test_stratum_sample_independent_of_other_strata() -> None:
    items = _items(("file",))
    a, strata = psm.sample(items, 9, seed=3)
    n_a = strata["pkg/a.py"]["sampled"]
    assert strata["pkg/a.py"]["population"] == 8 and 0 < n_a < 8
    only = [i for i in _items(("file",)) if i["path"] == "pkg/a.py"]
    b, _ = psm.sample(only, n_a, seed=3)
    assert [(i["batch"], i["index"]) for i in a if i["path"] == "pkg/a.py"] == [(i["batch"], i["index"]) for i in b]


def test_reduced_plan_loads_like_apply() -> None:
    from ariadne.features._plan_ops_io import verify_doc
    chosen, _ = psm.sample(_items(), 5, seed=2)
    new, mapping = psm.reduced_plan(make_plan(), chosen, renumber=True, reset_status=True)
    verify_doc(new)
    assert sum(len(b["edits"]) for b in new["batches"]) == 5
    assert [b["id"] for b in new["batches"]] == [f"b{i:02d}" for i in range(1, len(new["batches"]) + 1)]
    assert all(b["status"] == "pending" for b in new["batches"])
    for b in new["batches"]:
        covered = {s for e in b["edits"] for s in e["site_ids"]}
        assert covered <= set(b["site_ids"])
        assert "plan-sample:" in b["notes"]


def test_reduced_plan_siteless_edit_keeps_batch_sites() -> None:
    plan = make_plan()
    for e in plan["batches"][1]["edits"]:
        e["site_ids"] = []
    items = psm.population(plan, None)
    psm.assign_strata(items, ["batch"])
    chosen = [i for i in items if i["batch"] == "b02"][:1]
    new, _ = psm.reduced_plan(plan, chosen)
    assert new["batches"][0]["site_ids"] == plan["batches"][1]["site_ids"]


def test_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-sample", "--run", str(run), "-n", "4", "--seed", "5"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["sampled"] == 4 and rep["population"] == 20 and rep["by"] == ["risk"]
    assert set(rep["strata"]) == {"low", "medium", "high"} and rep["edits"][0]["old"].startswith("old")
    assert main(["plan-sample", "--run", str(run), "-n", "4", "--seed", "5"]) == 0
    assert json.loads(capsys.readouterr().out)["edits"] == rep["edits"]


def test_cli_fraction_and_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-sample", "--run", str(run), "--fraction", "0.25", "--by", "tag", "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("plan-sample: 5 of 20 edit(s), by tag, seed 0")
    assert main(["plan-sample", "--run", str(run), "--by", "file,risk", "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("## Plan spot-check sample") and "| [ ] |" in md


def test_cli_out_reduced_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from ariadne.features.apply_plan import load_plan
    run = write_run(tmp_path)
    out = tmp_path / "spot.json"
    assert main(["plan-sample", "--run", str(run), "-n", "6", "--out", str(out), "--renumber"]) == 0
    rep = json.loads(capsys.readouterr().out)
    plan = load_plan(out)
    assert sum(len(b.edits) for b in plan.batches) == 6 and rep["out"] == str(out.resolve())
    raw = json.loads(out.read_text())
    assert raw["provenance"][-1]["tool"] == "plan-sample" and len(raw["provenance"][-1]["edits"]) == 6
    assert main(["plan-sample", "--run", str(run), "--out", str(out)]) == 2  # exists
    assert main(["plan-sample", "--run", str(run), "--out", str(run / "s.json")]) == 2  # run dir


def test_cli_n_larger_than_population(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-sample", "--run", str(run), "-n", "100"]) == 0
    assert json.loads(capsys.readouterr().out)["sampled"] == 20


def test_cli_no_edits_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan = make_plan()
    plan["batches"] = [plan["batches"][-1]]
    run = write_run(tmp_path, plan=plan)
    assert main(["plan-sample", "--run", str(run)]) == 1
    assert json.loads(capsys.readouterr().out)["sampled"] == 0


def test_cli_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"plan-sample": {"n": 3, "by": "file", "min_per_stratum": 0}}}))
    assert main(["plan-sample", "--run", str(run), "--config", str(cfg)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["sampled"] == 3 and rep["by"] == ["file"]


def test_cli_bad_input(tmp_path: Path) -> None:
    run = write_run(tmp_path, sites=False)
    assert main(["plan-sample", "--run", str(run), "--by", "tag"]) == 2  # no sites
    assert main(["plan-sample", "--run", str(run), "--by", "colour"]) == 2
    assert main(["plan-sample", "--run", str(run), "--fraction", "1.5"]) == 2
    assert main(["plan-sample", "--run", str(run), "-n", "0"]) == 2
    assert main(["plan-sample", "--run", str(run), "--min-per-stratum", "-1"]) == 2
    assert main(["plan-sample", "--run", str(run), "--risk-source", "sites"]) == 2
    assert main(["plan-sample"]) == 2


def test_string_or_mixed_site_tags_are_not_split_into_characters() -> None:
    sites = _sites()
    sites[_sid(0, 0)]["tags"] = "touches-io"
    sites[_sid(0, 1)]["tags"] = ["touches-io", 3, None]
    items = psm.population(make_plan(), sites)
    assert items[0]["tags"] == [] and items[1]["tags"] == ["touches-io"]


def test_markdown_escapes_batch_ids() -> None:
    plan = make_plan()
    plan["batches"][0]["id"] = "b|01"
    items = psm.population(plan, _sites())
    psm.assign_strata(items, ["batch"])
    chosen, strata = psm.sample(items, 20)
    md = psm.render_md(psm.build_report(items, chosen, strata, dims=["batch"], seed=0, n=20))
    assert "| [ ] | b\\|01 |" in md
