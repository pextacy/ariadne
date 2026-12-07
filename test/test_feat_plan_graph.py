"""Tests for the plan-graph feature (Mermaid / DOT / gantt rendering of a plan)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_graph as pg
from ariadne.features import _plan_graph_render as rr


def _site(path: str, line: int, *, risk: str = "low", status: str = "applied", snippet: str = "import requests") -> dict:
    return {"id": f"{path}::<module>::1#{line}", "chunk_id": f"{path}::<module>::1", "path": path, "line": line,
            "snippet": snippet, "risk": risk, "status": status}


def _make_run(tmp_path: Path, *, with_sites: bool = True) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    s1 = _site("pkg/a.py", 3)
    s2 = _site("pkg/a.py", 9, risk="medium", status="rolled_back", snippet='x = "<b>" # "quoted"')
    s3 = _site("pkg/b.py", 5, risk="medium", status="rolled_back")
    s4 = _site("pkg/c.py", 7, risk="high", status="skipped", snippet="token = 'ghp_" + "a" * 36 + "'")
    batches = [
        {"id": "b01", "risk": "low", "site_ids": [s1["id"]], "edits": [{"path": "pkg/a.py"}], "status": "kept",
         "test_result": {"passed": True, "duration_s": 30.0, "n_passed": 5, "n_failed": 0, "tests_ran": True}},
        {"id": "b02", "risk": "medium", "site_ids": [s2["id"], s3["id"]], "edits": [], "status": "rolled_back",
         "test_result": {"passed": False, "duration_s": 40.0, "n_passed": 4, "n_failed": 1, "tests_ran": True}},
        {"id": "b03", "risk": "high", "site_ids": [s4["id"]], "edits": [], "status": "skipped", "test_result": {}},
        {"id": "b04", "risk": "high", "site_ids": [], "edits": [], "status": "pending", "test_result": {}},
    ]
    plan = {"spec": {"id": "x-to-y", "title": "Migrate x: to y"}, "batches": batches, "planner": "offline-rules"}
    (run / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    if with_sites:
        (run / "sites.json").write_text(json.dumps([s1, s2, s3, s4]), encoding="utf-8")
    return run


def test_parse_site_id():
    assert pg.parse_site_id("simple_salesforce/api.py::Salesforce.__init__::40#120") == ("simple_salesforce/api.py", 120)
    assert pg.parse_site_id("weird") == ("weird", 0)


def test_build_graph_sites_level(tmp_path):
    plan, known, notes = pg.load_plan(_make_run(tmp_path))
    g = pg.build_graph(plan, known)
    c = pg.counts(g)
    assert (c["batches"], c["sites"], c["files"]) == (4, 4, 3)
    assert notes == []
    order = [e for e in g.edges if e.style == "order"]
    assert [(e.src, e.dst) for e in order] == [("B1", "B2"), ("B2", "B3"), ("B3", "B4")]
    file_a = next(n for n in g.nodes if n.kind == "file" and n.ref == "pkg/a.py")
    assert file_a.risk == "medium" and file_a.status == "rolled_back"   # worst of its sites


def test_max_sites_collapses_into_more_node(tmp_path):
    plan, known, _ = pg.load_plan(_make_run(tmp_path))
    g = pg.build_graph(plan, known, max_sites=1)
    more = [n for n in g.nodes if n.kind == "more"]
    assert len(more) == 1 and more[0].label == ["+1 more site"]
    assert g.truncated_sites == 1
    # the collapsed site's file is still linked via the "more" node
    assert any(e.src == more[0].id and e.dst.startswith("F") for e in g.edges)


def test_files_level_and_filters(tmp_path):
    plan, known, _ = pg.load_plan(_make_run(tmp_path))
    g = pg.build_graph(plan, known, level="files", risks={"medium"})
    assert pg.counts(g)["batches"] == 1 and pg.counts(g)["sites"] == 0
    labels = sorted(e.label for e in g.edges)
    assert labels == ["1 site", "1 site"]
    g2 = pg.build_graph(plan, known, level="batches", statuses={"kept", "pending"})
    assert [n.ref for n in g2.nodes] == ["b01", "b04"]


def test_split_rejects_unknown_values():
    assert pg._split("low, high", pg.RISKS, "risk") == {"low", "high"}
    with pytest.raises(ValueError, match="unknown risk"):
        pg._split("low,extreme", pg.RISKS, "risk")


def test_mermaid_escapes_and_redacts(tmp_path):
    plan, known, _ = pg.load_plan(_make_run(tmp_path))
    text = rr.to_mermaid(pg.build_graph(plan, known))
    assert text.splitlines()[3] == "flowchart LR"
    assert 'title: "Migrate x: to y"' in text
    assert "#quot;quoted#quot;" in text and "#lt;b#gt;" in text and "#35;" in text
    assert "ghp_" not in text and "[REDACTED]" in text
    assert "classDef c_rolled_back_medium fill:#f9c0c0,stroke:#f9a825" in text
    assert "B1 -.-> B2" in text and 'subgraph legend["Legend"]' in text


def test_dot_output_well_formed(tmp_path):
    plan, known, _ = pg.load_plan(_make_run(tmp_path))
    text = rr.to_dot(pg.build_graph(plan, known), color_by="risk", direction="TB", legend=False)
    assert text.startswith("digraph plan {") and text.rstrip().endswith("}")
    assert "rankdir=TB;" in text and "cluster_legend" not in text
    assert '\\"quoted\\"' in text
    assert 'fillcolor="#ffcdd2"' in text   # high risk fill when colouring by risk
    assert text.count("{") == text.count("}")


def test_gantt_durations_and_tags(tmp_path):
    plan, known, _ = pg.load_plan(_make_run(tmp_path))
    text = rr.to_gantt(pg.build_graph(plan, known), pending_s=10)
    lines = text.splitlines()
    assert lines[0] == "gantt" and "title Migrate x to y" in text   # ':' removed from names
    assert "b01 kept (1 site) :done, t_b01, 2000-01-01 00:00:00, 2000-01-01 00:00:30" in text
    assert ":crit, t_b02, 2000-01-01 00:00:30, 2000-01-01 00:01:10" in text
    assert ":milestone, t_b03, 2000-01-01 00:01:10, 2000-01-01 00:01:10" in text
    assert ":active, t_b04, 2000-01-01 00:01:10, 2000-01-01 00:01:20" in text
    assert [ln.strip() for ln in lines if "section" in ln] == ["section low risk", "section medium risk",
                                                               "section high risk"]


def test_fallback_without_sites_and_from_report(tmp_path):
    run = _make_run(tmp_path, with_sites=False)
    plan, known, notes = pg.load_plan(run)
    assert known == {} and any("no sites.json" in n for n in notes)
    g = pg.build_graph(plan, known)
    site = next(n for n in g.nodes if n.kind == "site" and n.ref.endswith("#9"))
    assert site.status == "rolled_back" and site.risk == "medium" and site.label == ["a.py:9"]
    # report.json-only run
    (run / "report.json").write_text((run / "plan.json").read_text(), encoding="utf-8")
    (run / "plan.json").unlink()
    _, _, notes = pg.load_plan(run)
    assert any("report.json" in n for n in notes)


def test_load_errors(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        pg.load_plan(tmp_path / "nope")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="neither plan.json"):
        pg.load_plan(empty)
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        pg.load_plan(bad)
    bad.write_text(json.dumps({"batches": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no 'batches'"):
        pg.load_plan(bad)


def test_cli_stdout_mermaid_fenced(tmp_path, capsys):
    run = _make_run(tmp_path)
    assert main(["plan-graph", "--run", str(run), "--fence", "--no-legend"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("```mermaid\n") and out.rstrip().endswith("```")
    assert "legend" not in out


def test_cli_out_writes_file_and_summary(tmp_path, capsys):
    run = _make_run(tmp_path)
    out = tmp_path / "o" / "plan.dot"
    assert main(["plan-graph", "--run", str(run / "plan.json"), "--format", "dot", "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["batches"] == 4 and summary["files"] == 3 and summary["format"] == "dot"
    assert out.read_text(encoding="utf-8").startswith("digraph plan {")


def test_cli_json_format_and_bad_input(tmp_path, capsys):
    run = _make_run(tmp_path)
    assert main(["plan-graph", "--run", str(run), "--format", "json", "--level", "files"]) == 0
    model = json.loads(capsys.readouterr().out)
    assert model["counts"]["files"] == 3 and model["planner"] == "offline-rules"
    assert main(["plan-graph", "--run", str(run), "--risk", "bogus"]) == 2
    assert main(["plan-graph", "--run", str(run), "--direction", "XY"]) == 2


def test_cli_out_refuses_run_artifacts(tmp_path):
    # regression: --out could overwrite the plan it was reading (or any run artifact)
    run = _make_run(tmp_path)
    before = (run / "plan.json").read_text(encoding="utf-8")
    assert main(["plan-graph", "--run", str(run), "--out", str(run / "plan.json")]) == 2
    assert main(["plan-graph", "--run", str(run / "plan.json"), "--out", str(run / "sites.json")]) == 2
    assert (run / "plan.json").read_text(encoding="utf-8") == before


def test_mermaid_class_names_cannot_inject_directives():
    # regression: a raw batch status reached the `:::class` suffix and classDef lines unescaped
    plan = {"batches": [{"id": "b01", "risk": "low", "site_ids": [], "status": "x\n    click B1 href \"javascript:alert(1)\""}]}
    text = rr.to_mermaid(pg.build_graph(plan, {}, level="batches"))
    assert not any(line.lstrip().startswith("click") for line in text.splitlines())
    assert all(line.startswith(("    ", "---", "title:", "flowchart")) for line in text.splitlines())
