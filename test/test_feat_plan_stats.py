"""Tests for the ``plan-stats`` feature (ariadne/features/plan_stats.py). Hermetic: tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_stats as ps

RULES = [{"scope": "line", "match": "x", "replace": "y", "note": "requests.get -> httpx.get"},
         {"scope": "line", "match": "a", "replace": "b", "note": "import requests -> import httpx"},
         {"scope": "keep", "file_match": "zeep", "note": "zeep stays"}]
SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d", "source_api": ["requests"],
        "target_api": ["httpx"], "rules": RULES, "queries": []}

S1, S2, S3, S4, S5 = ("pkg/a.py::<module>::1#1", "pkg/a.py::f::3#4", "pkg/b.py::g::1#2", "setup.cfg::x::1#2",
                      "pkg/c.py::h::1#9")


def _edit(path, line, old, new, sites, rationale="offline-rules: requests.get -> httpx.get", end=None):
    return {"path": path, "start_line": line, "end_line": end if end is not None else line, "old_text": old,
            "new_text": new, "site_ids": sites, "rationale": rationale}


def make_plan():
    imp = "offline-rules: import requests -> import httpx; old import kept: still used"
    return {"spec": dict(SPEC), "planner": "offline-rules", "notes": "", "batches": [
        {"id": "b01", "risk": "low", "site_ids": [S1, S2], "status": "kept", "test_result": {"passed": True}, "notes": "",
         "edits": [_edit("pkg/a.py", 1, "import requests", "import requests\nimport httpx", [S1], imp),
                   _edit("pkg/a.py", 4, "    requests.get(u)", "    httpx.get(u)", [S2])]},
        {"id": "b02", "risk": "high", "site_ids": [S3], "status": "pending", "test_result": {}, "notes": "",
         "edits": [_edit("pkg/b.py", 2, "a\nb\nc", "a\nB\nc", [S3]),
                   _edit("pkg/new.py", 1, "", "print(1)\n", [], "manual", end=0),
                   _edit("pkg/b.py", 9, "", "# x\n", [], "manual", end=8)]},
        {"id": "b03", "risk": "medium", "site_ids": [S4, S5], "status": "skipped", "test_result": {}, "notes": "",
         "edits": []},
    ]}


def make_sites():
    def site(sid, risk, tags):
        return {"id": sid, "chunk_id": sid.split("#")[0], "path": sid.split("::")[0], "line": 1, "snippet": "",
                "risk": risk, "tags": tags}
    return [site(S1, "low", ["pure-refactor"]), site(S2, "medium", ["touches-io"]),
            site(S3, "high", ["touches-io", "touches-auth"]), site(S4, "low", []), site(S5, "medium", ["touches-io"])]


def write_run(root: Path, sites: bool = True) -> Path:
    run = root / "run"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps(make_plan()))
    if sites:
        (run / "sites.json").write_text(json.dumps(make_sites()))
    (run / "events.jsonl").write_text("")
    return run


def _sites():
    return {s["id"]: s for s in make_sites()}


def test_totals() -> None:
    rep = ps.compute(make_plan(), _sites())
    t = rep["totals"]
    assert (t["batches"], t["edits"], t["files"]) == (3, 5, 3)
    assert t["sites_in_batches"] == 5 and t["sites_with_edit"] == 3 and t["sites_without_edit"] == 2
    assert t["batches_without_edits"] == 1 and t["insertions"] == 2 and t["file_creations"] == 1
    assert t["max_edits_per_batch"] == 3 and t["mean_edits_per_batch"] == round(5 / 3, 2)


def test_line_delta() -> None:
    assert ps.line_delta("import requests", "import requests\nimport httpx") == (1, 0)
    assert ps.line_delta("a\nb\nc", "a\nB\nc") == (1, 1)
    assert ps.line_delta("", "x\ny\n") == (2, 0)
    assert ps.line_delta("x", "") == (0, 1)
    assert ps.line_delta("same", "same") == (0, 0)


def test_lines_estimate() -> None:
    ln = ps.compute(make_plan())["lines"]
    assert ln["added"] == 1 + 1 + 1 + 1 + 1 and ln["removed"] == 0 + 1 + 1
    assert ln["changed"] == ln["added"] + ln["removed"]
    assert ln["old_lines"] == 1 + 1 + 3 and ln["new_lines"] == 2 + 1 + 3 + 1 + 1


def test_bucket() -> None:
    assert [ps.bucket(n) for n in (0, 1, 2, 3, 4, 7, 8, 16, 31)] == ["0", "1", "2-3", "2-3", "4-7", "4-7", "8-15",
                                                                       "16-31", "16-31"]


def test_histogram_sorted() -> None:
    hist = ps.compute(make_plan())["batch_size_histogram"]
    assert list(hist.items()) == [("0", 1), ("2-3", 2)]


def test_by_risk_and_status() -> None:
    rep = ps.compute(make_plan())
    assert rep["by_risk"]["low"] == {"batches": 1, "edits": 2} and rep["by_risk"]["high"]["edits"] == 3
    assert rep["by_status"] == {"kept": {"batches": 1, "edits": 2}, "pending": {"batches": 1, "edits": 3},
                                "skipped": {"batches": 1, "edits": 0}}


def test_tags_need_sites() -> None:
    assert "tags" not in ps.compute(make_plan())
    tags = ps.compute(make_plan(), _sites())["tags"]
    assert tags["sites"]["touches-io"] == 3 and tags["sites"]["(untagged)"] == 1
    assert tags["edits"]["(untagged)"] == 2 and tags["edits"]["touches-auth"] == 1
    assert tags["site_risk"] == {"high": 1, "low": 2, "medium": 2}


def test_largest_batches_and_files() -> None:
    rep = ps.compute(make_plan(), top=2)
    assert [b["id"] for b in rep["largest_batches"]] == ["b02", "b01"]
    files = rep["largest_files"]
    assert len(files) == 2 and {files[0]["path"], files[1]["path"]} == {"pkg/a.py", "pkg/b.py"}
    assert files[0]["edits"] == 2


def test_rules_used() -> None:
    r = ps.compute(make_plan())["rules"]
    assert r["spec_rules"] == 3
    assert r["used"] == [{"rule": "requests.get -> httpx.get", "scope": "line", "edits": 2},
                         {"rule": "import requests -> import httpx", "scope": "line", "edits": 1}]
    assert r["unused"] == ["zeep stays"]
    rats = {x["rationale"]: x["edits"] for x in r["rationales"]}
    assert rats["requests.get -> httpx.get"] == 2 and rats["manual"] == 2
    assert rats["old import kept: still used"] == 1


def test_rationale_parts() -> None:
    assert ps.rationale_parts("offline-rules: a; b") == ["a", "b"]
    assert ps.rationale_parts("offline-rules (whole file): x -> y") == ["x -> y"]
    assert ps.rationale_parts("plain text") == ["plain text"]
    assert ps.rationale_parts("") == []


def test_empty_plan() -> None:
    plan = make_plan()
    plan["batches"] = []
    rep = ps.compute(plan)
    assert rep["totals"]["batches"] == 0 and rep["totals"]["mean_edits_per_batch"] == 0.0
    assert rep["batch_size_histogram"] == {}


def test_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-stats", "--run", str(run)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["totals"]["edits"] == 5 and rep["sites_available"] and "tags" in rep


def test_cli_text_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-stats", "--run", str(run), "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("plan-stats: spec requests-to-httpx") and "batch size histogram" in text
    assert "rules used: 2/3" in text
    assert main(["plan-stats", "--plan", str(run / "plan.json"), "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("## Plan statistics") and "### Batch size histogram" in md and "### Tags" in md


def test_cli_without_sites(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path, sites=False)
    assert main(["plan-stats", "--run", str(run)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert not rep["sites_available"] and "tags" not in rep


def test_cli_top_and_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-stats", "--run", str(run), "--top", "1"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert len(rep["largest_batches"]) == 1 and len(rep["largest_files"]) == 1
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"plan-stats": {"top": 2, "max_rationales": 1}}}))
    assert main(["plan-stats", "--run", str(run), "--config", str(cfg)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert len(rep["largest_batches"]) == 2 and len(rep["rules"]["rationales"]) == 1


def test_cli_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    out = tmp_path / "stats.md"
    assert main(["plan-stats", "--run", str(run), "--format", "md", "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["report"] == str(out.resolve()) and out.read_text().startswith("## Plan statistics")
    assert main(["plan-stats", "--run", str(run), "--out", str(run / "stats.json")]) == 2  # run dir


def test_cli_bad_input(tmp_path: Path) -> None:
    run = write_run(tmp_path)
    assert main(["plan-stats", "--run", str(run), "--top", "0"]) == 2
    assert main(["plan-stats", "--run", str(tmp_path / "missing")]) == 2
    assert main(["plan-stats", "--run", str(run), "--sites", str(tmp_path / "none.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{\"batches\": 3}")
    assert main(["plan-stats", "--plan", str(bad)]) == 2
    assert main(["plan-stats"]) == 2


def test_redaction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan = make_plan()
    secret = "AKIA" + "ABCDEFGHIJKLMNOP"
    plan["batches"][0]["edits"][0]["rationale"] = f"offline-rules: key {secret}"
    run = tmp_path / "r"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps(plan))
    assert main(["plan-stats", "--run", str(run)]) == 0
    assert secret not in capsys.readouterr().out


def test_malformed_site_tags_do_not_crash() -> None:
    sites = _sites()
    sites[S1]["tags"] = "pure-refactor"   # a string, not a list: must not count characters
    sites[S3]["tags"] = [["nested"]]      # unhashable entries
    sites[S2]["tags"] = 7
    rep = ps.compute(make_plan(), sites)
    assert "p" not in rep["tags"]["sites"] and rep["tags"]["sites"]["['nested']"] == 1


def test_md_escapes_batch_fields() -> None:
    doc = make_plan()
    doc["batches"][0]["status"] = "kept|x"
    md = ps.render_md(ps.compute(doc, _sites()))
    assert "kept\\|x" in md


def test_negative_max_rationales_is_bad_input(tmp_path: Path) -> None:
    run = write_run(tmp_path)
    assert main(["plan-stats", "--run", str(run), "--set", "features.plan-stats.max_rationales=-1"]) == 2
