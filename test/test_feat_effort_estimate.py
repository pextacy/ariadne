"""Tests for the estimate feature (ariadne/features/effort_estimate.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import effort_estimate as ee

BRANCHY = "import requests\n\n\ndef f(x):\n" + "".join(f"    if x == {i}:\n        x += 1\n" for i in range(10)) + \
    "    return requests.get('u')\n"


def _site(path: str, line: int, risk: str, tags: list[str] | None = None, status: str = "pending") -> dict:
    return {"id": f"{path}#{line}", "path": path, "line": line, "snippet": "", "risk": risk,
            "tags": tags or [], "status": status}


def _opts(**over) -> dict:
    cfg = {"features": {"estimate": over}} if over else {}
    return ee.options(cfg)


def test_site_minutes_risk_tags_complexity():
    o = _opts()
    low = ee.estimate_site(_site("a.py", 1, "low"), None, o)
    assert low["minutes"] == 5.0 and low["review_minutes"] == 1.0
    auth = ee.estimate_site(_site("a.py", 1, "high", ["touches-auth", "touches-money"]), None, o)
    assert auth["minutes"] == pytest.approx(45 * 1.5 * 1.75, rel=1e-3)
    cx = ee.estimate_site(_site("a.py", 1, "medium"), 11, o)
    assert cx["complexity_factor"] == pytest.approx(1.4) and cx["minutes"] == pytest.approx(21.0)
    assert cx["low"] < cx["minutes"] + cx["review_minutes"] < cx["high"]


def test_complexity_factor_capped():
    o = _opts()
    assert ee.complexity_factor(None, o) == 1.0 and ee.complexity_factor(1, o) == 1.0
    assert ee.complexity_factor(500, o) == 2.0


def test_batch_includes_fixed_overheads():
    o = _opts()
    rows = [ee.estimate_site(_site("a.py", i, "low"), None, o) for i in (1, 2)]
    b = ee.estimate_batch("b01", "low", "kept", rows, o)
    assert b["work_minutes"] == 15.0 and b["review_minutes"] == 7.0 and b["total_minutes"] == 22.0
    assert b["low_minutes"] == pytest.approx(9.6 + 10) and b["high_minutes"] == pytest.approx(14.4 + 10)


def test_config_overrides_merge_and_validate():
    o = _opts(base_minutes={"high": 90}, tag_weights={"touches-auth": 3})
    assert o["base_minutes"] == {"low": 5.0, "medium": 15.0, "high": 90.0}
    assert o["tag_weights"]["touches-money"] == 1.75 and o["tag_weights"]["touches-auth"] == 3.0
    for bad in ({"base_minutes": {"critical": 1}}, {"uncertainty": {"low": 1.5}},
                {"hours_per_day": 0}, {"tag_weights": {"x": "a"}}):
        with pytest.raises(ValueError):
            ee.options({"features": {"estimate": bad}})


def _run(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text(BRANCHY)
    sites = [_site("a.py", 25, "medium", status="applied"), _site("a.py", 1, "low"),
             _site("b.py", 3, "high", ["touches-auth"])]
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "plan.json").write_text(json.dumps({"spec": {"id": "req"}, "batches": [
        {"id": "b01", "risk": "medium", "site_ids": ["a.py#25", "a.py#1"], "status": "kept"}]}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def test_report_from_run_with_unbatched_and_complexity(tmp_path):
    report = ee.build_report({}, _run(tmp_path), None, None, _opts(), remaining=False)
    assert report["spec"] == "req" and report["n_sites"] == 3
    assert [b["id"] for b in report["batches"]] == ["b01", "unbatched"]
    site = next(s for s in report["sites"] if s["id"] == "a.py#25")
    assert site["cyclomatic"] == 11 and site["complexity_factor"] == pytest.approx(1.4)
    t = report["total"]
    assert t["low_hours"] < t["total_hours"] < t["high_hours"]
    assert t["total_minutes"] == pytest.approx(sum(b["total_minutes"] for b in report["batches"]), abs=0.2)
    assert t["confidence"] in ("high", "medium", "low") and report["by_risk"]["high"]["sites"] == 1


def test_remaining_drops_applied(tmp_path):
    report = ee.build_report({}, _run(tmp_path), None, None, _opts(), remaining=True)
    assert report["n_sites"] == 2 and all(s["status"] != "applied" for s in report["sites"])


def test_confidence_levels():
    o = _opts()
    lows = [ee.estimate_site(_site("a.py", 1, "low"), None, o)]
    highs = [ee.estimate_site(_site("a.py", 1, "high"), None, o)]
    assert ee._confidence(lows, o)[0] == "high" and ee._confidence(highs, o)[0] == "low"
    assert ee._confidence([], o) == ("high", 0.0)


def test_cli_scan_mode_json(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "auth.py").write_text("import requests\n\ndef login(password):\n    return requests.post('u', password)\n")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"id": "req", "title": "t", "description": "d", "source_api": ["requests.post"],
                                "target_api": ["httpx.post"]}))
    assert main(["estimate", "--repo", str(repo), "--spec", str(spec)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "scan" and out["n_sites"] >= 1
    usage = next(s for s in out["sites"] if s["line"] == 4)
    assert usage["risk"] == "high" and "touches-auth" in usage["tags"]
    assert out["batches"][0]["status"] == "proposed"


def test_cli_markdown_and_bad_input(tmp_path, capsys):
    run = _run(tmp_path)
    out_file = tmp_path / "x" / "est.md"
    assert main(["estimate", "--run", str(run), "--format", "md", "--out", str(out_file)]) == 0
    text = capsys.readouterr().out
    assert "# Effort estimate: req" in text and "| b01 |" in text and "unbatched" in text
    assert out_file.read_text().strip() == text.strip()
    assert main(["estimate"]) == 2
    assert main(["estimate", "--run", str(run), "--set", "features.estimate.hours_per_day=-1"]) == 2
