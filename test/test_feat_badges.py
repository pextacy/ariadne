"""Tests for the ``badge`` feature (ariadne/features/badges.py)."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import badges
from ariadne.features._run_digest_data import load_view

SVG = "{http://www.w3.org/2000/svg}"


def make_run(root: Path, *, statuses: list[str], recall: float | None = 0.97, kept_summary: str | None = "12 passed",
             kept_passed: bool = True) -> Path:
    run = root / "run"
    run.mkdir(parents=True)
    sites = [{"id": f"s{i}", "path": "m.py", "line": i, "status": st, "risk": "low", "tags": []}
             for i, st in enumerate(statuses)]
    batches = []
    if kept_summary is not None:
        batches.append({"id": "b01", "risk": "low", "site_ids": ["s0"], "edits": [], "status": "kept",
                        "test_result": {"passed": kept_passed, "summary": kept_summary}})
    (run / "plan.json").write_text(json.dumps({"spec": {"id": "x"}, "batches": batches, "planner": "p"}))
    (run / "sites.json").write_text(json.dumps(sites))
    summary: dict = {"spec": "x", "dry_run": False}
    if recall is not None:
        summary["eval"] = {"sites": {"recall": recall}}
    (run / "summary.json").write_text(json.dumps(summary))
    return run


def _parse(svg: str) -> ET.Element:
    root = ET.fromstring(svg)
    assert root.tag == f"{SVG}svg" and root.get("role") == "img"
    return root


def test_text_width_table() -> None:
    assert badges.text_width("") == 0
    assert badges.text_width("i") < badges.text_width("m") < badges.text_width("W")
    assert badges.text_width("é") == badges._WIDE  # unknown chars use the fallback width


def test_pick_colour_thresholds() -> None:
    steps = badges.DEFAULTS["thresholds"]["recall"]
    assert badges.pick_colour(1.0, steps) == "brightgreen"
    assert badges.pick_colour(0.9, steps) == "green"
    assert badges.pick_colour(0.1, steps) == "red"
    assert badges.pick_colour(None, steps) == "lightgrey"
    res = badges.DEFAULTS["thresholds"]["residue"]
    assert badges.pick_colour(0, res, upper=True) == "brightgreen"
    assert badges.pick_colour(3, res, upper=True) == "yellow"
    assert badges.pick_colour(500, res, upper=True) == "red"


def test_render_svg_valid_and_accessible() -> None:
    svg = badges.render_svg("re<call>", "98% & up", "green")
    root = _parse(svg)
    assert root.find(f"{SVG}title").text == "re<call>: 98% & up"
    assert root.get("aria-label") == "re<call>: 98% & up"
    body = next(g for g in root.iter(f"{SVG}g") if g.get("clip-path"))
    widths = [int(r.get("width")) for r in body.findall(f"{SVG}rect")][:2]
    assert int(root.get("width")) == sum(widths)
    square = _parse(badges.render_svg("a", "b", "#abc", style="flat-square"))
    assert square.find(f"{SVG}clipPath/{SVG}rect").get("rx") == "0"
    with pytest.raises(ValueError):
        badges.render_svg("a", "b", "not-a-colour")


def test_render_svg_escapes_quotes_in_attribute() -> None:
    svg = badges.render_svg('x" onload="alert(1)', "<b>&", "red")
    root = ET.fromstring(svg)
    assert root.get("aria-label") == 'x" onload="alert(1): <b>&'
    assert root.get("onload") is None


def test_metric_values(tmp_path: Path) -> None:
    view = load_view(make_run(tmp_path, statuses=["applied", "applied", "skipped", "rolled_back"]))
    out = badges.build_badges(view, list(badges.METRICS), badges.DEFAULTS, style="flat")
    assert (out["recall"]["value"], out["recall"]["colour"]) == ("97%", "brightgreen")
    assert (out["sites"]["value"], out["sites"]["colour"]) == ("2/4", "yellowgreen")
    assert (out["tests"]["value"], out["tests"]["colour"]) == ("12 passed", "brightgreen")
    assert (out["residue"]["value"], out["residue"]["colour"]) == ("2", "yellow")
    for b in out.values():
        _parse(b["svg"])


def test_failing_and_unknown_values(tmp_path: Path) -> None:
    view = load_view(make_run(tmp_path, statuses=["skipped"], recall=None, kept_summary="2 failed, 8 passed",
                              kept_passed=False))
    out = badges.build_badges(view, ["recall", "tests", "sites"], badges.DEFAULTS, style="flat")
    assert (out["recall"]["value"], out["recall"]["colour"]) == ("n/a", "lightgrey")
    assert (out["tests"]["value"], out["tests"]["colour"]) == ("2 failed", "red")
    assert out["sites"]["value"] == "0/1"


def test_no_tests_known(tmp_path: Path) -> None:
    view = load_view(make_run(tmp_path, statuses=["applied"], kept_summary=None))
    assert badges.metric_value(view, "tests", badges.DEFAULTS["thresholds"])[:2] == ("n/a", "lightgrey")
    with pytest.raises(ValueError):
        badges.metric_value(view, "bogus", badges.DEFAULTS["thresholds"])


def test_cli_single_metric_prints_svg(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, statuses=["applied"])
    assert main(["badge", "--run", str(run), "--metric", "recall"]) == 0
    root = _parse(capsys.readouterr().out)
    assert "recall: 97%" in root.find(f"{SVG}title").text


def test_cli_out_dir_writes_one_svg_per_metric(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, statuses=["applied", "skipped"])
    out_dir = tmp_path / "badges"
    assert main(["badge", "--run", str(run), "--out-dir", str(out_dir), "--style", "flat-square"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert sorted(p.name for p in out_dir.iterdir()) == ["recall.svg", "residue.svg", "sites.svg", "tests.svg"]
    assert set(data["written"]) == set(badges.METRICS) and "svg" not in data["badges"]["recall"]
    for p in out_dir.iterdir():
        ET.parse(p)


def test_cli_json_labels_from_config_and_bad_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, statuses=["applied"])
    assert main(["badge", "--run", str(run), "--json", "--metric", "sites",
                 "--set", 'features.badge.labels={"sites": "ported"}']) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["badges"]["sites"]["label"] == "ported" and data["badges"]["sites"]["value"] == "1/1"
    assert main(["badge", "--run", str(tmp_path / "nope")]) == 2


def test_cli_out_dir_refuses_symlinked_badge(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, statuses=["applied"])
    out_dir, victim = tmp_path / "badges", tmp_path / "victim.txt"
    out_dir.mkdir()
    victim.write_text("keep")
    (out_dir / "recall.svg").symlink_to(victim)
    assert main(["badge", "--run", str(run), "--out-dir", str(out_dir), "--metric", "recall"]) == 2
    assert victim.read_text() == "keep" and "symlink" in capsys.readouterr().err
