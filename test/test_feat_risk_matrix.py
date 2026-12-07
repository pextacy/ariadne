"""Tests for the ``risk-matrix`` feature (ariadne/features/risk_matrix.py)."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import risk_matrix as rm

SVG = "{http://www.w3.org/2000/svg}"


def _site(path: str, risk: str, tags: list[str], status: str = "skipped") -> dict:
    return {"id": f"{path}#{risk}{len(tags)}{status}", "path": path, "line": 1, "risk": risk, "tags": tags,
            "status": status}


SITES = [
    _site("pkg/a.py", "high", ["touches-auth", "touches-io"]),
    _site("pkg/a.py", "medium", ["touches-auth"], "applied"),
    _site("pkg/sub/b.py", "medium", ["touches-auth"], "rolled_back"),
    _site("pkg/sub/b.py", "low", ["pure-refactor"], "applied"),
    _site("setup.py", "low", []),
]


def make_run(root: Path, sites: list[dict] = SITES) -> Path:
    run = root / "run"
    run.mkdir(parents=True)
    (run / "sites.json").write_text(json.dumps(sites))
    return run


def test_matrix_counts_and_totals() -> None:
    r = rm.build(SITES)
    assert r["risks"] == ["high", "medium", "low"]
    assert r["tags"] == ["touches-auth", "pure-refactor", "touches-io", rm.UNTAGGED]
    m = r["overall"]
    assert m["n_sites"] == 5 and m["max_cell"] == 2
    assert m["cells"]["medium"]["touches-auth"]["sites"] == 2
    assert m["cells"]["medium"]["touches-auth"]["statuses"]["rolled_back"] == 1
    assert m["rows"]["high"]["sites"] == 1 and m["columns"]["touches-auth"] == 3
    assert m["cells"]["low"][rm.UNTAGGED]["sites"] == 1


def test_unknown_risk_and_status_filter() -> None:
    r = rm.build([*SITES, _site("x.py", "critical", ["t"])], statuses=["applied"])
    assert r["risks"] == ["high", "medium", "low"] and r["overall"]["n_sites"] == 2
    r2 = rm.build([*SITES, _site("x.py", "critical", ["t"])])
    assert r2["risks"][-1] == "critical" and r2["overall"]["rows"]["critical"]["sites"] == 1


def test_max_tags_folds_into_other() -> None:
    r = rm.build(SITES, max_tags=1)
    assert r["tags"] == ["touches-auth", rm.OTHER, rm.UNTAGGED]
    assert r["overall"]["cells"]["low"][rm.OTHER]["sites"] == 1
    assert r["overall"]["cells"]["high"][rm.OTHER]["sites"] == 1


def test_by_dir_and_file_groups() -> None:
    by_dir = rm.build(SITES, by="dir")
    assert list(by_dir["groups"]) == ["pkg", "pkg/sub", "."]  # high-risk dir first
    assert by_dir["groups"]["pkg/sub"]["n_sites"] == 2
    by_file = rm.build(SITES, by="file", top=1)
    assert list(by_file["groups"]) == ["pkg/a.py"] and by_file["groups_truncated"] and by_file["n_groups"] == 3
    with pytest.raises(ValueError):
        rm.build(SITES, top=0)


def test_text_render() -> None:
    text = rm.render_text(rm.build(SITES, by="dir", top=2))
    assert "Risk matrix: 5 site(s)" in text and "risk \\ tag" in text and "== dir: pkg/sub (2 site(s))" in text
    assert "1 more location(s) not shown" in text


def test_svg_is_valid_and_accessible() -> None:
    svg = rm.render_svg(rm.build(SITES, by="file", top=2))
    root = ET.fromstring(svg)
    assert root.get("role") == "img" and root.get("aria-labelledby") == "rm-title rm-desc"
    assert root.find(f"{SVG}title").text == "Risk level by tag"
    assert "5 site(s)" in root.find(f"{SVG}desc").text
    cells = [g for g in root.iter(f"{SVG}g") if g.get("role") == "img"]
    assert len(cells) == 3 * 4 * 3  # risks x tags x (overall + 2 file panels)
    assert all(g.find(f"{SVG}title").text == g.get("aria-label") for g in cells)
    assert any("high risk, touches-auth: 1 site(s) (skipped 1)" == g.get("aria-label") for g in cells)


def test_shade_and_ink() -> None:
    assert rm.shade(0, 5, "#ffffff", "#000000") == "#f3f3f3"
    assert rm.shade(5, 5, "#ffffff", "#000000") == "#000000"
    assert rm.shade(1, 1, "#fff", "#102030") == "#102030"
    assert rm._ink("#000000") == "#ffffff" and rm._ink("#ffffff") == "#111111"
    with pytest.raises(ValueError):
        rm.shade(1, 2, "red", "#000")


def test_cli_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["risk-matrix", "--run", str(run)]) == 0
    assert json.loads(capsys.readouterr().out)["overall"]["n_sites"] == 5
    assert main(["risk-matrix", "--run", str(run), "--format", "text", "--status", "applied"]) == 0
    assert "status: applied" in capsys.readouterr().out
    out = tmp_path / "rm.svg"
    assert main(["risk-matrix", "--run", str(run), "--format", "svg", "--by", "dir", "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["groups"] == ["pkg", "pkg/sub", "."]
    ET.parse(out)


def test_cli_bad_input(tmp_path: Path) -> None:
    run = make_run(tmp_path, sites=[])
    assert main(["risk-matrix", "--run", str(run)]) == 2
    assert main(["risk-matrix", "--run", str(make_run(tmp_path / "b")), "--out", str(tmp_path / "b" / "run" / "sites.json")]) == 2


def test_svg_attributes_escape_quotes() -> None:
    # regression: xml.sax.saxutils.escape left '"' alone, so a path or tag broke out of aria-label
    evil = 'x" onload="alert(1)'
    sites = [{"id": "s1", "path": f"{evil}/a.py", "line": 1, "risk": "high", "status": "applied", "tags": [evil]}]
    svg = rm.render_svg(rm.build(sites, by="dir"))
    root = ET.fromstring(svg)
    assert not any("onload" in el.attrib for el in root.iter())
