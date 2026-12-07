"""Tests for the ``run-heatmap`` feature (ariadne/features/run_heatmap.py)."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_heatmap as hm

BATCHES = [
    {"id": "b01", "status": "kept", "risk": "low", "edits": [
        {"path": "pkg/api.py", "old_text": "import requests", "new_text": "import httpx"},
        {"path": "setup.py", "old_text": "a\n", "new_text": "a\nb\n"}]},
    {"id": "b02", "status": "rolled_back", "risk": "high", "edits": [
        {"path": "pkg/api.py", "old_text": "x\ny\nz", "new_text": "X\nY\nz"},
        {"path": "pkg/api.py", "old_text": "q", "new_text": "Q"}]},
    {"id": "b03", "status": "skipped", "risk": "medium", "edits": []},
    {"id": "b04", "status": "pending", "risk": "low", "edits": [
        {"path": "pkg/<b>&.py", "old_text": "", "new_text": "new\n"}]},
]


def make_run(root: Path, batches: list | None = None, name: str = "plan.json") -> Path:
    run = root / "run"
    run.mkdir(parents=True)
    (run / name).write_text(json.dumps({"batches": BATCHES if batches is None else batches}))
    return run


def test_changed_lines() -> None:
    assert hm.changed_lines("a\nb\nc", "a\nB\nc\nd") == (1, 2)
    assert hm.changed_lines("", "x\ny") == (0, 2)
    assert hm.changed_lines("same", "same") == (0, 0)


def test_build_matrix_lines() -> None:
    m = hm.build(BATCHES)
    assert [c["batch"] for c in m["batches"]] == ["b01", "b02", "b04"]  # b03 has no edits
    api = next(r for r in m["files"] if r["path"] == "pkg/api.py")
    assert api["cells"]["b01"]["value"] == 2 and api["cells"]["b02"]["value"] == 6
    assert (api["kept"], api["rolled_back"], api["total"]) == (2, 6, 8)
    assert m["files"][0]["path"] == "pkg/api.py"  # sorted by total


def test_build_matrix_edits_metric() -> None:
    m = hm.build(BATCHES, metric="edits")
    api = next(r for r in m["files"] if r["path"] == "pkg/api.py")
    assert api["cells"]["b02"]["value"] == 2 and api["total"] == 3
    assert m["totals"] == {"kept": 2, "rolled_back": 2, "other": 1, "total": 5}


def test_all_batches_keeps_empty_columns() -> None:
    assert "b03" in [c["batch"] for c in hm.build(BATCHES, all_batches=True)["batches"]]


def test_sort_and_top() -> None:
    m = hm.build(BATCHES, sort="name", top=2)
    assert [r["path"] for r in m["files"]] == ["pkg/<b>&.py", "pkg/api.py"] and m["n_files"] == 3
    m = hm.build(BATCHES, sort="kept")
    assert m["files"][0]["path"] == "pkg/api.py" and m["files"][1]["path"] == "setup.py"


def test_column_totals() -> None:
    cols = {c["batch"]: c for c in hm.build(BATCHES)["batches"]}
    assert cols["b02"]["lines"] == 6 and cols["b02"]["files"] == 1 and cols["b01"]["files"] == 2


def test_paths_redacted() -> None:
    secret = "sk-ant-" + "z9" * 30
    m = hm.build([{"id": "b1", "status": "kept", "edits": [{"path": f"cfg/{secret}.txt", "new_text": "x"}]}])
    assert secret not in m["files"][0]["path"]


def test_render_text_grid() -> None:
    out = hm.render_text(hm.build(BATCHES, top=2))
    assert "2K" in out and "6R" in out and "more file(s) not shown" in out
    assert hm.render_text(hm.build([])).startswith("no edits")


def test_render_svg_accessible_and_escaped() -> None:
    svg = hm.render_svg(hm.build(BATCHES), run_name="r<1>")
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    assert root.get("role") == "img" and root.find(f"{ns}title").text == "Edit heatmap of run r<1>"
    tips = [t.text for t in root.iter(f"{ns}title")]
    assert any("pkg/api.py / b02 (rolled_back): 2 edit(s), 6 changed line(s)" in (t or "") for t in tips)
    assert "pkg/&lt;b&gt;&amp;.py" in svg and 'fill="url(#hatch)"' in svg
    assert "prefers-color-scheme: dark" in svg


def test_svg_empty_matrix_is_valid() -> None:
    ET.fromstring(hm.render_svg(hm.build([]), run_name="x"))


def test_step_scale() -> None:
    assert hm._step(0, 10) == 0 and hm._step(10, 10) == len(hm._RAMP) - 1 and hm._step(1, 1000) >= 1
    assert hm._step(5, 0) == 0


def test_report_json_fallback(tmp_path: Path) -> None:
    run = make_run(tmp_path, name="report.json")
    assert len(hm.load_batches(run)) == 4


def test_load_errors(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    with pytest.raises(ValueError, match="no plan.json"):
        hm.load_batches(run)
    (run / "plan.json").write_text("{bad")
    with pytest.raises(ValueError, match="not valid JSON"):
        hm.load_batches(run)


def test_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run-heatmap", "--run", str(make_run(tmp_path))]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["run"] == "run" and doc["metric"] == "lines" and doc["n_files"] == 3


def test_cli_text_metric_top(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run-heatmap", "--run", str(make_run(tmp_path)), "--format", "text", "--metric", "edits",
                 "--top", "1"]) == 0
    out = capsys.readouterr().out
    assert "metric: edits" in out and "pkg/api.py" in out and "setup.py" not in out


def test_cli_svg_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out" / "h.svg"
    assert main(["run-heatmap", "--run", str(make_run(tmp_path)), "--format", "svg", "--out", str(out)]) == 0
    ET.fromstring(out.read_text())
    assert json.loads(capsys.readouterr().out)["n_batches"] == 3


def test_cli_out_refuses_run_dir(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    assert main(["run-heatmap", "--run", str(run), "--out", str(run / "heat.svg")]) == 2
    assert main(["run-heatmap", "--run", str(run), "--out", str(tmp_path / "plan.json")]) == 2
    assert not (run / "heat.svg").exists()


def test_cli_out_refuses_existing_file(tmp_path: Path) -> None:
    # regression: --out is documented as a new file but silently overwrote existing ones
    run = make_run(tmp_path)
    existing = tmp_path / "keep.txt"
    existing.write_text("mine")
    assert main(["run-heatmap", "--run", str(run), "--out", str(existing)]) == 2
    assert existing.read_text() == "mine"


def test_cli_config_default_metric(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run-heatmap", "--run", str(make_run(tmp_path)), "--set", "features.run_heatmap.metric=edits"]) == 0
    assert json.loads(capsys.readouterr().out)["metric"] == "edits"


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["run-heatmap", "--run", str(tmp_path / "nope")]) == 2
    assert main(["run-heatmap", "--run", str(make_run(tmp_path)), "--top", "-1"]) == 2
    assert main(["run-heatmap", "--run", str(tmp_path / "run"), "--set", "features.run_heatmap.metric=bogus"]) == 2
