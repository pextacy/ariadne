"""Tests for the ``card`` feature (ariadne/features/run_card.py). Offline, tmp_path only."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_card as rc
from ariadne.features._run_present_data import facts, load_view

from _support import make_run

SVG = "{http://www.w3.org/2000/svg}"
FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"


def _svg(run: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> str:
    assert main(["card", "--run", str(run), *extra]) == 0
    return capsys.readouterr().out


def _texts(root: ET.Element) -> list[str]:
    return [t.text or "" for t in root.iter(f"{SVG}text")]


def test_svg_is_accessible_xml(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = ET.fromstring(_svg(make_run(tmp_path), capsys))
    assert root.tag == f"{SVG}svg" and root.get("role") == "img"
    ids = root.get("aria-labelledby", "").split()
    assert ids == ["card-title", "card-desc"]
    title = root.find(f"{SVG}title")
    desc = root.find(f"{SVG}desc")
    assert title is not None and title.get("id") == "card-title" and "Migrate a to b" in (title.text or "")
    assert desc is not None and desc.get("id") == "card-desc"
    assert "1 of 4 sites migrated" in (desc.text or "") and "site recall 90.0%" in (desc.text or "")


def test_default_size_and_viewbox(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = ET.fromstring(_svg(make_run(tmp_path), capsys))
    assert (root.get("width"), root.get("height"), root.get("viewBox")) == ("1200", "630", "0 0 1200 630")
    root = ET.fromstring(_svg(make_run(tmp_path / "b"), capsys, "--width", "600", "--height", "315"))
    assert (root.get("width"), root.get("height"), root.get("viewBox")) == ("600", "315", "0 0 1200 630")


def test_tiles(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    texts = _texts(ET.fromstring(_svg(make_run(tmp_path), capsys)))
    for expected in ("1/4", "12 passed", "90.0%", "4.10 s", "sites migrated", "tests", "site recall", "run time"):
        assert expected in texts, expected


def test_tests_tile_colour_ok(tmp_path: Path) -> None:
    f = facts(load_view(make_run(tmp_path)))
    tiles = rc.card_values(f)["tiles"]
    assert tiles[1] == ("tests", "12 passed", "ok")


def test_tests_tile_failing(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    plan = json.loads((run / "plan.json").read_text())
    plan["batches"][0]["test_result"] = {"passed": False, "summary": "2 failed, 10 passed"}
    (run / "plan.json").write_text(json.dumps(plan))
    f = facts(load_view(run))
    assert rc.card_values(f)["tiles"][1] == ("tests", "2 failed", "bad")
    svg = rc.render_card(f)
    assert rc.THEMES["dark"]["bad"] in svg


def test_dry_run_and_unknown_recall(tmp_path: Path) -> None:
    f = facts(load_view(make_run(tmp_path, dry_run=True, recall=None)))
    v = rc.card_values(f)
    assert v["tiles"][1] == ("tests", "plan only", "muted")
    assert v["tiles"][2][1] == "n/a"
    assert "PLAN (DRY RUN)" in rc.render_card(f)


def test_full_recall_formatting(tmp_path: Path) -> None:
    f = facts(load_view(make_run(tmp_path, recall=1.0)))
    assert rc.card_values(f)["tiles"][2] == ("site recall", "100%", "ok")


def test_themes_differ(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    dark = _svg(run, capsys)
    light = _svg(run, capsys, "--theme", "light")
    assert rc.THEMES["dark"]["bg"] in dark and rc.THEMES["light"]["bg"] in light and dark != light


def test_bad_theme_and_size(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    with pytest.raises(SystemExit):
        main(["card", "--run", str(run), "--theme", "neon"])
    assert main(["card", "--run", str(run), "--width", "10"]) == 2
    with pytest.raises(ValueError):
        rc.render_card(facts(load_view(run)), theme="neon")


def test_escaping(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    title = 'A <b>&</b> "quoted" migration'
    svg = _svg(make_run(tmp_path, title=title), capsys)
    root = ET.fromstring(svg)  # still well-formed
    assert "<b>" not in svg
    assert title in (root.find(f"{SVG}title").text or "")
    assert any(title in t for t in _texts(root))


def test_secrets_and_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    svg = _svg(make_run(tmp_path, title=f"t {FAKE_KEY}", repo="/Users/bob/x"), capsys)
    assert FAKE_KEY not in svg and "bob" not in svg
    assert "/Users/&lt;USER&gt;/x" in svg


def test_long_title_is_shortened(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    title = "Migrate " + "very " * 25 + "long"
    root = ET.fromstring(_svg(make_run(tmp_path, title=title), capsys))
    shown = [t for t in _texts(root) if t.startswith("Migrate very")]
    assert shown and shown[0].endswith("…") and len(shown[0]) < len(title)
    assert title in (root.find(f"{SVG}desc").text or "")  # full text stays accessible


def test_fit_helpers() -> None:
    assert rc.fit_text("short", 20, 1000) == "short"
    cut = rc.fit_text("x" * 200, 20, 200)
    assert cut.endswith("…") and rc.text_px(cut, 20) <= 200
    assert rc.fit_size("abc", 52, 1000) == 52
    assert 26 <= rc.fit_size("200 passed and more", 52, 200, bold=True) < 52
    assert rc.fit_size("x" * 500, 52, 100) == 26


def test_out_writes_and_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "c" / "card.svg"
    assert main(["card", "--run", str(make_run(tmp_path)), "--out", str(out), "--theme", "light"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["theme"] == "light" and info["written"] == str(out.resolve())
    ET.fromstring(out.read_text())
    assert main(["card", "--run", str(tmp_path / "run-a"), "--out", str(tmp_path / "run-a" / "eval.json")]) == 2


def test_theme_from_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    svg = _svg(make_run(tmp_path), capsys, "--set", 'features.card.theme="light"')
    assert rc.THEMES["light"]["bg"] in svg


def test_deterministic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert _svg(run, capsys) == _svg(run, capsys)


def test_missing_run(tmp_path: Path) -> None:
    assert main(["card", "--run", str(tmp_path / "none")]) == 2


def test_non_finite_recall_is_muted(tmp_path: Path) -> None:
    f = facts(load_view(make_run(tmp_path, recall=float("inf"))))
    assert rc.card_values(f)["tiles"][2] == ("site recall", "n/a", "muted")


def test_run_name_in_footer_is_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    svg = _svg(make_run(tmp_path, name=f"run-{FAKE_KEY}"), capsys)
    assert FAKE_KEY not in svg
