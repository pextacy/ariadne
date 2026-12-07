"""Tests for the ``slides`` feature (ariadne/features/slides.py). Offline, tmp_path only."""
from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import slides
from ariadne.features._run_present_data import facts, load_view

from _support import make_run, T0

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"


class _Collect(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.srcs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        for k, v in attrs:
            if k in ("src", "href") and v:
                self.srcs.append(v)


def _deck(run: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> str:
    assert main(["slides", "--run", str(run), *extra]) == 0
    return capsys.readouterr().out


def test_deck_structure_and_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    html = _deck(make_run(tmp_path), capsys)
    assert html.startswith("<!DOCTYPE html>")
    p = _Collect()
    p.feed(html)
    assert p.tags.count("section") == 10
    assert p.srcs == []  # nothing loaded or linked
    assert "Content-Security-Policy" in html and "default-src 'none'" in html
    assert "http://" not in html and "https://" not in html


def test_keyboard_navigation_and_print_css(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    html = _deck(make_run(tmp_path), capsys)
    for key in ("ArrowRight", "ArrowLeft", "PageDown", "Home", "End", "hashchange"):
        assert key in html
    assert "@media print" in html and "break-after:page" in html


def test_content_slides(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    html = _deck(make_run(tmp_path), capsys)
    assert "Migrate a to b" in html and "Replace a with b." in html
    assert "<code>index</code>" in html and "<code>act</code>" in html  # stage timings
    assert "tests failed after batch" in html  # rollback reason
    assert "12 passed" in html
    assert "90.0%" in html and "80.0%" in html  # recall / precision
    assert "type follows value" in html
    assert "1/4" in html


def test_slide_sites_table(tmp_path: Path) -> None:
    f = facts(load_view(make_run(tmp_path)))
    html = slides.slide_sites(f)
    assert "<td>high</td>" in html and "<b>4</b>" in html
    assert "rolled_back" in html and "applied" in html


def test_title_is_escaped(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    html = _deck(make_run(tmp_path, title="<script>alert(1)</script> & co"), capsys)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; co" in html


def test_secrets_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, description=f"key {FAKE_KEY} here", extra_reason=f" token {FAKE_KEY}")
    html = _deck(run, capsys)
    assert FAKE_KEY not in html


def test_user_paths_anonymised(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    html = _deck(make_run(tmp_path, repo="/Users/alice/src/target"), capsys)
    assert "alice" not in html and "/Users/&lt;USER&gt;/src/target" in html
    html = _deck(make_run(tmp_path / "h", repo=str(Path.home() / "code" / "x")), capsys)
    assert "~/code/x" in html


def test_dry_run_deck(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    html = _deck(make_run(tmp_path, dry_run=True), capsys)
    assert "plan (dry run)" in html and "Dry run: batches were planned" in html
    assert "0/4" in html


def test_minimal_run_with_events_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = tmp_path / "bare"
    run.mkdir()
    (run / "events.jsonl").write_text(json.dumps({"ts": T0, "event": "pipeline.start", "spec": "x"}) + "\n")
    html = _deck(run, capsys)
    assert html.count('<section class="slide') == 10
    assert "No confirmed sites" in html and "No batches" in html and "No stage timings" in html


def test_out_writes_file_and_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "o" / "deck.html"
    assert main(["slides", "--run", str(make_run(tmp_path)), "--out", str(out)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["slides"] == 10 and info["written"] == str(out.resolve())
    assert out.read_text().startswith("<!DOCTYPE html>")


def test_out_refuses_run_artifact(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    before = (run / "plan.json").read_text()
    assert main(["slides", "--run", str(run), "--out", str(run / "plan.json")]) == 2
    assert (run / "plan.json").read_text() == before
    assert main(["slides", "--run", str(run), "--out", str(tmp_path)]) == 2


def test_title_option_and_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert "<title>My Talk</title>" in _deck(run, capsys, "--title", "My Talk")
    assert "<title>From Config</title>" in _deck(run, capsys, "--set", 'features.slides.title="From Config"')


def test_deterministic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert _deck(run, capsys) == _deck(run, capsys)


def test_bad_inputs(tmp_path: Path) -> None:
    assert main(["slides", "--run", str(tmp_path / "missing")]) == 2
    assert main(["slides", "--run", str(make_run(tmp_path)), "--top", "0"]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["slides", "--run", str(empty)]) == 2


def test_top_limits_risk_rows(tmp_path: Path) -> None:
    f = facts(load_view(make_run(tmp_path)), top=1)
    assert slides.slide_risks(f).count("<tr>") == 2  # header + one site


def test_pipeline_bars_scale(tmp_path: Path) -> None:
    f = facts(load_view(make_run(tmp_path)))
    html = slides.slide_pipeline(f)
    assert 'width:18.00em' in html  # the longest stage gets the full bar


def test_unfinished_run_still_renders(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    html = _deck(make_run(tmp_path, finished=False, summary=False), capsys)
    assert html.count('<section class="slide') == 10


def test_pipeline_bars_ignore_non_finite_stage_times(tmp_path: Path) -> None:
    f = facts(load_view(make_run(tmp_path)))
    f["stages"] = [{"stage": "index", "seconds": float("nan")}, {"stage": "plan", "seconds": float("inf")},
                   {"stage": "act", "seconds": 2.0}]
    html = slides.slide_pipeline(f)
    assert "nan" not in html and "inf" not in html and "width:18.00em" in html and "100.0%" in html
