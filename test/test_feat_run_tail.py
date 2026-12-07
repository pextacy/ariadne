"""Tests for ariadne.features.run_tail (`ariadne tail`). Offline, tmp_path only."""
from __future__ import annotations

import io
import json
import re
import threading
import time
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_tail as rt

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"
T0 = 1_800_000_000.0


def _ev(dt: float, name: str, **fields) -> str:
    return json.dumps({"ts": T0 + dt, "event": name, **fields}) + "\n"


EVENTS = [
    _ev(0.0, "pipeline.start", spec="demo"),
    _ev(0.1, "pipeline.stage.start", stage="index"),
    _ev(0.5, "sie.encode", n=10, ms=4.2),
    _ev(1.0, "pipeline.stage", stage="index", seconds=0.9, ok=True),
    _ev(1.0, "pipeline.stage.start", stage="act"),
    _ev(2.0, "act.tests", passed=True, summary="3 passed in 0.1s"),
    _ev(3.0, "act.batch.kept", batch="b01"),
    _ev(4.0, "act.batch.rolled_back", batch="b02", reason=f"tests failed token={FAKE_KEY}"),
    _ev(5.0, "pipeline.stage", stage="act", seconds=4.0, ok=True),
]
DONE = _ev(6.0, "pipeline.done", total_s=6.0, ok=True)


def _write(tmp_path: Path, lines: list[str]) -> Path:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    (run / "events.jsonl").write_text("".join(lines))
    return run


def _name(line: str) -> str:
    """The event name of a formatted line (the token after the [stage] column)."""
    return line.split("]", 1)[1].split()[0]


def _tail(path: Path, **kw) -> tuple[list[str], rt.Tracker]:
    out = io.StringIO()
    filters = kw.pop("filters", rt.Filters())
    tracker = rt.tail(path, rt.Options(filters=filters, **kw), out)
    return out.getvalue().splitlines(), tracker


def test_plain_format_tracks_stage_and_offset(tmp_path: Path) -> None:
    run = _write(tmp_path, [*EVENTS, DONE])
    lines, tracker = _tail(run / "events.jsonl")
    assert len(lines) == 10 and tracker.done
    sie = next(ln for ln in lines if "sie.encode" in ln)
    assert sie.startswith("+    0.500s  [index]") and "n=10 ms=4.2" in sie
    assert "[act]" in next(ln for ln in lines if "act.batch.kept" in ln)
    assert "[-]" in lines[0] and "[-]" in lines[-1]
    assert "\x1b[" not in "".join(lines)


def test_secrets_redacted_in_text_and_raw(tmp_path: Path) -> None:
    run = _write(tmp_path, EVENTS)
    text, _ = _tail(run / "events.jsonl")
    raw, _ = _tail(run / "events.jsonl", raw=True)
    assert FAKE_KEY not in "\n".join(text + raw)
    assert all(json.loads(line)["event"] for line in raw)


def test_filters_stage_kind_grep_since(tmp_path: Path) -> None:
    path = _write(tmp_path, EVENTS) / "events.jsonl"
    by_stage, _ = _tail(path, filters=rt.Filters(stages=("index",)))
    assert [_name(ln) for ln in by_stage] == ["pipeline.stage.start", "sie.encode", "pipeline.stage"]
    by_kind, _ = _tail(path, filters=rt.Filters(kinds=("act.batch",)))
    assert [_name(ln) for ln in by_kind] == ["act.batch.kept", "act.batch.rolled_back"]
    assert _tail(path, filters=rt.Filters(kinds=("act.bat",)))[0] == []  # prefix must end at a dot
    by_grep, _ = _tail(path, filters=rt.Filters(grep=re.compile("B02", re.I)))
    assert len(by_grep) == 1 and "rolled_back" in by_grep[0]
    late, _ = _tail(path, filters=rt.Filters(since_s=3.0, kinds=("act",)))
    assert [_name(ln) for ln in late] == ["act.batch.kept", "act.batch.rolled_back"]


def test_last_n_and_malformed_lines(tmp_path: Path) -> None:
    path = _write(tmp_path, [EVENTS[0], "not json\n", "[1, 2]\n", "\n", *EVENTS[1:]]) / "events.jsonl"
    lines, tracker = _tail(path, last=2)
    assert len(lines) == 2 and "rolled_back" in lines[0] and tracker.bad_lines == 2
    assert _tail(path, last=0)[0] == []


def test_color_output(tmp_path: Path) -> None:
    path = _write(tmp_path, EVENTS) / "events.jsonl"
    lines, _ = _tail(path, color=True)
    rolled = next(ln for ln in lines if "rolled_back" in ln)
    assert "\x1b[31mact.batch.rolled_back" in rolled


def test_follower_handles_partial_lines_and_truncation(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(EVENTS[0] + EVENTS[1][:10])
    f = rt.Follower(path)
    assert len(f.read_new()) == 1
    with path.open("a") as fh:
        fh.write(EVENTS[1][10:])
    assert f.read_new() == [EVENTS[1].rstrip("\n")]
    path.write_text(EVENTS[2])  # replaced by a shorter file
    assert f.read_new() == [EVENTS[2].rstrip("\n")]


def test_follow_prints_new_events_until_done(tmp_path: Path) -> None:
    run = _write(tmp_path, EVENTS[:3])
    path = run / "events.jsonl"

    def writer() -> None:
        time.sleep(0.15)
        with path.open("a") as fh:
            fh.writelines(EVENTS[3:])
            fh.flush()
            time.sleep(0.1)
            fh.write(DONE)

    t = threading.Thread(target=writer)
    t.start()
    start = time.monotonic()
    lines, tracker = _tail(path, follow=True, interval=0.02, max_wait=5.0)
    t.join()
    assert tracker.done and time.monotonic() - start < 4.0
    assert len(lines) == 10 and "pipeline.done" in lines[-1]


def test_follow_max_wait_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "later" / "events.jsonl"
    start = time.monotonic()
    lines, tracker = _tail(path, follow=True, interval=0.02, max_wait=0.2)
    assert lines == [] and not tracker.done and 0.15 <= time.monotonic() - start < 2.0


def test_cli_tail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _write(tmp_path, [*EVENTS, "garbage\n", DONE])
    assert main(["tail", "--run", str(run), "--kind", "act.batch", "-n", "1"]) == 0
    captured = capsys.readouterr()
    assert captured.out.count("\n") == 1 and "act.batch.rolled_back" in captured.out
    assert "skipped 1 malformed" in captured.err
    assert main(["tail", "--run", str(run / "events.jsonl"), "--raw", "--stage", "act", "--follow",
                 "--max-wait", "1", "--interval", "0.05"]) == 0
    raw = capsys.readouterr().out.splitlines()
    assert [json.loads(r)["event"] for r in raw][-1] == "pipeline.stage"


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _write(tmp_path, EVENTS)
    assert main(["tail", "--run", str(tmp_path / "nope")]) == 2
    assert main(["tail", "--run", str(run), "--grep", "("]) == 2
    assert main(["tail", "--run", str(run), "-n", "-1"]) == 2
    assert main(["tail", "--run", str(run), "--max-wait", "3"]) == 2
    assert "--max-wait only applies" in capsys.readouterr().err
