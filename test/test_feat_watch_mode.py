"""Tests for ariadne.features.watch_mode (``ariadne watch``). Offline, tmp_path only."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import watch_mode as wm

ENTRIES = ["requests.get", "requests.Session"]
FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"
CLIENT = "import requests\n\n\ndef fetch(u):\n    return requests.get(u)\n"


def _repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "pkg").mkdir(parents=True)
    (r / "pkg" / "client.py").write_text(CLIENT)
    (r / "pkg" / "clean.py").write_text("x = 1\n")
    (r / "tests").mkdir()
    (r / "tests" / "test_client.py").write_text("import requests\n\ns = requests.Session()\n")
    return r


def _run(repo: Path, steps: list[Callable[[], None]], **kw) -> list[dict]:
    """Run the watch loop; before poll i, ``steps[i]`` edits the repo."""
    events: list[dict] = []
    it = iter(steps)

    def sleep(_s: float) -> None:
        next(it)()

    wm.run_watch(wm.Watcher(repo, ENTRIES, []), events.append, interval=0, max_iterations=len(steps),
                 max_items=50, sleep=sleep, **kw)
    return events


def _edit(path: Path, text: str) -> Callable[[], None]:
    return lambda: path.write_text(text)


def test_baseline_counts_and_categories(tmp_path: Path) -> None:
    events = _run(_repo(tmp_path), [])
    base, stopped = events
    assert base["event"] == "baseline" and base["files_scanned"] == 3 and base["files_with_refs"] == 2
    assert base["total"] == 4 and base["by_category"] == {"code": 2, "test": 2}
    assert stopped == {"event": "stopped", "iterations": 0, "total": 4, "net_new": 0, "net_resolved": 0}


def test_new_and_resolved_references_are_reported(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    client = repo / "pkg" / "client.py"
    events = _run(repo, [
        _edit(client, CLIENT + "\n\ndef sess():\n    return requests.Session()\n"),
        lambda: None,  # nothing changes: no event
        _edit(client, "import httpx\n\n\ndef fetch(u):\n    return httpx.get(u)\n"),
    ])
    kinds = [e["event"] for e in events]
    assert kinds == ["baseline", "change", "change", "stopped"]
    first, second = events[1], events[2]
    assert first["iteration"] == 1 and first["changed"] == ["pkg/client.py"] and first["n_resolved"] == 0
    assert [(r["symbol"], r["line"]) for r in first["new"]] == [("requests.Session", 9)]
    assert second["iteration"] == 3 and second["n_new"] == 0 and second["n_resolved"] == 3
    assert events[-1]["net_resolved"] == 2 and events[-1]["total"] == 2


def test_line_shifts_alone_are_not_changes(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    events = _run(repo, [_edit(repo / "pkg" / "client.py", "# header\n\n" + CLIENT)])
    assert [e["event"] for e in events] == ["baseline", "stopped"]


def test_added_and_removed_files(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    events = _run(repo, [_edit(repo / "pkg" / "new.py", "from requests import get\nget('x')\n"),
                         lambda: (repo / "tests" / "test_client.py").unlink()])
    add, rm = events[1], events[2]
    assert add["added"] == ["pkg/new.py"] and add["n_new"] >= 2
    assert rm["removed"] == ["tests/test_client.py"] and rm["n_resolved"] == 2


def test_parse_errors_keep_previous_references(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    client = repo / "pkg" / "client.py"
    events = _run(repo, [_edit(client, "def broken(:\n"), _edit(client, CLIENT)])
    broken = events[1]
    assert broken["event"] == "change" and broken["parse_errors"] == ["pkg/client.py"]
    assert broken["n_new"] == 0 and broken["n_resolved"] == 0 and broken["total"] == 4
    assert [e["event"] for e in events] == ["baseline", "change", "stopped"]  # fixed file: same refs, no event


def test_keyboard_interrupt_stops_cleanly(tmp_path: Path) -> None:
    events: list[dict] = []

    def sleep(_s: float) -> None:
        raise KeyboardInterrupt

    stopped = wm.run_watch(wm.Watcher(_repo(tmp_path), ENTRIES, []), events.append, interval=1,
                           max_iterations=None, max_items=10, sleep=sleep)
    assert stopped["event"] == "stopped" and stopped["iterations"] == 0  # interrupted before any poll
    with pytest.raises(ValueError, match="empty source_api"):
        wm.Watcher(tmp_path, [], [])


def test_state_file_diffs_between_invocations(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    state = tmp_path / "state" / "w.json"
    first = _run(repo, [], state=state)[0]
    assert "new" not in first and state.is_file()
    (repo / "pkg" / "clean.py").write_text(f"import requests\nTOKEN = '{FAKE_KEY}'; requests.get(TOKEN)\n")
    second = _run(repo, [], state=state)[0]
    assert second["event"] == "baseline" and second["n_new"] == 2 and second["n_resolved"] == 0
    assert FAKE_KEY not in json.dumps(second)
    state.write_text('{"version": 99}')
    with pytest.raises(ValueError, match="not a watch state file"):
        _run(repo, [], state=state)


def test_diff_counts_and_text_rendering() -> None:
    a: Counter = Counter({("p", "call", "s", "t"): 2, ("p", "import", "r", "i"): 1})
    b: Counter = Counter({("p", "call", "s", "t"): 3})
    new, resolved = wm.diff_counts(a, b)
    assert new == [("p", "call", "s", "t")] and resolved == [("p", "import", "r", "i")]
    ev = {"event": "change", "ts": 0, "total": 3, "by_category": {"code": 3}, "changed": ["p"], "added": [],
          "removed": [], "n_new": 1, "n_resolved": 0, "parse_errors": ["q.py"],
          "new": [{"path": "p", "line": 4, "kind": "call", "symbol": "s", "text": "t"}], "resolved": []}
    text = wm.render_text(ev)
    assert "1 file(s) changed: +1 new, -0 resolved, 3 left (code 3)" in text
    assert "  + p:4 call s: t" in text and "cannot parse q.py" in text


def test_cli_once_json_lines_run_resolution_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"id": "demo", "title": "t", "description": "d", "source_api": ENTRIES,
                                "target_api": ["httpx.get", "httpx.Client"]}))
    assert main(["watch", "--repo", str(repo), "--spec", str(spec), "--once"]) == 0
    lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines()]
    assert [e["event"] for e in lines] == ["baseline", "stopped"] and lines[0]["total"] == 4
    run = tmp_path / "run"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    (run / "plan.json").write_text(json.dumps({"spec": json.loads(spec.read_text()), "batches": []}))
    assert main(["watch", "--run", str(run), "--max-iterations", "1", "--interval", "0", "--format", "text"]) == 0
    captured = capsys.readouterr()
    assert "baseline: 4 reference(s) in 2 of 3 file(s)" in captured.out and "watching" in captured.err
    assert main(["watch", "--repo", str(repo), "--spec", str(spec), "--interval", "-1"]) == 2
    assert main(["watch", "--repo", str(repo)]) == 2  # no spec
    assert "no spec" in capsys.readouterr().err


def test_state_file_holds_no_raw_secrets(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text(f"import requests\n\nrequests.get('https://x', headers={{'k': '{FAKE_KEY}'}})\n")
    state = tmp_path / "state.json"
    _run(repo, [], state=state)
    assert FAKE_KEY not in state.read_text()
    assert _run(repo, [], state=state)[0]["n_new"] == 0  # stable keys across runs
