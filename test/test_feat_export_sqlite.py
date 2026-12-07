"""Tests for the ``export-sqlite`` feature (ariadne/features/export_sqlite.py)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import export_sqlite as ex
from ariadne.features._run_digest_data import load_view

SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_run(root: Path, name: str = "run1", *, n_sites: int = 3, events: bool = True) -> Path:
    run = root / name
    run.mkdir(parents=True)
    sites = [{"id": f"pkg/m.py::f::1#{i}", "path": "pkg/m.py", "line": i, "risk": ("low", "high")[i % 2],
              "risk_score": 0.1 * i, "tags": ["touches-auth"] if i % 2 else [], "status": "skipped",
              "skip_reason": "no rule", "snippet": f"requests.get({i})", "facts": {"usage_kind": "call"}}
             for i in range(1, n_sites + 1)]
    sites[0]["status"] = "applied"
    sites[-1]["snippet"] = f"token = '{SECRET}'"
    plan = {"spec": {"id": "a-to-b", "title": "A to B"}, "planner": "offline-rules", "batches": [
        {"id": "b01", "risk": "low", "site_ids": [sites[0]["id"]], "status": "kept",
         "edits": [{"path": "pkg/m.py", "start_line": 1, "end_line": 1, "old_text": "requests.get(1)",
                    "new_text": "httpx.get(1)", "rationale": "rule"},
                   {"path": "pkg/m.py", "start_line": 2, "end_line": 2, "old_text": "a", "new_text": "b"}],
         "test_result": {"passed": True, "gate": "green", "summary": "5 passed", "duration_s": 1.5}},
        {"id": "b02", "risk": "high", "site_ids": [s["id"] for s in sites[1:]], "status": "skipped", "edits": [],
         "test_result": {}, "notes": "no edits"}]}
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"spec": "a-to-b", "dry_run": False, "sie_mode": "offline",
                                                  "repo": "/tmp/repo", "branch": "ariadne/x", "total_s": 9.5,
                                                  "eval": {"sites": {"recall": 0.9}}}))
    if events:
        ev = [{"ts": 100.0, "event": "pipeline.start", "repo": "/tmp/repo", "dry_run": False},
              {"ts": 101.0, "event": "guard.decision", "kind": "command", "allowed": True, "policy": "offline",
               "reasons": ["allow-list"], "model_score": 0.0, "subject": "git status"},
              {"ts": 102.0, "event": "guard.decision", "kind": "message", "allowed": False, "policy": "offline",
               "reasons": ["secret"], "subject": f"text {SECRET}"},
              {"ts": 103.0, "event": "pipeline.done", "ok": True}]
        (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev) + "\nnot json\n")
    return run


def _q(db: Path, sql: str, *args):
    con = sqlite3.connect(db)
    try:
        return con.execute(sql, args).fetchall()
    finally:
        con.close()


def test_run_rows_shape(tmp_path: Path) -> None:
    rows = ex.run_rows(load_view(make_run(tmp_path)), 20000)
    assert {t: len(v) for t, v in rows.items()} == {"runs": 1, "sites": 3, "batches": 2, "edits": 2, "events": 4,
                                                    "guard_decisions": 2}
    run = rows["runs"][0]
    assert run[0] == "run1" and run[2] == "a-to-b" and run[6] == 0 and run[10] == 100.0 and run[14] == 0.9
    assert [r[9] for r in rows["sites"]] == ["b01", "b02", "b02"]


def test_export_creates_schema_and_rows(tmp_path: Path) -> None:
    db = tmp_path / "out" / "a.db"
    db.parent.mkdir()
    res = ex.export([make_run(tmp_path)], db)
    assert res["totals"] == {"runs": 1, "sites": 3, "batches": 2, "edits": 2, "events": 4, "guard_decisions": 2}
    assert res["foreign_key_violations"] == 0 and not res["errors"]
    assert _q(db, "PRAGMA user_version")[0][0] == ex.SCHEMA_VERSION
    names = {r[0] for r in _q(db, "SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"ix_sites_status", "ix_events_event", "ix_guard_allowed"} <= names
    fks = _q(db, "PRAGMA foreign_key_list(edits)")
    assert {r[2] for r in fks} == {"batches"}


def test_values_and_json_columns(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    ex.export([make_run(tmp_path)], db)
    assert _q(db, "SELECT tests_passed, gate, duration_s FROM batches WHERE batch_id='b01'") == [(1, "green", 1.5)]
    assert _q(db, "SELECT count(*) FROM sites, json_each(sites.tags) WHERE json_each.value='touches-auth'")[0][0] == 2
    assert _q(db, "SELECT allowed FROM guard_decisions ORDER BY seq") == [(1,), (0,)]
    data = json.loads(_q(db, "SELECT data FROM events WHERE event='pipeline.done'")[0][0])
    assert data["ok"] is True


def test_secrets_redacted(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    ex.export([make_run(tmp_path)], db)
    dump = "\n".join(sqlite3.connect(db).iterdump())
    assert SECRET not in dump and "[REDACTED]" in dump


def test_reexport_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    run = make_run(tmp_path)
    first = ex.export([run], db)["totals"]
    assert ex.export([run], db)["totals"] == first
    sites = json.loads((run / "sites.json").read_text())[:1]
    (run / "sites.json").write_text(json.dumps(sites))
    assert ex.export([run], db)["totals"]["sites"] == 1  # replaced, not appended


def test_multiple_runs_and_cascade(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    ex.export([make_run(tmp_path, "r1"), make_run(tmp_path, "r2", n_sites=5)], db)
    assert _q(db, "SELECT run_id, n_sites FROM runs ORDER BY run_id") == [("r1", 3), ("r2", 5)]
    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys = ON")
    with con:
        con.execute("DELETE FROM runs WHERE run_id='r1'")
    assert con.execute("SELECT DISTINCT run_id FROM edits").fetchall() == [("r2",)]
    con.close()


def test_unreadable_run_reported(tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "plan.json").write_text("{nope")
    res = ex.export([bad, make_run(tmp_path)], tmp_path / "a.db")
    assert len(res["errors"]) == 1 and res["totals"]["runs"] == 1


def test_run_without_events_or_sites(tmp_path: Path) -> None:
    run = make_run(tmp_path, events=False)
    (run / "sites.json").unlink()
    rows = ex.run_rows(load_view(run), 0)
    assert rows["sites"] == [] and rows["events"] == [] and rows["runs"][0][10] is None


def test_query_read_only(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    ex.export([make_run(tmp_path)], db)
    res = ex.query(db, "SELECT risk, count(*) AS n FROM sites GROUP BY risk ORDER BY risk", 10)
    assert res["columns"] == ["risk", "n"] and res["rows"] == [{"risk": "high", "n": 2}, {"risk": "low", "n": 1}]
    assert ex.query(db, "SELECT * FROM events", 2)["truncated"] is True
    with pytest.raises(ValueError, match="readonly"):
        ex.query(db, "DELETE FROM runs", 10)
    with pytest.raises(ValueError):
        ex.query(db, "SELEC nonsense", 10)
    with pytest.raises(ValueError):
        ex.query(tmp_path / "missing.db", "SELECT 1", 10)
    assert _q(db, "SELECT count(*) FROM runs")[0][0] == 1


def test_check_db_path(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    run = make_run(runs)
    with pytest.raises(ValueError, match="inside"):
        ex.check_db_path(run / "x.db", [run])
    with pytest.raises(ValueError, match="inside"):
        ex.check_db_path(runs / "x.db", [runs])
    with pytest.raises(ValueError, match="directory"):
        ex.check_db_path(tmp_path, [runs])
    other = tmp_path / "notes.txt"
    other.write_text("hello")
    with pytest.raises(ValueError, match="not a SQLite"):
        ex.check_db_path(other, [runs])
    assert ex.check_db_path(tmp_path / "ok.db", [runs]) == (tmp_path / "ok.db").resolve()


def test_discover_runs_skips_hidden(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    make_run(root, "r1")
    (root / ".index").mkdir()
    (root / ".index" / "plan.json").write_text("{}")
    (root / "empty").mkdir()
    assert [p.name for p in ex.discover_runs(root)] == ["r1"]


def test_cli_export_all_and_query(tmp_path: Path, capsys) -> None:
    root = tmp_path / "runs"
    make_run(root, "r1")
    make_run(root, "r2")
    db = tmp_path / "db" / "x.db"
    assert main(["export-sqlite", "--out", str(db), "--runs-dir", str(root)]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["n_runs_in_db"] == 2 and [e["run"] for e in res["exported"]] == ["r1", "r2"]
    assert main(["export-sqlite", "--out", str(db), "--query", "SELECT run_id FROM runs ORDER BY 1",
                 "--limit", "1"]) == 0
    q = json.loads(capsys.readouterr().out)
    assert q["rows"] == [{"run_id": "r1"}] and q["truncated"] is True


def test_cli_explicit_runs_and_partial_failure(tmp_path: Path, capsys) -> None:
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "sites.json").write_text("{}")  # must be a list
    db = tmp_path / "x.db"
    assert main(["export-sqlite", "--out", str(db), "--runs", str(make_run(tmp_path)), str(bad)]) == 1
    assert json.loads(capsys.readouterr().out)["errors"][0]["run"].endswith("bad")


def test_cli_bad_input(tmp_path: Path, capsys) -> None:
    root = tmp_path / "runs"
    run = make_run(root)
    assert main(["export-sqlite", "--out", str(run / "x.db"), "--runs", str(run)]) == 2
    assert main(["export-sqlite", "--out", str(root / "x.db"), "--runs-dir", str(root)]) == 2
    assert main(["export-sqlite", "--out", str(tmp_path / "x.db"), "--runs", str(tmp_path / "nope")]) == 2
    assert main(["export-sqlite", "--out", str(tmp_path / "x.db"), "--runs-dir", str(tmp_path / "empty")]) == 2
    assert main(["export-sqlite", "--out", str(tmp_path / "x.db"), "--query", "SELECT 1", "--runs", str(run)]) == 2
    assert main(["export-sqlite", "--out", str(tmp_path / "missing.db"), "--query", "SELECT 1"]) == 2
    capsys.readouterr()
    assert sorted(p.name for p in run.iterdir()) == ["events.jsonl", "plan.json", "sites.json", "summary.json"]


def test_non_finite_and_huge_numbers_become_null(tmp_path: Path) -> None:
    # int(Infinity) raised OverflowError and a >64-bit line number overflowed the sqlite binding.
    run = make_run(tmp_path)
    sites = json.loads((run / "sites.json").read_text())
    sites[0]["line"], sites[0]["risk_score"] = 10 ** 30, float("nan")
    sites[1]["line"] = float("inf")
    (run / "sites.json").write_text(json.dumps(sites))
    db = tmp_path / "a.db"
    res = ex.export([run], db)
    assert not res["errors"] and res["totals"]["sites"] == 3
    assert _q(db, "SELECT line, risk_score FROM sites ORDER BY site_id LIMIT 2") == [(None, None), (None, 0.2)]
