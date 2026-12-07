"""Export runs into a SQLite database (stdlib ``sqlite3``) for ad-hoc SQL across migrations.

Usage::

    ariadne export-sqlite --out /tmp/ariadne.db                         # every run under runs/
    ariadne export-sqlite --out /tmp/ariadne.db --runs runs/offline-migrate-final runs/verify-offline
    ariadne export-sqlite --out DB --runs-dir path/to/runs              # another run root
    ariadne export-sqlite --out DB --query "SELECT risk, count(*) AS n FROM sites GROUP BY risk"
    ariadne export-sqlite --out DB --query "SELECT * FROM batches" --limit 5

Tables (``PRAGMA foreign_keys`` on; every child row cascades from its run)::

    runs(run_id PK, path, spec, title, planner, sie_mode, dry_run, repo, branch, generated_at,
         started_at, total_s, n_sites, n_batches, sites_recall, retrieval_recall, exported_at)
    sites(run_id, site_id, path, line, risk, risk_score, status, tags, skip_reason, batch_id,
          usage_kind, snippet)                         PK (run_id, site_id)
    batches(run_id, batch_id, seq, risk, status, n_sites, n_edits, tests_passed, gate,
            test_summary, duration_s, notes)           PK (run_id, batch_id)
    edits(run_id, batch_id, seq, path, start_line, end_line, old_text, new_text, rationale)
                                                       PK (run_id, batch_id, seq) -> batches
    events(run_id, seq, ts, event, data)               PK (run_id, seq); data = the JSON record
    guard_decisions(run_id, seq, ts, kind, allowed, policy, reasons, model_score, subject)

Indexes cover the usual filters (status, risk, path, event name, allowed). List columns
(``tags``, ``reasons``) hold JSON arrays, usable with SQLite's ``json_each``.

Re-exporting a run is idempotent: its old rows are deleted (cascade) and re-inserted in one
transaction, so the database never holds two copies of a run. All text from the run passes
through ``guard.policy.redact``. ``--out`` is required and may not lie inside a run directory or
the run root; an existing file that is not a SQLite database is refused. Prints row counts.

``--query`` opens the database read-only (``file:...?mode=ro`` URI) and prints the rows as JSON;
writes are impossible in this mode. Exit codes: 0 ok, 1 some runs could not be read, 2 bad input.
Config (``features.export-sqlite``, optional): ``max_text`` (cut long text cells, default 20000),
``query_limit`` (default 1000).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from ariadne.features._shared import as_dict as _dict, finite_number as _num

FEATURE = {
    "name": "export-sqlite",
    "summary": "export runs into a SQLite db (runs, sites, batches, edits, events, guard_decisions) with FKs, "
               "indexes and idempotent upsert; --query runs read-only SQL as JSON",
    "commands": ["export-sqlite"],
}

DEFAULTS: dict[str, Any] = {"max_text": 20000, "query_limit": 1000}
TABLES: tuple[str, ...] = ("runs", "sites", "batches", "edits", "events", "guard_decisions")
SCHEMA_VERSION = 1
_SQLITE_MAGIC = b"SQLite format 3\x00"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, path TEXT NOT NULL, spec TEXT, title TEXT, planner TEXT, sie_mode TEXT,
    dry_run INTEGER, repo TEXT, branch TEXT, generated_at TEXT, started_at REAL, total_s REAL,
    n_sites INTEGER NOT NULL DEFAULT 0, n_batches INTEGER NOT NULL DEFAULT 0, sites_recall REAL,
    retrieval_recall REAL, exported_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sites (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE, site_id TEXT NOT NULL, path TEXT,
    line INTEGER, risk TEXT, risk_score REAL, status TEXT, tags TEXT NOT NULL DEFAULT '[]', skip_reason TEXT,
    batch_id TEXT, usage_kind TEXT, snippet TEXT, PRIMARY KEY (run_id, site_id)
);
CREATE TABLE IF NOT EXISTS batches (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE, batch_id TEXT NOT NULL, seq INTEGER NOT NULL,
    risk TEXT, status TEXT, n_sites INTEGER, n_edits INTEGER, tests_passed INTEGER, gate TEXT, test_summary TEXT,
    duration_s REAL, notes TEXT, PRIMARY KEY (run_id, batch_id)
);
CREATE TABLE IF NOT EXISTS edits (
    run_id TEXT NOT NULL, batch_id TEXT NOT NULL, seq INTEGER NOT NULL, path TEXT, start_line INTEGER,
    end_line INTEGER, old_text TEXT, new_text TEXT, rationale TEXT, PRIMARY KEY (run_id, batch_id, seq),
    FOREIGN KEY (run_id, batch_id) REFERENCES batches(run_id, batch_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE, seq INTEGER NOT NULL, ts REAL,
    event TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS guard_decisions (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE, seq INTEGER NOT NULL, ts REAL, kind TEXT,
    allowed INTEGER, policy TEXT, reasons TEXT NOT NULL DEFAULT '[]', model_score REAL, subject TEXT,
    PRIMARY KEY (run_id, seq)
);
CREATE INDEX IF NOT EXISTS ix_sites_status ON sites(run_id, status);
CREATE INDEX IF NOT EXISTS ix_sites_risk ON sites(risk);
CREATE INDEX IF NOT EXISTS ix_sites_path ON sites(path);
CREATE INDEX IF NOT EXISTS ix_sites_batch ON sites(run_id, batch_id);
CREATE INDEX IF NOT EXISTS ix_batches_status ON batches(status);
CREATE INDEX IF NOT EXISTS ix_edits_path ON edits(path);
CREATE INDEX IF NOT EXISTS ix_events_event ON events(run_id, event);
CREATE INDEX IF NOT EXISTS ix_guard_allowed ON guard_decisions(allowed, kind);
CREATE INDEX IF NOT EXISTS ix_runs_spec ON runs(spec);
"""


def _text(value: Any, limit: int) -> str | None:
    from ariadne.guard.policy import redact

    if value is None:
        return None
    s = redact(value if isinstance(value, str) else json.dumps(value, default=str))
    return s if not limit or len(s) <= limit else s[:limit] + "...[truncated]"


def _int(value: Any) -> int | None:
    """An integer that fits SQLite's 64-bit INTEGER, else None."""
    f = _num(value)
    if f is None:
        return None
    n = int(value) if isinstance(value, int) else int(f)
    return n if -(2 ** 63) <= n < 2 ** 63 else None


def _bool(value: Any) -> int | None:
    return int(value) if isinstance(value, bool) else None


def run_rows(view: Any, limit: int) -> dict[str, list[tuple[Any, ...]]]:
    """Every table's rows for one loaded run (``_run_digest_data.RunView``)."""
    from ariadne.features._run_digest_data import is_dry_run, recall

    rid = view.name
    t = lambda v: _text(v, limit)  # noqa: E731
    batches = view.batches or [b for b in view.report.get("batches") or [] if isinstance(b, dict)]
    site_batch = {str(s): str(b.get("id")) for b in batches for s in b.get("site_ids") or []}
    sites = view.sites or [s for s in view.report.get("sites") or [] if isinstance(s, dict)]
    start = next((e for e in view.events if e["event"] == "pipeline.start"), {})
    spec = view.spec or _dict(view.report.get("spec"))
    out: dict[str, list[tuple[Any, ...]]] = {k: [] for k in TABLES}
    out["runs"].append((
        rid, t(str(view.path)), t(spec.get("id")), t(spec.get("title")),
        t(view.summary.get("planner") or view.plan.get("planner")), t(view.summary.get("sie_mode")),
        _bool(is_dry_run(view)), t(view.summary.get("repo") or start.get("repo")), t(view.summary.get("branch")),
        t(view.report.get("generated_at")), _num(start.get("ts")), _num(view.summary.get("total_s")),
        len(sites), len(batches), recall(view, "sites"), recall(view, "retrieval"),
        time.strftime("%Y-%m-%dT%H:%M:%S%z")))
    seen_sites: set[str] = set()
    for s in sites:
        sid = str(s.get("id") or f"{s.get('path')}#{s.get('line')}")
        if sid in seen_sites:
            continue
        seen_sites.add(sid)
        facts = _dict(s.get("facts"))
        out["sites"].append((rid, t(sid), t(s.get("path")), _int(s.get("line")), t(s.get("risk")),
                             _num(s.get("risk_score")), t(s.get("status")),
                             t(json.dumps([str(x) for x in s.get("tags") or []])), t(s.get("skip_reason")),
                             site_batch.get(sid), t(facts.get("usage_kind")), t(s.get("snippet"))))
    seen_batches: set[str] = set()
    for i, b in enumerate(batches):
        bid = str(b.get("id") or f"b{i + 1:02d}")
        if bid in seen_batches:
            continue
        seen_batches.add(bid)
        tr = _dict(b.get("test_result"))
        edits = [e for e in b.get("edits") or [] if isinstance(e, dict)]
        out["batches"].append((rid, bid, i, t(b.get("risk")), t(b.get("status")), len(b.get("site_ids") or []),
                               len(edits), _bool(tr.get("passed")), t(tr.get("gate")), t(tr.get("summary")),
                               _num(tr.get("duration_s")), t(b.get("notes"))))
        out["edits"] += [(rid, bid, j, t(e.get("path")), _int(e.get("start_line")), _int(e.get("end_line")),
                          t(e.get("old_text")), t(e.get("new_text")), t(e.get("rationale")))
                         for j, e in enumerate(edits)]
    for seq, e in enumerate(view.events):
        out["events"].append((rid, seq, _num(e.get("ts")), str(e["event"]), t(json.dumps(e, default=str)) or "{}"))
        if e["event"] == "guard.decision":
            out["guard_decisions"].append((rid, seq, _num(e.get("ts")), t(e.get("kind")), _bool(e.get("allowed")),
                                           t(e.get("policy")), t(json.dumps([str(r) for r in e.get("reasons") or []])),
                                           _num(e.get("model_score")), t(e.get("subject"))))
    return out


def check_db_path(out: Path, forbidden: list[Path]) -> Path:
    """Resolved ``out``; ValueError inside a run dir / run root, on a directory or a non-SQLite file."""
    out = Path(out).expanduser().resolve()
    for root in forbidden:
        root = Path(root).expanduser().resolve()
        if out == root or out.is_relative_to(root):
            raise ValueError(f"--out {out} is inside {root}; write the database outside run directories")
    if out.is_dir():
        raise ValueError(f"--out is a directory: {out}")
    if out.exists() and out.stat().st_size and out.read_bytes()[:16] != _SQLITE_MAGIC:
        raise ValueError(f"--out {out} exists and is not a SQLite database; refusing to overwrite it")
    return out


def connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return con


def upsert(con: sqlite3.Connection, rows: dict[str, list[tuple[Any, ...]]]) -> None:
    """Replace one run's rows in a single transaction (delete cascades to every child table)."""
    rid = rows["runs"][0][0]
    with con:
        con.execute("DELETE FROM runs WHERE run_id = ?", (rid,))
        for table in TABLES:
            if rows[table]:
                marks = ",".join("?" * len(rows[table][0]))
                con.executemany(f"INSERT INTO {table} VALUES ({marks})", rows[table])


def table_counts(con: sqlite3.Connection, run_id: str | None = None) -> dict[str, int]:
    where, args = (" WHERE run_id = ?", (run_id,)) if run_id else ("", ())
    return {t: con.execute(f"SELECT count(*) FROM {t}{where}", args).fetchone()[0] for t in TABLES}


def export(run_dirs: list[Path], out: Path, *, max_text: int = 20000) -> dict[str, Any]:
    """Export ``run_dirs`` into ``out``; unreadable runs are reported, not fatal."""
    from ariadne.features._run_digest_data import load_view

    exported, errors = [], []
    con = connect(out)
    try:
        for run in run_dirs:
            try:
                rows = run_rows(load_view(run), max_text)
            except (ValueError, OSError) as e:
                errors.append({"run": str(run), "error": str(e)})
                continue
            upsert(con, rows)
            exported.append({"run": rows["runs"][0][0], "rows": {t: len(rows[t]) for t in TABLES}})
        fk = con.execute("PRAGMA foreign_key_check").fetchall()
        totals = table_counts(con)
    finally:
        con.close()
    return {"db": str(out), "schema_version": SCHEMA_VERSION, "exported": exported, "errors": errors,
            "totals": totals, "n_runs_in_db": totals["runs"], "foreign_key_violations": len(fk)}


def query(db: Path, sql: str, limit: int) -> dict[str, Any]:
    """Run ``sql`` on a read-only connection; rows as dicts (at most ``limit``)."""
    db = Path(db).expanduser().resolve()
    if not db.is_file():
        raise ValueError(f"database not found: {db}")
    if not sql.strip():
        raise ValueError("--query is empty")
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(limit + 1)
    except sqlite3.Error as e:
        raise ValueError(f"query failed: {e}") from e
    finally:
        con.close()
    return {"columns": cols, "rows": [dict(r) for r in rows[:limit]], "n_rows": min(len(rows), limit),
            "truncated": len(rows) > limit}


def discover_runs(root: Path) -> list[Path]:
    """Run directories directly under ``root`` (hidden dirs such as ``.index`` skipped)."""
    from ariadne.features._run_digest_data import _RUN_FILES

    if not root.is_dir():
        raise ValueError(f"run root not found: {root}")
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
                  and any((p / f).is_file() for f in _RUN_FILES))


def _runs_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    from ariadne.core.config import ROOT

    if args.runs_dir is not None:
        return args.runs_dir.expanduser().resolve()
    root = Path(str((cfg.get("report") or {}).get("out_dir") or "runs")).expanduser()
    return (root if root.is_absolute() else ROOT / root).resolve()


def cmd_export_sqlite(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    opts = feature_config(cfg, "export-sqlite", DEFAULTS)
    if args.query is not None:
        if args.runs:
            raise ValueError("--query is read-only; do not combine it with --runs")
        limit = int(args.limit if args.limit is not None else opts["query_limit"])
        if limit < 1:
            raise ValueError("--limit must be >= 1")
        _emit(query(args.out, args.query, limit))
        return 0
    max_text = int(opts["max_text"])
    if max_text < 0:
        raise ValueError("features.export-sqlite.max_text must be >= 0")
    root = _runs_root(args, cfg)
    runs = [r.expanduser().resolve() for r in args.runs] if args.runs else discover_runs(root)
    for r in runs:
        if not r.is_dir():
            raise ValueError(f"run directory not found: {r}")
    if not runs:
        raise ValueError(f"no run directories found under {root}")
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("two runs share a directory name; run ids must be unique")
    out = check_db_path(args.out, [root, *runs])
    out.parent.mkdir(parents=True, exist_ok=True)
    result = export(runs, out, max_text=max_text)
    _emit(result)
    return 1 if result["errors"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("export-sqlite", help="export runs into a SQLite database; --query for read-only SQL",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="SQLite database path (outside runs/)")
    p.add_argument("--runs", nargs="+", type=Path, default=None, help="run directories (default: all under the root)")
    p.add_argument("--runs-dir", type=Path, default=None, help="run root to scan (default: config report.out_dir)")
    p.add_argument("--query", default=None, metavar="SQL", help="run SQL on the db read-only and print JSON rows")
    p.add_argument("--limit", type=int, default=None, help="max rows printed by --query (default: config, 1000)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_export_sqlite)
