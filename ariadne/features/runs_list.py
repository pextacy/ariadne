"""Run browser: list every Ariadne run directory with its key outcome numbers.

Scans the run root (``report.out_dir`` from the config, i.e. ``pipeline.out_dir(cfg)``;
override with ``--dir``) read-only and prints one row per run:

    name, spec, date, dry_run (plan vs migrate), sie_mode, planner, n_sites, kept /
    rolled_back / skipped batches, recall (confirmed sites) and retrieval_recall,
    total_s, status and error.

``summary.json`` is the primary source. Runs that crashed or were interrupted before it
was written (or whose summary is unreadable) are reconstructed from ``events.jsonl``
(``pipeline.start``, ``sie.mode``, ``planner.init``, ``pipeline.stage``, ``act.batch.*``,
``pipeline.done``), then ``plan.json`` / ``eval.json``. Every row has a ``status``:

* ``ok``          summary present, no error recorded;
* ``error``       the pipeline recorded an error (summary ``error``, a failed stage, or
                  ``pipeline.done`` with ``ok: false``);
* ``incomplete``  no summary and no ``pipeline.done`` (still running, or killed);
* ``broken``      the directory has run artifacts but none of them could be parsed.

Unparsable files are listed under ``problems`` instead of failing the listing. For a run
without a recorded ``total_s``, ``total_s`` is the wall-clock span of its event log, and
``source`` tells whether a row came from ``summary`` or was rebuilt from ``events``.

Usage::

    ariadne runs                                   # JSON, newest first
    ariadne runs --format table                    # aligned text table
    ariadne runs --spec requests-to-httpx --limit 5
    ariadne runs --sort total_s --reverse          # slowest last -> fastest last
    ariadne runs --status error --status incomplete --check   # exit 1 if any row listed
    ariadne runs --kind migrate --since 2026-12-04 --dir /path/to/runs

``--spec`` accepts an exact spec id or a shell glob (``requests-*``). ``--check`` exits 1
when any listed run is not ``ok``.

Config (``features.runs`` in config/ariadne.json, all optional): ``sort`` (default
``date``), ``limit`` (0 = all), ``format`` (``json`` | ``table``).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from ariadne.features._shared import as_dict as _dict, finite_number as _num

FEATURE = {
    "name": "runs",
    "summary": "list run directories (spec, date, mode, planner, sites, batches, recall, time, errors)",
    "commands": ["runs"],
}

DEFAULTS: dict[str, Any] = {"sort": "date", "limit": 0, "format": "json"}

# Files whose presence marks a directory as an Ariadne run.
RUN_MARKERS: tuple[str, ...] = ("summary.json", "events.jsonl", "plan.json", "eval.json", "sites.json")
STATUSES: tuple[str, ...] = ("ok", "error", "incomplete", "broken")
SORT_KEYS: tuple[str, ...] = ("date", "name", "spec", "total_s", "recall", "n_sites", "kept", "rolled_back",
                              "status")
_STAMP = re.compile(r"(\d{8}-\d{6})(?:-\d+)?$")
_ERROR_MAX = 300


@dataclass
class RunRow:
    """One run directory, as listed by ``ariadne runs``."""

    name: str
    path: str
    status: str = "ok"
    spec: str | None = None
    date: str | None = None
    ts: float | None = None
    dry_run: bool | None = None
    sie_mode: str | None = None
    planner: str | None = None
    n_sites: int | None = None
    n_batches: int | None = None
    kept: int | None = None
    rolled_back: int | None = None
    skipped: int | None = None
    recall: float | None = None
    retrieval_recall: float | None = None
    total_s: float | None = None
    branch: str | None = None
    error: str | None = None
    source: str = "summary"
    problems: list[str] = field(default_factory=list)

    def set_default(self, name: str, value: Any) -> None:
        """Set ``name`` only if it is still unknown (None) and ``value`` is known."""
        if getattr(self, name) is None and value is not None:
            setattr(self, name, value)


def _read_json(path: Path, row: RunRow) -> Any:
    """Parsed JSON of ``path`` or None; an unreadable/corrupt file is noted in ``row.problems``."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError) as e:
        row.problems.append(f"{path.name}: {type(e).__name__}")
        return None


def _iter_events(path: Path, row: RunRow) -> Iterator[dict[str, Any]]:
    """Yield the well-formed event records of ``events.jsonl``; bad lines are counted once."""
    bad = 0
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                if isinstance(rec, dict) and isinstance(rec.get("event"), str):
                    yield rec
                else:
                    bad += 1
    except OSError as e:
        row.problems.append(f"events.jsonl: {type(e).__name__}")
    if bad:
        row.problems.append(f"events.jsonl: {bad} malformed line(s)")


def _int(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _apply_summary(row: RunRow, s: dict[str, Any]) -> None:
    row.spec = _str(s.get("spec"))
    row.dry_run = _bool(s.get("dry_run"))
    row.sie_mode = _str(s.get("sie_mode"))
    row.planner = _str(s.get("planner"))
    row.n_sites = _int(s.get("n_sites"))
    row.n_batches = _int(s.get("n_batches"))
    batches = _dict(s.get("batches"))
    row.kept, row.rolled_back, row.skipped = (_int(batches.get(k)) for k in ("kept", "rolled_back", "skipped"))
    ev = _dict(s.get("eval"))
    row.recall = _num(_dict(ev.get("sites")).get("recall"))
    row.retrieval_recall = _num(_dict(ev.get("retrieval")).get("recall"))
    row.total_s = _num(s.get("total_s"))
    row.branch = _str(s.get("branch"))
    row.error = _str(s.get("error"))


def _apply_events(row: RunRow, path: Path) -> bool:
    """Fill unknown fields from the event log; True if the log has ``pipeline.done``."""
    counts = {"kept": 0, "rolled_back": 0, "skipped": 0}
    saw_act = done = False
    first_ts = last_ts = None
    failed_stage: str | None = None
    sie_mode: str | None = None
    for rec in _iter_events(path, row):
        name, ts = rec["event"], _num(rec.get("ts"))
        if ts is not None:
            first_ts = ts if first_ts is None else min(first_ts, ts)
            last_ts = ts if last_ts is None else max(last_ts, ts)
        if name == "pipeline.start":
            row.set_default("spec", _str(rec.get("spec")))
            row.set_default("dry_run", _bool(rec.get("dry_run")))
            if ts is not None:
                row.ts = ts
        elif name == "sie.mode":
            sie_mode = _str(rec.get("mode")) or sie_mode
        elif name == "planner.init":
            row.set_default("planner", _str(rec.get("mode")))
        elif name == "pipeline.stage":
            failed_stage = _apply_stage(row, rec) or failed_stage
        elif name.startswith("act.batch.") and name[len("act.batch."):] in counts:
            counts[name[len("act.batch."):]] += 1
            saw_act = True
        elif name == "pipeline.done":
            done = True
            row.set_default("total_s", _num(rec.get("total_s")))
            if rec.get("ok") is False:
                row.set_default("error", "pipeline reported failure (see events.jsonl)")
    row.set_default("sie_mode", sie_mode)
    if saw_act:
        for key, n in counts.items():
            row.set_default(key, n)
    if failed_stage:
        row.set_default("error", f"stage {failed_stage!r} failed")
    if row.total_s is None and first_ts is not None and last_ts is not None and last_ts > first_ts:
        row.total_s = round(last_ts - first_ts, 3)
    row.set_default("ts", first_ts)
    return done


def _apply_stage(row: RunRow, rec: dict[str, Any]) -> str | None:
    """Use a ``pipeline.stage`` event's counts; returns the stage name if it failed."""
    stage = _str(rec.get("stage"))
    if stage == "extract":
        row.set_default("n_sites", _int(rec.get("n_sites")))
    elif stage == "eval":
        row.set_default("recall", _num(rec.get("sites_recall")))
        row.set_default("retrieval_recall", _num(rec.get("retrieval_recall")))
    elif stage == "plan":
        row.set_default("n_batches", _int(rec.get("n_batches")))
        row.set_default("planner", _str(rec.get("planner")))
    return stage if rec.get("ok") is False else None


def _apply_plan(row: RunRow, plan: Any) -> None:
    plan = _dict(plan)
    row.set_default("spec", _str(_dict(plan.get("spec")).get("id")))
    row.set_default("planner", _str(plan.get("planner")))
    batches = plan.get("batches")
    if not isinstance(batches, list):
        return
    row.set_default("n_batches", len(batches))
    statuses = [_dict(b).get("status") for b in batches]
    if row.dry_run is False and any(st != "pending" for st in statuses):
        for key in ("kept", "rolled_back", "skipped"):
            row.set_default(key, statuses.count(key))


def _apply_eval(row: RunRow, ev: Any) -> None:
    ev = _dict(ev)
    row.set_default("recall", _num(_dict(ev.get("sites")).get("recall")))
    row.set_default("retrieval_recall", _num(_dict(ev.get("retrieval")).get("recall")))


def _date_fallback(row: RunRow, run_dir: Path) -> None:
    """When no event gave a start time: the name's ``YYYYmmdd-HHMMSS`` stamp, else the dir mtime."""
    if row.ts is not None:
        return
    m = _STAMP.search(run_dir.name)
    if m:
        try:
            row.ts = datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").timestamp()
            return
        except ValueError:
            pass
    try:
        row.ts = run_dir.stat().st_mtime
    except OSError:
        row.ts = None


def is_run_dir(path: Path) -> bool:
    """A directory holding at least one run artifact."""
    return path.is_dir() and any((path / m).is_file() for m in RUN_MARKERS)


def read_run(run_dir: Path) -> RunRow:
    """Summarise one run directory; never raises for missing or corrupt artifacts."""
    from ariadne.guard.policy import redact

    row = RunRow(name=run_dir.name, path=str(run_dir))
    summary = _read_json(run_dir / "summary.json", row)
    has_summary = isinstance(summary, dict)
    if has_summary:
        _apply_summary(row, summary)
    else:
        row.source = "events"
    done = False
    if (run_dir / "events.jsonl").is_file():
        done = _apply_events(row, run_dir / "events.jsonl")
    if not has_summary or row.n_batches is None or row.planner is None:
        _apply_plan(row, _read_json(run_dir / "plan.json", row))
    if row.recall is None or row.retrieval_recall is None:
        _apply_eval(row, _read_json(run_dir / "eval.json", row))
    _date_fallback(row, run_dir)
    row.date = datetime.fromtimestamp(row.ts).isoformat(timespec="seconds") if row.ts is not None else None
    row.status = _status(row, has_summary, done)
    if row.error:
        row.error = redact(row.error)[:_ERROR_MAX]
    return row


def _status(row: RunRow, has_summary: bool, done: bool) -> str:
    if row.error:
        return "error"
    if has_summary or done:
        return "ok"
    if row.spec is None and row.n_sites is None and row.n_batches is None and row.problems:
        return "broken"
    return "incomplete"


def collect(root: Path) -> list[RunRow]:
    """Every run directory directly under ``root`` (unsorted)."""
    if not root.is_dir():
        raise OSError(f"run directory root {root} does not exist or is not a directory")
    return [read_run(d) for d in sorted(root.iterdir()) if is_run_dir(d)]


@dataclass
class Query:
    """Filter and order options for a listing."""

    spec: str | None = None
    statuses: tuple[str, ...] = ()
    kind: str | None = None  # "plan" | "migrate"
    since: float | None = None
    sort: str = "date"
    reverse: bool = False
    limit: int = 0


def _matches(row: RunRow, q: Query) -> bool:
    if q.spec and not (row.spec and fnmatch.fnmatchcase(row.spec, q.spec)):
        return False
    if q.statuses and row.status not in q.statuses:
        return False
    if q.kind == "plan" and row.dry_run is not True:
        return False
    if q.kind == "migrate" and row.dry_run is not False:
        return False
    return q.since is None or (row.ts is not None and row.ts >= q.since)


def _sort_value(row: RunRow, key: str) -> Any:
    return getattr(row, "ts" if key == "date" else key)


def select(rows: list[RunRow], q: Query) -> list[RunRow]:
    """Filter, sort and limit ``rows``. Default order: newest first; numbers: largest first."""
    if q.sort not in SORT_KEYS:
        raise ValueError(f"--sort must be one of {', '.join(SORT_KEYS)}; got {q.sort!r}")
    if q.limit < 0:
        raise ValueError(f"--limit must be >= 0, got {q.limit}")
    kept = [r for r in rows if _matches(r, q)]
    descending = q.sort not in ("name", "spec", "status")
    if q.reverse:
        descending = not descending
    # Rows with an unknown sort value always go last, whatever the direction.
    known = [r for r in kept if _sort_value(r, q.sort) is not None]
    unknown = [r for r in kept if _sort_value(r, q.sort) is None]
    known.sort(key=lambda r: (_sort_value(r, q.sort), r.name), reverse=descending)
    out = known + sorted(unknown, key=lambda r: r.name)
    return out[: q.limit] if q.limit else out


def parse_since(text: str | None) -> float | None:
    """``YYYY-MM-DD`` or an ISO date-time (local time) as a timestamp."""
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError as e:
        raise ValueError(f"--since expects YYYY-MM-DD or an ISO date-time, got {text!r}") from e


def to_json(root: Path, total: int, rows: list[RunRow]) -> dict[str, Any]:
    counts = {st: sum(r.status == st for r in rows) for st in STATUSES}
    return {"root": str(root), "n_runs": total, "n_listed": len(rows), "status_counts": counts,
            "runs": [{k: v for k, v in asdict(r).items() if k != "ts"} for r in rows]}


_COLUMNS: tuple[tuple[str, str], ...] = (
    ("name", "RUN"), ("spec", "SPEC"), ("date", "DATE"), ("kind", "KIND"), ("sie_mode", "SIE"),
    ("planner", "PLANNER"), ("n_sites", "SITES"), ("kept", "KEPT"), ("rolled_back", "RB"),
    ("recall", "RECALL"), ("total_s", "TOTAL_S"), ("status", "STATUS"), ("error", "ERROR"),
)
_RIGHT = frozenset({"n_sites", "kept", "rolled_back", "recall", "total_s"})


def _cell(row: RunRow, col: str) -> str:
    if col == "kind":
        return {True: "plan", False: "migrate"}.get(row.dry_run, "-")  # type: ignore[arg-type]
    if col == "date":
        return row.date.replace("T", " ")[:16] if row.date else "-"
    value = getattr(row, col)
    if value is None:
        return "-"
    if col == "recall":
        return f"{value:.3f}"
    if col == "total_s":
        return f"{value:.1f}"
    text = str(value).replace("\n", " ")
    return text if len(text) <= 60 else text[:57] + "..."


def to_table(root: Path, total: int, rows: list[RunRow]) -> str:
    """Aligned plain-text table with a one-line footer."""
    header = [title for _, title in _COLUMNS]
    body = [[_cell(r, col) for col, _ in _COLUMNS] for r in rows]
    widths = [max(len(x) for x in col) for col in zip(header, *body)]

    def fmt(cells: list[str]) -> str:
        parts = [c.rjust(w) if col in _RIGHT else c.ljust(w)
                 for c, w, (col, _) in zip(cells, widths, _COLUMNS)]
        return "  ".join(parts).rstrip()

    lines = [fmt(header), fmt(["-" * w for w in widths]), *(fmt(b) for b in body)]
    lines.append(f"{len(rows)} of {total} run(s) under {root}")
    return "\n".join(lines)


def cmd_runs(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    fc = feature_config(cfg, "runs", DEFAULTS)
    root = (args.dir or out_dir(cfg)).resolve()
    limit = args.limit if args.limit is not None else int(fc.get("limit") or 0)
    q = Query(spec=args.spec, statuses=tuple(args.status or ()), kind=args.kind, since=parse_since(args.since),
              sort=args.sort or str(fc.get("sort") or "date"), reverse=args.reverse, limit=limit)
    fmt = args.format or str(fc.get("format") or "json")
    if fmt not in ("json", "table"):
        raise ValueError(f"format must be json or table, got {fmt!r}")
    rows = collect(root)
    listed = select(rows, q)
    if fmt == "table":
        print(redact(to_table(root, len(rows), listed)))
    else:
        _emit(to_json(root, len(rows), listed))
    return 1 if args.check and any(r.status != "ok" for r in listed) else 0


def register(sub: Any) -> None:
    p = sub.add_parser("runs", help="list run directories under report.out_dir with their outcomes")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--dir", type=Path, default=None, help="run root to scan (default: config report.out_dir)")
    p.add_argument("--spec", default=None, help="only runs of this spec id (shell glob allowed)")
    p.add_argument("--status", action="append", choices=STATUSES, help="only runs with this status (repeatable)")
    p.add_argument("--kind", choices=("plan", "migrate"), default=None, help="only dry runs or only migrations")
    p.add_argument("--since", default=None, help="only runs started at/after this date (YYYY-MM-DD[THH:MM])")
    p.add_argument("--sort", choices=SORT_KEYS, default=None,
                   help="sort key (default: date, newest first; numbers largest first)")
    p.add_argument("--reverse", action="store_true", help="reverse the sort direction")
    p.add_argument("--limit", type=int, default=None, help="show at most N runs (0 = all)")
    p.add_argument("--format", choices=("json", "table"), default=None, help="output format (default: json)")
    p.add_argument("--check", action="store_true", help="exit 1 if any listed run is not ok")
    p.set_defaults(func=cmd_runs)
