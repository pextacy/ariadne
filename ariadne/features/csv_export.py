"""Export the sites, batches and edits of a run to CSV (or TSV) for spreadsheets and BI tools.

Usage::

    ariadne export-csv --run runs/offline-migrate-final --out-dir /tmp/export
    ariadne export-csv --run RUN --filter-risk high --filter-status rolled_back,failed
    ariadne export-csv --run RUN --format tsv --tables sites,edits
    ariadne export-csv --run RUN --stdout sites          # one table to stdout, no files

Inputs (read-only) from the run directory: ``sites.json`` and ``plan.json`` (falls back to
the ``batches`` of ``report.json`` when plan.json is missing). Outputs ``sites.csv``,
``batches.csv`` and ``edits.csv`` (``.tsv`` with ``--format tsv``) into ``--out-dir``
(default ``<run>/export``), then prints a JSON summary of what was written.

Columns are fixed and always in the same order (see ``COLUMNS``), so downstream sheets
can rely on them. Lists are joined with ``;``. Values are quoted by the ``csv`` module
(RFC 4180 for CSV), text from the repo is passed through ``ariadne.guard.policy.redact``
and cells that a spreadsheet would run as a formula are prefixed with ``'``.

Filters:
  * ``--filter-risk low,high``: sites by their risk, batches and edits by the batch risk.
  * ``--filter-status``: site statuses (pending/applied/rolled_back/skipped/failed) filter
    sites; batch statuses (pending/kept/rolled_back/skipped) filter batches and edits.
    A value that only exists for one kind leaves the other kind unfiltered.

Config (``features.csv-export``): ``max_text`` (truncate long text cells, 0 = no limit)
and ``sanitize_formulas`` (bool). Redaction is always on.
"""
from __future__ import annotations

import argparse
import csv
import io
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, TextIO

from ariadne.features._shared import read_json as _read_json

FEATURE = {
    "name": "csv-export",
    "summary": "export a run's sites, batches and edits to CSV/TSV with stable columns and filters",
    "commands": ["export-csv"],
}

DEFAULTS: dict[str, Any] = {"max_text": 4000, "sanitize_formulas": True}

TABLES = ("sites", "batches", "edits")
RISKS = ("low", "medium", "high")
SITE_STATUSES = ("pending", "applied", "rolled_back", "skipped", "failed")
BATCH_STATUSES = ("pending", "kept", "rolled_back", "skipped")
FORMATS = {"csv": (",", ".csv"), "tsv": ("\t", ".tsv")}

COLUMNS: dict[str, tuple[str, ...]] = {
    "sites": ("id", "path", "line", "chunk_id", "batch_id", "risk", "risk_score", "risk_source",
              "tags", "status", "skip_reason", "confirmed_by", "usage_kind", "owners", "snippet"),
    "batches": ("id", "risk", "status", "n_sites", "n_edits", "files", "gate", "tests_passed",
                "returncode", "duration_s", "n_passed", "n_failed", "n_errors", "new_failures",
                "test_summary", "notes", "site_ids"),
    "edits": ("batch_id", "batch_risk", "batch_status", "edit_index", "path", "start_line", "end_line",
              "old_lines", "new_lines", "site_ids", "rationale", "old_text", "new_text"),
}
_TEXT_COLUMNS = frozenset({"snippet", "skip_reason", "test_summary", "notes", "rationale", "old_text", "new_text"})
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def load_run(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Return (sites, batches, notes) from a run directory; raise ValueError if it has neither."""
    if not run_dir.is_dir():
        raise ValueError(f"run directory not found: {run_dir}")
    notes: list[str] = []
    sites: list[dict[str, Any]] = []
    sites_path = run_dir / "sites.json"
    if sites_path.is_file():
        data = _read_json(sites_path)
        if not isinstance(data, list):
            raise ValueError(f"{sites_path}: expected a JSON list of sites")
        sites = [s for s in data if isinstance(s, dict)]
    else:
        notes.append("sites.json missing: sites table is empty")
    batches = _load_batches(run_dir, notes)
    if not sites_path.is_file() and batches is None:
        raise ValueError(f"{run_dir} has no sites.json, plan.json or report.json: not an Ariadne run")
    return sites, batches or [], notes


def _load_batches(run_dir: Path, notes: list[str]) -> list[dict[str, Any]] | None:
    for name in ("plan.json", "report.json"):
        path = run_dir / name
        if not path.is_file():
            continue
        data = _read_json(path)
        batches = data.get("batches") if isinstance(data, dict) else None
        if not isinstance(batches, list):
            raise ValueError(f"{path}: expected an object with a 'batches' list")
        if name != "plan.json":
            notes.append(f"plan.json missing: batches read from {name}")
        return [b for b in batches if isinstance(b, dict)]
    notes.append("plan.json and report.json missing: batches and edits tables are empty")
    return None


def _split_values(raw: Sequence[str] | None) -> list[str]:
    return [v.strip().lower().replace("-", "_") for item in raw or [] for v in item.split(",") if v.strip()]


def parse_filters(risks: Sequence[str] | None, statuses: Sequence[str] | None) -> tuple[set[str], set[str]]:
    """Validate ``--filter-risk`` / ``--filter-status`` values (comma lists, repeatable)."""
    risk_set = set(_split_values(risks))
    status_set = set(_split_values(statuses))
    if bad := sorted(risk_set - set(RISKS)):
        raise ValueError(f"unknown risk {bad}; choose from {list(RISKS)}")
    if bad := sorted(status_set - set(SITE_STATUSES) - set(BATCH_STATUSES)):
        raise ValueError(f"unknown status {bad}; choose from {sorted(set(SITE_STATUSES) | set(BATCH_STATUSES))}")
    return risk_set, status_set


def _keep(value: Any, wanted: set[str], vocabulary: Iterable[str]) -> bool:
    """True unless ``wanted`` names values of this vocabulary and ``value`` is not among them."""
    relevant = wanted & set(vocabulary)
    return not relevant or str(value) in relevant


def _join(values: Any) -> str:
    if isinstance(values, (list, tuple)):
        return ";".join(str(v) for v in values)
    return "" if values is None else str(values)


def _site_batch_map(batches: list[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for b in batches:
        for sid in b.get("site_ids") or []:
            out.setdefault(str(sid), str(b.get("id", "")))
    return out


def site_rows(sites: list[dict[str, Any]], batches: list[dict[str, Any]], risks: set[str],
              statuses: set[str]) -> list[dict[str, Any]]:
    batch_of = _site_batch_map(batches)
    rows = []
    for s in sites:
        if not (_keep(s.get("risk"), risks, RISKS) and _keep(s.get("status"), statuses, SITE_STATUSES)):
            continue
        facts = s.get("facts") if isinstance(s.get("facts"), dict) else {}
        rows.append({
            "id": s.get("id", ""), "path": s.get("path", ""), "line": s.get("line", ""),
            "chunk_id": s.get("chunk_id", ""), "batch_id": batch_of.get(str(s.get("id", "")), ""),
            "risk": s.get("risk", ""), "risk_score": s.get("risk_score", ""),
            "risk_source": s.get("risk_source", ""), "tags": _join(s.get("tags")),
            "status": s.get("status", ""), "skip_reason": s.get("skip_reason", ""),
            "confirmed_by": _join(s.get("confirmed_by")), "usage_kind": facts.get("usage_kind", ""),
            "owners": _join(facts.get("owners", s.get("owners"))), "snippet": s.get("snippet", ""),
        })
    return rows


def _batch_kept(b: dict[str, Any], risks: set[str], statuses: set[str]) -> bool:
    return _keep(b.get("risk"), risks, RISKS) and _keep(b.get("status"), statuses, BATCH_STATUSES)


def batch_rows(batches: list[dict[str, Any]], risks: set[str], statuses: set[str]) -> list[dict[str, Any]]:
    rows = []
    for b in batches:
        if not _batch_kept(b, risks, statuses):
            continue
        tr = b.get("test_result") if isinstance(b.get("test_result"), dict) else {}
        edits = b.get("edits") or []
        files = list(dict.fromkeys(str(e.get("path", "")) for e in edits if isinstance(e, dict)))
        passed = tr.get("gate_passed", tr.get("passed"))
        rows.append({
            "id": b.get("id", ""), "risk": b.get("risk", ""), "status": b.get("status", ""),
            "n_sites": len(b.get("site_ids") or []), "n_edits": len(edits), "files": _join(files),
            "gate": tr.get("gate", ""), "tests_passed": "" if passed is None else str(bool(passed)).lower(),
            "returncode": tr.get("returncode", ""), "duration_s": tr.get("duration_s", ""),
            "n_passed": tr.get("n_passed", ""), "n_failed": tr.get("n_failed", ""),
            "n_errors": tr.get("n_errors", ""), "new_failures": _join(tr.get("new_failures")),
            "test_summary": tr.get("summary", "") or tr.get("error", ""), "notes": b.get("notes", ""),
            "site_ids": _join(b.get("site_ids")),
        })
    return rows


def _line_count(text: Any) -> int:
    return len(str(text).splitlines()) if text else 0


def edit_rows(batches: list[dict[str, Any]], risks: set[str], statuses: set[str]) -> list[dict[str, Any]]:
    rows = []
    for b in batches:
        if not _batch_kept(b, risks, statuses):
            continue
        for i, e in enumerate(b.get("edits") or [], start=1):
            if not isinstance(e, dict):
                continue
            rows.append({
                "batch_id": b.get("id", ""), "batch_risk": b.get("risk", ""), "batch_status": b.get("status", ""),
                "edit_index": i, "path": e.get("path", ""), "start_line": e.get("start_line", ""),
                "end_line": e.get("end_line", ""), "old_lines": _line_count(e.get("old_text")),
                "new_lines": _line_count(e.get("new_text")), "site_ids": _join(e.get("site_ids")),
                "rationale": e.get("rationale", ""), "old_text": e.get("old_text", ""),
                "new_text": e.get("new_text", ""),
            })
    return rows


def clean_cell(column: str, value: Any, opts: dict[str, Any]) -> str:
    """Stringify one cell: redact and truncate repo text, neutralise spreadsheet formulas."""
    if isinstance(value, float):
        text = repr(value)
    else:
        text = "" if value is None else str(value)
    if column in _TEXT_COLUMNS or column in ("id", "chunk_id", "site_ids", "path", "files", "new_failures"):
        from ariadne.guard.policy import redact

        text = redact(text)
        limit = int(opts.get("max_text") or 0)
        if column in _TEXT_COLUMNS and limit > 0 and len(text) > limit:
            text = text[:limit] + f"...[truncated {len(text) - limit} chars]"
    if opts.get("sanitize_formulas", True) and isinstance(value, str) and text.startswith(_FORMULA_PREFIXES):
        text = "'" + text
    return text


def write_table(stream: TextIO, table: str, rows: list[dict[str, Any]], delimiter: str,
                opts: dict[str, Any]) -> None:
    cols = COLUMNS[table]
    writer = csv.writer(stream, delimiter=delimiter, quoting=csv.QUOTE_MINIMAL,
                        lineterminator="\r\n" if delimiter == "," else "\n")
    writer.writerow(cols)
    for row in rows:
        writer.writerow([clean_cell(c, row.get(c, ""), opts) for c in cols])


def build_tables(run_dir: Path, risks: set[str], statuses: set[str]) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    sites, batches, notes = load_run(run_dir)
    tables = {
        "sites": site_rows(sites, batches, risks, statuses),
        "batches": batch_rows(batches, risks, statuses),
        "edits": edit_rows(batches, risks, statuses),
    }
    return tables, notes


def _parse_tables(raw: Sequence[str] | None) -> list[str]:
    chosen = [t.strip().lower() for item in raw or [] for t in item.split(",") if t.strip()]
    if bad := sorted(set(chosen) - set(TABLES)):
        raise ValueError(f"unknown table {bad}; choose from {list(TABLES)}")
    return [t for t in TABLES if t in chosen] if chosen else list(TABLES)


def export(run_dir: Path, out_dir: Path, *, fmt: str = "csv", tables: Sequence[str] = TABLES,
           risks: set[str] | None = None, statuses: set[str] | None = None,
           opts: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the selected tables into ``out_dir``; return a JSON-able summary."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {sorted(FORMATS)}")
    delimiter, ext = FORMATS[fmt]
    data, notes = build_tables(run_dir, risks or set(), statuses or set())
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--out-dir {out_dir} exists and is not a directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for table in tables:
        path = out_dir / f"{table}{ext}"
        if path.is_symlink():
            raise ValueError(f"refusing to write through symlink {path}")
        with path.open("w", encoding="utf-8", newline="") as fh:
            write_table(fh, table, data[table], delimiter, opts or DEFAULTS)
        files[table] = {"path": str(path), "rows": len(data[table]), "columns": list(COLUMNS[table])}
    return {"run": str(run_dir), "out_dir": str(out_dir), "format": fmt,
            "filters": {"risk": sorted(risks or ()), "status": sorted(statuses or ())},
            "files": files, "notes": notes}


def cmd_export_csv(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    if args.max_text is not None:
        opts["max_text"] = args.max_text
    run_dir = args.run.resolve()
    risks, statuses = parse_filters(args.filter_risk, args.filter_status)
    tables = _parse_tables(args.tables)
    if args.stdout:
        data, _ = build_tables(run_dir, risks, statuses)
        buf = io.StringIO()
        write_table(buf, args.stdout, data[args.stdout], FORMATS[args.format][0], opts)
        print(buf.getvalue(), end="")
        return 0
    out_dir = (args.out_dir or run_dir / "export").resolve()
    _emit(export(run_dir, out_dir, fmt=args.format, tables=tables, risks=risks, statuses=statuses, opts=opts))
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("export-csv", help="export a run's sites, batches and edits to CSV/TSV files")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, required=True, help="run directory (with sites.json, plan.json)")
    p.add_argument("--out-dir", type=Path, default=None, help="where to write the files (default: <run>/export)")
    p.add_argument("--format", choices=sorted(FORMATS), default="csv", help="csv (RFC 4180) or tsv")
    p.add_argument("--filter-risk", action="append", metavar="RISK[,RISK]",
                   help="keep only these risks: low, medium, high (repeatable or comma list)")
    p.add_argument("--filter-status", action="append", metavar="STATUS[,STATUS]",
                   help="site statuses filter sites, batch statuses filter batches and edits (repeatable)")
    p.add_argument("--tables", action="append", metavar="TABLE[,TABLE]",
                   help="subset of sites,batches,edits to write (default: all)")
    p.add_argument("--stdout", choices=TABLES, default=None, help="print this one table to stdout instead of files")
    p.add_argument("--max-text", type=int, default=None, help="truncate long text cells (0 = no limit)")
    p.set_defaults(func=cmd_export_csv)
