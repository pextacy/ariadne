"""``ariadne html-report``: render a run directory into one standalone, offline HTML file.

Usage::

    python -m ariadne html-report --run runs/my-run                 # writes runs/my-run/report.html
    python -m ariadne html-report --run runs/my-run --out /tmp/r.html
    python -m ariadne html-report --run runs/my-run --out -         # HTML on stdout

The page reads whatever the run left behind (``report.json``, ``sites.json``, ``plan.json``,
``eval.json``, ``diff.patch``, ``summary.json``); any of them may be missing, and the
report falls back to the others (e.g. batches from ``plan.json`` when ``report.json`` is
absent). It contains summary cards, a recall/precision table, a filterable/sortable risk
table, per-batch status with test results and edits, a syntax-coloured diff with per-file
collapse, skipped sites grouped by reason, and SIE capability usage.

Everything is HTML-escaped and secret-redacted (``ariadne.guard.policy.redact``); the page
loads nothing from the network (a Content-Security-Policy forbids it). Prints a JSON
summary of what was rendered on stdout. Exit codes: 0 ok, 2 bad input (missing run dir,
no recognised artifacts).

Config (``features.html-report`` in config/ariadne.json, all optional):
``max_diff_lines`` (default 20000) and ``max_snippet_chars`` (default 400).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import as_dict as _dict, redact_tree

FEATURE = {
    "name": "html-report",
    "summary": "render a run directory into one standalone offline HTML report",
    "commands": ["html-report"],
}

DEFAULTS: dict[str, Any] = {"max_diff_lines": 20000, "max_snippet_chars": 400}
ARTIFACTS = ("report.json", "summary.json", "sites.json", "plan.json", "eval.json", "diff.patch")
_SITE_STATUSES = ("applied", "rolled_back", "skipped", "failed", "pending")
_BATCH_STATUSES = ("kept", "rolled_back", "skipped", "pending")


def _read_json(path: Path, warnings: list[str]) -> Any:
    if not path.is_file():
        return None
    try:
        return redact_tree(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        warnings.append(f"{path.name}: unreadable ({type(e).__name__}); section skipped")
        return None


def _list(value: Any) -> list[Any]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def parse_diff(text: str, max_lines: int) -> tuple[list[dict[str, Any]], bool]:
    """Split a unified diff into per-file blocks ``{path, lines, added, removed}``.

    Returns ``(files, truncated)``; at most ``max_lines`` diff lines are kept.
    """
    all_lines = text.splitlines()
    truncated = len(all_lines) > max_lines
    files: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    lines = all_lines[:max_lines]
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        starts_plain = line.startswith("--- ") and nxt.startswith("+++ ") and (cur is None or cur["in_hunk"])
        if line.startswith("diff --git ") or starts_plain:
            cur = {"path": _diff_header_path(line), "lines": [], "added": 0, "removed": 0, "in_hunk": False}
            files.append(cur)
        if cur is None:
            continue
        cur["lines"].append(line)
        if line.startswith("+++ "):
            path = _strip_prefix(line[4:])
            if path != "/dev/null":
                cur["path"] = path
        elif line.startswith("--- ") and not cur["in_hunk"] and cur["path"] == "?":
            cur["path"] = _strip_prefix(line[4:])
        elif line.startswith("@@"):
            cur["in_hunk"] = True
        elif cur["in_hunk"] and line.startswith("+"):
            cur["added"] += 1
        elif cur["in_hunk"] and line.startswith("-"):
            cur["removed"] += 1
    for f in files:
        f.pop("in_hunk")
    return files, truncated


def _strip_prefix(path: str) -> str:
    path = path.split("\t", 1)[0].strip()
    return path[2:] if path.startswith(("a/", "b/")) else path


def _diff_header_path(line: str) -> str:
    if line.startswith("diff --git ") and " b/" in line:
        return line.rsplit(" b/", 1)[1].strip()
    return "?"


def _capabilities(report: dict[str, Any], summary: dict[str, Any]) -> list[dict[str, Any]]:
    caps = _list(report.get("capabilities"))
    if caps:
        return caps
    return [{"capability": name, **usage} for name, usage in _dict(summary.get("sie_usage")).items()
            if isinstance(usage, dict)]


def _risk_table(sites: list[dict[str, Any]]) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for s in sites:
        row = table.setdefault(str(s.get("risk") or "unknown"),
                               {"sites": 0, **{st: 0 for st in _SITE_STATUSES}, "tags": Counter()})
        row["sites"] += 1
        status = str(s.get("status") or "pending")
        row[status] = row.get(status, 0) + 1
        row["tags"].update(str(t) for t in s.get("tags") or [])
    for row in table.values():
        row["tags"] = dict(row["tags"].most_common())
    return table


def _site_batch(batches: list[dict[str, Any]]) -> dict[str, str]:
    return {str(sid): str(b.get("id")) for b in batches for sid in b.get("site_ids") or []}


def _status_counts(items: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, int]:
    counts = Counter(str(i.get("status") or "pending") for i in items)
    return {**{k: 0 for k in keys}, **counts}


def load_run(run: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Read a run directory into the normalized, redacted model the renderer consumes."""
    if not run.is_dir():
        raise ValueError(f"run directory not found: {run}")
    present = [a for a in ARTIFACTS if (run / a).is_file()]
    if not present:
        raise ValueError(f"{run} has none of the run artifacts: {', '.join(ARTIFACTS)}")
    warnings: list[str] = []
    report = _dict(_read_json(run / "report.json", warnings))
    summary = _dict(_read_json(run / "summary.json", warnings))
    plan = _dict(_read_json(run / "plan.json", warnings))
    eval_file = _dict(_read_json(run / "eval.json", warnings))
    sites_file = _read_json(run / "sites.json", warnings)

    sites = _list(sites_file) or _list(report.get("sites"))
    batches = _list(report.get("batches")) or _list(plan.get("batches"))
    evals = _dict(report.get("eval_results")) or eval_file or _dict(report.get("recall")) or _dict(summary.get("eval"))
    try:
        diff_text = redact_tree((run / "diff.patch").read_text(encoding="utf-8", errors="replace")) \
            if (run / "diff.patch").is_file() else ""
    except OSError as e:
        warnings.append(f"diff.patch: unreadable ({type(e).__name__}); section skipped")
        diff_text = ""
    max_diff = max(1, int(cfg["max_diff_lines"]))
    diff_files, truncated = parse_diff(diff_text, max_diff)
    return {
        "run_name": run.name,
        "spec": _dict(report.get("spec")) or _dict(plan.get("spec")) or {"id": summary.get("spec")},
        "summary": summary,
        "planner": report.get("planner") or plan.get("planner") or summary.get("planner"),
        "planner_usage": _dict(report.get("planner_usage")),
        "generated_at": report.get("generated_at"),
        "sites": sites,
        "batches": batches,
        "site_batch": _dict(report.get("site_batch")) or _site_batch(batches),
        "site_status": _status_counts(sites, _SITE_STATUSES) if sites else _dict(summary.get("site_status")),
        "batch_status": _status_counts(batches, _BATCH_STATUSES) if batches else _dict(summary.get("batches")),
        "eval": evals,
        "risk_table": _dict(report.get("risk_table")) or _risk_table(sites),
        "capabilities": _capabilities(report, summary),
        "baseline_tests": _dict(report.get("baseline_tests")),
        "guard_blocks": _list(report.get("guard_blocks")),
        "limitations": [str(x) for x in report.get("limitations") or [] if isinstance(x, str)],
        "diff_files": diff_files,
        "diff_truncated": truncated,
        "diff_stats": {"files": len(diff_files), "added": sum(f["added"] for f in diff_files),
                       "removed": sum(f["removed"] for f in diff_files)},
        "max_diff_lines": max_diff,
        "max_snippet_chars": max(20, int(cfg["max_snippet_chars"])),
        "present": present,
        "missing": [a for a in ARTIFACTS if a not in present],
        "warnings": warnings,
    }


def build_report(run: Path, out: Path | None, cfg: dict[str, Any], title: str | None = None) -> tuple[str, dict[str, Any]]:
    """Render ``run`` to HTML; returns ``(html, json summary)``. Does not write anything."""
    from ariadne.features._html_report_render import render_page

    model = load_run(run, cfg)
    if title:
        model["title"] = redact_tree(title)
    page = render_page(model)
    info = {
        "run": str(run),
        "out": str(out) if out else "-",
        "bytes": len(page.encode("utf-8")),
        "sections": {
            "sites": len(model["sites"]),
            "batches": len(model["batches"]),
            "diff_files": len(model["diff_files"]),
            "skipped_sites": sum(1 for s in model["sites"] if s.get("status") in ("skipped", "rolled_back", "failed")),
            "capabilities": len(model["capabilities"]),
        },
        "artifacts": model["present"],
        "missing": model["missing"],
        "diff_truncated": model["diff_truncated"],
        "warnings": model["warnings"],
    }
    return page, info


def cmd_html_report(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    if args.max_diff_lines is not None:
        cfg["max_diff_lines"] = args.max_diff_lines
    run = args.run.expanduser().resolve()
    to_stdout = str(args.out) == "-"
    out = None if to_stdout else (args.out.expanduser() if args.out else run / "report.html").resolve()
    if out is not None and out.is_dir():
        raise ValueError(f"--out is a directory: {out}")
    page, info = build_report(run, out, cfg, args.title)
    if out is None:
        print(page, end="")
        return 0
    from ariadne.features.notebook_migrate import atomic_write

    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, page)   # unique temp file: never follows a planted "<out>.tmp" symlink
    _emit(info)
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("html-report", help=FEATURE["summary"],
                       description="Render a run directory (report.json, sites.json, plan.json, eval.json, "
                                   "diff.patch, summary.json) into one standalone offline HTML file.")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, required=True, help="run directory, e.g. runs/offline-migrate-final")
    p.add_argument("--out", type=Path, default=None, help="output HTML file (default: <run>/report.html; '-' = stdout)")
    p.add_argument("--title", default=None, help="page title (default: the spec title)")
    p.add_argument("--max-diff-lines", type=int, default=None,
                   help=f"truncate the rendered diff (default: config or {DEFAULTS['max_diff_lines']})")
    p.set_defaults(func=cmd_html_report)
