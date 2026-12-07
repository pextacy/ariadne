"""Migration burn-down: how much ``source_api`` usage is left, and when will it reach zero?

Usage::

    python -m ariadne progress --repo path/to/clone --spec specs/requests-to-httpx.json
    python -m ariadne progress --repo R --spec S --history progress.json --record --label "after b03"
    python -m ariadne progress --run runs/<run> --history progress.json          # repo + spec from the run
    python -m ariadne progress --repo R --spec S --history H --record --at 2026-12-01T09:00:00Z  # backfill

Each invocation scans the repo's Python files with the ``residue`` AST scanner
(``_residue_scan_ast``: imports, calls, attributes, annotations, except clauses, mock.patch targets,
strings, comments) and counts the references in ``count_categories`` (default ``code`` and
``test``: real usages including the import statements that must go, not prose). With ``--history FILE``
the snapshots stored there are loaded and the current scan is appended as the newest point; ``--record``
also writes it to FILE (created if missing). Without ``--record`` nothing is written. A history belongs to one spec: recording a
different spec into it is refused.

The burn-down lists every snapshot with its total and delta to the previous one, the velocity
(least-squares slope of total over time, in usages removed per day; positive = shrinking), the
average burn since the first snapshot and the projected completion date
(``last time + last total / velocity``) when the trend is downward, plus an ASCII sparkline of the
totals. Output is JSON on stdout or Markdown with ``--format md``. Exit codes: 0 ok, 2 bad input.

Config (``features.progress``, all optional): ``count_categories`` (["code", "test"]),
``exclude_dirs`` ([]), ``top_symbols`` (10).
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "progress",
    "summary": "migration burn-down: AST count of remaining source_api usage, timestamped snapshots in a "
               "--history file (--record), delta, velocity, projected completion, ASCII sparkline",
    "commands": ["progress"],
}

DEFAULTS: dict[str, Any] = {
    "count_categories": ["code", "test"],
    "exclude_dirs": [],
    "top_symbols": 10,
}

CATEGORIES = ("code", "test", "string", "comment")
SPARK_LEVELS = "_.:-=+*#%@"   # "_" is exactly zero, then nine steps up to the maximum
HISTORY_VERSION = 1


def parse_time(text: str) -> datetime:
    """ISO-8601 (``Z`` allowed); naive times are taken as UTC."""
    try:
        dt = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError as e:
        raise ValueError(f"not an ISO-8601 time: {text!r}") from e
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def take_snapshot(repo: Path, spec: Any, opts: dict[str, Any], at: datetime, label: str) -> dict[str, Any]:
    """Count remaining source_api references in ``repo``."""
    from ariadne.features.residue_scan import scan_repo
    from ariadne.guard.policy import redact

    entries = sorted({str(e).strip() for e in spec.source_api if str(e).strip()})
    if not entries:
        raise ValueError(f"spec {spec.id!r} has an empty source_api")
    refs, n_files, errors = scan_repo(repo, entries, list(opts["exclude_dirs"]))
    counted = [r for r in refs if r.category in opts["count_categories"]]
    return {
        "at": iso(at),
        "label": redact(label)[:200],
        "total": len(counted),
        "by_category": {c: sum(r.category == c for r in refs) for c in CATEGORIES},
        "by_symbol": dict(Counter(r.symbol for r in counted).most_common(int(opts["top_symbols"]))),
        "files_with_usage": len({r.path for r in counted}),
        "files_scanned": n_files,
        "parse_errors": len(errors),
    }


def load_history(path: Path | None, spec_id: str) -> dict[str, Any]:
    """The history document at ``path``; an empty one when it is missing or no path is given."""
    empty = {"version": HISTORY_VERSION, "spec": spec_id, "snapshots": []}
    if path is None or not path.exists():
        return empty
    if not path.is_file():
        raise ValueError(f"--history {path} is not a file")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"--history {path} is not valid JSON: {e}") from e
    if not isinstance(doc, dict) or not isinstance(doc.get("snapshots"), list):
        raise ValueError(f"--history {path}: expected an object with a 'snapshots' list")
    if doc.get("spec") and doc["spec"] != spec_id:
        raise ValueError(f"--history {path} tracks spec {doc['spec']!r}, not {spec_id!r}")
    for i, snap in enumerate(doc["snapshots"]):
        if not isinstance(snap, dict) or not isinstance(snap.get("total"), int) or not isinstance(snap.get("at"), str):
            raise ValueError(f"--history {path}: snapshot {i} needs an int 'total' and a string 'at'")
        parse_time(snap["at"])
    return {**empty, **doc, "spec": spec_id}


def save_history(path: Path, doc: dict[str, Any]) -> None:
    """Write atomically (temp file + replace) so an interrupted write never truncates the history."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sparkline(values: list[int]) -> str:
    top = max(values, default=0)
    if top <= 0:
        return SPARK_LEVELS[0] * len(values)
    steps = len(SPARK_LEVELS) - 1
    return "".join(SPARK_LEVELS[0] if v <= 0 else SPARK_LEVELS[max(1, round(v / top * steps))] for v in values)


def _slope(points: list[tuple[float, int]]) -> float | None:
    """Least-squares slope of total over days; None if fewer than two distinct times."""
    if len({x for x, _ in points}) < 2:
        return None
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    return sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)


def burndown(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    """Rows with deltas, velocity, average burn and projected completion over ``snapshots``."""
    snaps = sorted(snapshots, key=lambda s: parse_time(s["at"]))
    rows: list[dict[str, Any]] = []
    for i, s in enumerate(snaps):
        delta = s["total"] - snaps[i - 1]["total"] if i else None
        rows.append({"at": s["at"], "label": s.get("label", ""), "total": s["total"], "delta": delta,
                     "recorded": s.get("recorded", True)})
    out: dict[str, Any] = {"rows": rows, "sparkline": sparkline([s["total"] for s in snaps]),
                           "velocity_per_day": None, "average_burn_per_day": None, "projected_completion": None,
                           "status": "no data"}
    if not snaps:
        return out
    t0 = parse_time(snaps[0]["at"])
    last, last_t = snaps[-1], parse_time(snaps[-1]["at"])
    span_days = (last_t - t0).total_seconds() / 86400
    slope = _slope([((parse_time(s["at"]) - t0).total_seconds() / 86400, s["total"]) for s in snaps])
    if slope is not None:
        out["velocity_per_day"] = round(-slope, 3) + 0.0   # + 0.0 turns -0.0 into 0.0
        out["average_burn_per_day"] = round((snaps[0]["total"] - last["total"]) / span_days, 3) + 0.0
    out["first_total"], out["last_total"] = snaps[0]["total"], last["total"]
    out["removed"] = snaps[0]["total"] - last["total"]
    out["span_days"] = round(span_days, 2)
    if last["total"] == 0:
        first_zero = len(snaps) - 1
        while first_zero > 0 and snaps[first_zero - 1]["total"] == 0:
            first_zero -= 1
        out.update(status="complete", projected_completion=snaps[first_zero]["at"])
    elif slope is None:
        out["status"] = "need at least two snapshots at different times"
    elif slope >= 0:
        out["status"] = "not shrinking: no projection"
    else:
        days_left = last["total"] / -slope
        try:
            projected: str | None = iso(last_t + timedelta(days=days_left))
        except OverflowError:  # a near-flat trend projects past datetime.max
            projected = None
        out.update(status="on track" if projected else "shrinking too slowly to project",
                   days_left=round(days_left, 1), projected_completion=projected)
    return out


def build_report(repo: Path, spec: Any, history_path: Path | None, opts: dict[str, Any],
                 at: datetime, label: str, record: bool) -> dict[str, Any]:
    history = load_history(history_path, spec.id)
    snap = take_snapshot(repo, spec, opts, at, label)
    if record:
        if history_path is None:
            raise ValueError("--record needs --history FILE")
        history["snapshots"].append(snap)
        save_history(history_path, history)
        points = history["snapshots"]
    else:
        points = [*history["snapshots"], {**snap, "recorded": False}]
    return {
        "spec": spec.id, "repo": str(repo), "history": str(history_path) if history_path else None,
        "recorded": record, "counted_categories": list(opts["count_categories"]),
        "current": snap, "n_snapshots": len(history["snapshots"]),
        "burndown": burndown(points),
    }


def to_markdown(report: dict[str, Any]) -> str:
    bd, cur = report["burndown"], report["current"]
    out = [f"# Migration progress: {report['spec']}", "",
           f"- remaining usages ({', '.join(report['counted_categories'])}): **{cur['total']}** "
           f"in {cur['files_with_usage']} file(s)",
           f"- burn-down `{bd['sparkline']}` ({bd['status']})"]
    if bd["velocity_per_day"] is not None:
        out.append(f"- velocity {bd['velocity_per_day']}/day (average {bd['average_burn_per_day']}/day over "
                   f"{bd['span_days']} days)")
    if bd["projected_completion"]:
        out.append(f"- projected completion: {bd['projected_completion']}")
    out += ["", "| at | label | total | delta |", "|---|---|---|---|"]
    for r in bd["rows"]:
        delta = "" if r["delta"] is None else f"{r['delta']:+d}"
        label = (r["label"] or "") + ("" if r["recorded"] else " (not recorded)")
        out.append(f"| {r['at']} | {label.strip().replace('|', '/')} | {r['total']} | {delta} |")
    return "\n".join(out)


def cmd_progress(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features.residue_scan import resolve_repo, resolve_spec

    opts = feature_config(_config(args), "progress", DEFAULTS)
    bad = sorted(set(opts["count_categories"]) - set(CATEGORIES))
    if bad or not opts["count_categories"]:
        raise ValueError(f"features.progress.count_categories must be a non-empty subset of {list(CATEGORIES)}")
    if args.exclude_dir:
        opts["exclude_dirs"] = [*opts["exclude_dirs"], *args.exclude_dir]
    if args.record and args.history is None:
        raise ValueError("--record needs --history FILE")
    run_dir = args.run.expanduser().resolve() if args.run else None
    if run_dir is not None and not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    spec = resolve_spec(args.spec, run_dir)
    repo = resolve_repo(args.repo, run_dir)
    at = parse_time(args.at) if args.at else datetime.now(timezone.utc)
    history = args.history.expanduser() if args.history else None
    report = build_report(repo, spec, history, opts, at, args.label or "", args.record)
    if args.format == "md":
        print(to_markdown(report))
    else:
        _emit(report)
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("progress", help="burn-down of remaining source_api usage: snapshots, velocity, "
                                        "projected completion, sparkline")
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="repo to scan (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the spec in --run/plan.json)")
    p.add_argument("--run", type=Path, default=None, help="run dir to take the repo and spec from")
    p.add_argument("--history", type=Path, default=None, help="progress JSON file with earlier snapshots")
    p.add_argument("--record", action="store_true", help="append this snapshot to --history (created if missing)")
    p.add_argument("--label", default=None, help="label stored with the snapshot, e.g. 'after batch b03'")
    p.add_argument("--at", default=None, help="snapshot time, ISO-8601 (default now, UTC); for backfilling")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.set_defaults(func=cmd_progress)
