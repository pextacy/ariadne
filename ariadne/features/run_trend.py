"""Time series of run outcomes: recall, precision, sites, time and rollbacks with sparklines and regressions.

Usage::

    ariadne trend                                        # JSON, every run under report.out_dir
    ariadne trend --format text                          # sparklines + per-run table per series
    ariadne trend --spec 'requests-*' --kind migrate --last 5 --format md
    ariadne trend --since 2026-12-04 --fail-on-regression   # exit 1 if a series' latest run regressed
    ariadne trend --dir /path/to/runs --recall-tol 0 --time-ratio 0.1

Runs are discovered with the ``runs`` feature (``runs_list.collect``, so crashed runs count) and
their quality numbers read like ``ariadne stats`` does (``run_stats.run_facts``: eval.json, then
summary). Runs are grouped into series by spec and kind (plan vs migrate: their times are not
comparable) and sorted by start time. Per run and metric:

    recall / precision                confirmed sites vs ground truth (eval.json ``sites``)
    retrieval_recall / _precision     retrieved chunks (eval.json ``retrieval``)
    n_sites, total_s, kept, rolled_back

Each run carries ``deltas`` against the previous ``ok`` run of its series that has the value (a crashed
or partial run is flagged but never becomes the baseline), and
``flags``: ``recall_drop`` / ``precision_drop`` / ``retrieval_recall_drop`` / ``retrieval_precision_drop``
(drop > ``--recall-tol``),
``slower`` (``total_s`` up by more than ``--time-ratio`` and at least ``min_time_s`` seconds),
``more_rollbacks`` and ``status:<s>`` for a run that is not ``ok`` (all regressions), plus the
informational ``sites_changed``. A series shows a unicode sparkline per metric (min..max of the
series; blank for unknown values).

Read-only; ``--out`` is the only write. Exit codes: 0 ok, 1 ``--fail-on-regression`` and the latest
run of some series has a regression flag, 2 bad input. Config (``features.trend``, optional):
``recall_tol`` (0.01), ``time_ratio`` (0.25), ``min_time_s`` (1.0), ``format`` (json).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "trend",
    "summary": "time series over runs per spec/kind: recall, precision, sites, time, rollbacks with unicode "
               "sparklines, deltas vs the previous run and regression flags",
    "commands": ["trend"],
}

DEFAULTS: dict[str, Any] = {"recall_tol": 0.01, "time_ratio": 0.25, "min_time_s": 1.0, "format": "json"}
METRICS: tuple[str, ...] = ("recall", "precision", "retrieval_recall", "retrieval_precision", "n_sites",
                            "total_s", "kept", "rolled_back")
SPARK = "▁▂▃▄▅▆▇█"
INFO_FLAGS = frozenset({"sites_changed"})


def sparkline(values: list[float | None]) -> str:
    """One block per value scaled over min..max of the known values; ``' '`` for None."""
    known = [v for v in values if v is not None]
    if not known:
        return " " * len(values)
    lo, hi = min(known), max(known)
    steps = len(SPARK) - 1
    out = []
    for v in values:
        if v is None:
            out.append(" ")
        elif hi == lo:
            out.append(SPARK[steps // 2])
        else:
            out.append(SPARK[round((v - lo) / (hi - lo) * steps)])
    return "".join(out)


def _kind(dry_run: Any) -> str:
    return {True: "plan", False: "migrate"}.get(dry_run, "unknown")


def run_point(row: Any) -> dict[str, Any]:
    """The trend values of one ``RunRow``; NaN / infinite values in run files count as unknown."""
    from ariadne.features.leaderboard import _finite
    from ariadne.features.run_stats import run_facts

    q = {k: _finite(v) for k, v in run_facts(row)["quality"].items()}
    return {"name": row.name, "date": row.date, "ts": _finite(row.ts), "status": row.status, "kind": _kind(row.dry_run),
            "spec": row.spec or "(unknown)", "sie_mode": row.sie_mode,
            "recall": q.get("recall"), "precision": q.get("precision"),
            "retrieval_recall": q.get("retrieval_recall"), "retrieval_precision": q.get("retrieval_precision"),
            "n_sites": row.n_sites, "total_s": _finite(row.total_s), "kept": row.kept, "rolled_back": row.rolled_back}


def _flags(cur: dict[str, Any], prev: dict[str, Any | None], opts: dict[str, float]) -> list[str]:
    flags: list[str] = []
    tol = opts["recall_tol"]
    for key in ("recall", "precision", "retrieval_recall", "retrieval_precision"):
        a, b = prev.get(key), cur.get(key)
        if a is not None and b is not None and a - b > tol + 1e-12:
            flags.append(f"{key}_drop")
    a, b = prev.get("total_s"), cur.get("total_s")
    if a is not None and b is not None and b - a >= opts["min_time_s"] and (a <= 0 or (b - a) / a > opts["time_ratio"]):
        flags.append("slower")
    a, b = prev.get("rolled_back"), cur.get("rolled_back")
    if a is not None and b is not None and b > a:
        flags.append("more_rollbacks")
    a, b = prev.get("n_sites"), cur.get("n_sites")
    if a is not None and b is not None and a != b:
        flags.append("sites_changed")
    if cur["status"] != "ok":
        flags.append(f"status:{cur['status']}")
    return flags


def series(points: list[dict[str, Any]], opts: dict[str, float]) -> dict[str, Any]:
    """Deltas, flags and sparklines for one time-ordered series."""
    last_known: dict[str, Any] = {}
    for p in points:
        p["deltas"] = {}
        for m in METRICS:
            a, b = last_known.get(m), p.get(m)
            p["deltas"][m] = None if a is None or b is None else round(b - a, 4)
        p["flags"] = _flags(p, dict(last_known), opts) if last_known else (
            [f"status:{p['status']}"] if p["status"] != "ok" else [])
        p["regression"] = any(f not in INFO_FLAGS for f in p["flags"])
        if p["status"] == "ok":  # crashed / partial runs are flagged but never become the baseline
            for m in METRICS:
                if p.get(m) is not None:
                    last_known[m] = p[m]
    latest = points[-1] if points else None
    return {"n_runs": len(points),
            "first": points[0]["date"] if points else None, "last": latest["date"] if latest else None,
            "sparklines": {m: sparkline([p.get(m) for p in points]) for m in METRICS},
            "latest": {m: latest.get(m) for m in METRICS} if latest else {},
            "latest_regression": bool(latest and latest["regression"]),
            "latest_flags": latest["flags"] if latest else [],
            "n_regressions": sum(p["regression"] for p in points),
            "runs": [{k: v for k, v in p.items() if k not in ("ts", "spec", "kind")} for p in points]}


def build(rows: list[Any], *, spec: str | None = None, kind: str | None = None, since: float | None = None,
          last: int = 0, opts: dict[str, float] | None = None) -> dict[str, Any]:
    """Every (spec, kind) series of ``rows`` after filtering; ``last`` keeps the newest N runs per series."""
    opts = {**{k: float(DEFAULTS[k]) for k in ("recall_tol", "time_ratio", "min_time_s")}, **(opts or {})}
    if last < 0:
        raise ValueError(f"--last must be >= 0, got {last}")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if spec and not (row.spec and fnmatch.fnmatchcase(row.spec, spec)):
            continue
        k = _kind(row.dry_run)
        if kind and k != kind:
            continue
        if since is not None and (row.ts is None or row.ts < since):
            continue
        p = run_point(row)
        groups.setdefault((p["spec"], k), []).append(p)
    out = []
    for (sp, k), pts in sorted(groups.items()):
        pts.sort(key=lambda p: (p["ts"] if p["ts"] is not None else float("-inf"), p["name"]))
        s = series(pts, opts)
        if last:
            s["runs"] = s["runs"][-last:]
            s["sparklines"] = {m: v[-last:] for m, v in s["sparklines"].items()}
            s["n_regressions"] = sum(r["regression"] for r in s["runs"])
            s["first"] = s["runs"][0]["date"]
        out.append({"spec": sp, "kind": k, **s})
    return {"filters": {"spec": spec, "kind": kind, "last": last or None}, "thresholds": opts,
            "n_series": len(out), "n_runs": sum(len(s["runs"]) for s in out),
            "any_latest_regression": any(s["latest_regression"] for s in out), "series": out}


_LABELS = {"recall": "recall", "precision": "precision", "retrieval_recall": "retr recall",
           "retrieval_precision": "retr precision", "n_sites": "sites", "total_s": "time s",
           "kept": "kept", "rolled_back": "rollbacks"}


def _v(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.1f}" if abs(v) >= 10 else f"{v:.3f}"
    return str(v)


def _d(v: Any) -> str:
    if v is None or v == 0:
        return ""
    return f"{'+' if v > 0 else ''}{_v(v)}"


def _cols() -> list[str]:
    return ["run", "date", "recall", "precision", "sites", "time s", "kept", "rb", "flags"]


def _row_cells(r: dict[str, Any]) -> list[str]:
    def with_delta(m: str) -> str:
        d = _d(r["deltas"].get(m))
        return _v(r.get(m)) + (f" ({d})" if d else "")

    return [r["name"], (r["date"] or "-").replace("T", " ")[:16], with_delta("recall"), with_delta("precision"),
            with_delta("n_sites"), with_delta("total_s"), _v(r.get("kept")), with_delta("rolled_back"),
            ",".join(r["flags"]) or "-"]


def render_text(rep: dict[str, Any]) -> str:
    out = [f"trend: {rep['n_runs']} run(s) in {rep['n_series']} series"]
    for s in rep["series"]:
        out += ["", f"== {s['spec']} [{s['kind']}]: {len(s['runs'])} run(s), {s['first'] or '-'} .. {s['last'] or '-'}"
                f"{'  REGRESSION in latest run' if s['latest_regression'] else ''}"]
        for m in METRICS:
            out.append(f"  {_LABELS[m]:<15} {s['sparklines'][m]}  last {_v(s['latest'].get(m))}")
        body = [_row_cells(r) for r in s["runs"]]
        cols = _cols()
        w = [max(len(c), *(len(b[i]) for b in body)) for i, c in enumerate(cols)]
        out += ["", "  " + "  ".join(c.ljust(x) for c, x in zip(cols, w)).rstrip(),
                *("  " + "  ".join(c.ljust(x) for c, x in zip(b, w)).rstrip() for b in body)]
    return "\n".join(out) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    out = ["# Run trend", "", f"{rep['n_runs']} run(s) in {rep['n_series']} series."]
    for s in rep["series"]:
        out += ["", f"## {s['spec']} ({s['kind']})", "",
                f"{len(s['runs'])} run(s), {s['first'] or '-'} .. {s['last'] or '-'}"
                + (" - **regression in the latest run**" if s["latest_regression"] else ""), "",
                "| metric | trend | latest |", "|---|---|---:|"]
        out += [f"| {_LABELS[m]} | `{s['sparklines'][m]}` | {_v(s['latest'].get(m))} |" for m in METRICS]
        out += ["", "| " + " | ".join(_cols()) + " |", "|" + "---|" * len(_cols())]
        out += ["| " + " | ".join(c.replace("|", "\\|") for c in _row_cells(r)) + " |" for r in s["runs"]]
    return "\n".join(out) + "\n"


def cmd_trend(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features.runs_list import collect, parse_since
    from ariadne.guard.policy import redact
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    fc = feature_config(cfg, FEATURE["name"], DEFAULTS)
    opts = {"recall_tol": float(args.recall_tol if args.recall_tol is not None else fc["recall_tol"]),
            "time_ratio": float(args.time_ratio if args.time_ratio is not None else fc["time_ratio"]),
            "min_time_s": float(fc["min_time_s"])}
    if not all(math.isfinite(v) and v >= 0 for v in opts.values()):
        raise ValueError("--recall-tol, --time-ratio and min_time_s must be finite and >= 0")
    fmt = args.format or str(fc["format"])
    if fmt not in ("json", "text", "md"):
        raise ValueError(f"format must be json, text or md, got {fmt!r}")
    root = (args.dir or out_dir(cfg)).expanduser().resolve()
    rep = build(collect(root), spec=args.spec, kind=args.kind, since=parse_since(args.since),
                last=args.last or 0, opts=opts)
    rep = {"root": str(root), **rep}
    if fmt == "text":
        text = redact(render_text(rep))
    elif fmt == "md":
        text = redact(render_md(rep))
    else:
        text = json.dumps(rep, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        from ariadne.features._plan_ops_io import RUN_ARTIFACTS, is_run_dir

        out = args.out.expanduser().resolve()
        if out.is_dir() or out.name in RUN_ARTIFACTS or is_run_dir(out.parent):
            raise ValueError(f"--out must be a file outside run directories, not {out}")
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 1 if args.fail_on_regression and rep["any_latest_regression"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("trend", help="time series over runs: sparklines, deltas vs previous run, regression flags",
                       description="Recall, precision, sites, time and rollbacks over runs, per spec and kind.")
    p.add_argument("--dir", type=Path, default=None, help="run root to scan (default: config report.out_dir)")
    p.add_argument("--spec", default=None, help="only runs of this spec id (shell glob allowed)")
    p.add_argument("--kind", choices=("plan", "migrate"), default=None, help="only dry runs or only migrations")
    p.add_argument("--since", default=None, help="only runs started at/after this date (YYYY-MM-DD[THH:MM])")
    p.add_argument("--last", type=int, default=None, help="show only the newest N runs of each series")
    p.add_argument("--recall-tol", type=float, default=None, help="recall/precision drop that counts (default 0.01)")
    p.add_argument("--time-ratio", type=float, default=None, help="relative slow-down that counts (default 0.25)")
    p.add_argument("--fail-on-regression", action="store_true", help="exit 1 if a series' latest run regressed")
    p.add_argument("--format", choices=("json", "text", "md"), default=None, help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_trend)
