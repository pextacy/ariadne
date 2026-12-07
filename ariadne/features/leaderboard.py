"""Leaderboard of runs: rank run directories by one metric with deterministic tie-breakers, per spec.

Usage::

    ariadne leaderboard                                   # JSON, ranked by sites F1, one board per spec
    ariadne leaderboard --metric recall --format text
    ariadne leaderboard --metric time --kind migrate --top 3 --format md
    ariadne leaderboard --metric kept_ratio --no-group --include-failed
    ariadne leaderboard --spec 'requests-*' --since 2026-12-04 --dir /path/to/runs

Runs are discovered with the ``runs`` feature (``runs_list.collect``) and their quality read like
``ariadne stats`` (``run_stats.run_facts``). Metrics:

    f1                    harmonic mean of confirmed-site recall and precision (default)
    recall / precision    confirmed sites vs ground truth (eval.json ``sites``)
    retrieval_recall / retrieval_precision   retrieved chunks (eval.json ``retrieval``)
    time                  ``total_s``, lower is better
    kept_ratio            kept / (kept + rolled back) batches (migrate runs only)

Order: the chosen metric, then the tie-breakers f1, recall, precision, retrieval recall, retrieval
precision (descending) and time (ascending); runs equal on all of them share a rank (1, 2, 2, 4) and are listed by name. Runs
whose status is not ``ok`` are left out unless ``--include-failed``; runs without a value for the
metric are listed after the ranked ones with ``rank: null``. Boards are per spec unless
``--no-group``; ``--top N`` cuts each board after rank N. Plan (dry) runs skip the act stage, so
compare times with ``--kind migrate`` or ``--kind plan``.

Read-only; ``--out`` is the only write. Exit codes: 0 ok (also when nothing matches), 2 bad input.
Config (``features.leaderboard``, optional): ``metric`` (f1), ``format`` (json), ``top`` (0 = all).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "leaderboard",
    "summary": "rank runs by f1/recall/precision/retrieval/time/kept ratio with tie-breakers, one board per spec "
               "(json|text|md)",
    "commands": ["leaderboard"],
}

DEFAULTS: dict[str, Any] = {"metric": "f1", "format": "json", "top": 0}
METRICS: tuple[str, ...] = ("f1", "recall", "precision", "retrieval_recall", "retrieval_precision", "time",
                            "kept_ratio")
LOWER_IS_BETTER = frozenset({"time"})
TIEBREAK: tuple[str, ...] = ("f1", "recall", "precision", "retrieval_recall", "retrieval_precision", "time")


def _finite(v: float | None) -> float | None:
    return v if v is not None and math.isfinite(v) else None


def entry(row: Any) -> dict[str, Any]:
    """Leaderboard values of one ``RunRow``; NaN / infinite values in run files count as missing."""
    from ariadne.features._bench_render import f1
    from ariadne.features.run_stats import run_facts

    q = {k: _finite(v) for k, v in run_facts(row)["quality"].items()}
    kept, rb = row.kept, row.rolled_back
    kept_ratio = round(kept / (kept + rb), 4) if row.dry_run is False and kept is not None and rb is not None \
        and kept + rb > 0 else None
    return {"name": row.name, "spec": row.spec or "(unknown)", "date": row.date, "status": row.status,
            "kind": {True: "plan", False: "migrate"}.get(row.dry_run, "unknown"), "sie_mode": row.sie_mode,
            "planner": row.planner, "f1": f1(q.get("recall"), q.get("precision")),
            "recall": q.get("recall"), "precision": q.get("precision"),
            "retrieval_recall": q.get("retrieval_recall"), "retrieval_precision": q.get("retrieval_precision"),
            "time": _finite(row.total_s), "kept_ratio": kept_ratio, "n_sites": row.n_sites, "kept": kept,
            "rolled_back": rb}


def _key(e: dict[str, Any], metric: str) -> tuple[float, ...]:
    def part(m: str) -> float:
        v = e.get(m)
        if v is None:
            return float("inf")
        return float(v) if m in LOWER_IS_BETTER else -float(v)

    return tuple(part(m) for m in (metric, *[t for t in TIEBREAK if t != metric]))


def rank_board(entries: list[dict[str, Any]], metric: str, top: int = 0) -> list[dict[str, Any]]:
    """Entries ordered with competition ranks; entries without the metric last with ``rank: None``."""
    if metric not in METRICS:
        raise ValueError(f"--metric must be one of {', '.join(METRICS)}, got {metric!r}")
    have = sorted((e for e in entries if e.get(metric) is not None), key=lambda e: (_key(e, metric), e["name"]))
    missing = sorted((e for e in entries if e.get(metric) is None), key=lambda e: e["name"])
    out: list[dict[str, Any]] = []
    prev_key, rank = None, 0
    for i, e in enumerate(have, start=1):
        k = _key(e, metric)
        if k != prev_key:
            rank, prev_key = i, k
        if top and rank > top:
            break
        out.append({"rank": rank, **e})
    out += [{"rank": None, **e} for e in missing]
    return out


def build(rows: list[Any], *, metric: str = "f1", group: bool = True, spec: str | None = None,
          kind: str | None = None, since: float | None = None, include_failed: bool = False,
          top: int = 0) -> dict[str, Any]:
    if metric not in METRICS:
        raise ValueError(f"--metric must be one of {', '.join(METRICS)}, got {metric!r}")
    if top < 0:
        raise ValueError(f"--top must be >= 0, got {top}")
    entries = []
    excluded = 0
    for row in rows:
        if spec and not (row.spec and fnmatch.fnmatchcase(row.spec, spec)):
            continue
        if kind and {True: "plan", False: "migrate"}.get(row.dry_run) != kind:
            continue
        if since is not None and (row.ts is None or row.ts < since):
            continue
        if row.status != "ok" and not include_failed:
            excluded += 1
            continue
        entries.append(entry(row))
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        groups.setdefault(e["spec"] if group else "(all)", []).append(e)
    boards = [{"spec": name, "n_runs": len(es), "entries": rank_board(es, metric, top)}
              for name, es in sorted(groups.items())]
    for b in boards:
        leader = b["entries"][0] if b["entries"] and b["entries"][0]["rank"] == 1 else None
        b["leader"] = {"name": leader["name"], metric: leader[metric]} if leader else None
    return {"metric": metric, "direction": "asc" if metric in LOWER_IS_BETTER else "desc",
            "tiebreakers": [t for t in TIEBREAK if t != metric], "grouped_by": "spec" if group else None,
            "filters": {"spec": spec, "kind": kind, "include_failed": include_failed, "top": top or None},
            "n_runs": len(entries), "excluded_not_ok": excluded, "boards": boards}


COLUMNS: tuple[tuple[str, str], ...] = (("rank", "#"), ("name", "run"), ("kind", "kind"), ("f1", "F1"),
                                        ("recall", "recall"), ("precision", "prec"),
                                        ("retrieval_recall", "retr R"), ("retrieval_precision", "retr P"),
                                        ("time", "time s"), ("kept_ratio", "kept%"), ("status", "status"))


def _cell(e: dict[str, Any], col: str) -> str:
    v = e.get(col)
    if v is None:
        return "-"
    if col == "time":
        return f"{v:.1f}"
    if col == "kept_ratio":
        return f"{v * 100:.0f}%"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def render_text(rep: dict[str, Any]) -> str:
    out = [f"leaderboard by {rep['metric']} ({rep['direction']}; ties: {', '.join(rep['tiebreakers'])}); "
           f"{rep['n_runs']} run(s)" + (f", {rep['excluded_not_ok']} not-ok run(s) left out" if rep["excluded_not_ok"] else "")]
    for b in rep["boards"]:
        body = [[_cell(e, c) for c, _ in COLUMNS] for e in b["entries"]]
        head = [h for _, h in COLUMNS]
        w = [max(len(h), *(len(r[i]) for r in body)) if body else len(h) for i, h in enumerate(head)]
        out += ["", f"== {b['spec']} ({b['n_runs']} run(s))",
                "  ".join(h.ljust(x) for h, x in zip(head, w)).rstrip(),
                *("  ".join(c.ljust(x) for c, x in zip(r, w)).rstrip() for r in body)]
    return "\n".join(out) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    out = [f"# Leaderboard: {rep['metric']}", "",
           f"Ranked by `{rep['metric']}` ({rep['direction']}), ties broken by {', '.join(rep['tiebreakers'])}; "
           f"{rep['n_runs']} run(s)."]
    for b in rep["boards"]:
        out += ["", f"## {b['spec']}", "", "| " + " | ".join(h for _, h in COLUMNS) + " |",
                "|" + "---|" * len(COLUMNS)]
        for e in b["entries"]:
            cells = [_cell(e, c).replace("|", "\\|") for c, _ in COLUMNS]
            if e["rank"] == 1:
                cells[1] = f"**{cells[1]}**"
            out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def cmd_leaderboard(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features.runs_list import collect, parse_since
    from ariadne.guard.policy import redact
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    fc = feature_config(cfg, FEATURE["name"], DEFAULTS)
    fmt = args.format or str(fc["format"])
    if fmt not in ("json", "text", "md"):
        raise ValueError(f"format must be json, text or md, got {fmt!r}")
    root = (args.dir or out_dir(cfg)).expanduser().resolve()
    rep = build(collect(root), metric=args.metric or str(fc["metric"]), group=not args.no_group, spec=args.spec,
                kind=args.kind, since=parse_since(args.since), include_failed=args.include_failed,
                top=args.top if args.top is not None else int(fc["top"]))
    rep = {"root": str(root), **rep}
    text = {"text": lambda r: redact(render_text(r)), "md": lambda r: redact(render_md(r))}.get(
        fmt, lambda r: json.dumps(r, indent=2) + "\n")(rep)
    if args.out:
        from ariadne.features._plan_ops_io import RUN_ARTIFACTS, is_run_dir

        out = args.out.expanduser().resolve()
        if out.is_dir() or out.name in RUN_ARTIFACTS or is_run_dir(out.parent):
            raise ValueError(f"--out must be a file outside run directories, not {out}")
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("leaderboard", help="rank runs by a metric (f1, recall, precision, time, kept ratio) per spec",
                       description="Rank run directories by one metric with deterministic tie-breakers.")
    p.add_argument("--metric", choices=METRICS, default=None, help="ranking metric (default f1)")
    p.add_argument("--dir", type=Path, default=None, help="run root to scan (default: config report.out_dir)")
    p.add_argument("--spec", default=None, help="only runs of this spec id (shell glob allowed)")
    p.add_argument("--kind", choices=("plan", "migrate"), default=None, help="only dry runs or only migrations")
    p.add_argument("--since", default=None, help="only runs started at/after this date (YYYY-MM-DD[THH:MM])")
    p.add_argument("--top", type=int, default=None, help="keep ranks <= N per board (default all)")
    p.add_argument("--no-group", action="store_true", help="one board over all specs instead of one per spec")
    p.add_argument("--include-failed", action="store_true", help="also rank runs whose status is not ok")
    p.add_argument("--format", choices=("json", "text", "md"), default=None, help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_leaderboard)
