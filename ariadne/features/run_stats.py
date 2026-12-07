"""Aggregate statistics over every run in the runs directory.

Usage::

    ariadne stats                                    # JSON over report.out_dir (runs/)
    ariadne stats --format md                        # markdown tables
    ariadne stats --since 2026-12-04 --spec 'requests-*' --dir /path/to/runs

Runs are discovered and summarised with the ``runs`` feature (``runs_list.collect``), so
crashed runs without ``summary.json`` still count. On top of that, each run's
``eval.json`` (precision), ``sites.json`` (risk levels) and ``summary.json`` timings (else
the ``pipeline.stage`` events) are read. All files are read-only.

Reported overall and per spec:

* runs: total, migrate vs plan (dry) runs, status counts, ``success_rate`` (share of runs
  whose status is ``ok``);
* batches: kept / rolled back / skipped totals, ``rollback_rate`` (rolled back / (kept +
  rolled back)) and ``runs_with_rollback_rate`` (share of migrate runs with >= 1 rollback);
* quality: mean / median / min / max of confirmed-site recall and precision, and of
  retrieval recall and precision;
* risk: sites per risk level (total and mean per run);
* stages: mean / median seconds per pipeline stage, and of ``total_s``;
* mix: planner modes and SIE modes (counts);
* errors: error messages (redacted, digits collapsed) with their frequency and runs.

``--since`` takes ``YYYY-MM-DD`` or an ISO date-time; ``--spec`` an exact id or a shell glob.
Exit codes: 0 ok (also when no run matches), 2 bad input.
Config (``features.stats``, optional): ``format`` (``json`` | ``md``), ``top_errors``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ariadne.features._shared import ratio as _rate, read_json_or_none as _load

if TYPE_CHECKING:
    from ariadne.features.runs_list import RunRow

FEATURE = {
    "name": "stats",
    "summary": "aggregate stats over all runs: success/rollback rates, recall/precision, risk, stage times, "
               "planner/SIE mix, errors",
    "commands": ["stats"],
}

DEFAULTS: dict[str, Any] = {"format": "json", "top_errors": 10}

RISKS: tuple[str, ...] = ("low", "medium", "high")
QUALITY_KEYS: tuple[tuple[str, str, str], ...] = (
    ("recall", "sites", "recall"), ("precision", "sites", "precision"),
    ("retrieval_recall", "retrieval", "recall"), ("retrieval_precision", "retrieval", "precision"),
)
_DIGITS = re.compile(r"\d+")
_ERROR_CHARS = 160


def _num(v: Any) -> float | None:
    """A finite real number, else None (bools, NaN and +/-Infinity from JSON are unknown)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _quality(run_dir: Path, row: RunRow) -> dict[str, float | None]:
    ev = _load(run_dir / "eval.json")
    ev = ev if isinstance(ev, dict) else {}
    out: dict[str, float | None] = {}
    for key, section, metric in QUALITY_KEYS:
        part = ev.get(section)
        out[key] = _num(part.get(metric)) if isinstance(part, dict) else None
    out["recall"] = out["recall"] if out["recall"] is not None else row.recall
    if out["retrieval_recall"] is None:
        out["retrieval_recall"] = row.retrieval_recall
    return out


def _risk_counts(run_dir: Path) -> dict[str, int] | None:
    sites = _load(run_dir / "sites.json")
    if not isinstance(sites, list):
        return None
    counts = Counter(s.get("risk") for s in sites if isinstance(s, dict))
    return {r: counts.get(r, 0) for r in RISKS}


def _stage_seconds(run_dir: Path) -> dict[str, float]:
    """Stage -> seconds from summary.json ``timings``, else from ``pipeline.stage`` events."""
    summary = _load(run_dir / "summary.json")
    timings = summary.get("timings") if isinstance(summary, dict) else None
    if isinstance(timings, dict) and timings:
        return {k: v for k, val in timings.items() if (v := _num(val)) is not None}
    out: dict[str, float] = {}
    try:
        lines = (run_dir / "events.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and rec.get("event") == "pipeline.stage" and isinstance(rec.get("stage"), str):
            secs = _num(rec.get("seconds"))
            if secs is not None:
                out[rec["stage"]] = secs
    return out


def run_facts(row: RunRow) -> dict[str, Any]:
    """Everything ``stats`` aggregates about one run."""
    run_dir = Path(row.path)
    return {"name": row.name, "spec": row.spec or "(unknown)", "status": row.status, "dry_run": row.dry_run,
            "planner": row.planner, "sie_mode": row.sie_mode, "kept": row.kept or 0,
            "rolled_back": row.rolled_back or 0, "skipped": row.skipped or 0, "total_s": row.total_s,
            "error": row.error, "quality": _quality(run_dir, row), "risk": _risk_counts(run_dir),
            "stages": _stage_seconds(run_dir)}


def describe(values: list[float]) -> dict[str, Any]:
    """n, mean, median, min and max of ``values`` (None fields when empty)."""
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(values), "mean": round(statistics.fmean(values), 4),
            "median": round(statistics.median(values), 4), "min": round(min(values), 4),
            "max": round(max(values), 4)}


def normalise_error(text: str) -> str:
    """Error text grouped across runs: redacted, one line, digits collapsed to ``N``, truncated."""
    from ariadne.guard.policy import redact

    s = _DIGITS.sub("N", " ".join(redact(text).split()))
    return s if len(s) <= _ERROR_CHARS else s[: _ERROR_CHARS - 3] + "..."


def aggregate(facts: list[dict[str, Any]], top_errors: int = 10) -> dict[str, Any]:
    """Aggregate statistics over the given run facts."""
    migrate = [f for f in facts if f["dry_run"] is False]
    kept = sum(f["kept"] for f in facts)
    rolled = sum(f["rolled_back"] for f in facts)
    with_rb = sum(1 for f in migrate if f["rolled_back"] > 0)
    risk_runs = [f["risk"] for f in facts if f["risk"] is not None]
    stage_names = sorted({s for f in facts for s in f["stages"]})
    errors: dict[str, list[str]] = {}
    for f in facts:
        if f["error"]:
            errors.setdefault(normalise_error(f["error"]), []).append(f["name"])
    return {
        "n_runs": len(facts),
        "n_migrate": len(migrate),
        "n_plan": sum(1 for f in facts if f["dry_run"] is True),
        "status_counts": dict(Counter(f["status"] for f in facts)),
        "success_rate": _rate(sum(f["status"] == "ok" for f in facts), len(facts)),
        "batches": {"kept": kept, "rolled_back": rolled, "skipped": sum(f["skipped"] for f in facts)},
        "rollback_rate": _rate(rolled, kept + rolled),
        "runs_with_rollback_rate": _rate(with_rb, len(migrate)),
        "quality": {key: describe([v for f in facts if (v := f["quality"][key]) is not None])
                    for key, _, _ in QUALITY_KEYS},
        "sites_per_risk": {r: {"total": sum(c[r] for c in risk_runs),
                               "mean": round(statistics.fmean(c[r] for c in risk_runs), 2) if risk_runs else None}
                           for r in RISKS},
        "stage_seconds": {s: describe([f["stages"][s] for f in facts if s in f["stages"]]) for s in stage_names},
        "total_s": describe([f["total_s"] for f in facts if f["total_s"] is not None]),
        "planner_mix": dict(Counter(f["planner"] or "(unknown)" for f in facts).most_common()),
        "sie_mode_mix": dict(Counter(f["sie_mode"] or "(unknown)" for f in facts).most_common()),
        "errors": [{"error": e, "count": len(runs), "runs": runs}
                   for e, runs in sorted(errors.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:top_errors]],
    }


def build_stats(rows: list[RunRow], *, spec: str | None, since: float | None, top_errors: int) -> dict[str, Any]:
    """Filter ``rows`` and aggregate them overall and per spec."""
    from ariadne.features.runs_list import Query, select

    chosen = select(rows, Query(spec=spec, since=since))
    facts = [run_facts(r) for r in chosen]
    by_spec: dict[str, list[dict[str, Any]]] = {}
    for f in facts:
        by_spec.setdefault(f["spec"], []).append(f)
    return {"n_runs_found": len(rows), "overall": aggregate(facts, top_errors),
            "by_spec": {s: aggregate(fs, top_errors) for s, fs in sorted(by_spec.items())},
            "runs": [f["name"] for f in facts]}


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v).replace("|", "\\|")


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.1f}%"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(_fmt(c) if not isinstance(c, str) else c.replace("|", "\\|") for c in r) + " |"
              for r in rows]
    return lines


def _section(title: str, agg: dict[str, Any]) -> list[str]:
    q, b = agg["quality"], agg["batches"]
    out = [f"## {title}", "",
           f"- runs: {agg['n_runs']} ({agg['n_migrate']} migrate, {agg['n_plan']} plan); "
           f"status: {', '.join(f'{k} {v}' for k, v in sorted(agg['status_counts'].items())) or '-'}",
           f"- success rate: {_pct(agg['success_rate'])}; rollback rate: {_pct(agg['rollback_rate'])} "
           f"(kept {b['kept']}, rolled back {b['rolled_back']}, skipped {b['skipped']}); "
           f"migrate runs with a rollback: {_pct(agg['runs_with_rollback_rate'])}",
           f"- planner: {', '.join(f'{k} {v}' for k, v in agg['planner_mix'].items()) or '-'}; "
           f"SIE: {', '.join(f'{k} {v}' for k, v in agg['sie_mode_mix'].items()) or '-'}", ""]
    out += _table(["metric", "n", "mean", "median", "min", "max"],
                  [[k, q[k]["n"], q[k]["mean"], q[k]["median"], q[k]["min"], q[k]["max"]] for k in q])
    out += [""] + _table(["risk", "sites", "mean / run"],
                         [[r, v["total"], v["mean"]] for r, v in agg["sites_per_risk"].items()])
    stages = {**agg["stage_seconds"], "total": agg["total_s"]}
    out += [""] + _table(["stage", "n", "mean s", "median s", "max s"],
                         [[s, d["n"], d["mean"], d["median"], d["max"]] for s, d in stages.items()])
    if agg["errors"]:
        out += [""] + _table(["count", "error", "runs"],
                             [[e["count"], e["error"], ", ".join(e["runs"])] for e in agg["errors"]])
    return out + [""]


def to_markdown(stats: dict[str, Any], root: Path) -> str:
    from ariadne.guard.policy import redact

    lines = ["# Ariadne run statistics", "", f"{stats['overall']['n_runs']} of {stats['n_runs_found']} run(s) "
             f"under `{root}`", ""]
    lines += _section("Overall", stats["overall"])
    for spec, agg in stats["by_spec"].items():
        lines += _section(f"Spec `{spec}`", agg)
    return redact("\n".join(lines).rstrip() + "\n")


def cmd_stats(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features.runs_list import collect, parse_since
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    fc = feature_config(cfg, "stats", DEFAULTS)
    fmt = args.format or str(fc["format"])
    if fmt not in ("json", "md"):
        raise ValueError(f"format must be json or md, got {fmt!r}")
    top = int(fc["top_errors"])
    if top < 1:
        raise ValueError("features.stats.top_errors must be >= 1")
    root = (args.dir or out_dir(cfg)).expanduser().resolve()
    stats = build_stats(collect(root), spec=args.spec, since=parse_since(args.since), top_errors=top)
    if fmt == "md":
        print(to_markdown(stats, root), end="")
    else:
        _emit({"root": str(root), "filters": {"spec": args.spec, "since": args.since}, **stats})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("stats", help="aggregate statistics over all runs (rates, recall/precision, risk, timings)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--dir", type=Path, default=None, help="run root to scan (default: config report.out_dir)")
    p.add_argument("--since", default=None, help="only runs started at/after DATE (YYYY-MM-DD[THH:MM])")
    p.add_argument("--spec", default=None, help="only runs of this spec id (shell glob allowed)")
    p.add_argument("--format", choices=("json", "md"), default=None, help="output format (default: json)")
    p.set_defaults(func=cmd_stats)
