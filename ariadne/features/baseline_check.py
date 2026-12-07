"""CI gate: compare a run's metrics with a saved baseline and fail on regression.

Usage::

    ariadne baseline-check --run runs/<good-run> --baseline ci/baseline.json --save      # record
    ariadne baseline-check --run runs/<new-run> --baseline ci/baseline.json              # gate (exit 1 on regression)
    ariadne baseline-check --run R --baseline B --tolerance total_s=25% --tolerance sites_precision=0.05
    ariadne baseline-check --run R --baseline B --residue residue.json --format md

Metrics read from the run directory (any that cannot be read are left out):

    sites_recall, sites_precision          eval.json (else summary.json "eval")   higher is better
    retrieval_recall, retrieval_precision  same                                  higher is better
    kept_batch_ratio   kept / (kept + rolled_back) batches, plan.json else summary  higher is better
    rollback_count     rolled-back batches                                        lower is better
    total_s            summary.json total_s, else the pipeline.done event         lower is better
    residue_count      unexpected residue from ``ariadne residue --out`` JSON
                       (``--residue FILE``, else <run>/residue.json if present)    lower is better

A tolerance is an absolute amount (``0.02``) or a percentage of the baseline value (``25%``);
a metric regresses when it is worse than the baseline by more than its tolerance. Tolerances
come from the built-in defaults, overlaid by ``features.baseline-check.tolerances`` in config,
then by the baseline file's own ``tolerances``, then by ``--tolerance`` flags. A metric present
in the baseline but missing from the run counts as a regression (``missing``); one missing from
the baseline is reported as ``new`` and never fails.

``--save`` writes the baseline (metrics + effective tolerances) to ``--baseline`` and refuses to
replace an existing file without ``--force``. The run is only read. Exit codes: 0 no
regression (or saved), 1 regression, 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "baseline-check",
    "summary": "CI gate: compare a run's recall/precision/kept-batch ratio/rollbacks/time/residue with a saved "
               "baseline JSON under per-metric tolerances; --save records it; exit 1 on regression",
    "commands": ["baseline-check"],
}

FORMAT = "ariadne-baseline"
VERSION = 1
HIGHER_BETTER = ("sites_recall", "sites_precision", "retrieval_recall", "retrieval_precision", "kept_batch_ratio")
LOWER_BETTER = ("rollback_count", "total_s", "residue_count")
METRICS = HIGHER_BETTER + LOWER_BETTER
DEFAULTS: dict[str, Any] = {
    "tolerances": {
        "sites_recall": "0", "sites_precision": "0.02", "retrieval_recall": "0", "retrieval_precision": "0.05",
        "kept_batch_ratio": "0", "rollback_count": "0", "total_s": "50%", "residue_count": "0",
    },
}
_TOL = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(%?)\s*$")


def parse_tolerance(raw: Any) -> tuple[float, bool]:
    """(amount, is_percent) of ``"0.02"`` / ``"25%"`` / ``0.02``."""
    m = _TOL.match(str(raw)) if not isinstance(raw, bool) else None
    if m is None:
        raise ValueError(f"tolerance must be a non-negative number or percentage like 25%, got {raw!r}")
    return float(m.group(1)), m.group(2) == "%"


def _tolerance_map(raw: Any, where: str) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: tolerances must be an object")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if k not in METRICS:
            raise ValueError(f"{where}: unknown metric {k!r} (known: {', '.join(METRICS)})")
        parse_tolerance(v)
        out[k] = str(v)
    return out


def cli_tolerances(items: list[str] | None) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for item in items or []:
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"--tolerance expects METRIC=AMOUNT, got {item!r}")
        pairs[key.strip()] = val.strip()
    return _tolerance_map(pairs, "--tolerance")


def _residue_count(path: Path) -> int | None:
    from ariadne.features._label_tool_truth import read_json

    doc = read_json(path, "residue report")
    counts = doc.get("counts") if isinstance(doc, dict) else None
    value = counts.get("unexpected") if isinstance(counts, dict) else None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{path} is not an `ariadne residue` report (no counts.unexpected)")
    return value


def run_metrics(run_dir: Path, residue: Path | None = None) -> dict[str, float]:
    """Every metric (see the module docstring) that can be read from ``run_dir``."""
    from ariadne.features._run_compare_load import load_run

    run = load_run(Path(run_dir).expanduser())
    out: dict[str, float] = {}
    groups = run.metrics()
    for group in ("sites", "retrieval"):
        for m in ("recall", "precision"):
            if m in groups.get(group, {}):
                out[f"{group}_{m}"] = groups[group][m]
    outcomes = run.batch_outcomes()
    if outcomes is not None and run.complete():
        kept, rolled = outcomes.get("kept", 0), outcomes.get("rolled_back", 0)
        if not run.summary.get("dry_run"):
            out["rollback_count"] = float(rolled)
            if kept + rolled:
                out["kept_batch_ratio"] = round(kept / (kept + rolled), 4)
    total = run.total_s()
    if total is not None:
        out["total_s"] = total
    residue_file = residue or (run.path / "residue.json")
    if residue is not None or residue_file.is_file():
        out["residue_count"] = float(_residue_count(residue_file))
    return out


def compare(current: dict[str, float], baseline: dict[str, float], tolerances: dict[str, str]) -> list[dict[str, Any]]:
    """One row per metric in either side: values, delta, allowed slack and status."""
    rows = []
    for m in METRICS:
        if m not in current and m not in baseline:
            continue
        cur, base = current.get(m), baseline.get(m)
        amount, pct = parse_tolerance(tolerances.get(m, "0"))
        row: dict[str, Any] = {"metric": m, "better": "higher" if m in HIGHER_BETTER else "lower",
                               "baseline": base, "current": cur, "tolerance": tolerances.get(m, "0")}
        if base is None:
            row.update(status="new", delta=None, allowed=None)
        elif cur is None:
            row.update(status="missing", delta=None, allowed=None)
        else:
            slack = abs(base) * amount / 100 if pct else amount
            worse = (base - cur) if m in HIGHER_BETTER else (cur - base)
            row.update(delta=round(cur - base, 4), allowed=round(slack, 4),
                       status="regressed" if worse > slack + 1e-9 else ("improved" if worse < -1e-9 else "ok"))
        rows.append(row)
    return rows


def render_md(r: dict[str, Any]) -> str:
    verdict = "**PASS**" if r["ok"] else "**FAIL**"
    out = [f"# Baseline check: {verdict}", "", f"Run `{r['run']}` vs baseline `{r['baseline']}`.", "",
           "| metric | better | baseline | current | delta | allowed | status |", "|---|---|---:|---:|---:|---:|---|"]
    for row in r["rows"]:
        cells = [row["metric"], row["better"], *(("" if row[k] is None else str(row[k]))
                                                  for k in ("baseline", "current", "delta", "allowed"))]
        status = f"**{row['status']}**" if row["status"] in ("regressed", "missing") else row["status"]
        out.append("| " + " | ".join(cells + [status]) + " |")
    return "\n".join(out) + "\n"


def _render_text(r: dict[str, Any]) -> str:
    """Plain table for stderr so a CI log shows what failed even with JSON on stdout."""
    lines = [f"{'metric':<22}{'baseline':>12}{'current':>12}{'delta':>10}{'allowed':>10}  status"]
    for row in r["rows"]:
        vals = ["-" if row[k] is None else f"{row[k]:g}" for k in ("baseline", "current", "delta", "allowed")]
        lines.append(f"{row['metric']:<22}{vals[0]:>12}{vals[1]:>12}{vals[2]:>10}{vals[3]:>10}  {row['status']}")
    return "\n".join(lines)


def _load_baseline(path: Path) -> dict[str, Any]:
    from ariadne.features._label_tool_truth import read_json

    doc = read_json(path, "baseline file")
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or not isinstance(doc.get("metrics"), dict):
        raise ValueError(f"{path} is not an ariadne baseline (create one with `baseline-check --save`)")
    bad = [k for k, v in doc["metrics"].items() if k not in METRICS or isinstance(v, bool)
           or not isinstance(v, (int, float))]
    if bad:
        raise ValueError(f"{path}: bad metric(s) {', '.join(map(str, bad))}")
    return doc


def cmd_baseline_check(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    fcfg = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    tolerances = {**DEFAULTS["tolerances"], **_tolerance_map(fcfg["tolerances"], "features.baseline-check")}
    current = run_metrics(args.run, args.residue)
    path = args.baseline.expanduser().resolve()
    if args.save:
        if path.exists() and not args.force:
            raise ValueError(f"{path} already exists (use --force to replace the baseline)")
        if not current:
            raise ValueError(f"no metrics could be read from {args.run}")
        tolerances.update(cli_tolerances(args.tolerance))
        doc = {"format": FORMAT, "version": VERSION, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "run": str(Path(args.run).expanduser().resolve()), "metrics": current, "tolerances": tolerances}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        _emit({"saved": str(path), "metrics": current, "tolerances": tolerances})
        return 0
    base = _load_baseline(path)
    tolerances.update(_tolerance_map(base.get("tolerances") or {}, str(path)))
    tolerances.update(cli_tolerances(args.tolerance))
    rows = compare(current, base["metrics"], tolerances)
    failed = [r["metric"] for r in rows if r["status"] in ("regressed", "missing")]
    result = {"ok": not failed, "run": str(Path(args.run).expanduser().resolve()), "baseline": str(path),
              "baseline_run": base.get("run"), "regressions": failed, "rows": rows}
    if args.format == "md":
        print(render_md(result), end="")
    else:
        _emit(result)
        if failed:
            print(_render_text(result), file=sys.stderr)
    return 1 if failed else 0


def register(sub: Any) -> None:
    p = sub.add_parser(
        "baseline-check", help="CI gate: compare a run's metrics with a saved baseline (exit 1 on regression)",
        description="Compare recall, precision, kept-batch ratio, rollbacks, total time and residue of a run "
                    "with a baseline JSON under per-metric tolerances; --save records the baseline.",
    )
    p.add_argument("--run", type=Path, required=True, help="run directory")
    p.add_argument("--baseline", type=Path, required=True, help="baseline JSON to check against (or write with --save)")
    p.add_argument("--save", action="store_true", help="write the baseline from --run instead of checking")
    p.add_argument("--force", action="store_true", help="with --save: replace an existing baseline file")
    p.add_argument("--tolerance", action="append", metavar="METRIC=AMOUNT",
                   help="per-metric tolerance, absolute (0.02) or relative (25%%); repeatable")
    p.add_argument("--residue", type=Path, default=None,
                   help="`ariadne residue --out` JSON (default: <run>/residue.json if present)")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_baseline_check)
