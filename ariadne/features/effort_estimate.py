"""Migration effort estimate: minutes per site, per batch and in total, with review time and a range.

Usage::

    python -m ariadne estimate --run runs/<run>                      # sites.json + plan.json batches
    python -m ariadne estimate --repo path/to/clone --spec specs/requests-to-httpx.json   # fresh scan
    python -m ariadne estimate --run RUN --remaining --format md     # only sites not yet applied

Model (every number is configurable under ``features.estimate``)::

    site minutes   = base_minutes[risk] x complexity factor x product(tag_weights of the site's tags)
    complexity     = min(complexity_cap, 1 + complexity_per_point x (cyclomatic - 1)) of the
                     innermost enclosing function (1 at module level and for non-Python files)
    batch minutes  = sum of its site minutes + batch_overhead_minutes (run the test gate, read it)
    review minutes = review_fraction[risk] x site minutes, + review_batch_minutes per batch
    range          = each site's work + review minutes x (1 -/+ uncertainty[risk]), plus the fixed
                     per-batch overheads

A fresh scan (``--repo`` + ``--spec``) classifies sites with the pipeline's offline keyword heuristic
and proposes batches with ``plan.risk.make_batches``. Sites of a run that are in no batch are
estimated as one extra ``unbatched`` group. ``--remaining`` drops sites whose status is ``applied``.
Confidence is ``high`` / ``medium`` / ``low`` from the minutes-weighted mean uncertainty
(< 0.3, < 0.5, else). Output is JSON on stdout or Markdown with ``--format md``; ``--out`` writes a
copy (the only write). Exit codes: 0 ok, 2 bad input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "estimate",
    "summary": "migration effort estimate: minutes per site (risk x complexity x auth/money tags), per batch, "
               "review time, total with a low/high range; json|md",
    "commands": ["estimate"],
}

RISKS = ("low", "medium", "high")

DEFAULTS: dict[str, Any] = {
    "base_minutes": {"low": 5.0, "medium": 15.0, "high": 45.0},
    "complexity_per_point": 0.04,
    "complexity_cap": 2.0,
    "tag_weights": {"touches-auth": 1.5, "touches-money": 1.75, "touches-io": 1.1, "touches-tests": 0.8},
    "batch_overhead_minutes": 5.0,
    "review_fraction": {"low": 0.2, "medium": 0.35, "high": 0.6},
    "review_batch_minutes": 5.0,
    "uncertainty": {"low": 0.2, "medium": 0.4, "high": 0.8},
    "hours_per_day": 6.0,
}


def _number_map(opts: dict[str, Any], key: str, keys: tuple[str, ...] | None, lo: float, hi: float | None) -> None:
    merged = {**DEFAULTS[key], **(opts.get(key) or {})}
    for k, v in merged.items():
        if keys is not None and k not in keys:
            raise ValueError(f"features.estimate.{key}: unknown key {k!r} (use {', '.join(keys)})")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < lo or (hi is not None and v > hi):
            bound = f"between {lo} and {hi}" if hi is not None else f">= {lo}"
            raise ValueError(f"features.estimate.{key}.{k} must be a number {bound}, got {v!r}")
    opts[key] = {k: float(v) for k, v in merged.items()}


def options(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Feature config overlaid on the defaults, validated (maps are merged key by key)."""
    from ariadne.features import feature_config

    opts = feature_config(cfg, "estimate", DEFAULTS)
    _number_map(opts, "base_minutes", RISKS, 0, None)
    _number_map(opts, "tag_weights", None, 0, None)
    _number_map(opts, "review_fraction", RISKS, 0, None)
    _number_map(opts, "uncertainty", RISKS, 0, 1)
    for key in ("complexity_per_point", "complexity_cap", "batch_overhead_minutes", "review_batch_minutes",
                "hours_per_day"):
        v = opts[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise ValueError(f"features.estimate.{key} must be a number >= 0, got {v!r}")
        opts[key] = float(v)
    if opts["complexity_cap"] < 1 or opts["hours_per_day"] <= 0:
        raise ValueError("features.estimate.complexity_cap must be >= 1 and hours_per_day > 0")
    return opts


def complexity_factor(cc: int | None, opts: dict[str, Any]) -> float:
    if not cc or cc <= 1:
        return 1.0
    return min(opts["complexity_cap"], 1 + opts["complexity_per_point"] * (cc - 1))


def estimate_site(site: dict[str, Any], cc: int | None, opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._churn_hotspots_sites import site_id, site_risk

    risk = site_risk(site)
    tags = [str(t) for t in site.get("tags") or []]
    tag_factor = 1.0
    for t in tags:
        tag_factor *= opts["tag_weights"].get(t, 1.0)
    cx = complexity_factor(cc, opts)
    minutes = opts["base_minutes"][risk] * cx * tag_factor
    review = minutes * opts["review_fraction"][risk]
    u = opts["uncertainty"][risk]
    return {
        "id": site_id(site), "path": str(site["path"]), "line": int(site["line"]), "risk": risk,
        "tags": tags, "status": str(site.get("status") or ""), "cyclomatic": cc,
        "complexity_factor": round(cx, 3), "tag_factor": round(tag_factor, 3),
        "minutes": round(minutes, 2), "review_minutes": round(review, 2),
        "low": round((minutes + review) * (1 - u), 2), "high": round((minutes + review) * (1 + u), 2),
    }


def _sum(rows: list[dict[str, Any]], key: str) -> float:
    return sum(r[key] for r in rows)


def estimate_batch(bid: str, risk: str, status: str, rows: list[dict[str, Any]], opts: dict[str, Any]) -> dict[str, Any]:
    """Batch totals; the fixed overheads (test gate, batch review) are outside the uncertainty range."""
    fixed = opts["batch_overhead_minutes"] + opts["review_batch_minutes"]
    work = _sum(rows, "minutes") + opts["batch_overhead_minutes"]
    review = _sum(rows, "review_minutes") + opts["review_batch_minutes"]
    return {
        "id": bid, "risk": risk, "status": status, "n_sites": len(rows),
        "work_minutes": round(work, 1), "review_minutes": round(review, 1), "total_minutes": round(work + review, 1),
        "low_minutes": round(_sum(rows, "low") + fixed, 1), "high_minutes": round(_sum(rows, "high") + fixed, 1),
        "site_ids": [r["id"] for r in rows],
    }


def _confidence(rows: list[dict[str, Any]], opts: dict[str, Any]) -> tuple[str, float]:
    total = _sum(rows, "minutes")
    if not total:
        return "high", 0.0
    u = sum(r["minutes"] * opts["uncertainty"][r["risk"]] for r in rows) / total
    return ("high" if u < 0.3 else "medium" if u < 0.5 else "low"), round(u, 3)


def _hours(minutes: float) -> float:
    return round(minutes / 60.0, 2)


def build_report(cfg: dict[str, Any], run: Path | None, repo: Path | None, spec: Path | None,
                 opts: dict[str, Any], remaining: bool) -> dict[str, Any]:
    from ariadne.features._churn_hotspots_sites import enclosing_functions, load_site_set, site_id

    ss = load_site_set(cfg, run, repo, spec, need_repo=False)
    sites = [s for s in ss.sites if not (remaining and s.get("status") == "applied")]
    funcs = enclosing_functions(ss.repo, sites) if ss.repo is not None else {}
    rows = []
    for s in sites:
        fm = funcs.get(site_id(s))
        rows.append(estimate_site(s, fm.cyclomatic if fm else None, opts))
    by_id = {r["id"]: r for r in rows}
    batches, batched = [], set()
    for b in ss.batches:
        mine = [by_id[i] for i in b["site_ids"] if i in by_id and i not in batched]
        if mine:
            batched.update(r["id"] for r in mine)
            batches.append(estimate_batch(b["id"], b["risk"], b["status"], mine, opts))
    loose = [r for r in rows if r["id"] not in batched]
    if loose:
        batches.append(estimate_batch("unbatched", "mixed", "", loose, opts))
    work, review = _sum(batches, "work_minutes"), _sum(batches, "review_minutes")
    lo, hi = _sum(batches, "low_minutes"), _sum(batches, "high_minutes")
    label, u = _confidence(rows, opts)
    notes = list(ss.notes)
    if ss.repo is None:
        notes.append("repo not found: complexity factors are 1.0")
    by_risk = {lvl: {"sites": sum(r["risk"] == lvl for r in rows),
                     "minutes": round(sum(r["minutes"] for r in rows if r["risk"] == lvl), 1)} for lvl in RISKS}
    return {
        "repo": str(ss.repo) if ss.repo else None, "run": str(ss.run_dir) if ss.run_dir else None,
        "source": ss.source, "spec": ss.spec_id, "remaining_only": remaining,
        "n_sites": len(rows), "n_batches": len(batches), "notes": notes,
        "total": {
            "work_minutes": round(work, 1), "review_minutes": round(review, 1),
            "total_minutes": round(work + review, 1), "total_hours": _hours(work + review),
            "low_hours": _hours(lo), "high_hours": _hours(hi),
            "days": round((work + review) / 60.0 / opts["hours_per_day"], 2),
            "confidence": label, "mean_uncertainty": u,
        },
        "by_risk": by_risk,
        "batches": batches,
        "sites": sorted(rows, key=lambda r: (-r["minutes"], r["path"], r["line"])),
        "weights": {k: opts[k] for k in DEFAULTS},
    }


def to_markdown(report: dict[str, Any]) -> str:
    t = report["total"]
    scope = "not yet applied" if report["remaining_only"] else "all statuses"
    out = [f"# Effort estimate: {report['spec'] or 'sites'}", "",
           f"- {report['n_sites']} sites ({scope}) in {report['n_batches']} batch(es), from a {report['source']}",
           f"- **{t['total_hours']} h** ({t['work_minutes']:.0f} min work + {t['review_minutes']:.0f} min review), "
           f"range {t['low_hours']}-{t['high_hours']} h, about {t['days']} day(s); confidence {t['confidence']}",
           "", "| batch | risk | status | sites | work min | review min | range min |",
           "|---|---|---|---|---|---|---|"]
    for b in report["batches"]:
        out.append(f"| {b['id']} | {b['risk']} | {b['status'] or '-'} | {b['n_sites']} | {b['work_minutes']:.0f} "
                   f"| {b['review_minutes']:.0f} | {b['low_minutes']:.0f}-{b['high_minutes']:.0f} |")
    out += ["", "## Costliest sites", "", "| site | risk | tags | cyclomatic | minutes |", "|---|---|---|---|---|"]
    for r in report["sites"][:10]:
        out.append(f"| `{r['path']}:{r['line']}` | {r['risk']} | {', '.join(r['tags']) or '-'} "
                   f"| {r['cyclomatic'] or '-'} | {r['minutes']:.1f} |")
    if report["notes"]:
        out += ["", *[f"_{n}_" for n in report["notes"]]]
    return "\n".join(out)


def cmd_estimate(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit

    cfg = _config(args)
    report = build_report(cfg, args.run, args.repo, args.spec, options(cfg), args.remaining)
    text = to_markdown(report) if args.format == "md" else json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.format == "md":
        print(text)
    else:
        _emit(report)
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("estimate", help="estimate migration effort per site/batch with review time and a range")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, default=None, help="run dir (sites.json, plan.json batches)")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON: scan --repo for sites instead of a run")
    p.add_argument("--remaining", action="store_true", help="only sites whose status is not 'applied'")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.set_defaults(func=cmd_estimate)
