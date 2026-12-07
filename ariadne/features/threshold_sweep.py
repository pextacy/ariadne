"""Sweep one config key over a list of values and measure the offline eval for each.

Usage::

    ariadne sweep --repo R --spec specs/requests-to-httpx.json --key search.rerank_threshold --values 0,0.05,0.2,0.5
    ariadne sweep --repo R --spec S --key search.rerank_top_n --values 20,60,120 --format md
    ariadne sweep --repo R --spec S --key search.top_k --values 10,20,50 --truth ground_truth.json --format csv
    ariadne sweep --repo R --spec S --key index.exclude_dirs --value '[".git","tests"]' --value '[".git"]'

For every value the config gets ``KEY=VALUE`` through ``ariadne.cli.apply_overrides`` (dotted
key, VALUE parsed as JSON, else a string; ``--value`` is repeatable for values that contain
commas) and the read-only half of the pipeline runs offline: index -> search (hybrid + lexical
net, offline-planner queries) -> confirm sites. Retrieved chunks and confirmed sites are scored
with ``eval.recall.recall_report`` against ``--truth`` or the AST ground truth (computed once).

The table has, per value: retrieval and site recall/precision, site F1, candidate and site
counts and wall time. ``best`` is the value with the highest ``--metric`` (default
``sites_f1``; ties go to site F1, then retrieval precision and recall, then the earlier value). A value whose run fails is
recorded with its error and the sweep continues. A key that is not in the loaded config is
flagged (``key_known: false``): the stages may simply ignore it.

The index cache lives in a temporary directory (or ``--index-dir``), never in runs/. Read-only
for the repo; ``--out`` is the only other write. Exit codes: 0 ok, 1 every value failed, 2 bad
input. Config (``features.sweep``, optional): ``metric`` (``sites_f1``), ``max_values`` (50).
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ariadne.features._shared import md_cell_str as _md

FEATURE = {
    "name": "sweep",
    "summary": "sweep one dotted config key over values with the offline eval pipeline: recall/precision/time "
               "table and the best value (json|md|csv)",
    "commands": ["sweep"],
}

DEFAULTS: dict[str, Any] = {"metric": "sites_f1", "max_values": 50}
METRICS = ("sites_f1", "sites_recall", "sites_precision", "retrieval_recall", "retrieval_precision")
_TIEBREAK = ("sites_f1", "retrieval_precision", "retrieval_recall")  # wall time is too noisy to break ties
COLUMNS = ("value", "status", "retrieval_recall", "retrieval_precision", "sites_recall", "sites_precision",
           "sites_f1", "n_candidates", "n_sites", "seconds", "error")


def parse_values(values: str | None, value: list[str] | None) -> list[Any]:
    """``--values a,b,c`` plus repeated ``--value``; each item parsed as JSON, else kept as a string."""
    raw = [v.strip() for v in (values or "").split(",") if v.strip()] + list(value or [])
    if not raw:
        raise ValueError("give --values a,b,c and/or --value V (repeatable)")
    out: list[Any] = []
    for item in raw:
        try:
            out.append(json.loads(item))
        except json.JSONDecodeError:
            out.append(item)
    return out


def key_known(cfg: dict[str, Any], key: str) -> bool:
    node: Any = cfg
    for part in [p for p in key.split(".") if p]:
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def _override(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _f1(r: float | None, p: float | None) -> float | None:
    if r is None or p is None:
        return None
    return round(2 * r * p / (r + p), 4) if r + p else 0.0


def run_value(repo: Path, spec: Any, truth: list[tuple[str, int]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Offline index -> search -> confirm for ``cfg``; recall/precision vs ``truth`` and wall time."""
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.eval.recall import recall_report
    from ariadne.extract.extractor import confirm_sites
    from ariadne.pipeline import build_index, make_planner, retrieve

    started = time.perf_counter()
    log = EventLog(None)
    sie = SIE(cfg, log, mode="offline")
    try:
        store = build_index(repo, cfg, sie, log)
        queries = make_planner(cfg, log, "offline").expand_queries(spec)
        candidates = retrieve(store, sie, spec, queries, cfg, log)
        sites = confirm_sites(candidates, store, sie, spec, log)
    finally:
        sie.close()
    seconds = round(time.perf_counter() - started, 3)
    ret = recall_report(candidates, truth, repo=repo)
    st = recall_report(sites, truth, repo=repo)
    return {"status": "ok", "retrieval_recall": ret["recall"], "retrieval_precision": ret["precision"],
            "sites_recall": st["recall"], "sites_precision": st["precision"],
            "sites_f1": _f1(st["recall"], st["precision"]), "n_candidates": len(candidates),
            "n_sites": len(sites), "seconds": seconds}


def sweep(repo: Path, spec: Any, truth: list[tuple[str, int]], cfg: dict[str, Any], key: str,
          values: list[Any], *, metric: str = "sites_f1") -> dict[str, Any]:
    """One row per value plus the best value by ``metric``. ``cfg`` must set the index cache dir."""
    from ariadne.cli import apply_overrides
    from ariadne.guard.policy import redact

    if metric not in METRICS:
        raise ValueError(f"--metric must be one of {', '.join(METRICS)}, got {metric!r}")
    rows: list[dict[str, Any]] = []
    for value in values:
        row: dict[str, Any] = {"value": value}
        try:
            row.update(run_value(repo, spec, truth, apply_overrides(copy.deepcopy(cfg), [f"{key}={_override(value)}"])))
        except Exception as e:  # one bad value must not stop the sweep
            row.update(status="error", error=redact(f"{type(e).__name__}: {e}")[:300])
        rows.append(row)
    ok = [r for r in rows if r["status"] == "ok" and r.get(metric) is not None]
    best = max(ok, key=lambda r: (r[metric], *(r[t] for t in _TIEBREAK), -rows.index(r))) if ok else None
    return {"repo": str(repo), "spec": spec.id, "key": key, "key_known": key_known(cfg, key), "metric": metric,
            "n_truth": len(truth), "sie_mode": "offline", "rows": rows,
            "best": None if best is None else {"value": best["value"], metric: best[metric], "seconds": best["seconds"]}}


def _cell(v: Any) -> str:
    if v is None:
        return ""
    return v if isinstance(v, str) else json.dumps(v)


def render_csv(r: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    for row in r["rows"]:
        w.writerow([_cell(row.get(c)) for c in COLUMNS])
    return buf.getvalue()


def render_md(r: dict[str, Any]) -> str:
    out = [f"# Sweep `{r['key']}`: {r['spec']}", "",
           f"{len(r['rows'])} values, {r['n_truth']} truth sites, offline SIE, metric `{r['metric']}`."]
    if not r["key_known"]:
        out.append(f"> warning: `{r['key']}` is not in the loaded config; the pipeline may ignore it.")
    out += ["", "| " + " | ".join(COLUMNS[:-1]) + " |", "|" + "---|" * (len(COLUMNS) - 1)]
    for row in r["rows"]:
        cells = [_md(_cell(row.get(c))) for c in COLUMNS[:-1]]
        if row["status"] != "ok":
            cells[1] = _md(f"error: {row.get('error', '')}")
        if r["best"] is not None and row["value"] == r["best"]["value"] and row["status"] == "ok":
            cells[0] = f"**{cells[0]}**"
        out.append("| " + " | ".join(cells) + " |")
    b = r["best"]
    out += ["", f"Best: `{_cell(b['value'])}` ({r['metric']} {b[r['metric']]})" if b else "Best: none (every value failed)"]
    return "\n".join(out) + "\n"


def cmd_sweep(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._label_tool_truth import truth_for
    from ariadne.pipeline import load_spec

    cfg = _config(args)
    fcfg = feature_config(cfg, FEATURE["name"], DEFAULTS)
    key = args.key.strip()
    if not key or not all(key.split(".")):
        raise ValueError(f"--key must be a dotted config key like search.rerank_top_n, got {args.key!r}")
    values = parse_values(args.values, args.value)
    if len(values) > int(fcfg["max_values"]):
        raise ValueError(f"{len(values)} values exceed max_values={fcfg['max_values']}")
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"--repo {repo} is not a directory")
    spec = load_spec(args.spec)
    truth, source = truth_for(repo, spec, args.truth)
    with tempfile.TemporaryDirectory(prefix="ariadne-sweep-") as tmp:
        run_cfg = copy.deepcopy(cfg)
        run_cfg.setdefault("index", {})["cache_dir"] = str(args.index_dir.expanduser().resolve()
                                                          if args.index_dir else Path(tmp))
        result = sweep(repo, spec, truth, run_cfg, key, values, metric=args.metric or fcfg["metric"])
    result["key_known"] = key_known(cfg, key)
    if not result["key_known"]:
        print(f"ariadne sweep: warning: {key} is not in the loaded config; the pipeline may ignore it", file=sys.stderr)
    result["truth_source"] = source
    text = {"md": render_md, "csv": render_csv}.get(args.format, lambda r: json.dumps(r, indent=2) + "\n")(result)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if result["best"] is not None else 1


def register(sub: Any) -> None:
    p = sub.add_parser(
        "sweep", help="sweep a dotted config key over values with the offline eval; table + best value",
        description="Run the offline index/search/confirm/eval pipeline once per value of --key.",
    )
    p.add_argument("--repo", type=Path, required=True, help="target repository")
    p.add_argument("--spec", type=Path, required=True, help="MigrationSpec JSON")
    p.add_argument("--truth", type=Path, default=None, help="ground-truth JSON (default: AST ground truth)")
    p.add_argument("--key", required=True, help="dotted config key, e.g. search.rerank_threshold")
    p.add_argument("--values", default=None, help="comma-separated values, each parsed as JSON (e.g. 10,20,50)")
    p.add_argument("--value", action="append", help="one value (repeatable; for values containing commas)")
    p.add_argument("--metric", choices=METRICS, default=None, help="metric that picks the best value (default sites_f1)")
    p.add_argument("--index-dir", type=Path, default=None, help="index cache dir to reuse (default: a temp dir)")
    p.add_argument("--format", choices=("json", "md", "csv"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the result here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_sweep)
