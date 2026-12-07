"""Cluster a run's sites by call shape and suggest batches that keep each cluster together.

Usage::

    ariadne cluster --run runs/offline-migrate-final
    ariadne cluster --run RUN --threshold 0.6 --batch-size 8 --top 10
    ariadne cluster --run RUN --out /tmp/clusters.json      # also write the full result
    ariadne cluster --run RUN --check                       # exit 1 if the plan splits a cluster

Why: sites with the same call shape (``requests.get(_, timeout=NUM)`` everywhere) are
migrated by the same rewrite and fail for the same reason. Keeping such a cluster in one
batch means one test run proves (or rolls back) the whole pattern, and a reviewer reads
one representative instead of thirty near-copies.

How:
  1. every ``snippet`` in ``sites.json`` is normalised with Python's ``ast`` (partial lines
     are repaired, see ``_site_cluster_shape``): callee qualified names, keyword names and
     argument counts survive, literals and local variable names are masked. Non-Python
     sites (pyproject.toml...) and unparseable text use a masked regex token shape;
  2. sites with an identical shape form one group;
  3. groups whose token sets have Jaccard similarity >= ``--threshold`` are merged
     (single linkage), giving the clusters;
  4. clusters are packed into batches of at most ``--batch-size`` sites (default
     ``act.batch_size``), ordered low -> medium -> high by the cluster's worst risk. A
     cluster is never split: a cluster larger than the batch size gets its own batch,
     flagged ``oversized``; high-risk clusters get a batch each (``high_risk_solo``).

When ``plan.json`` is present the result also reports which clusters the current plan
spreads over several batches. The run directory is only read; snippets in the output
pass through ``ariadne.guard.policy.redact``.

Config (``features.site-cluster``): ``threshold`` (0.8), ``batch_size`` (null = use
``act.batch_size``), ``high_risk_solo`` (true), ``max_snippet`` (240 chars).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import read_json as _read_json

FEATURE = {
    "name": "site-cluster",
    "summary": "group a run's sites by AST call shape and suggest batches that keep each cluster together",
    "commands": ["cluster"],
}

DEFAULTS: dict[str, Any] = {"threshold": 0.8, "batch_size": None, "high_risk_solo": True, "max_snippet": 240}

RISK_ORDER = {"low": 0, "medium": 1, "high": 2}
_FACT_API_KEYS = ("api", "call", "ast_api", "ast_qualified")
_IMPORT_RE = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import\s+(.+)|import\s+(.+))$")
_PY_SUFFIXES = (".py", ".pyi", ".pyw")


def load_sites(run_dir: Path) -> list[dict[str, Any]]:
    """The run's sites (``sites.json``, a list or ``{"sites": [...]}``); ValueError when unusable."""
    if not run_dir.is_dir():
        raise ValueError(f"run directory not found: {run_dir}")
    path = run_dir / "sites.json"
    if not path.is_file():
        raise ValueError(f"{run_dir} has no sites.json")
    data = _read_json(path)
    sites = data.get("sites") if isinstance(data, dict) else data
    if not isinstance(sites, list):
        raise ValueError(f"{path}: expected a list of sites")
    out = [s for s in sites if isinstance(s, dict) and s.get("id")]
    if len(out) != len(sites):
        raise ValueError(f"{path}: every site must be an object with an 'id'")
    return out


def load_plan(run_dir: Path) -> dict[str, Any] | None:
    """``plan.json`` as a dict, or None when the run has no plan."""
    path = run_dir / "plan.json"
    if not path.is_file():
        return None
    plan = _read_json(path)
    if not isinstance(plan, dict) or not isinstance(plan.get("batches", []), list):
        raise ValueError(f"{path}: expected an object with a 'batches' list")
    return plan


def known_roots(sites: list[dict[str, Any]], plan: dict[str, Any] | None) -> frozenset[str]:
    """Names that are APIs, not variables: module roots from facts, the spec and import lines."""
    names: set[str] = set()

    def add(dotted: Any) -> None:
        if isinstance(dotted, str) and dotted.strip():
            names.add(dotted.strip().split(".")[0])

    for s in sites:
        facts = s.get("facts") if isinstance(s.get("facts"), dict) else {}
        for key in _FACT_API_KEYS:
            add(facts.get(key))
        for api in facts.get("ast_apis") or []:
            add(api)
        m = _IMPORT_RE.match(str(s.get("snippet", "")).strip())
        if m:
            add(m.group(1))
            for alias in (m.group(2) or m.group(3) or "").strip("() ").split(","):
                parts = alias.split()
                if parts:
                    add(parts[-1] if " as " in alias else parts[0])
    spec = (plan or {}).get("spec")
    spec = spec if isinstance(spec, dict) else {}
    for api in list(spec.get("source_api") or []) + list(spec.get("target_api") or []):
        add(api)
    return frozenset(n for n in names if n.isidentifier())


@dataclass
class _Group:
    """Sites sharing one exact shape."""
    shape: Any                      # _site_cluster_shape.Shape
    sites: list[dict[str, Any]] = field(default_factory=list)


def group_by_shape(sites: list[dict[str, Any]], known: frozenset[str]) -> list[_Group]:
    """Exact-shape groups, largest first (ties by shape key for a stable order)."""
    from ariadne.features._site_cluster_shape import normalise

    groups: dict[str, _Group] = {}
    for s in sites:
        python = str(s.get("path", "")).endswith(_PY_SUFFIXES)
        shape = normalise(str(s.get("snippet", "")), known, python=python)
        groups.setdefault(shape.key, _Group(shape)).sites.append(s)
    return sorted(groups.values(), key=lambda g: (-len(g.sites), g.shape.key))


def merge_groups(groups: list[_Group], threshold: float) -> list[list[_Group]]:
    """Single-linkage merge of groups whose token Jaccard is >= threshold (union-find)."""
    from ariadne.features._site_cluster_shape import jaccard

    parent = list(range(len(groups)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tokens = [g.shape.tokens() for g in groups]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            if groups[i].shape.parsed == groups[j].shape.parsed and jaccard(tokens[i], tokens[j]) >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    merged: dict[int, list[_Group]] = {}
    for i, g in enumerate(groups):
        merged.setdefault(find(i), []).append(g)
    return sorted(merged.values(), key=lambda gs: (-sum(len(g.sites) for g in gs), gs[0].shape.key))


def _risk(site: dict[str, Any]) -> str:
    """The site's risk tier; unknown or missing values count as ``medium``."""
    risk = site.get("risk")
    return risk if risk in RISK_ORDER else "medium"


def _worst_risk(sites: list[dict[str, Any]]) -> str:
    return max((_risk(s) for s in sites), key=RISK_ORDER.__getitem__, default="medium")


def _representative(group: _Group, max_len: int) -> str:
    from ariadne.guard.policy import redact

    text = Counter(str(s.get("snippet", "")).strip() for s in group.sites).most_common(1)[0][0]
    text = redact(text)
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def describe_cluster(cid: str, groups: list[_Group], site_batch: dict[str, str], max_snippet: int) -> dict[str, Any]:
    """The JSON record of one cluster."""
    sites = [s for g in groups for s in g.sites]
    calls: Counter[str] = Counter()
    keywords: Counter[str] = Counter()
    for g in groups:
        for c in g.shape.calls:
            calls[f"{c.callee}/{c.n_args}"] += len(g.sites)
            keywords.update({k: len(g.sites) for k in c.keywords})
    risk = Counter(_risk(s) for s in sites)
    batches = sorted({site_batch[str(s["id"])] for s in sites if str(s["id"]) in site_batch})
    return {
        "id": cid,
        "n_sites": len(sites),
        "shape": groups[0].shape.key,
        "shapes": [{"shape": g.shape.key, "n_sites": len(g.sites), "parsed": g.shape.parsed} for g in groups],
        "callees": [{"callee": k.rsplit("/", 1)[0], "n_args": int(k.rsplit("/", 1)[1]), "n": n}
                    for k, n in calls.most_common()],
        "keywords": dict(keywords.most_common()),
        "representative": _representative(groups[0], max_snippet),
        "files": [{"path": p, "n": n} for p, n in Counter(str(s.get("path", "")) for s in sites).most_common()],
        "risk": {r: risk.get(r, 0) for r in RISK_ORDER},
        "worst_risk": _worst_risk(sites),
        "status": dict(Counter(str(s.get("status", "pending")) for s in sites).most_common()),
        "current_batches": batches,
        "site_ids": [s["id"] for s in sites],
    }


def suggest_batches(clusters: list[dict[str, Any]], batch_size: int, *, high_risk_solo: bool = True) -> list[dict[str, Any]]:
    """Pack whole clusters into batches (first-fit decreasing per risk tier, low tier first)."""
    out: list[dict[str, Any]] = []
    for risk in RISK_ORDER:
        tier = sorted((c for c in clusters if c["worst_risk"] == risk), key=lambda c: (-c["n_sites"], c["id"]))
        bins: list[list[dict[str, Any]]] = []
        for c in tier:
            fits = c["n_sites"] <= batch_size and not (high_risk_solo and risk == "high")
            target = next((b for b in bins if fits and sum(x["n_sites"] for x in b) + c["n_sites"] <= batch_size), None)
            if target is None:
                bins.append([c])
            else:
                target.append(c)
        for b in bins:
            n = sum(c["n_sites"] for c in b)
            out.append({"id": f"b{len(out) + 1:02d}", "risk": risk, "n_sites": n,
                        "cluster_ids": [c["id"] for c in b], "oversized": n > batch_size,
                        "site_ids": [sid for c in b for sid in c["site_ids"]]})
    return out


def plan_site_batches(plan: dict[str, Any] | None) -> dict[str, str]:
    """site id -> current batch id from plan.json (empty without a plan)."""
    out: dict[str, str] = {}
    for b in (plan or {}).get("batches") or []:
        if isinstance(b, dict):
            for sid in b.get("site_ids") or []:
                out.setdefault(str(sid), str(b.get("id", "?")))
    return out


def cluster_run(run_dir: Path, *, threshold: float, batch_size: int, high_risk_solo: bool = True,
                max_snippet: int = 240) -> dict[str, Any]:
    """Cluster ``run_dir``'s sites and suggest batches; the full JSON-ready result."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"--threshold must be between 0 and 1, got {threshold}")
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}")
    sites = load_sites(run_dir)
    plan = load_plan(run_dir)
    groups = group_by_shape(sites, known_roots(sites, plan))
    site_batch = plan_site_batches(plan)
    clusters = [describe_cluster(f"c{i + 1:02d}", gs, site_batch, max_snippet)
                for i, gs in enumerate(merge_groups(groups, threshold))]
    batches = suggest_batches(clusters, batch_size, high_risk_solo=high_risk_solo)
    split = [c["id"] for c in clusters if len(c["current_batches"]) > 1]
    return {
        "run": str(run_dir),
        "threshold": threshold,
        "batch_size": batch_size,
        "n_sites": len(sites),
        "n_shapes": len(groups),
        "n_unparsed_shapes": sum(not g.shape.parsed for g in groups),
        "n_clusters": len(clusters),
        "n_singletons": sum(c["n_sites"] == 1 for c in clusters),
        "clusters": clusters,
        "suggested_batches": batches,
        "plan_comparison": None if plan is None else {
            "n_current_batches": len(plan.get("batches") or []),
            "n_suggested_batches": len(batches),
            "n_split_clusters": len(split),
            "split_clusters": split,
            "sites_not_in_plan": sum(str(s["id"]) not in site_batch for s in sites),
        },
    }


def _trim(result: dict[str, Any], top: int | None) -> dict[str, Any]:
    """Stdout view: at most ``top`` clusters, with site ids replaced by a count."""
    clusters = result["clusters"] if top is None else result["clusters"][:top]
    view = {**result, "clusters": [{k: v for k, v in c.items() if k != "site_ids"} for c in clusters],
            "suggested_batches": [{k: v for k, v in b.items() if k != "site_ids"} for b in result["suggested_batches"]]}
    if top is not None and len(result["clusters"]) > top:
        view["clusters_truncated"] = len(result["clusters"]) - top
    return view


def cmd_cluster(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    fc = feature_config(cfg, FEATURE["name"], DEFAULTS)
    threshold = float(args.threshold if args.threshold is not None else fc["threshold"])
    size = args.batch_size if args.batch_size is not None else \
        fc.get("batch_size") or (cfg.get("act") or {}).get("batch_size") or 5
    if args.top is not None and args.top < 0:
        raise ValueError("--top must be >= 0")
    result = cluster_run(args.run.resolve(), threshold=threshold, batch_size=int(size),
                         high_risk_solo=bool(fc["high_risk_solo"]), max_snippet=int(fc["max_snippet"]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    view = _trim(result, args.top)
    if args.out:
        view["out"] = str(args.out)
    _emit(view)
    comparison = result["plan_comparison"]
    return 1 if args.check and comparison and comparison["n_split_clusters"] else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("cluster", help=FEATURE["summary"], description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, required=True, help="run directory with sites.json (plan.json optional)")
    p.add_argument("--threshold", type=float, default=None,
                   help="token Jaccard needed to merge near-identical shapes, 0..1 (default 0.8; 1 = exact only)")
    p.add_argument("--batch-size", type=int, default=None, help="max sites per suggested batch (default act.batch_size)")
    p.add_argument("--top", type=int, default=None, help="print only the N largest clusters (--out keeps all)")
    p.add_argument("--out", type=Path, default=None, help="also write the full result (with site ids) to this JSON file")
    p.add_argument("--check", action="store_true", help="exit 1 when the current plan splits a cluster across batches")
    p.set_defaults(func=cmd_cluster)
