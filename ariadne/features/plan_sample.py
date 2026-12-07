"""Deterministic, stratified sample of a plan's edits for spot-check review.

Usage::

    ariadne plan-sample --run runs/RUN                           # 10 edits, stratified by risk, seed 0
    ariadne plan-sample --run RUN -n 20 --by file --seed 7 --format text
    ariadne plan-sample --run RUN --fraction 0.1 --by risk,tag
    ariadne plan-sample --run RUN -n 12 --by tag --out /tmp/spot-check.json   # reduced apply-able plan

Every edit of the plan is put in a stratum by ``--by`` (comma list of ``risk``, ``tag``,
``file``, ``batch``, ``dir``; default ``risk``):

* ``risk`` -- the batch's risk (``--risk-source sites``: the riskiest risk of the edit's sites);
* ``tag``  -- one tag per edit: its rarest site tag in the plan (ties by name), so rare tags
  get represented; ``(untagged)`` without tags. Needs sites.json (``--sites`` or next to the plan);
* ``file`` / ``dir`` / ``batch`` -- the edit's path, its parent directory, its batch id.

Sample size: ``-n N`` (default from config, 10) or ``--fraction F`` of the edits, capped at
the number of edits. Allocation: every stratum gets ``--min-per-stratum`` (default 1) when
the size allows it (smaller strata first), the rest is shared proportionally to the stratum
sizes (largest remainder, ties by stratum name). Within a stratum the edits are shuffled
with a generator seeded by ``--seed`` and the stratum name, so the same plan + seed + options
always give the same sample regardless of the other strata.

The report lists the strata (population, sampled) and every sampled edit (batch, index,
path:line, risk, tags, first line of old/new text, redacted). With ``--out`` a reduced plan
is written that holds only the sampled edits (their batches restricted to them, the sites
they cover and the sites no edit covers; a batch whose sampled edits name no site keeps all
its sites; batches left without edits dropped), checked with ``ariadne apply``'s
loader first; ``--renumber`` renames batches ``b01``..., ``--reset-status`` sets them back to
``pending``. Never written into a run directory or over an existing file without ``--force``.

Output: JSON (default), ``--format text`` or ``md``. Exit 0; 1 when the plan has no edits;
2 on bad input. Config (``features.plan-sample``): ``n`` (10), ``by`` ("risk"),
``min_per_stratum`` (1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features import _plan_ops_io as io

FEATURE = {
    "name": "plan-sample",
    "summary": "deterministic (--seed) stratified sample of N plan edits by risk/tag/file/dir/batch for "
               "spot-check review; optional reduced apply-able plan (--out)",
    "commands": ["plan-sample"],
}

DEFAULTS: dict[str, Any] = {"n": 10, "by": "risk", "min_per_stratum": 1}
DIMENSIONS = ("risk", "tag", "file", "dir", "batch")
RISK_SOURCES = ("batch", "sites")
FORMATS = ("json", "text", "md")
UNTAGGED = "(untagged)"


def edit_risk(e: dict[str, Any], batch: dict[str, Any], source: str, sites: dict[str, dict[str, Any]] | None) -> str:
    if source == "sites" and sites:
        risks = [str(sites[s].get("risk")) for s in e.get("site_ids") or []
                 if s in sites and sites[s].get("risk") in io.RISK_RANK]
        if risks:
            return io.max_risk(risks)
    return str(batch.get("risk"))


def _site_tags(site: dict[str, Any] | None) -> list[str]:
    tags = (site or {}).get("tags")
    return [t for t in tags if isinstance(t, str)] if isinstance(tags, list) else []  # a bare string is not a list


def population(doc: dict[str, Any], sites: dict[str, dict[str, Any]] | None,
               risk_source: str = "batch") -> list[dict[str, Any]]:
    """Every edit with its coordinates and attributes, in plan order."""
    items = []
    for b in doc["batches"]:
        for k, e in enumerate(b.get("edits") or []):
            tags = sorted({t for s in e.get("site_ids") or [] for t in _site_tags((sites or {}).get(s))})
            items.append({"batch": str(b["id"]), "index": k, "path": str(e.get("path")),
                          "start_line": int(e.get("start_line") or 0), "risk": edit_risk(e, b, risk_source, sites),
                          "tags": tags, "edit": e})
    return items


def assign_strata(items: list[dict[str, Any]], dims: list[str]) -> None:
    tag_freq: Counter[str] = Counter(t for it in items for t in it["tags"])
    for it in items:
        parts = []
        for d in dims:
            if d == "risk":
                parts.append(it["risk"])
            elif d == "tag":
                parts.append(min(it["tags"], key=lambda t: (tag_freq[t], t)) if it["tags"] else UNTAGGED)
            elif d == "file":
                parts.append(it["path"])
            elif d == "dir":
                parts.append(posixpath.dirname(it["path"]) or ".")
            else:
                parts.append(it["batch"])
        it["stratum"] = " | ".join(parts)


def allocate(sizes: dict[str, int], n: int, min_per: int = 1) -> dict[str, int]:
    """Sample count per stratum (sums to min(n, total)); deterministic."""
    total = sum(sizes.values())
    n = max(0, min(n, total))
    alloc = {k: 0 for k in sizes}
    if n == 0:
        return alloc
    left = n
    if min_per > 0:
        for k in sorted(sizes, key=lambda k: (sizes[k], k)):
            give = min(min_per, sizes[k], left)
            alloc[k] += give
            left -= give
    if left > 0:
        room = {k: sizes[k] - alloc[k] for k in sizes}
        total_room = sum(room.values())
        quotas = {k: left * room[k] / total_room for k in sizes} if total_room else {}
        for k, q in quotas.items():
            alloc[k] += int(q)
        left = n - sum(alloc.values())
        for k in sorted(quotas, key=lambda k: (-(quotas[k] - int(quotas[k])), -room[k], k)):
            if left <= 0:
                break
            if alloc[k] < sizes[k]:
                alloc[k] += 1
                left -= 1
        for k in sorted(sizes, key=lambda k: (-sizes[k], k)):  # leftovers from capped strata
            while left > 0 and alloc[k] < sizes[k]:
                alloc[k] += 1
                left -= 1
    return alloc


def _rng(seed: int, stratum: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}\0{stratum}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def sample(items: list[dict[str, Any]], n: int, *, seed: int = 0, min_per: int = 1) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(sampled items in plan order, strata table)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        groups.setdefault(it["stratum"], []).append(it)
    alloc = allocate({k: len(v) for k, v in groups.items()}, n, min_per)
    chosen: list[dict[str, Any]] = []
    for k in sorted(groups):
        pool = list(groups[k])
        _rng(seed, k).shuffle(pool)
        chosen += pool[:alloc[k]]
    order = {id(it): i for i, it in enumerate(items)}
    chosen.sort(key=lambda it: order[id(it)])
    strata = {k: {"population": len(groups[k]), "sampled": alloc[k]} for k in sorted(groups)}
    return chosen, strata


def reduced_plan(doc: dict[str, Any], chosen: list[dict[str, Any]], *, renumber: bool = False,
                 reset_status: bool = False) -> tuple[dict[str, Any], dict[str, str]]:
    keep = {(it["batch"], it["index"]) for it in chosen}
    batches = []
    for b in doc["batches"]:
        bid = str(b["id"])
        idx = {id(e): k for k, e in enumerate(b.get("edits") or [])}
        sub, _, _ = io.restrict_batch(b, lambda e: (bid, idx[id(e)]) in keep, lambda s: True)
        if not sub["edits"]:
            continue
        if not sub["site_ids"]:  # only site-less edits sampled: keep the batch's sites (a batch needs one)
            sub["site_ids"] = list(b.get("site_ids") or [])
        sub["notes"] = io.append_note(sub.get("notes"), f"plan-sample: {len(sub['edits'])} of "
                                                        f"{len(b.get('edits') or [])} edit(s) of {bid}")
        if reset_status:
            sub["status"], sub["test_result"] = "pending", {}
        batches.append(sub)
    new = io.derive(doc, batches)
    mapping = io.renumber(new["batches"]) if renumber else {}
    return new, mapping


def _first(text: Any, n: int = 120) -> str:
    s = io.clean(str(text or "").split("\n")[0])
    return s if len(s) <= n else s[: n - 3] + "..."


def build_report(items: list[dict[str, Any]], chosen: list[dict[str, Any]], strata: dict[str, Any], *,
                 dims: list[str], seed: int, n: int) -> dict[str, Any]:
    return {
        "by": dims, "seed": seed, "requested": n, "population": len(items), "sampled": len(chosen),
        "strata": {io.clean(k): v for k, v in strata.items()},
        "coverage": {"files": len({it["path"] for it in chosen}), "batches": len({it["batch"] for it in chosen}),
                     "risks": dict(sorted(Counter(it["risk"] for it in chosen).items()))},
        "edits": [{"batch": it["batch"], "index": it["index"], "path": io.clean(it["path"]),
                   "start_line": it["start_line"], "risk": it["risk"], "tags": it["tags"], "stratum": io.clean(it["stratum"]),
                   "old": _first(it["edit"].get("old_text")), "new": _first(it["edit"].get("new_text")),
                   "rationale": _first(it["edit"].get("rationale"), 160)} for it in chosen],
    }


def render_text(rep: dict[str, Any]) -> str:
    out = [f"plan-sample: {rep['sampled']} of {rep['population']} edit(s), by {','.join(rep['by'])}, seed {rep['seed']}",
           "strata:"]
    out += [f"  {v['sampled']:>3}/{v['population']:<4} {k}" for k, v in rep["strata"].items()]
    out.append("sample:")
    for e in rep["edits"]:
        out.append(f"  {e['batch']}#{e['index']} {e['path']}:{e['start_line']} [{e['risk']}] {' '.join(e['tags'])}")
        out.append(f"      - {e['old']}")
        out.append(f"      + {e['new']}")
    if rep.get("out"):
        out.append(f"written: {rep['out']}")
    return "\n".join(out) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    out = [f"## Plan spot-check sample ({rep['sampled']} of {rep['population']} edits)", "",
           f"Stratified by {', '.join(rep['by'])}; seed `{rep['seed']}`.", "",
           "| Stratum | Population | Sampled |", "|---|--:|--:|"]
    out += [f"| {io.md_cell(k)} | {v['population']} | {v['sampled']} |" for k, v in rep["strata"].items()]
    out += ["", "| OK | Batch | Location | Risk | Tags | Before | After |", "|---|---|---|---|---|---|---|"]
    out += [f"| [ ] | {io.md_cell(e['batch'])} | `{io.md_cell(e['path'])}:{e['start_line']}` | {io.md_cell(e['risk'])} | "
            f"{io.md_cell(', '.join(e['tags']))} | `{io.md_cell(e['old'])}` | `{io.md_cell(e['new'])}` |"
            for e in rep["edits"]]
    return "\n".join(out) + "\n"


def cmd_plan_sample(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "plan-sample", DEFAULTS)
    dims = io.checked_values(args.by if args.by is not None else str(conf["by"]), DIMENSIONS, "--by dimension")
    if not dims:
        raise ValueError("--by needs at least one of " + ", ".join(DIMENSIONS))
    min_per = int(args.min_per_stratum if args.min_per_stratum is not None else conf["min_per_stratum"])
    if min_per < 0:
        raise ValueError("--min-per-stratum must be >= 0")
    plan_path = io.resolve_plan_path(args.plan, args.run)
    doc = io.load_doc(plan_path)
    sites = io.load_sites(plan_path, args.sites)
    if ("tag" in dims or args.risk_source == "sites") and sites is None:
        raise ValueError("--by tag / --risk-source sites need sites.json (give --sites or put it next to the plan)")
    items = population(doc, sites, args.risk_source)
    if args.fraction is not None:
        if not 0 < args.fraction <= 1:
            raise ValueError("--fraction must be in (0, 1]")
        n = max(1, round(args.fraction * len(items))) if items else 0
    else:
        n = int(args.n if args.n is not None else conf["n"])
    if n < 1 and items:
        raise ValueError("-n must be >= 1")
    assign_strata(items, dims)
    chosen, strata = sample(items, n, seed=args.seed, min_per=min_per)
    rep = {"plan": io.clean(plan_path), **build_report(items, chosen, strata, dims=dims, seed=args.seed, n=n)}
    if not items:
        rep["error"] = "the plan has no edits to sample"
    elif args.out is not None:
        new, mapping = reduced_plan(doc, chosen, renumber=args.renumber, reset_status=args.reset_status)
        io.add_provenance(new, "plan-sample", plan_path, n=n, seed=args.seed, by=dims,
                          edits=[[it["batch"], it["index"]] for it in chosen], renumbered=mapping)
        new["notes"] = io.append_note(doc.get("notes"), f"plan-sample: {len(chosen)} of {len(items)} edit(s), "
                                                        f"seed {args.seed}, by {','.join(dims)}")
        out = io.check_out_file(args.out, [plan_path], force=args.force)
        rep["out"] = io.write_plan(out, new)
        rep["renumbered"] = mapping
    if args.format == "text":
        rendered = render_text(rep)
    elif args.format == "md":
        rendered = render_md(rep)
    else:
        rendered = json.dumps(rep, indent=2, default=str)
    print(rendered, end="" if rendered.endswith("\n") else "\n")
    return 0 if items else 1


def register(sub: Any) -> None:
    p = sub.add_parser("plan-sample", help="deterministic stratified sample of plan edits for spot-check review",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    io.add_plan_args(p)
    p.add_argument("-n", "--n", type=int, default=None, help="number of edits to sample (default: config, 10)")
    p.add_argument("--fraction", type=float, default=None, help="sample this fraction of the edits instead of -n")
    p.add_argument("--by", default=None, help="strata: comma list of risk,tag,file,dir,batch (default risk)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    p.add_argument("--min-per-stratum", type=int, default=None, help="edits guaranteed per stratum when n allows (default 1)")
    p.add_argument("--risk-source", choices=RISK_SOURCES, default="batch", help="edit risk from its batch or its sites")
    p.add_argument("--out", type=Path, default=None, help="write a reduced plan with only the sampled edits")
    p.add_argument("--renumber", action="store_true", help="--out: rename batches b01, b02... in order")
    p.add_argument("--reset-status", action="store_true", help="--out: set batches back to pending")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    p.add_argument("--format", choices=FORMATS, default="json", help="report format (default json)")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_sample)
