"""Merge several plan.json files for the same repo into one apply-able plan.

Usage::

    ariadne plan-merge PLAN_A.json runs/RUN_B                       # report only (writes nothing)
    ariadne plan-merge a.json b.json --out /tmp/merged.json
    ariadne plan-merge a.json b.json c.json --on-conflict first --order risk --out /tmp/merged.json
    ariadne plan-merge a.json b.json --on-conflict skip --sites-out /tmp/sites.json --out /tmp/m.json
    ariadne plan-merge a.json b.json --format text

Each input is a plan file or a run directory holding ``plan.json``; every input is loaded with
``ariadne apply``'s loader. All inputs must be for the same spec (``--allow-spec-mismatch``
to merge anyway; the first plan's spec is kept) and are assumed to be planned against the
same files (the same repo commit), since edits are compared by line range.

* **duplicates** -- an edit identical to one of an earlier plan (same path, ``./`` ignored,
  same line range, ``old_text`` and ``new_text``) is kept once, in the earliest batch; the
  duplicate's site ids are added to the kept edit and its batch. Identical edits repeated
  inside one input are kept as they are (an edit occurring twice in one plan and once in
  another is kept twice: the merge is a multiset union);
* **conflicts** -- two different edits from different input plans on overlapping lines of the
  same file (half-open ranges, two insertions at the same point count). ``--on-conflict``:
  ``fail`` (default) reports them, writes nothing and exits 1; ``first`` keeps the edit of the
  earlier plan and drops the later one; ``skip`` drops both. Overlaps inside one input plan are
  left alone (``plan-check`` reports those);
* **batches** -- every input batch is carried over in input order (``--order risk``: stable
  sort low -> medium -> high) with the edits that survive; a batch left without edits that had
  some, or without edits and sites, is dropped; a site already placed in an earlier batch is
  not repeated. Batches are renumbered ``b01``, ``b02``... (``--prefix``); ``--reset-status``
  sets them back to ``pending``;
* **provenance** -- each batch's notes say where it came from (``plan-merge: from P2 b03``),
  each edit gets a ``provenance`` object (input plan, batch, index, merged duplicates) and the
  plan's top-level ``provenance`` list records the merge (inputs, batch mapping, conflicts).

The merged plan is checked with ``ariadne apply``'s loader and written only with ``--out``
(never inside a run directory, over an input or over an existing file without ``--force``).
``--sites-out`` writes the union of the inputs' sites.json (first one wins per id) restricted
to the sites the merged plan references. Output: JSON report (default), ``--format text`` or
``md``. Exit 0; 1 on conflicts with ``--on-conflict fail``; 2 on bad input. Snippets are
redacted. Config (``features.plan-merge``): ``on_conflict`` ("fail"), ``max_listed`` (200).
"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features import _plan_ops_io as io

FEATURE = {
    "name": "plan-merge",
    "summary": "merge several plan.json files for one repo: dedupe identical edits, detect overlapping edits "
               "(--on-conflict fail|first|skip), renumber batches, keep provenance; writes --out",
    "commands": ["plan-merge"],
}

DEFAULTS: dict[str, Any] = {"on_conflict": "fail", "max_listed": 200}
ON_CONFLICT = ("fail", "first", "skip")
ORDERS = ("input", "risk")
FORMATS = ("json", "text", "md")


@dataclass
class Item:
    """One distinct edit and every place it occurs in the inputs."""
    plan: int                                   # 0-based input index of the first occurrence
    batch: str
    index: int
    edit: dict[str, Any]
    order: int
    sources: list[tuple[int, str, int]] = field(default_factory=list)   # (plan, batch, index)
    dropped: str = ""                           # why it is not in the merged plan

    @property
    def plans(self) -> set[int]:
        return {p for p, _, _ in self.sources}

    @property
    def path(self) -> str:
        return norm_path(str(self.edit.get("path")))

    @property
    def span(self) -> tuple[int, int]:
        """Half-open [start-1, end) range; insertions are empty."""
        start = int(self.edit.get("start_line") or 0)
        return start - 1, max(int(self.edit.get("end_line") or 0), start - 1)


def norm_path(path: str) -> str:
    while path.startswith("./"):
        path = path[2:]
    return path


def full_key(e: dict[str, Any]) -> tuple[Any, ...]:
    return (norm_path(str(e.get("path"))), int(e.get("start_line") or 0), int(e.get("end_line") or 0),
            str(e.get("old_text") or ""), str(e.get("new_text") or ""))


def overlaps(a: Item, b: Item) -> bool:
    (a_lo, a_hi), (b_lo, b_hi) = a.span, b.span
    if a_lo == a_hi == b_lo == b_hi:  # two insertions at one point
        return True
    return a_lo < b_hi and b_lo < a_hi


def collect(docs: list[dict[str, Any]]) -> tuple[list[Item], list[dict[str, Any]]]:
    """Distinct edits in input order, plus the duplicates found."""
    items: list[Item] = []
    seen: dict[tuple[Any, ...], list[Item]] = {}
    dupes: list[dict[str, Any]] = []
    for p, doc in enumerate(docs):
        nth: dict[tuple[Any, ...], int] = {}
        for b in doc["batches"]:
            for k, e in enumerate(b.get("edits") or []):
                key = full_key(e)
                j = nth.get(key, 0)
                nth[key] = j + 1
                instances = seen.setdefault(key, [])
                hit = instances[j] if j < len(instances) else None
                if hit is not None:
                    hit.sources.append((p, str(b["id"]), k))
                    dupes.append({"path": io.clean(key[0]), "start_line": key[1],
                                  "kept": f"P{hit.plan + 1}:{hit.batch}#{hit.index}",
                                  "duplicate": f"P{p + 1}:{b['id']}#{k}"})
                    continue
                it = Item(plan=p, batch=str(b["id"]), index=k, edit=e, order=len(items), sources=[(p, str(b["id"]), k)])
                instances.append(it)
                items.append(it)
    return items, dupes


def find_conflicts(items: list[Item]) -> list[tuple[Item, Item]]:
    """Pairs (earlier, later) of overlapping distinct edits that share no input plan."""
    by_path: dict[str, list[Item]] = {}
    for it in items:
        by_path.setdefault(it.path, []).append(it)
    pairs: list[tuple[Item, Item]] = []
    for group in by_path.values():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if not (a.plans & b.plans) and overlaps(a, b):
                    pairs.append((a, b))
    return sorted(pairs, key=lambda ab: (ab[0].order, ab[1].order))


def resolve(pairs: list[tuple[Item, Item]], mode: str) -> None:
    if mode == "skip":
        for a, b in pairs:
            for it, other in ((a, b), (b, a)):
                if not it.dropped:
                    it.dropped = f"conflicts with P{other.plan + 1}:{other.batch}#{other.index} (--on-conflict skip)"
    elif mode == "first":
        for a, b in pairs:  # ordered by the earlier edit: a kept edit wins over every later one
            if not a.dropped and not b.dropped:
                b.dropped = f"conflicts with P{a.plan + 1}:{a.batch}#{a.index} (--on-conflict first)"


def _edit_ref(it: Item) -> dict[str, Any]:
    e = it.edit
    return {"plan": it.plan + 1, "batch": it.batch, "index": it.index, "lines": f"{e.get('start_line')}-{e.get('end_line')}",
            "old_text": io.clean(str(e.get("old_text") or "").split("\n")[0][:160]),
            "new_text": io.clean(str(e.get("new_text") or "").split("\n")[0][:160])}


def merge(docs: list[dict[str, Any]], labels: list[str], *, on_conflict: str = "fail", order: str = "input",
          prefix: str = "b", reset_status: bool = False) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """(merged plan or None when conflicts block it, report)."""
    if on_conflict not in ON_CONFLICT:
        raise ValueError(f"--on-conflict must be one of {', '.join(ON_CONFLICT)}")
    if order not in ORDERS:
        raise ValueError(f"--order must be one of {', '.join(ORDERS)}")
    items, dupes = collect(docs)
    pairs = find_conflicts(items)
    conflicts = [{"path": io.clean(a.path), "a": _edit_ref(a), "b": _edit_ref(b)} for a, b in pairs]
    report: dict[str, Any] = {
        "inputs": [{"plan": i + 1, "source": io.clean(labels[i]), "spec": (d.get("spec") or {}).get("id"),
                    **io.counts(d["batches"])} for i, d in enumerate(docs)],
        "on_conflict": on_conflict, "order": order, "duplicates": dupes, "conflicts": conflicts,
    }
    if pairs and on_conflict == "fail":
        report["blocked"] = f"{len(pairs)} conflicting edit pair(s); use --on-conflict first|skip to merge anyway"
        return None, report
    resolve(pairs, on_conflict)
    for c, (a, b) in zip(conflicts, pairs):
        c["resolution"] = ("dropped both" if a.dropped and b.dropped else
                           f"kept P{a.plan + 1}:{a.batch}" if b.dropped else f"kept P{b.plan + 1}:{b.batch}")
    first_of = {(it.plan, it.batch, it.index): it for it in items}
    placed: set[str] = set()
    out_batches: list[tuple[dict[str, Any], str]] = []
    dropped_batches: list[dict[str, Any]] = []
    dropped_edits = [{"path": io.clean(it.path), **_edit_ref(it), "reason": it.dropped} for it in items if it.dropped]
    for p, doc in enumerate(docs):
        for b in doc["batches"]:
            bid = str(b["id"])
            origin = f"P{p + 1}:{bid}"
            kept_items: dict[int, Item] = {}
            for k, _ in enumerate(b.get("edits") or []):
                it = first_of.get((p, bid, k))
                if it is not None and not it.dropped:
                    kept_items[k] = it
            idx = {id(e): k for k, e in enumerate(b.get("edits") or [])}
            sub, _, _ = io.restrict_batch(b, lambda e: idx[id(e)] in kept_items, lambda s: s not in placed)
            extra_sites: list[str] = []
            for e, k in zip(sub["edits"], sorted(kept_items)):
                it = kept_items[k]
                prov: dict[str, Any] = {"plan": p + 1, "source": io.clean(labels[p]), "batch": bid, "index": k}
                merged_from = [f"P{q + 1}:{qb}#{qk}" for q, qb, qk in it.sources[1:]]
                if merged_from:
                    prov["duplicates"] = merged_from
                    ids = e.setdefault("site_ids", [])
                    for q, qb, qk in it.sources[1:]:
                        src_edit = _find_edit(docs[q], qb, qk)
                        for s in src_edit.get("site_ids") or []:
                            if s not in ids:
                                ids.append(s)
                            if s not in sub["site_ids"] and s not in extra_sites:
                                extra_sites.append(s)
                e["provenance"] = prov
            sub["site_ids"] = [s for s in sub["site_ids"] if s not in placed or
                               any(s in (e.get("site_ids") or []) for e in sub["edits"])] + extra_sites
            had_edits = bool(b.get("edits"))
            if (had_edits and not sub["edits"]) or (not sub["edits"] and not sub["site_ids"]):
                why = ("all edits duplicated or conflicting" if had_edits else "all sites already in earlier batches")
                dropped_batches.append({"batch": origin, "reason": why, "edits": len(b.get("edits") or []),
                                        "sites": len(b.get("site_ids") or [])})
                continue
            if sub["edits"] and not sub["site_ids"]:
                sub["site_ids"] = [s for s in b.get("site_ids") or [] if s not in placed]
            placed.update(sub["site_ids"])
            sub["notes"] = io.append_note(sub.get("notes"), f"plan-merge: from {origin}")
            if reset_status:
                sub["status"], sub["test_result"] = "pending", {}
            out_batches.append((sub, origin))
    if order == "risk":
        out_batches.sort(key=lambda bo: io.risk_rank(bo[0].get("risk")))  # stable
    new = io.derive(docs[0], [b for b, _ in out_batches])
    io.renumber(new["batches"], prefix)
    mapping = {b["id"]: origin for b, origin in out_batches}
    planners = list(dict.fromkeys(str(d.get("planner") or "") for d in docs))
    new["planner"] = planners[0] if len(planners) == 1 else "merged(" + ", ".join(p or "?" for p in planners) + ")"
    new["notes"] = io.append_note(docs[0].get("notes"), f"plan-merge of {len(docs)} plan(s): "
                                                        f"{len(new['batches'])} batch(es)")
    prov_in = []
    for i, d in enumerate(docs):
        if isinstance(d.get("provenance"), list) and i > 0:
            prov_in += [{**r, "input": i + 1} for r in d["provenance"] if isinstance(r, dict)]
    if prov_in:
        new["provenance"] = list(new.get("provenance") or []) + prov_in
    io.add_provenance(new, "plan-merge", " + ".join(labels), inputs=[io.clean(x) for x in labels],
                      on_conflict=on_conflict, order=order, batches=mapping, duplicates=len(dupes),
                      conflicts=len(pairs))
    io.verify_doc(new, "merged plan")
    report.update({"after": io.counts(new["batches"]), "batches": mapping, "dropped_batches": dropped_batches,
                   "dropped_edits": dropped_edits})
    return new, report


def _find_edit(doc: dict[str, Any], bid: str, k: int) -> dict[str, Any]:
    for b in doc["batches"]:
        if str(b["id"]) == bid:
            return (b.get("edits") or [])[k]
    return {}


def merged_sites(plan_paths: list[Path], new: dict[str, Any]) -> list[dict[str, Any]]:
    wanted = {s for b in new["batches"] for s in b.get("site_ids") or []}
    wanted |= {s for b in new["batches"] for e in b.get("edits") or [] for s in e.get("site_ids") or []}
    out: dict[str, dict[str, Any]] = {}
    for p in plan_paths:
        for sid, s in (io.load_sites(p, None) or {}).items():
            if sid in wanted and sid not in out:
                out[sid] = copy.deepcopy(s)
    return [out[s] for s in sorted(out)]


def render_text(rep: dict[str, Any]) -> str:
    ins = " + ".join(f"P{i['plan']}({i['batches']}b/{i['edits']}e)" for i in rep["inputs"])
    lines = [f"plan-merge: {ins}"]
    if rep.get("after"):
        a = rep["after"]
        lines[0] += f" -> {a['batches']} batch(es), {a['edits']} edit(s), {a['sites']} site(s)"
    lines.append(f"duplicates: {len(rep['duplicates'])}  conflicts: {len(rep['conflicts'])} (on-conflict {rep['on_conflict']})")
    for c in rep["conflicts"]:
        a, b = c["a"], c["b"]
        lines.append(f"  ! {c['path']}: P{a['plan']}:{a['batch']} lines {a['lines']} vs P{b['plan']}:{b['batch']} "
                     f"lines {b['lines']}" + (f" -> {c['resolution']}" if c.get("resolution") else ""))
    for d in rep.get("dropped_batches") or []:
        lines.append(f"  - batch {d['batch']}: {d['reason']}")
    if rep.get("batches"):
        lines.append("batches: " + ", ".join(f"{k}<-{v}" for k, v in rep["batches"].items()))
    if rep.get("blocked"):
        lines.append(f"blocked: {rep['blocked']}")
    if rep.get("out"):
        lines.append(f"written: {rep['out']}")
    return "\n".join(lines) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    out = ["## Plan merge", "", "| Input | Source | Spec | Batches | Edits | Sites |", "|--:|---|---|--:|--:|--:|"]
    out += [f"| P{i['plan']} | `{io.md_cell(i['source'])}` | {io.md_cell(i['spec'])} | {i['batches']} | {i['edits']} | "
            f"{i['sites']} |" for i in rep["inputs"]]
    if rep.get("after"):
        a = rep["after"]
        out.append(f"| **merged** | | | {a['batches']} | {a['edits']} | {a['sites']} |")
    out += ["", f"Duplicates merged: {len(rep['duplicates'])}; conflicts: {len(rep['conflicts'])} "
                f"(`--on-conflict {rep['on_conflict']}`)."]
    if rep["conflicts"]:
        out += ["", "### Conflicts", "", "| File | A | B | Resolution |", "|---|---|---|---|"]
        out += [f"| `{io.md_cell(c['path'])}` | P{c['a']['plan']}:{io.md_cell(c['a']['batch'])} {c['a']['lines']} "
                f"`{io.md_cell(c['a']['new_text'])}` | P{c['b']['plan']}:{io.md_cell(c['b']['batch'])} {c['b']['lines']} "
                f"`{io.md_cell(c['b']['new_text'])}` | "
                f"{io.md_cell(c.get('resolution', 'blocked'))} |" for c in rep["conflicts"]]
    if rep.get("batches"):
        out += ["", "### Batches", "", "| New | From |", "|---|---|"]
        out += [f"| {io.md_cell(k)} | {io.md_cell(v)} |" for k, v in rep["batches"].items()]
    if rep.get("dropped_batches"):
        out += ["", "### Dropped batches", "", "| Batch | Reason |", "|---|---|"]
        out += [f"| {io.md_cell(d['batch'])} | {io.md_cell(d['reason'])} |" for d in rep["dropped_batches"]]
    return "\n".join(out) + "\n"


def cmd_plan_merge(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "plan-merge", DEFAULTS)
    on_conflict = str(args.on_conflict or conf["on_conflict"])
    max_listed = int(conf["max_listed"])
    if len(args.plans) < 2:
        raise ValueError("give at least two plans to merge")
    paths = [io.resolve_plan_path(p, None) for p in args.plans]
    resolved = [p.resolve() for p in paths]
    dup_inputs = sorted({str(p) for p in resolved if resolved.count(p) > 1})
    if dup_inputs:
        raise ValueError(f"the same plan is given twice: {dup_inputs[0]}")
    docs = [io.load_doc(p) for p in paths]
    specs = [str((d.get("spec") or {}).get("id")) for d in docs]
    if len(set(specs)) > 1 and not args.allow_spec_mismatch:
        raise ValueError(f"the plans are for different specs ({', '.join(dict.fromkeys(specs))}); "
                         "use --allow-spec-mismatch to merge anyway")
    if not args.prefix or not args.prefix.replace("-", "").replace("_", "").isalnum():
        raise ValueError("--prefix must be a short alphanumeric batch id prefix")
    new, rep = merge(docs, [str(p) for p in paths], on_conflict=on_conflict, order=args.order, prefix=args.prefix,
                     reset_status=args.reset_status)
    for key in ("duplicates", "conflicts", "dropped_edits"):
        if len(rep.get(key) or []) > max_listed:
            rep[f"{key}_truncated"] = len(rep[key]) - max_listed
            rep[key] = rep[key][:max_listed]
    if new is not None and args.out is not None:
        out = io.check_out_file(args.out, paths, force=args.force)
        sites_out = io.check_out_file(args.sites_out, paths, force=args.force) if args.sites_out else None
        if sites_out is not None and sites_out == out:
            raise ValueError("--sites-out and --out must differ")
        rep["out"] = io.write_plan(out, new)
        if sites_out is not None:
            rep["sites_out"] = io.write_json(sites_out, merged_sites(paths, new))
    elif args.sites_out is not None and new is not None:
        raise ValueError("--sites-out needs --out")
    if args.format == "text":
        rendered = render_text(rep)
    elif args.format == "md":
        rendered = render_md(rep)
    else:
        rendered = json.dumps(rep, indent=2, default=str)
    print(rendered, end="" if rendered.endswith("\n") else "\n")
    return 1 if new is None else 0


def register(sub: Any) -> None:
    p = sub.add_parser("plan-merge", help="merge several plan.json files for one repo into one apply-able plan",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plans", nargs="+", type=Path, help="plan files or run directories (read-only), in priority order")
    p.add_argument("--on-conflict", choices=ON_CONFLICT, default=None,
                   help="overlapping edits from different plans: fail (default), first (keep earlier), skip (drop both)")
    p.add_argument("--order", choices=ORDERS, default="input", help="batch order: input (default) or risk")
    p.add_argument("--prefix", default="b", help="batch id prefix (default b -> b01, b02...)")
    p.add_argument("--reset-status", action="store_true", help="set merged batches back to pending")
    p.add_argument("--allow-spec-mismatch", action="store_true", help="merge plans of different specs")
    p.add_argument("--out", type=Path, default=None, help="write the merged plan here (not in a run dir)")
    p.add_argument("--sites-out", type=Path, default=None, help="also write the merged sites.json here (needs --out)")
    p.add_argument("--force", action="store_true", help="overwrite existing --out/--sites-out files")
    p.add_argument("--format", choices=FORMATS, default="json", help="report format (default json)")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_merge)
