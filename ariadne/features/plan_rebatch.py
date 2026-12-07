"""Rebuild a plan's batches from all of its edits: file-grouped, risk-homogeneous, low risk first.

Usage::

    ariadne plan-rebatch --run runs/RUN                                 # report only (default size)
    ariadne plan-rebatch --run RUN --size 4 --out /tmp/plan.rebatched.json
    ariadne plan-rebatch --plan plan.json --risk-source sites --keep-editless --out /tmp/p.json
    ariadne plan-rebatch --run RUN --size 3 --format text

How the new batches are built:

1. every edit of every batch is collected in plan order; identical edits recorded in more than
   one batch (same path, lines, old and new text) are merged into one (their sites united);
2. per file, edits whose line ranges overlap or touch, or that share a site, form one *unit*
   that is never split across batches;
3. each unit gets a risk: its source batch's risk (``--risk-source batch``, default) or the
   riskiest of its sites in sites.json (``--risk-source sites``); a unit mixing risks takes the
   highest;
4. per risk level, low -> medium -> high, units are packed into batches of at most ``--size``
   edits, keeping a file's units together whenever the file fits in one batch and starting a
   new batch rather than splitting a file that would fit in a fresh one. A unit larger than
   ``--size`` gets a batch of its own and is reported as oversized;
5. sites of a source batch that no edit references join a new batch at least as risky as the
   site, preferring one that edits the same file, then one fed by the same source batch. Source batches without any edit are dropped (listed in the report)
   unless ``--keep-editless`` carries them over unchanged, in their risk level.

New batches are ``pending`` with ids ``b01``... (``--prefix``). Provenance is kept: each new
batch's notes name its source batches and their statuses, each edit carries a ``provenance``
object (source batch id and edit index; loaders ignore it), and the plan gets a top-level
``provenance`` record mapping new ids to old ones. Line numbers are left as recorded;
``ariadne apply`` relocates every edit by its ``old_text``.

The result is checked with ``ariadne apply``'s loader and written only with ``--out`` (never
in a run directory or over an existing file without ``--force``). Output: JSON (default),
``--format text`` or ``md``. Exit 0; 1 with ``--fail-oversized`` when a unit exceeded
``--size``; 2 on bad input. Config (``features.plan-rebatch``): ``size`` (default: config
``act.batch_size``, else 5), ``risk_source`` ("batch").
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
    "name": "plan-rebatch",
    "summary": "rebuild plan batches from all edits: max --size, grouped by file (overlapping edits never "
               "split), risk-homogeneous, low risk first; keeps source batch ids as provenance",
    "commands": ["plan-rebatch"],
}

DEFAULTS: dict[str, Any] = {"size": None, "risk_source": "batch"}
RISK_SOURCES = ("batch", "sites")
FORMATS = ("json", "text", "md")


@dataclass
class Item:
    """One (deduplicated) edit and where it came from."""
    edit: dict[str, Any]
    order: int
    sources: list[tuple[str, int]]          # (source batch id, edit index)
    risk: str


@dataclass
class Unit:
    path: str
    items: list[Item] = field(default_factory=list)

    @property
    def risk(self) -> str:
        return io.max_risk([i.risk for i in self.items])

    @property
    def first(self) -> int:
        return min(i.order for i in self.items)


def _edit_risk(e: dict[str, Any], batch_risk: str, source: str, sites: dict[str, dict[str, Any]] | None) -> str:
    if source == "sites" and sites:
        risks = [str(sites[s].get("risk")) for s in e.get("site_ids") or [] if s in sites
                 and sites[s].get("risk") in io.RISK_RANK]
        if risks:
            return io.max_risk(risks)
    return batch_risk if batch_risk in io.RISK_RANK else "medium"


def collect(doc: dict[str, Any], risk_source: str = "batch",
            sites: dict[str, dict[str, Any]] | None = None) -> tuple[list[Item], int]:
    """Deduplicated edits in plan order; returns (items, number of duplicates merged)."""
    items: list[Item] = []
    seen: dict[tuple[Any, ...], Item] = {}
    merged = 0
    for b in doc["batches"]:
        for k, e in enumerate(b.get("edits") or []):
            key = (str(e.get("path")), e.get("start_line"), e.get("end_line"), e.get("old_text"), e.get("new_text"))
            risk = _edit_risk(e, str(b.get("risk")), risk_source, sites)
            if key in seen:
                it = seen[key]
                it.sources.append((str(b["id"]), k))
                ids = it.edit.setdefault("site_ids", [])
                ids += [s for s in e.get("site_ids") or [] if s not in ids]
                it.risk = io.max_risk([it.risk, risk])
                merged += 1
                continue
            it = Item(edit=copy.deepcopy(e), order=len(items), sources=[(str(b["id"]), k)], risk=risk)
            seen[key] = it
            items.append(it)
    return items, merged


def _span(e: dict[str, Any]) -> tuple[int, int]:
    start = int(e.get("start_line") or 0)
    return start, max(start, int(e.get("end_line") or start))


def units_of(items: list[Item]) -> list[Unit]:
    """Per file, edits overlapping/touching or sharing a site joined into units (union-find)."""
    by_file: dict[str, list[Item]] = {}
    for it in items:
        by_file.setdefault(str(it.edit.get("path")), []).append(it)
    units: list[Unit] = []
    for path, its in by_file.items():
        parent = list(range(len(its)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        order = sorted(range(len(its)), key=lambda i: _span(its[i].edit))
        cur: int | None = None
        cur_end = 0
        for i in order:
            s, e = _span(its[i].edit)
            if cur is not None and s <= cur_end + 1:
                union(cur, i)
                cur_end = max(cur_end, e)
            else:
                cur, cur_end = i, e
        owner: dict[str, int] = {}
        for i, it in enumerate(its):
            for sid in it.edit.get("site_ids") or []:
                if sid in owner:
                    union(owner[sid], i)
                else:
                    owner[sid] = i
        groups: dict[int, Unit] = {}
        for i, it in enumerate(its):
            groups.setdefault(find(i), Unit(path)).items.append(it)
        units.extend(groups.values())
    for u in units:
        u.items.sort(key=lambda i: i.order)
    return units


def pack(units: list[Unit], size: int) -> tuple[list[tuple[str, list[Unit]]], list[dict[str, Any]]]:
    """(risk, units) per new batch, low risk first; plus the oversized units."""
    if size < 1:
        raise ValueError("--size must be >= 1")
    file_rank: dict[str, int] = {}
    for u in sorted(units, key=lambda u: u.first):
        file_rank.setdefault(u.path, len(file_rank))
    out: list[tuple[str, list[Unit]]] = []
    oversized: list[dict[str, Any]] = []
    for risk in io.RISKS:
        tier = sorted((u for u in units if u.risk == risk), key=lambda u: (file_rank[u.path], u.first))
        files: dict[str, list[Unit]] = {}
        for u in tier:
            files.setdefault(u.path, []).append(u)
        cur: list[Unit] = []
        load = 0

        def flush() -> None:
            nonlocal cur, load
            if cur:
                out.append((risk, cur))
            cur, load = [], 0

        for path, fus in files.items():
            total = sum(len(u.items) for u in fus)
            if total <= size and load + total > size:
                flush()          # the file fits in a fresh batch: do not split it
            for u in fus:
                n = len(u.items)
                if n > size:
                    flush()
                    out.append((risk, [u]))
                    oversized.append({"path": io.clean(path), "edits": n, "size": size})
                    continue
                if load + n > size:
                    flush()
                cur.append(u)
                load += n
        flush()
    return out, oversized


def rebatch(doc: dict[str, Any], size: int, *, risk_source: str = "batch", keep_editless: bool = False,
            sites: dict[str, dict[str, Any]] | None = None, prefix: str = "b",
            source: Path | str = "") -> tuple[dict[str, Any], dict[str, Any]]:
    """(rebatched plan, report)."""
    if risk_source not in RISK_SOURCES:
        raise ValueError(f"risk source must be one of {', '.join(RISK_SOURCES)}")
    if risk_source == "sites" and sites is None:
        raise ValueError("--risk-source sites needs sites.json (give --sites or put it next to the plan)")
    src = {str(b["id"]): b for b in doc["batches"]}
    items, merged = collect(doc, risk_source, sites)
    packed, oversized = pack(units_of(items), size)
    new_batches: list[dict[str, Any]] = []
    sources_of: list[list[str]] = []
    for risk, units in packed:
        edits, site_ids, srcs = [], [], []
        for u in units:
            for it in u.items:
                e = copy.deepcopy(it.edit)
                e["provenance"] = {"batch": it.sources[0][0], "index": it.sources[0][1]}
                if len(it.sources) > 1:
                    e["provenance"]["merged_from"] = [s for s, _ in it.sources[1:]]
                edits.append(e)
                site_ids += [s for s in e.get("site_ids") or [] if s not in site_ids]
                srcs += [s for s, _ in it.sources if s not in srcs]
        new_batches.append({"id": "", "risk": risk, "site_ids": site_ids, "edits": edits, "status": "pending",
                            "test_result": {}, "notes": ""})
        sources_of.append(srcs)
    _attach_uncovered(doc, new_batches, sources_of, sites)
    carried, dropped = [], []
    for b in doc["batches"]:
        if b.get("edits"):
            continue
        if keep_editless:
            c = copy.deepcopy(b)
            c["notes"] = io.append_note(c.get("notes"), f"carried over by plan-rebatch from {b['id']}")
            carried.append((c, [str(b["id"])]))
        else:
            dropped.append({"batch": str(b["id"]), "risk": b.get("risk"), "status": b.get("status"),
                            "sites": len(b.get("site_ids") or [])})
    final: list[tuple[dict[str, Any], list[str]]] = []
    for risk in io.RISKS:
        final += [(b, s) for b, s in zip(new_batches, sources_of) if b["risk"] == risk]
        final += [(b, s) for b, s in carried if b.get("risk") == risk]
    final += [(b, s) for b, s in carried if b.get("risk") not in io.RISK_RANK]
    for b, s in final:
        if not b["notes"]:
            b["notes"] = "plan-rebatch from " + ", ".join(f"{i} ({src[i].get('status', 'pending')})" for i in s)
    new = io.derive(doc, [b for b, _ in final])
    io.renumber(new["batches"], prefix)
    mapping = {b["id"]: s for b, s in final}
    new["notes"] = io.append_note(doc.get("notes"), f"plan-rebatch: {len(doc['batches'])} -> "
                                                    f"{len(new['batches'])} batch(es), size {size}")
    io.add_provenance(new, "plan-rebatch", source, size=size, risk_source=risk_source, batches=mapping)
    io.verify_doc(new)
    report = {"size": size, "risk_source": risk_source, "before": io.counts(doc["batches"]),
              "after": io.counts(new["batches"]), "duplicates_merged": merged, "oversized": oversized,
              "dropped_editless": dropped,
              "batches": [{"id": b["id"], "risk": b["risk"], "edits": len(b["edits"]), "sites": len(b["site_ids"]),
                           "files": [io.clean(f) for f in io.batch_files(b)], "from": mapping[b["id"]]}
                          for b in new["batches"]]}
    return new, report


def _attach_uncovered(doc: dict[str, Any], new_batches: list[dict[str, Any]], sources_of: list[list[str]],
                      sites: dict[str, dict[str, Any]] | None) -> None:
    """Sites of edit-bearing source batches that no edit names join a new batch: one at least as
    risky as the site first, then one editing the same file, then one fed by the same source batch."""
    placed = {s for b in new_batches for s in b["site_ids"]}
    for b in doc["batches"]:
        if not b.get("edits") or not new_batches:
            continue
        bid = str(b["id"])
        for sid in b.get("site_ids") or []:
            if sid in placed:
                continue
            path = io.site_path_of(sid, sites)
            site_risk = io.risk_rank(((sites or {}).get(sid) or {}).get("risk") or b.get("risk"))

            def key(i: int) -> tuple[bool, bool, bool, int]:
                nb = new_batches[i]
                return (io.risk_rank(nb["risk"]) < site_risk, not any(e.get("path") == path for e in nb["edits"]),
                        bid not in sources_of[i], i)
            target = min(range(len(new_batches)), key=key)
            new_batches[target]["site_ids"].append(sid)
            placed.add(sid)


def render_text(rep: dict[str, Any]) -> str:
    b, a = rep["before"], rep["after"]
    lines = [f"plan-rebatch size={rep['size']} risk-source={rep['risk_source']}: batches {b['batches']} -> "
             f"{a['batches']}, edits {b['edits']} -> {a['edits']} ({rep['duplicates_merged']} duplicate(s) merged)"]
    for nb in rep["batches"]:
        lines.append(f"  {nb['id']} {nb['risk']:<6} edits={nb['edits']:<3} sites={nb['sites']:<3} "
                     f"from {','.join(nb['from'])}  {' '.join(nb['files'])}")
    for o in rep["oversized"]:
        lines.append(f"  oversized: {o['path']} unit of {o['edits']} edits > size {o['size']}")
    if rep["dropped_editless"]:
        lines.append("dropped (no edits): " + ", ".join(d["batch"] for d in rep["dropped_editless"]))
    if rep.get("out"):
        lines.append(f"written: {rep['out']}")
    return "\n".join(lines) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    out = [f"## Plan rebatch (size {rep['size']})", "",
           f"{rep['before']['batches']} -> {rep['after']['batches']} batches; {rep['after']['edits']} edits; "
           f"{rep['duplicates_merged']} duplicate(s) merged.", "",
           "| Batch | Risk | Edits | Sites | From | Files |", "|---|---|--:|--:|---|---|"]
    out += [f"| {b['id']} | {b['risk']} | {b['edits']} | {b['sites']} | {', '.join(b['from'])} | "
            f"{', '.join(f'`{io.md_cell(f)}`' for f in b['files'])} |" for b in rep["batches"]]
    if rep["oversized"]:
        out += ["", "**Oversized units:** " + ", ".join(f"`{io.md_cell(o['path'])}` ({o['edits']})"
                                                        for o in rep["oversized"])]
    if rep["dropped_editless"]:
        out += ["", "**Dropped (no edits):** " + ", ".join(d["batch"] for d in rep["dropped_editless"])]
    return "\n".join(out) + "\n"


def _size(args: argparse.Namespace, cfg: dict[str, Any], conf: dict[str, Any]) -> int:
    raw = args.size if args.size is not None else conf.get("size")
    if raw is None:
        raw = (cfg.get("act") or {}).get("batch_size", 5)
    try:
        size = int(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"size must be an integer, got {raw!r}") from e
    if size < 1:
        raise ValueError("--size must be >= 1")
    return size


def cmd_plan_rebatch(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    cfg = _config(args)
    conf = feature_config(cfg, "plan-rebatch", DEFAULTS)
    size = _size(args, cfg, conf)
    risk_source = args.risk_source or str(conf["risk_source"])
    if not args.prefix or not args.prefix.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"--prefix must be alphanumeric, got {args.prefix!r}")
    plan_path = io.resolve_plan_path(args.plan, args.run)
    doc = io.load_doc(plan_path)
    sites = io.load_sites(plan_path, args.sites)
    new, rep = rebatch(doc, size, risk_source=risk_source, keep_editless=args.keep_editless, sites=sites,
                       prefix=args.prefix, source=plan_path)
    rep["source"] = io.clean(plan_path)
    if args.out is not None:
        out = io.check_out_file(args.out, [plan_path], force=args.force)
        rep["out"] = io.write_plan(out, new)
    if args.format == "text":
        rendered = render_text(rep)
    elif args.format == "md":
        rendered = render_md(rep)
    else:
        rendered = json.dumps(rep, indent=2, default=str)
    print(rendered, end="" if rendered.endswith("\n") else "\n")
    return 1 if args.fail_oversized and rep["oversized"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("plan-rebatch", help="rebuild plan batches from all edits (by file, risk, max size)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    io.add_plan_args(p)
    p.add_argument("--size", type=int, default=None, help="max edits per batch (default: config act.batch_size)")
    p.add_argument("--risk-source", choices=RISK_SOURCES, default=None,
                   help="edit risk from its source batch (default) or its sites in sites.json")
    p.add_argument("--keep-editless", action="store_true", help="carry over source batches that have no edits")
    p.add_argument("--prefix", default="b", help="batch id prefix (default b -> b01, b02...)")
    p.add_argument("--fail-oversized", action="store_true", help="exit 1 when a unit exceeds --size")
    p.add_argument("--out", type=Path, default=None, help="write the rebatched plan here (not in a run dir)")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    p.add_argument("--format", choices=FORMATS, default="json", help="report format (default json)")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_rebatch)
