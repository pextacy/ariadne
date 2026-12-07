"""Semantic diff of two plan.json files: what changed in batches and edits, not in JSON text.

Usage::

    ariadne plan-diff runs/RUN/plan.json /tmp/plan.filtered.json          # JSON report
    ariadne plan-diff runs/RUN_A runs/RUN_B --format text                  # run dirs work too
    ariadne plan-diff OLD.json NEW.json --format md --out /tmp/plan-diff.md
    ariadne plan-diff OLD.json NEW.json --exit-code                        # exit 1 when they differ

Compared:

* **plan**     spec fields (id, title, source/target API, rules, queries...), planner and notes;
* **batches**  matched by id (``--match content`` pairs them by shared edits and sites instead,
               for renumbered or rebatched plans, and lists the renames): added, removed, reordered (common batches outside the longest
               common subsequence of the two orders, with old and new positions), and per batch
               risk/status/notes changes, sites added/removed and the test verdict
               (``test_result.passed``);
* **edits**    matched across the whole plan by (path, start_line, old_text), in order when a
               key repeats; unmatched edits with the same path and old_text but another start
               line are paired as *relocated*. A matched edit is *changed* when its new_text,
               end_line, site_ids, rationale or batch differ; changed new_text comes with a
               unified text diff (``--context`` lines). The rest are added or removed.

Both inputs must load with ``ariadne apply``'s plan loader. Paths and texts in the output are
redacted with the guard's secret redaction; text diffs are clipped to ``max_diff_lines`` per
edit. Read-only: ``--out`` (a new file outside run directories) is the only write.

Output: JSON (default), ``--format text`` or ``md``. Exit 0, or 1 with ``--exit-code`` when the
plans differ; 2 on bad input. Config (``features.plan-diff``): ``context`` (3),
``max_diff_lines`` (80), ``ignore_notes`` (false).
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from typing import Any

from ariadne.features import _plan_ops_io as io

FEATURE = {
    "name": "plan-diff",
    "summary": "semantic diff of two plan.json files: batches added/removed/reordered, edits "
               "added/removed/changed/relocated, risk/status changes, text diffs; json|md|text",
    "commands": ["plan-diff"],
}

DEFAULTS: dict[str, Any] = {"context": 3, "max_diff_lines": 80, "ignore_notes": False}
FORMATS = ("json", "text", "md")
EDIT_FIELDS = ("new_text", "end_line", "site_ids", "rationale", "batch")
BATCH_FIELDS = ("risk", "status", "notes")


def lcs_ids(a: list[str], b: list[str]) -> set[str]:
    """Ids on a longest common subsequence of two id lists."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    out, i, j = set(), 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.add(a[i])
            i, j = i + 1, j + 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def text_diff(old: str, new: str, context: int, limit: int) -> list[str]:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), "old", "new", n=context, lineterm=""))
    lines = [io.clean(x) for x in lines]
    if len(lines) > limit:
        lines = lines[:limit] + [f"... ({len(lines) - limit} more line(s))"]
    return lines


def _flat(doc: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [(str(b["id"]), e) for b in doc["batches"] for e in b.get("edits") or []]


def _edit_ref(bid: str, e: dict[str, Any]) -> dict[str, Any]:
    return {"batch": bid, "path": io.clean(e.get("path")), "start_line": e.get("start_line"),
            "end_line": e.get("end_line"), "old_text": io.clean(str(e.get("old_text") or "").split("\n")[0])[:160],
            "site_ids": list(e.get("site_ids") or [])}


def diff_meta(old: dict[str, Any], new: dict[str, Any], ignore_notes: bool) -> list[dict[str, Any]]:
    out = []
    os_, ns = old.get("spec") or {}, new.get("spec") or {}
    for k in sorted(set(os_) | set(ns)):
        if os_.get(k) != ns.get(k):
            out.append({"field": f"spec.{k}", "old": _short(os_.get(k)), "new": _short(ns.get(k))})
    for k in ("planner",) + (() if ignore_notes else ("notes",)):
        if old.get(k) != new.get(k):
            out.append({"field": k, "old": _short(old.get(k)), "new": _short(new.get(k))})
    return out


def _short(v: Any, n: int = 300) -> Any:
    if isinstance(v, str):
        v = io.clean(v)
        return v if len(v) <= n else v[:n] + "..."
    if isinstance(v, (list, dict)):
        s = io.clean(json.dumps(v, default=str))
        return s if len(s) <= n else s[:n] + "..."
    return v


def match_by_content(old: dict[str, Any], new: dict[str, Any]) -> dict[str, str]:
    """new batch id -> old batch id, pairing batches by the overlap of their edits and sites.

    Greedy on Jaccard similarity of (edit keys + site ids), best pairs first, ties in plan
    order; a new batch sharing nothing with any old batch stays unmatched.
    """
    def content(b: dict[str, Any]) -> set[Any]:
        return {("e", *io.edit_key(e)) for e in b.get("edits") or []} | {("s", s) for s in b.get("site_ids") or []}

    oc = [(str(b["id"]), content(b)) for b in old["batches"]]
    nc = [(str(b["id"]), content(b)) for b in new["batches"]]
    scored = []
    for j, (nid, nset) in enumerate(nc):
        for i, (oid, oset) in enumerate(oc):
            inter = len(nset & oset)
            if inter:
                scored.append((-inter / len(nset | oset), j, i, nid, oid))
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for _, _, _, nid, oid in sorted(scored):
        if nid not in mapping and oid not in used:
            mapping[nid] = oid
            used.add(oid)
    return mapping


def _relabel(doc: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    """``doc`` with matched new batch ids replaced by the old ids they correspond to."""
    taken = set(mapping.values())
    batches = []
    for b in doc["batches"]:
        bid = str(b["id"])
        nid = mapping.get(bid) or (bid if bid not in taken else f"{bid} (new)")
        batches.append({**b, "id": nid})
    return {**doc, "batches": batches}


def diff_batches(old: dict[str, Any], new: dict[str, Any], ignore_notes: bool) -> dict[str, Any]:
    ob = {str(b["id"]): b for b in old["batches"]}
    nb = {str(b["id"]): b for b in new["batches"]}
    oids, nids = list(ob), list(nb)
    common_o = [i for i in oids if i in nb]
    common_n = [i for i in nids if i in ob]
    stay = lcs_ids(common_o, common_n)
    reordered = [{"batch": i, "old_position": oids.index(i) + 1, "new_position": nids.index(i) + 1}
                 for i in common_n if i not in stay]
    changed = []
    for i in common_n:
        a, b = ob[i], nb[i]
        fields = {}
        for f in BATCH_FIELDS:
            if f == "notes" and ignore_notes:
                continue
            if a.get(f) != b.get(f):
                fields[f] = {"old": _short(a.get(f)), "new": _short(b.get(f))}
        pa, pb = (a.get("test_result") or {}).get("passed"), (b.get("test_result") or {}).get("passed")
        if pa != pb:
            fields["test_passed"] = {"old": pa, "new": pb}
        sa, sb = a.get("site_ids") or [], b.get("site_ids") or []
        added, removed = [s for s in sb if s not in sa], [s for s in sa if s not in sb]
        if added or removed:
            fields["site_ids"] = {"added": added, "removed": removed}
        if fields:
            changed.append({"batch": i, "changes": fields})
    def brief(b: dict[str, Any]) -> dict[str, Any]:
        return {"batch": str(b["id"]), "risk": b.get("risk"), "status": b.get("status"),
                "edits": len(b.get("edits") or []), "sites": len(b.get("site_ids") or [])}
    return {"added": [brief(nb[i]) for i in nids if i not in ob], "removed": [brief(ob[i]) for i in oids if i not in nb],
            "reordered": reordered, "changed": changed}


def diff_edits(old: dict[str, Any], new: dict[str, Any], context: int, limit: int) -> dict[str, Any]:
    olds, news = _flat(old), _flat(new)
    used_o, used_n = set(), set()
    pairs: list[tuple[int, int, str]] = []
    by_key: dict[tuple[str, int, str], list[int]] = {}
    for j, (_, e) in enumerate(news):
        by_key.setdefault(io.edit_key(e), []).append(j)
    for i, (_, e) in enumerate(olds):
        cands = by_key.get(io.edit_key(e))
        if cands:
            j = cands.pop(0)
            pairs.append((i, j, "matched"))
            used_o.add(i)
            used_n.add(j)
    loose: dict[tuple[str, str], list[int]] = {}
    for j, (_, e) in enumerate(news):
        if j not in used_n:
            loose.setdefault((str(e.get("path")), str(e.get("old_text") or "")), []).append(j)
    for i, (_, e) in enumerate(olds):
        if i in used_o:
            continue
        cands = loose.get((str(e.get("path")), str(e.get("old_text") or "")))
        if cands and str(e.get("old_text") or ""):
            j = cands.pop(0)
            pairs.append((i, j, "relocated"))
            used_o.add(i)
            used_n.add(j)
    changed, relocated = [], []
    for i, j, how in sorted(pairs, key=lambda p: p[1]):
        (ob, oe), (nb, ne) = olds[i], news[j]
        diffs: dict[str, Any] = {}
        for f in EDIT_FIELDS:
            a, b = (ob, nb) if f == "batch" else (oe.get(f), ne.get(f))
            if f == "site_ids":
                a, b = list(a or []), list(b or [])
            if a != b:
                diffs[f] = {"old": _short(a), "new": _short(b)} if f != "new_text" else True
        if how == "relocated":
            diffs["start_line"] = {"old": oe.get("start_line"), "new": ne.get("start_line")}
        if not diffs:
            continue
        row = {**_edit_ref(nb, ne), "old_batch": ob, "fields": sorted(diffs), "changes": {
            k: v for k, v in diffs.items() if k != "new_text"}}
        if "new_text" in diffs:
            row["text_diff"] = text_diff(str(oe.get("new_text") or ""), str(ne.get("new_text") or ""), context, limit)
        (relocated if how == "relocated" else changed).append(row)
    return {"added": [_edit_ref(*news[j]) for j in range(len(news)) if j not in used_n],
            "removed": [_edit_ref(*olds[i]) for i in range(len(olds)) if i not in used_o],
            "changed": changed, "relocated": relocated, "unchanged": len(pairs) - len(changed) - len(relocated)}


def diff_plans(old: dict[str, Any], new: dict[str, Any], *, context: int = 3, max_diff_lines: int = 80,
               ignore_notes: bool = False, match: str = "id") -> dict[str, Any]:
    meta = diff_meta(old, new, ignore_notes)
    renamed: list[dict[str, str]] = []
    if match == "content":
        mapping = match_by_content(old, new)
        renamed = [{"new": n, "old": o} for n, o in mapping.items() if n != o]
        new = _relabel(new, mapping)
    elif match != "id":
        raise ValueError(f"--match must be id or content, got {match!r}")
    batches = diff_batches(old, new, ignore_notes)
    edits = diff_edits(old, new, context, max_diff_lines)
    batches["renamed"] = renamed
    summary = {"plan_fields_changed": len(meta),
               **{f"batches_{k}": len(v) for k, v in batches.items()},
               **{f"edits_{k}": (len(v) if isinstance(v, list) else v) for k, v in edits.items()}}
    different = any(v for k, v in summary.items() if k != "edits_unchanged")
    return {"identical": not different, "match": match, "summary": summary, "plan": meta, "batches": batches, "edits": edits,
            "old_counts": io.counts(old["batches"]), "new_counts": io.counts(new["batches"])}


def _loc(e: dict[str, Any]) -> str:
    return f"{e['batch']} {e['path']}:{e['start_line']}"


def _clip(v: Any, n: int = 70) -> str:
    t = " ".join(str(v).split()) if v not in (None, "") else repr(v)
    return t if len(t) <= n else t[: n - 3] + "..."


def render_text(rep: dict[str, Any]) -> str:
    if rep["identical"]:
        return f"plans are identical ({rep['old']} == {rep['new']})\n"
    s = rep["summary"]
    lines = [f"--- {rep['old']}", f"+++ {rep['new']}",
             f"batches: +{s['batches_added']} -{s['batches_removed']} ~{s['batches_changed']} "
             f"moved {s['batches_reordered']}; edits: +{s['edits_added']} -{s['edits_removed']} "
             f"~{s['edits_changed']} relocated {s['edits_relocated']} (unchanged {s['edits_unchanged']})"]
    lines += [f"  plan {m['field']}: {_clip(m['old'])} -> {_clip(m['new'])}" for m in rep["plan"]]
    b = rep["batches"]
    lines += [f"= batch {x['new']} matches old {x['old']}" for x in b["renamed"]]
    lines += [f"+ batch {x['batch']} ({x['risk']}, {x['status']}, {x['edits']} edit(s))" for x in b["added"]]
    lines += [f"- batch {x['batch']} ({x['risk']}, {x['status']}, {x['edits']} edit(s))" for x in b["removed"]]
    lines += [f"~ batch {x['batch']} moved {x['old_position']} -> {x['new_position']}" for x in b["reordered"]]
    for x in b["changed"]:
        parts = []
        for k, v in x["changes"].items():
            parts.append(f"sites +{len(v['added'])}/-{len(v['removed'])}" if k == "site_ids"
                         else f"{k} {_clip(v['old'])} -> {_clip(v['new'])}")
        lines.append(f"~ batch {x['batch']}: " + "; ".join(parts))
    e = rep["edits"]
    lines += [f"+ edit {_loc(x)}  {x['old_text']}" for x in e["added"]]
    lines += [f"- edit {_loc(x)}  {x['old_text']}" for x in e["removed"]]
    for x in e["relocated"] + e["changed"]:
        lines.append(f"~ edit {_loc(x)} [{', '.join(x['fields'])}]")
        lines += ["    " + t for t in x.get("text_diff", [])[2:]]
    return "\n".join(lines) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    out = ["## Plan diff", "", f"`{io.md_cell(rep['old'])}` -> `{io.md_cell(rep['new'])}`", ""]
    if rep["identical"]:
        return "\n".join(out + ["The plans are identical."]) + "\n"
    out += ["| | Added | Removed | Changed | Moved/relocated |", "|---|--:|--:|--:|--:|",
            f"| Batches | {s['batches_added']} | {s['batches_removed']} | {s['batches_changed']} | {s['batches_reordered']} |",
            f"| Edits | {s['edits_added']} | {s['edits_removed']} | {s['edits_changed']} | {s['edits_relocated']} |"]
    if rep["plan"]:
        out += ["", "### Plan fields", ""] + [f"- `{m['field']}` changed" for m in rep["plan"]]
    b = rep["batches"]
    if b["changed"] or b["reordered"]:
        out += ["", "### Batch changes", "", "| Batch | Change |", "|---|---|"]
        out += [f"| {x['batch']} | moved {x['old_position']} -> {x['new_position']} |" for x in b["reordered"]]
        out += [f"| {x['batch']} | {io.md_cell(', '.join(sorted(x['changes'])))} |" for x in b["changed"]]
    e = rep["edits"]
    rows = [("added", x) for x in e["added"]] + [("removed", x) for x in e["removed"]] + \
        [("relocated", x) for x in e["relocated"]] + [("changed", x) for x in e["changed"]]
    if rows:
        out += ["", "### Edits", "", "| Change | Batch | Path | Line | Fields |", "|---|---|---|--:|---|"]
        out += [f"| {k} | {x['batch']} | `{io.md_cell(x['path'])}` | {x['start_line']} | "
                f"{io.md_cell(', '.join(x.get('fields', [])))} |" for k, x in rows]
    for x in e["changed"] + e["relocated"]:
        if x.get("text_diff"):
            out += ["", f"`{io.md_cell(x['path'])}:{x['start_line']}` ({x['batch']})", "", "```diff",
                    *x["text_diff"], "```"]
    return "\n".join(out) + "\n"


def _load(p: Path) -> tuple[Path, dict[str, Any]]:
    path = io.resolve_plan_path(p)
    return path, io.load_doc(path)


def cmd_plan_diff(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "plan-diff", DEFAULTS)
    context = int(args.context if args.context is not None else conf["context"])
    limit = int(conf["max_diff_lines"])
    if context < 0 or limit < 1:
        raise ValueError("--context must be >= 0 and max_diff_lines >= 1")
    old_path, old = _load(args.old)
    new_path, new = _load(args.new)
    rep = {"old": io.clean(old_path), "new": io.clean(new_path),
           **diff_plans(old, new, context=context, max_diff_lines=limit,
                        ignore_notes=bool(args.ignore_notes or conf["ignore_notes"]), match=args.match)}
    if args.format == "text":
        rendered = render_text(rep)
    elif args.format == "md":
        rendered = render_md(rep)
    else:
        rendered = json.dumps(rep, indent=2, default=str)
    io.emit(rendered, args.out, args.format, {"identical": rep["identical"], "summary": rep["summary"]})
    return 1 if args.exit_code and not rep["identical"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("plan-diff", help="semantic diff of two plan.json files (batches and edits)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", type=Path, help="old plan.json (or run dir)")
    p.add_argument("new", type=Path, help="new plan.json (or run dir)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--context", type=int, default=None, help="context lines in text diffs (default: config, 3)")
    p.add_argument("--match", choices=("id", "content"), default="id",
                   help="pair batches by id (default) or by shared edits/sites (for renumbered/rebatched plans)")
    p.add_argument("--ignore-notes", action="store_true", help="do not report plan/batch notes changes")
    p.add_argument("--exit-code", action="store_true", help="exit 1 when the plans differ")
    p.add_argument("--out", type=Path, default=None, help="write the report here (new file, not in a run dir)")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_diff)
