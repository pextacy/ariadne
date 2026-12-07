"""Keep or drop edits and batches of a plan.json by path, risk, site tag, batch id or status.

Usage::

    ariadne plan-filter --run runs/RUN --exclude 'tests/**'                    # report only
    ariadne plan-filter --run RUN --include 'simple_salesforce/*.py' --risk low,medium --out /tmp/p.json
    ariadne plan-filter --run RUN --tag touches-auth --exclude-tag touches-money --out /tmp/p.json
    ariadne plan-filter --run RUN --batch b01,b02 --renumber --out /tmp/p.json
    ariadne plan-filter --run RUN --status rolled_back,skipped --skip-batch b07 --out /tmp/retry.json

Filters (all optional, combined with AND):

* ``--include GLOB`` / ``--exclude GLOB`` (repeatable) -- path globs over edit paths and the
  paths of sites (``*`` stays within a directory, ``**`` crosses them, a glob without ``/``
  matches at any depth). An edit is kept when it matches some ``--include`` (if any) and no
  ``--exclude``;
* ``--tag T1,T2`` / ``--exclude-tag T`` -- site tags from sites.json (``--sites`` or next to
  the plan): an edit is kept when one of its sites has a wanted tag and none has an excluded
  tag (an edit without sites has no tags);
* ``--risk``, ``--status``, ``--batch``, ``--skip-batch`` -- whole batches by risk, status, id.

A site stays in its batch while a kept edit references it; a site no edit of its batch
references is judged by its own path and tags. Batches emptied by the filter (they had edits
and none is left, or no site and no edit is left) are dropped unless ``--keep-empty``.
``--renumber`` renames the remaining batches ``b01``, ``b02``... in order. ``--reset-status``
sets kept batches back to ``pending`` (to re-apply them).

The report lists every removed batch and edit with the reason, plus before/after counts.
The filtered plan is checked with ``ariadne apply``'s loader and written only with ``--out``
(never inside a run directory or over an existing file without ``--force``). Exit 0; 1 when
nothing is left (no batch; nothing is written unless ``--allow-empty``); 2 on bad input.
Paths and snippets in the report are redacted. Config (``features.plan-filter``):
``max_listed`` (200) removed edits listed in the report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ariadne.features import _plan_ops_io as io

FEATURE = {
    "name": "plan-filter",
    "summary": "keep/drop plan edits and batches by path globs, risk, site tags, batch ids or status; "
               "drops emptied batches, optional renumbering; writes --out",
    "commands": ["plan-filter"],
}

DEFAULTS: dict[str, Any] = {"max_listed": 200}
FORMATS = ("json", "text", "md")


class Criteria:
    """Parsed filters; ``edit_reason``/``site_reason`` say why something goes (None = it stays)."""

    def __init__(self, *, include: list[str] | None = None, exclude: list[str] | None = None,
                 tags: list[str] | None = None, exclude_tags: list[str] | None = None,
                 risks: list[str] | None = None, statuses: list[str] | None = None,
                 batches: list[str] | None = None, skip_batches: list[str] | None = None,
                 sites: dict[str, dict[str, Any]] | None = None) -> None:
        from ariadne.features.risk_override import glob_to_regex

        def norm(g: str) -> str:
            return g[2:] if g.startswith("./") else g

        self.include = [(g, glob_to_regex(norm(g))) for g in include or [] if g]
        self.exclude = [(g, glob_to_regex(norm(g))) for g in exclude or [] if g]
        self.tags = set(tags or [])
        self.exclude_tags = set(exclude_tags or [])
        self.risks = set(risks or [])
        self.statuses = set(statuses or [])
        self.batches = list(batches or [])
        self.skip_batches = set(skip_batches or [])
        self.sites = sites
        if (self.tags or self.exclude_tags) and sites is None:
            raise ValueError("--tag/--exclude-tag need sites.json (give --sites or put it next to the plan)")

    def batch_reason(self, b: dict[str, Any]) -> str | None:
        bid = str(b.get("id"))
        if self.batches and bid not in self.batches:
            return "batch not in --batch"
        if bid in self.skip_batches:
            return "batch in --skip-batch"
        if self.risks and b.get("risk") not in self.risks:
            return f"risk {b.get('risk')} not in --risk"
        if self.statuses and b.get("status", "pending") not in self.statuses:
            return f"status {b.get('status', 'pending')} not in --status"
        return None

    def path_reason(self, path: str) -> str | None:
        p = path[2:] if path.startswith("./") else path
        if self.include and not any(rx.match(p) for _, rx in self.include):
            return "path matches no --include"
        hit = next((g for g, rx in self.exclude if rx.match(p)), None)
        return f"path matches --exclude {hit}" if hit else None

    def tag_reason(self, site_ids: list[str]) -> str | None:
        if not (self.tags or self.exclude_tags):
            return None
        tags = {t for s in site_ids for t in ((self.sites or {}).get(s) or {}).get("tags") or []}
        bad = sorted(tags & self.exclude_tags)
        if bad:
            return f"site tag {bad[0]} in --exclude-tag"
        if self.tags and not tags & self.tags:
            return "no site tag in --tag"
        return None

    def edit_reason(self, e: dict[str, Any]) -> str | None:
        return self.path_reason(str(e.get("path"))) or self.tag_reason(list(e.get("site_ids") or []))

    def site_reason(self, sid: str) -> str | None:
        return self.path_reason(io.site_path_of(sid, self.sites)) or self.tag_reason([sid])


def filter_plan(doc: dict[str, Any], crit: Criteria, *, keep_empty: bool = False, renumber: bool = False,
                reset_status: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """(filtered plan, report of what was removed)."""
    unknown = [b for b in crit.batches + sorted(crit.skip_batches) if b not in {str(x["id"]) for x in doc["batches"]}]
    if unknown:
        raise ValueError(f"unknown batch id(s): {', '.join(unknown)}")
    kept: list[dict[str, Any]] = []
    removed_batches: list[dict[str, Any]] = []
    removed_edits: list[dict[str, Any]] = []
    removed_sites = 0
    for b in doc["batches"]:
        bid = str(b["id"])
        why = crit.batch_reason(b)
        if why:
            removed_batches.append({"batch": bid, "reason": why, "edits": len(b["edits"]), "sites": len(b["site_ids"])})
            continue
        reasons: dict[int, str] = {}
        for e in b["edits"]:
            r = crit.edit_reason(e)
            if r:
                reasons[id(e)] = r
        sub, dropped, gone = io.restrict_batch(b, lambda e: id(e) not in reasons, lambda s: crit.site_reason(s) is None)
        removed_sites += len(gone)
        removed_edits += [{"batch": bid, "path": io.clean(e.get("path")), "start_line": e.get("start_line"),
                           "reason": reasons[id(e)], "old_text": io.clean(str(e.get("old_text") or "").split("\n")[0])}
                          for e in dropped]
        emptied = (b["edits"] and not sub["edits"]) or (not sub["edits"] and not sub["site_ids"])
        if emptied and not keep_empty:
            cause = next((reasons[id(e)] for e in dropped), None) or next(
                (r for r in (crit.site_reason(x) for x in gone) if r), None)
            removed_batches.append({"batch": bid, "reason": "emptied by the filter" + (f" ({cause})" if cause else ""),
                                    "edits": len(b["edits"]), "sites": len(b["site_ids"])})
            continue
        if dropped or gone:
            sub["notes"] = io.append_note(sub.get("notes"), f"plan-filter removed {len(dropped)} edit(s), "
                                                            f"{len(gone)} site(s)")
        if reset_status and sub.get("status") != "pending":
            sub["status"], sub["test_result"] = "pending", {}
        kept.append(sub)
    new = io.derive(doc, kept)
    mapping = io.renumber(new["batches"]) if renumber else {}
    report = {"before": io.counts(doc["batches"]), "after": io.counts(new["batches"]),
              "removed_batches": removed_batches, "removed_edits": removed_edits,
              "removed_sites": removed_sites, "renumbered": mapping}
    new["notes"] = io.append_note(doc.get("notes"), f"plan-filter: {report['after']['batches']} of "
                                                    f"{report['before']['batches']} batch(es) kept")
    return new, report


def render_text(rep: dict[str, Any]) -> str:
    b, a = rep["before"], rep["after"]
    lines = [f"plan-filter: batches {b['batches']} -> {a['batches']}, edits {b['edits']} -> {a['edits']}, "
             f"sites {b['sites']} -> {a['sites']}"]
    lines += [f"  - batch {r['batch']}: {r['reason']}" for r in rep["removed_batches"]]
    lines += [f"  - edit {r['batch']} {r['path']}:{r['start_line']}: {r['reason']}" for r in rep["removed_edits"]]
    if rep.get("renumbered"):
        lines.append("renumbered: " + ", ".join(f"{k}->{v}" for k, v in rep["renumbered"].items() if k != v))
    if rep.get("out"):
        lines.append(f"written: {rep['out']}")
    return "\n".join(lines) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    b, a = rep["before"], rep["after"]
    out = ["## Plan filter", "", "| | Before | After |", "|---|--:|--:|",
           f"| Batches | {b['batches']} | {a['batches']} |", f"| Edits | {b['edits']} | {a['edits']} |",
           f"| Sites | {b['sites']} | {a['sites']} |"]
    if rep["removed_batches"]:
        out += ["", "### Removed batches", "", "| Batch | Reason |", "|---|---|"]
        out += [f"| {r['batch']} | {io.md_cell(r['reason'])} |" for r in rep["removed_batches"]]
    if rep["removed_edits"]:
        out += ["", "### Removed edits", "", "| Batch | Path | Line | Reason |", "|---|---|--:|---|"]
        out += [f"| {r['batch']} | `{io.md_cell(r['path'])}` | {r['start_line']} | {io.md_cell(r['reason'])} |"
                for r in rep["removed_edits"]]
    return "\n".join(out) + "\n"


def cmd_plan_filter(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "plan-filter", DEFAULTS)
    max_listed = int(conf["max_listed"])
    plan_path = io.resolve_plan_path(args.plan, args.run)
    doc = io.load_doc(plan_path)
    tags, xtags = io.id_list(args.tag), io.id_list(args.exclude_tag)
    sites = io.load_sites(plan_path, args.sites)
    crit = Criteria(include=args.include, exclude=args.exclude, tags=tags, exclude_tags=xtags,
                    risks=io.checked_values(args.risk, io.RISKS, "risk"),
                    statuses=io.checked_values(args.status, io.BATCH_STATUSES, "status"),
                    batches=io.id_list(args.batch), skip_batches=io.id_list(args.skip_batch), sites=sites)
    new, rep = filter_plan(doc, crit, keep_empty=args.keep_empty, renumber=args.renumber,
                           reset_status=args.reset_status)
    io.add_provenance(new, "plan-filter", plan_path, include=args.include or [], exclude=args.exclude or [],
                      tags=tags, exclude_tags=xtags, risk=args.risk, status=args.status, batch=args.batch,
                      skip_batch=args.skip_batch, renumbered=rep["renumbered"])
    io.verify_doc(new)
    rep["source"] = io.clean(plan_path)
    empty = not new["batches"]
    if len(rep["removed_edits"]) > max_listed:
        rep["removed_edits_truncated"] = len(rep["removed_edits"]) - max_listed
        rep["removed_edits"] = rep["removed_edits"][:max_listed]
    if args.out is not None and (not empty or args.allow_empty):
        out = io.check_out_file(args.out, [plan_path], force=args.force)
        rep["out"] = io.write_plan(out, new)
    if args.format == "text":
        rendered = render_text(rep)
    elif args.format == "md":
        rendered = render_md(rep)
    else:
        rendered = json.dumps(rep, indent=2, default=str)
    print(rendered, end="" if rendered.endswith("\n") else "\n")
    return 1 if empty else 0


def register(sub: Any) -> None:
    p = sub.add_parser("plan-filter", help="keep/drop plan edits and batches by path, risk, tag, id or status",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    io.add_plan_args(p)
    p.add_argument("--include", action="append", metavar="GLOB", help="keep only edits/sites under these paths")
    p.add_argument("--exclude", action="append", metavar="GLOB", help="drop edits/sites under these paths")
    p.add_argument("--tag", action="append", help="keep edits whose sites carry one of these tags (comma list)")
    p.add_argument("--exclude-tag", action="append", help="drop edits whose sites carry one of these tags")
    p.add_argument("--risk", default=None, help="keep batches of these risks (comma list: low,medium,high)")
    p.add_argument("--status", default=None, help="keep batches with these statuses (comma list)")
    p.add_argument("--batch", action="append", help="keep only these batch ids (comma list, repeatable)")
    p.add_argument("--skip-batch", action="append", help="drop these batch ids (comma list, repeatable)")
    p.add_argument("--keep-empty", action="store_true", help="keep batches the filter emptied")
    p.add_argument("--renumber", action="store_true", help="rename remaining batches b01, b02... in order")
    p.add_argument("--reset-status", action="store_true", help="set remaining batches back to pending")
    p.add_argument("--allow-empty", action="store_true", help="write --out even when no batch is left")
    p.add_argument("--out", type=Path, default=None, help="write the filtered plan here (not in a run dir)")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    p.add_argument("--format", choices=FORMATS, default="json", help="report format (default json)")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_filter)
