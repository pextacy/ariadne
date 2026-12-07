"""Statistics of a plan.json: batches, edits, files, changed lines, risk/tag mix, sizes, rules.

Usage::

    ariadne plan-stats --run runs/RUN                       # JSON
    ariadne plan-stats --plan plan.json --format text
    ariadne plan-stats --run RUN --format md --top 5 --out /tmp/plan-stats.md
    ariadne plan-stats --run RUN --sites other/sites.json   # tags/site risks from another sites.json

Reports, all computed from the plan alone (the repo is never read):

* **totals** -- batches, edits, distinct files, sites (in batches / covered by an edit /
  without an edit), batches without edits, insertions and file creations;
* **lines** -- an estimate of the changed lines: per edit, ``old_text`` and ``new_text`` are
  compared line by line (``difflib``) giving ``added``/``removed``; plus the raw size of the
  replaced and replacing text (``old_lines``/``new_lines``);
* **by risk / by status** -- batches and edits per batch risk and per status;
* **tags** (with sites.json, ``--sites`` or next to the plan) -- sites and edits per site tag,
  and site risks;
* **batch size histogram** -- batches per edit-count bucket (0, 1, 2-3, 4-7, 8-15, 16-31, ...);
* **largest batches / files** -- the ``--top`` N by edits (then changed lines);
* **rules** -- how many edits each rule of the plan's spec produced (a rule counts when its
  ``note`` appears in the edit's rationale), and the most common rationales (planner prefix
  such as ``offline-rules:`` stripped, split at ``;``).

Output: JSON (default), ``--format text`` or ``md``; ``--out FILE`` writes the rendering to a
file (never into a run directory) and prints a short JSON summary. Paths and rationales pass
through ``ariadne.guard.policy.redact``. Exit 0; 2 on bad input. Config
(``features.plan-stats``): ``top`` (10), ``max_rationales`` (15).
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features import _plan_ops_io as io

FEATURE = {
    "name": "plan-stats",
    "summary": "statistics of a plan.json: batches, edits, files, changed-lines estimate, risk/status/tag mix, "
               "batch size histogram, largest batches/files, spec rules used",
    "commands": ["plan-stats"],
}

DEFAULTS: dict[str, Any] = {"top": 10, "max_rationales": 15}
FORMATS = ("json", "text", "md")
UNTAGGED = "(untagged)"
_PREFIX = re.compile(r"^[\w.\- ]+(?:\([^)]*\))?:\s+")


def text_lines(text: str) -> list[str]:
    if not text:
        return []
    lines = text.split("\n")
    return lines[:-1] if text.endswith("\n") else lines


def line_delta(old: str, new: str) -> tuple[int, int]:
    """(added, removed) lines between ``old_text`` and ``new_text``."""
    a, b = text_lines(old), text_lines(new)
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1
    return added, removed


def bucket(n: int) -> str:
    """Histogram bucket of an edit count: 0, 1, 2-3, 4-7, 8-15..."""
    if n <= 1:
        return str(n)
    lo = 1 << (n.bit_length() - 1)
    return f"{lo}-{2 * lo - 1}"


def rationale_parts(rationale: str) -> list[str]:
    """``"offline-rules: a; b"`` -> ``["a", "b"]``."""
    text = _PREFIX.sub("", str(rationale or "").strip(), count=1)
    return [p.strip() for p in text.split(";") if p.strip()]


def _tags(site: Any) -> list[str]:
    """A site's tags as strings; malformed ``tags`` values (not a list) count as none."""
    tags = site.get("tags") if isinstance(site, dict) else None
    return [str(t) for t in tags] if isinstance(tags, list) else []


def _rule_label(rule: dict[str, Any], i: int) -> str:
    return str(rule.get("note") or rule.get("id") or rule.get("match") or rule.get("file_match") or f"rule {i + 1}")


def compute(doc: dict[str, Any], sites: dict[str, dict[str, Any]] | None = None, *, top: int = 10,
            max_rationales: int = 15) -> dict[str, Any]:
    batches = doc["batches"]
    by_risk = {r: {"batches": 0, "edits": 0} for r in io.RISKS}
    by_status: dict[str, dict[str, int]] = {}
    files: dict[str, dict[str, Any]] = {}
    hist: Counter[str] = Counter()
    batch_rows = []
    tot_added = tot_removed = old_lines = new_lines = insertions = creations = 0
    site_tag: Counter[str] = Counter()
    edit_tag: Counter[str] = Counter()
    site_risk: Counter[str] = Counter()
    rationales: Counter[str] = Counter()
    rules = [r for r in (doc.get("spec") or {}).get("rules") or [] if isinstance(r, dict)]
    rule_hits = [0] * len(rules)
    rule_notes = [str(r.get("note") or "").strip() for r in rules]
    in_batches: set[str] = set()
    covered: set[str] = set()
    for b in batches:
        edits = b.get("edits") or []
        risk = str(b.get("risk"))
        status = str(b.get("status", "pending"))
        by_risk.setdefault(risk, {"batches": 0, "edits": 0})
        by_risk[risk]["batches"] += 1
        by_risk[risk]["edits"] += len(edits)
        st = by_status.setdefault(status, {"batches": 0, "edits": 0})
        st["batches"] += 1
        st["edits"] += len(edits)
        hist[bucket(len(edits))] += 1
        in_batches.update(str(s) for s in b.get("site_ids") or [])
        b_added = b_removed = 0
        for e in edits:
            old, new = str(e.get("old_text") or ""), str(e.get("new_text") or "")
            added, removed = line_delta(old, new)
            b_added += added
            b_removed += removed
            old_lines += len(text_lines(old))
            new_lines += len(text_lines(new))
            if not old:
                insertions += 1
                if int(e.get("start_line") or 0) == 1 and int(e.get("end_line") or 0) == 0:
                    creations += 1
            path = str(e.get("path"))
            f = files.setdefault(path, {"path": path, "edits": 0, "added": 0, "removed": 0, "batches": set()})
            f["edits"] += 1
            f["added"] += added
            f["removed"] += removed
            f["batches"].add(str(b["id"]))
            sids = [str(s) for s in e.get("site_ids") or []]
            covered.update(sids)
            if sites is not None:
                tags = {t for s in sids for t in _tags(sites.get(s))}
                for t in sorted(tags) or [UNTAGGED]:
                    edit_tag[t] += 1
            rat = str(e.get("rationale") or "")
            for part in rationale_parts(rat):
                rationales[part[:120]] += 1
            for i, note in enumerate(rule_notes):
                if note and note in rat:
                    rule_hits[i] += 1
        tot_added += b_added
        tot_removed += b_removed
        batch_rows.append({"id": str(b["id"]), "risk": risk, "status": status, "edits": len(edits),
                           "sites": len(b.get("site_ids") or []), "files": len(io.batch_files(b, sites)),
                           "added": b_added, "removed": b_removed})
    if sites is not None:
        for sid in sorted(in_batches | covered):
            s = sites.get(sid)
            if s is None:
                continue
            for t in sorted(set(_tags(s))) or [UNTAGGED]:
                site_tag[t] += 1
            site_risk[str(s.get("risk") or "unknown")] += 1
    n_edits = sum(len(b.get("edits") or []) for b in batches)
    file_rows = sorted(({**f, "batches": sorted(f["batches"]), "path": io.clean(f["path"])} for f in files.values()),
                       key=lambda f: (-f["edits"], -(f["added"] + f["removed"]), f["path"]))
    order = sorted(hist, key=lambda k: int(k.split("-")[0]))
    rep: dict[str, Any] = {
        "spec": (doc.get("spec") or {}).get("id"), "planner": doc.get("planner", ""),
        "totals": {"batches": len(batches), "edits": n_edits, "files": len(files),
                   "sites_in_batches": len(in_batches), "sites_with_edit": len(covered),
                   "sites_without_edit": len(in_batches - covered),
                   "batches_without_edits": sum(1 for b in batches if not b.get("edits")),
                   "insertions": insertions, "file_creations": creations,
                   "mean_edits_per_batch": round(n_edits / len(batches), 2) if batches else 0.0,
                   "max_edits_per_batch": max((len(b.get("edits") or []) for b in batches), default=0)},
        "lines": {"added": tot_added, "removed": tot_removed, "changed": tot_added + tot_removed,
                  "old_lines": old_lines, "new_lines": new_lines},
        "by_risk": by_risk, "by_status": dict(sorted(by_status.items())),
        "batch_size_histogram": {k: hist[k] for k in order},
        "largest_batches": sorted(batch_rows, key=lambda r: (-r["edits"], -(r["added"] + r["removed"]), r["id"]))[:top],
        "largest_files": file_rows[:top],
        "rules": {"spec_rules": len(rules),
                  "used": [{"rule": io.clean(_rule_label(r, i)), "scope": r.get("scope", ""), "edits": rule_hits[i]}
                           for i, r in enumerate(rules) if rule_hits[i]],
                  "unused": [io.clean(_rule_label(r, i)) for i, r in enumerate(rules) if not rule_hits[i]],
                  "rationales": [{"rationale": io.clean(k), "edits": v}
                                 for k, v in sorted(rationales.items(), key=lambda kv: (-kv[1], kv[0]))[:max_rationales]]},
        "sites_available": sites is not None,
    }
    rep["rules"]["used"].sort(key=lambda r: (-r["edits"], r["rule"]))
    if sites is not None:
        rep["tags"] = {"sites": dict(sorted(site_tag.items(), key=lambda kv: (-kv[1], kv[0]))),
                       "edits": dict(sorted(edit_tag.items(), key=lambda kv: (-kv[1], kv[0]))),
                       "site_risk": dict(sorted(site_risk.items()))}
    return rep


def _bar(n: int, peak: int, width: int = 30) -> str:
    return "#" * max(1 if n else 0, round(width * n / peak)) if peak else ""


def render_text(rep: dict[str, Any]) -> str:
    t, ln = rep["totals"], rep["lines"]
    out = [f"plan-stats: spec {rep['spec']} ({rep['planner']})",
           f"  batches {t['batches']}  edits {t['edits']}  files {t['files']}  sites {t['sites_in_batches']} "
           f"({t['sites_with_edit']} with an edit)  batches without edits {t['batches_without_edits']}",
           f"  lines  +{ln['added']} -{ln['removed']}  (~{ln['changed']} changed; old {ln['old_lines']}, new {ln['new_lines']})",
           "risk:   " + "  ".join(f"{r}={v['batches']}b/{v['edits']}e" for r, v in rep["by_risk"].items()),
           "status: " + "  ".join(f"{s}={v['batches']}b/{v['edits']}e" for s, v in rep["by_status"].items()),
           "batch size histogram (edits per batch):"]
    peak = max(rep["batch_size_histogram"].values(), default=0)
    out += [f"  {k:>7} {v:>4} {_bar(v, peak)}" for k, v in rep["batch_size_histogram"].items()]
    if rep.get("tags"):
        out.append("tags (sites): " + ", ".join(f"{k}={v}" for k, v in rep["tags"]["sites"].items()))
        out.append("tags (edits): " + ", ".join(f"{k}={v}" for k, v in rep["tags"]["edits"].items()))
    out.append("largest batches:")
    out += [f"  {b['id']:<6} {b['risk']:<7} {b['status']:<12} edits={b['edits']:<4} +{b['added']} -{b['removed']}"
            for b in rep["largest_batches"]]
    out.append("largest files:")
    out += [f"  {f['path']}  edits={f['edits']} +{f['added']} -{f['removed']} batches={len(f['batches'])}"
            for f in rep["largest_files"]]
    r = rep["rules"]
    out.append(f"rules used: {len(r['used'])}/{r['spec_rules']}")
    out += [f"  {u['edits']:>4}  {u['rule']}" for u in r["used"]]
    if r["rationales"]:
        out.append("rationales:")
        out += [f"  {x['edits']:>4}  {x['rationale']}" for x in r["rationales"]]
    return "\n".join(out) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    t, ln = rep["totals"], rep["lines"]
    out = [f"## Plan statistics: `{io.md_cell(rep['spec'])}`", "", "| Metric | Value |", "|---|--:|",
           f"| Batches | {t['batches']} |", f"| Edits | {t['edits']} |", f"| Files | {t['files']} |",
           f"| Sites in batches | {t['sites_in_batches']} |", f"| Sites with an edit | {t['sites_with_edit']} |",
           f"| Batches without edits | {t['batches_without_edits']} |",
           f"| Lines added / removed | +{ln['added']} / -{ln['removed']} |",
           "", "### Risk and status", "", "| Group | Batches | Edits |", "|---|--:|--:|"]
    out += [f"| risk {r} | {v['batches']} | {v['edits']} |" for r, v in rep["by_risk"].items()]
    out += [f"| status {s} | {v['batches']} | {v['edits']} |" for s, v in rep["by_status"].items()]
    out += ["", "### Batch size histogram", "", "| Edits per batch | Batches |", "|---|--:|"]
    out += [f"| {k} | {v} |" for k, v in rep["batch_size_histogram"].items()]
    if rep.get("tags"):
        out += ["", "### Tags", "", "| Tag | Sites | Edits |", "|---|--:|--:|"]
        tags = list(dict.fromkeys(list(rep["tags"]["sites"]) + list(rep["tags"]["edits"])))
        out += [f"| {io.md_cell(k)} | {rep['tags']['sites'].get(k, 0)} | {rep['tags']['edits'].get(k, 0)} |" for k in tags]
    out += ["", "### Largest batches", "", "| Batch | Risk | Status | Edits | Files | +/- |", "|---|---|---|--:|--:|---|"]
    out += [f"| {io.md_cell(b['id'])} | {io.md_cell(b['risk'])} | {io.md_cell(b['status'])} | {b['edits']} | {b['files']} | +{b['added']} / -{b['removed']} |"
            for b in rep["largest_batches"]]
    out += ["", "### Largest files", "", "| File | Edits | Batches | +/- |", "|---|--:|--:|---|"]
    out += [f"| `{io.md_cell(f['path'])}` | {f['edits']} | {len(f['batches'])} | +{f['added']} / -{f['removed']} |"
            for f in rep["largest_files"]]
    r = rep["rules"]
    out += ["", f"### Rules used ({len(r['used'])}/{r['spec_rules']})", "", "| Rule | Scope | Edits |", "|---|---|--:|"]
    out += [f"| {io.md_cell(u['rule'])} | {io.md_cell(u['scope'])} | {u['edits']} |" for u in r["used"]]
    if r["rationales"]:
        out += ["", "### Rationales", "", "| Rationale | Edits |", "|---|--:|"]
        out += [f"| {io.md_cell(x['rationale'])} | {x['edits']} |" for x in r["rationales"]]
    return "\n".join(out) + "\n"


def cmd_plan_stats(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "plan-stats", DEFAULTS)
    top = int(args.top if args.top is not None else conf["top"])
    if top < 1:
        raise ValueError("--top must be >= 1")
    max_rationales = int(conf["max_rationales"])
    if max_rationales < 0:
        raise ValueError("features.plan-stats.max_rationales must be >= 0")
    plan_path = io.resolve_plan_path(args.plan, args.run)
    doc = io.load_doc(plan_path)
    sites = io.load_sites(plan_path, args.sites)
    rep = {"plan": io.clean(plan_path), **compute(doc, sites, top=top, max_rationales=max_rationales)}
    if args.format == "text":
        rendered = render_text(rep)
    elif args.format == "md":
        rendered = render_md(rep)
    else:
        rendered = json.dumps(rep, indent=2, default=str)
    io.emit(rendered, args.out, args.format, {"totals": rep["totals"], "lines": rep["lines"]})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("plan-stats", help="statistics of a plan.json (batches, edits, files, lines, risks, tags, rules)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    io.add_plan_args(p)
    p.add_argument("--top", type=int, default=None, help="largest batches/files listed (default: config, 10)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the rendering here and print a short summary")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_stats)
