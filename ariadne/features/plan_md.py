"""Human-readable markdown of a plan.json for reviewers: summary, per-batch checklists, code.

Usage::

    ariadne plan-md --run runs/RUN > review.md
    ariadne plan-md --plan plan.json --out /tmp/review.md --max-lines 8
    ariadne plan-md --run RUN --batch b02,b05 --style diff
    ariadne plan-md --run RUN --no-code --risk high          # only the checklist of high-risk batches

The document has:

1. a header (spec id/title, planner, plan notes) and a **summary table** (batches, edits,
   files, sites, edits per risk and per status) plus a table of every batch (risk badge,
   status, edits, sites, files);
2. per batch, a section with its risk badge (``LOW`` / ``MEDIUM`` / ``HIGH``), status and
   last test result, a sign-off checkbox, and a **checklist** with one item per edit
   (``path:line``, site tags from sites.json when available, the rationale), each followed
   by the code: ``Before``/``After`` blocks (default ``--style before-after``) or one
   ``diff`` block (``--style diff``), truncated to ``--max-lines`` lines each;
3. the sites of the batch that no edit covers.

``--batch`` / ``--risk`` / ``--status`` select batches; ``--max-edits N`` lists at most N edits
per batch; ``--no-code`` leaves out the code blocks. Code fences are made longer than any
backtick run in the code, and all text passes through ``ariadne.guard.policy.redact``.
Prints the markdown, or with ``--out FILE`` writes it (never into a run directory; an existing
file only with ``--force``) and prints a short JSON summary. Exit 0; 2 on bad input.
Config (``features.plan-md``): ``max_lines`` (12), ``max_edits`` (0 = all), ``style``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import posixpath
import re
from pathlib import Path
from typing import Any

from ariadne.features import _plan_ops_io as io
from ariadne.features._shared import fence as fence_for

FEATURE = {
    "name": "plan-md",
    "summary": "render a plan.json as reviewer markdown: summary table, per-batch checklist with file:line, "
               "risk badges and truncated before/after code blocks",
    "commands": ["plan-md"],
}

DEFAULTS: dict[str, Any] = {"max_lines": 12, "max_edits": 0, "style": "before-after"}
STYLES = ("before-after", "diff")
BADGES = {"low": "`LOW`", "medium": "`MEDIUM`", "high": "**`HIGH`**"}
LANGS = {".py": "python", ".pyi": "python", ".toml": "toml", ".cfg": "ini", ".ini": "ini", ".json": "json",
         ".yaml": "yaml", ".yml": "yaml", ".md": "markdown", ".txt": "text", ".js": "javascript",
         ".ts": "typescript", ".sh": "bash", ".rst": "rst"}


def badge(risk: Any) -> str:
    return BADGES.get(str(risk), f"`{io.md_cell(str(risk).upper())}`")


def md_text(text: Any) -> str:
    """Plan text (redacted) for inline markdown: newlines folded, markup characters escaped."""
    return re.sub(r"([\\`*_\[\]()#<>!|])", r"\\\1", io.clean(text).replace("\n", " "))


def anchor(batch_id: Any) -> str:
    """GitHub-style anchor of the ``## Batch <id>`` heading."""
    return re.sub(r"[^\w\- ]", "", f"batch {io.clean(batch_id)}".lower()).replace(" ", "-")


def lang_of(path: str) -> str:
    name = posixpath.basename(path)
    if name.startswith("requirements") and name.endswith(".txt"):
        return "text"
    return LANGS.get(posixpath.splitext(name)[1].lower(), "")


def truncate(lines: list[str], max_lines: int) -> list[str]:
    if max_lines <= 0 or len(lines) <= max_lines:
        return lines
    return lines[:max_lines] + [f"... ({len(lines) - max_lines} more line(s))"]


def code_block(text: str, lang: str, max_lines: int) -> list[str]:
    body = io.clean(text)
    lines = body.split("\n")
    if body.endswith("\n"):
        lines = lines[:-1]
    if not body:
        lines = ["(empty)"]
        lang = "text"
    lines = truncate(lines, max_lines)
    fence = fence_for("\n".join(lines))
    return [f"{fence}{lang}", *lines, fence]


def diff_block(old: str, new: str, max_lines: int) -> list[str]:
    a = io.clean(old).split("\n") if old else []
    b = io.clean(new).split("\n") if new else []
    if old.endswith("\n"):
        a = a[:-1]
    if new.endswith("\n"):
        b = b[:-1]
    body = [ln for ln in difflib.ndiff(a, b) if not ln.startswith("? ")]
    body = truncate([ln.rstrip("\n") for ln in body] or ["(no change)"], max_lines)
    fence = fence_for("\n".join(body))
    return [f"{fence}diff", *body, fence]


def edit_tags(e: dict[str, Any], sites: dict[str, dict[str, Any]] | None) -> list[str]:
    tags: set[str] = set()
    for sid in e.get("site_ids") or []:
        site = (sites or {}).get(str(sid))
        if isinstance(site, dict) and isinstance(site.get("tags"), list):
            tags.update(str(t) for t in site["tags"])
    return sorted(tags)


def _one_line(text: Any, n: int = 160) -> str:
    s = io.clean(str(text or "")).replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 3] + "..."


def summary_rows(batches: list[dict[str, Any]], sites: dict[str, Any] | None) -> list[str]:
    c = io.counts(batches)
    files = sorted({f for b in batches for f in io.batch_files(b, sites)})
    edits_by_risk = {r: sum(len(b["edits"]) for b in batches if b.get("risk") == r) for r in io.RISKS}
    statuses: dict[str, int] = {}
    for b in batches:
        statuses[str(b.get("status", "pending"))] = statuses.get(str(b.get("status", "pending")), 0) + 1
    rows = ["| | |", "|---|--:|", f"| Batches | {c['batches']} |", f"| Edits | {c['edits']} |",
            f"| Files | {len(files)} |", f"| Sites | {c['sites']} |"]
    rows += [f"| {badge(r)} batches / edits | {c['by_risk'][r]} / {edits_by_risk[r]} |" for r in io.RISKS]
    rows += [f"| Status `{io.md_cell(s)}` | {n} |" for s, n in sorted(statuses.items())]
    return rows


def render(doc: dict[str, Any], batches: list[dict[str, Any]], *, sites: dict[str, dict[str, Any]] | None = None,
           max_lines: int = 12, max_edits: int = 0, style: str = "before-after", code: bool = True,
           source: str = "", total_batches: int | None = None) -> str:
    spec = doc.get("spec") or {}
    out = [f"# Migration plan review: {io.md_cell(spec.get('title') or spec.get('id') or 'plan')}", ""]
    meta = [f"spec `{io.md_cell(spec.get('id', '?'))}`", f"planner `{io.md_cell(doc.get('planner') or '?')}`"]
    if source:
        meta.append(f"source `{io.md_cell(source)}`")
    out += [" | ".join(meta), ""]
    if doc.get("notes"):
        out += [f"> {_one_line(doc['notes'], 400)}", ""]
    if total_batches is not None and total_batches != len(batches):
        out += [f"_Showing {len(batches)} of {total_batches} batch(es)._", ""]
    out += ["## Summary", "", *summary_rows(batches, sites), ""]
    out += ["## Batches", "", "| Batch | Risk | Status | Edits | Sites | Files |", "|---|---|---|--:|--:|---|"]
    for b in batches:
        files = io.batch_files(b, sites)
        shown = ", ".join(f"`{io.md_cell(f)}`" for f in files[:3]) + (f" +{len(files) - 3}" if len(files) > 3 else "")
        out.append(f"| [{md_text(b['id'])}](#{anchor(b['id'])}) | {badge(b.get('risk'))} | {io.md_cell(b.get('status'))} | "
                   f"{len(b['edits'])} | {len(b['site_ids'])} | {shown} |")
    out.append("")
    for b in batches:
        out += render_batch(b, sites=sites, max_lines=max_lines, max_edits=max_edits, style=style, code=code)
    return "\n".join(out).rstrip("\n") + "\n"


def render_batch(b: dict[str, Any], *, sites: dict[str, dict[str, Any]] | None, max_lines: int, max_edits: int,
                 style: str, code: bool) -> list[str]:
    out = [f"## Batch {md_text(b['id'])}", "",
           f"{badge(b.get('risk'))} status `{io.md_cell(b.get('status'))}` | {len(b['edits'])} edit(s), "
           f"{len(b['site_ids'])} site(s)"]
    tr = b.get("test_result") or {}
    if tr:
        verdict = "passed" if tr.get("passed") else "failed"
        out[-1] += f" | tests {verdict}" + (f": {_one_line(tr.get('summary'), 100)}" if tr.get("summary") else "")
    if b.get("notes"):
        out += ["", f"> {_one_line(b['notes'], 300)}"]
    out += ["", f"- [ ] **Batch {md_text(b['id'])} reviewed**", ""]
    edits = b["edits"]
    shown = edits if max_edits <= 0 else edits[:max_edits]
    for k, e in enumerate(shown, start=1):
        path = str(e.get("path"))
        start, end = int(e.get("start_line") or 0), int(e.get("end_line") or 0)
        loc = f"{path}:{start}" + (f"-{end}" if end > start else "")
        tags = edit_tags(e, sites)
        item = f"- [ ] {k}. `{io.md_cell(loc)}`"
        if tags:
            item += " " + " ".join(f"`{io.md_cell(t)}`" for t in tags)
        if e.get("rationale"):
            item += f" -- {io.md_cell(_one_line(e['rationale']))}"
        out.append(item)
        if code:
            old, new = str(e.get("old_text") or ""), str(e.get("new_text") or "")
            if style == "diff":
                block = diff_block(old, new, max_lines)
                out += ["", *[f"  {ln}" for ln in block], ""]
            else:
                lang = lang_of(path)
                label = "Before" if old else "Before (insertion)"
                out += ["", f"  {label}:", "", *[f"  {ln}" for ln in code_block(old, lang, max_lines)], "",
                        "  After:", "", *[f"  {ln}" for ln in code_block(new, lang, max_lines)], ""]
    if len(shown) < len(edits):
        out.append(f"- _{len(edits) - len(shown)} more edit(s) not shown (--max-edits {max_edits})_")
    covered = {s for e in edits for s in e.get("site_ids") or []}
    rest = [s for s in b["site_ids"] if s not in covered]
    if rest:
        out += ["", "Sites without an edit:", ""]
        for sid in rest:
            s = (sites or {}).get(sid) or {}
            line = f"- `{io.md_cell(sid)}`"
            if s.get("skip_reason"):
                line += f" -- {io.md_cell(_one_line(s['skip_reason']))}"
            out.append(line)
    if not edits and not rest:
        out.append("_No edits and no sites._")
    out.append("")
    return out


def select(doc: dict[str, Any], batch_ids: list[str], risks: list[str], statuses: list[str]) -> list[dict[str, Any]]:
    known = [str(b["id"]) for b in doc["batches"]]
    unknown = [b for b in batch_ids if b not in known]
    if unknown:
        raise ValueError(f"unknown batch id(s): {', '.join(unknown)}")
    return [b for b in doc["batches"]
            if (not batch_ids or str(b["id"]) in batch_ids) and (not risks or b.get("risk") in risks)
            and (not statuses or b.get("status", "pending") in statuses)]


def cmd_plan_md(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "plan-md", DEFAULTS)
    max_lines = int(args.max_lines if args.max_lines is not None else conf["max_lines"])
    max_edits = int(args.max_edits if args.max_edits is not None else conf["max_edits"])
    style = str(args.style or conf["style"])
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, got {style!r}")
    if max_lines < 0 or max_edits < 0:
        raise ValueError("--max-lines and --max-edits must be >= 0")
    plan_path = io.resolve_plan_path(args.plan, args.run)
    doc = io.load_doc(plan_path)
    sites = io.load_sites(plan_path, args.sites)
    batches = select(doc, io.id_list(args.batch), io.checked_values(args.risk, io.RISKS, "risk"),
                     io.checked_values(args.status, io.BATCH_STATUSES, "status"))
    md = render(doc, batches, sites=sites, max_lines=max_lines, max_edits=max_edits, style=style,
                code=not args.no_code, source=str(plan_path), total_batches=len(doc["batches"]))
    if args.out is None:
        print(md, end="")
        return 0
    out = io.check_out_file(args.out, [plan_path], force=args.force)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(json.dumps({"out": str(out), "batches": len(batches), "edits": sum(len(b["edits"]) for b in batches),
                      "lines": md.count("\n")}, indent=2))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("plan-md", help="render a plan.json as reviewer markdown (checklists, risk badges, code)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    io.add_plan_args(p)
    p.add_argument("--batch", action="append", help="only these batch ids (comma list, repeatable)")
    p.add_argument("--risk", default=None, help="only batches of these risks (comma list)")
    p.add_argument("--status", default=None, help="only batches with these statuses (comma list)")
    p.add_argument("--max-lines", type=int, default=None, help="lines per code block (0 = no limit; default 12)")
    p.add_argument("--max-edits", type=int, default=None, help="edits listed per batch (0 = all)")
    p.add_argument("--style", choices=STYLES, default=None, help="before-after blocks (default) or one diff block")
    p.add_argument("--no-code", action="store_true", help="checklist only, no code blocks")
    p.add_argument("--out", type=Path, default=None, help="write the markdown here (not in a run dir)")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_md)
