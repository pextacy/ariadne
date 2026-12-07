"""PR stack: plan a stack of small, reviewable pull requests from a run (a plan only; nothing is created).

Usage::

    python -m ariadne pr-stack --run runs/<run>                          # one PR per kept batch (JSON)
    python -m ariadne pr-stack --run RUN --by lines --max-lines 300      # pack batches up to 300 changed lines
    python -m ariadne pr-stack --run RUN --by owner --codeowners .github/CODEOWNERS --format md
    python -m ariadne pr-stack --run RUN --status kept --status rolled_back --base develop --out stack.md --format md

Batches selected by ``--status`` (repeatable; default ``kept``) or ``--batch`` are grouped into PRs:

* ``batch``  one PR per batch, in plan order;
* ``owner``  batches whose files have the same CODEOWNERS owner set share a PR (the last matching rule
             wins; owners from ``--codeowners``, else the repo's CODEOWNERS looked up like GitHub does;
             files without an owner go to ``(unowned)``); PRs ordered by their first batch;
* ``lines``  batches packed in plan order while the PR stays within ``--max-lines`` changed lines (a
             single larger batch gets its own PR and is flagged ``oversize``).

The PRs form a stack: PR 1 targets ``--base`` (default ``main``), PR k targets the branch of PR k-1.
Per PR: branch name (``<prefix><spec id>/<NN>-<label>``, valid as a git ref), base, title, labels,
batches, files with +/- lines (computed from the plan's edits), sites, risk, owners and a markdown body
with the stack navigation, a batch table, files, sites, test results and a review checklist.

This command never runs git, creates branches, pushes or opens pull requests: it prints JSON (default)
or markdown (``--format md``: every PR body, in stack order); ``--out`` also writes it (the only write).
Run text is passed through the guard's secret redaction and the output is screened with
``Guard.check_message`` on the offline guard (exit 1 when blocked). Exit codes: 0 ok, 1 blocked, 2 bad input.

Config (``features.pr-stack``, optional): ``by`` ("batch"), ``max_lines`` (400), ``base`` ("main"),
``branch_prefix`` ("ariadne/stack/"), ``title_prefix`` ("[Ariadne]"), ``statuses`` (["kept"]),
``max_sites`` (25 listed per body).
"""
from __future__ import annotations

import argparse
import json
import posixpath
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import md_cell_dash as _cell

FEATURE = {
    "name": "pr-stack",
    "summary": "plan a stack of small PRs from a run (per batch, CODEOWNERS owner or max lines): branch names, "
               "base chain, titles and markdown bodies; json|md only, creates nothing",
    "commands": ["pr-stack"],
}

DEFAULTS: dict[str, Any] = {
    "by": "batch",
    "max_lines": 400,
    "base": "main",
    "branch_prefix": "ariadne/stack/",
    "title_prefix": "[Ariadne]",
    "statuses": ["kept"],
    "max_sites": 25,
}
MODES = ("batch", "owner", "lines")
FORMATS = ("json", "md")
STATUSES = ("kept", "rolled_back", "skipped", "pending")
UNOWNED = "(unowned)"
_RISKS = ("high", "medium", "low")
_BAD_REF = re.compile(r"[\x00-\x20~^:?*\[\\\x7f]|\.\.|//|@\{|\.lock(/|$)|/\.|^[./-]|[./]$")


@dataclass
class Unit:
    """One batch with what a PR needs to know about it."""
    id: str
    risk: str
    status: str
    files: dict[str, list[int]]          # path -> [added, removed]
    sites: list[Any]
    test: str | None
    owners: tuple[str, ...] = ()

    @property
    def lines(self) -> int:
        return sum(a + r for a, r in self.files.values())


@dataclass
class PR:
    units: list[Unit] = field(default_factory=list)
    label: str = ""
    owners: tuple[str, ...] = ()
    oversize: bool = False


def slug(text: str, limit: int = 40) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-.")
    s = re.sub(r"\.{2,}", ".", s)
    return s[:limit].strip("-.") or "x"


def valid_ref(name: str) -> bool:
    """``git check-ref-format``'s rules for a branch name (checked in Python, no git call)."""
    return bool(name) and not _BAD_REF.search(name) and not name.endswith(".lock")


def check_prefix(prefix: str) -> str:
    if prefix and (not valid_ref(prefix.rstrip("/") + "/x") or prefix.startswith("/")):
        raise ValueError(f"--branch-prefix {prefix!r} is not a valid git ref prefix")
    return prefix


def build_units(run: Any, ids: list[str], statuses: list[str]) -> list[Unit]:
    from ariadne.features.commit_msg import line_counts, select_batches
    from ariadne.features.pr_body import _Text

    clean = _Text(200)
    site_by_id = {s.id: s for s in run.sites}
    units = []
    for b in select_batches(run.plan, ids, statuses):
        files: dict[str, list[int]] = {}
        for e in b.edits:
            a, r = line_counts(e.old_text, e.new_text)
            row = files.setdefault(e.path, [0, 0])
            row[0] += a
            row[1] += r
        sites = [site_by_id[x] for x in b.site_ids if x in site_by_id]
        for s in sites:
            files.setdefault(s.path, [0, 0])
        tr = b.test_result or {}
        test = None
        if tr:
            ok = tr.get("gate_passed", tr.get("passed"))
            test = f"{'passed' if ok else 'failed' if ok is not None else 'unknown'}: {clean(tr.get('summary', ''))}"
        units.append(Unit(b.id, b.risk, b.status, files, sites, test))
    return units


def assign_owners(units: list[Unit], rules: list[Any]) -> None:
    from ariadne.features.owners_map import deciding_rule
    from ariadne.guard.policy import redact

    for u in units:
        owners: set[str] = set()
        for path in u.files:
            rule = deciding_rule(path, rules)
            owners.update(redact(o) for o in (rule.owners if rule else []))
        u.owners = tuple(sorted(owners)) or (UNOWNED,)


def _main_stem(u: Unit) -> str:
    if not u.files:
        return ""
    top = max(sorted(u.files), key=lambda p: sum(u.files[p]))
    return posixpath.splitext(posixpath.basename(top))[0]


def group(units: list[Unit], by: str, max_lines: int) -> list[PR]:
    if by == "batch":
        return [PR([u], f"{u.id}-{_main_stem(u)}".rstrip("-"), u.owners) for u in units]
    if by == "owner":
        prs: dict[tuple[str, ...], PR] = {}
        for u in units:
            pr = prs.setdefault(u.owners, PR(owners=u.owners))
            pr.units.append(u)
        for pr in prs.values():
            pr.label = "unowned" if pr.owners == (UNOWNED,) else "+".join(o.lstrip("@").split("/")[-1]
                                                                          for o in pr.owners)[:40]
        return list(prs.values())
    if by == "lines":
        out: list[PR] = []
        cur: PR | None = None
        for u in units:
            if cur is None or (cur.units and sum(x.lines for x in cur.units) + u.lines > max_lines):
                cur = PR()
                out.append(cur)
            cur.units.append(u)
        for pr in out:
            ids = [u.id for u in pr.units]
            pr.label = ids[0] if len(ids) == 1 else f"{ids[0]}-{ids[-1]}"
            pr.oversize = sum(u.lines for u in pr.units) > max_lines
            pr.owners = tuple(sorted({o for u in pr.units for o in u.owners}))
        return out
    raise ValueError(f"--by must be one of {', '.join(MODES)}")


def pr_files(pr: PR) -> dict[str, list[int]]:
    files: dict[str, list[int]] = {}
    for u in pr.units:
        for p, (a, r) in u.files.items():
            row = files.setdefault(p, [0, 0])
            row[0] += a
            row[1] += r
    return files


def render_body(i: int, prs: list[dict[str, Any]], pr: PR, run: Any, base: str, max_sites: int) -> str:
    from ariadne.features.pr_body import _Text

    clean = _Text(200)
    me = prs[i]
    lines = [f"Part {i + 1} of {len(prs)} of the `{clean(run.plan.spec.id)}` migration "
             f"({clean(run.plan.spec.title)}), planned by Ariadne from run `{clean(run.run_dir.name)}`.", "",
             "## Stack", ""]
    for j, other in enumerate(prs):
        mark = " **(this PR)**" if j == i else ""
        lines.append(f"{j + 1}. `{other['branch']}` -> `{other['base']}`: {_cell(other['title'])}{mark}")
    dep = (f"Merge after `{prs[i - 1]['branch']}` (PR {i}); this PR targets that branch."
           if i else f"First PR of the stack; targets `{base}`.")
    lines += ["", dep, "", "## Batches", "", "| batch | risk | status | sites | files | +/- | tests |",
              "|---|---|---|---|---|---|---|"]
    for u in pr.units:
        a = sum(v[0] for v in u.files.values())
        r = sum(v[1] for v in u.files.values())
        lines.append(f"| {_cell(u.id)} | {_cell(u.risk)} | {_cell(u.status)} | {len(u.sites)} | {len(u.files)} | +{a}/-{r} "
                     f"| {_cell(u.test)} |")
    files = pr_files(pr)
    lines += ["", f"## Files ({len(files)})", ""]
    lines += [f"- `{clean(p)}` (+{a}/-{r})" for p, (a, r) in sorted(files.items())]
    sites = [s for u in pr.units for s in u.sites]
    if sites:
        lines += ["", f"## Sites ({len(sites)})", ""]
        for s in sites[:max_sites]:
            tags = ", ".join(str(t) for t in s.tags) if isinstance(s.tags, list) else ""
            lines.append(f"- `{clean(s.path)}:{s.line}` [{clean(s.risk or '?')}]" + (f" {clean(tags)}" if tags else ""))
        if len(sites) > max_sites:
            lines.append(f"- ... and {len(sites) - max_sites} more")
    if me["owners"] and me["owners"] != [UNOWNED]:
        lines += ["", "## Reviewers", "", "Suggested from CODEOWNERS: " + ", ".join(me["owners"])]
    not_kept = sorted({u.status for u in pr.units} - {"kept"})
    lines += ["", "## Checklist", "",
              "- [ ] The diff only touches the files listed above",
              "- [ ] Tests pass on this branch (on top of the previous PR in the stack)"]
    if not_kept:
        lines.append(f"- [ ] Batch status {', '.join(not_kept)}: the run did not keep these changes; review "
                     "why before merging")
    if any(u.risk == "high" for u in pr.units):
        lines.append("- [ ] High-risk sites reviewed line by line")
    if me["oversize"]:
        lines.append(f"- [ ] Larger than the {me['max_lines']}-line target: consider splitting it")
    lines += ["", f"<!-- ariadne-pr-stack run={clean(run.run_dir.name)} part={i + 1}/{len(prs)} -->"]
    return "\n".join(lines)


def build_stack(run: Any, opts: dict[str, Any], *, by: str, ids: list[str], statuses: list[str],
                rules: list[Any], codeowners: str | None) -> dict[str, Any]:
    from ariadne.features.pr_body import _Text

    clean = _Text(200)
    units = build_units(run, ids, statuses)
    assign_owners(units, rules)
    max_lines = int(opts["max_lines"])
    prs = group(units, by, max_lines)
    prefix, base = str(opts["branch_prefix"]), str(opts["base"])
    spec_slug = slug(run.plan.spec.id, 40)
    width = max(2, len(str(len(prs))))
    rows: list[dict[str, Any]] = []
    prev = base
    for n, pr in enumerate(prs, 1):
        branch = f"{prefix}{spec_slug}/{n:0{width}d}-{slug(pr.label, 40)}"
        if not valid_ref(branch):
            raise ValueError(f"generated branch name {branch!r} is not a valid git ref")
        files = pr_files(pr)
        risk = next((r for r in _RISKS if any(u.risk == r for u in pr.units)), pr.units[0].risk)
        sites = [s for u in pr.units for s in u.sites]
        uids = [u.id for u in pr.units]
        what = ", ".join(uids) if len(uids) <= 3 else f"{uids[0]}..{uids[-1]} ({len(uids)} batches)"
        if len(uids) == 1 and _main_stem(pr.units[0]):
            what += f" {_main_stem(pr.units[0])}"
        if by == "owner":
            what = f"{', '.join(pr.owners)}: {what}"
        title = f"{opts['title_prefix']} {run.plan.spec.id} ({n}/{len(prs)}): {what}".strip()
        rows.append({
            "index": n, "branch": branch, "base": prev, "title": clean(title, 120),
            "batches": [u.id for u in pr.units], "statuses": sorted({u.status for u in pr.units}),
            "risk": risk, "labels": ["ariadne", f"risk:{risk}", f"stack:{n}/{len(prs)}"],
            "owners": list(pr.owners), "n_sites": len(sites),
            "site_risk": {r: c for r, c in Counter(s.risk for s in sites).items() if r},
            "files": [{"path": clean(p), "added": a, "removed": r} for p, (a, r) in sorted(files.items())],
            "lines": sum(a + r for a, r in files.values()), "oversize": pr.oversize, "max_lines": max_lines,
        })
        prev = branch
    for i, (row, pr) in enumerate(zip(rows, prs)):
        row["body"] = render_body(i, rows, pr, run, base, int(opts["max_sites"]))
    notes = []
    if by == "owner" and not rules:
        notes.append("no CODEOWNERS file found: every batch is (unowned); pass --codeowners or --repo")
    if any(r["oversize"] for r in rows):
        notes.append(f"{sum(r['oversize'] for r in rows)} PR(s) exceed {max_lines} changed lines "
                     "(a single batch larger than the target)")
    return {"run": clean(run.run_dir.name), "spec": clean(run.plan.spec.id), "by": by, "base": base,
            "max_lines": max_lines if by == "lines" else None, "codeowners": codeowners,
            "n_prs": len(rows), "total_lines": sum(r["lines"] for r in rows),
            "merge_order": [r["branch"] for r in rows], "prs": rows, "notes": notes,
            "note": "plan only: no branch, push or pull request is created"}


def to_markdown(stack: dict[str, Any]) -> str:
    out = [f"# PR stack for `{stack['spec']}` ({stack['n_prs']} PRs, by {stack['by']})", "",
           f"Base `{stack['base']}`; merge in order: " + " -> ".join(f"`{b}`" for b in stack["merge_order"]), ""]
    out += [f"_{n}_" for n in stack["notes"]]
    for pr in stack["prs"]:
        out += ["", "---", "", f"## {pr['index']}. {pr['title']}", "",
                f"- branch: `{pr['branch']}`", f"- base: `{pr['base']}`", f"- labels: {', '.join(pr['labels'])}",
                "", pr["body"]]
    return "\n".join(out)


def cmd_pr_stack(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features.owners_map import load_rules
    from ariadne.features.pr_body import load_run, screen
    from ariadne.features.residue_scan import resolve_repo

    cfg = _config(args)
    opts = feature_config(cfg, "pr-stack", DEFAULTS)
    for key, val in (("max_lines", args.max_lines), ("base", args.base), ("branch_prefix", args.branch_prefix)):
        if val is not None:
            opts[key] = val
    by = args.by or str(opts["by"])
    if by not in MODES:
        raise ValueError(f"features.pr-stack.by must be one of {', '.join(MODES)}")
    if not isinstance(opts["max_lines"], int) or opts["max_lines"] < 1:
        raise ValueError("--max-lines must be a positive int")
    if not valid_ref(str(opts["base"])):
        raise ValueError(f"--base {opts['base']!r} is not a valid branch name")
    check_prefix(str(opts["branch_prefix"]))
    statuses = list(args.status or []) or ([] if args.batch else list(opts["statuses"]))
    run = load_run(args.run.expanduser().resolve())
    repo = None
    if args.codeowners is None:
        try:
            repo = resolve_repo(args.repo, run.run_dir)
        except ValueError:
            if args.repo is not None:
                raise
    rules, used = load_rules(repo, args.codeowners) if (repo or args.codeowners) else ([], None)
    stack = build_stack(run, opts, by=by, ids=list(args.batch or []), statuses=statuses, rules=rules,
                        codeowners=used)
    text = to_markdown(stack) if args.format == "md" else json.dumps(stack, indent=2, default=str)
    verdict = screen(cfg, text)
    if not verdict.get("allowed"):
        print(json.dumps({"blocked": True, "guard": verdict}, indent=2, default=str))
        return 1
    if args.out:
        from ariadne.features._unsafe_calls_common import check_out_path

        out = check_out_path(args.out).resolve()
        if out == run.run_dir or run.run_dir in out.parents:
            raise ValueError("--out must be a file path outside the run directory")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("pr-stack", help="plan a stack of small PRs from a run (branches, bases, titles, bodies)")
    p.add_argument("--run", type=Path, required=True, help="run directory (plan.json required; read-only)")
    p.add_argument("--by", choices=MODES, default=None, help="one PR per batch (default), per owner, or by lines")
    p.add_argument("--max-lines", type=int, default=None, help="--by lines: changed lines per PR (default 400)")
    p.add_argument("--base", default=None, help="branch the first PR targets (default main)")
    p.add_argument("--branch-prefix", default=None, help="branch name prefix (default ariadne/stack/)")
    p.add_argument("--status", action="append", default=None, choices=STATUSES,
                   help="batch status to include (repeatable; default kept)")
    p.add_argument("--batch", action="append", default=None, metavar="ID", help="only this batch (repeatable)")
    p.add_argument("--codeowners", type=Path, default=None, help="CODEOWNERS file (default: the repo's)")
    p.add_argument("--repo", type=Path, default=None, help="target repo for CODEOWNERS (default: from the run)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_pr_stack)
