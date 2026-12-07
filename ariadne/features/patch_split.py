"""Patch split: cut a run's ``diff.patch`` (or any unified diff) into smaller, independently valid patches.

Usage::

    python -m ariadne patch-split --run runs/<run> --out /tmp/split                 # one patch per file
    python -m ariadne patch-split --run RUN --by dir --depth 1 --out /tmp/split     # per top-level directory
    python -m ariadne patch-split --run RUN --by batch --out /tmp/split             # per plan batch
    python -m ariadne patch-split --patch some.diff --by batch --plan plan.json --out /tmp/split
    python -m ariadne patch-split --run RUN --dry-run --format md                   # manifest only, no files
    python -m ariadne patch-split --run RUN --out /tmp/split --git-check path/to/clone

Modes (``--by``):

* ``file``   one patch per file section;
* ``dir``    files grouped by parent directory (``--depth N`` keeps the first N components; 0 = full parent);
* ``batch``  every hunk goes to the plan batch whose edits explain most of its changed lines (the
             attribution ``diffstat`` uses: added lines matched against edit ``new_text``, removed
             lines against ``old_text``, kept batches and the nearest edit preferred). A file whose
             hunks belong to several batches is split between their patches; hunks no edit explains
             go to ``unattributed.patch``. New, deleted and binary files are never split.

Output patches are named ``NNN-<label>.patch`` in ``--out`` (a new or empty directory, never a run
directory or a ``.git`` directory; ``--force`` allows a non-empty one), next to ``manifest.json``
listing each patch with its files, hunks, insertions, deletions, batches and sha256. Every patch is
re-parsed after it is rendered and the per-patch line counts must add up to the source's, so each one
is a well-formed unified diff that applies to the original tree on its own (when a file is split, the
``+start`` of its kept hunks is recomputed). ``--git-check REPO`` additionally runs the read-only
``git apply --check`` of each written patch in REPO through the guard (nothing is applied).

Stdout: the manifest as JSON (default), ``--format text`` or ``--format md``. Paths in the manifest
pass through the guard's secret redaction; patch contents are written as they are.
Exit codes: 0 ok, 1 ``--git-check`` found a patch that does not apply, 2 bad input.

Config (``features.patch-split``, optional): ``by`` ("file"), ``depth`` (0), ``git_timeout_s`` (60).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import parent_dir as directory

FEATURE = {
    "name": "patch-split",
    "summary": "split a run's diff.patch (or any patch) into per-file / per-dir / per-batch patches that each "
               "apply on their own, with a manifest (optional read-only git apply --check)",
    "commands": ["patch-split"],
}

DEFAULTS: dict[str, Any] = {"by": "file", "depth": 0, "git_timeout_s": 60}
MODES = ("file", "dir", "batch")
FORMATS = ("json", "text", "md")
UNATTRIBUTED = "(unattributed)"
MANIFEST = "manifest.json"


@dataclass
class Group:
    key: str
    label: str
    sections: list[tuple[int, list[int]]] = field(default_factory=list)   # (file index, hunk indexes)
    batches: list[str] = field(default_factory=list)


def slug(text: str, limit: int = 60) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", text.replace("/", "__")).strip("-.") or "root"
    return s[:limit].rstrip("-.") or "root"


def group_by_file(files: list[Any]) -> list[Group]:
    return [Group(f.path, slug(f.path), [(i, list(range(len(f.hunks))))]) for i, f in enumerate(files)]


def group_by_dir(files: list[Any], depth: int) -> list[Group]:
    groups: dict[str, Group] = {}
    for i, f in enumerate(files):
        d = directory(f.path, depth)
        g = groups.setdefault(d, Group(d, slug(d if d != "." else "root")))
        g.sections.append((i, list(range(len(f.hunks)))))
    return [groups[k] for k in sorted(groups)]


def hunk_batch(hunk: Any, edits: list[dict[str, Any]], order: list[str]) -> str:
    """The batch explaining most changed lines of ``hunk`` (ties: plan order), else UNATTRIBUTED."""
    from ariadne.features.diffstat import _attribute

    votes: Counter[str] = Counter()
    new_no, old_no = hunk.new_start, hunk.old_start
    for line in hunk.body:
        tag, text = line[:1], line[1:]
        if tag == "+":
            hit = _attribute(text, new_no, edits, "new")
            new_no += 1
        elif tag == "-":
            hit = _attribute(text, old_no, edits, "old")
            old_no += 1
        else:
            if tag == " ":
                new_no, old_no = new_no + 1, old_no + 1
            continue
        if hit:
            votes[hit["batch"]] += 1
    if not votes:
        return UNATTRIBUTED
    best = max(votes.values())
    return min((b for b, n in votes.items() if n == best),
               key=lambda b: order.index(b) if b in order else len(order))


def group_by_batch(files: list[Any], plan: dict[str, Any]) -> tuple[list[Group], list[dict[str, Any]]]:
    """(groups in plan order, files split across batches)."""
    from ariadne.features.diffstat import _edit_index

    batches = plan.get("batches") or []
    if not isinstance(batches, list):
        raise ValueError("plan.json: 'batches' must be a list")
    edits = _edit_index(plan)
    order = [str(b.get("id") or "?") for b in batches if isinstance(b, dict)]  # ids as _edit_index names them
    groups: dict[str, Group] = {}
    split: list[dict[str, Any]] = []
    for i, f in enumerate(files):
        cand = edits.get(f.path, []) or edits.get(f.old_path or "", [])
        owners = [hunk_batch(h, cand, order) for h in f.hunks]
        if not f.splittable or not owners:
            first = next((o for o in owners if o != UNATTRIBUTED), UNATTRIBUTED)
            per = {first: list(range(len(f.hunks)))}
        else:
            per = {}
            for j, b in enumerate(owners):
                per.setdefault(b, []).append(j)
        if len(per) > 1:
            split.append({"path": f.path, "batches": sorted(per, key=lambda b: (b == UNATTRIBUTED, b))})
        for b, idx in per.items():
            g = groups.setdefault(b, Group(b, "unattributed" if b == UNATTRIBUTED else slug(b), batches=[b]))
            g.sections.append((i, idx))
    keys = sorted(groups, key=lambda b: (b == UNATTRIBUTED, order.index(b) if b in order else len(order), b))
    return [groups[k] for k in keys], split


def render_group(files: list[Any], g: Group) -> str:
    from ariadne.features._patch_split_parse import render_file

    return "".join(render_file(files[i], idx) for i, idx in g.sections)


def verify(text: str, expect_ins: int, expect_del: int, expect_files: int) -> list[str]:
    """Problems found re-parsing a rendered patch (empty list = valid)."""
    from ariadne.features._patch_split_parse import PatchParseError, parse
    from ariadne.features.diffstat import parse_patch as diffstat_parse

    problems = []
    try:
        pre, files = parse(text)
        ds = diffstat_parse(text)
    except (PatchParseError, ValueError) as e:
        return [f"does not re-parse: {e}"]
    if pre:
        problems.append("stray lines outside file sections")
    if len(files) != expect_files or len(ds) != expect_files:
        problems.append(f"expected {expect_files} file section(s), re-parsed {len(files)}")
    ins, dels = sum(f.insertions for f in ds), sum(f.deletions for f in ds)
    if (ins, dels) != (expect_ins, expect_del):
        problems.append(f"line counts changed: +{ins}/-{dels} vs +{expect_ins}/-{expect_del}")
    return problems


def split_patch(text: str, by: str, *, depth: int = 0, plan: dict[str, Any] | None = None) -> dict[str, Any]:
    """Split ``text``: {"patches": [{"name", "text", ...}], "split_files", "totals", "notes"}. Nothing written."""
    from ariadne.features._patch_split_parse import parse
    from ariadne.guard.policy import redact

    preamble, files = parse(text)
    if not files:
        raise ValueError("the patch has no file sections (empty or not a unified diff)")
    notes: list[str] = []
    if any(ln.strip() for ln in preamble):
        notes.append(f"{sum(1 for ln in preamble if ln.strip())} line(s) outside file sections were dropped "
                     "(mail headers or trailers)")
    split: list[dict[str, Any]] = []
    if by == "file":
        groups = group_by_file(files)
    elif by == "dir":
        groups = group_by_dir(files, depth)
    elif by == "batch":
        if plan is None:
            raise ValueError("--by batch needs a plan: --run RUN (its plan.json) or --plan PLAN")
        groups, split = group_by_batch(files, plan)
    else:
        raise ValueError(f"--by must be one of {', '.join(MODES)}")
    width = max(3, len(str(len(groups))))
    patches = []
    tot_ins = tot_del = 0
    for n, g in enumerate(groups, 1):
        body = render_group(files, g)
        hunks = [files[i].hunks[j] for i, idx in g.sections for j in idx]
        ins, dels = sum(len(h.added) for h in hunks), sum(len(h.removed) for h in hunks)
        tot_ins, tot_del = tot_ins + ins, tot_del + dels
        problems = verify(body, ins, dels, len(g.sections))
        if problems:
            raise RuntimeError(f"patch for {g.key!r} failed validation: {problems}")
        paths = [files[i].path for i, _ in g.sections]
        patches.append({
            "name": f"{n:0{width}d}-{g.label}.patch", "key": redact(g.key), "text": body,
            "files": [redact(p) for p in paths], "hunks": len(hunks), "insertions": ins, "deletions": dels,
            "batches": g.batches or None,
            "partial_files": [redact(files[i].path) for i, idx in g.sections if len(idx) != len(files[i].hunks)],
            "sha256": hashlib.sha256(body.encode("utf-8", "surrogateescape")).hexdigest(),  # bytes as written
        })
    src_ins, src_del = sum(f.insertions for f in files), sum(f.deletions for f in files)
    if (tot_ins, tot_del) != (src_ins, src_del):
        raise RuntimeError(f"split lost lines: +{tot_ins}/-{tot_del} vs source +{src_ins}/-{src_del}")
    if split:
        notes.append(f"{len(split)} file(s) split across batches; their patches apply independently to the "
                     "original tree (apply them in manifest order: git tolerates the line offsets)")
    return {"patches": patches, "split_files": [{**s, "path": redact(s["path"])} for s in split],
            "totals": {"files": len(files), "hunks": sum(len(f.hunks) for f in files),
                       "insertions": src_ins, "deletions": src_del}, "notes": notes}


def _inputs(args: argparse.Namespace) -> tuple[Path, dict[str, Any] | None]:
    """(patch path, plan dict or None)."""
    if args.run is None and args.patch is None:
        raise ValueError("pass --run RUN_DIR (its diff.patch) or --patch FILE")
    run_dir = args.run.expanduser().resolve() if args.run is not None else None
    if run_dir is not None and not run_dir.is_dir():
        raise ValueError(f"run directory not found: {run_dir}")
    patch = args.patch.expanduser().resolve() if args.patch is not None else run_dir / "diff.patch"
    if not patch.is_file():
        raise ValueError(f"patch not found: {patch}")
    plan_path = args.plan.expanduser().resolve() if args.plan is not None else (
        run_dir / "plan.json" if run_dir is not None else None)
    plan = None
    if plan_path is not None and plan_path.is_dir():
        plan_path = plan_path / "plan.json"
    if plan_path is not None and plan_path.is_file():
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{plan_path} is not valid JSON: {e}") from e
        if not isinstance(plan, dict):
            raise ValueError(f"{plan_path}: expected a JSON object")
    elif args.plan is not None:
        raise ValueError(f"plan not found: {plan_path}")
    return patch, plan


def check_out_dir(out: Path, inputs: list[Path], *, force: bool) -> Path:
    from ariadne.features._plan_ops_io import is_run_dir

    out = out.expanduser().resolve()
    if ".git" in out.parts:
        raise ValueError(f"--out {out} is inside a .git directory; pick another directory")
    if out.exists() and not out.is_dir():
        raise ValueError(f"--out {out} is not a directory")
    if is_run_dir(out):
        raise ValueError(f"--out {out} is a run directory; pick a new directory")
    for p in inputs:
        if p.parent == out:
            raise ValueError(f"--out {out} holds an input file; pick a new directory")
    if out.is_dir() and any(out.iterdir()) and not force:
        raise ValueError(f"--out {out} is not empty (use --force to write into it)")
    return out


def git_check(cfg: dict[str, Any], repo: Path, paths: list[Path], timeout: float) -> list[dict[str, Any]]:
    """Read-only ``git apply --check`` of each patch in ``repo`` through the guard."""
    from ariadne.features._blame_sites_git import GitUnavailable, readonly_guard, run_git
    from ariadne.guard.policy import redact

    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"--git-check is not a directory: {repo}")
    guard = readonly_guard(cfg, repo)
    out = []
    for p in paths:
        try:
            proc = run_git(guard, ["git", "apply", "--check", str(p)], repo, timeout)
        except GitUnavailable as e:
            out.append({"patch": p.name, "ok": False, "error": str(e)})
            continue
        err = redact((proc.stderr or "").strip())[:300]
        out.append({"patch": p.name, "ok": proc.returncode == 0, "error": err or None})
    return out


def to_markdown(m: dict[str, Any]) -> str:
    from ariadne.features._unsafe_calls_common import md_cell

    t = m["totals"]
    out = [f"# Patch split ({m['by']})", "", f"- source: `{md_cell(m['source'])}`",
           f"- {len(m['patches'])} patch(es) from {t['files']} file(s), {t['hunks']} hunk(s), "
           f"+{t['insertions']}/-{t['deletions']}", f"- written to: `{md_cell(m['out'] or '(dry run)')}`", "",
           "| # | patch | files | hunks | + | - | batches |", "|---|---|---|---|---|---|---|"]
    for i, p in enumerate(m["patches"], 1):
        files = ", ".join(f"`{md_cell(f)}`" for f in p["files"][:5]) + (" ..." if len(p["files"]) > 5 else "")
        out.append(f"| {i} | `{p['name']}` | {files} | {p['hunks']} | {p['insertions']} | {p['deletions']} "
                   f"| {md_cell(', '.join(p['batches'] or [])) or '-'} |")
    if m.get("git_check"):
        bad = [c for c in m["git_check"] if not c["ok"]]
        out += ["", f"git apply --check: {len(m['git_check']) - len(bad)} ok, {len(bad)} failed"]
        out += [f"- `{c['patch']}`: {md_cell(c['error'])}" for c in bad]
    out += [f"\n_{n}_" for n in m["notes"]]
    return "\n".join(out)


def to_text(m: dict[str, Any]) -> str:
    lines = [f"patch-split by {m['by']}: {len(m['patches'])} patch(es) -> {m['out'] or '(dry run)'}"]
    for p in m["patches"]:
        lines.append(f"  {p['name']}  {len(p['files'])} file(s) {p['hunks']} hunk(s) +{p['insertions']}/"
                     f"-{p['deletions']}")
    for c in m.get("git_check") or []:
        lines.append(f"  git apply --check {c['patch']}: {'ok' if c['ok'] else c['error']}")
    lines += [f"  note: {n}" for n in m["notes"]]
    return "\n".join(lines)


def cmd_patch_split(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact

    cfg = _config(args)
    opts = feature_config(cfg, "patch-split", DEFAULTS)
    by = args.by or str(opts["by"])
    depth = int(opts["depth"]) if args.depth is None else args.depth
    if by not in MODES:
        raise ValueError(f"features.patch-split.by must be one of {', '.join(MODES)}")
    if depth < 0:
        raise ValueError("--depth must be >= 0")
    if args.out is None and not args.dry_run:
        raise ValueError("pass --out DIR (or --dry-run to print the manifest only)")
    patch, plan = _inputs(args)
    text = patch.read_text(encoding="utf-8", errors="surrogateescape")
    result = split_patch(text, by, depth=depth, plan=plan)
    out_dir = None if args.dry_run else check_out_dir(args.out, [patch], force=args.force)
    manifest: dict[str, Any] = {
        "source": redact(str(patch)), "by": by, "depth": depth if by == "dir" else None,
        "out": str(out_dir) if out_dir else None, "totals": result["totals"],
        "patches": [{k: v for k, v in p.items() if k != "text"} for p in result["patches"]],
        "split_files": result["split_files"], "notes": result["notes"], "git_check": None,
    }
    rc = 0
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        links = [n for n in [p["name"] for p in result["patches"]] + [MANIFEST] if (out_dir / n).is_symlink()]
        if links:
            raise ValueError(f"--out {out_dir} has symlink(s) where output goes: {', '.join(links)}")
        written = []
        for p in result["patches"]:
            path = out_dir / p["name"]
            path.write_text(p["text"], encoding="utf-8", errors="surrogateescape")
            written.append(path)
        if args.git_check is not None:
            manifest["git_check"] = git_check(cfg, args.git_check, written, float(opts["git_timeout_s"]))
            rc = 0 if all(c["ok"] for c in manifest["git_check"]) else 1
        (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    elif args.git_check is not None:
        raise ValueError("--git-check needs written patches: drop --dry-run and pass --out DIR")
    if args.format == "md":
        print(to_markdown(manifest))
    elif args.format == "text":
        print(to_text(manifest))
    else:
        print(json.dumps(manifest, indent=2, default=str))
    return rc


def register(sub: Any) -> None:
    p = sub.add_parser("patch-split", help="split a run's diff.patch into per-file/dir/batch patches + manifest")
    p.add_argument("--run", type=Path, default=None, help="run dir: its diff.patch (and plan.json for --by batch)")
    p.add_argument("--patch", type=Path, default=None, help="any unified diff instead of the run's diff.patch")
    p.add_argument("--plan", type=Path, default=None, help="plan.json (or a run dir) for --by batch")
    p.add_argument("--by", choices=MODES, default=None, help="split per file (default), dir or batch")
    p.add_argument("--depth", type=int, default=None, help="--by dir: leading path components kept (0 = full)")
    p.add_argument("--out", type=Path, default=None, help="output directory (new or empty) for patches + manifest")
    p.add_argument("--force", action="store_true", help="write into a non-empty --out directory")
    p.add_argument("--dry-run", action="store_true", help="print the manifest without writing anything")
    p.add_argument("--git-check", type=Path, default=None, metavar="REPO",
                   help="run read-only `git apply --check` of each patch in REPO (guarded)")
    p.add_argument("--format", choices=FORMATS, default="json", help="stdout format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_patch_split)
