"""Split one plan.json into several smaller plans that ``ariadne apply`` can run one by one.

Usage::

    ariadne plan-split --plan runs/RUN/plan.json --parts 3                 # preview (writes nothing)
    ariadne plan-split --run runs/RUN --parts 3 --out-dir /tmp/parts       # plan.part-01.json ...
    ariadne plan-split --run RUN --by risk --out-dir /tmp/by-risk
    ariadne plan-split --run RUN --by file --out-dir /tmp/by-file --format text
    ariadne plan-split --run RUN --by owner --codeowners path/to/CODEOWNERS --out-dir /tmp/own
    ariadne plan-split --run RUN --by dir --depth 1 --out-dir /tmp/by-dir

Grouping (exactly one of ``--by`` or ``--parts``):

* ``--by batch``  one part per batch;
* ``--by risk``   one part per batch risk (low, medium, high), whole batches;
* ``--by file``   one part per edited file. A batch that edits several files is split: each
                  part keeps the batch id with only that file's edits and sites (sites
                  without an edit go by the path in their id);
* ``--by dir``    like ``file`` but per parent directory (``--depth`` components, 0 = full);
* ``--by owner``  like ``file`` but per CODEOWNERS owner set (last matching rule wins;
                  ``--codeowners`` or the CODEOWNERS of ``--repo``); unowned files are one part;
* ``--parts N``   N parts balanced by edit count (largest batch first onto the lightest part;
                  batches without edits are spread by site count); a batch is never split and
                  each part keeps the original batch order.

Every part keeps the input's spec, planner and notes (plus a note and a ``provenance``
record saying which part it is) and is checked with ``ariadne apply``'s plan loader before
anything is written. With ``--out-dir`` the parts are written as ``plan.part-XX.json`` plus
``plan.split-index.json`` (and ``sites.part-XX.json`` when the plan has a sites.json); the
directory must not be a run directory or hold the input plan, and existing part files are
only replaced with ``--force``. Without ``--out-dir`` nothing is written: the index is printed.

Output: the index as JSON (default), ``--format text`` or ``md``. Exit 0, 2 on bad input.
Config (``features.plan-split``): ``prefix`` ("plan.part-"), ``depth`` (0).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from ariadne.features import _plan_ops_io as io
from ariadne.features._shared import parent_dir as dir_of

FEATURE = {
    "name": "plan-split",
    "summary": "split a plan.json into N apply-able plans by batch, file, dir, risk, CODEOWNERS owner or "
               "--parts N balanced by edit count; writes plan.part-XX.json + an index",
    "commands": ["plan-split"],
}

DEFAULTS: dict[str, Any] = {"prefix": "plan.part-", "depth": 0}
BY_CHOICES = ("batch", "file", "dir", "risk", "owner")
FORMATS = ("json", "text", "md")
UNOWNED = "(unowned)"
INDEX_NAME = "plan.split-index.json"


def balance(batches: list[dict[str, Any]], n: int) -> list[list[int]]:
    """Batch indexes per part: largest batch first onto the lightest part; original order within parts.

    Batches without edits are spread by site count instead. Deterministic: ties go to the part
    with fewer sites, then fewer batches, then the lower part number.
    Never returns an empty part (fewer parts when there are fewer batches).
    """
    if n < 1:
        raise ValueError("--parts must be >= 1")
    n = min(n, len(batches))
    if n == 0:
        return []
    weight = [len(b.get("edits") or []) for b in batches]
    nsites = [len(b.get("site_ids") or []) for b in batches]
    order = sorted(range(len(batches)), key=lambda i: (-weight[i], -nsites[i], i))
    loads, site_loads = [0] * n, [0] * n
    members: list[list[int]] = [[] for _ in range(n)]
    for i in order:
        if weight[i]:
            target = min(range(n), key=lambda p: (loads[p], site_loads[p], len(members[p]), p))
        else:
            target = min(range(n), key=lambda p: (site_loads[p], len(members[p]), p))
        loads[target] += weight[i]
        site_loads[target] += nsites[i]
        members[target].append(i)
    return [sorted(m) for m in members if m]


def owner_key_fn(rules: list[Any]) -> Callable[[str], str]:
    from ariadne.features.owners_map import deciding_rule

    def key(path: str) -> str:
        rule = deciding_rule(path, rules)
        return " ".join(rule.owners) if rule is not None and rule.owners else UNOWNED
    return key


def path_key_fn(by: str, *, depth: int = 0, rules: list[Any] | None = None) -> Callable[[str], str]:
    if by == "file":
        return lambda p: p
    if by == "dir":
        return lambda p: dir_of(p, depth)
    if by == "owner":
        return owner_key_fn(rules or [])
    raise ValueError(f"no path key for --by {by}")


def split_by_path(batches: list[dict[str, Any]], key: Callable[[str], str],
                  sites: dict[str, dict[str, Any]] | None) -> list[tuple[str, list[dict[str, Any]]]]:
    """(key, batches restricted to that key) in order of first appearance."""
    keys: list[str] = []
    for b in batches:
        paths = [str(e.get("path")) for e in b.get("edits") or []]
        paths += [io.site_path_of(s, sites) for s in b.get("site_ids") or []]
        for p in paths:
            k = key(p)
            if k not in keys:
                keys.append(k)
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for k in keys:
        part: list[dict[str, Any]] = []
        for b in batches:
            sub, _, _ = io.restrict_batch(b, lambda e, k=k: key(str(e.get("path"))) == k,
                                          lambda s, k=k: key(io.site_path_of(s, sites)) == k)
            if sub["edits"] or sub["site_ids"]:
                part.append(sub)
        if part:
            out.append((k, part))
    return out


def group(doc: dict[str, Any], *, by: str | None, parts: int | None, depth: int = 0, rules: list[Any] | None = None,
          sites: dict[str, dict[str, Any]] | None = None) -> list[tuple[str, list[dict[str, Any]]]]:
    """(part key, batches) for the chosen grouping."""
    import copy

    batches = doc["batches"]
    if parts is not None:
        return [(f"part {i + 1}", [copy.deepcopy(batches[j]) for j in idx])
                for i, idx in enumerate(balance(batches, parts))]
    if by == "batch":
        return [(str(b["id"]), [copy.deepcopy(b)]) for b in batches]
    if by == "risk":
        present = [str(b.get("risk")) for b in batches]
        risks = [r for r in io.RISKS if r in present] + [r for r in dict.fromkeys(present) if r not in io.RISKS]
        return [(r, [copy.deepcopy(b) for b in batches if str(b.get("risk")) == r]) for r in risks]
    return split_by_path(batches, path_key_fn(str(by), depth=depth, rules=rules), sites)


def build_parts(doc: dict[str, Any], groups: list[tuple[str, list[dict[str, Any]]]], *, source: Path,
                mode: str) -> list[dict[str, Any]]:
    """One derived plan per group, verified with apply's loader."""
    n = len(groups)
    out = []
    for i, (key, batches) in enumerate(groups, start=1):
        part = io.derive(doc, batches)
        part["notes"] = io.append_note(doc.get("notes"), f"plan-split part {i}/{n} ({mode}: {key})")
        io.add_provenance(part, "plan-split", source, part=i, of=n, mode=mode, key=key,
                          batches=[b["id"] for b in batches])
        io.verify_doc(part, f"part {i}")
        out.append(part)
    return out


def part_sites(part: dict[str, Any], sites: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    wanted = {s for b in part["batches"] for s in b.get("site_ids") or []}
    wanted |= {s for b in part["batches"] for e in b.get("edits") or [] for s in e.get("site_ids") or []}
    return [sites[s] for s in sites if s in wanted]


def index(doc: dict[str, Any], parts: list[dict[str, Any]], groups: list[tuple[str, list[dict[str, Any]]]],
          names: list[str], *, source: Path, mode: str) -> dict[str, Any]:
    return {
        "source": io.clean(source), "mode": mode, "n_parts": len(parts),
        "input": io.counts(doc["batches"]),
        "parts": [{"part": i, "file": names[i - 1], "key": io.clean(key),
                   "batch_ids": [b["id"] for b in part["batches"]],
                   "files": sorted({io.clean(f) for b in part["batches"] for f in io.batch_files(b)}),
                   **io.counts(part["batches"])}
                  for i, (part, (key, _)) in enumerate(zip(parts, groups), start=1)],
    }


def render_text(idx: dict[str, Any]) -> str:
    inp = idx["input"]
    lines = [f"plan-split {idx['mode']}: {idx['n_parts']} part(s) from {inp['batches']} batch(es), "
             f"{inp['edits']} edit(s), {inp['sites']} site(s)"]
    for p in idx["parts"]:
        ids = ",".join(p["batch_ids"])
        lines.append(f"  {p['file']:<22} {p['key'][:40]:<40} batches={p['batches']:<3} edits={p['edits']:<4} "
                     f"sites={p['sites']:<4} [{ids}]")
    if idx.get("written"):
        lines.append(f"written to {idx['out_dir']}")
    return "\n".join(lines) + "\n"


def render_md(idx: dict[str, Any]) -> str:
    out = [f"## Plan split ({idx['mode']})", "", f"{idx['n_parts']} part(s) from `{io.md_cell(idx['source'])}`", "",
           "| Part | File | Key | Batches | Edits | Sites | Batch ids |", "|--:|---|---|--:|--:|--:|---|"]
    out += [f"| {p['part']} | `{p['file']}` | {io.md_cell(p['key'])} | {p['batches']} | {p['edits']} | {p['sites']} | "
            f"{', '.join(p['batch_ids'])} |" for p in idx["parts"]]
    return "\n".join(out) + "\n"


def _owner_rules(args: argparse.Namespace) -> list[Any]:
    from ariadne.features.owners_map import load_rules

    rules, used = load_rules(args.repo.expanduser() if args.repo else None, args.codeowners)
    if used is None:
        raise ValueError("--by owner needs a CODEOWNERS file: give --codeowners or a --repo that has one")
    return rules


def write_parts(out_dir: Path, parts: list[dict[str, Any]], names: list[str], idx: dict[str, Any],
                sites: dict[str, dict[str, Any]] | None, force: bool) -> list[str]:
    targets = [out_dir / n for n in names] + [out_dir / INDEX_NAME]
    site_names = [n.replace("plan.", "sites.", 1) if n.startswith("plan.") else f"sites.{n}" for n in names]
    if sites is not None:
        targets += [out_dir / n for n in site_names]
    links = [str(t) for t in targets if t.is_symlink()]
    if links:
        raise ValueError(f"refusing to write through symlink(s) in --out-dir, e.g. {links[0]}")
    clash = [str(t) for t in targets if t.exists()]
    if clash and not force:
        raise ValueError(f"{len(clash)} output file(s) already exist, e.g. {clash[0]} (use --force)")
    written = []
    for part, name, sname in zip(parts, names, site_names):
        written.append(io.write_plan(out_dir / name, part))
        if sites is not None:
            written.append(io.write_json(out_dir / sname, part_sites(part, sites)))
    written.append(io.write_json(out_dir / INDEX_NAME, {k: v for k, v in idx.items() if k != "written"}))
    return written


def cmd_plan_split(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "plan-split", DEFAULTS)
    if (args.by is None) == (args.parts is None):
        raise ValueError("give exactly one of --by or --parts")
    depth = int(args.depth if args.depth is not None else conf["depth"])
    if depth < 0:
        raise ValueError("--depth must be >= 0")
    prefix = str(conf["prefix"])
    if not prefix or "/" in prefix or "\\" in prefix:
        raise ValueError(f"config prefix {prefix!r} must be a plain file-name prefix")
    plan_path = io.resolve_plan_path(args.plan, args.run)
    doc = io.load_doc(plan_path)
    sites = io.load_sites(plan_path, args.sites)
    rules = _owner_rules(args) if args.by == "owner" else None
    mode = f"parts={args.parts}" if args.parts is not None else f"by {args.by}"
    groups = group(doc, by=args.by, parts=args.parts, depth=depth, rules=rules, sites=sites)
    if not groups:
        raise ValueError("the plan has no batches to split")
    parts = build_parts(doc, groups, source=plan_path, mode=mode)
    width = max(2, len(str(len(parts))))
    names = [f"{prefix}{i:0{width}d}.json" for i in range(1, len(parts) + 1)]
    idx = index(doc, parts, groups, names, source=plan_path, mode=mode)
    idx["written"] = []
    if args.out_dir is not None:
        out_dir = io.check_out_dir(args.out_dir, [plan_path])
        idx["out_dir"] = str(out_dir)
        idx["written"] = write_parts(out_dir, parts, names, idx, sites, args.force)
    if args.format == "text":
        rendered = render_text(idx)
    elif args.format == "md":
        rendered = render_md(idx)
    else:
        rendered = json.dumps(idx, indent=2, default=str)
    print(rendered, end="" if rendered.endswith("\n") else "\n")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("plan-split", help="split a plan.json into several apply-able plans",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    io.add_plan_args(p)
    p.add_argument("--by", choices=BY_CHOICES, default=None, help="grouping key (or use --parts)")
    p.add_argument("--parts", type=int, default=None, help="N parts balanced by edit count (batches stay whole)")
    p.add_argument("--depth", type=int, default=None, help="--by dir: directory depth (0 = full parent dir)")
    p.add_argument("--codeowners", type=Path, default=None, help="--by owner: CODEOWNERS file")
    p.add_argument("--repo", type=Path, default=None, help="--by owner: repo whose CODEOWNERS to use")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="write plan.part-XX.json + index here (not a run dir); omit to preview")
    p.add_argument("--force", action="store_true", help="replace existing part files in --out-dir")
    p.add_argument("--format", choices=FORMATS, default="json", help="index output format (default json)")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_split)
