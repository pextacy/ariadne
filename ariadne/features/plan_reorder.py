"""Reorder the batches of a plan.json (the order ``ariadne apply`` runs them in).

Usage::

    ariadne plan-reorder --run runs/RUN --strategy risk                   # report only
    ariadne plan-reorder --run RUN --strategy risk --out /tmp/plan.risk.json
    ariadne plan-reorder --plan plan.json --strategy size --descending --format text
    ariadne plan-reorder --run RUN --strategy file-locality --out /tmp/p.json
    ariadne plan-reorder --run RUN --strategy dependency --repo path/to/clone --out /tmp/p.json
    ariadne plan-reorder --run RUN --order b03,b01 --out /tmp/p.json      # explicit (rest keep order)

Strategies (every one is a stable sort: ties keep the input order, so the result is
deterministic and running it twice changes nothing):

* ``risk``           low -> medium -> high (what ``plan-check``'s risk-order check wants);
* ``size``           fewest edits first (then fewest sites); ``--descending`` for largest first;
* ``file-locality``  batches touching the same files end up adjacent: starting from the first
                     batch, the next one is the remaining batch sharing the most files with the
                     batch just placed (Jaccard overlap; ties and no-overlap fall back to the
                     input order);
* ``dependency``     a batch whose edits touch a module that another batch's files import goes
                     first (topological order, ties in input order; import cycles are broken at
                     the batch with the fewest unmet dependencies and reported). Imports come from the files in ``--repo``
                     (default: the ``repo`` recorded in the run's summary.json) parsed with
                     ``ast``; without a repo, from the import lines in the edits' text;
* ``explicit``       ``--order b03,b01``: those batches first, in that order, then the rest in
                     input order (``--strict`` requires every batch to be listed).

Only the batch order changes (ids, edits, statuses untouched); the result is checked with
``ariadne apply``'s plan loader. The report lists every move (``from``/``to`` positions, 1-based)
and the number of risk-order inversions before and after. Nothing is written without ``--out``
(never inside a run directory, never over an existing file without ``--force``).

Output: JSON (default), ``--format text`` or ``md``. Exit 0; with ``--exit-code`` 1 when the
order changed; 2 on bad input. Config (``features.plan-reorder``): ``strategy`` ("risk").
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from ariadne.features import _plan_ops_io as io

FEATURE = {
    "name": "plan-reorder",
    "summary": "reorder plan batches by risk, size, file locality, import dependency or an explicit list; "
               "stable, reports moves, writes --out",
    "commands": ["plan-reorder"],
}

STRATEGIES = ("risk", "size", "file-locality", "dependency", "explicit")
DEFAULTS: dict[str, Any] = {"strategy": "risk"}
FORMATS = ("json", "text", "md")
_IMPORT_LINE = re.compile(r"^\s*(?:from\s+(\.*[\w.]*)\s+import\s+([\w.*, ()]+)|import\s+([\w., ]+))")


def order_risk(batches: list[dict[str, Any]]) -> list[int]:
    return sorted(range(len(batches)), key=lambda i: (io.risk_rank(batches[i].get("risk")), i))


def order_size(batches: list[dict[str, Any]], descending: bool = False) -> list[int]:
    sign = -1 if descending else 1

    def key(i: int) -> tuple[int, int, int]:
        b = batches[i]
        return sign * len(b.get("edits") or []), sign * len(b.get("site_ids") or []), i
    return sorted(range(len(batches)), key=key)


def order_locality(batches: list[dict[str, Any]], sites: dict[str, dict[str, Any]] | None = None) -> list[int]:
    files = [set(io.batch_files(b, sites)) for b in batches]
    remaining = list(range(len(batches)))
    out: list[int] = []
    while remaining:
        if not out:
            pick = remaining[0]
        else:
            last = files[out[-1]]

            def score(i: int) -> tuple[float, int]:
                union = last | files[i]
                return (-(len(last & files[i]) / len(union)) if union else 0.0, i)
            pick = min(remaining, key=score)
        out.append(pick)
        remaining.remove(pick)
    return out


def order_explicit(batches: list[dict[str, Any]], order: list[str], strict: bool = False) -> list[int]:
    ids = [str(b.get("id")) for b in batches]
    unknown = [o for o in order if o not in ids]
    if unknown:
        raise ValueError(f"--order names unknown batch id(s): {', '.join(unknown)}")
    if strict and set(order) != set(ids):
        missing = [i for i in ids if i not in order]
        raise ValueError(f"--strict: --order must list every batch; missing {', '.join(missing)}")
    first = [ids.index(o) for o in order]
    return first + [i for i in range(len(ids)) if i not in first]


def module_of(rel: str, repo: Path | None) -> str:
    """Dotted module name of a repo-relative .py path (packages followed upward when a repo is known)."""
    p = PurePosixPath(rel)
    parts = [] if p.name == "__init__.py" else [p.stem]
    parent = p.parent
    if repo is not None:
        while parent != PurePosixPath(".") and (repo / parent / "__init__.py").is_file():
            parts.insert(0, parent.name)
            parent = parent.parent
    else:
        parts = [*(x for x in parent.parts if x not in (".", "src")), *parts]
    return ".".join(parts)


def _imports_from_text(text: str, module: str) -> set[str]:
    pkg = module.split(".")[:-1]
    out: set[str] = set()
    for line in text.splitlines():
        m = _IMPORT_LINE.match(line)
        if not m:
            continue
        if m.group(3):
            out |= {n.split(" as ")[0].strip() for n in m.group(3).split(",") if n.strip()}
            continue
        base = m.group(1)
        level = len(base) - len(base.lstrip("."))
        mod = base.lstrip(".")
        if level:
            anchor = pkg[: len(pkg) - (level - 1)] if level - 1 <= len(pkg) else []
            mod = ".".join([*anchor, *([mod] if mod else [])])
        names = [n.strip(" ()").split(" as ")[0] for n in m.group(2).split(",")]
        out |= {f"{mod}.{n}" if n and n != "*" else mod for n in names if mod}
    return out


def file_imports(rel: str, repo: Path | None, edit_texts: list[str]) -> tuple[set[str], str]:
    """Absolute dotted names a file imports, and where they came from ("repo" | "edits")."""
    module = module_of(rel, repo)
    if repo is not None and rel.endswith(".py") and (repo / rel).is_file():
        from ariadne.features._import_graph_scan import scan_module

        info = scan_module(repo / rel, PurePosixPath(rel), module, frozenset())
        if info.error is None:
            return {r.target for r in info.imports}, "repo"
    found: set[str] = set()
    for t in edit_texts:
        found |= _imports_from_text(t, module)
    return found, "edits"


def _imports_module(imports: set[str], module: str) -> bool:
    return bool(module) and any(i == module or i.startswith(module + ".") for i in imports)


def dependency_edges(batches: list[dict[str, Any]], repo: Path | None,
                     sites: dict[str, dict[str, Any]] | None = None) -> tuple[dict[int, set[int]], dict[str, Any]]:
    """``deps[j]`` = batches that must precede batch ``j`` (they edit a module ``j``'s files import)."""
    files = [[f for f in io.batch_files(b, sites) if f.endswith((".py", ".pyi"))] for b in batches]
    texts: dict[str, list[str]] = {}
    for b in batches:
        for e in b.get("edits") or []:
            texts.setdefault(str(e.get("path")), []).extend([str(e.get("old_text") or ""), str(e.get("new_text") or "")])
    imports: dict[str, set[str]] = {}
    sources: dict[str, int] = {"repo": 0, "edits": 0}
    for rel in sorted({f for fs in files for f in fs}):
        imports[rel], how = file_imports(rel, repo, texts.get(rel, []))
        sources[how] += 1
    provides = [{module_of(f, repo) for f in fs} for fs in files]
    needs = [set().union(*(imports[f] for f in fs)) if fs else set() for fs in files]
    deps: dict[int, set[int]] = {j: set() for j in range(len(batches))}
    edges: list[dict[str, str]] = []
    for i in range(len(batches)):
        for j in range(len(batches)):
            if i == j:
                continue
            hit = sorted(m for m in provides[i] if _imports_module(needs[j], m) and m not in provides[j])
            if hit:
                deps[j].add(i)
                edges.append({"before": str(batches[i]["id"]), "after": str(batches[j]["id"]), "module": hit[0]})
    return deps, {"edges": edges, "import_sources": sources}


def order_dependency(batches: list[dict[str, Any]], repo: Path | None,
                     sites: dict[str, dict[str, Any]] | None = None) -> tuple[list[int], dict[str, Any]]:
    """Kahn's algorithm, ready batches taken in input order; cycles broken at the batch with fewest unmet deps."""
    deps, info = dependency_edges(batches, repo, sites)
    remaining = set(range(len(batches)))
    out: list[int] = []
    broken: list[str] = []
    while remaining:
        ready = sorted(i for i in remaining if not (deps[i] & remaining))
        if not ready:
            pick = min(remaining, key=lambda i: (len(deps[i] & remaining), i))
            broken.append(str(batches[pick]["id"]))
        else:
            pick = ready[0]
        out.append(pick)
        remaining.discard(pick)
    info["cycles_broken_at"] = broken
    return out, info


def risk_inversions(batches: list[dict[str, Any]]) -> int:
    """Pairs (earlier, later) where the earlier batch is riskier."""
    ranks = [io.risk_rank(b.get("risk")) for b in batches]
    return sum(1 for i in range(len(ranks)) for j in range(i + 1, len(ranks)) if ranks[i] > ranks[j])


def moves(before: list[str], after: list[str]) -> list[dict[str, Any]]:
    pos = {bid: i for i, bid in enumerate(before)}
    return [{"batch": bid, "from": pos[bid] + 1, "to": i + 1} for i, bid in enumerate(after) if pos[bid] != i]


def reorder(doc: dict[str, Any], strategy: str, *, order: list[str] | None = None, strict: bool = False,
            descending: bool = False, repo: Path | None = None,
            sites: dict[str, dict[str, Any]] | None = None, source: Path | str = "") -> tuple[dict[str, Any], dict[str, Any]]:
    """(reordered plan, report)."""
    batches = doc["batches"]
    extra: dict[str, Any] = {}
    if strategy == "risk":
        idx = order_risk(batches)
    elif strategy == "size":
        idx = order_size(batches, descending)
    elif strategy == "file-locality":
        idx = order_locality(batches, sites)
    elif strategy == "dependency":
        idx, extra = order_dependency(batches, repo, sites)
    elif strategy == "explicit":
        if not order:
            raise ValueError("strategy explicit needs --order b03,b01,...")
        idx = order_explicit(batches, order, strict)
    else:
        raise ValueError(f"unknown strategy {strategy!r} (choose from {', '.join(STRATEGIES)})")
    new = io.derive(doc, [batches[i] for i in idx])
    before = [str(b["id"]) for b in batches]
    after = [str(b["id"]) for b in new["batches"]]
    mv = moves(before, after)
    if mv:
        new["notes"] = io.append_note(doc.get("notes"), f"plan-reorder: {strategy}")
    io.add_provenance(new, "plan-reorder", source, strategy=strategy, order=after)
    io.verify_doc(new)
    report = {"strategy": strategy, "changed": bool(mv), "n_batches": len(before), "moves": mv,
              "order_before": before, "order_after": after,
              "risk_inversions": {"before": risk_inversions(batches), "after": risk_inversions(new["batches"])},
              **extra}
    return new, report


def render_text(rep: dict[str, Any]) -> str:
    lines = [f"plan-reorder {rep['strategy']}: {len(rep['moves'])} of {rep['n_batches']} batch(es) moved; "
             f"risk inversions {rep['risk_inversions']['before']} -> {rep['risk_inversions']['after']}"]
    lines += [f"  {m['batch']}: {m['from']} -> {m['to']}" for m in rep["moves"]]
    lines.append("order: " + " ".join(rep["order_after"]))
    for e in rep.get("edges", [])[:50]:
        lines.append(f"  dep: {e['before']} before {e['after']} ({e['module']})")
    if rep.get("cycles_broken_at"):
        lines.append("import cycles broken at: " + ", ".join(rep["cycles_broken_at"]))
    if rep.get("out"):
        lines.append(f"written: {rep['out']}")
    return "\n".join(lines) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    out = [f"## Plan reorder ({rep['strategy']})", "",
           f"{len(rep['moves'])} of {rep['n_batches']} batch(es) moved; risk inversions "
           f"{rep['risk_inversions']['before']} -> {rep['risk_inversions']['after']}.", "",
           "| Batch | From | To |", "|---|--:|--:|"]
    out += [f"| {m['batch']} | {m['from']} | {m['to']} |" for m in rep["moves"]]
    out += ["", "New order: " + ", ".join(rep["order_after"])]
    return "\n".join(out) + "\n"


def _repo(args: argparse.Namespace, plan_path: Path) -> Path | None:
    if args.repo is not None:
        repo = args.repo.expanduser()
        if not repo.is_dir():
            raise ValueError(f"repo directory not found: {repo}")
        return repo.resolve()
    summary = plan_path.parent / "summary.json"
    if summary.is_file():
        try:
            recorded = json.loads(summary.read_text(encoding="utf-8")).get("repo")
        except (json.JSONDecodeError, AttributeError):
            recorded = None
        if recorded and Path(recorded).is_dir():
            return Path(recorded).resolve()
    return None


def cmd_plan_reorder(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "plan-reorder", DEFAULTS)
    order = io.id_list(args.order)
    strategy = args.strategy or ("explicit" if order else str(conf["strategy"]))
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r} (choose from {', '.join(STRATEGIES)})")
    if order and strategy != "explicit":
        raise ValueError("--order only goes with --strategy explicit")
    plan_path = io.resolve_plan_path(args.plan, args.run)
    doc = io.load_doc(plan_path)
    sites = io.load_sites(plan_path, args.sites)
    repo = _repo(args, plan_path) if strategy == "dependency" else None
    new, rep = reorder(doc, strategy, order=order, strict=args.strict, descending=args.descending,
                       repo=repo, sites=sites, source=plan_path)
    rep["source"] = io.clean(plan_path)
    if strategy == "dependency":
        rep["repo"] = str(repo) if repo else None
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
    return 1 if args.exit_code and rep["changed"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("plan-reorder", help="reorder plan batches (risk, size, file-locality, dependency, explicit)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    io.add_plan_args(p)
    p.add_argument("--strategy", choices=STRATEGIES, default=None, help="ordering strategy (default: config, risk)")
    p.add_argument("--order", default=None, help="explicit order, comma-separated batch ids (implies explicit)")
    p.add_argument("--strict", action="store_true", help="explicit: --order must list every batch")
    p.add_argument("--descending", action="store_true", help="size: largest batches first")
    p.add_argument("--repo", type=Path, default=None, help="dependency: repo to read imports from")
    p.add_argument("--out", type=Path, default=None, help="write the reordered plan here (not in a run dir)")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    p.add_argument("--format", choices=FORMATS, default="json", help="report format (default json)")
    p.add_argument("--exit-code", action="store_true", help="exit 1 when the order changed")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_reorder)
