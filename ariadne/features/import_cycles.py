"""Module import cycles of a repository (``ariadne cycles``).

Usage::

    python -m ariadne cycles --repo workspace/targets/simple-salesforce          # JSON report
    python -m ariadne cycles --repo REPO --format text
    python -m ariadne cycles --repo REPO --runtime-only --format md --out cycles.md
    python -m ariadne cycles --repo REPO --format mermaid --fence > cycles.md
    python -m ariadne cycles --repo REPO --fail-on-cycles                       # exit 1 when cycles exist

Every ``.py`` file (honouring ``index.exclude_dirs``) is parsed with :mod:`ast`, never imported
or executed; the graph is the one ``ariadne graph`` builds (relative imports resolved, module
names follow ``__init__.py`` packages, ``src/`` layouts work). Strongly connected components with
more than one module are found with Tarjan's algorithm; for each one the **shortest cycle** is
reported as a chain of ``file:line`` imports, plus a suggested edge to break (the cycle edge with
the fewest import statements, lazy / ``TYPE_CHECKING`` ones excluded since they rarely bite).

Edges carry two flags: ``type_only`` (every import of the pair sits under ``if TYPE_CHECKING:``)
and ``lazy`` (every import of the pair is inside a function body). ``--exclude-type-checking`` and
``--exclude-lazy`` (``--runtime-only`` = both) drop such edges before the search, which shows the
cycles that can actually fail at import time. Without them each cycle says whether it is
``runtime`` (every edge executes at import) or ``soft``.

Formats: ``json`` (default), ``text``, ``md``, ``mermaid`` (the SCC members, cycle edges bold,
lazy/type-only edges dotted; ``--fence`` wraps it for Markdown). ``--out`` writes the rendering and
prints a JSON summary. Exit codes: 0 ok, 1 cycles found with ``--fail-on-cycles``, 2 bad input.
Config (``features.import-cycles``): ``exclude_type_checking``, ``exclude_lazy``, ``include_tests``
(default true), ``max_cycles`` (200), ``direction`` (LR).
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "import-cycles",
    "summary": "module import cycles (Tarjan SCC over the AST import graph, relative imports resolved): shortest "
               "cycle per SCC with file:line, TYPE_CHECKING/function-local edges marked or excluded; json|text|md|mermaid",
    "commands": ["cycles"],
}

FORMATS = ("json", "text", "md", "mermaid")
DIRECTIONS = ("LR", "RL", "TB", "BT")
DEFAULTS: dict[str, Any] = {
    "exclude_type_checking": False,
    "exclude_lazy": False,
    "include_tests": True,
    "max_cycles": 200,
    "direction": "LR",
}


def _adjacency(edges: dict[tuple[str, str], Any], members: set[str]) -> dict[str, list[str]]:
    adj: dict[str, list[str]] = {m: [] for m in sorted(members)}
    for src, dst in edges:
        if src in members and dst in members:
            adj[src].append(dst)
    for v in adj.values():
        v.sort()
    return adj


def shortest_cycle(members: list[str], edges: dict[tuple[str, str], Any]) -> list[str]:
    """Shortest cycle inside one SCC as ``[a, b, ..., a]``; ties go to the lexicographically smallest."""
    adj = _adjacency(edges, set(members))
    best: list[str] | None = None
    for start in sorted(members):
        prev: dict[str, str] = {}
        queue = deque([start])
        seen = {start}
        found = False
        while queue and not found:
            cur = queue.popleft()
            for nxt in adj[cur]:
                if nxt == start:
                    chain = [cur]
                    while chain[-1] != start:
                        chain.append(prev[chain[-1]])
                    cycle = [*reversed(chain), start]
                    if best is None or (len(cycle), cycle) < (len(best), best):
                        best = cycle
                    found = True
                    break
                if nxt not in seen:
                    seen.add(nxt)
                    prev[nxt] = cur
                    queue.append(nxt)
        if best is not None and len(best) == 3:  # a 2-cycle cannot be beaten
            break
    return best or []


def _filtered_graph(g: Any, *, exclude_type_checking: bool, exclude_lazy: bool, include_tests: bool) -> Any:
    from ariadne.features.import_graph import ImportGraph

    modules = {n: m for n, m in g.modules.items() if include_tests or not m.is_test}
    edges = {(s, d): e for (s, d), e in g.edges.items()
             if s in modules and d in modules
             and not (exclude_type_checking and e.type_only) and not (exclude_lazy and e.lazy)}
    return ImportGraph(modules, edges, g.externals, g.source_roots, g.root_users)


def _edge_record(g: Any, src: str, dst: str) -> dict[str, Any]:
    e = g.edges[(src, dst)]
    return {"src": src, "dst": dst, "path": g.modules[src].path, "lines": list(e.lines),
            "type_only": e.type_only, "lazy": e.lazy}


def _break_suggestion(chain: list[dict[str, Any]]) -> dict[str, Any] | None:
    runtime = [c for c in chain if not c["type_only"] and not c["lazy"]]
    if not runtime:
        return None
    pick = min(runtime, key=lambda c: (len(c["lines"]), c["src"], c["dst"]))
    return {"src": pick["src"], "dst": pick["dst"], "at": f"{pick['path']}:{pick['lines'][0]}",
            "hint": "move this import into the function that needs it, under TYPE_CHECKING, "
                    "or extract the shared names into a module both can import"}


def analyse(g: Any, opts: dict[str, Any]) -> dict[str, Any]:
    """Cycles of the (filtered) import graph ``g`` as a JSON-ready dict."""
    from ariadne.features.import_graph import find_cycles

    fg = _filtered_graph(g, exclude_type_checking=bool(opts["exclude_type_checking"]),
                         exclude_lazy=bool(opts["exclude_lazy"]), include_tests=bool(opts["include_tests"]))
    sccs = find_cycles(fg)
    sccs.sort(key=lambda c: (-len(c), c))
    cycles: list[dict[str, Any]] = []
    for i, comp in enumerate(sccs, 1):
        members = set(comp)
        path = shortest_cycle(comp, fg.edges)
        chain = [_edge_record(fg, a, b) for a, b in zip(path, path[1:])]
        internal = [_edge_record(fg, s, d) for (s, d) in fg.edges if s in members and d in members]
        runtime = all(not c["type_only"] and not c["lazy"] for c in chain)
        cycles.append({
            "id": i, "size": len(comp), "modules": comp,
            "paths": sorted(fg.modules[m].path for m in comp),
            "has_tests": any(fg.modules[m].is_test for m in comp),
            "shortest_cycle": path, "cycle_length": len(chain), "chain": chain,
            "kind": "runtime" if runtime else "soft",
            "n_internal_edges": len(internal),
            "n_soft_edges": sum(1 for e in internal if e["type_only"] or e["lazy"]),
            "break_suggestion": _break_suggestion(chain),
            "edges": internal,
        })
    in_cycles = {m for c in sccs for m in c}
    return {
        "n_modules": len(fg.modules), "n_edges": len(fg.edges),
        "n_type_only_edges": sum(e.type_only for e in fg.edges.values()),
        "n_lazy_edges": sum(e.lazy for e in fg.edges.values()),
        "n_cycles": len(cycles), "n_runtime_cycles": sum(c["kind"] == "runtime" for c in cycles),
        "n_modules_in_cycles": len(in_cycles), "largest_cycle": max((c["size"] for c in cycles), default=0),
        "cycles": cycles,
    }


def build(repo: Path, cfg: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._import_graph_scan import exclude_dirs, scan_repo
    from ariadne.features.import_graph import build_graph
    from ariadne.guard.policy import redact

    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"repository path is not a directory: {repo}")
    modules = scan_repo(repo, exclude_dirs(cfg), frozenset())
    g = build_graph(modules, [])
    result = analyse(g, opts)
    limit = int(opts["max_cycles"])
    truncated = len(result["cycles"]) > limit
    result["cycles"] = result["cycles"][:limit]
    return {
        "repo": str(repo),
        "options": {k: opts[k] for k in ("exclude_type_checking", "exclude_lazy", "include_tests")},
        "summary": {k: v for k, v in result.items() if k != "cycles"} | {"truncated": truncated},
        "cycles": result["cycles"],
        "parse_errors": [{"path": m.path, "error": redact(m.error)} for m in modules if m.error],
    }


def _chain_text(c: dict[str, Any]) -> list[str]:
    out = []
    for e in c["chain"]:
        tag = " (TYPE_CHECKING)" if e["type_only"] else " (lazy)" if e["lazy"] else ""
        out.append(f"{e['src']} -> {e['dst']}  at {e['path']}:{','.join(map(str, e['lines']))}{tag}")
    return out


def render_text(doc: dict[str, Any]) -> str:
    s = doc["summary"]
    out = [f"import cycles in {doc['repo']}",
           f"modules {s['n_modules']}, edges {s['n_edges']} (type-only {s['n_type_only_edges']}, lazy {s['n_lazy_edges']})",
           f"cycles {s['n_cycles']} (runtime {s['n_runtime_cycles']}), modules in cycles {s['n_modules_in_cycles']}", ""]
    for c in doc["cycles"]:
        out.append(f"#{c['id']} [{c['kind']}] {c['size']} module(s): {', '.join(c['modules'])}")
        out.append(f"  shortest: {' -> '.join(c['shortest_cycle'])}")
        out += [f"    {line}" for line in _chain_text(c)]
        if c["break_suggestion"]:
            b = c["break_suggestion"]
            out.append(f"  break: {b['src']} -> {b['dst']} at {b['at']}")
        out.append("")
    if not doc["cycles"]:
        out.append("no import cycles")
    for e in doc["parse_errors"]:
        out.append(f"unparsable {e['path']}: {e['error']}")
    return "\n".join(out).rstrip() + "\n"


def render_md(doc: dict[str, Any]) -> str:
    from ariadne.features._unsafe_calls_common import md_cell as _md

    s = doc["summary"]
    out = ["# Import cycles", "",
           f"- Modules: {s['n_modules']}, import edges: {s['n_edges']} "
           f"(TYPE_CHECKING-only {s['n_type_only_edges']}, function-local {s['n_lazy_edges']})",
           f"- Cycles: **{s['n_cycles']}** (runtime {s['n_runtime_cycles']}), "
           f"modules involved: {s['n_modules_in_cycles']}, largest: {s['largest_cycle']}", ""]
    if doc["cycles"]:
        out += ["| # | Kind | Size | Shortest cycle | Break at |", "|--:|---|--:|---|---|"]
        for c in doc["cycles"]:
            b = c["break_suggestion"]
            out.append(f"| {c['id']} | {c['kind']} | {c['size']} | `{_md(' -> '.join(c['shortest_cycle']))}` | "
                       f"{'`' + _md(b['at']) + '`' if b else '-'} |")
        out.append("")
        for c in doc["cycles"]:
            out += [f"## Cycle {c['id']}", ""] + [f"- `{_md(line)}`" for line in _chain_text(c)] + [""]
    else:
        out += ["No import cycles.", ""]
    for e in doc["parse_errors"]:
        out.append(f"- unparsable `{_md(e['path'])}`: {_md(e['error'])}")
    return "\n".join(out).rstrip() + "\n"


def render_mermaid(doc: dict[str, Any], *, direction: str = "LR", fence: bool = False) -> str:
    from ariadne.features._import_graph_render import _mm_text

    out = [f"flowchart {direction}",
           "  classDef cyc fill:#f8d7da,stroke:#c0392b,color:#212529"]
    ids: dict[str, str] = {}
    link = 0
    bold: list[int] = []
    for c in doc["cycles"]:
        out.append(f"  subgraph scc{c['id']}[\"cycle {c['id']} ({c['kind']})\"]")
        for m in c["modules"]:
            ids[m] = f"m{len(ids)}"
            out.append(f"    {ids[m]}[\"{_mm_text(m)}\"]")
        out.append("  end")
        on_cycle = {(e["src"], e["dst"]) for e in c["chain"]}
        for e in c["edges"]:
            arrow = "-.->" if e["type_only"] or e["lazy"] else "-->"
            out.append(f"  {ids[e['src']]} {arrow} {ids[e['dst']]}")
            if (e["src"], e["dst"]) in on_cycle:
                bold.append(link)
            link += 1
    if ids:
        out.append(f"  class {','.join(ids.values())} cyc")
    if bold:
        out.append(f"  linkStyle {','.join(map(str, bold))} stroke:#c0392b,stroke-width:3px")
    text = "\n".join(out) + "\n"
    return f"```mermaid\n{text}```\n" if fence else text


def resolve_options(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features import feature_config

    opts = feature_config(cfg, FEATURE["name"], DEFAULTS)
    if args.runtime_only:
        opts["exclude_type_checking"] = opts["exclude_lazy"] = True
    if args.exclude_type_checking:
        opts["exclude_type_checking"] = True
    if args.exclude_lazy:
        opts["exclude_lazy"] = True
    if args.no_tests:
        opts["include_tests"] = False
    if args.max_cycles is not None:
        opts["max_cycles"] = args.max_cycles
    if int(opts["max_cycles"]) < 1:
        raise ValueError(f"max_cycles must be >= 1, got {opts['max_cycles']}")
    opts["direction"] = args.direction or str(opts["direction"])
    if opts["direction"] not in DIRECTIONS:
        raise ValueError(f"direction must be one of {', '.join(DIRECTIONS)}, got {opts['direction']!r}")
    return opts


def cmd_cycles(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features._unsafe_calls_common import emit_output

    cfg = _config(args)
    opts = resolve_options(args, cfg)
    doc = build(args.repo, cfg, opts)
    if args.format == "text":
        rendered = render_text(doc)
    elif args.format == "md":
        rendered = render_md(doc)
    elif args.format == "mermaid":
        rendered = render_mermaid(doc, direction=opts["direction"], fence=args.fence)
    else:
        rendered = json.dumps(doc, indent=2, default=str) + "\n"
    s = doc["summary"]
    emit_output(args, rendered, {"repo": doc["repo"], "n_cycles": s["n_cycles"],
                                 "n_runtime_cycles": s["n_runtime_cycles"],
                                 "n_modules_in_cycles": s["n_modules_in_cycles"]})
    return 1 if args.fail_on_cycles and s["n_cycles"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("cycles", help=FEATURE["summary"], description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True, help="repository root (read-only)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; stdout then gets a JSON summary")
    p.add_argument("--exclude-type-checking", action="store_true", help="ignore imports under `if TYPE_CHECKING:`")
    p.add_argument("--exclude-lazy", action="store_true", help="ignore function-local imports")
    p.add_argument("--runtime-only", action="store_true", help="both of the above: only import-time cycles")
    p.add_argument("--no-tests", action="store_true", help="leave test modules out of the graph")
    p.add_argument("--max-cycles", type=int, default=None, help="cap on cycles listed (default 200)")
    p.add_argument("--direction", choices=DIRECTIONS, default=None, help="mermaid direction (default LR)")
    p.add_argument("--fence", action="store_true", help="mermaid: wrap in a ```mermaid fence")
    p.add_argument("--fail-on-cycles", action="store_true", help="exit 1 when any cycle is found")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_cycles)
