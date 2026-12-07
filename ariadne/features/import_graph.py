"""Import/dependency graph of a repository, focused on a migration spec's ``source_api``.

Usage::

    ariadne graph --repo workspace/targets/simple-salesforce --spec specs/requests-to-httpx.json
    ariadne graph --repo REPO --spec SPEC --format mermaid --fence --out graph.md
    ariadne graph --repo REPO --spec SPEC --format dot --depth 1 --no-tests | dot -Tsvg > g.svg
    ariadne graph --repo REPO --format json --all          # whole-repo graph, no spec focus

Every ``.py`` file (honouring ``index.exclude_dirs``) is parsed with :mod:`ast` (never
imported or executed). Module names follow ``__init__.py`` packages, so ``src/`` layouts
work. Each ``import`` / ``from ... import`` (relative ones resolved) becomes an edge to the
longest matching internal module; imports of anything else are recorded per module as
external top-level packages (stdlib excluded).

With ``--spec``, modules that import the source package (the top-level names of
``source_api``, e.g. ``requests``) or reference a ``source_api`` symbol (alias-aware:
``import requests as r; r.get`` and ``from requests import Session`` both count) are
**direct**; modules that import a direct module, up to ``--depth`` hops (default
unlimited, 0 = direct only), are **transitive**. Test modules among them are listed as
``impacted_tests``: the tests worth running after the migration.

Node metrics (computed on the whole repo graph): ``fan_in`` / ``fan_out`` (distinct
internal importers / imports), ``is_test``, ``is_package``, ``loc``, ``source_hits``,
``distance`` (hops to the nearest direct module) and ``external_imports``. Import cycles
(strongly connected components) are reported too.

Output: ``--format json`` (default) prints the full graph; ``mermaid`` / ``dot`` print the
diagram, which by default shows only direct + transitive modules plus the source package
(``--all`` shows every module, ``--no-tests`` hides tests, ``max_nodes`` caps the size).
With ``--out FILE`` the rendering goes to that file and a JSON summary is printed.
Exit codes: 0 ok, 2 bad input. Config (``features.import-graph``): ``depth``,
``max_hits``, ``max_nodes``, ``direction``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._import_graph_scan import ModuleInfo

FEATURE = {
    "name": "import-graph",
    "summary": "module import graph highlighting direct and transitive users of a spec's source_api "
               "(Mermaid / DOT / JSON with fan-in, fan-out, tests)",
    "commands": ["graph"],
}

FORMATS = ("json", "mermaid", "dot")
DIRECTIONS = ("LR", "RL", "TB", "BT")
DEFAULTS: dict[str, Any] = {"depth": None, "max_hits": 20, "max_nodes": 300, "direction": "LR"}
MERMAID_MAX_EDGES = 500  # Mermaid's default maxEdges; larger diagrams fail to render
_ROLE_RANK = {"direct": 0, "transitive": 1, "other": 2}


@dataclass
class EdgeInfo:
    lines: list[int] = field(default_factory=list)
    lazy: bool = True         # True only while every import of this pair is lazy
    type_only: bool = True    # True only while every import of this pair is TYPE_CHECKING-only


@dataclass
class ImportGraph:
    modules: dict[str, ModuleInfo]
    edges: dict[tuple[str, str], EdgeInfo]
    externals: dict[str, list[str]]           # module -> sorted third-party top-level names
    source_roots: list[str]
    root_users: dict[str, list[str]]          # source root -> modules importing it (not internal)
    distance: dict[str, int] = field(default_factory=dict)  # 0 = direct, n = n hops away

    def fan_in(self) -> dict[str, int]:
        out = dict.fromkeys(self.modules, 0)
        for _, dst in self.edges:
            out[dst] += 1
        return out

    def fan_out(self) -> dict[str, int]:
        out = dict.fromkeys(self.modules, 0)
        for src, _ in self.edges:
            out[src] += 1
        return out

    def role(self, name: str) -> str:
        d = self.distance.get(name)
        return "other" if d is None else ("direct" if d == 0 else "transitive")


def _resolve(target: str, internal: dict[str, ModuleInfo]) -> str | None:
    """Longest dotted prefix of ``target`` that is an internal module."""
    parts = target.split(".")
    for i in range(len(parts), 0, -1):
        cand = ".".join(parts[:i])
        if cand in internal:
            return cand
    return None


def build_graph(modules: list[ModuleInfo], source_roots: list[str]) -> ImportGraph:
    internal = {m.name: m for m in modules}
    stdlib = sys.stdlib_module_names
    edges: dict[tuple[str, str], EdgeInfo] = {}
    externals: dict[str, list[str]] = {}
    root_users: dict[str, list[str]] = {r: [] for r in source_roots if r not in internal}
    for m in modules:
        ext: set[str] = set()
        for ref in m.imports:
            dst = _resolve(ref.target, internal)
            if dst is None:
                top = ref.target.split(".")[0]
                if top in root_users and m.name not in root_users[top]:
                    root_users[top].append(m.name)
                if top not in stdlib and top != "__future__":
                    ext.add(top)
                continue
            if dst == m.name:
                continue
            e = edges.setdefault((m.name, dst), EdgeInfo())
            e.lines.append(ref.line)
            e.lazy &= ref.lazy
            e.type_only &= ref.type_only
        externals[m.name] = sorted(ext)
    for e in edges.values():
        e.lines = sorted(set(e.lines))
    return ImportGraph(internal, dict(sorted(edges.items())), externals, sorted(source_roots), root_users)


def mark_impact(g: ImportGraph, depth: int | None) -> None:
    """BFS from direct modules over reverse edges, up to ``depth`` hops (None = unlimited)."""
    importers: dict[str, list[str]] = {n: [] for n in g.modules}
    for src, dst in g.edges:
        importers[dst].append(src)
    importing = {u for users in g.root_users.values() for u in users}
    direct = [n for n, m in g.modules.items() if m.source_hits or n in importing]
    g.distance = dict.fromkeys(direct, 0)
    queue = deque(direct)
    while queue:
        cur = queue.popleft()
        if depth is not None and g.distance[cur] >= depth:
            continue
        for imp in sorted(importers[cur]):
            if imp not in g.distance:
                g.distance[imp] = g.distance[cur] + 1
                queue.append(imp)


def find_cycles(g: ImportGraph) -> list[list[str]]:
    """Strongly connected components with more than one module (iterative Tarjan)."""
    adj: dict[str, list[str]] = {n: [] for n in g.modules}
    for src, dst in g.edges:
        adj[src].append(dst)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []
    counter = 0
    for root in g.modules:
        if root in index:
            continue
        work: list[tuple[str, int]] = [(root, 0)]
        while work:
            node, i = work.pop()
            if i == 0:
                index[node] = low[node] = counter
                counter += 1
                stack.append(node)
                on_stack.add(node)
            if i < len(adj[node]):
                work.append((node, i + 1))
                nxt = adj[node][i]
                if nxt not in index:
                    work.append((nxt, 0))
                elif nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
                continue
            if low[node] == index[node]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == node:
                        break
                if len(comp) > 1:
                    sccs.append(sorted(comp))
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
    return sorted(sccs)


def node_records(g: ImportGraph, max_hits: int) -> list[dict[str, Any]]:
    fin, fout = g.fan_in(), g.fan_out()
    out = []
    for name, m in g.modules.items():
        out.append({
            "id": name, "kind": "module", "path": m.path, "role": g.role(name),
            "distance": g.distance.get(name), "fan_in": fin[name], "fan_out": fout[name],
            "is_test": m.is_test, "is_package": m.is_package, "loc": m.loc,
            "source_hits": len(m.source_hits),
            "hits": [{"symbol": s, "line": ln} for s, ln in m.source_hits[:max_hits]],
            "external_imports": g.externals.get(name, []),
        })
    return out


def edge_records(g: ImportGraph) -> list[dict[str, Any]]:
    return [{"src": s, "dst": d, "lines": e.lines, "lazy": e.lazy, "type_only": e.type_only}
            for (s, d), e in g.edges.items()]


def _priority(n: dict[str, Any]) -> tuple[int, int, int, str]:
    return (_ROLE_RANK[n["role"]], n["distance"] if n["distance"] is not None else 0, -n["fan_in"], n["id"])


def diagram_view(g: ImportGraph, nodes: list[dict[str, Any]], *, focus: bool, tests: bool,
                 max_nodes: int) -> tuple[dict[str, Any], list[str]]:
    """Nodes/edges to draw plus notes about what was left out."""
    notes: list[str] = []
    keep = [n for n in nodes if (not focus or n["role"] != "other") and (tests or not n["is_test"])]
    if len(keep) > max_nodes:
        notes.append(f"{len(keep) - max_nodes} module(s) not drawn (max_nodes={max_nodes})")
        keep = sorted(keep, key=_priority)[:max_nodes]
        keep.sort(key=lambda n: n["id"])
    ids = {n["id"] for n in keep}
    edges = [e for e in edge_records(g) if e["src"] in ids and e["dst"] in ids]
    ext_nodes, ext_edges = _external_source_nodes(g, ids)
    view = {"nodes": keep + ext_nodes, "edges": edges + ext_edges}
    if len(view["edges"]) > MERMAID_MAX_EDGES:
        notes.append(f"{len(view['edges'])} edges exceed Mermaid's default maxEdges={MERMAID_MAX_EDGES}; "
                     "use --depth, --no-tests or --format dot")
    return view, notes


def _external_source_nodes(g: ImportGraph, drawn: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes, edges = [], []
    for root, importers in g.root_users.items():
        users = sorted(u for u in importers if u in drawn)
        if not users:
            continue
        hits = sum(1 for n in g.modules.values() for s, _ in n.source_hits if s.split(".")[0] == root)
        nodes.append({"id": root, "kind": "external", "role": "external", "source_hits": hits, "is_test": False})
        edges.extend({"src": u, "dst": root, "lazy": False, "type_only": False} for u in users)
    return nodes, edges


def summarize(g: ImportGraph, nodes: list[dict[str, Any]], cycles: list[list[str]],
              errors: list[dict[str, str]]) -> dict[str, Any]:
    by_role = {r: sorted(n["id"] for n in nodes if n["role"] == r) for r in ("direct", "transitive")}
    top_fan_in = sorted((n for n in nodes if n["fan_in"]), key=lambda n: (-n["fan_in"], n["id"]))[:5]
    return {
        "n_modules": len(nodes), "n_edges": len(g.edges), "n_test_modules": sum(n["is_test"] for n in nodes),
        "n_direct": len(by_role["direct"]), "n_transitive": len(by_role["transitive"]),
        "direct": by_role["direct"], "transitive": by_role["transitive"],
        "impacted_tests": sorted(n["path"] for n in nodes if n["is_test"] and n["role"] != "other"),
        "n_source_hits": sum(n["source_hits"] for n in nodes),
        "top_fan_in": [{"module": n["id"], "fan_in": n["fan_in"]} for n in top_fan_in],
        "n_cycles": len(cycles), "n_parse_errors": len(errors),
    }


def _load_source(spec_path: Path | None) -> tuple[dict[str, Any] | None, frozenset[str], list[str]]:
    if spec_path is None:
        return None, frozenset(), []
    from ariadne.pipeline import load_spec

    spec = load_spec(spec_path)
    api = frozenset(s.strip() for s in spec.source_api if isinstance(s, str) and s.strip())
    roots = sorted({s.split(".")[0] for s in api})
    return {"id": spec.id, "title": spec.title, "path": str(spec_path)}, api, roots


def build(repo: Path, cfg: dict[str, Any], spec_path: Path | None, depth: int | None,
          max_hits: int) -> tuple[ImportGraph, dict[str, Any]]:
    """Scan ``repo`` and return the graph plus the full JSON document."""
    from ariadne.features._import_graph_scan import exclude_dirs, scan_repo
    from ariadne.guard.policy import redact

    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"repository path is not a directory: {repo}")
    spec, api, roots = _load_source(spec_path)
    modules = scan_repo(repo, exclude_dirs(cfg), api)
    g = build_graph(modules, roots)
    if spec is not None:
        mark_impact(g, depth)
    nodes = node_records(g, max_hits)
    cycles = find_cycles(g)
    errors = [{"path": m.path, "error": redact(m.error)} for m in modules if m.error]
    doc = {
        "repo": str(repo), "spec": spec, "source_roots": roots, "depth": depth,
        "summary": summarize(g, nodes, cycles, errors),
        "nodes": nodes, "edges": edge_records(g), "cycles": cycles, "parse_errors": errors,
    }
    return g, doc


def _depth(value: Any) -> int | None:
    if value is None:
        return None
    d = int(value)
    if d < 0:
        raise ValueError(f"--depth must be >= 0, got {d}")
    return d


def cmd_graph(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._import_graph_render import to_dot, to_mermaid

    cfg = _config(args)
    fcfg = feature_config(cfg, FEATURE["name"], DEFAULTS)
    depth = _depth(args.depth if args.depth is not None else fcfg["depth"])
    direction = args.direction or str(fcfg["direction"])
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {', '.join(DIRECTIONS)}, got {direction!r}")
    max_nodes = int(args.max_nodes if args.max_nodes is not None else fcfg["max_nodes"])
    if max_nodes < 1:
        raise ValueError(f"max_nodes must be >= 1, got {max_nodes}")
    max_hits = int(fcfg["max_hits"])
    if max_hits < 0:
        raise ValueError(f"max_hits must be >= 0, got {max_hits}")
    g, doc = build(args.repo, cfg, args.spec, depth, max_hits)

    notes: list[str] = []
    if args.format == "json":
        text = json.dumps(doc, indent=2, default=str) + "\n"
    else:
        view, notes = diagram_view(g, doc["nodes"], focus=doc["spec"] is not None and not args.all,
                                   tests=not args.no_tests, max_nodes=max_nodes)
        title = doc["spec"]["id"] if doc["spec"] else Path(doc["repo"]).name
        text = (to_mermaid(view, direction=direction, fence=args.fence) if args.format == "mermaid"
                else to_dot(view, direction=direction, title=title))
        doc["summary"]["drawn"] = {"nodes": len(view["nodes"]), "edges": len(view["edges"])}
    if args.out is None:
        sys.stdout.write(text)
        for note in notes:
            print(f"ariadne graph: note: {note}", file=sys.stderr)
        return 0
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    _emit({"out": str(out), "format": args.format, "repo": doc["repo"], "spec": doc["spec"],
           "source_roots": doc["source_roots"], "depth": depth, "summary": doc["summary"],
           "cycles": doc["cycles"], "parse_errors": doc["parse_errors"], "notes": notes})
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("graph", help=FEATURE["summary"], description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    _common(p, spec=False)
    p.add_argument("--spec", type=Path, default=None,
                   help="MigrationSpec JSON whose source_api is highlighted (omit for a plain graph)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default: json)")
    p.add_argument("--depth", type=int, default=None,
                   help="max import hops from direct users to mark as transitive (default: unlimited; 0 = direct only)")
    p.add_argument("--all", action="store_true", help="diagrams: draw every module, not only the impacted ones")
    p.add_argument("--no-tests", action="store_true", help="diagrams: hide test modules")
    p.add_argument("--max-nodes", type=int, default=None, help="diagrams: cap on modules drawn (default: config)")
    p.add_argument("--direction", choices=DIRECTIONS, default=None, help="diagram direction (default: LR)")
    p.add_argument("--fence", action="store_true", help="mermaid: wrap in a ```mermaid fence for Markdown")
    p.add_argument("--out", type=Path, default=None, help="write the rendering here and print a JSON summary")
    p.set_defaults(func=cmd_graph)
