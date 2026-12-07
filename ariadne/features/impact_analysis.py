"""Blast radius of migration sites: who calls the code that changes, which public API and tests reach it.

Usage::

    ariadne impact --run runs/offline-migrate-final                    # sites.json + repo from summary.json
    ariadne impact --run RUN --repo path/to/clone --depth 4 --top 20
    ariadne impact --spec specs/requests-to-httpx.json --repo path/to/clone   # sites from AST ground truth
    ariadne impact --run RUN --path simple_salesforce/api.py --fail-above 40 --out /tmp/impact.json

How it works:

1. A lightweight call graph of the repo is built with ``ast`` (see ``_impact_analysis_graph``):
   functions and methods are nodes; calls by name, through imports, ``self``/``cls``/``super()``,
   ``Class.m()`` and variables assigned from ``Class(...)`` are edges. Calls on unknown receivers
   are matched by method name only when the name is unambiguous (``max_ambiguous``).
2. Each site (``sites.json`` of a run, or every AST ground-truth usage of ``--spec``) is mapped to
   its innermost enclosing function. A site whose snippet no longer sits on its line is looked up
   nearby (``relocate_window``) and reported as ``shifted``, or ``stale`` when not found.
3. Callers are walked transitively up to ``--depth`` (production callers) and ``--test-depth``
   (tests). Reached public functions (no ``_``-prefixed part, outside test files) are the entry
   points; ``test*`` functions in test files are the tests that exercise the site.
4. Score per site::

       reach  = callers + entry_weight * entry_points + file_weight * files_reached
       score  = 10 * log2(1 + reach + 1) * risk_factor[risk] * (untested_factor if no test reaches it)
                * (test_site_factor if the site itself is in a test file)

   Per file: the sum, max and count of its site scores plus the union of what they reach.

Output is JSON (sites and files sorted by score, highest first). Exit codes: 0 ok, 1 when
``--fail-above`` is given and a site scores at least that much, 2 bad input.

Config (``features.impact-analysis``): ``depth``, ``test_depth``, ``max_ambiguous``,
``relocate_window``, ``max_list``, ``entry_weight``, ``file_weight``, ``risk_factor``,
``untested_factor``, ``test_site_factor``.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ariadne.features._shared import load_run_sites

if TYPE_CHECKING:
    from ariadne.features._impact_analysis_graph import CallGraph, FuncNode

FEATURE = {
    "name": "impact-analysis",
    "summary": "blast radius of each site: transitive callers, public entry points and tests reached, scored",
    "commands": ["impact"],
}

DEFAULTS: dict[str, Any] = {
    "depth": 3,
    "test_depth": 6,
    "max_ambiguous": 1,
    "relocate_window": 40,
    "max_list": 15,
    "entry_weight": 2.0,
    "file_weight": 1.0,
    "risk_factor": {"low": 1.0, "medium": 1.25, "high": 1.5},
    "untested_factor": 1.3,
    "test_site_factor": 0.5,
}


def spec_sites(repo: Path, spec_path: Path) -> list[dict[str, Any]]:
    """One pseudo-site per AST ground-truth usage of ``spec.source_api`` in ``repo``."""
    from ariadne.eval.groundtruth import ast_ground_truth_detail
    from ariadne.pipeline import load_spec

    spec = load_spec(spec_path)
    gt = ast_ground_truth_detail(repo, spec)
    entry_of = {u: e for e, usages in gt.symbols.items() for u in usages}
    cache: dict[str, list[str]] = {}
    sites = []
    for rel, line in gt.usages:
        if rel not in cache:
            cache[rel] = _file_lines(repo / rel)
        lines = cache[rel]
        snippet = lines[line - 1].strip() if 0 < line <= len(lines) else ""
        sites.append({"id": f"{rel}#{line}", "path": rel, "line": line, "snippet": snippet,
                      "risk": "medium", "api": entry_of.get((rel, line), "")})
    return sites


def _file_lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def locate(site: dict[str, Any], lines: list[str], window: int) -> tuple[int, str]:
    """(line, status): ``exact`` / ``shifted`` (snippet found within ``window``) / ``stale`` / ``unchecked``."""
    line = int(site["line"])
    want = str(site.get("snippet") or "").strip().splitlines()
    if not want or not lines:
        return line, "unchecked"
    first = want[0].strip()
    if 0 < line <= len(lines) and lines[line - 1].strip() == first:
        return line, "exact"
    for delta in range(1, window + 1):
        for cand in (line - delta, line + delta):
            if 0 < cand <= len(lines) and lines[cand - 1].strip() == first:
                return cand, "shifted"
    return line, "stale"


def _inside(repo: Path, rel: str) -> bool:
    """``rel`` names a file under ``repo`` (site paths come from run JSON and must not escape it)."""
    try:
        return (repo / rel).resolve().is_relative_to(repo.resolve())
    except (OSError, ValueError):
        return False


@dataclass
class Reach:
    """What transitively calls one function node."""
    callers: dict[str, int] = field(default_factory=dict)       # non-test caller id -> depth
    tests: dict[str, int] = field(default_factory=dict)         # test function id -> depth
    entry_points: dict[str, int] = field(default_factory=dict)  # public function id -> depth
    via: dict[str, str] = field(default_factory=dict)           # node id -> weakest edge kind on its path
    files: set[str] = field(default_factory=set)


def _weaker(a: str, b: str) -> str:
    from ariadne.features._impact_analysis_graph import EDGE_KINDS

    return a if EDGE_KINDS.index(a) >= EDGE_KINDS.index(b) else b


def reach(graph: CallGraph, start: FuncNode, depth: int, test_depth: int) -> Reach:
    """Breadth-first walk of callers from ``start`` up to ``max(depth, test_depth)`` hops."""
    out = Reach()
    if start.is_public:
        out.entry_points[start.id] = 0
    if start.is_test:
        out.tests[start.id] = 0
    limit = max(depth, test_depth)
    seen = {start.id: 0}
    queue: deque[tuple[str, int, str]] = deque([(start.id, 0, "local")])
    while queue:
        nid, d, path_kind = queue.popleft()
        if d >= limit:
            continue
        for caller, kind in sorted(graph.callers.get(nid, {}).items()):
            if caller in seen:
                continue
            seen[caller] = d + 1
            weakest = _weaker(path_kind, kind) if d else kind
            _record(graph.nodes[caller], d + 1, weakest, out, depth, test_depth)
            queue.append((caller, d + 1, weakest))
    return out


def _record(node: FuncNode, d: int, kind: str, out: Reach, depth: int, test_depth: int) -> None:
    if node.is_test:
        if d <= test_depth:
            out.tests[node.id] = d
            out.via[node.id] = kind
        return
    if d > depth or node.is_test_file:
        return  # test helpers are walked through but are not production callers
    out.callers[node.id] = d
    out.via[node.id] = kind
    out.files.add(node.path)
    if node.is_public:
        out.entry_points[node.id] = d


def score_site(n_callers: int, n_entry: int, n_files: int, n_tests: int, risk: str,
               in_test: bool, opts: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Blast-radius score and its components (see module docstring)."""
    reach_value = n_callers + float(opts["entry_weight"]) * n_entry + float(opts["file_weight"]) * n_files
    base = 10.0 * math.log2(2.0 + reach_value)
    risk_factor = float((opts.get("risk_factor") or {}).get(risk, 1.0))
    untested = float(opts["untested_factor"]) if n_tests == 0 else 1.0
    test_site = float(opts["test_site_factor"]) if in_test else 1.0
    score = round(base * risk_factor * untested * test_site, 2)
    return score, {"reach": round(reach_value, 2), "base": round(base, 2), "risk_factor": risk_factor,
                   "untested_factor": untested, "test_site_factor": test_site}


def _listing(ids: dict[str, int], via: dict[str, str], limit: int) -> list[dict[str, Any]]:
    ordered = sorted(ids.items(), key=lambda kv: (kv[1], kv[0]))[:limit]
    return [{"symbol": nid, "depth": d, **({"via": via[nid]} if nid in via else {})} for nid, d in ordered]


def analyze_site(site: dict[str, Any], graph: CallGraph, repo: Path, opts: dict[str, Any],
                 cache: dict[str, list[str]]) -> tuple[dict[str, Any], Reach | None]:
    """Impact record of one site (and its Reach, ``None`` for non-Python or unparsed files)."""
    from ariadne.features._impact_analysis_graph import is_test_path
    from ariadne.guard.policy import redact

    path = str(site["path"])
    risk = str(site.get("risk") or "medium")
    record: dict[str, Any] = {"id": redact(str(site.get("id") or f"{path}#{site['line']}")), "path": path,
                              "line": int(site["line"]), "risk": risk,
                              "snippet": redact(str(site.get("snippet") or "").strip())[:200]}
    if site.get("api"):
        record["api"] = site["api"]
    in_test = path.endswith(".py") and is_test_path(path)
    node = None
    if path.endswith(".py"):
        if path not in cache:
            cache[path] = _file_lines(repo / path) if _inside(repo, path) else []
        lines = cache[path]
        line, record["located"] = locate(site, lines, int(opts["relocate_window"]))
        record["line"] = line
        node = graph.enclosing(path, line)
    else:
        record["located"] = "non-python"
    result = reach(graph, node, int(opts["depth"]), int(opts["test_depth"])) if node else None
    r = result or Reach()
    score, parts = score_site(len(r.callers), len(r.entry_points), len(r.files), len(r.tests), risk,
                              in_test, opts)
    limit = int(opts["max_list"])
    record.update({
        "function": node.id if node else None,
        "function_kind": None if node is None else ("module" if node.is_module else
                                                     "method" if node.cls else "function"),
        "in_test": in_test, "score": score,
        "n_callers": len(r.callers), "n_entry_points": len(r.entry_points), "n_tests": len(r.tests),
        "n_files_reached": len(r.files),
        "max_caller_depth": max(r.callers.values(), default=0),
        "callers": _listing(r.callers, r.via, limit),
        "entry_points": _listing(r.entry_points, r.via, limit),
        "tests": _listing(r.tests, r.via, limit),
        "files_reached": sorted(r.files)[:limit],
        "score_parts": parts,
    })
    return record, result


def aggregate_files(records: list[dict[str, Any]], reaches: list[Reach | None]) -> list[dict[str, Any]]:
    """Per-file rollup: sum/max of site scores and the union of what its sites reach."""
    files: dict[str, dict[str, Any]] = {}
    for rec, r in zip(records, reaches):
        f = files.setdefault(rec["path"], {"path": rec["path"], "n_sites": 0, "score": 0.0, "max_site_score": 0.0,
                                           "_callers": set(), "_entry": set(), "_tests": set(), "_funcs": set()})
        f["n_sites"] += 1
        f["score"] += rec["score"]
        f["max_site_score"] = max(f["max_site_score"], rec["score"])
        if rec["function"]:
            f["_funcs"].add(rec["function"])
        if r:
            f["_callers"].update(r.callers)
            f["_entry"].update(r.entry_points)
            f["_tests"].update(r.tests)
    out = []
    for f in files.values():
        out.append({"path": f["path"], "n_sites": f["n_sites"], "score": round(f["score"], 2),
                    "max_site_score": f["max_site_score"], "n_functions": len(f["_funcs"]),
                    "n_callers": len(f["_callers"]), "n_entry_points": len(f["_entry"]),
                    "n_tests": len(f["_tests"])})
    return sorted(out, key=lambda x: (-x["score"], x["path"]))


def analyze(repo: Path, sites: list[dict[str, Any]], opts: dict[str, Any]) -> dict[str, Any]:
    """Build the call graph of ``repo`` and score every site; the full ``impact`` report."""
    from ariadne.features._impact_analysis_graph import build_call_graph

    graph = build_call_graph(repo, max_ambiguous=int(opts["max_ambiguous"]))
    cache: dict[str, list[str]] = {}
    pairs = [analyze_site(s, graph, repo, opts, cache) for s in sites]
    records = [p[0] for p in pairs]
    files = aggregate_files(records, [p[1] for p in pairs])
    records.sort(key=lambda r: (-r["score"], r["path"], r["line"]))
    located: dict[str, int] = {}
    for r in records:
        located[r["located"]] = located.get(r["located"], 0) + 1
    return {
        "repo": str(repo), "depth": int(opts["depth"]), "test_depth": int(opts["test_depth"]),
        "graph": graph.stats(), "n_sites": len(records),
        "summary": {
            "max_score": records[0]["score"] if records else 0.0,
            "mean_score": round(sum(r["score"] for r in records) / len(records), 2) if records else 0.0,
            "untested_sites": sum(1 for r in records if r["n_tests"] == 0 and r["function"]),
            "sites_without_function": sum(1 for r in records if not r["function"]),
            "sites_reaching_public_api": sum(1 for r in records if r["n_entry_points"]),
            "located": located,
        },
        "files": files, "sites": records,
    }


def _options(args: argparse.Namespace) -> dict[str, Any]:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    for key in ("depth", "test_depth", "max_ambiguous"):
        if getattr(args, key) is not None:
            opts[key] = getattr(args, key)
    for key in ("depth", "test_depth", "max_ambiguous", "relocate_window", "max_list"):
        if not isinstance(opts[key], int) or opts[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer, got {opts[key]!r}")
    return opts


def _inputs(args: argparse.Namespace) -> tuple[Path, list[dict[str, Any]], str]:
    if bool(args.run) == bool(args.spec):
        raise ValueError("give exactly one of --run RUN_DIR or --spec SPEC (with --repo)")
    if args.run:
        sites, recorded = load_run_sites(args.run.expanduser().resolve())
        repo = args.repo or recorded
        if repo is None:
            raise ValueError(f"{args.run} has no summary.json repo; pass --repo")
        source = f"run:{args.run}"
    else:
        if args.repo is None:
            raise ValueError("--spec needs --repo")
        repo = args.repo
        sites = spec_sites(repo.expanduser().resolve(), args.spec)
        source = f"spec:{args.spec}"
    repo = Path(repo).expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    if args.path:
        wanted = {_norm_rel(p) for item in args.path for p in item.split(",") if p.strip()}
        sites = [s for s in sites if str(s["path"]) in wanted]
    return repo, sites, source


def _norm_rel(path: str) -> str:
    """``./pkg/a.py`` -> ``pkg/a.py``; other leading dots (``.github/``) are part of the name."""
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def cmd_impact(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    if args.top is not None and args.top < 0:
        raise ValueError("--top must be >= 0")
    opts = _options(args)
    repo, sites, source = _inputs(args)
    report = {"source": source, **analyze(repo, sites, opts)}
    failing = []
    if args.fail_above is not None:  # checked on every site, before --top trims the listing
        failing = [r["id"] for r in report["sites"] if r["score"] >= args.fail_above]
        report["check"] = {"fail_above": args.fail_above, "n_over": len(failing), "over": failing[:50]}
    if args.top is not None:
        report["sites"] = report["sites"][: args.top]
        report["files"] = report["files"][: args.top]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    _emit(report)
    return 1 if failing else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("impact", help="blast radius of sites: transitive callers, public entry points, tests, scored")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, default=None, help="run directory with sites.json (repo from summary.json)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec: sites = AST ground-truth usages")
    p.add_argument("--repo", type=Path, default=None, help="repository clone (required with --spec)")
    p.add_argument("--depth", type=int, default=None, help="max caller hops counted (default 3)")
    p.add_argument("--test-depth", type=int, default=None, help="max hops to look for tests (default 6)")
    p.add_argument("--max-ambiguous", type=int, default=None,
                   help="link obj.m() with unknown receiver when <= N methods share the name (default 1)")
    p.add_argument("--path", action="append", help="only sites in these files (comma list, repeatable)")
    p.add_argument("--top", type=int, default=None, help="keep the N highest-scoring sites and files")
    p.add_argument("--fail-above", type=float, default=None, help="exit 1 if a site scores >= this")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.set_defaults(func=cmd_impact)
