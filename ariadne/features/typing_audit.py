"""Type-annotation coverage audit, aimed at the functions a migration touches.

Usage::

    python -m ariadne typing-audit --repo path/to/repo
    python -m ariadne typing-audit --run runs/<run>                  # repo + spec from the run, sites first
    python -m ariadne typing-audit --repo R --spec S --fail-under 60 --out typing.json

Every function and method is measured: parameters (``self``/``cls`` of methods excluded, ``*args`` and
``**kwargs`` included) and the return (not required for ``__init__``). The report has

* ``summary`` -- overall, parameter and return coverage percentages and the share of fully typed functions;
* ``modules`` -- the same per file, least covered first;
* ``functions`` -- incompletely typed functions; with ``--run`` the ones containing a site come first
  (``priority``), since those are the ones whose behaviour changes and a type checker can guard them;
* ``source_types`` -- with a spec, every annotation (parameters, returns, variables, string annotations
  included) that names a ``source_api`` type such as ``requests.Response``, with the target type the spec
  maps it to (``null`` when it has none).

Exit codes: 0 ok, 1 overall coverage below ``--fail-under PCT``, 2 bad input. Read-only; ``--out`` is the
only write. Config (``features.typing-audit``): ``exclude_dirs``, ``include_tests`` (default false),
``max_items`` (default 300).
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "typing-audit",
    "summary": "type-annotation coverage per module/function (params, returns); site functions lacking hints "
               "first; source_api types in annotations with their target types; --fail-under PCT",
    "commands": ["typing-audit"],
}

DEFAULTS: dict[str, Any] = {"exclude_dirs": [], "include_tests": False, "max_items": 300}


def _is_static(node: ast.AST) -> bool:
    return any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in getattr(node, "decorator_list", []))


def measure_function(node: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool) -> dict[str, Any]:
    """Parameter and return annotation counts of one function."""
    a = node.args
    params = [*a.posonlyargs, *a.args]
    if is_method and params and not _is_static(node):
        params = params[1:]
    params += [*a.kwonlyargs, *(p for p in (a.vararg, a.kwarg) if p is not None)]
    missing = [p.arg for p in params if p.annotation is None]
    needs_return = node.name != "__init__"
    has_return = node.returns is not None
    return {
        "params": len(params),
        "params_annotated": len(params) - len(missing),
        "missing_params": missing,
        "needs_return": needs_return,
        "return_annotated": has_return,
        "missing_return": needs_return and not has_return,
    }


def _slots(m: dict[str, Any]) -> tuple[int, int]:
    """(annotated, total) annotation slots of a measured function."""
    total = m["params"] + int(m["needs_return"])
    done = m["params_annotated"] + int(m["needs_return"] and m["return_annotated"])
    return done, total


def pct(done: int, total: int) -> float:
    return round(100.0 * done / total, 1) if total else 100.0


def _annotation_names(ann: ast.expr) -> list[tuple[ast.expr, int]]:
    """Name/Attribute chains of an annotation (string annotations parsed), with their line."""
    out: list[tuple[ast.expr, int]] = []
    for node in ast.walk(ann):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                inner = ast.parse(node.value.strip(), mode="eval")
            except SyntaxError:
                continue
            out.extend((n, node.lineno) for n, _ in _annotation_names(inner.body))
        elif isinstance(node, (ast.Name, ast.Attribute)):
            out.append((node, getattr(node, "lineno", 0)))
    return out


def _annotations(tree: ast.Module) -> list[tuple[str, str, ast.expr]]:
    """(owner, position, annotation) for every annotation in the module."""
    from ariadne.features._typing_audit_common import iter_functions

    out: list[tuple[str, str, ast.expr]] = []
    for qual, node, _ in iter_functions(tree):
        a = node.args
        for p in [*a.posonlyargs, *a.args, *a.kwonlyargs, *(x for x in (a.vararg, a.kwarg) if x is not None)]:
            if p.annotation is not None:
                out.append((qual, f"param:{p.arg}", p.annotation))
        if node.returns is not None:
            out.append((qual, "return", node.returns))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            target = ast.unparse(node.target)
            out.append(("<variable>", f"variable:{target}", node.annotation))
    return out


def source_types(tree: ast.Module, rel: str, lines: list[str], entries: list[str],
                 targets: dict[str, str | None]) -> list[dict[str, Any]]:
    """Annotations in one file that name a ``source_api`` entry."""
    from ariadne.features._typing_audit_common import (bindings, matched_entry, redact_text, resolve_chain,
                                                        source_line)

    bind = bindings(tree, entries)
    if not bind:
        return []
    found: list[dict[str, Any]] = []
    for owner, position, ann in _annotations(tree):
        seen: set[str] = set()
        for chain, line in _annotation_names(ann):
            entry = matched_entry(resolve_chain(chain, bind), entries)
            if entry is None or entry in seen:
                continue
            seen.add(entry)
            found.append({"path": rel, "line": line, "owner": owner, "position": position, "source": entry,
                          "target": targets.get(entry), "annotation": redact_text(ast.unparse(ann)),
                          "text": redact_text(source_line(lines, line))})
    return found


def audit_file(pf: Any, site_set: set[int], entries: list[str], targets: dict[str, str | None]
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(function records, source-type annotations) of one parsed file."""
    from ariadne.features._typing_audit_common import innermost_with_site, iter_functions

    with_sites = innermost_with_site(pf.tree, site_set) if site_set else {}
    records = []
    for qual, node, is_method in iter_functions(pf.tree):
        m = measure_function(node, is_method)
        done, total = _slots(m)
        records.append({"path": pf.rel, "function": qual, "line": node.lineno, **m,
                        "coverage_pct": pct(done, total), "slots": [done, total],
                        "site_lines": with_sites.get(qual, [])})
    types = source_types(pf.tree, pf.rel, pf.text.splitlines(), entries, targets) if entries else []
    return records, types


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    p_done = sum(r["params_annotated"] for r in records)
    p_total = sum(r["params"] for r in records)
    r_total = sum(r["needs_return"] for r in records)
    r_done = sum(r["needs_return"] and r["return_annotated"] for r in records)
    done, total = p_done + r_done, p_total + r_total
    return {
        "functions": len(records),
        "fully_typed": sum(r["slots"][0] == r["slots"][1] for r in records),
        "fully_typed_pct": pct(sum(r["slots"][0] == r["slots"][1] for r in records), len(records)),
        "coverage_pct": pct(done, total),
        "params_pct": pct(p_done, p_total),
        "returns_pct": pct(r_done, r_total),
        "annotated_slots": done,
        "total_slots": total,
    }


def _public(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k != "slots"}


def build_report(ctx: Any, opts: dict[str, Any], fail_under: float | None) -> dict[str, Any]:
    from ariadne.features._typing_audit_common import parse_repo, site_lines, target_map

    files, errors = parse_repo(ctx.repo, list(opts["exclude_dirs"]))
    if not opts["include_tests"]:
        files = [f for f in files if not f.is_test]
    sites_by_path = site_lines(ctx.sites)
    targets = target_map(ctx.spec) if ctx.spec is not None else {}
    records: list[dict[str, Any]] = []
    types: list[dict[str, Any]] = []
    for pf in files:
        recs, tys = audit_file(pf, sites_by_path.get(pf.rel, set()), ctx.entries, targets)
        records.extend(recs)
        types.extend(tys)
    by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_mod[r["path"]].append(r)
    modules = sorted(({"path": p, **_summary(rs)} for p, rs in by_mod.items()),
                     key=lambda m: (m["coverage_pct"], m["path"]))
    incomplete = [r for r in records if r["slots"][0] < r["slots"][1]]
    incomplete.sort(key=lambda r: (not r["site_lines"], r["slots"][0] - r["slots"][1], r["path"], r["line"]))
    priority = [r for r in incomplete if r["site_lines"]]
    summary = _summary(records)
    limit = int(opts["max_items"])
    site_funcs = [r for r in records if r["site_lines"]]
    return {
        "repo": str(ctx.repo),
        "spec": getattr(ctx.spec, "id", None),
        "run": str(ctx.run_dir) if ctx.run_dir else None,
        "files_scanned": len(files),
        "parse_errors": errors,
        "summary": summary,
        "site_functions": {**_summary(site_funcs), "lacking_hints": len(priority)} if ctx.sites is not None else None,
        "fail_under": fail_under,
        "ok": fail_under is None or summary["coverage_pct"] >= fail_under,
        "priority": [_public(r) for r in priority[:limit]],
        "functions": [_public(r) for r in incomplete[:limit]],
        "modules": modules[:limit],
        "source_types": types[:limit],
        "source_types_by_symbol": {s: {"count": sum(t["source"] == s for t in types), "target": targets.get(s)}
                                   for s in sorted({t["source"] for t in types})},
        "truncated": any(len(x) > limit for x in (incomplete, modules, types)),
    }


def _percent(value: str) -> float:
    try:
        v = float(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from e
    if not 0 <= v <= 100:
        raise argparse.ArgumentTypeError("must be between 0 and 100")
    return v


def cmd_typing_audit(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._typing_audit_common import load_context

    opts = feature_config(_config(args), "typing-audit", DEFAULTS)
    if args.include_tests:
        opts["include_tests"] = True
    if args.exclude_dir:
        opts["exclude_dirs"] = [*opts["exclude_dirs"], *args.exclude_dir]
    if args.max_items is not None:
        if args.max_items < 1:
            raise ValueError("--max-items must be >= 1")
        opts["max_items"] = args.max_items
    ctx = load_context(args.repo, args.spec, args.run)
    report = build_report(ctx, opts, args.fail_under)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    _emit(report)
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("typing-audit", help="type-annotation coverage (params, returns) per module/function; "
                                            "site functions lacking hints first; source_api types in annotations")
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="repo to scan (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None,
                   help="MigrationSpec JSON: report annotations naming its source_api (default: the spec in --run)")
    p.add_argument("--run", type=Path, default=None, help="run dir whose sites put their functions first")
    p.add_argument("--fail-under", type=_percent, default=None, metavar="PCT",
                   help="exit 1 when overall annotation coverage is below PCT (0-100 %%)")
    p.add_argument("--include-tests", action="store_true", help="also measure test files")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--max-items", type=int, default=None, help="cap each listed section (default 300)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.set_defaults(func=cmd_typing_audit)
