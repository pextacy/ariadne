"""Import layering contracts (``ariadne layers``): forbidden imports and layer order, with file:line.

Usage::

    python -m ariadne layers --repo workspace/targets/simple-salesforce           # check (JSON)
    python -m ariadne layers --repo REPO --format text
    python -m ariadne layers --repo REPO --contract layers.json --format md --out layers.md
    python -m ariadne layers --repo REPO --init > layers.json                      # starter contract
    python -m ariadne layers --repo REPO --set 'features.layers.layers=["app.cli","app.core"]'

A contract lives under ``features.layers`` in config/ariadne.json, or in a JSON file given with
``--contract`` (either the bare ``{"layers": ..., "rules": ...}`` object or a full config)::

    {
      "layers": ["pkg.cli", ["pkg.api", "pkg.web"], "pkg.core"],      # highest first
      "rules": [
        {"name": "core-is-pure", "from": "pkg.core", "forbid": ["requests", "pkg.web"],
         "allow": ["pkg.core.http"], "exclude": [":tests"], "reason": "core has no I/O"}
      ]
    }

Patterns are globs over dotted module names; a pattern also covers its submodules (``pkg.core``
matches ``pkg.core.x``). ``:tests`` stands for every test module (tests/, test_*.py, conftest.py).

* **layers** is ordered from the highest layer to the lowest; an entry may be a list of sibling
  patterns that share a level. A module belongs to the layer of its most specific matching pattern.
  A module in a lower layer that imports a module in a higher one is a ``layer`` violation.
  Siblings in one entry may import each other. Modules outside every layer are not checked.
* **rules**: every import made by a module matching ``from`` (and not ``exclude``) whose target
  matches a ``forbid`` pattern (and no ``allow`` pattern) is a ``rule`` violation. Targets are internal
  modules or external imports (``requests``, ``requests.adapters``), so rules also fence libraries.

When no contract is configured the defaults apply: runtime code must not import test modules,
and nothing may import a ``__main__`` module. Imports under ``if TYPE_CHECKING:`` count unless
``--ignore-type-checking`` (config ``ignore_type_checking``); function-local imports count unless
``--ignore-lazy``.

``--init`` prints a starter contract inferred from the current graph: non-test modules grouped by
package (``--init-depth`` dotted parts, default 2), the group graph condensed (groups in a cycle
share a layer) and levelled by longest path, so the current code satisfies it. Edit and commit it.

Formats: ``json`` (default), ``text``, ``md``. Exit codes: 0 no violations, 1 violations
(``--no-fail`` keeps 0), 2 bad input or contract.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "layers",
    "summary": "enforce import layering contracts (ordered layers + from/forbid rules on module globs, "
               "internal or external targets) with file:line violations; default rules; --init infers a contract",
    "commands": ["layers"],
}

FORMATS = ("json", "text", "md")
TESTS = ":tests"
DEFAULT_RULES: list[dict[str, Any]] = [
    {"name": "no-tests-in-runtime", "from": "*", "exclude": [TESTS], "forbid": [TESTS],
     "reason": "runtime code must not depend on test modules"},
    {"name": "no-main-imports", "from": "*", "forbid": ["__main__", "*.__main__"],
     "reason": "__main__ modules are entry points, not libraries"},
]
DEFAULTS: dict[str, Any] = {
    "layers": [],
    "rules": None,              # None -> DEFAULT_RULES; [] -> no rules
    "ignore_type_checking": False,
    "ignore_lazy": False,
    "max_violations": 1000,
}


def _as_list(value: Any, what: str) -> list[str]:
    if isinstance(value, str) and value.strip():
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value):
        return list(value)
    raise ValueError(f"{what} must be a glob or a list of globs, got {value!r}")


def normalize_contract(raw: dict[str, Any]) -> dict[str, Any]:
    """Validated ``{"layers": [[glob, ...], ...], "rules": [...]}``; raises ValueError on a bad contract."""
    layers_raw = raw.get("layers") or []
    if not isinstance(layers_raw, list):
        raise ValueError("layers must be a list (highest layer first)")
    layers = [_as_list(entry, f"layers[{i}]") for i, entry in enumerate(layers_raw)]
    rules_raw = DEFAULT_RULES if raw.get("rules") is None else raw["rules"]
    if not isinstance(rules_raw, list):
        raise ValueError("rules must be a list of {from, forbid} objects")
    rules = []
    for i, r in enumerate(rules_raw):
        if not isinstance(r, dict) or "from" not in r or "forbid" not in r:
            raise ValueError(f"rules[{i}] needs 'from' and 'forbid'")
        unknown = set(r) - {"name", "from", "forbid", "allow", "exclude", "reason"}
        if unknown:
            raise ValueError(f"rules[{i}] has unknown key(s) {sorted(unknown)}")
        rules.append({"name": str(r.get("name") or f"rule-{i + 1}"),
                      "from": _as_list(r["from"], f"rules[{i}].from"),
                      "forbid": _as_list(r["forbid"], f"rules[{i}].forbid"),
                      "allow": _as_list(r["allow"], f"rules[{i}].allow") if r.get("allow") else [],
                      "exclude": _as_list(r["exclude"], f"rules[{i}].exclude") if r.get("exclude") else [],
                      "reason": str(r.get("reason") or "")})
    return {"layers": layers, "rules": rules}


def load_contract(path: Path | None, opts: dict[str, Any]) -> dict[str, Any]:
    if path is None:
        return normalize_contract({"layers": opts.get("layers"), "rules": opts.get("rules")})
    try:
        raw = json.loads(path.expanduser().read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"contract {path} is not valid JSON: {e}") from e
    if isinstance(raw, dict) and "features" in raw:
        features = raw["features"] or {}
        raw = (features.get("layers") or {}) if isinstance(features, dict) else None
    if not isinstance(raw, dict):
        raise ValueError(f"contract {path} must be a JSON object (or a config with a features.layers object)")
    return normalize_contract(raw)


def matches(name: str, pattern: str, is_test: bool = False) -> bool:
    """Glob over dotted names; a pattern also covers submodules; ``:tests`` = test modules."""
    if pattern == TESTS:
        return is_test
    return fnmatch.fnmatchcase(name, pattern) or fnmatch.fnmatchcase(name, pattern + ".*")


def _specificity(pattern: str) -> tuple[int, int]:
    return (pattern.count("."), len(pattern.replace("*", "").replace("?", "")))


def layer_of(name: str, layers: list[list[str]]) -> tuple[int, str] | None:
    """(layer index, matching pattern) by the most specific pattern; None when unlayered."""
    best: tuple[tuple[int, int], int, str] | None = None
    for idx, entry in enumerate(layers):
        for pat in entry:
            if pat != TESTS and matches(name, pat):
                key = _specificity(pat)
                if best is None or key > best[0]:
                    best = (key, idx, pat)
    return None if best is None else (best[1], best[2])


def _imports(modules: list[Any], opts: dict[str, Any]) -> list[dict[str, Any]]:
    """One record per import statement target: internal dst (or None) and the raw target."""
    from ariadne.features.import_graph import _resolve

    internal = {m.name: m for m in modules}
    out = []
    for m in modules:
        for ref in m.imports:
            if (opts["ignore_type_checking"] and ref.type_only) or (opts["ignore_lazy"] and ref.lazy):
                continue
            dst = _resolve(ref.target, internal)
            if dst == m.name:
                continue
            out.append({"src": m.name, "src_test": m.is_test, "path": m.path, "line": ref.line,
                        "target": ref.target, "dst": dst, "dst_test": bool(dst and internal[dst].is_test),
                        "type_only": ref.type_only, "lazy": ref.lazy})
    return out


def _target_names(imp: dict[str, Any]) -> list[str]:
    return [imp["dst"]] if imp["dst"] else [imp["target"]]


def check(modules: list[Any], contract: dict[str, Any], opts: dict[str, Any]) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    layers = contract["layers"]
    for imp in _imports(modules, opts):
        base = {k: imp[k] for k in ("src", "path", "line", "target", "dst", "type_only", "lazy")}
        if layers and imp["dst"]:
            a, b = layer_of(imp["src"], layers), layer_of(imp["dst"], layers)
            if a and b and a[0] > b[0]:
                key = ("layer", imp["path"], imp["line"], imp["dst"])
                if key not in seen:
                    seen.add(key)
                    violations.append({**base, "kind": "layer", "contract": f"layer {a[0]} -> {b[0]}",
                                       "message": f"lower layer {a[1]!r} (#{a[0]}) imports higher layer "
                                                  f"{b[1]!r} (#{b[0]})"})
        for rule in contract["rules"]:
            if not any(matches(imp["src"], p, imp["src_test"]) for p in rule["from"]):
                continue
            if any(matches(imp["src"], p, imp["src_test"]) for p in rule["exclude"]):
                continue
            names = _target_names(imp)
            hit = next((p for p in rule["forbid"] for n in names if matches(n, p, imp["dst_test"])), None)
            if hit is None or any(matches(n, p, imp["dst_test"]) for p in rule["allow"] for n in names):
                continue
            key = ("rule", rule["name"], imp["path"], imp["line"], names[0])
            if key in seen:
                continue
            seen.add(key)
            violations.append({**base, "kind": "rule", "contract": rule["name"],
                               "message": f"{imp['src']} imports {names[0]} (forbidden by {hit!r})"
                                          + (f": {rule['reason']}" if rule["reason"] else "")})
    violations.sort(key=lambda v: (v["path"], v["line"], v["kind"], v["contract"], v["target"]))
    return violations


def layer_assignment(modules: list[Any], layers: list[list[str]]) -> dict[str, Any]:
    per_layer: dict[int, list[str]] = defaultdict(list)
    unlayered = []
    for m in modules:
        hit = layer_of(m.name, layers)
        if hit is None:
            unlayered.append(m.name)
        else:
            per_layer[hit[0]].append(m.name)
    return {"layers": [{"index": i, "patterns": entry, "n_modules": len(per_layer.get(i, [])),
                        "modules": sorted(per_layer.get(i, []))} for i, entry in enumerate(layers)],
            "n_unlayered": len(unlayered) if layers else None}


def _group(name: str, depth: int) -> str:
    return ".".join(name.split(".")[:depth])


def infer_contract(modules: list[Any], depth: int) -> dict[str, Any]:
    """Starter contract the current graph satisfies: package groups levelled by longest path."""
    from ariadne.features.import_graph import ImportGraph, build_graph, find_cycles

    runtime = [m for m in modules if not m.is_test and not m.error]
    g = build_graph(runtime, [])
    groups = sorted({_group(n, depth) for n in g.modules})
    gedges: set[tuple[str, str]] = set()
    for s, d in g.edges:
        gs, gd = _group(s, depth), _group(d, depth)
        if gs != gd:
            gedges.add((gs, gd))
    # condense group cycles
    shim = ImportGraph({gname: None for gname in groups}, {e: None for e in sorted(gedges)}, {}, [], {})  # type: ignore[arg-type]
    comp_of = {gname: gname for gname in groups}
    for comp in find_cycles(shim):
        for gname in comp:
            comp_of[gname] = comp[0]
    comps = sorted(set(comp_of.values()))
    members: dict[str, list[str]] = defaultdict(list)
    for gname in groups:
        members[comp_of[gname]].append(gname)
    succ: dict[str, set[str]] = defaultdict(set)
    for a, b in gedges:
        ca, cb = comp_of[a], comp_of[b]
        if ca != cb:
            succ[ca].add(cb)
    level: dict[str, int] = {}

    def depth_of(c: str) -> int:  # longest path to a sink; the condensation is a DAG
        if c not in level:
            stack = [(c, iter(sorted(succ[c])))]
            level[c] = -1
            while stack:
                node, it = stack[-1]
                nxt = next(it, None)
                if nxt is None:
                    stack.pop()
                    level[node] = 1 + max((level[s] for s in succ[node]), default=-1)
                elif nxt not in level:
                    level[nxt] = -1
                    stack.append((nxt, iter(sorted(succ[nxt]))))
        return level[c]

    for c in comps:
        depth_of(c)
    by_level: dict[int, list[str]] = defaultdict(list)
    for c in comps:
        by_level[level[c]].extend(members[c])
    ordered = [sorted(by_level[lv]) for lv in sorted(by_level, reverse=True)]
    layers: list[Any] = [entry[0] if len(entry) == 1 else entry for entry in ordered]
    return {"features": {"layers": {"layers": layers, "rules": DEFAULT_RULES}},
            "_comment": f"inferred from {len(g.modules)} runtime module(s), {len(groups)} group(s) at depth {depth}; "
                        "highest layer first; review before committing"}


def build(repo: Path, cfg: dict[str, Any], contract: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._import_graph_scan import exclude_dirs, scan_repo
    from ariadne.guard.policy import redact

    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"repository path is not a directory: {repo}")
    modules = scan_repo(repo, exclude_dirs(cfg), frozenset())
    violations = check(modules, contract, opts)
    limit = int(opts["max_violations"])
    return {
        "repo": str(repo), "contract": contract,
        "options": {k: opts[k] for k in ("ignore_type_checking", "ignore_lazy")},
        "summary": {"n_modules": len(modules), "n_violations": len(violations),
                    "by_kind": dict(sorted(Counter(v["kind"] for v in violations).items())),
                    "by_contract": dict(Counter(v["contract"] for v in violations).most_common()),
                    "n_files": len({v["path"] for v in violations}),
                    "ok": not violations, "truncated": len(violations) > limit},
        "assignment": layer_assignment(modules, contract["layers"]),
        "violations": violations[:limit],
        "parse_errors": [{"path": m.path, "error": redact(m.error)} for m in modules if m.error],
    }


def _md(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").replace("`", "'")


def render_text(doc: dict[str, Any]) -> str:
    s = doc["summary"]
    out = [f"layer contracts in {doc['repo']}: {'OK' if s['ok'] else 'FAIL'}",
           f"modules {s['n_modules']}, layers {len(doc['contract']['layers'])}, rules {len(doc['contract']['rules'])}, "
           f"violations {s['n_violations']}", ""]
    for v in doc["violations"]:
        out.append(f"{v['path']}:{v['line']}: [{v['kind']}:{v['contract']}] {v['message']}")
    for e in doc["parse_errors"]:
        out.append(f"unparsable {e['path']}: {e['error']}")
    return "\n".join(out).rstrip() + "\n"


def render_md(doc: dict[str, Any]) -> str:
    s = doc["summary"]
    out = ["# Layer contracts", "",
           f"- Result: **{'PASS' if s['ok'] else 'FAIL'}** ({s['n_violations']} violation(s) in {s['n_files']} file(s))",
           f"- Modules: {s['n_modules']}; layers: {len(doc['contract']['layers'])}; rules: {len(doc['contract']['rules'])}", ""]
    if doc["contract"]["layers"]:
        out += ["| Layer | Patterns | Modules |", "|--:|---|--:|"]
        out += [f"| {lay['index']} | {', '.join('`' + _md(p) + '`' for p in lay['patterns'])} | {lay['n_modules']} |"
                for lay in doc["assignment"]["layers"]]
        out.append("")
    if doc["violations"]:
        out += ["| Location | Kind | Contract | Import | Why |", "|---|---|---|---|---|"]
        out += [f"| `{_md(v['path'])}:{v['line']}` | {v['kind']} | `{_md(v['contract'])}` | `{_md(v['target'])}` | "
                f"{_md(v['message'])} |" for v in doc["violations"]]
        out.append("")
    for e in doc["parse_errors"]:
        out.append(f"- unparsable `{_md(e['path'])}`: {_md(e['error'])}")
    return "\n".join(out).rstrip() + "\n"


def cmd_layers(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._unsafe_calls_common import emit_output

    cfg = _config(args)
    opts = feature_config(cfg, FEATURE["name"], DEFAULTS)
    if args.ignore_type_checking:
        opts["ignore_type_checking"] = True
    if args.ignore_lazy:
        opts["ignore_lazy"] = True
    if int(opts["max_violations"]) < 1:
        raise ValueError("max_violations must be >= 1")
    if args.init:
        from ariadne.features._import_graph_scan import exclude_dirs, scan_repo

        if args.init_depth < 1:
            raise ValueError("--init-depth must be >= 1")
        repo = args.repo.expanduser().resolve()
        if not repo.is_dir():
            raise NotADirectoryError(f"repository path is not a directory: {repo}")
        starter = infer_contract(scan_repo(repo, exclude_dirs(cfg), frozenset()), args.init_depth)
        args.format = "json"
        emit_output(args, json.dumps(starter, indent=2) + "\n",
                    {"init": True, "n_layers": len(starter["features"]["layers"]["layers"])})
        return 0
    contract = load_contract(args.contract, opts)
    doc = build(args.repo, cfg, contract, opts)
    rendered = (render_text(doc) if args.format == "text" else render_md(doc) if args.format == "md"
                else json.dumps(doc, indent=2, default=str) + "\n")
    emit_output(args, rendered, {"repo": doc["repo"], **{k: doc["summary"][k] for k in ("n_violations", "ok")}})
    if not doc["summary"]["ok"] and not args.no_fail:
        print(f"ariadne layers: {doc['summary']['n_violations']} violation(s)", file=sys.stderr)
        return 1
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("layers", help=FEATURE["summary"], description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True, help="repository root (read-only)")
    p.add_argument("--contract", type=Path, default=None,
                   help="JSON contract file (default: features.layers in the config, else built-in defaults)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; stdout then gets a JSON summary")
    p.add_argument("--ignore-type-checking", action="store_true", help="skip imports under `if TYPE_CHECKING:`")
    p.add_argument("--ignore-lazy", action="store_true", help="skip function-local imports")
    p.add_argument("--init", action="store_true", help="print a starter contract inferred from the current graph")
    p.add_argument("--init-depth", type=int, default=2, help="--init: dotted parts per group (default 2)")
    p.add_argument("--no-fail", action="store_true", help="exit 0 even when violations are found")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_layers)
