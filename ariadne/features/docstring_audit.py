"""Docstring coverage per module, class and function, with param-doc mismatches and a coverage gate.

Usage::

    ariadne docstrings --repo workspace/targets/simple-salesforce              # JSON on stdout
    ariadne docstrings --repo REPO --format md --out /tmp/docstrings.md       # markdown report
    ariadne docstrings --repo REPO --format text --min 80                     # exit 1 below 80%% coverage
    ariadne docstrings --run runs/offline-migrate-final                       # repo from the run; site functions first
    ariadne docstrings pkg/api.py pkg/util --private --include 'pkg/*'        # explicit paths, private items too

Every module, class and function/method (functions nested inside functions are skipped unless
``include_nested``) is classified as *public*, *private* (a leading underscore on it or on an enclosing
class) or *magic* (``__dunder__``). Coverage counts public items by default; ``--private`` adds private
ones and ``--magic`` adds dunders. ``__init__`` counts as documented when its class has a docstring
(config ``init_in_class``); ``@overload`` stubs and property setters/deleters are not counted.

**Missing docstrings** are ranked: functions that contain a migration site of ``--run`` first (they
are about to change), then public before private, then by size (lines).

**Param-doc mismatches** compare the parameters a docstring documents with the signature. Google
(``Args:`` / ``Arguments:`` / ``Parameters:`` / ``Keyword Args:``), NumPy (``Parameters`` + dashes) and
Sphinx (``:param [type] name:``) styles are recognised. ``stale`` = documented but not in the signature;
``undocumented`` = in the signature but missing from a docstring that documents parameters at all.
``self``/``cls`` are ignored; ``*args``/``**kwargs`` match with or without stars.

Exit codes: 0 ok, 1 coverage below ``--min`` (or ``min_coverage``), 2 bad input. Read-only; ``--out``
is the only write. Config (``features.docstrings``, all optional): ``min_coverage`` (0),
``include_nested`` (false), ``init_in_class`` (true), ``max_items`` (200), ``include``/``exclude``
(globs), ``exclude_dirs``.
"""
from __future__ import annotations

import argparse
import ast
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._docstring_audit_files import (Source, add_scan_args, clean, decorator_names, docstring_node,
                                                     emit, md_cell, scan_from_args, to_json)

FEATURE = {
    "name": "docstrings",
    "summary": "docstring coverage per module/class/function (public vs private), ranked missing docstrings, "
               "param-doc mismatches (Google/NumPy/Sphinx) and a coverage gate",
    "commands": ["docstrings"],
}

DEFAULTS: dict[str, Any] = {"min_coverage": 0.0, "include_nested": False, "init_in_class": True, "max_items": 200,
                            "include": [], "exclude": [], "exclude_dirs": []}
FORMATS = ("json", "md", "text")
_GOOGLE_HDR = re.compile(r"^(Args|Arguments|Parameters|Params|Keyword Args|Keyword Arguments|Other Parameters)\s*:\s*$")
_GOOGLE_ITEM = re.compile(r"^(\*{0,2}[A-Za-z_]\w*)\s*(\([^)]*\))?\s*:")
_NUMPY_HDR = {"parameters", "other parameters", "keyword arguments", "keyword args"}
_NUMPY_ITEM = re.compile(r"^(\*{0,2}[A-Za-z_]\w*(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)\s*(?::.*)?$")
_SPHINX = re.compile(r":(?:param|parameter|arg|argument|key|keyword)\s+(?:[^:]*\s)?(\*{0,2}[A-Za-z_]\w*)\s*:")


@dataclass
class Item:
    path: str
    qualname: str
    kind: str                 # module | class | function | method
    line: int
    end_line: int
    visibility: str           # public | private | magic
    documented: bool
    counted: bool = True
    sites: int = 0
    mismatch: dict[str, Any] | None = field(default=None)

    @property
    def size(self) -> int:
        return self.end_line - self.line + 1


def documented_params(doc: str) -> tuple[str | None, list[str]]:
    """(style, parameter names) documented by ``doc``; style None when it documents no parameters."""
    names: list[str] = [m.group(1) for m in _SPHINX.finditer(doc)]
    if names:
        return "sphinx", names
    lines = doc.expandtabs().splitlines()
    for i, line in enumerate(lines):           # NumPy: "Parameters" underlined with dashes
        if line.strip().lower() in _NUMPY_HDR and i + 1 < len(lines) and re.fullmatch(r"\s*-{3,}\s*", lines[i + 1]):
            base = len(line) - len(line.lstrip())
            rest = lines[i + 2:]
            for j, nxt in enumerate(rest):
                if not nxt.strip():
                    continue
                ind = len(nxt) - len(nxt.lstrip())
                if ind < base:
                    break
                if ind == base:
                    if j + 1 < len(rest) and re.fullmatch(r"\s*-{3,}\s*", rest[j + 1]):
                        break                  # the next section ("Returns" + dashes) starts here
                    m = _NUMPY_ITEM.match(nxt.strip())
                    if not m:
                        break
                    names += [n.strip() for n in m.group(1).split(",")]
    if names:
        return "numpy", names
    for i, line in enumerate(lines):           # Google: "Args:" followed by an indented block
        if not _GOOGLE_HDR.match(line.strip()):
            continue
        base = len(line) - len(line.lstrip())
        item_ind: int | None = None
        for nxt in lines[i + 1:]:
            if not nxt.strip():
                continue
            ind = len(nxt) - len(nxt.lstrip())
            if ind <= base:
                break
            if item_ind is None:
                item_ind = ind
            if ind == item_ind:
                m = _GOOGLE_ITEM.match(nxt.strip())
                if m:
                    names.append(m.group(1))
    if names:
        return "google", names
    return None, []


def signature_params(node: ast.FunctionDef | ast.AsyncFunctionDef, is_method: bool) -> list[str]:
    a = node.args
    names = [x.arg for x in [*a.posonlyargs, *a.args]]
    if is_method and names and "staticmethod" not in decorator_names(node):
        names = names[1:]
    names += [x.arg for x in a.kwonlyargs]
    if a.vararg:
        names.append(a.vararg.arg)
    if a.kwarg:
        names.append(a.kwarg.arg)
    return names


def param_mismatch(doc: str, params: list[str]) -> dict[str, Any] | None:
    style, documented = documented_params(doc)
    if style is None:
        return None
    doc_norm = [d.lstrip("*") for d in documented]
    stale = [d for d, n in zip(documented, doc_norm) if n not in params]
    undocumented = [p for p in params if p not in doc_norm]
    if not stale and not undocumented:
        return None
    return {"style": style, "stale": stale, "undocumented": undocumented}


def _visibility(name: str, parent_private: bool) -> str:
    if name.startswith("__") and name.endswith("__") and len(name) > 4:
        return "private" if parent_private else "magic"
    return "private" if parent_private or name.startswith("_") else "public"


def _skip_function(node: ast.AST) -> bool:
    decos = decorator_names(node)
    return any(d in ("overload", "typing.overload") or d.endswith((".setter", ".deleter")) for d in decos)


def _module_name(rel: str) -> str:
    mod = rel[:-3] if rel.endswith(".py") else rel
    mod = mod.replace("/", ".")
    return mod[: -len(".__init__")] if mod.endswith(".__init__") else mod


def scan_file(src: Source, opts: dict[str, Any], site_lines: set[int] | None = None) -> list[Item]:
    """Every documentable item of one file."""
    site_lines = site_lines or set()
    path = clean(src.rel)
    mod_private = any(p.startswith("_") and p != "__init__" for p in _module_name(src.rel).split("."))
    items = [Item(path, _module_name(src.rel), "module", 1, max(len(src.lines), 1),
                  "private" if mod_private else "public", docstring_node(src.tree) is not None)]

    def visit(body: list[ast.stmt], prefix: str, parent_private: bool, cls: ast.ClassDef | None) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                vis = _visibility(node.name, parent_private)
                qual = f"{prefix}{node.name}"
                items.append(Item(path, qual, "class", node.lineno, node.end_lineno or node.lineno, vis,
                                  docstring_node(node) is not None))
                visit(node.body, qual + ".", vis == "private", node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}{node.name}"
                vis = _visibility(node.name, parent_private)
                doc = docstring_node(node)
                documented = doc is not None
                if node.name == "__init__" and cls is not None and not documented and opts["init_in_class"]:
                    documented = docstring_node(cls) is not None
                end = node.end_lineno or node.lineno
                it = Item(path, qual, "method" if cls is not None else "function", node.lineno, end, vis, documented,
                          counted=not _skip_function(node),
                          sites=sum(node.lineno <= ln <= end for ln in site_lines))
                if doc is not None:
                    it.mismatch = param_mismatch(doc.value, signature_params(node, cls is not None))
                items.append(it)
                if opts["include_nested"]:
                    visit(node.body, qual + ".<locals>.", True, None)
            elif isinstance(node, (ast.If, ast.Try, ast.With)) and cls is None:
                for sub in ("body", "orelse", "finalbody", "handlers"):
                    block = getattr(node, sub, None) or []
                    stmts = [s for h in block for s in h.body] if sub == "handlers" else block
                    visit(stmts, prefix, parent_private, cls)

    visit(src.tree.body, "", mod_private, None)
    return items


def _counts(items: list[Item], visibilities: set[str]) -> dict[str, Any]:
    pool = [i for i in items if i.counted and i.visibility in visibilities]
    doc = sum(i.documented for i in pool)
    return {"total": len(pool), "documented": doc, "missing": len(pool) - doc,
            "coverage": round(100.0 * doc / len(pool), 2) if pool else 100.0}


def audit(scan: Any, opts: dict[str, Any], sites: dict[str, set[int]] | None = None) -> dict[str, Any]:
    """Coverage report for the scanned files; ``sites`` maps repo-relative paths to site lines."""
    vis = {"public"} | ({"private"} if opts.get("private") else set()) | ({"magic"} if opts.get("magic") else set())
    items: list[Item] = []
    for src in scan.files:
        items.extend(scan_file(src, opts, (sites or {}).get(src.rel)))
    by_module: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_module[it.path].append(it)
    modules = [{"path": p, **_counts(its, vis)} for p, its in sorted(by_module.items())]
    by_kind = {k: _counts([i for i in items if i.kind == k], vis) for k in ("module", "class", "function", "method")}
    by_vis = {v: _counts([i for i in items if i.visibility == v], {v}) for v in ("public", "private", "magic")}
    missing = [i for i in items if i.counted and not i.documented and i.visibility in vis]
    missing.sort(key=lambda i: (-i.sites, i.visibility != "public", -i.size, i.path, i.line))
    mismatches = [i for i in items if i.mismatch]
    total = _counts(items, vis)
    limit = int(opts["max_items"])
    min_cov = float(opts["min_coverage"])

    def row(i: Item) -> dict[str, Any]:
        d = asdict(i)
        d.pop("counted")
        d["size"] = i.size
        return d

    return {
        "root": clean(str(scan.root)),
        "files_scanned": len(scan.files),
        "parse_errors": scan.errors,
        "counted": sorted(vis),
        "totals": total,
        "by_kind": by_kind,
        "by_visibility": by_vis,
        "min_coverage": min_cov,
        "ok": total["coverage"] >= min_cov,
        "sites_used": sites is not None,
        "modules": sorted(modules, key=lambda m: (m["coverage"], m["path"])),
        "missing": [row(i) for i in missing[:limit]],
        "n_missing": len(missing),
        "mismatches": [{"path": i.path, "qualname": i.qualname, "line": i.line, **(i.mismatch or {})}
                       for i in mismatches[:limit]],
        "n_mismatches": len(mismatches),
        "truncated": len(missing) > limit or len(mismatches) > limit,
    }


def render_md(rep: dict[str, Any]) -> str:
    t = rep["totals"]
    out = ["## Docstring coverage", "",
           f"**{t['coverage']}%** ({t['documented']}/{t['total']} {'/'.join(rep['counted'])} items documented) "
           f"-- gate {rep['min_coverage']}%: **{'pass' if rep['ok'] else 'FAIL'}**", "",
           "| Kind | Documented | Total | Coverage |", "|---|--:|--:|--:|"]
    out += [f"| {k} | {c['documented']} | {c['total']} | {c['coverage']}% |" for k, c in rep["by_kind"].items()]
    out += ["", "### Modules (lowest coverage first)", "", "| Module | Documented | Total | Coverage |",
            "|---|--:|--:|--:|"]
    out += [f"| `{md_cell(m['path'])}` | {m['documented']} | {m['total']} | {m['coverage']}% |" for m in rep["modules"]]
    out += ["", f"### Missing docstrings ({rep['n_missing']})", "", "| Item | Kind | Visibility | Lines | Sites |",
            "|---|---|---|--:|--:|"]
    out += [f"| `{md_cell(m['path'])}:{m['line']}` `{md_cell(m['qualname'])}` | {m['kind']} | {m['visibility']} | "
            f"{m['size']} | {m['sites']} |" for m in rep["missing"]]
    if rep["mismatches"]:
        out += ["", f"### Param-doc mismatches ({rep['n_mismatches']})", "",
                "| Function | Style | Stale (not in signature) | Undocumented |", "|---|---|---|---|"]
        out += [f"| `{md_cell(m['path'])}:{m['line']}` `{md_cell(m['qualname'])}` | {m['style']} | "
                f"{md_cell(', '.join(m['stale']) or '-')} | {md_cell(', '.join(m['undocumented']) or '-')} |"
                for m in rep["mismatches"]]
    return "\n".join(out) + "\n"


def render_text(rep: dict[str, Any]) -> str:
    t = rep["totals"]
    out = [f"docstring coverage: {t['coverage']}% ({t['documented']}/{t['total']}) "
           f"[{'ok' if rep['ok'] else 'FAIL'}, min {rep['min_coverage']}%]"]
    width = max([len(m["path"]) for m in rep["modules"]] or [10])
    out += [f"  {m['path']:<{width}}  {m['coverage']:6.1f}%  {m['documented']}/{m['total']}" for m in rep["modules"]]
    if rep["missing"]:
        out += ["", f"missing ({rep['n_missing']}):"]
        out += [f"  {m['path']}:{m['line']}: {m['kind']} {m['qualname']}" + (f" [{m['sites']} site(s)]" if m["sites"]
                                                                             else "") for m in rep["missing"]]
    if rep["mismatches"]:
        out += ["", f"param-doc mismatches ({rep['n_mismatches']}):"]
        for m in rep["mismatches"]:
            bits = ([f"stale: {', '.join(m['stale'])}"] if m["stale"] else []) + \
                   ([f"undocumented: {', '.join(m['undocumented'])}"] if m["undocumented"] else [])
            out.append(f"  {m['path']}:{m['line']}: {m['qualname']} ({m['style']}) " + "; ".join(bits))
    return "\n".join(out) + "\n"


def _site_map(run: Path) -> tuple[dict[str, set[int]], Path]:
    from ariadne.features.residue_scan import load_run_sites, resolve_repo

    run = run.expanduser().resolve()
    if not run.is_dir():
        raise ValueError(f"run dir not found: {run}")
    sites = load_run_sites(run)
    out: dict[str, set[int]] = defaultdict(set)
    for s in sites:
        if s["path"].endswith(".py"):
            out[s["path"]].add(int(s["line"]))
    return dict(out), resolve_repo(None, run)


def cmd_docstrings(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), "docstrings", DEFAULTS)
    if args.min is not None:
        opts["min_coverage"] = args.min
    try:
        opts["min_coverage"] = float(opts["min_coverage"])
    except (TypeError, ValueError) as e:
        raise ValueError(f"min_coverage must be a number, got {opts['min_coverage']!r}") from e
    if not 0 <= opts["min_coverage"] <= 100:
        raise ValueError("--min must be between 0 and 100")
    if args.max_items is not None:
        opts["max_items"] = args.max_items
    if int(opts["max_items"]) < 1:
        raise ValueError("--max-items must be >= 1")
    opts["private"], opts["magic"] = args.private, args.magic
    if args.nested:
        opts["include_nested"] = True
    sites = None
    if args.run is not None:
        sites, run_repo = _site_map(args.run)
        if args.repo is None:
            args.repo = run_repo
    rep = audit(scan_from_args(args, opts), opts, sites)
    if args.format == "md":
        rendered = render_md(rep)
    elif args.format == "text":
        rendered = render_text(rep)
    else:
        rendered = to_json(rep)
    emit(args, rendered, {"coverage": rep["totals"]["coverage"], "ok": rep["ok"]})
    return 0 if rep["ok"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("docstrings", help="docstring coverage, ranked missing docstrings and param-doc mismatches",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--run", type=Path, default=None, help="run dir: functions with its sites rank first "
                                                          "(and its repo is used when --repo is absent)")
    p.add_argument("--min", type=float, default=None, help="coverage gate in %% (exit 1 below; default: config, 0)")
    p.add_argument("--private", action="store_true", help="count private (_name) items too")
    p.add_argument("--magic", action="store_true", help="count __dunder__ methods too")
    p.add_argument("--nested", action="store_true", help="also audit functions nested in functions")
    p.add_argument("--max-items", type=int, default=None, help="cap listed missing items/mismatches (default 200)")
    p.set_defaults(func=cmd_docstrings)
