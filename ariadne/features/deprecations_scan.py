"""Deprecations a repository declares itself, and its own call sites still using them (``ariadne deprecations``).

Usage::

    python -m ariadne deprecations --repo workspace/targets/simple-salesforce      # JSON report
    python -m ariadne deprecations --repo REPO --format text
    python -m ariadne deprecations --repo REPO --format md --skip-tests --out deprecations.md
    python -m ariadne deprecations --repo REPO --no-docstrings --fail-on-sites      # CI gate

Declarations (functions, methods, classes, whole modules), found with :mod:`ast` only:

* ``warnings.warn(..., DeprecationWarning | PendingDeprecationWarning | FutureWarning)`` in the body
  (category positional, ``category=`` or an instance as the message; aliases such as
  ``from warnings import warn`` and the repo's own subclasses of those warnings count). A warn
  nested under an ``if`` is ``conditional`` (usually a deprecated argument or code path); one at
  module level deprecates the module;
* decorators whose name contains ``deprecat`` (``@deprecated``, ``@typing_extensions.deprecated``,
  ``@warnings.deprecated``, ``@deprecation.deprecated(...)``, ``@deprecate_kwarg``...);
* docstrings mentioning "deprecated": ``.. deprecated::`` / a leading ``Deprecated:`` are strong
  evidence; "is/has been deprecated" or ``DEPRECATED`` weak; any other mention only with
  ``--docstring-mode any``. ``--no-docstrings`` ignores docstrings entirely.

Messages are mined for ``since`` / ``removal`` versions and a ``use X instead`` replacement.

Call sites: every reference to a declared name in the repo's Python files, resolved through
absolute and relative imports (``exact``), ``self.``/``cls.`` inside the declaring class (``self``),
imports of a deprecated module or name (``import``), and, for methods, attribute calls with the
same name on other receivers (``name-only``, a weaker hint). References inside the deprecated
object itself are ignored. Test files are marked (``in_test``) or left out with ``--skip-tests``.

Formats: ``json`` (default), ``text``, ``md``; ``--out`` writes the rendering and prints a JSON summary.
Code excerpts are redacted. Exit codes: 0 ok, 1 with ``--fail-on-sites`` when non-test call sites
remain, 2 bad input. Config (``features.deprecations``): include, exclude, exclude_dirs,
docstrings (true), docstring_mode (strict), name_only (true), skip_tests (false), max_sites (5000).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

FEATURE = {
    "name": "deprecations",
    "summary": "deprecations the repo declares (warnings.warn Deprecation/PendingDeprecation/FutureWarning, "
               "@deprecated, docstrings) and its internal call sites still using them (import-resolved); json|text|md",
    "commands": ["deprecations"],
}

FORMATS = ("json", "text", "md")
DEFAULTS: dict[str, Any] = {
    "include": [], "exclude": [], "exclude_dirs": [],
    "docstrings": True, "docstring_mode": "strict", "name_only": True, "skip_tests": False, "max_sites": 5000,
}
WARNING_CATEGORIES = frozenset({"DeprecationWarning", "PendingDeprecationWarning", "FutureWarning"})
WARN_FUNCS = frozenset({"warnings.warn", "warnings.warn_explicit"})
_DOC_STRONG = re.compile(r"(?im)^\s*\.\.\s*deprecated::|^\s*deprecated\s*[:!]|^\s*\*\*deprecated\*\*")
_DOC_ANY = re.compile(r"(?i)\bdeprecated\b")
# "this is deprecated", "has been deprecated", a line starting with "Deprecated", or shouted DEPRECATED
_DOC_SELF = re.compile(r"(?i)\b(?:is|are|now|been|being|was|were|will\s+be)\s+(?:now\s+)?deprecated\b|"
                       r"(?im:^\s*deprecated\b)|(?-i:\bDEPRECATED\b)")
_SINCE = re.compile(r"(?i)\b(?:deprecated\s+(?:since|in|as\s+of)|since|deprecated::)\s*(?:version\s+)?v?(\d+(?:\.\d+)+)")
_REMOVAL = re.compile(r"(?i)\bremoved?\s+(?:in|by|after|with)\s+(?:version\s+)?v?(\d+(?:\.\d+)+)")
_REPLACEMENT = re.compile(r"(?i)\buse\s+[`'\"]{0,2}([A-Za-z_][\w.]*(?:\(\))?)[`'\"]{0,2}\s+instead")


@dataclass
class Evidence:
    kind: str            # warn | conditional-warn | decorator | docstring
    line: int
    strength: str        # strong | weak
    category: str | None = None
    message: str | None = None


@dataclass
class Declaration:
    name: str            # module.Class.func
    kind: str            # function | method | class | module
    path: str
    line: int
    end_line: int
    evidence: list[Evidence] = field(default_factory=list)
    sites: list[dict[str, Any]] = field(default_factory=list)

    @property
    def short(self) -> str:
        return self.name.rsplit(".", 1)[-1]

    def to_dict(self) -> dict[str, Any]:
        ordered = sorted(self.evidence, key=lambda e: (e.kind == "docstring", e.line))
        msgs = [e.message for e in ordered if e.message]
        text = " ".join(msgs)
        since, removal, repl = _SINCE.search(text), _REMOVAL.search(text), _REPLACEMENT.search(text)
        cats = sorted({e.category for e in self.evidence if e.category})
        return {
            "name": self.name, "kind": self.kind, "path": self.path, "line": self.line,
            "strength": "strong" if any(e.strength == "strong" for e in self.evidence) else "weak",
            "conditional": all(e.kind in ("conditional-warn", "docstring") for e in self.evidence)
                           and any(e.kind == "conditional-warn" for e in self.evidence),
            "categories": cats, "message": msgs[0] if msgs else None,
            "since": since.group(1) if since else None, "removal": removal.group(1) if removal else None,
            "replacement": repl.group(1) if repl else None,
            "evidence": [asdict(e) for e in self.evidence],
            "n_sites": len(self.sites), "n_runtime_sites": sum(not s["in_test"] for s in self.sites),
            "sites": self.sites,
        }


@dataclass
class SourceFile:
    path: Path
    rel: str
    module: str
    is_package: bool
    is_test: bool
    text: str
    tree: ast.Module
    aliases: dict[str, str]


def _aliases(tree: ast.AST, module: str, is_package: bool) -> dict[str, str]:
    """Local name -> absolute dotted target for absolute and relative imports, plus the module's own defs."""
    from ariadne.features._import_graph_scan import _absolute, _package_of

    package = _package_of(module, is_package)
    out: dict[str, str] = {}
    for node in getattr(tree, "body", []):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = f"{module}.{node.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    out[a.asname] = a.name
                else:
                    out[a.name.split(".")[0]] = a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            base = _absolute(node.module, node.level, package)
            if base is None:
                continue
            for a in node.names:
                if a.name != "*":
                    out[a.asname or a.name] = f"{base}.{a.name}"
    return out


def _dotted(node: ast.AST, aliases: dict[str, str] | None = None) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    head = (aliases or {}).get(node.id, node.id)
    return ".".join([head, *reversed(parts)])


def _str_const(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)) or None
    return None


def _short_msg(text: str | None) -> str | None:
    if not text:
        return None
    from ariadne.guard.policy import redact

    flat = redact(" ".join(text.split()))
    return flat if len(flat) <= 200 else flat[:197] + "..."


def custom_categories(files: list[SourceFile]) -> set[str]:
    """Short and dotted names of repo classes deriving (transitively) from a deprecation warning."""
    found: set[str] = set(WARNING_CATEGORIES)
    classes = [(f, n) for f in files for n in ast.walk(f.tree) if isinstance(n, ast.ClassDef)]
    changed = True
    while changed:
        changed = False
        for f, cls in classes:
            full = f"{f.module}.{cls.name}"
            if full in found:
                continue
            for b in cls.bases:
                d = _dotted(b, f.aliases)
                if d and (d in found or d.rsplit(".", 1)[-1] in WARNING_CATEGORIES):
                    found |= {full, cls.name}
                    changed = True
                    break
    return found


def _warn_category(call: ast.Call, f: SourceFile, cats: set[str]) -> str | None:
    """The deprecation category of a ``warnings.warn`` call, else None."""
    if _dotted(call.func, f.aliases) not in WARN_FUNCS:
        return None
    cands: list[ast.AST] = []
    if len(call.args) > 1:
        cands.append(call.args[1])
    cands += [k.value for k in call.keywords if k.arg == "category"]
    if call.args and isinstance(call.args[0], ast.Call):
        cands.append(call.args[0].func)
    for c in cands:
        d = _dotted(c, f.aliases)
        if d and (d in cats or d.rsplit(".", 1)[-1] in cats):
            return d.rsplit(".", 1)[-1]
    return None


def _warn_message(call: ast.Call) -> str | None:
    first = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "message"), None)
    if isinstance(first, ast.Call) and first.args:
        first = first.args[0]
    return _short_msg(_str_const(first))


class _BodyWarns(ast.NodeVisitor):
    """``warnings.warn`` deprecation calls in one body, not descending into nested defs/classes."""

    def __init__(self, f: SourceFile, cats: set[str]) -> None:
        self.f, self.cats = f, cats
        self.found: list[Evidence] = []
        self._cond = 0

    def run(self, body: list[ast.stmt]) -> list[Evidence]:
        for stmt in body:
            self.visit(stmt)
        return self.found

    def visit_FunctionDef(self, node: ast.AST) -> None:
        return None

    visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = visit_FunctionDef

    def _cond_visit(self, node: ast.AST) -> None:
        self._cond += 1
        self.generic_visit(node)
        self._cond -= 1

    visit_If = visit_Try = visit_For = visit_While = visit_Match = visit_IfExp = _cond_visit

    def visit_Call(self, node: ast.Call) -> None:
        cat = _warn_category(node, self.f, self.cats)
        if cat:
            self.found.append(Evidence("conditional-warn" if self._cond else "warn", node.lineno,
                                       "strong", cat, _warn_message(node)))
        self.generic_visit(node)


def _decorator_evidence(node: ast.AST, f: SourceFile) -> list[Evidence]:
    out = []
    for dec in getattr(node, "decorator_list", []):
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = _dotted(target, f.aliases)
        if not name or "deprecat" not in name.rsplit(".", 1)[-1].lower():
            continue
        msg = None
        if isinstance(dec, ast.Call):
            for cand in [*dec.args, *(k.value for k in dec.keywords if k.arg in ("reason", "details", "message", "msg"))]:
                msg = _str_const(cand)
                if msg:
                    break
        out.append(Evidence("decorator", dec.lineno, "strong", name.rsplit(".", 1)[-1], _short_msg(msg)))
    return out


def _docstring_evidence(node: ast.AST, mode: str = "strict") -> list[Evidence]:
    doc = ast.get_docstring(node, clean=True)  # type: ignore[arg-type]
    if not doc or not _DOC_ANY.search(doc):
        return []
    strong = bool(_DOC_STRONG.search(doc))
    if not strong and mode == "strict" and not _DOC_SELF.search(doc):
        return []
    body = getattr(node, "body", [])
    line = body[0].lineno if body else getattr(node, "lineno", 1)
    lines = doc.splitlines()
    at = next((i for i, ln in enumerate(lines) if _DOC_ANY.search(ln)), 0)
    hit = " ".join(lines[at:at + 3])
    return [Evidence("docstring", line, "strong" if strong else "weak", None, _short_msg(hit))]


def find_declarations(f: SourceFile, cats: set[str], docstrings: bool, mode: str = "strict") -> list[Declaration]:
    decls: list[Declaration] = []
    mod_ev = _BodyWarns(f, cats).run(f.tree.body)
    mod_ev = [Evidence("module-warn", e.line, e.strength, e.category, e.message) for e in mod_ev
              if e.kind == "warn"]
    if docstrings:
        mod_ev += [e for e in _docstring_evidence(f.tree, mode) if e.strength == "strong"]
    if mod_ev:
        end = max((getattr(n, "end_lineno", 1) or 1) for n in f.tree.body) if f.tree.body else 1
        decls.append(Declaration(f.module, "module", f.rel, 1, end, mod_ev))

    ctor_names = ("__init__", "__new__")

    def walk(body: list[ast.stmt], prefix: str, in_class: bool, skip: frozenset[str] = frozenset()) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = f"{prefix}.{node.name}"
                ev = _decorator_evidence(node, f) + _BodyWarns(f, cats).run(node.body)
                absorbed: set[str] = set()
                if isinstance(node, ast.ClassDef):  # an unconditional warn in __init__/__new__ deprecates the class
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name in ctor_names:
                            warns = [e for e in _BodyWarns(f, cats).run(sub.body) if e.kind == "warn"]
                            if warns:
                                ev += warns
                                absorbed.add(sub.name)
                if docstrings:
                    ev += _docstring_evidence(node, mode)
                if ev and node.name not in skip:
                    kind = "class" if isinstance(node, ast.ClassDef) else "method" if in_class else "function"
                    decls.append(Declaration(qual, kind, f.rel, node.lineno, node.end_lineno or node.lineno,
                                             sorted(ev, key=lambda e: e.line)))
                walk(node.body, qual, isinstance(node, ast.ClassDef), frozenset(absorbed))
            elif isinstance(node, (ast.If, ast.Try)):
                walk([*node.body, *getattr(node, "orelse", []), *getattr(node, "finalbody", []),
                      *[s for h in getattr(node, "handlers", []) for s in h.body]], prefix, in_class, skip)

    walk(f.tree.body, f.module, False)
    return decls


class _SiteFinder(ast.NodeVisitor):
    def __init__(self, f: SourceFile, by_name: dict[str, Declaration], methods: dict[str, list[Declaration]],
                 modules: dict[str, Declaration], name_only: bool) -> None:
        self.f, self.by_name, self.methods, self.modules, self.name_only = f, by_name, methods, modules, name_only
        self.scope: list[tuple[str, str]] = []   # (kind, qualname)
        from ariadne.features.complexity import split_lines

        self.lines = split_lines(f.text)
        self.hits: dict[tuple[str, int, str], dict[str, Any]] = {}

    def _qual(self) -> str:
        return self.scope[-1][1] if self.scope else self.f.module

    def _class(self) -> str | None:
        for kind, q in reversed(self.scope):
            if kind == "class":
                return q
        return None

    def _add(self, decl: Declaration, node: ast.AST, symbol: str, confidence: str) -> None:
        enclosing = self._qual()
        if enclosing == decl.name or enclosing.startswith(decl.name + "."):
            return
        if decl.kind == "module" and self.f.module == decl.name:
            return
        line = getattr(node, "lineno", 0)
        key = (decl.name, line, self.f.rel)
        prev = self.hits.get(key)
        rank = {"exact": 0, "self": 1, "import": 2, "name-only": 3}
        if prev and rank[prev["confidence"]] <= rank[confidence]:
            return
        from ariadne.guard.policy import redact

        code = self.lines[line - 1].strip() if 0 < line <= len(self.lines) else ""
        self.hits[key] = {"decl": decl.name, "path": self.f.rel, "line": line, "col": getattr(node, "col_offset", 0) + 1,
                          "symbol": symbol, "confidence": confidence, "in_test": self.f.is_test,
                          "enclosing": enclosing, "code": redact(code)[:160]}

    def _scoped(self, node: ast.AST, kind: str) -> None:
        for dec in getattr(node, "decorator_list", []):
            self.visit(dec)
        for b in getattr(node, "bases", []):
            self.visit(b)
        args = getattr(node, "args", None)
        if args is not None:
            self.visit(args)
        if getattr(node, "returns", None) is not None:
            self.visit(node.returns)  # type: ignore[attr-defined]
        self.scope.append((kind, f"{self._qual()}.{node.name}"))  # type: ignore[attr-defined]
        for stmt in node.body:  # type: ignore[attr-defined]
            self.visit(stmt)
        self.scope.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scoped(node, "class")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scoped(node, "function")

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            self._check_import(a.name, node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        from ariadne.features._import_graph_scan import _absolute, _package_of

        base = _absolute(node.module, node.level, _package_of(self.f.module, self.f.is_package))
        if base is None:
            return
        self._check_import(base, node)
        for a in node.names:
            if a.name != "*":
                self._check_import(f"{base}.{a.name}", node)

    def _check_import(self, target: str, node: ast.AST) -> None:
        decl = self.by_name.get(target) or self.modules.get(target)
        if decl is not None:
            self._add(decl, node, target, "import")

    def _resolve(self, node: ast.AST) -> str | None:
        parts: list[str] = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if not isinstance(cur, ast.Name):
            return None
        if cur.id in ("self", "cls") and self._class() and parts:
            return ".".join([self._class() or "", *reversed(parts)])
        if cur.id not in self.f.aliases:
            return None
        return ".".join([self.f.aliases[cur.id], *reversed(parts)])

    def _check_ref(self, node: ast.AST) -> None:
        full = self._resolve(node)
        if full is not None:
            is_self = isinstance(node, ast.Attribute) and _root_name(node) in ("self", "cls")
            decl = self.by_name.get(full)
            if decl is not None:
                self._add(decl, node, full, "self" if is_self else "exact")
                return
            for mod, mdecl in self.modules.items():
                if full == mod or full.startswith(mod + "."):
                    self._add(mdecl, node, full, "exact")
                    return
            if not is_self and full.split(".")[0] not in ("self", "cls"):
                return
        if self.name_only and isinstance(node, ast.Attribute) and node.attr in self.methods:
            for decl in self.methods[node.attr]:
                self._add(decl, node, f"*.{node.attr}", "name-only")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, ast.Load):
            self._check_ref(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._check_ref(node)


def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def load_files(base: Path, roots: list[Path], opts: dict[str, Any]) -> tuple[list[SourceFile], list[dict[str, str]]]:
    from ariadne.features._import_graph_scan import module_names
    from ariadne.features._unsafe_calls_common import is_test_path, iter_files, read_source, skip_dirs
    from ariadne.guard.policy import redact

    found = list(iter_files(base, roots, include=opts["include"], exclude=opts["exclude"], skip_dirs=skip_dirs(opts)))
    names = module_names([PurePosixPath(rel) for _, rel in found])
    files: list[SourceFile] = []
    errors: list[dict[str, str]] = []
    for path, rel in found:
        test = is_test_path(rel)
        if test and opts["skip_tests"]:
            continue
        try:
            text = read_source(path)
            tree = ast.parse(text, filename=rel)
        except (SyntaxError, UnicodeDecodeError, ValueError, OSError) as e:
            errors.append({"path": rel, "error": redact(f"{type(e).__name__}: {e}")[:300]})
            continue
        mod = names[PurePosixPath(rel)]
        is_pkg = rel.endswith("__init__.py")
        files.append(SourceFile(path, rel, mod, is_pkg, test, text, tree, _aliases(tree, mod, is_pkg)))
    return files, errors


def scan(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    files, errors = load_files(base, roots, opts)
    cats = custom_categories(files)
    mode = str(opts["docstring_mode"])
    if mode not in ("strict", "any"):
        raise ValueError(f"docstring_mode must be 'strict' or 'any', got {mode!r}")
    decls = [d for f in files for d in find_declarations(f, cats, bool(opts["docstrings"]), mode)]
    by_name = {d.name: d for d in decls if d.kind != "module"}
    modules = {d.name: d for d in decls if d.kind == "module"}
    methods: dict[str, list[Declaration]] = {}
    for d in decls:
        if d.kind == "method" and not (d.short.startswith("__") and d.short.endswith("__")):
            methods.setdefault(d.short, []).append(d)
    all_sites: list[dict[str, Any]] = []
    for f in files:
        finder = _SiteFinder(f, by_name, methods, modules, bool(opts["name_only"]))
        finder.visit(f.tree)
        all_sites += finder.hits.values()
    all_sites.sort(key=lambda s: (s["path"], s["line"], s["col"], s["decl"]))
    index = {d.name: d for d in decls}
    for s in all_sites:
        index[s["decl"]].sites.append(s)
    limit = int(opts["max_sites"])
    out_decls = [d.to_dict() for d in sorted(decls, key=lambda d: (d.path, d.line, d.name))]
    shown = 0
    for d in out_decls:
        keep = max(0, limit - shown)
        if len(d["sites"]) > keep:
            d["sites"], d["sites_truncated"] = d["sites"][:keep], True
        shown += len(d["sites"])
    runtime = [s for s in all_sites if not s["in_test"]]
    custom = sorted(c for c in cats - WARNING_CATEGORIES if "." in c)
    return {
        "root": str(base), "files_scanned": len(files), "parse_errors": errors,
        "options": {k: opts[k] for k in ("docstrings", "docstring_mode", "name_only", "skip_tests")},
        "custom_categories": custom,
        "summary": {
            "n_declarations": len(decls),
            "by_kind": dict(sorted(Counter(d.kind for d in decls).items())),
            "by_evidence": dict(sorted(Counter(e.kind for d in decls for e in d.evidence).items())),
            "n_strong": sum(d["strength"] == "strong" for d in out_decls),
            "n_sites": len(all_sites), "n_runtime_sites": len(runtime),
            "by_confidence": dict(sorted(Counter(s["confidence"] for s in all_sites).items())),
            "n_unused": sum(1 for d in decls if not d.sites),
            "truncated": len(all_sites) > limit,
        },
        "declarations": out_decls,
    }


def render_text(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    out = [f"deprecations in {rep['root']}: {s['n_declarations']} declared, {s['n_sites']} call site(s) "
           f"({s['n_runtime_sites']} outside tests)", ""]
    for d in rep["declarations"]:
        extra = ", ".join(x for x in (
            f"since {d['since']}" if d["since"] else "", f"removal {d['removal']}" if d["removal"] else "",
            f"use {d['replacement']}" if d["replacement"] else "", "conditional" if d["conditional"] else "") if x)
        out.append(f"{d['path']}:{d['line']}: {d['kind']} {d['name']} [{d['strength']}; "
                   f"{', '.join(sorted({e['kind'] for e in d['evidence']}))}]" + (f" ({extra})" if extra else ""))
        if d["message"]:
            out.append(f"    {d['message']}")
        for site in d["sites"]:
            out.append(f"    <- {site['path']}:{site['line']} [{site['confidence']}{', test' if site['in_test'] else ''}] "
                       f"{site['code']}")
    for e in rep["parse_errors"]:
        out.append(f"unparsable {e['path']}: {e['error']}")
    return "\n".join(out).rstrip() + "\n"


def render_md(rep: dict[str, Any]) -> str:
    from ariadne.features._unsafe_calls_common import md_cell as _md

    s = rep["summary"]
    out = ["# Deprecations", "",
           f"- Files scanned: {rep['files_scanned']} ({len(rep['parse_errors'])} unparsable)",
           f"- Declared: **{s['n_declarations']}** ({', '.join(f'{k} {v}' for k, v in s['by_kind'].items()) or 'none'}); "
           f"never used internally: {s['n_unused']}",
           f"- Call sites: **{s['n_sites']}** ({s['n_runtime_sites']} outside tests)", ""]
    if rep["declarations"]:
        out += ["| Declaration | Kind | Evidence | Since / removal | Replacement | Sites |", "|---|---|---|---|---|--:|"]
        for d in rep["declarations"]:
            ev = ", ".join(sorted({e["kind"] for e in d["evidence"]}))
            ver = " / ".join(x or "-" for x in (d["since"], d["removal"]))
            out.append(f"| `{_md(d['name'])}` (`{_md(d['path'])}:{d['line']}`) | {d['kind']} | {ev} ({d['strength']}) | "
                       f"{ver} | {'`' + _md(d['replacement']) + '`' if d['replacement'] else '-'} | {d['n_sites']} |")
        out.append("")
        used = [d for d in rep["declarations"] if d["sites"]]
        if used:
            out += ["## Call sites", "", "| Site | Uses | Confidence | Code |", "|---|---|---|---|"]
            out += [f"| `{_md(x['path'])}:{x['line']}`{' (test)' if x['in_test'] else ''} | `{_md(d['name'])}` | "
                    f"{x['confidence']} | `{_md(x['code'])}` |" for d in used for x in d["sites"]]
            out.append("")
    for e in rep["parse_errors"]:
        out.append(f"- unparsable `{_md(e['path'])}`: {_md(e['error'])}")
    return "\n".join(out).rstrip() + "\n"


def cmd_deprecations(args: argparse.Namespace) -> int:
    from ariadne.features._unsafe_calls_common import emit_output, resolve_roots, scan_options

    opts = scan_options(args, FEATURE["name"], DEFAULTS)
    if args.no_docstrings:
        opts["docstrings"] = False
    if args.docstring_mode:
        opts["docstring_mode"] = args.docstring_mode
    if args.no_name_only:
        opts["name_only"] = False
    if args.skip_tests:
        opts["skip_tests"] = True
    if int(opts["max_sites"]) < 1:
        raise ValueError("max_sites must be >= 1")
    base, roots = resolve_roots(args)
    rep = scan(base, roots, opts)
    rendered = (render_text(rep) if args.format == "text" else render_md(rep) if args.format == "md"
                else json.dumps(rep, indent=2) + "\n")
    s = rep["summary"]
    emit_output(args, rendered, {"n_declarations": s["n_declarations"], "n_sites": s["n_sites"],
                                 "n_runtime_sites": s["n_runtime_sites"]})
    return 1 if args.fail_on_sites and s["n_runtime_sites"] else 0


def register(sub: Any) -> None:
    from ariadne.features._unsafe_calls_common import add_scan_args

    p = sub.add_parser("deprecations", help=FEATURE["summary"], description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--no-docstrings", action="store_true", help="ignore docstring mentions of 'deprecated'")
    p.add_argument("--docstring-mode", choices=("strict", "any"), default=None,
                   help="strict (default): the docstring must say the object is deprecated; any: every mention")
    p.add_argument("--no-name-only", action="store_true", help="drop name-only method call matches")
    p.add_argument("--skip-tests", action="store_true", help="ignore test files (as declarations and call sites)")
    p.add_argument("--fail-on-sites", action="store_true", help="exit 1 when non-test call sites remain")
    p.set_defaults(func=cmd_deprecations)
