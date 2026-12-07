"""Name shadowing: builtins, stdlib module names, overwritten imports, parameters and loop variables.

Usage::

    ariadne shadowing --repo workspace/targets/simple-salesforce             # JSON on stdout
    ariadne shadowing --repo REPO --format md --out /tmp/shadowing.md        # markdown report
    ariadne shadowing --repo REPO --min-severity medium --fail-on medium     # hide low, exit 1 on medium+
    ariadne shadowing pkg/ --ignore-kind builtin --allow id --allow type     # skip a kind / some names

Kinds of findings:

* ``builtin``            a binding (assignment, def/class, parameter, loop/with/except target, import alias,
                         walrus) named like a builtin (``list``, ``type``, ``id``, ``input`` ...). Core builtins
                         (``list``, ``dict``, ``str``, ``type``, ``len``, ``open`` ...) are ``high`` at module
                         level and ``medium`` in a function; the rest (``id``, ``input``, ``format``, ``hash`` ...)
                         are ``low``. Calling the name after shadowing it in the same scope makes it ``high``.
                         Class attributes and methods are not reported (they live in the class namespace);
                         ``from builtins import str``-style compatibility imports are skipped;
* ``stdlib-module``      a repo file or package whose module name is a stdlib module (``json.py``,
                         ``logging/``): ``high`` when it is importable top-level (no ``__init__.py`` around
                         it, so it is first on ``sys.path`` for scripts there), ``low`` inside a package;
* ``import-overwritten`` an imported name rebound later in the same scope by an assignment, ``def``, ``class``
                         or loop (``medium``; ``try: import x / except ImportError: x = None`` fallbacks
                         are not reported, conditional imports are ``low``);
* ``param-shadows-import`` a function parameter named like a module-level import (``medium``);
* ``loop-var``           a loop variable reused by a nested loop (``high``), or rebinding a parameter
                         (``medium``) or a local that is read again after the loop (``medium``).

Exit codes: 0 ok, 1 a finding at or above ``--fail-on`` (config ``fail_on``, default ``high``; ``none``
never fails), 2 bad input. Read-only; ``--out`` is the only write. Config (``features.shadowing``):
``fail_on``, ``min_severity``, ``allow`` (names), ``ignore_kinds``, ``ignore_modules`` (stdlib names not
to report), ``include``/``exclude``/``exclude_dirs``.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import sys
from collections import Counter
from typing import Any, Iterator

from ariadne.features._docstring_audit_files import (Source, add_scan_args, clean, emit, md_cell, scan_from_args,
                                                     to_json)

FEATURE = {
    "name": "shadowing",
    "summary": "names shadowing builtins, stdlib-named repo modules, overwritten imports, params shadowing "
               "imports and reused loop variables, with severity levels",
    "commands": ["shadowing"],
}

SEVERITIES = ("low", "medium", "high")
KINDS = ("builtin", "stdlib-module", "import-overwritten", "param-shadows-import", "loop-var")
DEFAULTS: dict[str, Any] = {"fail_on": "high", "min_severity": "low", "allow": ["_"], "ignore_kinds": [],
                            "ignore_modules": [], "include": [], "exclude": [], "exclude_dirs": []}
FORMATS = ("json", "md")
BUILTINS = frozenset(n for n in dir(builtins) if not n.startswith("_"))
CORE_BUILTINS = frozenset({
    "list", "dict", "set", "str", "int", "float", "bool", "tuple", "bytes", "type", "len", "print", "open",
    "object", "isinstance", "issubclass", "super", "range", "iter", "next", "sorted", "enumerate", "zip", "map",
    "filter", "getattr", "setattr", "hasattr", "callable", "repr", "frozenset", "min", "max", "sum", "any", "all",
    "abs", "round", "Exception", "bytearray", "reversed"})
COMPAT_MODULES = {"builtins", "__builtin__", "future.builtins", "past.builtins", "six.moves", "builtins.str"}
STDLIB = frozenset(getattr(sys, "stdlib_module_names", ())) or frozenset(sys.builtin_module_names)
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _sev(level: str, delta: int = 0) -> str:
    return SEVERITIES[max(0, min(len(SEVERITIES) - 1, SEVERITIES.index(level) + delta))]


def _param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    a = fn.args
    return [*a.posonlyargs, *a.args, *a.kwonlyargs, *[v for v in (a.vararg, a.kwarg) if v]]


def _names(target: ast.AST) -> list[ast.Name]:
    if isinstance(target, ast.Name):
        return [target]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for e in target.elts for n in _names(e)]
    if isinstance(target, ast.Starred):
        return _names(target.value)
    return []


def own_nodes(body: list[ast.stmt]) -> Iterator[ast.AST]:
    """Nodes of a scope body, not descending into nested functions, lambdas or classes (yielded themselves)."""
    stack: list[ast.AST] = list(reversed(body))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (*_FUNCS, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def bindings(body: list[ast.stmt]) -> Iterator[tuple[str, ast.AST, str, ast.AST | None]]:
    """(name, node, how, statement) for every name bound directly in a scope body."""
    for node in own_nodes(body):
        if isinstance(node, (*_FUNCS, ast.ClassDef)):
            yield node.name, node, "class" if isinstance(node, ast.ClassDef) else "def", node
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in node.targets if isinstance(node, ast.Assign) else [node.target]:
                for n in _names(t):
                    yield n.id, n, "assignment", node
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for n in _names(node.target):
                yield n.id, n, "loop", node
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                for n in _names(item.optional_vars) if item.optional_vars is not None else []:
                    yield n.id, n, "with", node
        elif isinstance(node, ast.ExceptHandler) and node.name:
            yield node.name, node, "except", node
        elif isinstance(node, ast.NamedExpr):
            yield node.target.id, node.target, "walrus", node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                continue
            for a in node.names:
                if a.name == "*":
                    continue
                bound = a.asname or a.name.split(".")[0]
                yield bound, node, "import", node


class _FileCheck:
    def __init__(self, src: Source, opts: dict[str, Any]):
        self.src = src
        self.allow = set(opts.get("allow") or [])
        self.findings: list[dict[str, Any]] = []
        self.parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(src.tree):
            for child in ast.iter_child_nodes(node):
                self.parents[child] = node
        self.module_imports: dict[str, int] = {}

    def add(self, kind: str, severity: str, name: str, line: int, message: str, **extra: Any) -> None:
        self.findings.append({"kind": kind, "severity": severity, "path": clean(self.src.rel), "line": line,
                              "name": name, "message": message, **extra})

    def _inside(self, node: ast.AST, types: tuple[type, ...]) -> ast.AST | None:
        cur = self.parents.get(node)
        while cur is not None and not isinstance(cur, (*_FUNCS, ast.Module, ast.ClassDef)):
            if isinstance(cur, types):
                return cur
            cur = self.parents.get(cur)
        return None

    def run(self) -> None:
        tree = self.src.tree
        for name, node, how, _ in bindings(tree.body):
            if how == "import":
                self.module_imports.setdefault(name, node.lineno)
        self.scope(tree.body, "module", None)
        for node in ast.walk(tree):
            if isinstance(node, _FUNCS):
                self.scope(node.body, "function", node)
                self.params(node)
                self.loops(node)
        # class bodies hold attributes (their own namespace): not checked for builtin shadowing

    # -- builtins + overwritten imports in one scope
    def scope(self, body: list[ast.stmt], level: str, fn: ast.AST | None) -> None:
        call_lines: dict[str, list[int]] = {}
        for node in own_nodes(body):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                call_lines.setdefault(node.func.id, []).append(node.lineno)
        imports: dict[str, ast.AST] = {}
        reported: set[str] = set()
        params = {x.arg for x in _param_names(fn)} if fn is not None else set()  # type: ignore[arg-type]
        for name, node, how, _ in bindings(body):
            if how == "import":
                if name not in imports:
                    imports[name] = node
                if name in BUILTINS and name not in self.allow and name not in reported \
                        and getattr(node, "module", None) not in COMPAT_MODULES:
                    reported.add(name)
                    self.add("builtin", "low", name, node.lineno, f"import binds {name!r}, shadowing the builtin",
                             scope=level, binding="import")
                continue
            if name in imports and node.lineno > imports[name].lineno and name not in self.allow:
                imp = imports.pop(name)
                if not (self._inside(node, (ast.ExceptHandler,)) or self._is_fallback(imp, node)):
                    conditional = self._inside(imp, (ast.If, ast.Try)) is not None
                    self.add("import-overwritten", "low" if conditional else "medium", name, node.lineno,
                             f"{name!r} imported on line {imp.lineno} is rebound by {how}", import_line=imp.lineno,
                             scope=level, binding=how)
            if name in BUILTINS and name not in self.allow and name not in reported and name not in params:
                reported.add(name)
                base = "high" if name in CORE_BUILTINS else "low"
                sev = base if level == "module" else _sev(base, -1) if base == "high" else base
                later = [ln for ln in call_lines.get(name, []) if ln >= node.lineno and how not in ("def", "class")]
                msg = f"{how} binds {name!r}, shadowing the builtin"
                if later:
                    sev = "high"
                    msg += f"; called as {name}(...) on line {later[0]}"
                self.add("builtin", sev, name, node.lineno, msg, scope=level, binding=how)

    def _is_fallback(self, imp: ast.AST, node: ast.AST) -> bool:
        """``try: import x`` with the rebinding in the ``except``/``else`` of the same ``try``."""
        t = self._inside(imp, (ast.Try,))
        if t is None:
            return False
        cur = self.parents.get(node)
        while cur is not None:
            if cur is t:
                return True
            cur = self.parents.get(cur)
        return False

    def params(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for arg in _param_names(fn):
            name = arg.arg
            if name in self.allow:
                continue
            if name in self.module_imports:
                self.add("param-shadows-import", "medium", name, arg.lineno,
                         f"parameter {name!r} of {fn.name}() shadows the module-level import on line "
                         f"{self.module_imports[name]}", function=fn.name)
            elif name in BUILTINS:
                base = "medium" if name in CORE_BUILTINS else "low"
                used = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name
                           for n in own_nodes(fn.body))
                self.add("builtin", "high" if used else base, name, arg.lineno,
                         f"parameter {name!r} of {fn.name}() shadows the builtin"
                         + ("; called inside the function" if used else ""), scope="function",
                         binding="parameter")

    def loops(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        params = {x.arg for x in _param_names(fn)}
        nodes = list(own_nodes(fn.body))
        comp_bound: set[int] = set()   # Name nodes that refer to a comprehension's own variable
        for comp in nodes:
            if isinstance(comp, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                own = {n.id for g in comp.generators for n in _names(g.target)}
                comp_bound.update(id(n) for n in ast.walk(comp) if isinstance(n, ast.Name) and n.id in own)
        assigned_before: dict[str, list[int]] = {}
        for name, node, how, _ in bindings(fn.body):
            if how != "loop":
                assigned_before.setdefault(name, []).append(node.lineno)
        for loop in nodes:
            if not isinstance(loop, (ast.For, ast.AsyncFor)):
                continue
            names = {n.id for n in _names(loop.target)}
            for inner in own_nodes(loop.body):
                if isinstance(inner, (ast.For, ast.AsyncFor)):
                    for n in _names(inner.target):
                        if n.id in names and n.id not in self.allow:
                            self.add("loop-var", "high", n.id, inner.lineno,
                                     f"nested loop reuses {n.id!r} from the loop on line {loop.lineno}",
                                     function=fn.name, outer_line=loop.lineno)
            end = loop.end_lineno or loop.lineno
            for name in names - self.allow:
                if name in params:
                    self.add("loop-var", "medium", name, loop.lineno, f"loop variable {name!r} rebinds the "
                             f"parameter of {fn.name}()", function=fn.name)
                    continue
                before = [ln for ln in assigned_before.get(name, []) if ln < loop.lineno]
                if not before or before[-1] >= loop.lineno - 1:
                    continue      # nothing before, or `j = 0` right above the loop: a deliberate default
                reads_after = [n.lineno for n in nodes if isinstance(n, ast.Name) and n.id == name
                               and isinstance(n.ctx, ast.Load) and n.lineno > end and id(n) not in comp_bound]
                rebinds = [ln for ln in assigned_before.get(name, []) if end < ln]
                if reads_after and (not rebinds or min(rebinds) > min(reads_after)):
                    self.add("loop-var", "medium", name, loop.lineno,
                             f"loop variable {name!r} overwrites the local assigned on line {before[-1]}, "
                             f"which is read again on line {min(reads_after)}", function=fn.name)


def stdlib_modules(files: list[Source], ignore: set[str]) -> list[dict[str, Any]]:
    """Scanned modules/packages whose import name is a stdlib module name."""
    out: list[dict[str, Any]] = []
    imported: Counter[str] = Counter()
    for src in files:
        for node in ast.walk(src.tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imported[node.module.split(".")[0]] += 1
    seen: set[str] = set()
    for src in files:
        stem = src.path.stem
        target = src.path.parent if stem == "__init__" else src.path
        name = target.stem if stem != "__init__" else target.name
        if name in ("__init__", "__main__") or name in ignore or name not in STDLIB or str(target) in seen:
            continue
        seen.add(str(target))
        in_package = (target.parent / "__init__.py").is_file()
        sev = "low" if in_package else "high"
        what = "package" if stem == "__init__" else "module"
        out.append({"kind": "stdlib-module", "severity": sev, "path": clean(src.rel), "line": 1, "name": name,
                    "message": f"{what} {name!r} has the name of a stdlib module"
                               + (" (inside a package)" if in_package else "; it shadows the stdlib for code "
                                                                            "run from its directory")
                               + (f"; `import {name}` appears {imported[name]} time(s) in the scanned code"
                                  if imported[name] else ""),
                    "imports_of_name": imported[name]})
    return out


def audit(scan: Any, opts: dict[str, Any]) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    for src in scan.files:
        fc = _FileCheck(src, opts)
        fc.run()
        findings.extend(fc.findings)
    findings.extend(stdlib_modules(scan.files, set(opts.get("ignore_modules") or [])))
    ignore_kinds = set(opts.get("ignore_kinds") or [])
    uniq: dict[tuple[Any, ...], dict[str, Any]] = {}
    for f in findings:
        if f["kind"] not in ignore_kinds:
            uniq.setdefault((f["kind"], f["path"], f["line"], f["name"]), f)
    fail_on = opts["fail_on"]
    # Counted before --min-severity hides anything: hiding a finding must not make the run pass.
    failing = 0 if fail_on == "none" else sum(SEVERITIES.index(f["severity"]) >= SEVERITIES.index(fail_on)
                                              for f in uniq.values())
    floor = SEVERITIES.index(opts["min_severity"])
    findings = sorted((f for f in uniq.values() if SEVERITIES.index(f["severity"]) >= floor),
                      key=lambda f: (-SEVERITIES.index(f["severity"]), f["path"], f["line"]))
    limit = int(opts.get("max_items", 500))
    return {
        "root": clean(str(scan.root)),
        "files_scanned": len(scan.files),
        "parse_errors": scan.errors,
        "counts": {"findings": len(findings),
                   "by_kind": {k: sum(f["kind"] == k for f in findings) for k in KINDS if k not in ignore_kinds},
                   "by_severity": {s: sum(f["severity"] == s for f in findings) for s in SEVERITIES},
                   "top_names": dict(Counter(f["name"] for f in findings).most_common(10)),
                   "failing": failing},
        "fail_on": fail_on,
        "min_severity": opts["min_severity"],
        "ok": failing == 0,
        "findings": findings[:limit],
        "truncated": len(findings) > limit,
    }


def render_md(rep: dict[str, Any]) -> str:
    c = rep["counts"]
    out = ["## Shadowing", "",
           f"**{c['findings']} finding(s)** -- " + ", ".join(f"{n} {s}" for s, n in c["by_severity"].items())
           + f"; fail on {rep['fail_on']}: **{'pass' if rep['ok'] else 'FAIL'}**", "",
           "| Kind | Count |", "|---|--:|"]
    out += [f"| {k} | {n} |" for k, n in c["by_kind"].items()]
    if rep["findings"]:
        out += ["", "| Severity | Location | Kind | Name | Detail |", "|---|---|---|---|---|"]
        out += [f"| {f['severity']} | `{md_cell(f['path'])}:{f['line']}` | {f['kind']} | `{md_cell(f['name'])}` | "
                f"{md_cell(f['message'])} |" for f in rep["findings"]]
    return "\n".join(out) + "\n"


def cmd_shadowing(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), "shadowing", DEFAULTS)
    for key, val in (("fail_on", args.fail_on), ("min_severity", args.min_severity)):
        if val is not None:
            opts[key] = val
    if opts["fail_on"] not in (*SEVERITIES, "none"):
        raise ValueError(f"fail_on must be one of {', '.join(SEVERITIES)} or none, got {opts['fail_on']!r}")
    if opts["min_severity"] not in SEVERITIES:
        raise ValueError(f"min_severity must be one of {', '.join(SEVERITIES)}, got {opts['min_severity']!r}")
    opts["allow"] = [*(opts.get("allow") or []), *(args.allow or [])]
    opts["ignore_kinds"] = [*(opts.get("ignore_kinds") or []), *(args.ignore_kind or [])]
    bad = sorted(set(opts["ignore_kinds"]) - set(KINDS))
    if bad:
        raise ValueError(f"unknown kind(s): {', '.join(bad)} (known: {', '.join(KINDS)})")
    rep = audit(scan_from_args(args, opts), opts)
    emit(args, render_md(rep) if args.format == "md" else to_json(rep),
         {"findings": rep["counts"]["findings"], "ok": rep["ok"]})
    return 0 if rep["ok"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("shadowing", help="builtins/stdlib/import/param/loop-variable shadowing with severities",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--fail-on", choices=(*SEVERITIES, "none"), default=None,
                   help="lowest severity that makes the exit code 1 (default: config, high)")
    p.add_argument("--min-severity", choices=SEVERITIES, default=None, help="hide findings below this severity")
    p.add_argument("--allow", action="append", metavar="NAME", help="never report this name (repeatable)")
    p.add_argument("--ignore-kind", action="append", metavar="KIND", help=f"skip a kind: {', '.join(KINDS)}")
    p.set_defaults(func=cmd_shadowing)
