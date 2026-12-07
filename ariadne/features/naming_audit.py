"""PEP 8 naming audit over the AST, aware of overridden framework methods.

Usage::

    ariadne naming --repo workspace/targets/simple-salesforce                # JSON on stdout
    ariadne naming --repo REPO --format md --out /tmp/naming.md             # markdown report
    ariadne naming --repo REPO --ignore constant-name --ignore argument-name
    ariadne naming pkg/ --exclude 'pkg/vendor/*' --max-violations 10        # exit 1 above 10 violations

Rules (``--ignore RULE`` to drop one, repeatable):

* ``class-name``       classes are ``CapWords`` (leading underscores allowed);
* ``function-name``    functions and methods are ``snake_case`` (``__dunder__`` allowed);
* ``argument-name``    parameters are ``snake_case``;
* ``variable-name``    variables assigned in a function are ``snake_case`` (class factories such as
                       ``namedtuple``/``TypeVar``/``NewType``/``type()`` may be ``CapWords``);
* ``module-variable``  module-level names are ``UPPER_CASE`` or ``snake_case``, not ``mixedCase``;
* ``constant-name``    a module-level name bound once to a literal (number, string, bytes, tuple/frozenset
                       of literals) and never rebound is a constant: ``UPPER_CASE``;
* ``ambiguous-name``   no binding named ``l``, ``O`` or ``I`` (E741).

Methods that override an *external* base class (one not defined in the scanned files, e.g.
``unittest.TestCase.setUp``, ``ast.NodeVisitor.visit_Name``, ``BaseHTTPRequestHandler.do_GET``) are not
flagged for their names or parameters: their spelling is dictated by the base. Known framework hooks are
built in; add more with config ``override_names`` (fnmatch patterns). A method overriding a method of a
*scanned* base class is reported only once, on the base definition. ``allowed_names`` (fnmatch) are never
reported. Every finding carries a suggested name.

Exit codes: 0 ok, 1 more than ``--max-violations`` (config ``max_violations``, default 0) findings, 2 bad
input. Read-only; ``--out`` is the only write. Config (``features.naming``): ``ignore`` (rules),
``max_violations``, ``override_names``, ``allowed_names``, ``include``/``exclude``/``exclude_dirs``.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import re
from collections import Counter
from typing import Any

from ariadne.features._docstring_audit_files import (Source, add_scan_args, clean, emit, md_cell, scan_from_args,
                                                     to_json)

FEATURE = {
    "name": "naming",
    "summary": "PEP 8 naming audit (snake_case functions/vars/args, CapWords classes, UPPER constants, l/O/I) "
               "that respects overrides of external base methods; per-rule counts",
    "commands": ["naming"],
}

RULES = ("class-name", "function-name", "argument-name", "variable-name", "module-variable", "constant-name",
         "ambiguous-name")
DEFAULTS: dict[str, Any] = {"ignore": [], "max_violations": 0, "max_items": 500, "override_names": [],
                            "allowed_names": ["_"], "include": [], "exclude": [], "exclude_dirs": []}
FORMATS = ("json", "md", "text")
KNOWN_OVERRIDES = ("setUp", "tearDown", "setUpClass", "tearDownClass", "asyncSetUp", "asyncTearDown",
                   "setUpModule", "tearDownModule", "addCleanup", "doCleanups", "runTest", "maxDiff",
                   "visit_*", "depart_*", "generic_visit", "do_[A-Z]*", "log_message", "handle_*", "assert[A-Z]*",
                   "emit", "createLock", "handleError", "shouldRollover", "doRollover", "startTest", "stopTest",
                   "addError", "addFailure", "addSuccess", "addSkip", "startElement", "endElement", "characters",
                   "startDocument", "endDocument", "keyPressEvent", "paintEvent", "mousePressEvent", "closeEvent",
                   "OnInit", "getDefault*", "toString", "readyRead", "callRemote", "dataReceived",
                   "connectionMade", "connectionLost", "lineReceived")
_TESTCASE_HOOKS = KNOWN_OVERRIDES[:6]   # setUp/tearDown & co.: also allowed on base-less mixins
_FACTORIES = {"namedtuple", "NamedTuple", "TypeVar", "NewType", "type", "make_dataclass", "TypedDict", "Enum",
              "IntEnum", "declarative_base", "ParamSpec", "TypeVarTuple", "TypeAliasType", "partial"}
_SNAKE = re.compile(r"^_*[a-z][a-z0-9_]*$|^_+$")
_DUNDER = re.compile(r"^__[A-Za-z0-9_]+__$")
_CAPWORDS = re.compile(r"^_*[A-Z][A-Za-z0-9]*$")
_UPPER = re.compile(r"^_*[A-Z][A-Z0-9_]*$")
_MIXED = re.compile(r"^_*[a-z][a-z0-9]*[A-Z]")
_AMBIGUOUS = {"l", "O", "I"}


def to_snake(name: str) -> str:
    """``getHTTPResponse`` -> ``get_http_response`` (leading underscores kept)."""
    lead = len(name) - len(name.lstrip("_"))
    core = name[lead:]
    core = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", core)
    core = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", core)
    core = re.sub(r"_+", "_", core).lower()
    return "_" * lead + core


def to_capwords(name: str) -> str:
    lead = len(name) - len(name.lstrip("_"))
    parts = [p for p in re.split(r"_+", to_snake(name[lead:])) if p]
    return "_" * lead + "".join(p[:1].upper() + p[1:] for p in parts)


def to_upper(name: str) -> str:
    return to_snake(name).upper()


def ambiguous_fix(name: str) -> str:
    return {"l": "line", "O": "obj", "I": "index"}[name]


def _is_literal(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is not None and not isinstance(node.value, bool) and node.value is not Ellipsis
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_literal(node.operand)
    if isinstance(node, ast.Tuple):
        return bool(node.elts) and all(_is_literal(e) for e in node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "frozenset" \
            and len(node.args) == 1 and isinstance(node.args[0], (ast.Set, ast.Tuple, ast.List)):
        return all(_is_literal(e) for e in node.args[0].elts)
    return False


def _is_factory(value: ast.AST | None) -> bool:
    if isinstance(value, ast.Call):
        f = value.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        return name in _FACTORIES
    if isinstance(value, (ast.Name, ast.Attribute, ast.Subscript, ast.BinOp)):
        return True   # aliases of classes/types (Foo = Bar, Alias = list[int], U = int | str)
    return False


def _targets(node: ast.AST) -> list[ast.Name]:
    if isinstance(node, ast.Name):
        return [node]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [n for e in node.elts for n in _targets(e)]
    if isinstance(node, ast.Starred):
        return _targets(node.value)
    return []


class _Auditor:
    def __init__(self, files: list[Source], opts: dict[str, Any]):
        self.files = files
        self.ignore = set(opts["ignore"])
        self.override_pats = [*KNOWN_OVERRIDES, *(opts.get("override_names") or [])]
        self.allowed = list(opts.get("allowed_names") or [])
        self.findings: list[dict[str, Any]] = []
        self.skipped_overrides = 0
        # every class defined in the scanned files: name -> (its method names, its base names)
        self.local_classes: dict[str, tuple[set[str], list[str]]] = {}
        for src in files:
            for node in ast.walk(src.tree):
                if isinstance(node, ast.ClassDef):
                    methods, bases = self.local_classes.setdefault(node.name, (set(), []))
                    methods.update(n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
                    bases.extend(b for b in self._base_names(node) if b not in bases)

    def add(self, src: Source, node: ast.AST, rule: str, name: str, kind: str, suggestion: str) -> None:
        if rule in self.ignore or any(fnmatch.fnmatchcase(name, p) for p in self.allowed):
            return
        self.findings.append({"path": clean(src.rel), "line": getattr(node, "lineno", 0),
                              "col": getattr(node, "col_offset", 0) + 1, "rule": rule, "kind": kind,
                              "name": name, "suggestion": suggestion})

    def check_ambiguous(self, src: Source, node: ast.AST, name: str, kind: str) -> bool:
        if name in _AMBIGUOUS:
            self.add(src, node, "ambiguous-name", name, kind, ambiguous_fix(name))
            return True
        return False

    def _base_names(self, cls: ast.ClassDef) -> list[str]:
        out = []
        for b in cls.bases:
            if isinstance(b, ast.Name):
                out.append(b.id)
            elif isinstance(b, ast.Attribute):
                out.append(ast.unparse(b))
            elif isinstance(b, ast.Subscript):
                out.append(ast.unparse(b.value))
        return [b for b in out if b != "object"]

    def is_override(self, cls: ast.ClassDef | None, name: str) -> str | None:
        """'external' / 'local' when ``name`` overrides a base method, else None."""
        if cls is None:
            return None
        bases = self._base_names(cls)
        external = False
        stack, seen = list(bases), {cls.name}
        while stack:         # walk the scanned ancestry; anything not scanned is an external base
            b = stack.pop()
            if b in seen:
                continue
            seen.add(b)
            if "." in b or b not in self.local_classes:
                external = True
                continue
            methods, parents = self.local_classes[b]
            if name in methods:
                return "local"   # a scanned base defines it: the finding is reported on the base only
            stack.extend(parents)
        if external and any(fnmatch.fnmatchcase(name, p) for p in self.override_pats):
            return "external"
        if not bases and name in _TESTCASE_HOOKS:
            return "external"  # mixins defining setUp & co. for TestCase subclasses
        return None

    def run(self) -> None:
        for src in self.files:
            self.module(src)

    def module(self, src: Source) -> None:
        assigned: Counter[str] = Counter()
        literal_assign: dict[str, ast.AST] = {}
        global_written: set[str] = set()
        for node in ast.walk(src.tree):
            if isinstance(node, ast.Global):
                global_written.update(node.names)
        for stmt in self._module_stmts(src.tree.body):
            if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for t in targets:
                    for n in _targets(t):
                        assigned[n.id] += 1 if not isinstance(stmt, ast.AugAssign) else 2
                        if len(targets) == 1 and isinstance(t, ast.Name) and _is_literal(stmt.value):
                            literal_assign[n.id] = n
                        self.module_name(src, n, stmt)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
                tgts = [stmt.target] if isinstance(stmt, (ast.For, ast.AsyncFor)) else \
                    [i.optional_vars for i in stmt.items if i.optional_vars is not None]
                for t in tgts:
                    for n in _targets(t):
                        assigned[n.id] += 2
                        self.check_ambiguous(src, n, n.id, "variable")
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.function(src, stmt, None)
            elif isinstance(stmt, ast.ClassDef):
                self.klass(src, stmt)
        for name, node in literal_assign.items():
            if assigned[name] == 1 and name not in global_written and not _DUNDER.match(name) \
                    and not _UPPER.match(name):
                self.add(src, node, "constant-name", name, "constant", to_upper(name))

    def _module_stmts(self, body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in body:
            if isinstance(stmt, (ast.If, ast.Try, getattr(ast, "TryStar", ast.Try))):
                out.extend(self._module_stmts(stmt.body))
                out.extend(self._module_stmts(getattr(stmt, "orelse", [])))
                out.extend(self._module_stmts(getattr(stmt, "finalbody", [])))
                for h in getattr(stmt, "handlers", []):
                    out.extend(self._module_stmts(h.body))
            else:
                out.append(stmt)
        return out

    def module_name(self, src: Source, n: ast.Name, stmt: ast.stmt) -> None:
        if self.check_ambiguous(src, n, n.id, "variable") or _DUNDER.match(n.id):
            return
        if _MIXED.match(n.id) and not _is_factory(getattr(stmt, "value", None)):
            self.add(src, n, "module-variable", n.id, "variable", to_snake(n.id))

    def klass(self, src: Source, cls: ast.ClassDef) -> None:
        if not self.check_ambiguous(src, cls, cls.name, "class") and not _CAPWORDS.match(cls.name):
            self.add(src, cls, "class-name", cls.name, "class", to_capwords(cls.name))
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.function(src, node, cls)
            elif isinstance(node, ast.ClassDef):
                self.klass(src, node)

    def function(self, src: Source, fn: ast.FunctionDef | ast.AsyncFunctionDef, cls: ast.ClassDef | None) -> None:
        override = self.is_override(cls, fn.name)
        if override:
            self.skipped_overrides += 1
        elif not self.check_ambiguous(src, fn, fn.name, "method" if cls else "function") \
                and not (_SNAKE.match(fn.name) or _DUNDER.match(fn.name)):
            self.add(src, fn, "function-name", fn.name, "method" if cls else "function", to_snake(fn.name))
        a = fn.args
        if not override:
            for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, *[x for x in (a.vararg, a.kwarg) if x]]:
                if not self.check_ambiguous(src, arg, arg.arg, "argument") and not _SNAKE.match(arg.arg):
                    self.add(src, arg, "argument-name", arg.arg, "argument", to_snake(arg.arg))
        global_names = {n for node in ast.walk(fn) if isinstance(node, (ast.Global, ast.Nonlocal)) for n in node.names}
        seen: set[tuple[str, int]] = set()
        for node in self._own_nodes(fn):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.function(src, node, None)
                continue
            if isinstance(node, ast.ClassDef):
                self.klass(src, node)
                continue
            value = getattr(node, "value", None) if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) \
                else None
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                tgts = node.targets if isinstance(node, ast.Assign) else [node.target]
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension, ast.NamedExpr)):
                tgts = [node.target]
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                tgts = [i.optional_vars for i in node.items if i.optional_vars is not None]
            elif isinstance(node, ast.ExceptHandler) and node.name:
                if (node.name, node.lineno) not in seen:
                    seen.add((node.name, node.lineno))
                    self.local_var(src, node, node.name, None, global_names)
                continue
            else:
                continue
            for t in tgts:
                for n in _targets(t):
                    if (n.id, n.lineno) not in seen:
                        seen.add((n.id, n.lineno))
                        self.local_var(src, n, n.id, value, global_names)

    def _own_nodes(self, fn: ast.AST) -> list[ast.AST]:
        """Nodes of ``fn``'s body, not descending into nested defs/classes (which are yielded themselves)."""
        out: list[ast.AST] = []
        stack = list(reversed(fn.body))  # type: ignore[attr-defined]
        while stack:
            node = stack.pop()
            out.append(node)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            stack.extend(reversed(list(ast.iter_child_nodes(node))))
        return out

    def local_var(self, src: Source, node: ast.AST, name: str, value: ast.AST | None, global_names: set[str]) -> None:
        if name in global_names or self.check_ambiguous(src, node, name, "variable"):
            return
        if _SNAKE.match(name) or _DUNDER.match(name):
            return
        if _CAPWORDS.match(name) and _is_factory(value):
            return
        self.add(src, node, "variable-name", name, "variable", to_snake(name))


def audit(scan: Any, opts: dict[str, Any]) -> dict[str, Any]:
    au = _Auditor(scan.files, opts)
    au.run()
    findings = sorted(au.findings, key=lambda f: (f["path"], f["line"], f["col"], f["rule"]))
    by_rule = Counter(f["rule"] for f in findings)
    by_file = Counter(f["path"] for f in findings)
    limit = int(opts.get("max_items", DEFAULTS["max_items"]))
    maxv = int(opts["max_violations"])
    return {
        "root": clean(str(scan.root)),
        "files_scanned": len(scan.files),
        "parse_errors": scan.errors,
        "ignored_rules": sorted(au.ignore),
        "counts": {"violations": len(findings), "by_rule": {r: by_rule.get(r, 0) for r in RULES
                                                            if r not in au.ignore},
                   "overrides_skipped": au.skipped_overrides},
        "by_file": [{"path": p, "violations": n} for p, n in by_file.most_common()],
        "max_violations": maxv,
        "ok": len(findings) <= maxv,
        "findings": findings[:limit],
        "truncated": len(findings) > limit,
    }


def render_md(rep: dict[str, Any]) -> str:
    c = rep["counts"]
    out = ["## Naming audit (PEP 8)", "",
           f"**{c['violations']} violation(s)** in {rep['files_scanned']} file(s); "
           f"{c['overrides_skipped']} overridden framework method(s) skipped -- "
           f"**{'pass' if rep['ok'] else 'FAIL'}** (max {rep['max_violations']})", "",
           "| Rule | Count |", "|---|--:|"]
    out += [f"| {r} | {n} |" for r, n in c["by_rule"].items()]
    if rep["findings"]:
        out += ["", "| Location | Rule | Kind | Name | Suggestion |", "|---|---|---|---|---|"]
        out += [f"| `{md_cell(f['path'])}:{f['line']}` | {f['rule']} | {f['kind']} | `{md_cell(f['name'])}` | "
                f"`{md_cell(f['suggestion'])}` |" for f in rep["findings"]]
    return "\n".join(out) + "\n"


def render_text(rep: dict[str, Any]) -> str:
    out = [f"{f['path']}:{f['line']}:{f['col']}: {f['rule']}: {f['kind']} {f['name']!r} -> {f['suggestion']!r}"
           for f in rep["findings"]]
    out.append(f"{rep['counts']['violations']} violation(s): " +
               ", ".join(f"{r}={n}" for r, n in rep["counts"]["by_rule"].items() if n))
    return "\n".join(out) + "\n"


def cmd_naming(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), "naming", DEFAULTS)
    ignore = [*(opts.get("ignore") or []), *(args.ignore or [])]
    unknown = sorted(set(ignore) - set(RULES))
    if unknown:
        raise ValueError(f"unknown naming rule(s): {', '.join(unknown)} (known: {', '.join(RULES)})")
    opts["ignore"] = ignore
    if args.max_violations is not None:
        opts["max_violations"] = args.max_violations
    if not isinstance(opts["max_violations"], int) or opts["max_violations"] < 0:
        raise ValueError("max_violations must be a non-negative integer")
    rep = audit(scan_from_args(args, opts), opts)
    rendered = render_md(rep) if args.format == "md" else render_text(rep) if args.format == "text" else to_json(rep)
    emit(args, rendered, {"violations": rep["counts"]["violations"], "ok": rep["ok"]})
    return 0 if rep["ok"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("naming", help="PEP 8 naming audit (functions/vars/args/classes/constants, l/O/I)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--ignore", action="append", metavar="RULE", help=f"skip a rule (repeatable): {', '.join(RULES)}")
    p.add_argument("--max-violations", type=int, default=None,
                   help="exit 1 when there are more findings than this (default: config, 0)")
    p.set_defaults(func=cmd_naming)
