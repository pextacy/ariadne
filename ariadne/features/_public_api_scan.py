"""AST analysis behind ``ariadne public-api``: which public symbols expose the spec's ``source_api``.

``analyze_module(info, ...)`` inspects one parsed module and returns ``ApiItem`` records for its
public functions, classes, methods and variables whose surface references a source_api entry:

* ``annotation`` / ``return-annotation`` -- a parameter or return type names the source API
  (string annotations are parsed too) -> breaking;
* ``default`` -- a parameter default constructs or references it -> breaking;
* ``raises`` -- a ``raise`` statement raises a source exception -> breaking; a bare ``raise``
  inside ``except <source exception>`` and ``.raise_for_status()`` calls -> possibly-breaking;
* ``returns-value`` -- an unannotated ``return`` hands back a source object -> possibly-breaking;
* ``base-class`` -- a public class subclasses a source type -> breaking;
* ``attribute`` -- a public class/instance attribute (``self.session = requests.Session()``) or a
  module variable holds a source object (annotation or plain alias: breaking; value: possibly);
* ``docstring`` -- the docstring mentions a source entry -> possibly-breaking.

A reference to the source *library* that is not itself a source_api entry (e.g.
``requests.adapters.HTTPAdapter`` when only ``requests.Session`` is listed) is always downgraded
to possibly-breaking. Names resolve per module through ``import`` aliases and from-imports.
"""
from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

from ariadne.features._residue_scan_ast import matched_entry

BREAKING = "breaking"
POSSIBLY = "possibly-breaking"
SEVERITIES = (BREAKING, POSSIBLY)
PUBLIC_DUNDERS = frozenset({"__init__", "__new__", "__call__"})
_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPE_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


@dataclass
class Reason:
    """Why one public symbol is affected."""
    kind: str
    severity: str
    detail: str
    line: int
    ref: str                   # the dotted name it resolved to, e.g. "requests.Session"
    entry: str                 # the source_api entry (or source root module) it matched
    replacement: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ApiItem:
    """A public symbol whose API surface references the source API."""
    symbol: str                # fully qualified, e.g. "pkg.api.Client.__init__"
    module: str
    qualname: str
    kind: str                  # function | method | class | variable
    path: str
    line: int
    signature: str
    reasons: list[Reason] = field(default_factory=list)
    exported_as: list[str] = field(default_factory=list)

    @property
    def severity(self) -> str:
        return BREAKING if any(r.severity == BREAKING for r in self.reasons) else POSSIBLY

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity
        d["reasons"] = [r.to_dict() for r in self.reasons]
        return d


@dataclass
class ModuleInfo:
    """A parsed module of the repo."""
    name: str                  # dotted module name, e.g. "pkg.api"
    path: str                  # repo-relative posix path
    tree: ast.Module
    is_package: bool           # an ``__init__.py``
    private: bool              # some component starts with "_"

    @property
    def package(self) -> str:
        return self.name if self.is_package else self.name.rpartition(".")[0]


def literal_all(tree: ast.Module) -> list[str] | None:
    """Names in a literal ``__all__`` (``=``, ``+=`` and ``.extend`` of lists/tuples), else None."""
    names: list[str] | None = None
    for node in tree.body:
        value: ast.expr | None = None
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            names, value = [], node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            names, value = [], node.value
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            value = node.value
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
              and isinstance(node.value.func, ast.Attribute) and node.value.func.attr in ("extend", "append")
              and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "__all__"
              and node.value.args):
            value = node.value.args[0]
            if node.value.func.attr == "append":
                value = ast.List(elts=[value], ctx=ast.Load())
        if value is None:
            continue
        if names is None:
            names = []
        if isinstance(value, (ast.List, ast.Tuple)):
            names.extend(e.value for e in value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
    return names


def top_level_defs(tree: ast.Module) -> dict[str, ast.stmt]:
    """Top-level functions, classes and assigned names (last binding wins), incl. ``if`` blocks."""
    out: dict[str, ast.stmt] = {}
    for node in _flat_body(tree.body):
        if isinstance(node, (*_FUNC_TYPES, ast.ClassDef)):
            out[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out[node.target.id] = node
    out.pop("__all__", None)
    return out


def _flat_body(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Statements of a block, descending into ``if``/``try`` (e.g. version or optional-dependency guards)."""
    for node in body:
        if isinstance(node, ast.If):
            yield from _flat_body(node.body)
            yield from _flat_body(node.orelse)
        elif isinstance(node, ast.Try):
            yield from _flat_body(node.body)
            yield from _flat_body(node.orelse)
        else:
            yield node


def from_imports(info: ModuleInfo) -> dict[str, tuple[str, str]]:
    """Top-level ``from X import a as b`` bindings: local name -> (absolute module, imported name)."""
    out: dict[str, tuple[str, str]] = {}
    for node in _flat_body(info.tree.body):
        if not isinstance(node, ast.ImportFrom):
            continue
        base = resolve_relative(info.package, node.module, node.level)
        if base is None:
            continue
        for a in node.names:
            if a.name != "*":
                out[a.asname or a.name] = (base, a.name)
    return out


def resolve_relative(package: str, module: str | None, level: int) -> str | None:
    """Absolute module of ``from <level dots><module> import``; None when it escapes the package."""
    if level == 0:
        return module
    parts = package.split(".") if package else []
    if level - 1 > len(parts):
        return None
    base = parts[: len(parts) - (level - 1)]
    return ".".join([*base, *(module.split(".") if module else [])]) or None


class Resolver:
    """Resolves names of one module to dotted paths and matches them against the source API."""

    def __init__(self, tree: ast.Module, entries: list[str], replacements: dict[str, str]) -> None:
        self.entries = entries
        self.roots = {e.split(".")[0] for e in entries}
        self.replacements = replacements
        self.aliases = self._aliases(tree)
        alts = sorted(set(entries) | {f"{r}." for r in self.roots}, key=len, reverse=True)
        self._mention = re.compile(
            r"(?<![\w.])(" + "|".join(re.escape(a) for a in alts) + r")(\w+(?:\.\w+)*)?") if alts else None

    def _aliases(self, tree: ast.Module) -> dict[str, str]:
        out: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] not in self.roots:
                        continue
                    if a.asname:
                        out[a.asname] = a.name
                    else:
                        head = a.name.split(".")[0]
                        out[head] = head
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".")[0] not in self.roots:
                    continue
                for a in node.names:
                    if a.name != "*":
                        out[a.asname or a.name] = f"{node.module}.{a.name}"
        return out

    @property
    def imports_source(self) -> bool:
        return bool(self.aliases)

    def dotted(self, node: ast.AST) -> str | None:
        """``a.b.c`` with its head resolved through the module's source imports, else None."""
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or node.id not in self.aliases:
            return None
        return ".".join([self.aliases[node.id], *reversed(parts)])

    def classify(self, dotted: str) -> tuple[str, bool] | None:
        """(matched entry, exact) for a resolved dotted name; (root, False) for other library names."""
        entry = matched_entry(dotted, self.entries)
        if entry:
            return entry, True
        root = dotted.split(".")[0]
        return (root, False) if root in self.roots else None

    def refs(self, node: ast.AST | None) -> list[tuple[str, str, bool]]:
        """Outermost source references in an expression: (dotted, entry, exact). Parses string annotations."""
        out: list[tuple[str, str, bool]] = []
        if node is None:
            return out
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                parsed = ast.parse(node.value.strip(), mode="eval")
            except SyntaxError:
                return out
            return self.refs(parsed.body)
        if isinstance(node, (ast.Attribute, ast.Name)):
            d = self.dotted(node)
            if d is not None:
                hit = self.classify(d)
                if hit:
                    out.append((d, hit[0], hit[1]))
                return out
        for child in ast.iter_child_nodes(node):
            out.extend(self.refs(child))
        return out

    def mentions(self, text: str) -> list[str]:
        """Dotted source names mentioned in prose (docstrings), in order of appearance, deduplicated."""
        if not self._mention or not text:
            return []
        seen: dict[str, None] = {}
        for m in self._mention.finditer(text):
            name = (m.group(1) + (m.group(2) or "")).rstrip(".")
            if "." in name and self.classify(name):
                seen.setdefault(name, None)
        return list(seen)

    def reason(self, kind: str, line: int, dotted: str, entry: str, exact: bool, what: str,
               severity: str = BREAKING) -> Reason:
        """A Reason, downgraded to possibly-breaking for non-entry library references."""
        sev = severity if exact else POSSIBLY
        note = "" if exact else f" (part of `{entry}`, not listed in source_api)"
        return Reason(kind=kind, severity=sev, detail=f"{what} `{dotted}`{note}", line=line, ref=dotted,
                      entry=entry, replacement=self.replacements.get(entry) if exact else None)


def _own_nodes(fn: ast.AST) -> Iterator[ast.AST]:
    """Nodes of a function body, not descending into nested functions, classes or lambdas."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPE_TYPES):
            stack.extend(ast.iter_child_nodes(node))


def _param_annotation_reasons(fn: ast.FunctionDef | ast.AsyncFunctionDef, rs: Resolver) -> list[Reason]:
    a = fn.args
    params = [*a.posonlyargs, *a.args, *([a.vararg] if a.vararg else []), *a.kwonlyargs,
              *([a.kwarg] if a.kwarg else [])]
    out: list[Reason] = []
    for p in params:
        for d, e, exact in rs.refs(p.annotation):
            out.append(rs.reason("annotation", p.lineno, d, e, exact, f"parameter `{p.arg}` is annotated with"))
    return out


def _default_reasons(fn: ast.FunctionDef | ast.AsyncFunctionDef, rs: Resolver) -> list[Reason]:
    a = fn.args
    positional = [*a.posonlyargs, *a.args]
    pairs = list(zip(positional[len(positional) - len(a.defaults):], a.defaults))
    pairs += [(p, d) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
    out: list[Reason] = []
    for p, default in pairs:
        for d, e, exact in rs.refs(default):
            out.append(rs.reason("default", default.lineno, d, e, exact, f"default of parameter `{p.arg}` uses"))
    return out


def _return_reasons(fn: ast.FunctionDef | ast.AsyncFunctionDef, rs: Resolver) -> list[Reason]:
    out = [rs.reason("return-annotation", fn.returns.lineno if fn.returns else fn.lineno, d, e, exact,
                     "return type references") for d, e, exact in rs.refs(fn.returns)]
    if out:
        return out
    sourced = _locals_from_source(fn, rs)
    for node in _own_nodes(fn):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        if isinstance(node.value, ast.Name) and node.value.id in sourced:
            d, e, exact = sourced[node.value.id]
            out.append(rs.reason("returns-value", node.lineno, d, e, exact,
                                 f"returns `{node.value.id}`, a value produced by", POSSIBLY))
            continue
        for d, e, exact in rs.refs(node.value):
            out.append(rs.reason("returns-value", node.lineno, d, e, exact, "returns a value produced by", POSSIBLY))
    return out


def _locals_from_source(fn: ast.AST, rs: Resolver) -> dict[str, tuple[str, str, bool]]:
    """Local names directly assigned from a source call/reference, e.g. ``resp = requests.get(url)``."""
    out: dict[str, tuple[str, str, bool]] = {}
    for node in _own_nodes(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = node.value.func if isinstance(node.value, ast.Call) else node.value
            refs = rs.refs(value) if isinstance(value, (ast.Attribute, ast.Name)) else []
            if refs:
                out[node.targets[0].id] = refs[0]
    return out


def _raise_reasons(fn: ast.AST, rs: Resolver) -> list[Reason]:
    out: list[Reason] = []
    for node in _own_nodes(fn):
        if isinstance(node, ast.Raise) and node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            for d, e, exact in rs.refs(target):
                out.append(rs.reason("raises", node.lineno, d, e, exact, "raises"))
        elif isinstance(node, ast.ExceptHandler) and node.type is not None:
            out.extend(_reraise_reasons(node, rs))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "raise_for_status" and not node.args and rs.imports_source):
            out.append(Reason(kind="raises", severity=POSSIBLY, line=node.lineno, ref="raise_for_status",
                              entry="raise_for_status",
                              detail="calls `.raise_for_status()`, whose exception type changes with the client "
                                     "library"))
    return out


def _reraise_reasons(handler: ast.ExceptHandler, rs: Resolver) -> list[Reason]:
    caught = rs.refs(handler.type)
    if not caught:
        return []
    bare = [n for stmt in handler.body for n in [stmt, *_own_nodes(stmt)]
            if isinstance(n, ast.Raise) and (n.exc is None or (handler.name and isinstance(n.exc, ast.Name)
                                                               and n.exc.id == handler.name))]
    return [rs.reason("raises", r.lineno, d, e, exact, "re-raises the caught", POSSIBLY)
            for r in bare[:1] for d, e, exact in caught]


def _docstring_reasons(node: ast.AST, rs: Resolver) -> list[Reason]:
    doc = ast.get_docstring(node, clean=False) if isinstance(node, (*_FUNC_TYPES, ast.ClassDef, ast.Module)) else None
    if not doc:
        return []
    line = node.body[0].lineno if getattr(node, "body", None) else getattr(node, "lineno", 1)
    out: list[Reason] = []
    for name in rs.mentions(doc):
        hit = rs.classify(name)
        if hit:
            out.append(rs.reason("docstring", line, name, hit[0], hit[1], "docstring mentions", POSSIBLY))
    return out


def function_reasons(fn: ast.FunctionDef | ast.AsyncFunctionDef, rs: Resolver) -> list[Reason]:
    """All reasons a public function or method is affected."""
    return _dedupe([*_param_annotation_reasons(fn, rs), *_default_reasons(fn, rs), *_return_reasons(fn, rs),
                    *_raise_reasons(fn, rs), *_docstring_reasons(fn, rs)])


def class_reasons(cls: ast.ClassDef, rs: Resolver) -> list[Reason]:
    """Base classes, public class/instance attributes and the class docstring."""
    out: list[Reason] = []
    for base in [*cls.bases, *(k.value for k in cls.keywords)]:
        for d, e, exact in rs.refs(base):
            out.append(rs.reason("base-class", base.lineno, d, e, exact, f"class `{cls.name}` derives from"))
    for node in cls.body:
        out.extend(_assign_reasons(node, rs, "class attribute"))
    for method in (n for n in cls.body if isinstance(n, _FUNC_TYPES)):
        out.extend(_instance_attr_reasons(method, rs))
    out.extend(_docstring_reasons(cls, rs))
    return _dedupe(out)


def _assign_reasons(node: ast.AST, rs: Resolver, what: str) -> list[Reason]:
    """Public ``NAME: T = value`` / ``NAME = value`` statements referencing the source API."""
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        names, ann, value = [node.target.id], node.annotation, node.value
    elif isinstance(node, ast.Assign):
        names, ann, value = [t.id for t in node.targets if isinstance(t, ast.Name)], None, node.value
    else:
        return []
    names = [n for n in names if not n.startswith("_")]
    if not names:
        return []
    label = ", ".join(f"`{n}`" for n in names)
    out = [rs.reason("attribute", node.lineno, d, e, exact, f"{what} {label} is annotated with")
           for d, e, exact in rs.refs(ann)]
    alias = isinstance(value, (ast.Attribute, ast.Name))
    for d, e, exact in rs.refs(value):
        out.append(rs.reason("attribute", node.lineno, d, e, exact,
                             f"{what} {label} {'aliases' if alias else 'holds a value from'}",
                             BREAKING if alias else POSSIBLY))
    return out


def _instance_attr_reasons(method: ast.FunctionDef | ast.AsyncFunctionDef, rs: Resolver) -> list[Reason]:
    """``self.<public> = <source value>`` and ``self.<public>: <source type>`` inside a method."""
    out: list[Reason] = []
    if not method.args.args:
        return out
    self_name = method.args.args[0].arg
    for node in _own_nodes(method):
        if isinstance(node, ast.Assign):
            targets, ann, value = node.targets, None, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, ann, value = [node.target], node.annotation, node.value
        else:
            continue
        for t in targets:
            if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == self_name
                    and not t.attr.startswith("_")):
                for d, e, exact in rs.refs(ann):
                    out.append(rs.reason("attribute", node.lineno, d, e, exact,
                                         f"public attribute `{self_name}.{t.attr}` is annotated with"))
                for d, e, exact in rs.refs(value):
                    out.append(rs.reason("attribute", node.lineno, d, e, exact,
                                         f"public attribute `{self_name}.{t.attr}` holds a value from", POSSIBLY))
    return out


def variable_reasons(node: ast.stmt, rs: Resolver) -> list[Reason]:
    return _dedupe(_assign_reasons(node, rs, "module variable"))


def _dedupe(reasons: list[Reason]) -> list[Reason]:
    seen: set[tuple[str, str, int, str]] = set()
    out: list[Reason] = []
    for r in sorted(reasons, key=lambda r: (SEVERITIES.index(r.severity), r.line, r.kind)):
        key = (r.kind, r.ref, r.line, r.detail)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def signature(node: ast.stmt, limit: int = 400) -> str:
    """One-line source signature of a def/class/assignment, truncated to ``limit`` chars."""
    if isinstance(node, _FUNC_TYPES):
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        text = f"{prefix} {node.name}({ast.unparse(node.args)})"
        if node.returns is not None:
            text += f" -> {ast.unparse(node.returns)}"
    elif isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases] + [ast.unparse(k) for k in node.keywords]
        text = f"class {node.name}" + (f"({', '.join(bases)})" if bases else "")
    else:
        text = ast.unparse(node).splitlines()[0]
    return text if len(text) <= limit else text[: limit - 3] + "..."


def analyze_symbol(info: ModuleInfo, name: str, node: ast.stmt, rs: Resolver,
                   include_methods: bool = True) -> list[ApiItem]:
    """ApiItems for one public top-level symbol (and its public methods / nested classes)."""
    if isinstance(node, _FUNC_TYPES):
        return _item(info, name, "function", node, function_reasons(node, rs))
    if isinstance(node, ast.ClassDef):
        return _class_items(info, name, node, rs, include_methods)
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        return _item(info, name, "variable", node, variable_reasons(node, rs))
    return []


def _class_items(info: ModuleInfo, qual: str, cls: ast.ClassDef, rs: Resolver,
                 include_methods: bool) -> list[ApiItem]:
    items = _item(info, qual, "class", cls, class_reasons(cls, rs))
    if not include_methods:
        return items
    for node in cls.body:
        if isinstance(node, _FUNC_TYPES) and (not node.name.startswith("_") or node.name in PUBLIC_DUNDERS):
            items += _item(info, f"{qual}.{node.name}", "method", node, function_reasons(node, rs))
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            items += _class_items(info, f"{qual}.{node.name}", node, rs, include_methods)
    return items


def _item(info: ModuleInfo, qual: str, kind: str, node: ast.stmt, reasons: list[Reason]) -> list[ApiItem]:
    if not reasons:
        return []
    return [ApiItem(symbol=f"{info.name}.{qual}" if info.name else qual, module=info.name, qualname=qual,
                    kind=kind, path=info.path, line=node.lineno, signature=signature(node), reasons=reasons)]
