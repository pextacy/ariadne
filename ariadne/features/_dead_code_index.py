"""Cross-module reference index behind ``ariadne dead-code``.

``build_index(files)`` reads every parsed file once and records

* the top-level definitions (functions, classes) and module-level import bindings of each module;
* precise references: names loaded in the module (outside the definition itself), ``from M import n``
  (relative imports resolved, ``*`` imports expanded), ``mod.n`` through an imported internal module,
  and ``__all__`` exports;
* weak references: attribute names (``obj.n``) and identifiers inside string literals anywhere (dynamic
  ``getattr``, string annotations, registries), which make a finding uncertain rather than clear it.

Module names come from the file path (``pkg/sub/mod.py`` -> ``pkg.sub.mod``; a leading ``src/`` is also
dropped so ``src`` layouts resolve).
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

from ariadne.features._shared import module_name

_IDENT = re.compile(r"[A-Za-z_]\w*")


@dataclass
class Definition:
    module: str
    path: str
    name: str
    kind: str                      # "function" | "class" | "import"
    line: int
    end_line: int
    node: ast.AST | None = None
    decorators: list[str] = field(default_factory=list)
    target: str = ""               # imports: the dotted path the binding refers to
    guarded: bool = False          # imports: inside try/except or ``if`` (optional / TYPE_CHECKING import)


@dataclass
class ModuleInfo:
    name: str
    path: str
    is_init: bool
    is_test: bool
    defs: list[Definition] = field(default_factory=list)
    loads: dict[str, set[str]] = field(default_factory=dict)   # name -> enclosing top-level def names ("" = module)
    exports: set[str] = field(default_factory=set)              # __all__
    strings: set[str] = field(default_factory=set)              # identifiers seen in string literals


@dataclass
class Index:
    modules: dict[str, ModuleInfo] = field(default_factory=dict)
    by_path: dict[str, ModuleInfo] = field(default_factory=dict)
    precise: set[tuple[str, str]] = field(default_factory=set)  # (module, name) referenced from elsewhere
    star_from: set[str] = field(default_factory=set)            # modules star-imported somewhere
    attrs: set[str] = field(default_factory=set)
    strings: set[str] = field(default_factory=set)


def raw_chain(node: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id, *reversed(parts)])
    return None


def decorator_name(node: ast.expr) -> str:
    return raw_chain(node.func if isinstance(node, ast.Call) else node) or ast.unparse(node)


def _resolve_from(mod: ModuleInfo, node: ast.ImportFrom) -> str:
    if not node.level:
        return node.module or ""
    pkg = mod.name.split(".") if mod.is_init else mod.name.split(".")[:-1]
    base = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
    return ".".join([*base, *([node.module] if node.module else [])])


def _module_level(tree: ast.Module) -> list[tuple[ast.stmt, bool]]:
    """Module-level statements (descending into if/try/with blocks), flagged when guarded."""
    out: list[tuple[ast.stmt, bool]] = []

    def walk(stmts: list[ast.stmt], guarded: bool) -> None:
        for s in stmts:
            out.append((s, guarded))
            if isinstance(s, ast.If):
                walk(s.body, True)
                walk(s.orelse, True)
            elif isinstance(s, (ast.Try, ast.TryStar)):
                walk(s.body, True)
                for h in s.handlers:
                    walk(h.body, True)
                walk(s.orelse, True)
                walk(s.finalbody, guarded)
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                walk(s.body, guarded)

    walk(tree.body, False)
    return out


def _all_names(node: ast.stmt) -> list[str]:
    target_ok = (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__"
                                                      for t in node.targets)) or \
                (isinstance(node, (ast.AugAssign, ast.AnnAssign)) and isinstance(node.target, ast.Name)
                 and node.target.id == "__all__")
    value = getattr(node, "value", None)
    if not target_ok or not isinstance(value, (ast.List, ast.Tuple)):
        return []
    return [e.value for e in value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]


def _collect_defs(mod: ModuleInfo, tree: ast.Module) -> None:
    for stmt, guarded in _module_level(tree):
        mod.exports.update(_all_names(stmt))
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            kind = "class" if isinstance(stmt, ast.ClassDef) else "function"
            mod.defs.append(Definition(mod.name, mod.path, stmt.name, kind, stmt.lineno,
                                       stmt.end_lineno or stmt.lineno, stmt,
                                       [decorator_name(d) for d in stmt.decorator_list]))
        elif isinstance(stmt, ast.Import):
            for a in stmt.names:
                if a.asname == a.name:      # `import x as x`: explicit re-export
                    continue
                bound = a.asname or a.name.split(".", 1)[0]
                mod.defs.append(Definition(mod.name, mod.path, bound, "import", stmt.lineno,
                                           stmt.end_lineno or stmt.lineno, target=a.name,
                                           guarded=guarded))
        elif isinstance(stmt, ast.ImportFrom) and stmt.module != "__future__":
            src = _resolve_from(mod, stmt)
            for a in stmt.names:
                if a.name == "*" or a.asname == a.name:
                    continue
                mod.defs.append(Definition(mod.name, mod.path, a.asname or a.name, "import", stmt.lineno,
                                           stmt.end_lineno or stmt.lineno, target=f"{src}.{a.name}",
                                           guarded=guarded))


def _collect_refs(mod: ModuleInfo, tree: ast.Module, index: Index, module_alias: dict[str, str]) -> None:
    """Loads, attribute names, strings and cross-module references of one module."""
    top_of: dict[int, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for n in ast.walk(stmt):
                top_of[id(n)] = stmt.name
            for d in stmt.decorator_list:           # decorators run at module level
                for n in ast.walk(d):
                    top_of.pop(id(n), None)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            mod.loads.setdefault(node.id, set()).add(top_of.get(id(node), ""))
        elif isinstance(node, ast.Attribute):
            index.attrs.add(node.attr)
            chain = raw_chain(node)
            if chain:
                head, _, rest = chain.partition(".")
                if head in module_alias:
                    _module_attr_ref(f"{module_alias[head]}.{rest}", index)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 2000:
            mod.strings.update(_IDENT.findall(node.value))
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            src = _resolve_from(mod, node)
            for a in node.names:
                if a.name == "*":
                    index.star_from.add(src)
                else:
                    index.precise.add((src, a.name))
    index.strings |= mod.strings


def _module_attr_ref(dotted: str, index: Index) -> None:
    """``pkg.mod.name`` through an imported module: the longest known module prefix references ``name``."""
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:cut])
        if prefix in index.modules:
            index.precise.add((prefix, parts[cut]))
            return


def _module_aliases(tree: ast.Module, index: Index) -> dict[str, str]:
    """Local names bound to internal modules by ``import pkg.mod [as m]`` (and ``from pkg import mod``)."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    out[a.asname] = a.name
                else:
                    out[a.name.split(".", 1)[0]] = a.name.split(".", 1)[0]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                full = f"{node.module}.{a.name}"
                if full in index.modules:
                    out[a.asname or a.name] = full
    return out


def build_index(files: list[Any]) -> Index:
    index = Index()
    trees: list[tuple[ModuleInfo, ast.Module]] = []
    for pf in files:
        name = module_name(pf.rel)
        mod = ModuleInfo(name, pf.rel, pf.rel.endswith("__init__.py"), pf.is_test)
        index.modules[name] = mod
        if name.startswith("src."):
            index.modules.setdefault(name[4:], mod)
        index.by_path[pf.rel] = mod
        trees.append((mod, pf.tree))
    for mod, tree in trees:
        _collect_defs(mod, tree)
    for mod, tree in trees:
        _collect_refs(mod, tree, index, _module_aliases(tree, index))
    for key in list(index.precise):     # `src.pkg.mod` and `pkg.mod` name the same module
        m = index.modules.get(key[0])
        if m is not None:
            index.precise.add((m.name, key[1]))
    return index
