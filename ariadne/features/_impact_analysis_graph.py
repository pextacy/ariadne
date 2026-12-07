"""Lightweight intra-repo Python call graph for ``ariadne impact`` (stdlib ``ast`` only).

Nodes are functions and methods (``pkg.mod:Class.method``, ``pkg.mod:outer.inner``) plus one
``pkg.mod:<module>`` node per file for module-level code. Edges point caller -> callee and
carry how they were resolved, most to least certain:

  ``local``   a nested function called by name inside its parent
  ``module``  a function or class (its ``__init__``) of the same module called by name
  ``import``  a name bound by ``import``/``from ... import`` (re-exports are followed)
  ``self``    ``self.m()`` / ``cls.m()`` / ``super().m()`` resolved through the class and its bases
  ``class``   ``Class.m()`` or ``obj.m()`` where ``obj = Class(...)`` / ``self.obj = Class(...)``
  ``ref``     a resolved function passed as a value (callbacks, handlers), not called
  ``name``    ``obj.m()`` with an unknown receiver, matched by method name when at most
              ``max_ambiguous`` methods in the repo carry that name (heuristic)

Nothing is imported or executed; files that fail to parse are reported and skipped.
"""
from __future__ import annotations

import ast
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ariadne.features._shared import module_name

EXCLUDE_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "env", "node_modules", "__pycache__", "build", "dist", ".tox",
     ".mypy_cache", ".pytest_cache", "site-packages"}
)
EDGE_KINDS = ("local", "module", "import", "self", "class", "ref", "name")
MODULE_SYMBOL = "<module>"
_MAX_REEXPORT_HOPS = 6
_SOURCE_ROOTS = frozenset({"src", "lib", "python"})


@dataclass
class FuncNode:
    """One function, method or module body."""
    id: str                 # "pkg.mod:Class.method"
    module: str             # "pkg.mod"
    path: str               # repo-relative posix path
    qualname: str           # "Class.method" or "<module>"
    name: str               # "method"
    cls: str | None         # qualname of the enclosing class, if a method
    start: int              # first line (first decorator)
    end: int                # last line
    is_test_file: bool = False

    @property
    def is_module(self) -> bool:
        return self.qualname == MODULE_SYMBOL

    @property
    def is_test(self) -> bool:
        """A pytest/unittest test function: ``test*`` in a test file."""
        return self.is_test_file and not self.is_module and self.name.startswith("test")

    @property
    def is_public(self) -> bool:
        """Public API: no private component in module path or qualname, not a test file."""
        if self.is_test_file or self.is_module:
            return False
        parts = self.module.split(".") + self.qualname.split(".")
        return not any(p.startswith("_") and not (p.startswith("__") and p.endswith("__")) for p in parts)


@dataclass
class ClassInfo:
    qualname: str
    module: str
    bases: list[ast.expr]
    methods: dict[str, str] = field(default_factory=dict)        # method name -> node id
    attr_types: dict[str, str] = field(default_factory=dict)     # self.attr -> class key


@dataclass
class ModuleInfo:
    name: str
    path: str
    tree: ast.Module
    is_test_file: bool
    functions: dict[str, str] = field(default_factory=dict)      # top-level function name -> node id
    classes: dict[str, str] = field(default_factory=dict)        # top-level class name -> class key
    imports: dict[str, tuple[str, str | None]] = field(default_factory=dict)  # local -> (module, attr|None)


@dataclass
class CallGraph:
    """Function nodes, caller->callee edges (with kinds) and per-file line lookup."""
    nodes: dict[str, FuncNode] = field(default_factory=dict)
    callees: dict[str, dict[str, str]] = field(default_factory=lambda: defaultdict(dict))
    callers: dict[str, dict[str, str]] = field(default_factory=lambda: defaultdict(dict))
    by_path: dict[str, list[FuncNode]] = field(default_factory=lambda: defaultdict(list))
    parse_errors: list[dict[str, str]] = field(default_factory=list)
    n_files: int = 0

    def add_edge(self, caller: str, callee: str, kind: str) -> None:
        """Record ``caller -> callee``; the most certain kind wins when seen twice."""
        if caller == callee:
            return
        old = self.callees[caller].get(callee)
        if old is None or EDGE_KINDS.index(kind) < EDGE_KINDS.index(old):
            self.callees[caller][callee] = kind
            self.callers[callee][caller] = kind

    def enclosing(self, path: str, line: int) -> FuncNode | None:
        """Innermost function containing ``line`` of ``path``; the module node otherwise."""
        best: FuncNode | None = None
        for node in self.by_path.get(path, []):
            if node.start <= line <= node.end and (best is None or best.is_module
                                                   or node.end - node.start < best.end - best.start):
                best = node
        return best

    def stats(self) -> dict[str, object]:
        kinds: dict[str, int] = defaultdict(int)
        for targets in self.callees.values():
            for kind in targets.values():
                kinds[kind] += 1
        return {
            "n_files": self.n_files,
            "n_functions": sum(1 for n in self.nodes.values() if not n.is_module),
            "n_tests": sum(1 for n in self.nodes.values() if n.is_test),
            "n_edges": sum(kinds.values()),
            "edges_by_kind": {k: kinds[k] for k in EDGE_KINDS if kinds.get(k)},
            "parse_errors": self.parse_errors,
        }


def is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    name = parts[-1]
    return (any(p in ("tests", "test", "testing") for p in parts[:-1]) or name.startswith("test_")
            or name.endswith("_test.py") or name == "conftest.py")


def iter_py_files(repo: Path, exclude: Iterable[str] = EXCLUDE_DIRS) -> Iterator[Path]:
    excluded = set(exclude)
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in excluded and not d.endswith(".egg-info")
                         and not (Path(root) / d / "pyvenv.cfg").is_file())
        for name in sorted(files):
            if name.endswith(".py"):
                yield Path(root) / name


def _span(node: ast.AST) -> tuple[int, int]:
    decos = getattr(node, "decorator_list", None) or []
    start = min([node.lineno] + [d.lineno for d in decos])  # type: ignore[attr-defined]
    return start, getattr(node, "end_lineno", None) or node.lineno  # type: ignore[attr-defined]


def _nested_statements(stmt: ast.stmt) -> Iterator[ast.stmt]:
    """Statements of the blocks of a compound statement (``if``/``try``/``with``/``for``...)."""
    for name in ("body", "orelse", "finalbody"):
        yield from (s for s in getattr(stmt, name, None) or [] if isinstance(s, ast.stmt))
    for handler in getattr(stmt, "handlers", None) or []:
        yield from handler.body
    for case in getattr(stmt, "cases", None) or []:
        yield from case.body


def _resolve_relative(module: str, is_pkg: bool, level: int, target: str | None) -> str:
    base = module.split(".")
    if not is_pkg:
        base = base[:-1]
    if level > 1:
        base = base[: max(0, len(base) - (level - 1))]
    return ".".join([*base, target] if target else base)


class _Builder:
    def __init__(self, max_ambiguous: int):
        self.g = CallGraph()
        self.modules: dict[str, ModuleInfo] = {}
        self.classes: dict[str, ClassInfo] = {}           # "mod:Qual" -> info
        self.methods_by_name: dict[str, list[str]] = defaultdict(list)
        self.aliases: dict[str, ModuleInfo] = {}           # "pkg.mod" for "src/pkg/mod.py"
        self.max_ambiguous = max_ambiguous

    def load(self, repo: Path, exclude: Iterable[str]) -> None:
        for path in iter_py_files(repo, exclude):
            rel = path.relative_to(repo).as_posix()
            self.g.n_files += 1
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=rel)
            except (SyntaxError, ValueError, RecursionError, OSError) as e:
                self.g.parse_errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
                continue
            info = ModuleInfo(module_name(rel), rel, tree, is_test_path(rel))
            self.modules[info.name] = info
            head, _, rest = info.name.partition(".")
            if head in _SOURCE_ROOTS and rest:
                self.aliases.setdefault(rest, info)
            end = max((getattr(n, "end_lineno", 0) or 0 for n in tree.body), default=1)
            self._add_node(info, MODULE_SYMBOL, None, 1, max(end, 1))
            self._collect_imports(info)
            self._define(info, tree.body, prefix="", cls=None)

    def _add_node(self, info: ModuleInfo, qual: str, cls: str | None, start: int, end: int) -> str:
        nid = f"{info.name}:{qual}"
        node = FuncNode(nid, info.name, info.path, qual, qual.rsplit(".", 1)[-1], cls, start, end,
                        info.is_test_file)
        self.g.nodes[nid] = node
        self.g.by_path[info.path].append(node)
        return nid

    def _collect_imports(self, info: ModuleInfo) -> None:
        is_pkg = info.path.endswith("__init__.py")
        for node in ast.walk(info.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        info.imports[a.asname] = (a.name, None)
                    else:
                        top = a.name.split(".")[0]
                        info.imports.setdefault(top, (top, None))
            elif isinstance(node, ast.ImportFrom):
                mod = (_resolve_relative(info.name, is_pkg, node.level, node.module) if node.level
                       else node.module or "")
                for a in node.names:
                    if a.name != "*":
                        info.imports[a.asname or a.name] = (mod, a.name)

    def _define(self, info: ModuleInfo, body: list[ast.stmt], prefix: str, cls: str | None) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}{stmt.name}"
                nid = self._add_node(info, qual, cls, *_span(stmt))
                if cls is not None:
                    self.classes[f"{info.name}:{cls}"].methods[stmt.name] = nid
                    self.methods_by_name[stmt.name].append(nid)
                elif not prefix:
                    info.functions[stmt.name] = nid
                self._define(info, stmt.body, prefix=f"{qual}.", cls=None)
            elif isinstance(stmt, ast.ClassDef):
                qual = f"{prefix}{stmt.name}"
                self.classes[f"{info.name}:{qual}"] = ClassInfo(qual, info.name, list(stmt.bases))
                if not prefix:
                    info.classes[stmt.name] = f"{info.name}:{qual}"
                self._define(info, stmt.body, prefix=f"{qual}.", cls=qual)
            else:  # defs nested in if/try/with/for blocks keep the enclosing prefix
                self._define(info, list(_nested_statements(stmt)), prefix, cls)

    def find_module(self, name: str) -> ModuleInfo | None:
        return self.modules.get(name) or self.aliases.get(name)

    def symbol(self, module: str, name: str, hops: int = 0) -> tuple[str, str] | None:
        """``("func", node id)`` / ``("class", class key)`` / ``("module", name)`` for module.name."""
        info = self.find_module(module)
        if info is None or hops > _MAX_REEXPORT_HOPS:
            return None
        if name in info.functions:
            return "func", info.functions[name]
        if name in info.classes:
            return "class", info.classes[name]
        if name in info.imports:
            return self._imported(info.imports[name], hops + 1)
        sub = self.find_module(f"{info.name}.{name}")
        return ("module", sub.name) if sub else None

    def _imported(self, target: tuple[str, str | None], hops: int = 0) -> tuple[str, str] | None:
        mod, attr = target
        if attr is None:
            info = self.find_module(mod)
            return ("module", info.name) if info else None
        return self.symbol(mod, attr, hops)

    def class_method(self, key: str, method: str, seen: set[str] | None = None) -> str | None:
        """``method`` on class ``key`` or the first base (depth-first) that defines it."""
        seen = set() if seen is None else seen
        info = self.classes.get(key)
        if info is None or key in seen:
            return None
        seen.add(key)
        if method in info.methods:
            return info.methods[method]
        return self.base_method(key, method, seen)

    def base_method(self, key: str, method: str, seen: set[str] | None = None) -> str | None:
        """``method`` as found on the bases of class ``key`` (what ``super().method`` reaches)."""
        info = self.classes.get(key)
        if info is None:
            return None
        seen = {key} if seen is None else seen
        for base in info.bases:
            base_key = self.class_of_expr(base, self.modules[info.module])
            if base_key and (found := self.class_method(base_key, method, seen)):
                return found
        return None

    def class_of_expr(self, expr: ast.expr, info: ModuleInfo) -> str | None:
        """Class key that ``expr`` names (``Foo``, ``mod.Foo``), if it resolves in the repo."""
        if isinstance(expr, ast.Name):
            hit = self.resolve_name(expr.id, info)
        elif isinstance(expr, ast.Attribute):
            hit = self.resolve_attr_chain(expr, info)
        else:
            return None
        return hit[1] if hit and hit[0] == "class" else None

    def resolve_name(self, name: str, info: ModuleInfo) -> tuple[str, str] | None:
        """What a module-level name of ``info`` is bound to."""
        if name in info.functions:
            return "func", info.functions[name]
        if name in info.classes:
            return "class", info.classes[name]
        if name in info.imports:
            return self._imported(info.imports[name])
        return None

    def resolve_attr_chain(self, expr: ast.Attribute, info: ModuleInfo) -> tuple[str, str] | None:
        """``mod.sub.func`` / ``mod.Class`` through module bindings."""
        if isinstance(expr.value, ast.Name):
            base = self.resolve_name(expr.value.id, info)
        elif isinstance(expr.value, ast.Attribute):
            base = self.resolve_attr_chain(expr.value, info)
        else:
            return None
        if base and base[0] == "module":
            return self.symbol(base[1], expr.attr)
        if base and base[0] == "class":
            found = self.class_method(base[1], expr.attr)
            return ("func", found) if found else None
        return None

    def link(self) -> None:
        for collect_types in (True, False):
            for info in self.modules.values():
                _CallVisitor(self, info, collect_types=collect_types).visit(info.tree)


@dataclass
class _Scope:
    node_id: str                                   # function node calls are attributed to
    cls_key: str | None                            # class whose ``self`` is in scope
    local_types: dict[str, str] = field(default_factory=dict)   # var -> class key
    nested: dict[str, str] = field(default_factory=dict)        # nested def name -> node id


class _CallVisitor(ast.NodeVisitor):
    """Walks one module tracking the qualified name and the function scope of every node.

    With ``collect_types`` it only learns ``self.attr = Class(...)`` assignments, so that the
    call pass resolves ``self.attr.m()`` whatever the method order in the class body.
    """

    def __init__(self, b: _Builder, info: ModuleInfo, *, collect_types: bool):
        self.b, self.info, self.collect_types = b, info, collect_types
        self.qual: list[tuple[str, bool]] = []     # (name, is_class) from the module down
        self.scopes = [_Scope(f"{info.name}:{MODULE_SYMBOL}", None)]

    @property
    def scope(self) -> _Scope:
        return self.scopes[-1]

    def _qualname(self, name: str) -> str:
        return ".".join([*(q for q, _ in self.qual), name])

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expr in [*node.decorator_list, *node.bases, *node.keywords]:
            self.visit(expr)
        self.qual.append((node.name, True))
        for stmt in node.body:
            self.visit(stmt)
        self.qual.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for expr in [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]:
            if expr is not None:
                self.visit(expr)
        nid = f"{self.info.name}:{self._qualname(node.name)}"
        if self.qual and self.qual[-1][1]:
            cls_key: str | None = f"{self.info.name}:{'.'.join(q for q, _ in self.qual)}"
        else:
            cls_key = self.scope.cls_key       # nested functions keep the method's ``self``
            self.scope.nested[node.name] = nid
        self.qual.append((node.name, False))
        self.scopes.append(_Scope(nid, cls_key))
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()
        self.qual.pop()

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        if not isinstance(node.value, ast.Call):
            return
        key = self.b.class_of_expr(node.value.func, self.info)
        if key is None:
            return
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.scope.local_types[target.id] = key
            elif (self.collect_types and isinstance(target, ast.Attribute)
                  and isinstance(target.value, ast.Name) and target.value.id == "self"
                  and self.scope.cls_key in self.b.classes):
                self.b.classes[self.scope.cls_key].attr_types.setdefault(target.attr, key)

    def visit_Call(self, node: ast.Call) -> None:
        if not self.collect_types:
            for callee, kind in self._resolve_call(node.func):
                self.b.g.add_edge(self.scope.node_id, callee, kind)
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                if ref := self._resolve_ref(arg):
                    self.b.g.add_edge(self.scope.node_id, ref, "ref")
        self.generic_visit(node)

    def _resolve_call(self, func: ast.expr) -> list[tuple[str, str]]:
        if isinstance(func, ast.Name):
            hit = self._call_name(func.id)
            return [hit] if hit else []
        if isinstance(func, ast.Attribute):
            return self._call_attr(func)
        return []

    def _func_or_init(self, hit: tuple[str, str] | None, kind: str) -> tuple[str, str] | None:
        if hit is None:
            return None
        if hit[0] == "func":
            return hit[1], kind
        if hit[0] == "class":
            init = self.b.class_method(hit[1], "__init__")
            return (init, kind) if init else None
        return None

    def _call_name(self, name: str) -> tuple[str, str] | None:
        for scope in reversed(self.scopes[1:]):
            if name in scope.nested:
                return scope.nested[name], "local"
        if name in self.scope.local_types:
            return None  # calling an instance: __call__ is out of scope
        kind = "import" if name in self.info.imports and name not in self.info.functions \
            and name not in self.info.classes else "module"
        return self._func_or_init(self.b.resolve_name(name, self.info), kind)

    def _call_attr(self, func: ast.Attribute) -> list[tuple[str, str]]:
        recv, method, cls_key = func.value, func.attr, self.scope.cls_key
        if isinstance(recv, ast.Name) and recv.id in ("self", "cls") and cls_key:
            found = self.b.class_method(cls_key, method)
            return [(found, "self")] if found else []
        if isinstance(recv, ast.Call) and isinstance(recv.func, ast.Name) and recv.func.id == "super" and cls_key:
            found = self.b.base_method(cls_key, method)
            return [(found, "self")] if found else []
        receiver_cls = self._receiver_class(recv)
        if receiver_cls:
            found = self.b.class_method(receiver_cls, method)
            return [(found, "class")] if found else []
        chained = self._func_or_init(self.b.resolve_attr_chain(func, self.info), "import")
        if chained:
            return [chained]
        if self._is_module_ref(recv):
            return []  # attribute of a known (possibly external) module: not a method call
        return self._by_name(method)

    def _is_module_ref(self, recv: ast.expr) -> bool:
        return isinstance(recv, ast.Name) and recv.id in self.info.imports \
            and self.info.imports[recv.id][1] is None

    def _receiver_class(self, recv: ast.expr) -> str | None:
        if isinstance(recv, ast.Name) and recv.id in self.scope.local_types:
            return self.scope.local_types[recv.id]
        if (isinstance(recv, ast.Attribute) and isinstance(recv.value, ast.Name) and recv.value.id == "self"
                and self.scope.cls_key in self.b.classes):
            return self.b.classes[self.scope.cls_key].attr_types.get(recv.attr)
        return self.b.class_of_expr(recv, self.info)

    def _by_name(self, method: str) -> list[tuple[str, str]]:
        if method.startswith("__"):
            return []
        hits = self.b.methods_by_name.get(method, [])
        return [(h, "name") for h in hits] if 0 < len(hits) <= self.b.max_ambiguous else []

    def _resolve_ref(self, expr: ast.expr) -> str | None:
        """A function passed by value (``callback=handler``, ``map(self.fn, ...)``)."""
        if isinstance(expr, ast.Name):
            hit = self._call_name(expr.id)
            if hit and self.b.g.nodes[hit[0]].name != "__init__":
                return hit[0]
            return None
        if (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)
                and expr.value.id in ("self", "cls") and self.scope.cls_key):
            return self.b.class_method(self.scope.cls_key, expr.attr)
        return None


def build_call_graph(repo: Path, *, max_ambiguous: int = 1,
                     exclude: Iterable[str] = EXCLUDE_DIRS) -> CallGraph:
    """Parse every ``.py`` file under ``repo`` and link calls between its functions."""
    repo = Path(repo).resolve()
    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    b = _Builder(max(0, int(max_ambiguous)))
    b.load(repo, exclude)
    b.link()
    return b.g
