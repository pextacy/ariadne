"""AST visitor behind ``ariadne usage``: how each ``source_api`` symbol is used in one Python file.

``scan_usage(text, rel, entries)`` returns ``Use`` records with one ``kind`` each:

* ``import``     -- ``import x.y`` / ``from x import y`` (with or without ``as``) naming the symbol;
* ``call``       -- the symbol is called: ``requests.get(...)``, ``Session()``;
* ``isinstance`` -- a class test: second argument of ``isinstance`` / ``issubclass`` (tuples too);
* ``except``     -- an ``except`` clause type (tuples too);
* ``annotation`` -- argument, return and variable annotations;
* ``subclass``   -- a class base: ``class MySession(requests.Session)``;
* ``attribute``  -- any other load of the symbol (passed as a value, ``requests.get.__name__``).

Names are resolved per file through imports and aliases (the binding rules of the ``residue`` scanner),
relative imports are ignored, and only the outermost matching attribute chain of an expression counts.
Instances are not tracked (``s = requests.Session(); s.get()`` is one ``call`` of ``Session``).
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import Any

KINDS = ("call", "attribute", "import", "isinstance", "except", "annotation", "subclass")
_CLASS_TESTS = ("isinstance", "issubclass")


@dataclass(frozen=True)
class Use:
    path: str
    line: int
    col: int
    kind: str
    symbol: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Visitor(ast.NodeVisitor):
    def __init__(self, bind: dict[str, str], entries: list[str]):
        self.bind, self.entries = bind, entries
        self.hits: list[tuple[int, int, str, str]] = []
        self._ctx: str | None = None

    def _entry(self, node: ast.expr) -> str | None:
        from ariadne.features._residue_scan_ast import _raw_chain, matched_entry

        raw = _raw_chain(node)
        if raw is None:
            return None
        head, _, rest = raw.partition(".")
        if head not in self.bind:
            return None
        return matched_entry(self.bind[head] + ("." + rest if rest else ""), self.entries)

    def _within(self, ctx: str, node: ast.AST | None) -> None:
        if node is None:
            return
        outer, self._ctx = self._ctx, ctx
        try:
            for part in (node.elts if isinstance(node, ast.Tuple) and ctx != "annotation" else [node]):
                self.visit(part)
        finally:
            self._ctx = outer

    def _chain(self, node: ast.Attribute | ast.Name, kind: str | None = None) -> bool:
        if not isinstance(node.ctx, ast.Load):
            return False
        entry = self._entry(node)
        if entry:
            self.hits.append((node.lineno, node.col_offset, kind or self._ctx or "attribute", entry))
        return entry is not None

    def visit_Import(self, node: ast.Import) -> None:
        from ariadne.features._residue_scan_ast import matched_entry

        for a in node.names:
            entry = matched_entry(a.name, self.entries)
            if entry:
                self.hits.append((node.lineno, node.col_offset, "import", entry))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        from ariadne.features._residue_scan_ast import matched_entry

        if node.level or not node.module:
            return
        for a in node.names:
            if a.name == "*":
                continue
            entry = matched_entry(f"{node.module}.{a.name}", self.entries)
            if entry:
                self.hits.append((node.lineno, node.col_offset, "import", entry))

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for d in node.decorator_list:
            self.visit(d)
        for base in node.bases:
            self._within("subclass", base)
        for kw in node.keywords:
            self.visit(kw.value)
        for stmt in node.body:
            self.visit(stmt)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for d in node.decorator_list:
            self.visit(d)
        a = node.args
        for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]:
            if arg is not None:
                self._within("annotation", arg.annotation)
        for default in [*a.defaults, *(d for d in a.kw_defaults if d is not None)]:
            self.visit(default)
        self._within("annotation", node.returns)
        for stmt in node.body:
            self.visit(stmt)

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._within("annotation", node.annotation)
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._within("except", node.type)
        for stmt in node.body:
            self.visit(stmt)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        from ariadne.features._residue_scan_ast import _raw_chain

        if _raw_chain(node) is None or not self._chain(node):
            self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self._chain(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in _CLASS_TESTS and func.id not in self.bind and len(node.args) >= 2:
            self.visit(node.args[0])
            self._within("isinstance", node.args[1])
            for rest in [*node.args[2:], *(k.value for k in node.keywords)]:
                self.visit(rest)
            return
        if not (isinstance(func, (ast.Attribute, ast.Name)) and self._ctx is None and self._chain(func, "call")):
            self.visit(func)
        for arg in [*node.args, *(k.value for k in node.keywords)]:
            self.visit(arg)


def scan_usage(text: str, rel: str, entries: list[str]) -> list[Use]:
    """Every use of ``entries`` in one file; raises SyntaxError/ValueError when it does not parse."""
    from ariadne.features._residue_scan_ast import _bindings

    tree = ast.parse(text, filename=rel)
    visitor = _Visitor(_bindings(tree, entries), entries)
    visitor.visit(tree)
    return sorted({Use(rel, ln, col, kind, sym) for ln, col, kind, sym in visitor.hits},
                  key=lambda u: (u.line, u.col, u.kind, u.symbol))
