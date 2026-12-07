"""AST complexity metrics for every function of a Python source file (helper of ``complexity``).

``measure_source`` parses a file once and returns one :class:`FunctionMetrics` per
``def`` / ``async def`` (methods and nested functions included). Each function is
measured on its own body only: a nested ``def`` or ``class`` is a separate unit and
does not inflate its parent. Lambdas and comprehensions stay part of the function
that contains them.

Metrics:
    cyclomatic   McCabe complexity: 1 + decision points (if/elif, ternaries, loops,
                 loop ``else``, except handlers, ``assert``, ``match`` cases other
                 than a bare ``case _``, comprehension ``for``/``if`` clauses, and
                 each extra operand of ``and`` / ``or``)
    nesting      deepest stack of compound statements (if/for/while/with/try/match);
                 an ``elif`` chain counts as one level
    length       source lines of the ``def`` (decorators excluded)
    params       parameters, ``*args``/``**kwargs`` included, ``self``/``cls`` excluded
                 for methods
    n_try        ``try`` statements; ``n_except`` their ``except`` handlers
    n_returns    ``return`` statements
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import Any

FuncNode = ast.FunctionDef | ast.AsyncFunctionDef
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.Match)
_SIMPLE_DECISIONS = (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.Assert)


@dataclass
class FunctionMetrics:
    """Complexity of one function; ``qualname`` is dotted (``Class.method.inner``)."""
    qualname: str
    kind: str          # "function" | "method"
    start_line: int    # line of the ``def`` keyword
    end_line: int
    cyclomatic: int
    nesting: int
    length: int
    params: int
    n_try: int
    n_except: int
    n_returns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def contains(self, line: int) -> bool:
        return self.start_line <= line <= self.end_line


def _own_nodes(func: FuncNode) -> list[ast.AST]:
    """Every node in ``func``'s body, not descending into nested functions or classes."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = [*func.body]
    while stack:
        node = stack.pop()
        out.append(node)
        if isinstance(node, _SCOPES):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return out


def _decisions(node: ast.AST) -> int:
    if isinstance(node, _SIMPLE_DECISIONS):
        loop_else = isinstance(node, (ast.For, ast.AsyncFor, ast.While)) and bool(node.orelse)
        return 1 + int(loop_else)
    if isinstance(node, ast.BoolOp):
        return len(node.values) - 1
    if isinstance(node, ast.comprehension):
        return 1 + len(node.ifs)
    if isinstance(node, ast.match_case):
        wildcard = isinstance(node.pattern, ast.MatchAs) and node.pattern.pattern is None and node.guard is None
        return 0 if wildcard else 1
    return 0


def _is_elif(parent: ast.AST, child: ast.stmt) -> bool:
    return isinstance(parent, ast.If) and len(parent.orelse) == 1 and parent.orelse[0] is child \
        and isinstance(child, ast.If)


def _child_blocks(node: ast.AST) -> list[list[ast.stmt]]:
    blocks: list[list[ast.stmt]] = []
    for name in ("body", "orelse", "finalbody"):
        stmts = getattr(node, name, None)
        if isinstance(stmts, list):
            blocks.append(stmts)
    for handler in getattr(node, "handlers", []) or []:
        blocks.append(handler.body)
    for case in getattr(node, "cases", []) or []:
        blocks.append(case.body)
    return blocks


def nesting(stmts: list[ast.stmt], parent: ast.AST | None = None, depth: int = 0) -> int:
    """Deepest compound-statement nesting under ``stmts`` (nested defs/classes are skipped)."""
    deepest = depth
    for stmt in stmts:
        if isinstance(stmt, _SCOPES) or not isinstance(stmt, _BLOCKS):
            continue
        level = depth if parent is not None and _is_elif(parent, stmt) else depth + 1
        deepest = max(deepest, level)
        for block in _child_blocks(stmt):
            deepest = max(deepest, nesting(block, stmt, level))
    return deepest


def count_params(func: FuncNode, is_method: bool) -> int:
    a = func.args
    names = [p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
    names += [p.arg for p in (a.vararg, a.kwarg) if p is not None]
    if is_method and names and names[0] in ("self", "cls") and (a.posonlyargs or a.args):
        names = names[1:]
    return len(names)


def measure(func: FuncNode, qualname: str, is_method: bool) -> FunctionMetrics:
    own = _own_nodes(func)
    end = getattr(func, "end_lineno", None) or func.lineno
    return FunctionMetrics(
        qualname=qualname,
        kind="method" if is_method else "function",
        start_line=func.lineno,
        end_line=end,
        cyclomatic=1 + sum(_decisions(n) for n in own),
        nesting=nesting(func.body),
        length=end - func.lineno + 1,
        params=count_params(func, is_method),
        n_try=sum(isinstance(n, (ast.Try, ast.TryStar)) for n in own),
        n_except=sum(isinstance(n, ast.ExceptHandler) for n in own),
        n_returns=sum(isinstance(n, ast.Return) for n in own),
    )


def _walk(node: ast.AST, prefix: str, in_class: bool, out: list[FunctionMetrics]) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qual = f"{prefix}{child.name}"
            out.append(measure(child, qual, in_class))
            _walk(child, f"{qual}.", False, out)
        elif isinstance(child, ast.ClassDef):
            _walk(child, f"{prefix}{child.name}.", True, out)
        else:
            _walk(child, prefix, in_class, out)


def measure_source(source: str, filename: str = "<unknown>") -> list[FunctionMetrics]:
    """Metrics of every function in ``source``; raises ``SyntaxError`` if it does not parse."""
    tree = ast.parse(source, filename=filename)
    out: list[FunctionMetrics] = []
    _walk(tree, "", False, out)
    return sorted(out, key=lambda m: (m.start_line, m.qualname))


def innermost(functions: list[FunctionMetrics], line: int) -> FunctionMetrics | None:
    """The smallest function whose span contains ``line`` (``None`` = module level)."""
    hits = [f for f in functions if f.contains(line)]
    return min(hits, key=lambda f: (f.length, -f.start_line)) if hits else None
