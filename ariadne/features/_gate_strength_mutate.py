"""Mutant construction for ``gate-strength``: break the code at one site line, keep the file compiling.

Two operators:

* ``raise`` -- the statement at the site is replaced by ``raise NotImplementedError(...)``.
  A simple statement (assignment, call, return, import) is replaced in place; a compound
  statement header (``if``/``with``/``for``/``while``/``try``) gets the raise inserted just
  before it (``elif`` headers: as the first line of their body); a ``def``/``class`` header
  (decorators, default arguments, base classes) and an ``except`` clause get the raise as the
  first line of their body, so the function / class body / error handler blows up when used.
* ``none`` -- the outermost call that starts on the site line is replaced by ``None`` (a "wrong
  return": the result silently disappears). Lines without a call fall back to ``raise``.

Every mutant is checked with ``compile`` before it is used; anything that cannot be mutated
cleanly comes back as a :class:`Skip` with a reason instead of raising.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

from ariadne.eval.groundtruth import statement_span

OPERATORS = ("raise", "none")
RAISE_TEXT = 'raise NotImplementedError("ariadne gate-strength mutant")'
RELOCATE_WINDOW = 10

_COMPOUND = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.Match, ast.TryStar)
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@dataclass
class Mutant:
    """A mutated copy of one file."""
    path: str
    source: str             # the full mutated file text
    kind: str               # "replace-statement" | "raise-before" | "raise-in-body" | "call-to-none"
    operator: str           # the operator actually applied ("raise" or "none")
    scope: str              # "function" | "class" | "module": where the mutated code runs
    start_line: int         # first original line touched
    end_line: int           # last original line touched
    line: int               # the site line actually used (after relocation)
    description: str

    def summary(self) -> dict[str, Any]:
        return {"kind": self.kind, "operator": self.operator, "scope": self.scope,
                "lines": [self.start_line, self.end_line], "description": self.description}


@dataclass
class Skip:
    """Why a site has no mutant."""
    reason: str


@dataclass
class _Node:
    node: ast.AST
    parent: ast.AST | None
    depth: int


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def locate_line(lines: list[str], line: int, snippet: str) -> int | None:
    """The 1-based line holding the site: ``line`` if its text matches the snippet's first line,
    else the nearest line within ``RELOCATE_WINDOW`` that does; ``None`` if the file drifted."""
    first = next((s.strip() for s in snippet.splitlines() if s.strip()), "")
    if not 1 <= line <= len(lines) + RELOCATE_WINDOW:
        return None
    if not first:
        return line if line <= len(lines) else None
    for delta in range(RELOCATE_WINDOW + 1):
        for cand in ((line,) if delta == 0 else (line - delta, line + delta)):
            if 1 <= cand <= len(lines) and _matches(lines[cand - 1], first):
                return cand
    return None


def _matches(text: str, first: str) -> bool:
    body = text.strip()
    return bool(body) and first in body


def _walk(tree: ast.Module) -> list[_Node]:
    out: list[_Node] = []
    stack: list[tuple[ast.AST, ast.AST | None, int]] = [(tree, None, 0)]
    while stack:
        node, parent, depth = stack.pop()
        out.append(_Node(node, parent, depth))
        stack.extend((child, node, depth + 1) for child in ast.iter_child_nodes(node))
    return out


def _target(nodes: list[_Node], line: int) -> _Node | None:
    """The innermost statement (or ``except`` clause) whose own lines include ``line``."""
    best: _Node | None = None
    for n in nodes:
        if not isinstance(n.node, (ast.stmt, ast.ExceptHandler)):
            continue
        start, end = statement_span(n.node)  # type: ignore[arg-type]
        if start <= line <= end and (best is None or n.depth > best.depth):
            best = n
    return best


def _scope(chain: list[ast.AST]) -> str:
    for anc in reversed(chain):
        if isinstance(anc, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return "function"
        if isinstance(anc, ast.ClassDef):
            return "class"
    return "module"


def _ancestors(nodes: list[_Node], target: ast.AST) -> list[ast.AST]:
    parents = {id(n.node): n.parent for n in nodes}
    chain: list[ast.AST] = []
    cur = parents.get(id(target))
    while cur is not None:
        chain.append(cur)
        cur = parents.get(id(cur))
    return list(reversed(chain))


def _shares_line_with_code_before(lines: list[str], node: ast.AST) -> bool:
    """True if something other than indentation precedes ``node`` on its first line (``a; b``, ``if x: b``)."""
    raw = lines[node.lineno - 1].encode()  # type: ignore[attr-defined]
    return bool(raw[: node.col_offset].strip())  # type: ignore[attr-defined]


def _insert_before(lines: list[str], lineno: int, indent: str) -> list[str]:
    return [*lines[: lineno - 1], f"{indent}{RAISE_TEXT}\n", *lines[lineno - 1:]]


def _body_insert(lines: list[str], owner: ast.AST) -> tuple[list[str], int] | Skip:
    body = getattr(owner, "body", None)
    if not body:
        return Skip("block has no body to break")
    first = body[0]
    header_end = statement_span(owner)[1]  # type: ignore[arg-type]
    if first.lineno <= header_end:
        return Skip("one-line block: body shares the header line")
    return _insert_before(lines, first.lineno, _indent(lines[first.lineno - 1])), first.lineno


def _raise_mutant(lines: list[str], nodes: list[_Node], target: _Node, path: str, line: int) -> Mutant | Skip:
    node = target.node
    while (isinstance(node, ast.stmt) and _shares_line_with_code_before(lines, node)
           and target.parent is not None and not isinstance(target.parent, ast.Module)):
        parent = next((n for n in nodes if n.node is target.parent), None)
        if parent is None:
            break
        target, node = parent, parent.node
    if not isinstance(node, (ast.stmt, ast.ExceptHandler)):
        return Skip(f"line {line} sits in a one-line {type(node).__name__} clause")
    start, _ = statement_span(node)
    chain = _ancestors(nodes, node)
    scope = _scope(chain)
    is_elif = (isinstance(node, ast.If) and lines[node.lineno - 1].lstrip().startswith("elif"))
    if isinstance(node, (ast.ExceptHandler, *_DEFS)) or is_elif:
        res = _body_insert(lines, node)
        if isinstance(res, Skip):
            return res
        new, at = res
        inner = "function" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else (
            "class" if isinstance(node, ast.ClassDef) else scope)
        what = {ast.ExceptHandler: "except clause", ast.ClassDef: "class body"}.get(type(node), "block")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            what = f"function {node.name}()"
        return Mutant(path, "".join(new), "raise-in-body", "raise", inner, start, at, line,
                      f"raise NotImplementedError at the start of the {what} (line {at})")
    if isinstance(node, _COMPOUND):
        new = _insert_before(lines, start, _indent(lines[start - 1]))
        return Mutant(path, "".join(new), "raise-before", "raise", scope, start, start, line,
                      f"raise NotImplementedError before the {type(node).__name__.lower()} statement at line {start}")
    first_line = node.lineno  # type: ignore[attr-defined]
    last_line = node.end_lineno or first_line  # type: ignore[attr-defined]
    new = [*lines[: first_line - 1], f"{_indent(lines[first_line - 1])}{RAISE_TEXT}\n", *lines[last_line:]]
    return Mutant(path, "".join(new), "replace-statement", "raise", scope, first_line, last_line, line,
                  f"statement at lines {first_line}-{last_line} replaced by raise NotImplementedError")


def _outermost_call(tree: ast.Module, line: int) -> ast.Call | None:
    best: ast.Call | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.lineno == line and node.end_lineno is not None:
            size = (node.end_lineno - node.lineno, node.end_col_offset or 0)
            if best is None or (node.col_offset < best.col_offset) or (
                    node.col_offset == best.col_offset
                    and size > (best.end_lineno - best.lineno, best.end_col_offset or 0)):  # type: ignore[operator]
                best = node
    return best


def _none_mutant(lines: list[str], tree: ast.Module, nodes: list[_Node], path: str, line: int) -> Mutant | None:
    call = _outermost_call(tree, line)
    if call is None or call.end_lineno is None or call.end_col_offset is None:
        return None
    first = lines[call.lineno - 1].encode()
    last = lines[call.end_lineno - 1].encode()
    replaced = first[: call.col_offset] + b"None" + last[call.end_col_offset:]
    new = [*lines[: call.lineno - 1], replaced.decode(), *lines[call.end_lineno:]]
    return Mutant(path, "".join(new), "call-to-none", "none", _scope(_ancestors(nodes, call)),
                  call.lineno, call.end_lineno, line,
                  f"call at lines {call.lineno}-{call.end_lineno} replaced by None")


def build_mutant(path: str, source: str, line: int, snippet: str = "", operator: str = "raise") -> Mutant | Skip:
    """Mutate ``source`` (the text of ``path``) at ``line``; a :class:`Skip` explains a site that cannot be."""
    if operator not in OPERATORS:
        raise ValueError(f"unknown mutation operator {operator!r}; expected one of {', '.join(OPERATORS)}")
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as e:
        return Skip(f"file does not parse: {type(e).__name__}: {e}")
    lines = source.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    found = locate_line(lines, line, snippet)
    if found is None:
        return Skip(f"stale site: line {line} no longer holds the site snippet")
    nodes = _walk(tree)
    mutant: Mutant | Skip | None = None
    if operator == "none":
        mutant = _none_mutant(lines, tree, nodes, path, found)
    if mutant is None:
        target = _target(nodes, found)
        if target is None:
            return Skip(f"no statement at line {found} (comment, blank line or docstring continuation)")
        mutant = _raise_mutant(lines, nodes, target, path, found)
    if isinstance(mutant, Mutant):
        try:
            compile(mutant.source, path, "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as e:
            return Skip(f"mutant does not compile: {type(e).__name__}: {e}")
    return mutant
