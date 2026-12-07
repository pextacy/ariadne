"""AST analysis and minimal text edits behind ``ariadne tidy-imports``.

``tidy_source(text, ...)`` parses one Python file, finds imports of the *source*
packages whose bound names are never used, finds *target* packages that are used as
``pkg.attr`` but never imported, and returns the edited text together with a record of
what was removed, kept (and why) and added. Edits are character-span replacements on
the original text, so everything the tool does not touch keeps its exact formatting.

Usage counts: ``Name`` loads/deletes anywhere in the file, names inside string
annotations and ``# type:`` comments, and strings listed in a module-level ``__all__``.
Imports are kept (never removed) when they carry ``# noqa`` / ``# noqa: F401``, are an
explicit re-export (``import x as x``), sit at module level of an ``__init__.py`` (a
package re-export, configurable), are star imports, or are guarded by
``try: ... except ImportError``.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

from ariadne.features._shared import is_type_checking as _is_type_checking

_NOQA_RE = re.compile(r"#\s*noqa(?::\s*(?P<codes>[A-Z]+[0-9]+(?:[,\s]+[A-Z]+[0-9]+)*))?", re.I)
_IMPORT_ERRORS = frozenset({"ImportError", "ModuleNotFoundError", "Exception", "BaseException"})


@dataclass
class TidyResult:
    """Outcome of tidying one file's text."""
    text: str
    removed: list[dict[str, Any]] = field(default_factory=list)
    kept: list[dict[str, Any]] = field(default_factory=list)
    added: list[dict[str, Any]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.removed or self.added)


@dataclass
class _Binding:
    """One name bound by one alias of a source-package import statement."""
    stmt: ast.Import | ast.ImportFrom
    alias: ast.alias
    index: int
    name: str
    module: str


class _Text:
    """Converts ast (line, utf-8 byte column) positions to offsets in a str."""

    def __init__(self, text: str):
        self.text = text
        self.lines = text.splitlines(keepends=True)
        self.starts = [0]
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line))

    def line_start(self, lineno: int) -> int:
        return self.starts[min(max(lineno, 1), len(self.starts)) - 1]

    def offset(self, lineno: int, col: int) -> int:
        line = self.lines[lineno - 1] if 0 < lineno <= len(self.lines) else ""
        return self.line_start(lineno) + len(line.encode("utf-8")[:col].decode("utf-8", "ignore"))

    def start(self, node: ast.AST) -> int:
        return self.offset(node.lineno, node.col_offset)  # type: ignore[attr-defined]

    def end(self, node: ast.AST) -> int:
        return self.offset(node.end_lineno, node.end_col_offset)  # type: ignore[attr-defined]

    def physical_lines(self, first: int, last: int) -> str:
        return "".join(self.lines[first - 1:last])

    def newline(self) -> str:
        return "\r\n" if "\r\n" in self.text else "\n"


def _top(name: str) -> str:
    return name.split(".", 1)[0]


def _names_in_expr_source(src: str, mode: str = "eval") -> set[str]:
    try:
        tree = ast.parse(src.strip(), mode=mode)
    except (SyntaxError, ValueError):
        return set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def _annotation_names(node: ast.AST | None) -> set[str]:
    """Names referenced by string constants inside an annotation (forward references)."""
    out: set[str] = set()
    if node is None:
        return out
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out |= _names_in_expr_source(sub.value)
    return out


def _all_names(tree: ast.Module) -> set[str]:
    """Strings listed in module-level ``__all__ = [...]`` / ``+=`` / ``.extend([...])``."""
    out: set[str] = set()
    for stmt in tree.body:
        value: ast.AST | None = None
        if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
                value = stmt.value
        elif (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
              and isinstance(stmt.value.func, ast.Attribute)
              and isinstance(stmt.value.func.value, ast.Name) and stmt.value.func.value.id == "__all__"):
            value = ast.Tuple(elts=list(stmt.value.args), ctx=ast.Load())
        if value is not None:
            out |= {c.value for c in ast.walk(value) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    return out


def used_names(tree: ast.Module) -> set[str]:
    """Every name the module reads (code, string annotations, type comments, ``__all__``)."""
    used: set[str] = set(_all_names(tree))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Load, ast.Del)):
            used.add(node.id)
        elif isinstance(node, ast.arg):
            used |= _annotation_names(node.annotation)
            if node.type_comment:
                used |= _names_in_expr_source(node.type_comment)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            used |= _annotation_names(node.returns)
            if node.type_comment:
                used |= _names_in_expr_source(node.type_comment, mode="func_type")
        elif isinstance(node, ast.AnnAssign):
            used |= _annotation_names(node.annotation)
        elif isinstance(node, (ast.Assign, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)) and node.type_comment:
            used |= _names_in_expr_source(node.type_comment)
    return used


def bound_names(tree: ast.Module) -> set[str]:
    """Every name the module binds anywhere (imports, assignments, defs, parameters)."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                bound.add(a.asname or (_top(a.name) if isinstance(node, ast.Import) else a.name))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
    return bound


def _parents(tree: ast.Module) -> dict[int, tuple[ast.AST, list[ast.stmt]]]:
    """id(stmt) -> (parent node, the statement list that holds it)."""
    out: dict[int, tuple[ast.AST, list[ast.stmt]]] = {}
    for node in ast.walk(tree):
        for fname in ("body", "orelse", "finalbody", "handlers"):
            block = getattr(node, fname, None)
            if isinstance(block, list):
                for stmt in block:
                    if isinstance(stmt, ast.stmt):
                        out[id(stmt)] = (node, block)
        for case in getattr(node, "cases", None) or []:
            for stmt in case.body:
                out[id(stmt)] = (case, case.body)
    return out


def _catches_import_error(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(t, ast.Name) and t.id in _IMPORT_ERRORS for t in types)


def _optional_import(stmt: ast.stmt, parent: ast.AST | None) -> bool:
    """True for ``try: import x`` / ``except ImportError: import y`` fallbacks."""
    if isinstance(parent, (ast.Try, ast.TryStar)) and stmt in parent.body:
        return any(_catches_import_error(h) for h in parent.handlers)
    if isinstance(parent, ast.ExceptHandler):
        return _catches_import_error(parent)
    return False


def _context(stmt: ast.stmt, parents: dict[int, tuple[ast.AST, list[ast.stmt]]]) -> str:
    parent = parents.get(id(stmt), (None, []))[0]
    if isinstance(parent, ast.Module):
        return "module"
    if isinstance(parent, ast.If) and _is_type_checking(parent.test) and stmt in parent.body:
        return "TYPE_CHECKING"
    if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return "function"
    return "nested"


def _noqa_protects(src: str) -> bool:
    for m in _NOQA_RE.finditer(src):
        codes = m.group("codes")
        if not codes or "F401" in re.split(r"[,\s]+", codes.upper()):
            return True
    return False


def _source_bindings(tree: ast.Module, sources: set[str]) -> list[_Binding]:
    out: list[_Binding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for i, a in enumerate(node.names):
                if _top(a.name) in sources:
                    out.append(_Binding(node, a, i, a.asname or _top(a.name), a.name))
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module and _top(node.module) in sources:
            for i, a in enumerate(node.names):
                out.append(_Binding(node, a, i, a.asname or a.name, node.module))
    return out


def _keep_reason(b: _Binding, txt: _Text, parents: dict[int, tuple[ast.AST, list[ast.stmt]]],
                 used: set[str], is_init: bool, init_reexports: bool) -> str | None:
    """Why this binding must stay, or None when it may be removed."""
    if b.alias.name == "*":
        return "star-import"
    if b.name in used:
        return "used"
    if _noqa_protects(txt.physical_lines(b.stmt.lineno, b.stmt.end_lineno or b.stmt.lineno)):
        return "noqa"
    if b.alias.asname and b.alias.asname == b.alias.name:
        return "explicit-reexport"
    parent = parents.get(id(b.stmt), (None, []))[0]
    if is_init and init_reexports and isinstance(parent, ast.Module):
        return "__init__-reexport"
    if _optional_import(b.stmt, parent):
        return "optional-import"
    return None


Edit = tuple[int, int, str]  # (start offset, end offset, replacement)


def _whole_statement_span(stmt: ast.stmt, txt: _Text) -> tuple[int, int]:
    """Span to delete for a whole statement: its full lines, or the statement plus a ``;``."""
    start, end = txt.start(stmt), txt.end(stmt)
    first_line_start = txt.line_start(stmt.lineno)
    last_end = txt.line_start((stmt.end_lineno or stmt.lineno) + 1)
    prefix = txt.text[first_line_start:start]
    suffix = txt.text[end:last_end]
    if not prefix.strip() and (not suffix.strip() or suffix.strip().startswith("#")):
        return first_line_start, last_end
    after = re.match(r"\s*;[ \t]*", suffix)
    if after:
        return start, end + after.end()
    before = re.search(r";[ \t]*$", prefix)
    if before:
        return first_line_start + before.start(), end
    return start, end


def _alias_owns_line(alias: ast.alias, txt: _Text) -> bool:
    line = txt.lines[alias.lineno - 1]
    if alias.lineno > 1 and txt.lines[alias.lineno - 2].rstrip("\r\n").endswith("\\"):
        return False  # a backslash continuation: deleting the line would break the statement
    segment = txt.text[txt.start(alias):txt.end(alias)]
    return alias.lineno == alias.end_lineno and re.fullmatch(
        r"\s*" + re.escape(segment) + r"\s*,?\s*(#.*)?\s*", line.rstrip("\r\n")) is not None


def _partial_edits(stmt: ast.Import | ast.ImportFrom, drop: set[int], txt: _Text) -> list[Edit]:
    """Remove some aliases of a statement, keeping the rest and its layout."""
    names = stmt.names
    if all(_alias_owns_line(names[i], txt) for i in drop):
        return [(txt.line_start(names[i].lineno), txt.line_start(names[i].lineno + 1), "") for i in sorted(drop)]
    edits: list[Edit] = []
    i = 0
    while i < len(names):
        if i not in drop:
            i += 1
            continue
        j = i
        while j + 1 < len(names) and j + 1 in drop:
            j += 1
        if j + 1 < len(names):
            edits.append((txt.start(names[i]), txt.start(names[j + 1]), ""))
        else:
            edits.append((txt.end(names[i - 1]), txt.end(names[j]), ""))
        i = j + 1
    return edits


def _apply(text: str, edits: list[Edit]) -> str:
    ordered = sorted(edits, key=lambda e: (e[0], e[1]), reverse=True)
    for (s1, e1, _), (s2, e2, _) in zip(ordered[1:], ordered):
        if e1 > s2:
            raise RuntimeError(f"overlapping import edits at offsets {s1}-{e1} and {s2}-{e2}")
    for start, end, repl in ordered:
        text = text[:start] + repl + text[end:]
    return text


def _group_removals(removable: list[_Binding]) -> tuple[list[tuple[ast.stmt, set[int]]], list[ast.stmt]]:
    """(statement, alias indexes to drop) pairs, and the statements that lose every alias."""
    by_stmt: dict[int, tuple[ast.stmt, set[int]]] = {}
    for b in removable:
        by_stmt.setdefault(id(b.stmt), (b.stmt, set()))[1].add(b.index)
    groups = list(by_stmt.values())
    whole = [s for s, drop in groups if len(drop) == len(s.names)]  # type: ignore[attr-defined]
    return groups, whole


def _removal_edits(groups: list[tuple[ast.stmt, set[int]]], whole: list[ast.stmt], replaced: set[int],
                   txt: _Text, parents: dict[int, tuple[ast.AST, list[ast.stmt]]]) -> list[Edit]:
    """Edits dropping unused aliases; whole statements in ``replaced`` are left to the caller."""
    whole_ids = {id(s) for s in whole}
    edits: list[Edit] = []
    for stmt, drop in groups:
        if id(stmt) not in whole_ids:
            edits.extend(_partial_edits(stmt, drop, txt))  # type: ignore[arg-type]
    emptied: set[int] = set()
    for stmt in whole:
        if id(stmt) in replaced:
            continue
        parent, block = parents[id(stmt)]
        if not isinstance(parent, ast.Module) and all(id(s) in whole_ids for s in block) and id(block) not in emptied:
            emptied.add(id(block))
            edits.append((txt.start(stmt), txt.end(stmt), "pass"))
        else:
            edits.append((*_whole_statement_span(stmt, txt), ""))
    return edits


def _missing_targets(tree: ast.Module, targets: list[str]) -> list[str]:
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    bound = bound_names(tree)
    return [t for t in targets if t in used and t not in bound]


def _leading_imports(tree: ast.Module) -> tuple[list[ast.stmt], int]:
    """Module-level imports at the top of the file and the line after the docstring/__future__."""
    body = tree.body
    i, after_header = 0, 0
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        after_header = body[0].end_lineno or 0
        i = 1
    imports: list[ast.stmt] = []
    while i < len(body) and isinstance(body[i], (ast.Import, ast.ImportFrom)):
        stmt = body[i]
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            after_header = stmt.end_lineno or after_header
        else:
            imports.append(stmt)
        i += 1
    return imports, after_header


def _header_end(txt: _Text) -> int:
    """First line after a leading block of comments (shebang, encoding, licence)."""
    n = 0
    while n < len(txt.lines) and txt.lines[n].lstrip().startswith("#"):
        n += 1
    return n


def _addition_edits(tree: ast.Module, missing: list[str], sources: set[str], txt: _Text,
                    whole_removed: list[ast.stmt]) -> tuple[list[Edit], list[dict[str, Any]], set[int]]:
    """Insert ``import <target>`` for each missing target, reusing a removed source import's line.

    Without one, the import goes right after a module-level ``import <source>`` that stays,
    else into the leading import block (alphabetically among plain imports).

    Returns the edits, a record per added import and the ids of removed statements reused.
    """
    nl = txt.newline()
    edits: list[Edit] = []
    added: list[dict[str, Any]] = []
    reused: set[int] = set()
    replaceable = [s for s in whole_removed if isinstance(s, ast.Import) and s in tree.body]
    imports, after_header = _leading_imports(tree)
    removed_ids = {id(s) for s in whole_removed}
    anchors = [s for s in imports if id(s) not in removed_ids]
    kept_source = next((s for s in tree.body if isinstance(s, ast.Import) and id(s) not in removed_ids
                        and any(_top(a.name) in sources for a in s.names)), None)
    for target in sorted(missing):
        stmt_text = f"import {target}"
        if replaceable:
            slot = replaceable.pop(0)
            reused.add(id(slot))
            edits.append((txt.start(slot), txt.end(slot), stmt_text))
            added.append({"statement": stmt_text, "line": slot.lineno, "how": "replaced unused source import"})
            continue
        before = next((s for s in anchors if isinstance(s, ast.Import) and s.names[0].name > target), None)
        if kept_source is not None:
            line, text = (kept_source.end_lineno or kept_source.lineno) + 1, stmt_text + nl
        elif before is not None:
            line, text = before.lineno, stmt_text + nl
        elif anchors:
            line, text = (anchors[-1].end_lineno or anchors[-1].lineno) + 1, stmt_text + nl
        elif after_header:
            line, text = after_header + 1, nl + stmt_text + nl
        else:
            line, text = _header_end(txt) + 1, stmt_text + nl + nl
        offset = txt.line_start(line) if line <= len(txt.lines) else len(txt.text)
        if offset == len(txt.text) and txt.text and not txt.text.endswith(("\n", "\r")):
            text = nl + text
        edits.append((offset, offset, text))
        added.append({"statement": stmt_text, "line": line, "how": "inserted"})
    return edits, added, reused


def tidy_source(text: str, sources: list[str], targets: list[str], *, is_init: bool = False,
                init_reexports: bool = True, add_missing: bool = True) -> TidyResult:
    """Tidy one file's text; raises SyntaxError when it does not parse."""
    tree = ast.parse(text, type_comments=True)
    txt = _Text(text)
    parents = _parents(tree)
    used = used_names(tree)
    result = TidyResult(text=text)
    removable: list[_Binding] = []
    for b in _source_bindings(tree, set(sources)):
        reason = _keep_reason(b, txt, parents, used, is_init, init_reexports)
        record = {"name": b.name, "module": b.module, "line": b.stmt.lineno, "context": _context(b.stmt, parents)}
        if reason is None:
            removable.append(b)
            result.removed.append(record)
        elif reason != "used":
            result.kept.append({**record, "reason": reason})
    groups, whole = _group_removals(removable)
    edits: list[Edit] = []
    reused: set[int] = set()
    if add_missing:
        missing = _missing_targets(tree, [t for t in targets if t not in sources])
        edits, result.added, reused = _addition_edits(tree, missing, set(sources), txt, whole)
    edits.extend(_removal_edits(groups, whole, reused, txt, parents))
    if edits:
        result.text = _apply(text, edits)
    return result
