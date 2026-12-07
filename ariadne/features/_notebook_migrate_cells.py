"""Code-cell analysis for the ``notebooks`` feature: IPython-syntax masking and AST site scanning.

A notebook code cell is Python plus IPython syntax that ``ast`` cannot parse: line magics
(``%time f()``), shell escapes (``!pip install x``), help (``obj?``, ``??obj``), assignment
magics (``files = !ls``) and cell magics (``%%bash``). ``mask_cell`` replaces every such line
with ``pass`` (continuations with a blank line) so line numbers stay put and the rest parses;
masked lines are never scanned or rewritten. A cell whose cell magic does not run Python
(``%%bash``, ``%%html``, ``%%writefile``...) is masked whole.

``scan_cell`` walks the parsed cell and reports every use of a ``source_api`` entry, resolving
names through the imports seen so far in the notebook (imports in earlier cells stay bound, as
they do in a running kernel).
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

_HELP_RX = re.compile(r"^\s*\?|^[^#'\"]*\?\s*$")
_ASSIGN_MAGIC_RX = re.compile(r"^\s*[A-Za-z_][\w., ]*?\s*=\s*[!%](?!=)")
_CELL_MAGIC_RX = re.compile(r"^\s*%%(\w+)")


@dataclass
class MaskedCell:
    """A cell's lines with IPython syntax neutralised; ``masked`` holds 0-based masked line indices."""
    lines: list[str]                       # original lines, without line endings
    code: str                              # parseable text, same number of lines
    masked: set[int] = field(default_factory=set)
    cell_magic: str = ""                   # name of the cell magic, if any
    python: bool = True                    # False when a non-Python cell magic owns the whole cell


@dataclass
class CellSite:
    """One use of a source API inside a code cell (``line`` is 1-based within the cell)."""
    line: int
    end_line: int
    col: int
    api: str
    kind: str                              # import | call | except | reference | regex
    confirmed_by: str = "ast"


@dataclass
class CellScan:
    sites: list[CellSite]
    import_spans: list[tuple[int, int]]    # 0-based inclusive spans of imports of a source module
    parsed: bool
    error: str = ""


def _is_magic_line(line: str) -> bool:
    stripped = line.lstrip()
    if not stripped or stripped.startswith("#"):
        return False
    return (stripped[0] in "%!" or bool(_HELP_RX.match(line)) or bool(_ASSIGN_MAGIC_RX.match(line)))


def mask_cell(text: str, python_cell_magics: frozenset[str]) -> MaskedCell:
    """Neutralise IPython syntax in ``text`` line by line (see the module docstring)."""
    lines = text.split("\n")
    first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    magic = _CELL_MAGIC_RX.match(lines[first]) if first is not None else None
    if magic and magic.group(1) not in python_cell_magics:
        return MaskedCell(lines, "\n".join("" for _ in lines), set(range(len(lines))), magic.group(1), python=False)
    out: list[str] = []
    masked: set[int] = set()
    continuing = False
    for i, line in enumerate(lines):
        if continuing or (magic and i == first) or _is_magic_line(line):
            indent = line[:len(line) - len(line.lstrip())]
            out.append("" if continuing else f"{indent}pass")
            masked.add(i)
            continuing = line.rstrip().endswith("\\")
            continue
        out.append(line)
    return MaskedCell(lines, "\n".join(out), masked, magic.group(1) if magic else "")


def source_modules(source_api: list[str]) -> set[str]:
    """Top-level modules named by ``source_api`` (``requests.get`` -> ``requests``)."""
    return {e.split(".")[0] for e in source_api if e.split(".")[0].isidentifier()}


def _dotted(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


def _bind_imports(tree: ast.AST, aliases: dict[str, str]) -> None:
    """Record every name an import in ``tree`` binds (local name -> dotted target)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases[a.asname] = a.name
                else:
                    top = a.name.split(".")[0]
                    aliases[top] = top
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                if a.name != "*":
                    aliases[a.asname or a.name] = f"{node.module}.{a.name}"


def _import_sites(tree: ast.AST, entries: set[str], modules: set[str]) -> tuple[list[CellSite], list[tuple[int, int]]]:
    sites: list[CellSite] = []
    spans: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names if a.name.split(".")[0] in modules]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level \
                and node.module.split(".")[0] in modules:
            names = [f"{node.module}.{a.name}" if f"{node.module}.{a.name}" in entries else node.module
                     for a in node.names]
        else:
            continue
        if not names:
            continue
        end = node.end_lineno or node.lineno
        spans.append((node.lineno - 1, end - 1))
        sites.extend(CellSite(node.lineno, end, node.col_offset, n, "import") for n in dict.fromkeys(names))
    return sites, spans


def _kind(node: ast.AST, parents: dict[int, ast.AST]) -> str:
    parent = parents.get(id(node))
    if isinstance(parent, ast.Call) and parent.func is node:
        return "call"
    while parent is not None:
        if isinstance(parent, ast.ExceptHandler):
            return "except"
        if isinstance(parent, ast.stmt):
            break
        parent = parents.get(id(parent))
    return "reference"


def _reference_sites(tree: ast.AST, entries: set[str], aliases: dict[str, str]) -> list[CellSite]:
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    consumed: set[int] = set()
    sites: list[CellSite] = []
    for node in ast.walk(tree):  # breadth-first: an outer attribute is seen before its inner parts
        if id(node) in consumed or not isinstance(node, (ast.Attribute, ast.Name)):
            continue
        if not isinstance(getattr(node, "ctx", None), ast.Load):
            continue
        parts = _dotted(node)
        if not parts or parts[0] not in aliases:
            continue
        full = ".".join([aliases[parts[0]], *parts[1:]])
        if full not in entries:
            continue
        consumed.update(id(n) for n in ast.walk(node))
        sites.append(CellSite(node.lineno, node.end_lineno or node.lineno, node.col_offset, full,
                              _kind(node, parents)))
    return sites


def _regex_sites(cell: MaskedCell, entries: set[str]) -> list[CellSite]:
    """Fallback for a cell that does not parse: literal mentions of each entry."""
    rxs = [(e, re.compile(rf"(?<![\w.]){re.escape(e)}(?![\w])")) for e in sorted(entries, key=len, reverse=True)]
    sites: list[CellSite] = []
    for i, line in enumerate(cell.lines):
        if i in cell.masked:
            continue
        for entry, rx in rxs:
            m = rx.search(line)
            if m:
                sites.append(CellSite(i + 1, i + 1, m.start(), entry, "regex", "regex"))
                break
    return sites


def scan_cell(cell: MaskedCell, entries: set[str], modules: set[str], aliases: dict[str, str]) -> CellScan:
    """Sites of ``entries`` in ``cell``; ``aliases`` (notebook-wide import bindings) is updated in place."""
    if not cell.python:
        return CellScan([], [], parsed=True)
    try:
        tree = ast.parse(cell.code)
    except (SyntaxError, ValueError) as e:
        return CellScan(_regex_sites(cell, entries), [], parsed=False, error=f"{type(e).__name__}: {e}")
    _bind_imports(tree, aliases)
    imports, spans = _import_sites(tree, entries, modules)
    sites = imports + _reference_sites(tree, entries, aliases)
    sites.sort(key=lambda s: (s.line, s.col))
    return CellScan(sites, spans, parsed=True)


def names_bound_and_loaded(code: str) -> tuple[set[str], set[str]] | None:
    """(names bound by imports, names loaded) in ``code``, or None when it does not parse."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    bound = {a.asname or a.name.split(".")[0] for n in ast.walk(tree)
             if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return bound, loaded


def top_level_import_end(code: str) -> int | None:
    """0-based index of the last line of the last top-level import in ``code``, or None."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    tops = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    return (tops[-1].end_lineno or tops[-1].lineno) - 1 if tops else None
