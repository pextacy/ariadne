"""AST + token machinery for ``kwargs-migrate`` (private helper).

``plan_source`` finds every call whose callee resolves, through the file's imports, to a
symbol of the keyword map, and returns exact character-span edits that rename or drop the
mapped keyword arguments. Spans come from ``ast`` node positions (UTF-8 byte columns,
converted to characters) and ``tokenize`` (to find the separating commas past comments), so
only the keyword's own text, one comma and, when the keyword sat alone on its line(s), those
lines are touched.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass, field

KwargMap = dict[str, dict[str, str | None]]

_LINE_END = re.compile(r"\r\n|\r|\n")


@dataclass
class Change:
    """One planned keyword edit (or a refusal, when ``skipped`` is set)."""
    line: int
    symbol: str
    old: str
    new: str | None                      # None: the keyword is dropped
    start: int = 0                       # character offsets of the replaced span(s)
    end: int = 0
    replacement: str = ""
    extra: tuple[int, int] | None = None  # a second span to delete (the preceding comma)
    skipped: str = ""


@dataclass
class FilePlan:
    changes: list[Change] = field(default_factory=list)
    notes: list[dict[str, object]] = field(default_factory=list)  # calls that pass **kwargs etc.


class _Source:
    """Text with line offsets; converts ast (line, byte col) to a character offset."""

    def __init__(self, text: str):
        self.text = text
        self.starts = [0] + [m.end() for m in _LINE_END.finditer(text)]

    def offset(self, line: int, byte_col: int) -> int:
        start = self.starts[line - 1]
        end = self.starts[line] if line < len(self.starts) else len(self.text)
        return start + len(self.text[start:end].encode("utf-8")[:byte_col].decode("utf-8", errors="ignore"))

    def char_offset(self, line: int, col: int) -> int:
        return self.starts[line - 1] + col

    def line_bounds(self, pos: int) -> tuple[int, int]:
        """(start of the line holding ``pos``, offset just past its line ending)."""
        start = self.text.rfind("\n", 0, pos) + 1
        m = _LINE_END.search(self.text, pos)
        return start, m.end() if m else len(self.text)


def import_bindings(tree: ast.AST) -> dict[str, str]:
    """Local name -> dotted origin for every absolute import in the module (any scope)."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    out[a.asname] = a.name
                else:
                    top = a.name.split(".")[0]
                    out[top] = top
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                if a.name != "*":
                    out[a.asname or a.name] = f"{node.module}.{a.name}"
    return out


def qualified(func: ast.expr, bindings: dict[str, str]) -> str | None:
    """Dotted name of a callee built from Name/Attribute nodes, resolved through ``bindings``."""
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name) or func.id not in bindings:
        return None
    return ".".join([bindings[func.id], *reversed(parts)])


def _significant_tokens(text: str) -> list[tokenize.TokenInfo]:
    skip = {tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENCODING, tokenize.ENDMARKER}
    return [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type not in skip]


def _alone_on_lines(src: _Source, start: int, end: int) -> tuple[int, int] | None:
    """Whole-line span when ``start..end`` is the only code on its lines (a trailing comment may follow)."""
    line_start, _ = src.line_bounds(start)
    _, line_end = src.line_bounds(end)
    head = src.text[line_start:start]
    tail = src.text[end:line_end].strip()
    if head.strip() or (tail and not tail.startswith("#")):
        return None
    return line_start, line_end


def _drop(src: _Source, tokens: list[tokenize.TokenInfo], change: Change, s: int, e: int) -> None:
    """Fill ``change`` with the spans that delete the keyword at ``s..e`` and one adjacent comma."""
    offsets = [(src.char_offset(*t.start), src.char_offset(*t.end), t.string) for t in tokens]
    after = next((o for o in offsets if o[0] >= e), None)
    before = next((o for o in reversed(offsets) if o[1] <= s), None)
    if after and after[2] == ",":
        span = (s, after[1])
        whole = _alone_on_lines(src, *span)
        if whole:
            change.start, change.end = whole
        else:
            rest = re.match(r"[ \t]*", src.text[after[1]:])
            change.start, change.end = s, after[1] + (rest.end() if rest else 0)
        return
    whole = _alone_on_lines(src, s, e)
    change.start, change.end = whole if whole else (s, e)
    if before and before[2] == ",":
        if "#" not in src.text[before[1]:s]:
            change.start, change.end = before[0], e  # ", name=value" (across lines when nothing else sits there)
            return
        if not whole:
            ws = re.search(r"[ \t]*$", src.text[before[1]:s])
            change.start = before[1] + (ws.start() if ws else 0)
        change.extra = (before[0], before[1])


def plan_source(text: str, kwmap: KwargMap) -> FilePlan:
    """Planned keyword changes for one module's ``text``; raises SyntaxError when it does not parse."""
    tree = ast.parse(text)
    bindings = import_bindings(tree)
    plan = FilePlan()
    if not bindings:
        return plan
    src = _Source(text)
    tokens: list[tokenize.TokenInfo] | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        symbol = qualified(node.func, bindings)
        mapping = kwmap.get(symbol or "")
        if not mapping:
            continue
        taken = {k.arg for k in node.keywords if k.arg}  # grows with each rename target claimed in this call
        if any(k.arg is None for k in node.keywords):
            plan.notes.append({"line": node.lineno, "symbol": symbol,
                               "note": "call passes **kwargs: keys inside the mapping are not migrated"})
        for kw in node.keywords:
            if kw.arg not in mapping:
                continue
            new = mapping[kw.arg]
            change = Change(line=kw.lineno, symbol=str(symbol), old=kw.arg, new=new)
            plan.changes.append(change)
            s = src.offset(kw.lineno, kw.col_offset)
            e = src.offset(kw.end_lineno or kw.lineno, kw.end_col_offset or 0)
            if not text.startswith(kw.arg, s):
                change.skipped = "keyword position does not match the source text"
            elif new is not None and new in taken:
                change.skipped = f"call already passes {new}=; renaming {kw.arg}= would duplicate it"
            elif new is not None:
                change.start, change.end, change.replacement = s, s + len(kw.arg), new
                taken.add(new)
            else:
                tokens = tokens if tokens is not None else _significant_tokens(text)
                _drop(src, tokens, change, s, e)
    plan.changes.sort(key=lambda c: (c.line, c.start))
    return plan


def apply_changes(text: str, changes: list[Change]) -> tuple[str, int]:
    """``text`` with the non-skipped changes applied, and how many were deferred because their
    spans overlap an earlier change (adjacent dropped keywords share a comma)."""
    chosen: list[tuple[int, int, str]] = []
    deferred = 0
    for c in changes:
        if c.skipped:
            continue
        spans = [(c.start, c.end, c.replacement)] + ([(c.extra[0], c.extra[1], "")] if c.extra else [])
        if any(a < y and x < b for a, b, _ in spans for x, y, _ in chosen):
            deferred += 1
            continue
        chosen.extend(spans)
    for start, end, repl in sorted(chosen, reverse=True):
        text = text[:start] + repl + text[end:]
    return text, deferred


def migrate_text(text: str, kwmap: KwargMap, max_rounds: int = 50) -> tuple[str, FilePlan]:
    """Apply the keyword map to ``text``; returns the new text and the first-round plan.

    Renames all land in the first round; dropped keywords whose comma overlaps another drop
    are re-planned on the updated text (drops only, so a rename never chains ``a->b->c``).
    """
    plan = plan_source(text, kwmap)
    text, deferred = apply_changes(text, plan.changes)
    drops = {sym: {k: None for k, v in m.items() if v is None} for sym, m in kwmap.items()}
    drops = {sym: m for sym, m in drops.items() if m}
    for _ in range(max_rounds):
        if not deferred:
            break
        text, deferred = apply_changes(text, plan_source(text, drops).changes)
    return text, plan
