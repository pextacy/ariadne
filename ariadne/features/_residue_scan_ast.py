"""AST + token scanner behind ``ariadne residue``: every reference to a spec's ``source_api``.

``scan_source(text, rel, entries)`` returns ``Ref`` records for one Python file:

* code references found in the AST -- ``import`` / ``import-alias`` / ``from-import`` statements
  that bring a source_api name into scope, ``call``, ``attribute`` (any other load of a chain),
  ``annotation`` (argument / return / variable annotations, string annotations included),
  ``except`` (an ``except`` clause type) and ``module-ref`` (the bare module used as a value,
  e.g. ``(session or requests).get``);
* string literals -- ``mock-patch-target`` (the target of ``patch("...")`` / ``monkeypatch.setattr``,
  or ``patch.object(requests, "get")``), ``string-path`` (a literal that is a dotted path naming
  an entry) and ``string-mention`` (prose in a string that mentions an entry);
* documentation -- ``docstring`` mentions and ``comment`` mentions (``#`` comments via tokenize).

Each ref gets a category: ``comment`` (comments, docstrings), ``string`` (other literals),
``test`` (code in a test file) or ``code``. Name resolution is per file, like the AST ground truth
(``ariadne.eval.groundtruth``): import aliases and from-imports are followed, relative imports are
ignored, and only the outermost matching attribute chain of an expression counts.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import asdict, dataclass
from typing import Any, Iterable

CATEGORIES = ("code", "test", "string", "comment")
TEST_PATH_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_tests?\.py$|(^|/)conftest\.py$")
_DOTTED_RE = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$")
_PATCH_FUNCS = ("patch", "setattr", "patch.object", "patch.dict", "patch.multiple")


@dataclass
class Ref:
    """One residual reference to the source API."""
    path: str
    line: int
    col: int
    kind: str
    category: str
    symbol: str            # the source_api entry (or root module) it resolves to
    text: str              # the source line, stripped (redacted by the caller before output)
    span: tuple[int, int]  # lines of the enclosing statement header

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["span"] = list(self.span)
        return d


def is_test_path(rel: str) -> bool:
    return bool(TEST_PATH_RE.search(rel))


def matched_entry(dotted: str, entries: Iterable[str]) -> str | None:
    """The most specific entry that ``dotted`` equals or lies below."""
    best: str | None = None
    for e in entries:
        if (dotted == e or dotted.startswith(e + ".")) and (best is None or len(e) > len(best)):
            best = e
    return best


def _related(dotted: str, entries: Iterable[str]) -> bool:
    return any(dotted == e or dotted.startswith(e + ".") or e.startswith(dotted + ".") for e in entries)


def mention_regex(entries: Iterable[str]) -> re.Pattern[str]:
    """Whole-word mention of any entry (longest first so ``requests.exceptions.Timeout`` wins)."""
    alts = sorted({e for e in entries}, key=len, reverse=True)
    return re.compile(r"(?<![\w.])(" + "|".join(re.escape(a) for a in alts) + r")(?![\w])")


def string_path_entry(value: str, entries: list[str], roots: set[str], *, patch: bool) -> str | None:
    """Entry named by a dotted-path literal. Patch targets may be prefixed by the patched module
    (``pkg.api.requests.get``) and may name the source module itself (``pkg.api.requests``)."""
    if not _DOTTED_RE.match(value):
        return None
    hit = matched_entry(value, entries)
    if hit or not patch:
        return hit
    segs = value.split(".")
    for i in range(1, len(segs)):
        if segs[i] in roots:
            tail = ".".join(segs[i:])
            return matched_entry(tail, entries) or (tail if tail in roots else None)
    return None


def _bindings(tree: ast.AST, entries: list[str]) -> dict[str, str]:
    """Local name -> dotted name, for every import related to ``entries``."""
    bind: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                name = a.name if a.asname else a.name.split(".", 1)[0]
                if _related(name, entries):
                    bind[a.asname or name] = name
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for a in node.names:
                if a.name == "*":
                    for e in entries:
                        if e.startswith(node.module + ".") and "." not in e[len(node.module) + 1:]:
                            bind[e.rsplit(".", 1)[1]] = e
                    continue
                full = f"{node.module}.{a.name}"
                if _related(full, entries):
                    bind[a.asname or a.name] = full
    return bind


def _raw_chain(node: ast.expr) -> str | None:
    """Unresolved dotted text of a Name/Attribute chain (``mock.patch.object``), or None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _is_patch_call(func: ast.expr) -> bool:
    raw = _raw_chain(func)
    return bool(raw) and any(raw == f or raw.endswith("." + f) for f in _PATCH_FUNCS)


def _header_span(node: ast.AST) -> tuple[int, int]:
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])  # type: ignore[attr-defined]
    end = getattr(node, "end_lineno", None) or node.lineno  # type: ignore[attr-defined]
    body = getattr(node, "body", None)
    if isinstance(body, list) and body and isinstance(body[0], ast.stmt):
        end = max(node.lineno, body[0].lineno - 1)  # type: ignore[attr-defined]
    return start, end


class _Visitor(ast.NodeVisitor):
    """Collects (line, col, kind, symbol, span) for code and string references."""

    def __init__(self, bind: dict[str, str], entries: list[str], roots: set[str], mention: re.Pattern[str]):
        self.bind, self.entries, self.roots, self.mention = bind, entries, roots, mention
        self.hits: list[tuple[int, int, str, str, tuple[int, int]]] = []
        self._stmt: tuple[int, int] = (1, 1)
        self._ctx: str | None = None            # "annotation" | "except" while inside those
        self._docstrings: set[int] = set()      # id() of docstring Constant nodes

    def _add(self, node: ast.AST, kind: str, symbol: str, line_offset: int = 0) -> None:
        line = node.lineno + line_offset  # type: ignore[attr-defined]
        col = node.col_offset if not line_offset else 0  # type: ignore[attr-defined]
        s, e = self._stmt
        self.hits.append((line, col, kind, symbol, (min(s, line), max(e, line))))

    def _add_mentions(self, node: ast.Constant, kind: str) -> None:
        """Mentions inside a (possibly multi-line) string, one per line they occur on."""
        lines_done: set[int] = set()
        for m in self.mention.finditer(node.value):
            offset = node.value[:m.start()].count("\n")
            if offset not in lines_done:
                lines_done.add(offset)
                self._add(node, kind, m.group(1), offset)

    def _within(self, ctx: str, node: ast.AST | None) -> None:
        if node is None:
            return
        outer, self._ctx = self._ctx, ctx
        try:
            self.visit(node)
        finally:
            self._ctx = outer

    def visit(self, node: ast.AST) -> Any:
        if isinstance(node, (ast.stmt, ast.ExceptHandler)):
            outer, self._stmt = self._stmt, _header_span(node)
            try:
                return super().visit(node)
            finally:
                self._stmt = outer
        return super().visit(node)

    def _mark_docstring(self, node: ast.AST) -> None:
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            self._docstrings.add(id(body[0].value))

    def visit_Module(self, node: ast.Module) -> None:
        self._mark_docstring(node)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._mark_docstring(node)
        self.generic_visit(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._mark_docstring(node)
        for d in node.decorator_list:
            self.visit(d)
        a = node.args
        for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]:
            if arg is not None:
                self._within("annotation", arg.annotation)
        for default in [*a.defaults, *(d for d in a.kw_defaults if d is not None)]:
            self.visit(default)
        self._within("annotation", node.returns)
        for type_param in getattr(node, "type_params", []):
            self.visit(type_param)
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

    def _import(self, node: ast.Import | ast.ImportFrom) -> None:
        module = node.module if isinstance(node, ast.ImportFrom) else None
        if isinstance(node, ast.ImportFrom) and (node.level or not module):
            return
        for a in node.names:
            if module is not None:
                full = module if a.name == "*" else f"{module}.{a.name}"
                kind = "from-import" if not a.asname else "import-alias"
            else:
                full = a.name
                kind = "import" if not a.asname else "import-alias"
            if _related(module if a.name == "*" and module else full, self.entries):
                self._add(node, kind, matched_entry(full, self.entries) or full)
                return  # one ref per statement is enough to flag it

    visit_Import = _import
    visit_ImportFrom = _import

    def _resolve(self, node: ast.expr) -> str | None:
        raw = _raw_chain(node)
        if raw is None:
            return None
        head, _, rest = raw.partition(".")
        if head not in self.bind:
            return None
        return self.bind[head] + ("." + rest if rest else "")

    def _chain(self, node: ast.Attribute | ast.Name, kind: str | None = None) -> bool:
        """Record ``node`` if it resolves to an entry (or is the bare module); True if recorded."""
        if not isinstance(node.ctx, ast.Load):
            return False
        dotted = self._resolve(node)
        if dotted is None:
            return False
        entry = matched_entry(dotted, self.entries)
        if entry:
            self._add(node, kind or self._ctx or "attribute", entry)
            return True
        if isinstance(node, ast.Name) and dotted in self.roots:
            self._add(node, self._ctx or "module-ref", dotted)
            return True
        return False

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _raw_chain(node) is not None:
            self._chain(node)  # a pure chain: inner prefixes are the same usage
        else:
            self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self._chain(node)

    def visit_Call(self, node: ast.Call) -> None:
        if _is_patch_call(node.func) and self._patch_call(node):
            return
        func = node.func
        if isinstance(func, (ast.Attribute, ast.Name)) and _raw_chain(func) is not None and self._ctx is None:
            self._chain(func, "call")
        else:
            self.visit(func)
        for arg in [*node.args, *(k.value for k in node.keywords)]:
            self.visit(arg)

    def _patch_call(self, node: ast.Call) -> bool:
        """``patch("x.requests.get")`` / ``patch.object(requests, "get")``; True if fully handled."""
        args = node.args
        if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
            entry = string_path_entry(args[0].value, self.entries, self.roots, patch=True)
            if entry:
                self._add(args[0], "mock-patch-target", entry)
                for rest in [*args[1:], *(k.value for k in node.keywords)]:
                    self.visit(rest)
                return True
        if len(args) >= 2 and isinstance(args[1], ast.Constant) and isinstance(args[1].value, str):
            base = self._resolve(args[0]) if isinstance(args[0], (ast.Name, ast.Attribute)) else None
            if base:
                entry = matched_entry(f"{base}.{args[1].value}", self.entries)
                if entry:
                    self._add(args[0], "mock-patch-target", entry)
                    for rest in [*args[2:], *(k.value for k in node.keywords)]:
                        self.visit(rest)
                    return True
        return False

    def visit_Constant(self, node: ast.Constant) -> None:
        if not isinstance(node.value, str):
            return
        if self._ctx == "annotation":
            self._string_annotation(node)
            return
        if id(node) in self._docstrings:
            self._add_mentions(node, "docstring")
            return
        entry = string_path_entry(node.value, self.entries, self.roots, patch=False)
        if entry:
            self._add(node, "string-path", entry)
            return
        self._add_mentions(node, "string-mention")

    def _string_annotation(self, node: ast.Constant) -> None:
        try:
            expr = ast.parse(node.value.strip(), mode="eval").body
        except SyntaxError:
            return
        for sub in ast.walk(expr):
            if isinstance(sub, (ast.Attribute, ast.Name)) and isinstance(sub.ctx, ast.Load):
                dotted = self._resolve(sub)
                entry = matched_entry(dotted, self.entries) if dotted else None
                if entry:
                    self._add(node, "annotation", entry)
                    return


def _comment_hits(text: str, mention: re.Pattern[str]) -> list[tuple[int, int, str]]:
    """(line, col, entry) of every ``#`` comment mentioning an entry."""
    hits: list[tuple[int, int, str]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                m = mention.search(tok.string)
                if m:
                    hits.append((tok.start[0], tok.start[1], m.group(1)))
    except (tokenize.TokenError, SyntaxError):
        pass  # the AST parse already succeeded; a tokenizer quirk only loses comment hits
    return hits


def _category(kind: str, test_file: bool) -> str:
    if kind in ("comment", "docstring"):
        return "comment"
    if kind in ("mock-patch-target", "string-path", "string-mention"):
        return "string"
    return "test" if test_file else "code"


def scan_source(text: str, rel: str, entries: list[str]) -> list[Ref]:
    """All references to ``entries`` in one file's source. Raises SyntaxError/ValueError if unparsable."""
    tree = ast.parse(text, filename=rel)
    roots = {e.split(".", 1)[0] for e in entries}
    mention = mention_regex(entries)
    lines = text.splitlines()
    test_file = is_test_path(rel)

    def line_text(n: int) -> str:
        return lines[n - 1].strip() if 0 < n <= len(lines) else ""

    visitor = _Visitor(_bindings(tree, entries), entries, roots, mention)
    visitor.visit(tree)
    refs = [Ref(rel, ln, col, kind, _category(kind, test_file), sym, line_text(ln), span)
            for ln, col, kind, sym, span in visitor.hits]
    refs += [Ref(rel, ln, col, "comment", "comment", sym, line_text(ln), (ln, ln))
             for ln, col, sym in _comment_hits(text, mention)]
    seen: set[tuple[int, int, str]] = set()
    unique: list[Ref] = []
    for r in sorted(refs, key=lambda r: (r.line, r.col, r.kind)):
        key = (r.line, r.col, r.kind)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique
