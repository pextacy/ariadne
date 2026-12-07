"""AST ground truth: every line of a repo that uses a symbol from ``spec.source_api``.

Resolution works per file. Every import statement in the file (module level or
nested) binds a local name to a fully-qualified dotted name:

    import requests                 requests        -> requests
    import requests.adapters        requests        -> requests   (usage requests.adapters.X resolves)
    import requests as rq           rq              -> requests
    from requests import get as g   g               -> requests.get
    from requests.auth import Basic Basic           -> requests.auth.Basic
    from requests import *          <leaf of each source_api entry under requests> -> entry

Each loaded ``Name`` / ``Attribute`` chain (``Call`` targets are such chains) is
resolved to a dotted name through that map. It is a usage when the dotted name
equals a source_api entry or lies below one (``requests.get`` under ``requests``).
Only the outermost matching chain counts, and the reported line is the line
where that expression starts. An import statement that binds a source_api
name is a usage too (it must be rewritten), reported at the statement's first
line with the whole statement as its span. Relative imports are skipped: they
cannot name a third-party API being migrated.

Every usage also records the line span of the statement it sits in (only the
header for compound statements such as ``if``/``with``/``def``, from the first
decorator line). ``ast_ground_truth`` returns a ``TruthList`` carrying those spans,
so ``recall_report`` can accept a prediction anywhere in the same statement.
"""
from __future__ import annotations

import ast
import os
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ariadne.core.types import MigrationSpec

Usage = tuple[str, int]

DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist", ".tox"}
)


class TruthList(list):
    """``list[(path, line)]`` of usages plus ``spans``: (path, line) -> enclosing statement (start, end)."""

    def __init__(self, usages: Iterable[Usage] = (), spans: dict[Usage, tuple[int, int]] | None = None):
        super().__init__(usages)
        self.spans: dict[Usage, tuple[int, int]] = dict(spans or {})


# Nodes that own lines of their own: statements, and the headers of except clauses and match cases.
SCOPE_NODES = (ast.stmt, ast.ExceptHandler, ast.match_case)


def statement_span(node: ast.stmt | ast.ExceptHandler | ast.match_case) -> tuple[int, int]:
    """Lines owned by ``node`` itself: a compound statement (or an ``except``/``case`` clause)
    owns only its header (and decorators), never the lines of its body."""
    if isinstance(node, ast.match_case):
        first = node.pattern.lineno
        return first, max(first, node.body[0].lineno - 1) if node.body else first
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    end = node.end_lineno or node.lineno
    body = getattr(node, "body", None)
    if isinstance(body, list) and body and isinstance(body[0], ast.stmt):
        end = max(node.lineno, body[0].lineno - 1)
    elif isinstance(node, ast.Match) and node.cases:
        end = max(node.lineno, node.cases[0].pattern.lineno - 1)
    return start, end


@dataclass
class GroundTruth:
    """Full AST ground truth; ``usages`` is what recall is measured against."""
    usages: list[Usage] = field(default_factory=list)
    imports: list[Usage] = field(default_factory=list)       # every line of a related import statement
    import_spans: dict[Usage, tuple[int, int]] = field(default_factory=dict)  # (path, first line) -> statement lines
    symbols: dict[str, list[Usage]] = field(default_factory=dict)  # source_api entry -> usages
    spans: dict[Usage, tuple[int, int]] = field(default_factory=dict)  # usage -> enclosing statement lines
    files_scanned: int = 0
    files_with_usages: int = 0
    parse_errors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "usages": [list(u) for u in self.usages],
            "statement_spans": [[p, ln, *self.spans[(p, ln)]] for p, ln in self.usages],
            "imports": [list(i) for i in self.imports],
            "import_statements": [[p, ln, *span] for (p, ln), span in sorted(self.import_spans.items())],
            "symbols": {k: [list(u) for u in v] for k, v in self.symbols.items()},
            "files_scanned": self.files_scanned,
            "files_with_usages": self.files_with_usages,
            "parse_errors": self.parse_errors,
        }


def _is_env_dir(d: Path) -> bool:
    """Virtualenvs and installed packages are not repo source, whatever the dir is called."""
    return d.name == "site-packages" or (d / "pyvenv.cfg").is_file()


def _iter_py_files(repo: Path, exclude_dirs: Iterable[str]) -> Iterable[Path]:
    excluded = set(exclude_dirs)
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(
            d for d in dirs
            if d not in excluded and not d.endswith(".egg-info") and not _is_env_dir(Path(root) / d)
        )
        for name in sorted(files):
            if name.endswith(".py"):
                yield Path(root) / name


def _matched_entry(dotted: str, entries: list[str]) -> str | None:
    """The most specific source_api entry that ``dotted`` equals or lies below."""
    best: str | None = None
    for e in entries:
        if (dotted == e or dotted.startswith(e + ".")) and (best is None or len(e) > len(best)):
            best = e
    return best


def _related(dotted: str, entries: list[str]) -> bool:
    """True if an import of ``dotted`` can bring any source_api entry into scope."""
    return any(dotted == e or dotted.startswith(e + ".") or e.startswith(dotted + ".") for e in entries)


def _bindings(tree: ast.AST, entries: list[str]) -> tuple[dict[str, str], dict[int, tuple[int, int]]]:
    """Local name -> dotted name for imports related to ``entries``; plus first line -> span of each such import."""
    bind: dict[str, str] = {}
    import_spans: dict[int, tuple[int, int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            related = False
            for a in node.names:
                if a.asname:
                    if _related(a.name, entries):
                        bind[a.asname] = a.name
                        related = True
                else:  # `import a.b.c` binds only `a`
                    head = a.name.split(".", 1)[0]
                    if _related(head, entries):
                        bind[head] = head
                        related = True
            if related:
                import_spans[node.lineno] = (node.lineno, node.end_lineno or node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            related = False
            for a in node.names:
                if a.name == "*":
                    related = related or _related(node.module, entries)
                    for e in entries:
                        if e.startswith(node.module + ".") and "." not in e[len(node.module) + 1:]:
                            bind[e.rsplit(".", 1)[1]] = e
                            related = True
                    continue
                full = f"{node.module}.{a.name}"
                if _related(full, entries):
                    bind[a.asname or a.name] = full
                    related = True
            if related:
                import_spans[node.lineno] = (node.lineno, node.end_lineno or node.lineno)
    return bind, import_spans


def _dotted(node: ast.expr, bind: dict[str, str]) -> str | None:
    """Resolve a Name / Attribute chain through the import bindings, or None."""
    attrs: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name) or cur.id not in bind:
        return None
    return ".".join([bind[cur.id], *reversed(attrs)])


class _UsageVisitor(ast.NodeVisitor):
    def __init__(self, bind: dict[str, str], entries: list[str]):
        self.bind = bind
        self.entries = entries
        self.hits: list[tuple[int, str, tuple[int, int]]] = []  # (line, matched entry, statement span)
        self._stmt: tuple[int, int] | None = None

    def visit(self, node: ast.AST) -> None:
        if not isinstance(node, SCOPE_NODES):
            super().visit(node)
            return
        outer, self._stmt = self._stmt, statement_span(node)
        try:
            super().visit(node)
        finally:
            self._stmt = outer

    def _chain(self, node: ast.Attribute | ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            dotted = _dotted(node, self.bind)
            entry = _matched_entry(dotted, self.entries) if dotted else None
            if entry is not None:
                s, e = self._stmt or (node.lineno, node.lineno)
                self.hits.append((node.lineno, entry, (min(s, node.lineno), max(e, node.lineno))))
                return  # outermost match wins; the inner chain is the same usage
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._chain(node)

    def visit_Name(self, node: ast.Name) -> None:
        self._chain(node)


def _read_source(path: Path) -> str:
    with tokenize.open(path) as f:  # honours PEP 263 encoding cookies
        return f.read()


def ast_ground_truth_detail(
    repo: Path, spec: MigrationSpec, *, exclude_dirs: Iterable[str] = DEFAULT_EXCLUDE_DIRS
) -> GroundTruth:
    """Usages, import lines and per-symbol breakdown of ``spec.source_api`` across ``repo``."""
    repo = Path(repo).resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"repo is not a directory: {repo}")
    entries = sorted({s.strip() for s in spec.source_api if s and s.strip()})
    if not entries:
        raise ValueError(f"spec {spec.id!r} has an empty source_api; nothing to ground-truth")

    gt = GroundTruth(symbols={e: [] for e in entries})
    usages: set[Usage] = set()
    imports: set[Usage] = set()
    for path in _iter_py_files(repo, exclude_dirs):
        rel = path.relative_to(repo).as_posix()
        gt.files_scanned += 1
        try:
            tree = ast.parse(_read_source(path), filename=rel)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as exc:
            gt.parse_errors.append({"path": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue
        bind, import_spans = _bindings(tree, entries)
        if not bind:
            continue
        for first, (start, end) in import_spans.items():
            imports.update((rel, ln) for ln in range(start, end + 1))
            gt.import_spans[(rel, first)] = (start, end)
        visitor = _UsageVisitor(bind, entries)
        try:
            visitor.visit(tree)
        except RecursionError as exc:
            gt.parse_errors.append({"path": rel, "error": f"RecursionError while walking: {exc}"})
            continue
        if visitor.hits:
            gt.files_with_usages += 1
        for ln, entry, span in visitor.hits:
            key = (rel, ln)
            usages.add(key)
            old = gt.spans.get(key)
            gt.spans[key] = span if old is None else (min(old[0], span[0]), max(old[1], span[1]))
            if key not in gt.symbols[entry]:
                gt.symbols[entry].append(key)

    gt.usages = sorted(usages)
    gt.imports = sorted(imports)
    gt.symbols = {k: sorted(v) for k, v in gt.symbols.items()}
    return gt


def ast_ground_truth(repo: Path, spec: MigrationSpec) -> TruthList:
    """Sorted (repo-relative posix path, 1-based line) of every usage of ``spec.source_api``.

    Includes each related import statement once, at its first line, because the
    import must be rewritten too. The returned list also carries ``.spans`` (each
    usage's statement lines) for recall.
    """
    gt = ast_ground_truth_detail(repo, spec)
    spans = {**gt.import_spans, **gt.spans}
    return TruthList(sorted(set(gt.usages) | set(gt.import_spans)), spans)


def grep_ground_truth(
    repo: Path, spec: MigrationSpec, *, exclude_dirs: Iterable[str] = DEFAULT_EXCLUDE_DIRS
) -> list[tuple[str, int]]:
    """Sorted (path, line) of every ``.py`` line where a top-level module of ``spec.source_api``
    occurs as a whole word outside a ``#`` comment: what ``grep -wn requests`` would list.

    It is the lexical side of the ground truth (PRD G1). It is a superset of real usages
    (docstrings and string mentions match too), so recall against it is a lower bound.
    """
    modules = sorted({e.split(".")[0] for e in spec.source_api if e.strip()})
    if not modules:
        return []
    rx = re.compile(r"(?<![\w.])(?:" + "|".join(re.escape(m) for m in modules) + r")(?!\w)")
    hits: list[tuple[str, int]] = []
    for path in _iter_py_files(repo, exclude_dirs):
        rel = path.relative_to(repo).as_posix()
        try:
            text = _read_source(path)
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for n, line in enumerate(text.split("\n"), start=1):
            if rx.search(line.split("#", 1)[0]):
                hits.append((rel, n))
    return hits
