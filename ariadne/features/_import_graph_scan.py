"""AST scanning for the ``graph`` feature: Python files -> modules, imports, source-API hits.

Private helper of :mod:`ariadne.features.import_graph`. Nothing here executes repo code;
every file is read as text and parsed with :func:`ast.parse`.
"""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator

from ariadne.features._shared import is_type_checking as _is_type_checking

MAX_FILE_BYTES = 2_000_000
_TEST_FILE_RE = re.compile(r"^(test_.*|.*_test|conftest)\.py$")
_TEST_DIRS = frozenset({"test", "tests", "testing"})


@dataclass(frozen=True)
class ImportRef:
    """One imported name, made absolute: ``from .a import b`` in ``pkg.m`` -> ``pkg.a.b``."""
    target: str
    line: int
    lazy: bool = False        # inside a function body: only runs when that function runs
    type_only: bool = False   # under ``if TYPE_CHECKING:``


@dataclass
class ModuleInfo:
    name: str
    path: str                 # repo-relative posix path
    is_package: bool
    is_test: bool
    loc: int = 0
    imports: list[ImportRef] = field(default_factory=list)
    source_hits: list[tuple[str, int]] = field(default_factory=list)  # (source_api symbol, line)
    error: str | None = None


def iter_python_files(repo: Path, exclude: frozenset[str]) -> Iterator[Path]:
    """Every ``*.py`` under ``repo`` (sorted), skipping excluded dir names/paths and symlinks."""
    for dirpath, dirnames, filenames in os.walk(repo):
        current = Path(dirpath)
        rel_dir = current.relative_to(repo).as_posix()
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in exclude
            and (d if rel_dir == "." else f"{rel_dir}/{d}") not in exclude
            and not d.endswith(".egg-info")
            and not (current / d).is_symlink()
        )
        for name in sorted(filenames):
            path = current / name
            if name.endswith(".py") and not path.is_symlink():
                yield path


def is_test_path(rel: PurePosixPath) -> bool:
    return bool(_TEST_FILE_RE.match(rel.name)) or any(p in _TEST_DIRS for p in rel.parts[:-1])


def module_names(rels: list[PurePosixPath]) -> dict[PurePosixPath, str]:
    """Dotted import name per file, following ``__init__.py`` packages upwards.

    ``src/pkg/a.py`` (``src`` has no ``__init__``) -> ``pkg.a``; ``pkg/__init__.py`` -> ``pkg``.
    Two files that would get the same name (e.g. loose ``conf.py`` scripts in different
    folders) both fall back to their full dotted path so node ids stay unique.
    """
    init_dirs = {r.parent for r in rels if r.name == "__init__.py"}
    names: dict[PurePosixPath, str] = {}
    for rel in rels:
        parts = [] if rel.name == "__init__.py" else [rel.stem]
        parent = rel.parent
        while parent in init_dirs and parent != PurePosixPath("."):
            parts.insert(0, parent.name)
            parent = parent.parent
        names[rel] = ".".join(parts) or rel.parent.name or rel.stem
    seen: dict[str, list[PurePosixPath]] = {}
    for rel, name in names.items():
        seen.setdefault(name, []).append(rel)
    for clash in seen.values():
        if len(clash) > 1:
            for rel in clash:
                names[rel] = ".".join(rel.with_suffix("").parts)
    return names


def _package_of(name: str, is_package: bool) -> list[str]:
    parts = name.split(".")
    return parts if is_package else parts[:-1]


def _absolute(module: str | None, level: int, package: list[str]) -> str | None:
    """Resolve a (possibly relative) ``from`` module; None when it climbs above the root."""
    if level == 0:
        return module
    if level - 1 > len(package):
        return None
    base = package[: len(package) - (level - 1)]
    return ".".join([*base, *([module] if module else [])]) or None


class _ImportCollector(ast.NodeVisitor):
    """Collects absolute import refs plus the alias table (local name -> dotted target)."""

    def __init__(self, package: list[str]) -> None:
        self.package = package
        self.refs: list[ImportRef] = []
        self.aliases: dict[str, str] = {}
        self._func_depth = 0
        self._type_depth = 0

    def _add(self, target: str, line: int) -> None:
        self.refs.append(ImportRef(target, line, lazy=self._func_depth > 0, type_only=self._type_depth > 0))

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            self._add(a.name, node.lineno)
            if a.asname:
                self.aliases[a.asname] = a.name
            else:
                top = a.name.split(".")[0]
                self.aliases[top] = top

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = _absolute(node.module, node.level, self.package)
        if base is None:
            return
        for a in node.names:
            if a.name == "*":
                self._add(base, node.lineno)
                continue
            self._add(f"{base}.{a.name}", node.lineno)
            self.aliases[a.asname or a.name] = f"{base}.{a.name}"

    def _visit_function(self, node: ast.AST) -> None:
        self._func_depth += 1
        self.generic_visit(node)
        self._func_depth -= 1

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function
    visit_Lambda = _visit_function

    def visit_If(self, node: ast.If) -> None:
        if not _is_type_checking(node.test):
            self.generic_visit(node)
            return
        self.visit(node.test)
        self._type_depth += 1
        for child in node.body:
            self.visit(child)
        self._type_depth -= 1
        for child in node.orelse:
            self.visit(child)


def _dotted(node: ast.expr) -> list[str] | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


def find_source_hits(tree: ast.AST, refs: Iterable[ImportRef], aliases: dict[str, str],
                     source_api: frozenset[str]) -> list[tuple[str, int]]:
    """Lines where a ``source_api`` symbol is imported or referenced (alias-aware, no flow analysis)."""
    if not source_api:
        return []
    hits: set[tuple[str, int]] = {(r.target, r.line) for r in refs if r.target in source_api}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Attribute, ast.Name)):
            continue
        parts = _dotted(node)
        if not parts or parts[0] not in aliases:
            continue
        full = ".".join([aliases[parts[0]], *parts[1:]])
        if full in source_api:
            hits.add((full, node.lineno))
    return sorted(hits, key=lambda h: (h[1], h[0]))


def scan_module(path: Path, rel: PurePosixPath, name: str, source_api: frozenset[str]) -> ModuleInfo:
    """Parse one file; syntax/decoding problems are recorded on ``error``, never raised."""
    info = ModuleInfo(name=name, path=rel.as_posix(), is_package=rel.name == "__init__.py",
                      is_test=is_test_path(rel))
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            info.error = f"skipped: larger than {MAX_FILE_BYTES} bytes"
            return info
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=info.path)
    except SyntaxError as e:
        info.error = f"SyntaxError: {e.msg} (line {e.lineno})"
        return info
    except (UnicodeDecodeError, ValueError, OSError) as e:
        info.error = f"{type(e).__name__}: {e}"
        return info
    info.loc = text.count("\n") + (0 if text.endswith("\n") or not text else 1)
    collector = _ImportCollector(_package_of(name, info.is_package))
    collector.visit(tree)
    info.imports = collector.refs
    info.source_hits = find_source_hits(tree, collector.refs, collector.aliases, source_api)
    return info


def scan_repo(repo: Path, exclude: frozenset[str], source_api: frozenset[str]) -> list[ModuleInfo]:
    """Scan every Python file in ``repo``; returns modules sorted by name."""
    files = list(iter_python_files(repo, exclude))
    rels = [PurePosixPath(p.relative_to(repo).as_posix()) for p in files]
    names = module_names(rels)
    mods = [scan_module(p, r, names[r], source_api) for p, r in zip(files, rels)]
    return sorted(mods, key=lambda m: m.name)


def exclude_dirs(cfg: dict[str, Any]) -> frozenset[str]:
    """The indexer's directory exclusions (``index.exclude_dirs`` + always-excluded caches)."""
    from ariadne.index.chunker import ALWAYS_EXCLUDED_DIRS, DEFAULT_EXCLUDE_DIRS

    dirs = (cfg.get("index") or {}).get("exclude_dirs", DEFAULT_EXCLUDE_DIRS)
    return frozenset(str(d).strip("/") for d in dirs) | ALWAYS_EXCLUDED_DIRS
