"""Import graph for ``affected-tests``: which repo files a Python file imports (ast only, never executed).

Edges are file -> file (repo-relative POSIX paths). An import of ``a.b.c`` depends on
``a/__init__.py``, ``a/b/__init__.py`` and ``a/b/c.py`` (Python runs every parent package),
so a package ``__init__`` that re-exports names from submodules links its importers to
them transitively. ``from x import y`` also depends on ``x/y.py`` when ``y`` is a submodule.
Relative imports, ``importlib.import_module("lit")``/``__import__("lit")`` with string
literals and ``pytest_plugins = [...]`` in conftest files count as imports too.

Absolute names resolve against the repo root, configured source roots (``src``...) and the
importing file's *base dir* (first ancestor without ``__init__.py``, i.e. where pytest's
default ``prepend`` import mode puts it on ``sys.path``). Every test file also depends on
each ``conftest.py`` in its directory and its ancestors.
"""
from __future__ import annotations

import ast
import fnmatch
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

DEFAULT_EXCLUDE_DIRS = (".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "env", ".env", ".tox", ".nox",
                        "node_modules", "build", "dist", "site-packages", ".mypy_cache", ".pytest_cache",
                        ".ruff_cache", ".eggs")


@dataclass
class ImportGraph:
    """Python files of a repo and their import edges."""

    files: set[str] = field(default_factory=set)
    imports: dict[str, set[str]] = field(default_factory=dict)
    parse_errors: list[str] = field(default_factory=list)

    def importers(self) -> dict[str, set[str]]:
        """Reverse edges: file -> files that import it."""
        rev: dict[str, set[str]] = {}
        for src, targets in self.imports.items():
            for dst in targets:
                rev.setdefault(dst, set()).add(src)
        return rev

    @property
    def n_edges(self) -> int:
        return sum(len(t) for t in self.imports.values())


def is_test_file(rel: str, patterns: list[str]) -> bool:
    name = PurePosixPath(rel).name
    return name != "conftest.py" and any(fnmatch.fnmatch(name, p) for p in patterns)


def iter_python_files(repo: Path, exclude_dirs: list[str]) -> list[str]:
    """Repo-relative POSIX paths of every ``.py`` file, skipping excluded and hidden dirs."""
    excluded = set(exclude_dirs)
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in excluded and not d.startswith(".") and not d.endswith(".egg-info"))
        rel_dir = Path(dirpath).relative_to(repo)
        out.extend((rel_dir / f).as_posix() for f in sorted(filenames) if f.endswith(".py"))
    return out


def _is_package(directory: str, files: set[str]) -> bool:
    return f"{directory}/__init__.py" in files if directory else False


def base_dir(rel: str, files: set[str]) -> str:
    """First ancestor directory of ``rel`` that is not a package ('' = repo root)."""
    current = PurePosixPath(rel).parent.as_posix()
    current = "" if current == "." else current
    while current and _is_package(current, files):
        parent = PurePosixPath(current).parent.as_posix()
        current = "" if parent == "." else parent
    return current


def _join(root: str, parts: list[str]) -> str:
    return "/".join([p for p in (root, *parts) if p])


def _resolve_path(root: str, parts: list[str], files: set[str]) -> str | None:
    """File for module ``parts`` under directory ``root`` (module file, then package __init__)."""
    if not parts:
        return f"{root}/__init__.py" if root and f"{root}/__init__.py" in files else None
    stem = _join(root, parts)
    for candidate in (f"{stem}.py", f"{stem}/__init__.py"):
        if candidate in files:
            return candidate
    return None


def _chain(root: str, parts: list[str], files: set[str]) -> set[str]:
    """Files executed by importing ``root``-relative module ``parts``: every resolvable prefix."""
    out: set[str] = set()
    for i in range(1, len(parts) + 1):
        hit = _resolve_path(root, parts[:i], files)
        if hit:
            out.add(hit)
    return out


@dataclass(frozen=True)
class _Import:
    module: str          # dotted, may be '' for ``from . import x``
    names: tuple[str, ...]
    level: int           # 0 absolute, >0 relative


def _literal_strings(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def _call_import(node: ast.Call) -> str | None:
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
    if name in ("import_module", "__import__") and node.args:
        strings = _literal_strings(node.args[0])
        return strings[0] if strings else None
    return None


def parse_imports(source: str) -> list[_Import]:
    """Every import statement anywhere in ``source`` (functions and try blocks included)."""
    tree = ast.parse(source)
    found: list[_Import] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(_Import(a.name, (), 0) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append(_Import(node.module or "", tuple(a.name for a in node.names if a.name != "*"), node.level))
        elif isinstance(node, ast.Call):
            target = _call_import(node)
            if target:
                level = len(target) - len(target.lstrip("."))
                found.append(_Import(target.lstrip("."), (), level))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if node.value is not None and any(isinstance(t, ast.Name) and t.id == "pytest_plugins" for t in targets):
                found.extend(_Import(s, (), 0) for s in _literal_strings(node.value))
    return found


def _relative_root(rel: str, level: int) -> str | None:
    """Directory that a relative import of ``level`` dots in ``rel`` starts from."""
    directory = PurePosixPath(rel).parent
    for _ in range(level - 1):
        if directory.as_posix() in (".", ""):
            return None
        directory = directory.parent
    out = directory.as_posix()
    return "" if out == "." else out


def resolve_import(rel: str, imp: _Import, files: set[str], roots: list[str]) -> set[str]:
    """Repo files that executing ``imp`` inside ``rel`` depends on."""
    parts = [p for p in imp.module.split(".") if p]
    if imp.level:
        start = _relative_root(rel, imp.level)
        if start is None:
            return set()
        bases = [start]
    else:
        bases = roots
    for root in bases:
        hits = _chain(root, parts, files)
        if imp.level and root:
            init = _resolve_path(root, [], files)
            if init:
                hits.add(init)
        for name in imp.names:
            sub = _resolve_path(root, [*parts, name], files)
            if sub:
                hits.add(sub)
        if hits:
            return hits - {rel}
    return set()


def _ancestor_conftests(rel: str, conftests: set[str]) -> set[str]:
    out: set[str] = set()
    directory = PurePosixPath(rel).parent
    while True:
        d = directory.as_posix()
        candidate = "conftest.py" if d in (".", "") else f"{d}/conftest.py"
        if candidate in conftests and candidate != rel:
            out.add(candidate)
        if d in (".", ""):
            return out
        directory = directory.parent


def build_graph(repo: Path, *, source_roots: list[str], exclude_dirs: list[str], test_patterns: list[str],
                extra_files: set[str] | None = None) -> ImportGraph:
    """Parse every Python file of ``repo`` into an :class:`ImportGraph`.

    ``extra_files`` are paths that do not exist (any more) but should still be resolvable
    as import targets, e.g. modules deleted by the change under test.
    """
    on_disk = iter_python_files(repo, exclude_dirs)
    graph = ImportGraph(files=set(on_disk) | set(extra_files or ()))
    roots_cfg = [r.strip("/") for r in source_roots if r == "" or (repo / r).is_dir()]
    conftests = {f for f in graph.files if PurePosixPath(f).name == "conftest.py"}
    for rel in on_disk:
        try:
            imports = parse_imports((repo / rel).read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError, OSError) as e:
            graph.parse_errors.append(f"{rel}: {type(e).__name__}")
            imports = []
        roots = list(dict.fromkeys(["", *roots_cfg, base_dir(rel, graph.files)]))
        deps: set[str] = set()
        for imp in imports:
            deps |= resolve_import(rel, imp, graph.files, roots)
        if is_test_file(rel, test_patterns) or PurePosixPath(rel).name == "conftest.py":
            deps |= _ancestor_conftests(rel, conftests)
        graph.imports[rel] = deps
    return graph


@dataclass(frozen=True)
class Reach:
    """How a file was reached from the changed set: hops and the import chain to the change."""

    depth: int
    via: tuple[str, ...]


def reverse_reach(graph: ImportGraph, changed: list[str], max_depth: int | None = None) -> dict[str, Reach]:
    """BFS over reverse import edges from ``changed``; shortest chain per reached file."""
    importers = graph.importers()
    reached: dict[str, Reach] = {c: Reach(0, (c,)) for c in changed}
    queue = deque(changed)
    while queue:
        node = queue.popleft()
        here = reached[node]
        if max_depth is not None and here.depth >= max_depth:
            continue
        for importer in sorted(importers.get(node, ())):
            if importer not in reached:
                reached[importer] = Reach(here.depth + 1, (importer, *here.via))
                queue.append(importer)
    return reached
