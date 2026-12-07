"""Shared static test-suite helpers for ``test-inventory``, ``skip-audit``, ``mock-targets``,
``assert-audit`` and ``test-smells``.

Everything here only reads files and parses them with :mod:`ast` (no imports of target code, no
subprocesses). Test discovery follows pytest's defaults:

* files ``test_*.py`` / ``*_test.py`` (configurable patterns) plus every ``conftest.py``;
* module-level ``test*`` functions;
* ``Test*`` classes without an ``__init__`` (and without ``__test__ = False``), recursively;
* ``unittest.TestCase`` subclasses (any name), whose ``test*`` methods are collected; a local base
  class that is itself a TestCase subclass counts too.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ariadne.features._init_project_detect import (SKIP_DIRS, find_test_dirs, pytest_testpaths, read_ini,
                                                     read_toml)
from ariadne.features._shared import md_cell_plain as md_cell

TEST_PATTERNS: tuple[str, ...] = ("test_*.py", "*_test.py")
TESTCASE_BASES = {"TestCase", "IsolatedAsyncioTestCase", "AsyncTestCase", "SimpleTestCase", "TransactionTestCase",
                  "LiveServerTestCase", "AioHTTPTestCase"}
MAX_FILES = 5000
FORMATS_BASIC: tuple[str, ...] = ("json", "md")
PROTECTED_OUT = {"plan.json", "sites.json", "report.json", "events.jsonl", "diff.patch", "summary.json", "eval.json",
                 "candidates.json"}


@dataclass
class Suite:
    repo: Path
    roots: list[Path]
    test_files: list[Path]
    conftests: list[Path]
    auto_detected: bool
    parse_errors: dict[str, str] = field(default_factory=dict)
    _trees: dict[Path, ast.Module | None] = field(default_factory=dict)
    _sources: dict[Path, str] = field(default_factory=dict)

    def rel(self, path: Path) -> str:
        return rel_path(self.repo, path)

    def tree(self, path: Path) -> ast.Module | None:
        """Parsed module (cached); ``None`` and a recorded error when it does not parse."""
        if path not in self._trees:
            try:
                src = path.read_text(encoding="utf-8", errors="replace")
                self._sources[path] = src
                self._trees[path] = ast.parse(src, filename=str(path))
            except (SyntaxError, ValueError, OSError) as e:
                self._trees[path] = None
                self.parse_errors[self.rel(path)] = f"{type(e).__name__}: {getattr(e, 'msg', e)}"
        return self._trees[path]

    def source(self, path: Path) -> str:
        self.tree(path)
        return self._sources.get(path, "")


def rel_path(repo: Path, path: Path) -> str:
    from ariadne.guard.policy import redact

    try:
        text = path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        text = path.as_posix()
    return redact(text)


def is_test_file(name: str, patterns: Iterable[str] = TEST_PATTERNS) -> bool:
    return name.endswith(".py") and any(fnmatch.fnmatch(name, p) for p in patterns)


def auto_test_roots(repo: Path) -> list[Path]:
    """pytest ``testpaths`` if configured, else ``tests``/``test``/``pkg/tests`` dirs, else the repo."""
    paths = [repo / p for p in pytest_testpaths(repo, read_toml(repo / "pyproject.toml"))]
    paths = [p for p in paths if p.exists()]
    if not paths:
        paths = [repo / d for d in find_test_dirs(repo)]
    return paths or [repo]


def _walk(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info") and not d.startswith("."))
        for name in sorted(files):
            yield Path(cur) / name


def discover(repo: Path, tests: list[Path] | None = None, patterns: Iterable[str] = TEST_PATTERNS) -> Suite:
    """Test files and conftests under ``tests`` (repo-relative or absolute) or auto-detected roots."""
    repo = repo.expanduser()
    if not repo.is_dir():
        raise ValueError(f"repo directory not found: {repo}")
    patterns = tuple(patterns)
    if tests:
        roots = []
        for t in tests:
            p = t.expanduser()
            p = p if p.is_absolute() else repo / p
            if not p.exists():
                raise ValueError(f"--tests path not found: {t}")
            roots.append(p)
    else:
        roots = auto_test_roots(repo)
    test_files: list[Path] = []
    conftests: set[Path] = set()
    seen: set[Path] = set()
    for root in roots:
        if len(test_files) >= MAX_FILES:
            break
        for path in _walk(root):
            rp = path.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            if path.name == "conftest.py":
                conftests.add(path)
            elif is_test_file(path.name, patterns) or (root.is_file() and path.suffix == ".py"):
                test_files.append(path)
            if len(test_files) >= MAX_FILES:
                break
    # conftests above a test root still apply to it (up to the repo root)
    repo_r = repo.resolve()
    for root in roots:
        d = (root if root.is_dir() else root.parent).resolve().parent
        while d == repo_r or repo_r in d.parents:
            if (d / "conftest.py").is_file():
                conftests.add(d / "conftest.py")
            if d == repo_r:
                break
            d = d.parent
    return Suite(repo=repo, roots=roots, test_files=sorted(test_files), conftests=sorted(conftests),
                 auto_detected=not tests)


def dotted(node: ast.AST | None) -> str | None:
    """``a.b.c`` for Name/Attribute chains, ``None`` otherwise."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def call_name(node: ast.AST) -> str | None:
    """Dotted name of a call's function (``pytest.mark.skip`` for ``pytest.mark.skip(...)``)."""
    if isinstance(node, ast.Call):
        return dotted(node.func)
    return dotted(node)


def str_const(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{...}" for v in node.values)
    return None


def kwarg(call: ast.Call, name: str) -> ast.AST | None:
    for k in call.keywords:
        if k.arg == name:
            return k.value
    return None


def segment(source: str, node: ast.AST, limit: int = 160) -> str:
    text = ast.get_source_segment(source, node) or ast.unparse(node)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def mark_name(dec: ast.AST) -> str | None:
    """``skip`` for ``@pytest.mark.skip``/``@mark.skip(...)``, else ``None``."""
    name = call_name(dec)
    if not name:
        return None
    parts = name.split(".")
    if len(parts) >= 2 and parts[-2] == "mark":
        return parts[-1]
    return None


def is_fixture_decorator(dec: ast.AST) -> bool:
    name = call_name(dec) or ""
    return name in ("pytest.fixture", "fixture", "pytest.yield_fixture", "yield_fixture") \
        or name.endswith(".fixture") and name.split(".")[0] in ("pytest", "pytest_asyncio")


def fixture_name(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    """Name a function is registered under as a fixture (honours ``name=``), ``None`` if not one."""
    for dec in fn.decorator_list:
        if is_fixture_decorator(dec):
            if isinstance(dec, ast.Call):
                alias = str_const(kwarg(dec, "name"))
                if alias:
                    return alias
            return fn.name
    return None


def fixture_autouse(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Call) and is_fixture_decorator(dec):
            v = kwarg(dec, "autouse")
            if isinstance(v, ast.Constant) and v.value is True:
                return True
    return False


FuncDef = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class TestItem:
    path: Path
    name: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    classes: list[ast.ClassDef]
    unittest: bool = False

    @property
    def cls(self) -> str | None:
        return ".".join(c.name for c in self.classes) or None

    @property
    def qualname(self) -> str:
        return f"{self.cls}::{self.name}" if self.cls else self.name

    @property
    def lineno(self) -> int:
        return self.node.lineno

    @property
    def length(self) -> int:
        return (self.node.end_lineno or self.node.lineno) - self.node.lineno + 1

    def decorators(self) -> list[ast.AST]:
        """The function's decorators plus every enclosing class's (outermost first)."""
        out: list[ast.AST] = []
        for c in self.classes:
            out.extend(c.decorator_list)
        return out + list(self.node.decorator_list)


def _class_is_disabled(cls: ast.ClassDef) -> bool:
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__test__" for t in stmt.targets):
            return isinstance(stmt.value, ast.Constant) and not stmt.value.value
    return False


def _testcase_classes(tree: ast.Module) -> set[str]:
    """Names of (module-level and nested) classes deriving from a TestCase, followed through local bases."""
    classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    found: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name, cls in classes.items():
            if name in found:
                continue
            for b in cls.bases:
                bn = dotted(b) or ""
                if bn.split(".")[-1] in TESTCASE_BASES or bn in found:
                    found.add(name)
                    changed = True
                    break
    return found


def iter_tests(path: Path, tree: ast.Module, *, function_prefix: str = "test",
               class_prefix: str = "Test") -> list[TestItem]:
    """Test functions/methods pytest would collect from one module (no runtime inheritance)."""
    unittest_classes = _testcase_classes(tree)
    items: list[TestItem] = []

    def visit_class(cls: ast.ClassDef, stack: list[ast.ClassDef], inherited_unittest: bool) -> None:
        is_ut = cls.name in unittest_classes or inherited_unittest
        has_init = any(isinstance(s, FuncDef) and s.name == "__init__" for s in cls.body)
        if _class_is_disabled(cls):
            return
        if not is_ut and (not cls.name.startswith(class_prefix) or has_init):
            return
        chain = stack + [cls]
        for stmt in cls.body:
            if isinstance(stmt, FuncDef) and stmt.name.startswith(function_prefix):
                items.append(TestItem(path, stmt.name, stmt, chain, unittest=is_ut))
            elif isinstance(stmt, ast.ClassDef) and not is_ut:
                visit_class(stmt, chain, False)

    for stmt in tree.body:
        if isinstance(stmt, FuncDef) and stmt.name.startswith(function_prefix):
            items.append(TestItem(path, stmt.name, stmt, []))
        elif isinstance(stmt, ast.ClassDef):
            visit_class(stmt, [], False)
    return items


def walk_no_nested(node: ast.AST) -> Iterable[ast.AST]:
    """``ast.walk`` that does not descend into nested function/class definitions."""
    stack = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        yield cur
        if not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(cur))


def import_bindings(tree: ast.Module) -> dict[str, str]:
    """Local name -> fully qualified imported name for the module's top-level imports (best effort)."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    out[a.asname] = a.name
                else:
                    out.setdefault(a.name.split(".")[0], a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                if a.name != "*":
                    out[a.asname or a.name] = f"{node.module}.{a.name}"
    return out


def resolve_name(name: str | None, bindings: dict[str, str]) -> str | None:
    """Expand the first component of a dotted name through the import bindings."""
    if not name:
        return None
    head, _, rest = name.partition(".")
    full = bindings.get(head, head)
    return f"{full}.{rest}" if rest else full


def pytest_ini_option(repo: Path, key: str) -> str | None:
    """A ``[pytest]``/``[tool:pytest]``/``[tool.pytest.ini_options]`` option as text."""
    ini = (((read_toml(repo / "pyproject.toml").get("tool") or {}).get("pytest") or {}).get("ini_options") or {})
    if key in ini:
        v = ini[key]
        return "\n".join(map(str, v)) if isinstance(v, list) else str(v)
    for name, section in (("pytest.ini", "pytest"), ("setup.cfg", "tool:pytest"), ("tox.ini", "pytest")):
        cp = read_ini(repo / name)
        if cp is not None and cp.has_option(section, key):
            return cp.get(section, key)
    return None


def add_common_args(p: argparse.ArgumentParser, formats: tuple[str, ...] = FORMATS_BASIC) -> None:
    p.add_argument("--repo", type=Path, default=Path("."), help="repository to analyse (default: .), read-only")
    p.add_argument("--tests", type=Path, nargs="+", default=None,
                   help="test files/dirs (repo-relative or absolute); default: auto-detected test dirs")
    p.add_argument("--format", choices=formats, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")


def emit(args: argparse.Namespace, rendered: str, summary: dict[str, Any]) -> None:
    """Print ``rendered`` or write it to ``--out`` (never over a run artifact or a directory)."""
    from ariadne.cli import _emit

    if not args.out:
        print(rendered, end="" if rendered.endswith("\n") else "\n")
        return
    out = args.out.expanduser().resolve()
    if out.is_dir() or out.name in PROTECTED_OUT:
        raise ValueError(f"--out must be a new file path, not {out}")
    if out.suffix == ".py":
        raise ValueError(f"--out must not be a Python source file: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8")
    _emit({"out": str(out), "format": args.format, **summary})


def suite_header(suite: Suite) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    return {"repo": redact(suite.repo.as_posix()),
            "test_roots": [suite.rel(r) or "." for r in suite.roots], "auto_detected": suite.auto_detected,
            "n_test_files": len(suite.test_files), "n_conftests": len(suite.conftests)}
