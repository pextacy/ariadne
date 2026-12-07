"""Shared plumbing for the code-hygiene audits (docstrings, naming, mutable-defaults, shadowing, magic-values).

* ``add_scan_args`` -- the common ``--repo`` / positional paths / ``--include`` / ``--exclude`` /
  ``--exclude-dir`` / ``--include-tests`` / ``--format`` / ``--out`` / ``--config`` / ``--set`` options;
* ``collect`` -- every ``.py`` file selected by those options, parsed once (``Source``), with the files
  that could not be read or parsed. Directories are walked like the other scanners (``.git``, venvs,
  ``build``/``dist``, caches and ``*.egg-info`` are skipped);
* ``emit`` -- print the rendered output, or write it to ``--out`` (never over a run artifact);
* small helpers: ``md_cell``, ``clean`` (secret redaction).
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ariadne.features._shared import md_cell_plain as md_cell

EXTRA_SKIP_DIRS = frozenset({".mypy_cache", ".pytest_cache", ".ruff_cache", ".nox", ".eggs", "htmlcov",
                             "site-packages", ".hg", ".svn", ".idea", ".vscode"})
RUN_ARTIFACTS = frozenset({"plan.json", "sites.json", "report.json", "report.md", "events.jsonl", "diff.patch",
                           "summary.json", "eval.json", "candidates.json"})


@dataclass
class Source:
    """One parsed Python file; ``rel`` is relative to the scan root (posix)."""
    rel: str
    path: Path
    text: str
    tree: ast.Module
    is_test: bool

    @property
    def lines(self) -> list[str]:
        from ariadne.features.complexity import split_lines
        return split_lines(self.text)


@dataclass
class Scan:
    root: Path
    files: list[Source]
    errors: list[dict[str, str]]


def clean(text: str) -> str:
    """Secret-redacted text (paths and echoed source)."""
    from ariadne.guard.policy import redact

    return redact(str(text))


def matches(rel: str, patterns: Iterable[str]) -> bool:
    """``rel`` (or its basename) matches one of the fnmatch ``patterns``; ``dir/`` matches everything below."""
    name = rel.rsplit("/", 1)[-1]
    for p in patterns:
        if fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(name, p):
            return True
        if p.endswith("/") and (rel.startswith(p) or f"/{p}" in f"/{rel}"):
            return True
        if p.startswith("**/") and fnmatch.fnmatchcase(rel, p[3:]):
            return True
    return False


def collect(repo: Path | None, paths: list[Path] | None = None, *, include: list[str] | None = None,
            exclude: list[str] | None = None, exclude_dirs: list[str] | None = None,
            include_tests: bool = True) -> Scan:
    """Parse the selected ``.py`` files. ValueError when nothing to scan was given or a path is missing."""
    from ariadne.eval.groundtruth import DEFAULT_EXCLUDE_DIRS, _iter_py_files, _read_source
    from ariadne.features._residue_scan_ast import is_test_path

    paths = list(paths or [])
    if repo is None and not paths:
        raise ValueError("nothing to scan: pass --repo DIR and/or explicit file/directory paths")
    root = (repo.expanduser().resolve() if repo is not None else Path.cwd().resolve())
    if repo is not None and not root.is_dir():
        raise ValueError(f"repo is not a directory: {root}")
    skip = set(DEFAULT_EXCLUDE_DIRS) | set(EXTRA_SKIP_DIRS) | set(exclude_dirs or [])
    targets: list[Path] = []
    for raw in paths:
        p = raw.expanduser()
        if not p.is_absolute() and not p.exists() and repo is not None and (root / p).exists():
            p = root / p
        p = p.resolve()
        if p.is_dir():
            targets.extend(_iter_py_files(p, skip))
        elif p.is_file():
            if p.suffix != ".py":
                raise ValueError(f"not a Python file: {p}")
            targets.append(p)
        else:
            raise ValueError(f"path not found: {raw}")
    if not paths:
        targets = list(_iter_py_files(root, skip))
    seen: set[Path] = set()
    files: list[Source] = []
    errors: list[dict[str, str]] = []
    for path in targets:
        if path in seen:
            continue
        seen.add(path)
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = path.as_posix()
        if include and not matches(rel, include):
            continue
        if exclude and matches(rel, exclude):
            continue
        test = is_test_path(rel)
        if test and not include_tests:
            continue
        try:
            text = _read_source(path)
            tree = ast.parse(text, filename=rel)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": clean(rel), "error": f"{type(e).__name__}: {e}"})
            continue
        files.append(Source(rel, path, text, tree, test))
    files.sort(key=lambda s: s.rel)
    return Scan(root, files, errors)


def scan_from_args(args: argparse.Namespace, opts: dict[str, Any], *, default_tests: bool = True) -> Scan:
    """``collect`` driven by the common CLI options plus ``opts`` (feature config: include/exclude lists)."""
    include = [*(opts.get("include") or []), *(args.include or [])]
    exclude = [*(opts.get("exclude") or []), *(args.exclude or [])]
    tests = default_tests if args.include_tests is None else args.include_tests
    return collect(args.repo, args.paths, include=include, exclude=exclude,
                   exclude_dirs=[*(opts.get("exclude_dirs") or []), *(args.exclude_dir or [])], include_tests=tests)


def check_out(out: Path) -> Path:
    """``--out`` must be a new file path, never a directory or a run artifact."""
    out = out.expanduser().resolve()
    if out.is_dir():
        raise ValueError(f"--out must be a file path, not a directory: {out}")
    if out.name in RUN_ARTIFACTS or ((out.parent / "plan.json").is_file() and (out.parent / "events.jsonl").is_file()):
        raise ValueError(f"--out must not write into a run's artifacts: {out}")
    return out


def emit(args: argparse.Namespace, rendered: str, summary: dict[str, Any]) -> None:
    """Print ``rendered``, or write it to ``--out`` and print a short JSON summary."""
    if getattr(args, "out", None):
        out = check_out(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        print(json.dumps({"out": str(out), "format": args.format, **summary}, indent=2, default=str))
    else:
        print(rendered, end="" if rendered.endswith("\n") else "\n")


def to_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str) + "\n"


def add_scan_args(p: argparse.ArgumentParser, formats: tuple[str, ...]) -> None:
    p.add_argument("paths", nargs="*", type=Path, help="files or directories to scan (default: all of --repo)")
    p.add_argument("--repo", type=Path, default=None, help="repository root to scan (paths are reported relative "
                                                            "to it)")
    p.add_argument("--include", action="append", metavar="GLOB", help="only files matching this glob (repeatable)")
    p.add_argument("--exclude", action="append", metavar="GLOB", help="skip files matching this glob (repeatable)")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--include-tests", dest="include_tests", action="store_true", default=None,
                   help="also scan test files")
    p.add_argument("--no-tests", dest="include_tests", action="store_false", help="skip test files")
    p.add_argument("--format", choices=formats, default=formats[0], help=f"output format (default {formats[0]})")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")


def docstring_node(node: ast.AST) -> ast.Constant | None:
    """The docstring expression of a module/class/function, if any."""
    body = getattr(node, "body", None)
    if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
            and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        return body[0].value
    return None


def decorator_names(node: ast.AST) -> list[str]:
    """Dotted names of a definition's decorators (calls reduced to their callee)."""
    return [ast.unparse(d.func if isinstance(d, ast.Call) else d) for d in getattr(node, "decorator_list", [])]
