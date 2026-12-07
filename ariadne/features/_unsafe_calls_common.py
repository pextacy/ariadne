"""Shared plumbing for the repo-scanning audits ``unsafe-calls``, ``tls-audit``, ``env-usage``,
``endpoints`` and ``perm-audit``.

* repo / path arguments (``--repo`` and/or positional paths), ``--include``/``--exclude`` globs and
  the directory walk that skips virtualenvs, ``.git``, build output and caches;
* import-alias aware name resolution for ``ast`` call sites, plus a tiny flow-insensitive tracker
  of HTTP client objects (``s = requests.Session()``, ``with httpx.Client() as c``);
* severity ordering, markdown cells, redaction and the guarded ``--out`` write.

Nothing here writes to the scanned repository.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import os
from pathlib import Path
from typing import Any, Iterator

from ariadne.features._shared import (dotted_name as target_text, import_aliases as collect_aliases, md_cell_or_empty as md_cell, read_source, redact_str as clean)
from ariadne.eval.groundtruth import _is_env_dir

SEVERITIES: tuple[str, ...] = ("high", "medium", "low", "info")
SKIP_DIRS: frozenset[str] = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "virtualenv", "node_modules", "__pycache__",
    "build", "dist", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".eggs", "site-packages",
    ".ariadne", "htmlcov", ".idea", ".vscode",
})
# Files a run directory holds: ``--out`` must never replace one of them.
RUN_ARTIFACTS: frozenset[str] = frozenset({
    "plan.json", "sites.json", "report.json", "report.md", "events.jsonl", "diff.patch", "summary.json",
    "eval.json", "candidates.json",
})
TEST_DIRS = {"test", "tests", "testing"}


def add_scan_args(p: argparse.ArgumentParser, formats: tuple[str, ...]) -> None:
    """Arguments every scanning command shares."""
    p.add_argument("paths", nargs="*", type=Path, help="files or directories to scan (default: --repo)")
    p.add_argument("--repo", type=Path, default=None, help="repository root (read-only); paths are relative to it")
    p.add_argument("--include", action="append", metavar="GLOB",
                   help="only scan files whose repo-relative path (or name) matches (repeatable)")
    p.add_argument("--exclude", action="append", metavar="GLOB",
                   help="skip files/dirs whose repo-relative path (or name) matches (repeatable)")
    p.add_argument("--format", choices=formats, default=formats[0], help=f"output format (default {formats[0]})")
    p.add_argument("--out", type=Path, default=None, help="write the output here; stdout then gets a JSON summary")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")


def resolve_roots(args: argparse.Namespace) -> tuple[Path, list[Path]]:
    """``(base, roots)``: the directory paths are reported relative to, and what to walk."""
    paths = list(getattr(args, "paths", None) or [])
    repo = getattr(args, "repo", None)
    if repo is None and not paths:
        raise ValueError("nothing to scan: give --repo and/or one or more paths")
    if repo is not None:
        base = repo.expanduser().resolve()
        if not base.is_dir():
            raise ValueError(f"repo is not a directory: {repo}")
        roots = [(p if p.is_absolute() else base / p) for p in paths] or [base]
    else:
        roots = [p.expanduser() for p in paths]
        base = None  # type: ignore[assignment]
    out: list[Path] = []
    for r in roots:
        if not r.exists() and not r.is_symlink():
            raise ValueError(f"path does not exist: {r}")
        r = Path(os.path.abspath(r))
        if base is None and r.name:
            # Resolve the parent (like --repo's base) so base is a real path; the last component stays
            # as given so a symlink root is still reported as a symlink, never followed.
            r = r.parent.resolve() / r.name
        out.append(r)
    if base is None:
        dirs = [r if r.is_dir() and not r.is_symlink() else r.parent for r in out]
        base = Path(os.path.commonpath([str(d) for d in dirs]))
    return base, out


def _matches(rel: str, patterns: list[str]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    for pat in patterns:
        pat = pat.strip()
        if not pat:
            continue
        if pat.endswith("/"):
            if rel == pat[:-1] or rel.startswith(pat) or f"/{pat}" in f"/{rel}/":
                return True
            continue
        if fnmatch.fnmatchcase(rel, pat) or fnmatch.fnmatchcase(name, pat) or fnmatch.fnmatchcase(rel, f"{pat}/*") \
                or fnmatch.fnmatchcase(rel, f"*/{pat}"):
            return True
    return False


def walk(base: Path, roots: list[Path], *, include: list[str] | None = None, exclude: list[str] | None = None,
         skip_dirs: set[str] | frozenset[str] = SKIP_DIRS) -> Iterator[tuple[Path, str, str]]:
    """``(path, rel, kind)`` for every entry under ``roots``; kind is ``file``/``dir``/``symlink``/``other``.

    Symlinks are reported, never followed. Excluded dirs are pruned; ``include`` filters non-dirs only.
    """
    include, exclude = list(include or []), list(exclude or [])
    seen: set[str] = set()

    def rel_of(p: Path) -> str:
        try:
            return p.relative_to(base).as_posix() or "."
        except ValueError:
            return p.as_posix()

    def leaf(p: Path) -> Iterator[tuple[Path, str, str]]:
        rel = rel_of(p)
        if rel in seen or (exclude and _matches(rel, exclude)) or (include and not _matches(rel, include)):
            return
        seen.add(rel)
        kind = "symlink" if p.is_symlink() else "file" if p.is_file() else "other"
        yield p, rel, kind

    for root in roots:
        if root.is_symlink() or not root.is_dir():
            yield from leaf(root)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            keep = []
            for d in sorted(dirnames):
                full = dp / d
                rel = rel_of(full)
                if full.is_symlink():
                    filenames.append(d)
                    continue
                if d in skip_dirs or d.endswith(".egg-info") or _is_env_dir(full) or (exclude and _matches(rel, exclude)):
                    continue
                keep.append(d)
                if rel not in seen:
                    seen.add(rel)
                    yield full, rel, "dir"
            dirnames[:] = keep
            for name in sorted(filenames):
                yield from leaf(dp / name)


def iter_files(base: Path, roots: list[Path], *, suffixes: tuple[str, ...] | None = (".py",),
               include: list[str] | None = None, exclude: list[str] | None = None,
               skip_dirs: set[str] | frozenset[str] = SKIP_DIRS) -> Iterator[tuple[Path, str]]:
    """Regular files (no symlinks) whose suffix is in ``suffixes`` (None = all)."""
    for path, rel, kind in walk(base, roots, include=include, exclude=exclude, skip_dirs=skip_dirs):
        if kind == "file" and (suffixes is None or path.suffix in suffixes):
            yield path, rel


def is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    name = parts[-1]
    return (any(p in TEST_DIRS for p in parts[:-1]) or name.startswith("test_") or name.endswith("_test.py")
            or name == "conftest.py")


def dotted(node: ast.AST, aliases: dict[str, str], *, unresolved: bool = False) -> str | None:
    """``Name``/``Attribute`` chain resolved through imports; with ``unresolved`` bare names pass through."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    if node.id in aliases:
        head = aliases[node.id]
    elif unresolved:
        head = node.id
    else:
        return None
    return ".".join([head, *reversed(parts)])


def kwarg(call: ast.Call, name: str) -> ast.AST | None:
    return next((k.value for k in call.keywords if k.arg == name), None)


def const(node: ast.AST | None) -> Any:
    """The literal value of a Constant node, else a sentinel ``...`` (Ellipsis)."""
    return node.value if isinstance(node, ast.Constant) else ...


def is_literal(node: ast.AST | None) -> bool:
    """True for constants and containers of constants (no names, calls or f-strings)."""
    if node is None:
        return False
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False


def src(source: str, node: ast.AST, limit: int = 160) -> str:
    text = ast.get_source_segment(source, node) or ""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def docstring_nodes(tree: ast.AST) -> set[int]:
    """ids of the Constant nodes that are module/class/function docstrings."""
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


HTTP_CTORS: dict[str, str] = {
    "requests.Session": "requests", "requests.session": "requests", "requests.sessions.Session": "requests",
    "httpx.Client": "httpx", "httpx.AsyncClient": "httpx",
    "aiohttp.ClientSession": "aiohttp", "aiohttp.client.ClientSession": "aiohttp",
    "urllib3.PoolManager": "urllib3", "urllib3.ProxyManager": "urllib3",
    "urllib3.poolmanager.PoolManager": "urllib3",
}


def http_instances(tree: ast.AST, aliases: dict[str, str]) -> dict[str, tuple[str, ast.Call]]:
    """Receiver text -> (library, constructor call) for HTTP client objects built in this module.

    Handles ``s = requests.Session()``, ``self.c = c or httpx.Client(...)``, ``with ... as s`` and
    ``async with``. Flow-insensitive: the last constructor seen for a receiver wins.
    """
    found: dict[str, tuple[str, ast.Call]] = {}

    def ctor_of(value: ast.AST | None) -> tuple[str, ast.Call] | None:
        if isinstance(value, ast.BoolOp):
            for v in value.values:
                hit = ctor_of(v)
                if hit:
                    return hit
        if isinstance(value, ast.IfExp):
            return ctor_of(value.body) or ctor_of(value.orelse)
        if isinstance(value, ast.Call):
            name = dotted(value.func, aliases)
            if name in HTTP_CTORS:
                return HTTP_CTORS[name], value
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            hit = ctor_of(node.value)
            if hit:
                for t in node.targets:
                    key = target_text(t)
                    if key:
                        found[key] = hit
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            hit = ctor_of(node.value)
            key = target_text(node.target)
            if hit and key:
                found[key] = hit
        elif isinstance(node, ast.arg) and node.annotation is not None:
            ann = node.annotation
            if isinstance(ann, ast.BinOp):  # ``requests.Session | None``
                ann = ann.left
            if isinstance(ann, ast.Subscript) and dotted(ann.value, aliases) in ("typing.Optional", "Optional"):
                ann = ann.slice
            name = dotted(ann, aliases)
            if name in HTTP_CTORS and node.arg not in found:
                found[node.arg] = HTTP_CTORS[name], ast.Call(func=ann, args=[], keywords=[])
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                hit = ctor_of(item.context_expr)
                key = target_text(item.optional_vars) if item.optional_vars is not None else None
                if hit and key:
                    found[key] = hit
    return found


def check_severity(value: Any, what: str) -> str:
    value = str(value).strip().lower()
    if value not in SEVERITIES:
        raise ValueError(f"{what} must be one of {', '.join(SEVERITIES)}, got {value!r}")
    return value


def at_least(severity: str, floor: str) -> bool:
    return SEVERITIES.index(severity) <= SEVERITIES.index(floor)


def check_out_path(out: Path) -> Path:
    """``--out`` must be a new file path that does not replace a run artifact."""
    out = out.expanduser()
    if out.is_dir():
        raise ValueError(f"--out must be a file path, not a directory: {out}")
    resolved = out.resolve()  # a symlink must not lead the write onto a run artifact
    if out.name in RUN_ARTIFACTS or resolved.name in RUN_ARTIFACTS:
        raise ValueError(f"--out {out} would overwrite a run artifact name ({resolved.name}); choose another file")
    parent = resolved.parent
    if (parent / "events.jsonl").exists() or (parent / "plan.json").exists():
        raise ValueError(f"--out {out} points into a run directory; write elsewhere")
    return out


def emit_output(args: argparse.Namespace, rendered: str, summary: dict[str, Any]) -> None:
    """Print ``rendered`` or write it to ``--out`` (then print ``summary`` as JSON)."""
    from ariadne.cli import _emit

    if getattr(args, "out", None):
        out = check_out_path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered if rendered.endswith("\n") else rendered + "\n", encoding="utf-8")
        _emit({"out": str(out), "format": args.format, **summary})
    else:
        print(rendered, end="" if rendered.endswith("\n") else "\n")


def config_list(opts: dict[str, Any], key: str) -> list[str]:
    value = opts.get(key)
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"config {key} must be a list of strings")
    return list(value)


def scan_options(args: argparse.Namespace, name: str, defaults: dict[str, Any]) -> dict[str, Any]:
    """Defaults <- ``features.<name>`` config <- shared CLI flags (include/exclude)."""
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), name, defaults)
    opts["include"] = config_list(opts, "include") + list(getattr(args, "include", None) or [])
    opts["exclude"] = config_list(opts, "exclude") + list(getattr(args, "exclude", None) or [])
    opts["exclude_dirs"] = config_list(opts, "exclude_dirs")
    return opts


def skip_dirs(opts: dict[str, Any]) -> set[str]:
    return set(SKIP_DIRS) | set(opts.get("exclude_dirs") or [])
