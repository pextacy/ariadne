"""Tidy imports after a migration: drop unused source-package imports, add missing target ones.

A migration such as requests -> httpx rewrites call sites (``requests.get(`` ->
``httpx.get(``) but can leave ``import requests`` behind with nothing using it, or use
``httpx.`` in a file that never imported it. ``tidy-imports`` fixes both, per file:

* **remove** imports of the spec's *source* packages (top-level modules of
  ``source_api``) whose bound names are never read. ``import a, b`` and
  ``from pkg import (A, B)`` lose only the unused aliases; a statement that loses all
  of them is deleted line-for-line (``pass`` is left when a block would become empty,
  e.g. an ``if TYPE_CHECKING:`` block);
* **add** ``import <target>`` for each *target* package (top-level modules of
  ``target_api``) used as a name but bound nowhere in the file. When an unused
  ``import <source>`` is being removed at module level the new import takes its line;
  otherwise it goes into the leading import block in alphabetical position.

Usage is AST based: names read in code, forward-reference string annotations,
``# type:`` comments and module-level ``__all__``. Imports are never removed when they
carry ``# noqa`` (bare or with F401), are explicit re-exports (``from x import A as A``),
sit at module level of an ``__init__.py`` (package re-exports; config
``init_reexports``), are star imports, or are ``try/except ImportError`` fallbacks; such
imports are listed under ``kept`` with the reason. Every other byte of the file is
preserved: edits are minimal text spans, not a re-render of the module.

Usage::

    ariadne tidy-imports --repo ../target --spec specs/requests-to-httpx.json
    ariadne tidy-imports --repo ../target --spec specs/x.json --files pkg/api.py pkg/sub/
    ariadne tidy-imports --repo ../target --spec specs/x.json --run-dir runs/<id> --format diff
    ariadne tidy-imports --repo ../target --spec specs/x.json --write

The default is a dry run: JSON on stdout with per-file findings and the unified
``diff`` (``--format diff`` prints only the patch). ``--write`` (alias ``--yes``)
re-parses every edited file in memory first and writes nothing if any of them fails to
parse; files are then replaced atomically and re-read from disk, and a file that does not
parse after writing is restored together with every file written before it.
``--run-dir`` limits the scan to the Python files touched by a run's ``diff.patch``.

Exit codes: 0 ok (dry run or written), 1 ``--check`` found pending changes or a write
was aborted on a SyntaxError, 2 bad input.

Config (``features.tidy-imports``, all optional): ``exclude_dirs`` (directory names
skipped while walking the repo), ``init_reexports`` (true), ``add_missing`` (true),
``max_files`` (5000).
"""
from __future__ import annotations

import argparse
import ast
import difflib
import os
import re
import tempfile
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "tidy-imports",
    "summary": "remove unused source-package imports and add missing target imports after a migration",
    "commands": ["tidy-imports"],
}

DEFAULTS: dict[str, Any] = {
    "exclude_dirs": [".git", ".hg", ".svn", ".venv", "venv", "env", ".env", "node_modules", "__pycache__",
                     "build", "dist", ".tox", ".nox", ".eggs", ".mypy_cache", ".pytest_cache", ".ruff_cache",
                     "site-packages"],
    "init_reexports": True,
    "add_missing": True,
    "max_files": 5000,
}

_PKG_RE = re.compile(r"^[A-Za-z_]\w*$")
_DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+?)\s*$", re.M)


def packages_from_spec(spec: Any, sources: list[str] | None = None,
                       targets: list[str] | None = None) -> tuple[list[str], list[str]]:
    """(source packages, target packages): explicit overrides or the spec APIs' top-level modules."""
    src = sources or [s.split(".", 1)[0] for s in spec.source_api]
    tgt = targets or [t.split(".", 1)[0] for t in spec.target_api]
    src_u = list(dict.fromkeys(p.strip() for p in src if p and p.strip()))
    tgt_u = [p for p in dict.fromkeys(t.strip() for t in tgt if t and t.strip()) if p not in src_u]
    bad = [p for p in src_u + tgt_u if not _PKG_RE.match(p)]
    if bad:
        raise ValueError(f"not a top-level package name: {', '.join(bad)}")
    if not src_u:
        raise ValueError("no source package: the spec's source_api is empty and no --source was given")
    return src_u, tgt_u


def _walk_py(root: Path, excluded: set[str]) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded and not d.endswith(".egg-info"))
        # a symlinked file may point outside the repo; --write would also replace the link with a copy
        out.extend(p for p in (Path(dirpath) / f for f in sorted(filenames) if f.endswith(".py"))
                   if not p.is_symlink())
    return out


def _inside(repo: Path, path: Path) -> Path:
    from ariadne.guard.policy import repo_path_problems

    resolved = path.resolve()
    if resolved != repo and repo not in resolved.parents:
        raise ValueError(f"{path} is outside the repo {repo}")
    rel = resolved.relative_to(repo).as_posix()
    if rel != "." and (problems := repo_path_problems(repo, rel)):
        raise ValueError(problems[0])
    return resolved


def files_from_run_dir(run_dir: Path) -> list[str]:
    """Repo-relative Python files touched by ``<run_dir>/diff.patch``."""
    patch = run_dir / "diff.patch"
    if not patch.is_file():
        raise ValueError(f"run dir {run_dir} has no diff.patch")
    return sorted({m for m in _DIFF_FILE_RE.findall(patch.read_text(errors="replace")) if m.endswith(".py")})


def select_files(repo: Path, files: list[str] | None, settings: dict[str, Any]) -> list[Path]:
    """Python files to tidy: the given files/directories, or every ``*.py`` in the repo."""
    excluded = set(settings.get("exclude_dirs") or [])
    chosen: list[Path] = []
    for item in files if files is not None else ["."]:
        path = Path(item) if Path(item).is_absolute() else repo / item
        if not path.exists():
            raise ValueError(f"no such file or directory: {item}")
        path = _inside(repo, path)
        if path.is_dir():
            chosen.extend(_walk_py(path, excluded))
        elif path.suffix == ".py":
            chosen.append(path)
    unique = list(dict.fromkeys(chosen))
    limit = int(settings.get("max_files") or 0)
    if limit and len(unique) > limit:
        raise ValueError(f"{len(unique)} Python files selected, more than max_files={limit}; narrow --files")
    return unique


def tidy_file(path: Path, rel: str, sources: list[str], targets: list[str],
              settings: dict[str, Any]) -> tuple[dict[str, Any], str | None, str]:
    """(report entry, new text or None when unchanged, original text) for one file."""
    from ariadne.features._tidy_imports_scan import tidy_source

    entry: dict[str, Any] = {"path": rel}
    try:
        original = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return {**entry, "status": "unreadable", "error": f"{type(e).__name__}: {e}"}, None, ""
    try:
        res = tidy_source(original, sources, targets, is_init=path.name == "__init__.py",
                          init_reexports=bool(settings.get("init_reexports", True)),
                          add_missing=bool(settings.get("add_missing", True)))
    except SyntaxError as e:
        return {**entry, "status": "unparsable", "error": f"SyntaxError: {e.msg} (line {e.lineno})"}, None, original
    entry.update(status="changed" if res.changed else "clean", removed=res.removed, added=res.added, kept=res.kept)
    if not res.changed:
        return entry, None, original
    try:
        ast.parse(res.text, filename=rel)
    except SyntaxError as e:
        entry.update(status="invalid-result", error=f"SyntaxError after edit: {e.msg} (line {e.lineno})")
    return entry, res.text, original


def unified_diff(rel: str, old: str, new: str) -> str:
    lines = difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                 fromfile=f"a/{rel}", tofile=f"b/{rel}")
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


def _atomic_write(path: Path, text: str) -> None:
    mode = path.stat().st_mode & 0o7777
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tidy", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_all(changes: list[tuple[Path, str, str]]) -> str | None:
    """Write every (path, new, original); on a write error or post-write SyntaxError restore all and return why."""
    written: list[tuple[Path, str]] = []
    for path, new, original in changes:
        try:
            _atomic_write(path, new)
            written.append((path, original))
            ast.parse(path.read_bytes().decode("utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError) as e:
            for done, old in reversed(written):
                _atomic_write(done, old)
            return f"{path}: {type(e).__name__} after writing; all {len(written)} written file(s) restored"
    return None


def run_tidy(repo: Path, spec_path: Path, *, files: list[str] | None, run_dir: Path | None,
             sources: list[str] | None, targets: list[str] | None, settings: dict[str, Any],
             write: bool) -> tuple[dict[str, Any], str]:
    """Scan (and with ``write`` apply); returns (JSON report, combined unified diff)."""
    from ariadne.guard.policy import redact
    from ariadne.pipeline import load_spec

    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo {repo} is not a directory")
    spec = load_spec(spec_path)
    src, tgt = packages_from_spec(spec, sources, targets)
    if run_dir is not None:
        files = (files or []) + files_from_run_dir(run_dir.expanduser().resolve())
    paths = select_files(repo, files, settings)
    entries: list[dict[str, Any]] = []
    changes: list[tuple[Path, str, str]] = []
    diffs: list[str] = []
    for path in paths:
        rel = path.relative_to(repo).as_posix()
        entry, new, original = tidy_file(path, rel, src, tgt, settings)
        if entry["status"] != "clean" or entry.get("kept"):
            entries.append(entry)
        if new is not None:
            diffs.append(unified_diff(rel, original, new))
            if entry["status"] == "changed":
                changes.append((path, new, original))
    invalid = [e["path"] for e in entries if e["status"] == "invalid-result"]
    report: dict[str, Any] = {
        "repo": str(repo), "spec": spec.id, "source_packages": src, "target_packages": tgt,
        "mode": "write" if write else "dry-run",
        "n_files_scanned": len(paths), "n_files_changed": len(changes) + len(invalid),
        "n_imports_removed": sum(len(e.get("removed", [])) for e in entries),
        "n_imports_added": sum(len(e.get("added", [])) for e in entries),
        "n_unparsable": sum(1 for e in entries if e["status"] in ("unparsable", "unreadable")),
        "written": [], "aborted": None, "files": entries,
    }
    if write and changes:
        if invalid:
            report["aborted"] = f"edits would not parse in {', '.join(invalid)}; nothing written"
        else:
            report["aborted"] = write_all(changes)
            if report["aborted"] is None:
                report["written"] = [p.relative_to(repo).as_posix() for p, _, _ in changes]
    diff = redact("".join(diffs))
    report["diff"] = diff
    return report, diff


def cmd_tidy_imports(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    settings = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    if args.no_add:
        settings["add_missing"] = False
    if args.no_init_reexports:
        settings["init_reexports"] = False
    report, diff = run_tidy(args.repo, args.spec, files=args.files, run_dir=args.run_dir,
                            sources=args.source, targets=args.target, settings=settings, write=args.write)
    if args.format == "diff":
        print(diff, end="")
    else:
        _emit(report)
    if report["aborted"]:
        return 1
    pending = report["n_files_changed"] and not report["written"]
    return 1 if args.check and pending else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("tidy-imports", help=FEATURE["summary"],
                       description="Remove unused imports of the spec's source package and add missing imports "
                                   "of its target package. Dry run by default; --write applies.")
    _common(p)
    p.add_argument("--files", nargs="+", metavar="PATH",
                   help="files or directories to tidy, repo-relative or absolute (default: the whole repo)")
    p.add_argument("--run-dir", type=Path, default=None,
                   help="also tidy the .py files touched by this run's diff.patch (alone: only those)")
    p.add_argument("--source", action="append", metavar="PKG",
                   help="source package to clean up (repeatable; default: from the spec's source_api)")
    p.add_argument("--target", action="append", metavar="PKG",
                   help="target package to import when used (repeatable; default: from the spec's target_api)")
    p.add_argument("--no-add", action="store_true", help="only remove unused imports, never add target imports")
    p.add_argument("--no-init-reexports", action="store_true",
                   help="also remove unused module-level imports in __init__.py (not treated as re-exports)")
    p.add_argument("--write", "--yes", action="store_true", dest="write",
                   help="apply the edits (default: dry run printing the diff)")
    p.add_argument("--check", action="store_true", help="exit 1 when a dry run finds edits to make")
    p.add_argument("--format", choices=("json", "diff"), default="json",
                   help="json report (default, includes the diff) or the bare unified diff")
    p.set_defaults(func=cmd_tidy_imports)
