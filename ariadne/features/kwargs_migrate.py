"""AST-precise keyword-argument migration for calls to the spec's source API.

Usage::

    python -m ariadne kwargs-migrate --repo R --map kwargs.json                 # dry run: unified diff
    python -m ariadne kwargs-migrate --repo R --map kwargs.json --format json   # per-change report + diff
    python -m ariadne kwargs-migrate --repo R --spec S --map M --write          # edit the files
    python -m ariadne kwargs-migrate src/a.py src/b.py --map M --check          # exit 1 if a change is pending

The map is JSON ``{symbol: {old_kwarg: new_kwarg | null}}``; ``null`` drops the keyword, e.g.
``{"requests.get": {"allow_redirects": "follow_redirects", "verify_ssl": null}}``. Without
``--map`` it comes from the feature config ``features["kwargs-migrate"]["map"]``. With ``--spec``
only symbols listed in the spec's ``source_api`` are used (the rest are reported as ignored).

A call matches when its callee resolves through the file's imports to a map symbol:
``import requests`` / ``import requests as rq`` (``rq.get(...)``), ``from requests import get``
(``get(...)``), ``from requests import get as fetch``, and attribute chains such as
``requests.api.get``. Calls on objects (``session.get``) cannot be resolved statically and are
left alone. Imports are collected from every scope of a module; relative imports are ignored.

Edits use exact token positions: a rename replaces only the keyword's identifier; a drop removes
the ``name=value`` text plus one separating comma, or its whole line(s) when it stood alone, so
the rest of the formatting (quotes, wrapping, comments, CRLF line endings, a BOM) is preserved.
A rename that would duplicate a keyword the call already passes is skipped with a reason; a call
that also passes ``**kwargs`` is noted (keys inside it are not migrated). Every edited file is
re-parsed with ``ast`` and not written when the result would not parse.

Dry run by default (nothing is written); ``--write`` applies. Exit codes: 0 ok, 1 ``--check``
with pending changes or a file that could not be migrated safely, 2 bad input.
Config (``features["kwargs-migrate"]``): ``map``, ``skip_dirs``, ``max_files``, ``context_lines``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "kwargs-migrate",
    "summary": "AST-precise keyword-argument rename/drop for source_api calls (import aliases, from-imports) "
               "from a JSON map; token-exact edits, dry-run diff, --write applies after an ast check",
    "commands": ["kwargs-migrate"],
}

DEFAULTS: dict[str, Any] = {
    "map": {},
    "skip_dirs": [".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__", ".tox", ".nox",
                  ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist", ".eggs", "site-packages"],
    "max_files": 5000,
    "context_lines": 3,
}

_BOM = "\ufeff"


@dataclass
class FileResult:
    path: str
    original: str
    result: str
    changes: list[Any] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    bom: bool = False

    @property
    def changed(self) -> bool:
        return not self.error and self.result != self.original


def validate_map(raw: Any, origin: str) -> dict[str, dict[str, str | None]]:
    """Check the ``{symbol: {old: new|null}}`` shape and identifier names; raises ValueError."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"keyword map from {origin} must be a non-empty JSON object {{symbol: {{old: new|null}}}}")
    out: dict[str, dict[str, str | None]] = {}
    for symbol, mapping in raw.items():
        parts = str(symbol).split(".")
        if len(parts) < 2 or not all(p.isidentifier() for p in parts):
            raise ValueError(f"{origin}: symbol {symbol!r} must be a dotted name such as 'requests.get'")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"{origin}: {symbol} must map to a non-empty object of keyword renames")
        for old, new in mapping.items():
            if not str(old).isidentifier():
                raise ValueError(f"{origin}: {symbol}: {old!r} is not a keyword name")
            if new is not None and not (isinstance(new, str) and new.isidentifier()):
                raise ValueError(f"{origin}: {symbol}.{old} must map to a keyword name or null, got {new!r}")
            if new == old:
                raise ValueError(f"{origin}: {symbol}.{old} maps to itself")
        out[str(symbol)] = {str(k): v for k, v in mapping.items()}
    return out


def load_map(path: Path | None, fcfg: dict[str, Any]) -> tuple[dict[str, dict[str, str | None]], str]:
    if path is not None:
        if not path.is_file():
            raise ValueError(f"map file not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"map file {path} is not valid JSON: {e}") from e
        return validate_map(raw, str(path)), str(path)
    if not fcfg.get("map"):
        raise ValueError('no keyword map: pass --map FILE or set features["kwargs-migrate"]["map"] in the config')
    return validate_map(fcfg["map"], "config features.kwargs-migrate.map"), "config"


def restrict_to_spec(kwmap: dict[str, dict[str, str | None]], source_api: list[str]
                     ) -> tuple[dict[str, dict[str, str | None]], list[str]]:
    """Keep the map symbols the spec lists in ``source_api``; return (kept map, ignored symbols)."""
    allowed = {a.strip() for a in source_api}
    kept = {s: m for s, m in kwmap.items() if s in allowed}
    if not kept:
        raise ValueError("none of the map's symbols is in the spec's source_api")
    return kept, sorted(set(kwmap) - set(kept))


def iter_python_files(repo: Path, skip_dirs: list[str], max_files: int) -> list[Path]:
    out: list[Path] = []
    skip = set(skip_dirs)
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in skip and not d.endswith(".egg-info"))
        for name in sorted(files):
            if name.endswith(".py") and not os.path.islink(os.path.join(root, name)):
                out.append(Path(root) / name)
                if len(out) >= max_files:
                    return out
    return out


def _read(path: Path) -> tuple[str, bool]:
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            text = fh.read()
    except UnicodeDecodeError as e:
        raise ValueError(f"not UTF-8: {e}") from e
    return (text[1:], True) if text.startswith(_BOM) else (text, False)


def migrate_file(path: Path, label: str, kwmap: dict[str, dict[str, str | None]]) -> FileResult:
    """Plan and apply the map to one file in memory; problems land in ``error``."""
    from ariadne.features._kwargs_migrate_ast import migrate_text

    try:
        text, bom = _read(path)
    except (OSError, ValueError) as e:
        return FileResult(label, "", "", error=f"cannot read: {e}")
    fr = FileResult(label, text, text, bom=bom)
    try:
        fr.result, plan = migrate_text(text, kwmap)
    except (SyntaxError, ValueError) as e:
        fr.error = f"does not parse: {e}"
        return fr
    fr.changes, fr.notes = plan.changes, plan.notes
    if fr.result != text:
        import ast

        try:
            ast.parse(fr.result)
        except SyntaxError as e:
            fr.error = f"result would not parse (line {e.lineno}: {e.msg}); file left unchanged"
    return fr


def write_file(path: Path, fr: FileResult) -> None:
    """Atomic in-place replace that keeps the file's mode, BOM and line endings."""
    from ariadne.features.notebook_migrate import atomic_write

    atomic_write(path, (_BOM if fr.bom else "") + fr.result)


def unified_diff(results: list[FileResult], context: int) -> str:
    from ariadne.guard.policy import redact

    out: list[str] = []
    for fr in results:
        if not fr.changed:
            continue
        lines = difflib.unified_diff(fr.original.splitlines(keepends=True), fr.result.splitlines(keepends=True),
                                     fromfile=f"a/{fr.path.lstrip('/')}", tofile=f"b/{fr.path.lstrip('/')}", n=context)
        out.append("".join(ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n" for ln in lines))
    return redact("".join(out))


def _change_row(c: Any) -> dict[str, Any]:
    row = {"line": c.line, "symbol": c.symbol, "old": c.old, "new": c.new,
           "action": "skip" if c.skipped else ("drop" if c.new is None else "rename")}
    if c.skipped:
        row["reason"] = c.skipped
    return row


def report(results: list[FileResult], *, source: str, ignored: list[str], written: list[str], dry_run: bool,
           context: int) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    rows = [{"path": fr.path, "changed": fr.changed, "error": redact(fr.error) or None,
             "changes": [_change_row(c) for c in fr.changes], "notes": fr.notes}
            for fr in results if fr.changes or fr.notes or fr.error]
    all_changes = [c for fr in results for c in fr.changes]
    return {
        "map_source": source, "ignored_symbols": ignored, "dry_run": dry_run,
        "n_files_scanned": len(results),
        "n_files_changed": sum(fr.changed for fr in results),
        "n_renamed": sum(1 for c in all_changes if not c.skipped and c.new is not None),
        "n_dropped": sum(1 for c in all_changes if not c.skipped and c.new is None),
        "n_skipped": sum(1 for c in all_changes if c.skipped),
        "errors": [{"path": fr.path, "error": redact(fr.error)} for fr in results if fr.error],
        "written": written, "files": rows, "diff": unified_diff(results, context),
    }


def _targets(args: argparse.Namespace, fcfg: dict[str, Any]) -> list[tuple[Path, str]]:
    if bool(args.files) == bool(args.repo):
        raise ValueError("give --repo DIR or FILE arguments (not both)")
    if args.repo:
        repo = args.repo.expanduser().resolve()
        if not repo.is_dir():
            raise ValueError(f"repo is not a directory: {repo}")
        files = iter_python_files(repo, list(fcfg["skip_dirs"]), int(fcfg["max_files"]))
        return [(p, p.relative_to(repo).as_posix()) for p in files]
    out = []
    for p in args.files:
        if not p.is_file():
            raise ValueError(f"not a file: {p}")
        out.append((p, p.as_posix()))
    return out


def cmd_kwargs_migrate(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    fcfg = feature_config(cfg, "kwargs-migrate", DEFAULTS)
    kwmap, source = load_map(args.map, fcfg)
    ignored: list[str] = []
    if args.spec is not None:
        from ariadne.pipeline import load_spec

        kwmap, ignored = restrict_to_spec(kwmap, load_spec(args.spec).source_api)
    context = int(args.context if args.context is not None else fcfg["context_lines"])
    targets = _targets(args, fcfg)
    results = [migrate_file(path, label, kwmap) for path, label in targets]
    written: list[str] = []
    if args.write:
        for (path, _), fr in zip(targets, results, strict=True):
            if fr.changed:
                write_file(path, fr)
                written.append(fr.path)
    if args.format == "json":
        _emit(report(results, source=source, ignored=ignored, written=written, dry_run=not args.write,
                     context=context))
    else:
        sys.stdout.write(unified_diff(results, context))
        for fr in results:
            if fr.error:
                print(f"kwargs-migrate: {fr.path}: {fr.error}", file=sys.stderr)
    pending = any(fr.changed for fr in results) and not args.write
    return 1 if any(fr.error for fr in results) or (args.check and pending) else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("kwargs-migrate", help="rename/drop keyword arguments of source_api calls from a JSON map "
                                              "(AST-resolved, token-exact); dry-run diff, --write applies")
    _common(p, repo=False, spec=False)
    p.add_argument("files", nargs="*", type=Path, metavar="FILE", help="python files (instead of --repo)")
    p.add_argument("--repo", type=Path, default=None, help="scan every .py file of this repo")
    p.add_argument("--spec", type=Path, default=None, help="only use map symbols in this spec's source_api")
    p.add_argument("--map", type=Path, default=None,
                   help='JSON {"symbol": {"old_kwarg": "new_kwarg" | null}} (default: feature config map)')
    p.add_argument("--format", choices=("diff", "json"), default="diff", help="output format (default diff)")
    p.add_argument("--context", type=int, default=None, help="diff context lines (default 3)")
    p.add_argument("--write", action="store_true", help="apply the changes (default: dry run)")
    p.add_argument("--check", action="store_true", help="exit 1 when changes are pending (dry run)")
    p.set_defaults(func=cmd_kwargs_migrate)
