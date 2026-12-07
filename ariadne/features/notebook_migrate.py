"""Jupyter notebook migration: find ``source_api`` uses in ``.ipynb`` code cells and apply the spec's rules.

Usage::

    python -m ariadne notebooks --repo path/to/repo --spec specs/requests-to-httpx.json        # dry run (JSON)
    python -m ariadne notebooks --repo R --spec S --diff                                       # dry run, cell diff
    python -m ariadne notebooks --repo R --spec S --patch nb.patch --out nb.json               # artifacts
    python -m ariadne notebooks --repo R --spec S --path notebooks/demo.ipynb --write          # apply
    python -m ariadne notebooks --repo R --spec S --check                                      # CI gate

Every ``.ipynb`` under ``--repo`` (or under the ``--path`` files/directories) is parsed as JSON.
Notebooks whose kernel language is not Python, nbformat 3 notebooks and files that are not
notebook JSON are reported and skipped. Each code cell is parsed with ``ast`` after IPython syntax
(line/cell magics, ``!shell`` escapes, ``obj?`` help, ``x = !cmd``) is masked line by line, so line
numbers within the cell stay exact; masked lines are never scanned or rewritten, and a cell owned
by a non-Python cell magic (``%%bash``, ``%%writefile``...) is skipped. Names resolve through the
imports of earlier cells, as in a running kernel; a cell that does not parse falls back to a
literal scan (``confirmed_by: "regex"``) and is never rewritten.

Each site gives the notebook path, cell index (and nbformat ``id``), 1-based line within the
cell, the ``source_api`` entry, a ``kind`` (import, call, except, reference, regex) and whether the
rules rewrite it. Rules are applied like the offline planner applies them: ``scope="line"`` to
site lines, ``scope="import"`` (or the module rename implied by source/target APIs) to imports
of a source module, ``scope="file"`` when ``file_match`` matches the notebook path, and a
``scope="keep"`` match on the notebook's code pins it to the source API. Missing imports are
repaired notebook-wide. A rewritten cell that would no longer parse is left unchanged.

Nothing is written without ``--write`` (alias ``--yes``): the default is a dry run that reports
the per-cell unified diff. Writes keep cell outputs, execution counts, metadata and key order, and
reproduce the file's JSON layout (nbformat's ``indent=1`` + trailing newline when the original
layout cannot be reproduced exactly; reported as ``format_preserved: false``). Files are
replaced atomically and only when unchanged since they were read. ``--patch`` writes a
``git apply``-able patch of the JSON files; ``--out`` the JSON report. Snippets and diffs pass
through ``guard.policy.redact``.

Exit codes: 0 ok; 1 with ``--check`` when any site is found or a notebook could not be read, or
when a ``--write`` failed; 2 bad input.

Config (``features.notebooks``, all optional): ``exclude_dirs`` (added to the indexer's
excludes), ``python_cell_magics`` (cell magics whose body is Python), ``max_notebook_bytes``,
``max_sites`` (sites listed in the output), ``snippet_chars``.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "notebooks",
    "summary": "Jupyter notebook support: AST-scan .ipynb code cells (magics/!shell masked) for source_api uses "
               "and apply the spec's rules to cells (dry-run diff; --write keeps outputs and JSON layout)",
    "commands": ["notebooks"],
}

DEFAULTS: dict[str, Any] = {
    "exclude_dirs": [],
    "python_cell_magics": ["time", "timeit", "capture", "prun", "debug"],
    "max_notebook_bytes": 50_000_000,
    "max_sites": 2000,
    "snippet_chars": 200,
}


@dataclass
class Context:
    """Per-run settings shared by every notebook."""
    repo: Path
    spec: Any
    rules: Any
    entries: set[str]
    modules: set[str]
    magics: frozenset[str]
    max_bytes: int
    snippet_chars: int


@dataclass
class NotebookResult:
    path: str
    status: str                                     # changed | unchanged | kept | skipped | error
    reason: str = ""
    n_code_cells: int = 0
    sites: list[dict[str, Any]] = field(default_factory=list)
    cells_changed: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    format_preserved: bool = True
    cell_diff: str = ""
    json_diff: str = ""
    raw_sha: str = ""
    new_text: str | None = None
    written: bool = False

    def summary(self) -> dict[str, Any]:
        keys = ("path", "status", "reason", "n_code_cells", "cells_changed", "notes", "warnings",
                "format_preserved", "written")
        out = {k: getattr(self, k) for k in keys}
        out["n_sites"] = len(self.sites)
        return out


def _excluded(cfg: dict[str, Any], extra: list[str]) -> set[str]:
    from ariadne.index.chunker import ALWAYS_EXCLUDED_DIRS, DEFAULT_EXCLUDE_DIRS

    configured = (cfg.get("index") or {}).get("exclude_dirs", DEFAULT_EXCLUDE_DIRS)
    return {str(d).strip("/") for d in [*configured, *extra]} | set(ALWAYS_EXCLUDED_DIRS)


def _inside(repo: Path, path: Path) -> Path:
    resolved = (path if path.is_absolute() else repo / path).resolve()
    if resolved != repo and repo not in resolved.parents:
        raise ValueError(f"path {path} is outside the repo {repo}")
    return resolved


def find_notebooks(repo: Path, paths: list[Path], excluded: set[str]) -> list[Path]:
    """Sorted ``.ipynb`` files under ``paths`` (default: the repo), skipping excluded directories."""
    found: set[Path] = set()
    for root in [_inside(repo, p) for p in paths] or [repo]:
        if root.is_file():
            if root.suffix != ".ipynb":
                raise ValueError(f"not a notebook: {root}")
            found.add(root)
            continue
        if not root.is_dir():
            raise ValueError(f"path not found: {root}")
        for dirpath, dirnames, filenames in os.walk(root):
            rel_dir = Path(dirpath).relative_to(repo).as_posix()
            dirnames[:] = sorted(d for d in dirnames if d not in excluded
                                 and (f"{rel_dir}/{d}" if rel_dir != "." else d) not in excluded)
            for name in filenames:
                if name.endswith(".ipynb"):
                    real = Path(dirpath, name).resolve()
                    if repo in real.parents:  # symlinks leaving the repo are ignored
                        found.add(real)       # a link and its target are one notebook
    return sorted(found)


def _site_dict(ctx: Context, rel: str, idx: int, cell: dict[str, Any], lines: list[str], site: Any,
               changed: set[int]) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    snippet = lines[site.line - 1].strip() if site.line - 1 < len(lines) else ""
    return {
        "id": f"{rel}::cell{idx}#{site.line}",
        "path": rel, "cell": idx, "cell_id": cell.get("id", ""),
        "line": site.line, "end_line": site.end_line, "api": site.api, "kind": site.kind,
        "confirmed_by": site.confirmed_by,
        "snippet": redact(snippet)[:ctx.snippet_chars],
        "rewritten": any(i in changed for i in range(site.line - 1, site.end_line)),
    }


def _cell_diff(rel: str, idx: int, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(_nl(old).splitlines(keepends=True), _nl(new).splitlines(keepends=True),
                                        f"a/{rel} [cell {idx}]", f"b/{rel} [cell {idx}]", lineterm="\n", n=2))


def _nl(text: str) -> str:
    return text if not text or text.endswith("\n") else text + "\n"


def _scan_and_rewrite(ctx: Context, res: NotebookResult, nb: dict[str, Any], keep_note: str) -> dict[int, str]:
    """Fill ``res.sites``/notes/warnings; returns cell index -> rewritten text for Python code cells."""
    from ariadne.features._notebook_migrate_cells import mask_cell, scan_cell
    from ariadne.features._notebook_migrate_rewrite import cell_text, rewrite_cell

    aliases: dict[str, str] = {}
    texts: dict[int, str] = {}
    existing = frozenset(ln.strip() for c in nb["cells"] if isinstance(c, dict) and c.get("cell_type") == "code"
                         for ln in cell_text(c).split("\n"))
    for idx, cell in enumerate(nb["cells"]):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        res.n_code_cells += 1
        original = cell_text(cell)
        masked = mask_cell(original, ctx.magics)
        scan = scan_cell(masked, ctx.entries, ctx.modules, aliases)
        if not scan.parsed and scan.sites:
            res.warnings.append(f"cell {idx} does not parse ({scan.error}); sites found by text, not rewritten")
        rewrite = None if keep_note else rewrite_cell(masked, scan, ctx.rules, res.path, ctx.magics, existing)
        if rewrite and rewrite.error:
            res.warnings.append(f"cell {idx}: {rewrite.error}")
        changed = rewrite.changed_lines if rewrite else set()
        res.sites += [_site_dict(ctx, res.path, idx, cell, masked.lines, s, changed) for s in scan.sites]
        if masked.python:
            texts[idx] = rewrite.text if rewrite else original
        if rewrite and rewrite.changed_lines:
            res.notes += rewrite.notes
    return texts


def process_notebook(ctx: Context, path: Path) -> NotebookResult:
    """Scan one notebook and compute its rewritten text (``new_text``) without writing anything."""
    from ariadne.features._notebook_migrate_rewrite import (
        cell_text, detect_format, dump_notebook, fix_imports, notebook_language, read_notebook, set_cell_text)

    rel = path.relative_to(ctx.repo).as_posix()
    res = NotebookResult(rel, "unchanged")
    try:
        nb, raw = read_notebook(path, ctx.max_bytes)
    except (OSError, ValueError) as e:
        return NotebookResult(rel, "error", reason=str(e))
    res.raw_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    language = notebook_language(nb)
    if language != "python":
        return NotebookResult(rel, "skipped", reason=f"kernel language is {language!r}, not python")
    code = "\n".join(cell_text(c) for c in nb["cells"] if isinstance(c, dict) and c.get("cell_type") == "code")
    keep_note = next((note for rx, note in ctx.rules.keep if rx.search(code)), "")
    originals = {i: cell_text(c) for i, c in enumerate(nb["cells"])
                 if isinstance(c, dict) and c.get("cell_type") == "code"}
    texts = _scan_and_rewrite(ctx, res, nb, keep_note)
    if keep_note:
        res.status, res.reason = "kept", f"kept on the source API by spec rule: {keep_note}"
        return res
    changed = [i for i in sorted(texts) if texts[i] != originals[i]]
    unparsed = frozenset(s["api"].split(".")[0] for s in res.sites if s["confirmed_by"] == "regex")
    texts, import_notes = fix_imports(texts, {i: originals[i] for i in texts}, changed, ctx.rules,
                                      ctx.modules, ctx.magics, unparsed)
    res.notes = list(dict.fromkeys(res.notes + import_notes))
    res.cells_changed = [i for i in sorted(texts) if texts[i] != originals[i]]
    if not res.cells_changed:
        return res
    fmt = detect_format(nb, raw)
    for i in res.cells_changed:
        set_cell_text(nb["cells"][i], texts[i])
    res.status, res.format_preserved = "changed", fmt.exact
    if not fmt.exact:
        res.warnings.append("original JSON layout not reproducible; written as nbformat (indent=1, newline)")
    res.new_text = dump_notebook(nb, fmt)
    res.cell_diff = "".join(_nl(_cell_diff(rel, i, originals[i], texts[i])) for i in res.cells_changed)
    res.json_diff = "".join(difflib.unified_diff(raw.splitlines(keepends=True), res.new_text.splitlines(keepends=True),
                                                 f"a/{rel}", f"b/{rel}"))
    return res


def atomic_write(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` (UTF-8, newlines as given) via a unique temp file in its directory.

    An existing file keeps its permission bits; a new one gets the umask default (mkstemp makes 0600).
    """
    try:
        mode = path.stat().st_mode & 0o7777
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_notebook(repo: Path, res: NotebookResult) -> None:
    """Replace the notebook with ``res.new_text`` if the file still holds what was scanned."""
    path = repo / res.path
    try:
        current = path.read_bytes().decode("utf-8")
        if hashlib.sha256(current.encode("utf-8")).hexdigest() != res.raw_sha:
            res.warnings.append("file changed since it was read; not written")
            return
        atomic_write(path, res.new_text or current)
        res.written = True
    except (OSError, UnicodeDecodeError) as e:
        res.warnings.append(f"write failed: {e}")


def build_report(ctx: Context, results: list[NotebookResult], *, write: bool, max_sites: int) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    sites = [s for r in results for s in r.sites]
    return {
        "repo": str(ctx.repo),
        "spec": ctx.spec.id,
        "mode": "write" if write else "dry-run",
        "n_notebooks": len(results),
        "n_sites": len(sites),
        "n_sites_rewritten": sum(1 for s in sites if s["rewritten"]),
        "n_notebooks_changed": sum(1 for r in results if r.status == "changed"),
        "n_cells_changed": sum(len(r.cells_changed) for r in results),
        "n_written": sum(1 for r in results if r.written),
        "by_status": dict(Counter(r.status for r in results)),
        "by_api": dict(Counter(s["api"] for s in sites).most_common()),
        "by_kind": dict(Counter(s["kind"] for s in sites).most_common()),
        "notebooks": [r.summary() for r in results],
        "sites": sites[:max_sites],
        "sites_truncated": len(sites) > max_sites,
        "diff": redact("".join(r.cell_diff for r in results)),
    }


def _context(args: argparse.Namespace, cfg: dict[str, Any], fc: dict[str, Any]) -> Context:
    from ariadne.features._notebook_migrate_cells import source_modules
    from ariadne.features._notebook_migrate_rewrite import compile_rules
    from ariadne.pipeline import load_spec

    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    spec = load_spec(args.spec)
    try:
        max_bytes, snippet_chars = int(fc["max_notebook_bytes"]), int(fc["snippet_chars"])
    except (TypeError, ValueError) as e:
        raise ValueError(f"features.notebooks: max_notebook_bytes and snippet_chars must be integers: {e}") from e
    return Context(repo, spec, compile_rules(spec), set(spec.source_api), source_modules(spec.source_api),
                   frozenset(str(m) for m in fc["python_cell_magics"]), max_bytes, snippet_chars)


def cmd_notebooks(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    fc = feature_config(cfg, "notebooks", DEFAULTS)
    ctx = _context(args, cfg, fc)
    paths = find_notebooks(ctx.repo, list(args.path or []), _excluded(cfg, list(fc["exclude_dirs"])))
    results = [process_notebook(ctx, p) for p in paths]
    if args.write:
        for res in results:
            if res.status == "changed":
                write_notebook(ctx.repo, res)
    report = build_report(ctx, results, write=args.write, max_sites=int(fc["max_sites"]))
    if args.patch:
        from ariadne.guard.policy import redact

        args.patch.parent.mkdir(parents=True, exist_ok=True)
        args.patch.write_text(redact("".join(r.json_diff for r in results)), encoding="utf-8")
        report["patch"] = str(args.patch)
    if args.out:
        import json

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    if args.diff:
        print(report["diff"], end="")
    else:
        _emit(report)
    failed_write = args.write and any(r.status == "changed" and not r.written for r in results)
    found = args.check and (report["n_sites"] or report["by_status"].get("error"))
    return 1 if failed_write or found else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("notebooks", help="scan Jupyter notebooks for source_api uses and apply the spec's rules "
                                         "to code cells (dry run; --write to apply)")
    _common(p)
    p.add_argument("--path", type=Path, action="append",
                   help="notebook file or directory inside the repo to limit the scan to (repeatable)")
    p.add_argument("--write", "--yes", dest="write", action="store_true",
                   help="write the rewritten notebooks (default: dry run)")
    p.add_argument("--diff", action="store_true", help="print the per-cell unified diff instead of JSON")
    p.add_argument("--patch", type=Path, default=None, help="write a git-apply-able patch of the notebook JSON here")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.add_argument("--check", action="store_true",
                   help="exit 1 when any source_api use is found or a notebook cannot be read")
    p.set_defaults(func=cmd_notebooks)
