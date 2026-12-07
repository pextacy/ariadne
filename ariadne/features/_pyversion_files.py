"""Shared helpers for the source-scanning features (pyversion, stdlib-removals, fstring-upgrade,
typing-modernize, globals-audit).

* ``add_scan_args`` -- the common ``--repo``/paths/``--include``/``--exclude``/``--format``/``--out``/
  ``--config``/``--set`` options;
* ``collect`` -- the ``.py`` files to scan (venvs, ``.git``, build and cache dirs skipped; globs applied);
* ``read_parse`` -- source text and AST of a file, errors returned instead of raised;
* ``Text`` -- AST (line, UTF-8 column) positions to string offsets, for token-exact edits;
* ``apply_edits`` / ``unified_diff`` / ``write_source`` -- the rewriters' edit, diff and ``--write`` path;
* ``parse_version`` / ``fmt_version`` -- ``"3.10"`` <-> ``(3, 10)``;
* ``emit`` -- print the rendered output, or write it to ``--out`` (never over a run artifact).
"""
from __future__ import annotations

import argparse
import ast
import difflib
import fnmatch
import os
import shutil
import tempfile
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ariadne.features._shared import md_cell_plain as md_cell

SKIP_DIRS: frozenset[str] = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "env", ".env", "node_modules", "__pycache__", "build", "dist",
    ".tox", ".nox", ".eggs", ".mypy_cache", ".pytest_cache", ".ruff_cache", "site-packages", ".ipynb_checkpoints",
})
RUN_ARTIFACTS: frozenset[str] = frozenset({
    "plan.json", "sites.json", "report.json", "events.jsonl", "diff.patch", "summary.json", "eval.json",
    "candidates.json",
})


@dataclass
class Source:
    path: Path
    rel: str


def parse_version(text: str, what: str = "version") -> tuple[int, int]:
    """``"3.10"`` -> ``(3, 10)``; ValueError for anything else."""
    parts = str(text).strip().split(".")
    try:
        if len(parts) < 2 or not all(p.isdigit() for p in parts[:2]):
            raise ValueError
        return int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f"{what} must look like 3.10, not {text!r}") from None


def fmt_version(v: tuple[int, int] | None) -> str | None:
    return None if v is None else f"{v[0]}.{v[1]}"


def _is_env_dir(d: Path) -> bool:
    return d.name in SKIP_DIRS or d.name.endswith(".egg-info") or (d / "pyvenv.cfg").is_file()


def _matches(rel: str, pattern: str) -> bool:
    pattern = pattern.strip().rstrip("/")
    if not pattern:
        return False
    return (fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, pattern + "/*")
            or fnmatch.fnmatch(posix_name(rel), pattern)
            or any(fnmatch.fnmatch(part, pattern) for part in rel.split("/")[:-1]))


def posix_name(rel: str) -> str:
    return rel.rsplit("/", 1)[-1]


def selected(rel: str, include: list[str], exclude: list[str]) -> bool:
    if include and not any(_matches(rel, p) for p in include):
        return False
    return not any(_matches(rel, p) for p in exclude)


def _walk(root: Path, extra_skip: set[str]) -> Iterable[Path]:
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in extra_skip and not _is_env_dir(Path(cur) / d))
        for name in sorted(files):
            if name.endswith(".py") and not (Path(cur) / name).is_symlink():
                yield Path(cur) / name


def collect(repo: Path | None, paths: list[Path] | None, include: list[str] | None = None,
            exclude: list[str] | None = None, exclude_dirs: Iterable[str] = ()) -> tuple[Path, list[Source]]:
    """(repo root, sources) for ``--repo`` and/or positional paths; ValueError when nothing is valid."""
    root = (repo or Path(".")).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"repo directory not found: {root}")
    skip = set(exclude_dirs)
    found: dict[Path, Source] = {}
    targets = [p.expanduser() for p in (paths or [])] or [root]
    for t in targets:
        t = t if t.is_absolute() or t.exists() else root / t
        t = t.resolve()
        if t.is_file():
            cands: Iterable[Path] = [t] if t.suffix == ".py" else []
        elif t.is_dir():
            cands = _walk(t, skip)
        else:
            raise ValueError(f"path not found: {t}")
        for p in cands:
            try:
                rel = p.relative_to(root).as_posix()
            except ValueError:
                rel = p.name
            if selected(rel, list(include or []), list(exclude or [])):
                found.setdefault(p, Source(p, rel))
    return root, sorted(found.values(), key=lambda s: s.rel)


def read_parse(src: Source) -> tuple[str | None, ast.Module | None, str | None]:
    """(text, tree, error) -- never raises for unreadable or unparsable files."""
    try:
        with tokenize.open(src.path) as f:
            text = f.read()
    except (OSError, SyntaxError, UnicodeDecodeError, LookupError) as e:
        return None, None, f"{type(e).__name__}: {e}"
    try:
        return text, ast.parse(text, filename=src.rel), None
    except (SyntaxError, ValueError, RecursionError) as e:
        return text, None, f"{type(e).__name__}: {e}"


class Text:
    """Maps AST positions (1-based line, UTF-8 byte column) to offsets into the decoded string."""

    def __init__(self, text: str):
        self.text = text
        self.lines = text.splitlines(keepends=True)
        self.starts = [0]
        for ln in self.lines:
            self.starts.append(self.starts[-1] + len(ln))

    def offset(self, line: int, col: int) -> int:
        if line - 1 >= len(self.lines):
            return len(self.text)
        raw = self.lines[line - 1].encode("utf-8")[:col]
        return self.starts[line - 1] + len(raw.decode("utf-8", errors="replace"))

    def start(self, node: ast.AST) -> int:
        return self.offset(node.lineno, node.col_offset)  # type: ignore[attr-defined]

    def end(self, node: ast.AST) -> int:
        return self.offset(node.end_lineno, node.end_col_offset)  # type: ignore[attr-defined]

    def segment(self, node: ast.AST) -> str:
        return self.text[self.start(node):self.end(node)]


def apply_edits(text: str, edits: list[tuple[int, int, str]]) -> str:
    """Apply non-overlapping (start, end, replacement) edits; ValueError when two overlap."""
    out: list[str] = []
    pos = 0
    for start, end, repl in sorted(edits):
        if start < pos:
            raise ValueError("overlapping edits")
        out.append(text[pos:start])
        out.append(repl)
        pos = end
    out.append(text[pos:])
    return "".join(out)


def unified_diff(rel: str, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        fromfile=f"a/{rel}", tofile=f"b/{rel}"))


def write_source(path: Path, text: str) -> None:
    """Atomic in-place rewrite that keeps the file's encoding cookie working (UTF-8 written) and its mode."""
    if path.is_symlink():
        raise ValueError(f"refusing to rewrite {path}: it is a symlink")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".ariadne-tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        shutil.copymode(path, tmp)  # mkstemp creates 0600: keep the original permissions (exec bit)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def redact(text: str) -> str:
    from ariadne.guard.policy import redact as _redact

    return _redact(text)


def add_scan_args(p: argparse.ArgumentParser, formats: tuple[str, ...]) -> None:
    p.add_argument("paths", nargs="*", type=Path, help="files or directories to scan (default: the whole --repo)")
    p.add_argument("--repo", type=Path, default=None, help="repository root (default: current directory)")
    p.add_argument("--include", action="append", default=[], metavar="GLOB",
                   help="only scan matching repo-relative paths (repeatable)")
    p.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                   help="skip matching repo-relative paths or directories (repeatable)")
    p.add_argument("--format", choices=formats, default=formats[0], help=f"output format (default {formats[0]})")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")


def load_conf(args: argparse.Namespace, name: str, defaults: dict[str, Any]) -> dict[str, Any]:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    return feature_config(_config(args), name, defaults)


def emit(rendered: str, out: Path | None, summary: dict[str, Any]) -> None:
    """Print ``rendered``, or write it to ``out`` and print ``summary`` as JSON."""
    import json

    if out is None:
        print(rendered, end="" if rendered.endswith("\n") else "\n")
        return
    path = out.expanduser().resolve()
    if path.is_dir() or path.name in RUN_ARTIFACTS or path.suffix == ".py":
        raise ValueError(f"--out must be a new report file path, not {path}")
    if (path.parent / "plan.json").is_file() and (path.parent / "events.jsonl").is_file() and path.exists():
        raise ValueError(f"--out would overwrite a file inside a run directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered if rendered.endswith("\n") else rendered + "\n", encoding="utf-8")
    print(json.dumps({"out": str(path), **summary}, indent=2, default=str))


def run_rewriter(sources: list[Source], rewrite: Any, *, write: bool) -> dict[str, Any]:
    """Run ``rewrite(text, tree, rel) -> (new_text, changes, skipped)`` over ``sources``.

    The new text must parse, or the file is reported under ``errors`` and left alone. With ``write``
    changed files are rewritten in place (atomically); otherwise nothing is touched.
    """
    files: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    diffs: list[str] = []
    for src in sources:
        text, tree, err = read_parse(src)
        rel = redact(src.rel)
        if tree is None or text is None:
            errors.append({"path": rel, "error": redact(err or "")[:200]})
            continue
        new, changes, skipped = rewrite(text, tree, src.rel)
        if new != text:
            try:
                ast.parse(new, filename=src.rel)
            except (SyntaxError, ValueError) as e:
                errors.append({"path": rel, "error": f"rewrite produced invalid code, file left alone: {e}"})
                continue
        if not changes and not skipped:
            continue
        diff = unified_diff(src.rel, text, new) if new != text else ""
        if diff:
            diffs.append(redact(diff))
        if write and new != text:
            write_source(src.path, new)
        files.append({"path": rel, "changes": changes, "skipped": skipped, "written": bool(write and new != text)})
    return {
        "files": files, "errors": errors, "diff": "".join(diffs),
        "totals": {"files_changed": sum(1 for f in files if f["changes"]),
                   "changes": sum(len(f["changes"]) for f in files),
                   "skipped": sum(len(f["skipped"]) for f in files)},
        "written": write,
    }


def render_rewrite_md(title: str, rep: dict[str, Any]) -> str:
    t = rep["totals"]
    out = [f"## {title}", "", f"- Changes: {t['changes']} in {t['files_changed']} file(s)"
           + (" (written)" if rep["written"] else " (dry run)"), f"- Skipped: {t['skipped']}", ""]
    for f in rep["files"]:
        out.append(f"### `{md_cell(f['path'])}`")
        out.append("")
        out += [f"- L{c['line']}: `{md_cell(c['old'])}` -> `{md_cell(c['new'])}`" for c in f["changes"]]
        out += [f"- L{s['line']} skipped: {md_cell(s['reason'])} -- `{md_cell(s['text'])}`" for s in f["skipped"]]
        out.append("")
    if rep["errors"]:
        out += ["### Errors", ""] + [f"- `{md_cell(e['path'])}`: {md_cell(e['error'])}" for e in rep["errors"]]
    if rep["diff"]:
        out += ["", "```diff", rep["diff"].rstrip("\n"), "```"]
    return "\n".join(out) + "\n"


def emit_rewrite(args: argparse.Namespace, title: str, rep: dict[str, Any]) -> int:
    """Render ``rep`` per ``--format`` (json | diff | md); exit 1 with ``--check`` when changes remain."""
    import json

    if args.format == "diff":
        rendered = rep["diff"] or ""
    elif args.format == "md":
        rendered = render_rewrite_md(title, rep)
    else:
        rendered = json.dumps(rep, indent=2, default=str)
    if args.out is not None or rendered:
        emit(rendered, args.out, {"format": args.format, **rep["totals"], "written": rep["written"]})
    return 1 if getattr(args, "check", False) and rep["totals"]["changes"] and not rep["written"] else 0


def add_rewrite_args(p: argparse.ArgumentParser) -> None:
    add_scan_args(p, ("json", "diff", "md"))
    p.add_argument("--write", action="store_true", help="rewrite the files in place (default: dry run)")
    p.add_argument("--check", action="store_true", help="exit 1 when a dry run finds something to rewrite")
