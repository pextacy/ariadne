"""``# TODO(ariadne): <reason>`` markers for the sites a run left behind.

Usage::

    python -m ariadne todos --run runs/<run>                     # list skipped/rolled-back sites + dry-run diff
    python -m ariadne todos --run runs/<run> --format diff       # only the diff of the markers to insert
    python -m ariadne todos --run runs/<run> --write             # insert the markers into the repo
    python -m ariadne todos --list --repo R                      # existing TODO(ariadne) markers in a repo
    python -m ariadne todos --remove --repo R [--write]          # remove them (dry-run diff without --write)

Sites come from the run's ``sites.json`` (else ``report.json``) and are kept when their status is
in ``statuses`` (default skipped, rolled_back, failed). Each site is located in the current file:
its recorded line if that still holds the snippet's first line, else the nearest line within
``search_window`` that does (sites whose code is gone are reported as ``not-found``). In Python
files the marker goes above the innermost *statement* holding the site (above its decorators),
so it never lands inside a multi-line string or call; in other ``#``-comment files (TOML, INI/CFG,
YAML, requirements) above the line itself. The marker copies the indentation and line ending of
the line below it. Several sites in one statement share one marker (reasons joined with ``; ``).
Re-running is idempotent: a statement whose line above already is a ``TODO(ariadne)`` marker is
left alone. Reasons are redacted, put on one line and cut at ``max_reason_chars``.

Without ``--write`` nothing changes on disk. Exit codes: 0 ok, 2 bad input.
Config (``features.todos``): ``statuses``, ``search_window``, ``max_reason_chars``, ``skip_dirs``.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "todos",
    "summary": "list the sites a run skipped/rolled back and insert idempotent '# TODO(ariadne): <reason>' "
               "markers above them (dry-run diff, --write); --list / --remove existing markers",
    "commands": ["todos"],
}

DEFAULTS: dict[str, Any] = {
    "statuses": ["skipped", "rolled_back", "failed"],
    "search_window": 200,
    "max_reason_chars": 160,
    "skip_dirs": [".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__", ".tox", ".nox",
                  ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist", ".eggs", "site-packages"],
}

TAG = "TODO(ariadne)"
_MARKER_RE = re.compile(r"^[ \t]*#\s*TODO\(ariadne\):?\s?(.*?)\s*$")
_HASH_COMMENT_SUFFIXES = (".py", ".pyi", ".toml", ".cfg", ".ini", ".txt", ".in", ".yaml", ".yml", ".sh", ".conf")
_HASH_COMMENT_NAMES = ("Pipfile", "Dockerfile", "Makefile", ".gitignore")


@dataclass
class Target:
    """One site the run left behind and where its marker goes."""
    site_id: str
    path: str
    line: int
    status: str
    reason: str
    snippet: str = ""
    anchor: int | None = None       # 0-based line index the marker goes above
    state: str = "pending"          # pending | already-marked | not-found | unsupported | unreadable
    detail: str = ""


@dataclass
class FileEdit:
    path: str
    original: list[str]
    lines: list[str]
    markers: dict[int, list[str]] = field(default_factory=dict)  # anchor -> reasons


def clean_reason(text: str, limit: int) -> str:
    from ariadne.guard.policy import redact

    one = " ".join(redact(str(text)).split())
    return one if len(one) <= limit else one[: max(limit - 3, 1)].rstrip() + "..."


def read_lines(path: Path) -> list[str]:
    """Lines with their endings preserved (``\\r\\n`` stays), decoded as UTF-8."""
    with open(path, encoding="utf-8", newline="") as fh:
        return fh.read().splitlines(keepends=True)


def _eol(line: str) -> str:
    return "\r\n" if line.endswith("\r\n") else "\n"


def _indent(line: str) -> str:
    m = re.match(r"[ \t]*", line)
    return m.group() if m else ""


def supports_hash_comments(rel: str) -> bool:
    name = Path(rel).name
    return name.endswith(_HASH_COMMENT_SUFFIXES) or name in _HASH_COMMENT_NAMES


def locate(lines: list[str], line: int, snippet: str, window: int) -> int | None:
    """0-based index of the site's line: the recorded line if it still matches, else the nearest match."""
    first = next((ln.strip() for ln in str(snippet).splitlines() if ln.strip()), "")
    n = len(lines)
    if not first:
        return line - 1 if 1 <= line <= n else None
    for delta in range(window + 1):
        for cand in ((line + delta, line - delta) if delta else (line,)):
            if 1 <= cand <= n and lines[cand - 1].strip() == first:
                return cand - 1
    return None


def statement_anchor(tree: ast.Module, index: int) -> int:
    """0-based first line (decorators included) of the innermost statement holding line ``index``."""
    best: tuple[int, int] | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
        end = (node.end_lineno or node.lineno) - 1
        inner = (node.body[0].lineno - 1) if isinstance(getattr(node, "body", None), list) and node.body else None
        if inner is not None and index >= inner:
            continue  # the line is inside the compound statement's body: a child statement is closer
        if start <= index <= end and (best is None or end - start < best[1] - best[0]):
            best = (start, end)
    return best[0] if best else index


def plan_markers(repo: Path, sites: list[dict[str, Any]], fcfg: dict[str, Any]) -> tuple[list[Target], dict[str, FileEdit]]:
    """Targets for every left-behind site and the per-file marker insertions (in memory)."""
    statuses = set(fcfg["statuses"])
    limit = int(fcfg["max_reason_chars"])
    targets = [Target(str(s.get("id") or f"{s['path']}:{s['line']}"), s["path"], int(s["line"]), str(s.get("status")),
                      clean_reason(s.get("skip_reason") or f"site {s.get('status')} by the migration run", limit),
                      str(s.get("snippet", "")))
               for s in sites if s.get("status") in statuses]
    files: dict[str, FileEdit] = {}
    trees: dict[str, ast.Module | None] = {}
    for t in sorted(targets, key=lambda t: (t.path, t.line)):
        if not supports_hash_comments(t.path):
            t.state, t.detail = "unsupported", "file type has no '#' comments"
            continue
        path = (repo / t.path).resolve()
        if t.path not in files:
            if (repo / t.path).is_symlink() or not path.is_relative_to(repo) or not path.is_file():
                t.state, t.detail = "unreadable", "file not found in the repo"
                continue
            try:
                lines = read_lines(path)
            except (OSError, UnicodeDecodeError) as e:
                t.state, t.detail = "unreadable", f"{type(e).__name__}: {e}"
                continue
            files[t.path] = FileEdit(t.path, lines, list(lines))
            try:
                trees[t.path] = ast.parse("".join(lines)) if t.path.endswith((".py", ".pyi")) else None
            except SyntaxError:
                trees[t.path] = None
        fe = files[t.path]
        idx = locate(fe.original, t.line, t.snippet, int(fcfg["search_window"]))
        if idx is None:
            t.state, t.detail = "not-found", "the site's code is no longer in the file"
            continue
        tree = trees.get(t.path)
        t.anchor = statement_anchor(tree, idx) if tree is not None else idx
        if t.anchor > 0 and _MARKER_RE.match(fe.original[t.anchor - 1]):
            t.state, t.detail = "already-marked", fe.original[t.anchor - 1].strip()
            continue
        reasons = fe.markers.setdefault(t.anchor, [])
        if t.reason not in reasons:
            reasons.append(t.reason)
    for fe in files.values():
        for anchor in sorted(fe.markers, reverse=True):
            below = fe.original[anchor]
            text = "; ".join(fe.markers[anchor])
            fe.lines.insert(anchor, f"{_indent(below)}# {TAG}: {text}{_eol(below)}")
    return targets, {p: fe for p, fe in files.items() if fe.markers}


def iter_files(repo: Path, skip_dirs: list[str]) -> list[Path]:
    out: list[Path] = []
    skip = set(skip_dirs)
    for root, dirs, names in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in skip and not d.endswith(".egg-info"))
        out.extend(p for p in (Path(root) / n for n in sorted(names) if supports_hash_comments(n))
                   if not p.is_symlink())  # a symlink may point outside the repo; writing would replace it
    return out


def find_markers(repo: Path, skip_dirs: list[str]) -> list[dict[str, Any]]:
    from ariadne.guard.policy import redact

    found: list[dict[str, Any]] = []
    for path in iter_files(repo, skip_dirs):
        try:
            lines = read_lines(path)
        except (OSError, UnicodeDecodeError):
            continue
        rel = path.relative_to(repo).as_posix()
        found.extend({"path": rel, "line": i + 1, "reason": redact(m.group(1))}
                     for i, ln in enumerate(lines) if (m := _MARKER_RE.match(ln)))
    return found


def removal_edits(repo: Path, skip_dirs: list[str]) -> dict[str, FileEdit]:
    edits: dict[str, FileEdit] = {}
    for path in iter_files(repo, skip_dirs):
        try:
            lines = read_lines(path)
        except (OSError, UnicodeDecodeError):
            continue
        kept = [ln for ln in lines if not _MARKER_RE.match(ln)]
        if len(kept) != len(lines):
            rel = path.relative_to(repo).as_posix()
            edits[rel] = FileEdit(rel, lines, kept)
    return edits


def unified_diff(edits: dict[str, FileEdit]) -> str:
    from ariadne.guard.policy import redact

    out: list[str] = []
    for rel in sorted(edits):
        fe = edits[rel]
        diff = difflib.unified_diff(fe.original, fe.lines, fromfile=f"a/{rel}", tofile=f"b/{rel}")
        out.append("".join(ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n" for ln in diff))
    return redact("".join(out))


def write_edits(repo: Path, edits: dict[str, FileEdit]) -> list[str]:
    written: list[str] = []
    for rel, fe in sorted(edits.items()):
        path = repo / rel
        if path.is_symlink() or not path.resolve().is_relative_to(repo.resolve()):
            raise ValueError(f"refusing to write {rel}: a symlink or outside the repo")
        tmp = path.with_name(path.name + ".ariadne-tmp")
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as fh:
                fh.write("".join(fe.lines))
            shutil.copymode(path, tmp)  # keep e.g. the executable bit of shell scripts
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        written.append(rel)
    return written


def _target_row(t: Target) -> dict[str, Any]:
    row: dict[str, Any] = {"site_id": t.site_id, "path": t.path, "line": t.line, "status": t.status,
                           "reason": t.reason, "state": t.state}
    if t.anchor is not None:
        row["marker_line"] = t.anchor + 1
    if t.detail:
        row["detail"] = t.detail
    return row


def _repo(args: argparse.Namespace) -> Path:
    from ariadne.features.residue_scan import resolve_repo

    return resolve_repo(args.repo, args.run)


def cmd_todos(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    fcfg = feature_config(_config(args), "todos", DEFAULTS)
    if args.list and args.remove:
        raise ValueError("--list and --remove are exclusive")
    repo = _repo(args)
    if args.list:
        markers = find_markers(repo, list(fcfg["skip_dirs"]))
        _emit({"repo": str(repo), "n_markers": len(markers), "markers": markers})
        return 0
    if args.remove:
        edits = removal_edits(repo, list(fcfg["skip_dirs"]))
        summary: dict[str, Any] = {"repo": str(repo), "action": "remove",
                                   "n_markers": sum(len(e.original) - len(e.lines) for e in edits.values())}
    else:
        if args.run is None:
            raise ValueError("pass --run RUN (or --list / --remove with --repo)")
        from ariadne.features.residue_scan import load_run_sites

        targets, edits = plan_markers(repo, load_run_sites(args.run), fcfg)
        summary = {"repo": str(repo), "run": str(args.run), "action": "insert",
                   "n_sites": len(targets), "n_markers": sum(len(e.markers) for e in edits.values()),
                   "by_state": {s: sum(1 for t in targets if t.state == s) for s in sorted({t.state for t in targets})},
                   "sites": [_target_row(t) for t in targets]}
    written = write_edits(repo, edits) if args.write else []
    if args.format == "diff":
        sys.stdout.write(unified_diff(edits))
    else:
        _emit({**summary, "dry_run": not args.write, "written": written, "diff": unified_diff(edits)})
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("todos", help="insert '# TODO(ariadne): <reason>' above the sites a run skipped/rolled back "
                                     "(dry run unless --write); --list / --remove existing markers")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, default=None, help="run dir whose left-behind sites get markers")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: from the run's summary.json)")
    p.add_argument("--list", action="store_true", help="list existing TODO(ariadne) markers in the repo")
    p.add_argument("--remove", action="store_true", help="remove every TODO(ariadne) marker line (needs --write)")
    p.add_argument("--write", action="store_true", help="really edit the files (default: dry run)")
    p.add_argument("--format", choices=("json", "diff"), default="json", help="output format (default json)")
    p.set_defaults(func=cmd_todos)
