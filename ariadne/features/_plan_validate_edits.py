"""Edit-level checks for ``plan-check``: paths, line ranges, old_text, overlaps, python syntax.

Private helper of :mod:`ariadne.features.plan_validate`. Everything happens in memory: the
repo is only read. :class:`FileState` holds the simulated contents of the files a plan
touches (base = the repo, optionally overlaid with a run's pre-batch snapshots) and
:func:`check_batch_edits` validates one batch against that state and returns the contents
the batch would produce, so the caller can land it and check the next batch on top.

Matching follows :mod:`ariadne.act.editor` exactly (same line splitting, same CRLF
handling, same insertion convention ``end_line == start_line - 1``) so a plan that passes
here is one ``apply_edits`` accepts.
"""
from __future__ import annotations

import ast
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ariadne.core.types import Edit

PY_SUFFIXES = (".py", ".pyi")
_MAX_LOCATIONS = 3

Reporter = Callable[..., None]
"""``report(severity, code, message, **context)`` -- records one finding."""


@dataclass
class IndexedEdit:
    """An edit plus where it sits in plan.json (batch id, 0-based index in ``edits``)."""
    batch: str
    index: int
    edit: Edit
    rel: str = ""             # resolved repo-relative path, filled by path checks

    @property
    def where(self) -> dict[str, Any]:
        return {"batch": self.batch, "edit": self.index, "path": self.edit.path, "line": self.edit.start_line}


@dataclass
class FileState:
    """Simulated file contents keyed by resolved repo-relative path; ``None`` = file absent."""
    repo: Path
    overlay: dict[str, Path | None] = field(default_factory=dict)  # rel -> snapshot copy (None: did not exist)
    _cache: dict[str, str | None] = field(default_factory=dict)
    _undecodable: dict[str, str] = field(default_factory=dict)

    def base(self, rel: str) -> str | None:
        """Content before the plan: the snapshot copy when one exists, else the repo file."""
        if rel in self.overlay:
            src = self.overlay[rel]
        else:
            src = self.repo / rel
        if src is None or not src.is_file():
            return None
        raw = src.read_bytes()
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            self._undecodable[rel] = str(exc)
            return None

    def get(self, rel: str) -> str | None:
        if rel not in self._cache:
            self._cache[rel] = self.base(rel)
        return self._cache[rel]

    def set(self, rel: str, content: str) -> None:
        self._cache[rel] = content

    def undecodable(self, rel: str) -> str | None:
        self.get(rel)
        return self._undecodable.get(rel)

    def is_dir(self, rel: str) -> bool:
        return rel not in self.overlay and (self.repo / rel).is_dir()


def load_snapshot_overlay(run_dir: Path) -> dict[str, Path | None]:
    """Earliest pre-batch copy of every file a run snapshotted (``None`` if it did not exist yet).

    ``Workspace.snapshot`` copies each file a batch touches right before the batch, into
    ``<run>/snapshots/sNNN/files``; the lowest-numbered copy of a path is its content before
    the run changed it, which lets a finished run be checked against its starting point.
    """
    root = run_dir / "snapshots"
    if not root.is_dir():
        return {}
    dirs = [d for d in root.iterdir() if d.is_dir() and d.name[:1] == "s" and d.name[1:].isdigit()]
    overlay: dict[str, Path | None] = {}
    for snap in sorted(dirs, key=lambda d: int(d.name[1:])):
        try:
            manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, dict):
            continue
        for rel in manifest.get("existing") or []:
            if _safe_rel(str(rel)):  # a crafted manifest must not point the overlay outside the snapshot
                overlay.setdefault(str(rel), snap / "files" / str(rel))
        for rel in manifest.get("missing") or []:
            overlay.setdefault(str(rel), None)
    return overlay


def _safe_rel(rel: str) -> bool:
    p = PurePosixPath(rel)
    return bool(rel) and "\\" not in rel and not p.is_absolute() and ".." not in p.parts


def parse_edit(raw: Any) -> Edit:
    """An :class:`Edit` from plan.json, or ``ValueError`` saying which field is wrong."""
    if not isinstance(raw, dict):
        raise ValueError(f"edit is a {type(raw).__name__}, not an object")
    for key, kind in (("path", str), ("old_text", str), ("new_text", str)):
        if not isinstance(raw.get(key), kind):
            raise ValueError(f"field {key!r} missing or not a string")
    for key in ("start_line", "end_line"):
        if not isinstance(raw.get(key), int) or isinstance(raw.get(key), bool):
            raise ValueError(f"field {key!r} missing or not an integer")
    site_ids = raw.get("site_ids", [])
    if not isinstance(site_ids, list) or not all(isinstance(s, str) for s in site_ids):
        raise ValueError("field 'site_ids' is not a list of strings")
    return Edit.from_dict(raw)


def resolve_path(repo: Path, rel: str) -> tuple[str | None, str]:
    """(resolved repo-relative posix path, "") or (None, why the path is not a safe target)."""
    from ariadne.guard.policy import repo_path_problems

    if not rel.strip():
        return None, "edit path is empty"
    root = repo.resolve()
    if Path(rel).is_absolute():
        return None, f"edit path {rel!r} is absolute; plan paths must be repo-relative"
    problems = repo_path_problems(root, rel)
    if problems:
        return None, problems[0]
    return (root / rel).resolve().relative_to(root).as_posix(), ""


def overlapping_pairs(edits: list[IndexedEdit]) -> list[tuple[IndexedEdit, IndexedEdit]]:
    """Adjacent pairs whose half-open ranges overlap (two insertions at one point count)."""
    ordered = sorted(edits, key=lambda ie: (ie.edit.start_line, ie.edit.end_line))
    out = []
    for prev, cur in zip(ordered, ordered[1:]):
        p_lo, p_hi = prev.edit.start_line - 1, prev.edit.end_line
        c_lo, c_hi = cur.edit.start_line - 1, cur.edit.end_line
        if c_lo < p_hi or p_lo == p_hi == c_lo == c_hi:
            out.append((prev, cur))
    return out


def _locate(lines: list[str], old_text: str) -> list[str]:
    """Line ranges (``"a-b"``) where ``old_text`` does occur, to hint at a line drift."""
    from ariadne.act.editor import _segment_matches

    if not old_text:
        return []
    width = old_text.count("\n") + 1
    found = []
    for i in range(0, max(len(lines) - width + 1, 0)):
        if _segment_matches("".join(lines[i:i + width]), old_text):
            found.append(f"{i + 1}-{i + width}")
            if len(found) >= _MAX_LOCATIONS:
                break
    return found


def check_range(ie: IndexedEdit, content: str | None, report: Reporter, clip: Callable[[str], str]) -> bool:
    """Does ``ie`` fit ``content`` (range inside the file, old_text equal)? Reports and returns False if not."""
    from ariadne.act.editor import _segment_matches, _split_lines

    e = ie.edit
    insertion = e.end_line == e.start_line - 1
    if content is None:
        if insertion and e.start_line == 1 and e.old_text == "":
            return True
        report("error", "missing-file", f"{ie.rel} does not exist and the edit is not a file creation "
               "(start_line=1, end_line=0, old_text='')", **ie.where)
        return False
    lines = _split_lines(content)
    n = len(lines)
    if e.start_line < 1 or e.end_line > n or (e.end_line < e.start_line and not insertion):
        report("error", "bad-range", f"line range {e.start_line}-{e.end_line} is outside {ie.rel} ({n} lines)",
               **ie.where)
        return False
    segment = "".join(lines[e.start_line - 1:e.end_line])
    if _segment_matches(segment, e.old_text):
        return True
    found_at = _locate(lines, e.old_text)
    hint = f"; old_text found at line(s) {', '.join(found_at)}" if found_at else "; old_text not found anywhere in the file"
    report("error", "old-text-mismatch", f"{ie.rel}:{e.start_line}-{e.end_line}: old_text does not match the file{hint}",
           expected=clip(e.old_text), found=clip(segment.replace("\r\n", "\n").removesuffix("\n")), found_at=found_at, **ie.where)
    return False


def parse_error(rel: str, content: str) -> str:
    """``"line N: message"`` if ``content`` is a python file that does not parse, else ``""``."""
    if not rel.endswith(PY_SUFFIXES):
        return ""
    try:
        ast.parse(content.removeprefix("﻿"), filename=rel)
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}"
    except ValueError as exc:  # e.g. null bytes
        return str(exc)
    return ""


def apply_in_memory(rel: str, content: str | None, edits: list[Edit]) -> str:
    """Contents after ``edits`` (already validated); ``ValueError`` if the editor still refuses."""
    from ariadne.act.editor import EditConflict, _new_content

    try:
        return _new_content(rel, content, edits)
    except EditConflict as exc:
        raise ValueError(str(exc).splitlines()[0]) from exc


def syntax_check(rel: str, before: str | None, after: str, where: dict[str, Any], report: Reporter,
                 *, code: str = "syntax-error", scope: str = "the batch") -> bool:
    """Report a python file that ``scope`` leaves unparsable; True if it parses (or is not python)."""
    problem = parse_error(rel, after)
    if not problem:
        return True
    if before is not None and parse_error(rel, before):
        report("warning", "syntax-preexisting", f"{rel} did not parse before {scope} either ({problem})", **where)
        return True
    report("error", code, f"{rel} would not parse after {scope}: {problem}", **where)
    return False


def check_file_edits(rel: str, items: list[IndexedEdit], state: FileState, report: Reporter,
                     clip: Callable[[str], str]) -> str | None:
    """Validate all edits of one batch on one file; the new content, or None if any check failed."""
    where = items[0].where | {"path": rel}
    if state.is_dir(rel):
        report("error", "not-a-file", f"{rel} is a directory, not a file", **where)
        return None
    reason = state.undecodable(rel)
    if reason:
        report("error", "not-utf8", f"{rel} is not valid UTF-8 text ({reason})", **where)
        return None
    ok = True
    for prev, cur in overlapping_pairs(items):
        ok = False
        report("error", "overlap", f"{rel}: edits {prev.index} (lines {prev.edit.start_line}-{prev.edit.end_line}) "
               f"and {cur.index} (lines {cur.edit.start_line}-{cur.edit.end_line}) overlap", **cur.where,
               other_edit=prev.index)
    content = state.get(rel)
    for ie in items:
        ok = check_range(ie, content, report, clip) and ok
        if ie.edit.old_text == ie.edit.new_text:
            report("warning", "noop-edit", f"{rel}:{ie.edit.start_line}: new_text equals old_text", **ie.where)
    if not ok:
        return None
    try:
        updated = apply_in_memory(rel, content, [ie.edit for ie in items])
    except ValueError as exc:
        report("error", "apply-conflict", str(exc), **where)
        return None
    return updated if syntax_check(rel, content, updated, where, report) else None
