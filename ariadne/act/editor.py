"""Apply planner edits to a target repo safely.

Every edit is checked by the guard before anything is written, its ``old_text``
must equal the file's current lines ``start_line..end_line`` exactly, edits in
one file are applied bottom-up so the original line numbers stay valid, and
python results must still parse. The write is all-or-nothing: new contents are
computed and validated for every file first, and if writing fails part-way the
files already written are put back.

Lines end only at ``\n``, ``\r\n`` or ``\r`` (the model of ``ast``, ``tokenize`` and the
planner, which reads files with universal newlines): a form feed or other Unicode line
separator inside a line does not split it. ``old_text``/``new_text`` use ``\n``; a file with
CRLF (or CR) endings is matched after normalising its segment and written back with its
own line endings.

Line ranges are 1-based and inclusive. An insertion is written as
``old_text=""`` with ``end_line == start_line - 1`` (insert before
``start_line``); inserting at ``start_line=1, end_line=0`` into a missing file
creates it.
"""
from __future__ import annotations

import ast
import re
from collections import defaultdict
from pathlib import Path
from typing import Protocol

from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import Edit, GuardDecision


class EditConflict(Exception):
    """An edit does not match the file as it is now, overlaps another edit, or points outside the repo."""


class EditSyntaxError(Exception):
    """Applying the edits would leave a python file that does not parse. Nothing was changed."""


class EditGuard(Protocol):
    def check_edit(self, edit: Edit) -> GuardDecision: ...


def _guard_blocked(message: str, decision: GuardDecision) -> Exception:
    from ariadne.guard.policy import GuardBlocked

    return GuardBlocked(message, decision)


def _resolve(repo: Path, rel: str) -> Path:
    """Absolute target of ``rel``: inside the repo, outside ``.git``, reached through no symlink."""
    from ariadne.guard.policy import repo_path_problems

    root = repo.resolve()
    target = (root / rel).resolve()
    if target == root:
        raise EditConflict(f"edit path {rel!r} is the repo root, not a file")
    problems = repo_path_problems(root, rel)
    if problems:
        raise EditConflict(problems[0])
    return target


_LINE_SPLIT = re.compile(r"(?<=\r\n)|(?<=\r)(?!\n)|(?<=\n)")


def _split_lines(text: str) -> list[str]:
    """Lines with their endings, breaking only at ``\n``, ``\r\n`` and ``\r``."""
    return [part for part in _LINE_SPLIT.split(text) if part]


def _normalise_eol(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _segment_matches(segment: str, old_text: str) -> bool:
    """True if old_text equals the segment with ``\n`` line endings, optionally without its final one."""
    norm = _normalise_eol(segment)
    return norm == old_text or (norm.endswith("\n") and norm[:-1] == old_text)


def _line_ending(segment: str) -> str:
    for eol in ("\r\n", "\n", "\r"):
        if segment.endswith(eol):
            return eol
    return ""


def _replacement(segment: str, new_text: str, before_existing_line: bool, file_eol: str) -> str:
    """new_text written with the file's line endings, ending with the replaced segment's
    line ending so it never fuses with the following line."""
    if not new_text:
        return new_text
    eol = _line_ending(segment) or file_eol
    body = _normalise_eol(new_text)
    terminated = body.endswith("\n")
    if terminated:
        body = body[:-1]
    out = body.replace("\n", eol)
    if terminated or _line_ending(segment) or before_existing_line:
        out += eol
    return out


def _check_overlaps(path: str, edits: list[Edit]) -> None:
    ordered = sorted(edits, key=lambda e: (e.start_line, e.end_line))
    for prev, cur in zip(ordered, ordered[1:]):
        # Half-open ranges [start-1, end): insertions are empty ranges.
        p_lo, p_hi = prev.start_line - 1, prev.end_line
        c_lo, c_hi = cur.start_line - 1, cur.end_line
        if c_lo < p_hi or p_lo == p_hi == c_lo == c_hi:
            raise EditConflict(
                f"{path}: overlapping edits at lines {prev.start_line}-{prev.end_line} and {cur.start_line}-{cur.end_line}"
            )


def _new_content(path: str, original: str | None, edits: list[Edit]) -> str:
    lines = _split_lines(original or "")
    n = len(lines)
    file_eol = next((_line_ending(line) for line in lines if _line_ending(line)), "\n")
    for e in sorted(edits, key=lambda e: (e.start_line, e.end_line), reverse=True):
        insertion = e.end_line == e.start_line - 1
        if e.start_line < 1 or e.end_line > n or (e.end_line < e.start_line and not insertion):
            raise EditConflict(f"{path}: line range {e.start_line}-{e.end_line} is outside the file ({n} lines)")
        if original is None and not (insertion and e.start_line == 1 and e.old_text == ""):
            raise EditConflict(f"{path}: file does not exist and the edit is not a creation (start_line=1, end_line=0, old_text='')")
        segment = "".join(lines[e.start_line - 1 : e.end_line])
        if not _segment_matches(segment, e.old_text):
            raise EditConflict(
                f"{path}:{e.start_line}-{e.end_line}: old_text does not match the current file\n"
                f"--- expected ---\n{e.old_text}\n--- found ---\n{segment}"
            )
        new = _replacement(segment, e.new_text, before_existing_line=e.end_line < n, file_eol=file_eol)
        if new and e.start_line > 1 and e.start_line - 1 == n and not _line_ending(lines[n - 1]):
            # Appending after a last line that has no line ending: terminate it so the two do not fuse.
            lines[n - 1] += file_eol
        lines[e.start_line - 1 : e.end_line] = _split_lines(new)
    return "".join(lines)


def apply_edits(repo: Path, edits: list[Edit], guard: EditGuard, log: EventLog = NULL_LOG) -> list[str]:
    """Apply ``edits`` to files under ``repo``; return the repo-relative paths that changed.

    Raises ``GuardBlocked`` if the guard refuses any edit, ``EditConflict`` on a
    mismatch/overlap/bad path and ``EditSyntaxError`` if a python file would not
    parse. In all three cases no file is modified.
    """
    repo = Path(repo)
    for e in edits:
        decision = guard.check_edit(e)
        if not decision.allowed:
            log.event("act.edit.blocked", path=e.path, start_line=e.start_line, site_ids=e.site_ids,
                      reasons=decision.reasons, policy=decision.policy)
            raise _guard_blocked(f"guard refused edit to {e.path}:{e.start_line}: {'; '.join(decision.reasons)}", decision)

    # Group by resolved file so "a.py" and "./a.py" are checked for overlap together.
    by_file: dict[Path, list[Edit]] = defaultdict(list)
    for e in edits:
        try:
            by_file[_resolve(repo, e.path)].append(e)
        except EditConflict as exc:
            log.event("act.edit.conflict", path=e.path, n_edits=1, reason=str(exc))
            raise
    root = repo.resolve()

    staged: dict[Path, tuple[str, bytes | None, str]] = {}
    for target, file_edits in by_file.items():
        rel = target.relative_to(root).as_posix()
        try:
            if target.exists() and not target.is_file():
                raise EditConflict(f"{rel}: not a regular file")
            _check_overlaps(rel, file_edits)
            raw = target.read_bytes() if target.exists() else None
            try:
                original = raw.decode("utf-8") if raw is not None else None
            except UnicodeDecodeError as exc:
                raise EditConflict(f"{rel}: not valid UTF-8 text ({exc})") from exc
            updated = _new_content(rel, original, file_edits)
        except EditConflict as exc:
            log.event("act.edit.conflict", path=rel, n_edits=len(file_edits), reason=str(exc).splitlines()[0])
            raise
        if target.suffix in (".py", ".pyi"):
            try:
                ast.parse(updated.removeprefix("\ufeff"), filename=rel)
            except SyntaxError as exc:
                log.event("act.edit.syntax_error", path=rel, line=exc.lineno, msg=exc.msg)
                raise EditSyntaxError(f"{rel}:{exc.lineno}: edits produce invalid python: {exc.msg}") from exc
        if updated != original:
            staged[target] = (rel, raw, updated)

    written: list[Path] = []
    try:
        for target, (_rel, _raw, updated) in staged.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            # Listed before writing: a write that fails part-way has already truncated the file.
            written.append(target)
            target.write_bytes(updated.encode("utf-8"))
    except OSError:
        for target in written:
            raw = staged[target][1]
            try:
                if raw is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_bytes(raw)
            except OSError as exc:  # keep restoring the others; the original error is re-raised
                log.event("act.edit.rollback_failed", path=staged[target][0], error=str(exc)[:300])
        raise

    changed: list[str] = []
    for target, (rel, _raw, _new) in staged.items():
        file_edits = by_file[target]
        log.event("act.edit.applied", path=rel, n_edits=len(file_edits),
                  site_ids=sorted({s for e in file_edits for s in e.site_ids}))
        changed.append(rel)
    return changed
