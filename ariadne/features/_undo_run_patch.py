"""Strict unified-diff parsing and (reverse) application for ``ariadne undo``.

Handles the two diff flavours a run writes to ``diff.patch``: ``git diff`` output
(``diff --git`` headers, ``new/deleted file mode``, renames, binary markers) and the
difflib fallback of non-git targets (``--- a/x`` / ``+++ b/x``, ``/dev/null`` for
created or deleted files, ``\\ No newline at end of file`` markers).

Application never fuzzes: every context and removed line of a hunk must match
exactly, so a file that drifted since the run is reported instead of corrupted.
File text is decoded with ``surrogateescape`` so bytes round-trip unchanged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from ariadne.features._shared import decode_text as decode, encode_text as encode

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_GIT_HEADER = re.compile(r"^diff --git a/(.+) b/(.+)$")


class PatchError(ValueError):
    """The patch is malformed or does not apply to the given content."""


@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[tuple[str, str]] = field(default_factory=list)  # (" " | "-" | "+", text incl. newline)

    def side(self, reverse: bool) -> tuple[int, int, list[str], list[str]]:
        """(start, count, lines to match, replacement lines) for forward or reverse application."""
        old = [t for tag, t in self.lines if tag in " -"]
        new = [t for tag, t in self.lines if tag in " +"]
        if reverse:
            return self.new_start, self.new_count, new, old
        return self.old_start, self.old_count, old, new


@dataclass
class FilePatch:
    old_path: str | None  # None = the run created the file
    new_path: str | None  # None = the run deleted the file
    hunks: list[Hunk] = field(default_factory=list)
    binary: bool = False

    @property
    def paths(self) -> list[str]:
        return sorted({p for p in (self.old_path, self.new_path) if p})


def split_lines(text: str) -> list[str]:
    """Split on ``\\n`` only (keeping it), unlike ``str.splitlines`` which also splits on ``\\r``."""
    parts = text.split("\n")
    lines = [p + "\n" for p in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def safe_rel(path: str) -> str:
    """Validate a repo-relative POSIX path from a patch or manifest (no absolute, no ``..``)."""
    p = PurePosixPath(path)
    if not path or p.is_absolute() or ".." in p.parts or path.startswith("~"):
        raise PatchError(f"unsafe path in run artifacts: {path!r}")
    return p.as_posix()


def _strip_prefix(raw: str) -> str | None:
    raw = raw.split("\t", 1)[0].rstrip("\r")
    if raw == "/dev/null":
        return None
    if raw.startswith(("a/", "b/")):
        raw = raw[2:]
    return safe_rel(raw)


def _parse_hunk(header: str, body: list[str], i: int) -> tuple[Hunk, int]:
    m = _HUNK.match(header)
    if not m:
        raise PatchError(f"bad hunk header: {header!r}")
    hunk = Hunk(int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1))
    want_old, want_new = hunk.old_count, hunk.new_count
    while i < len(body) and (want_old > 0 or want_new > 0 or body[i].startswith("\\")):
        line = body[i]
        if line.startswith("\\"):
            if hunk.lines and hunk.lines[-1][1].endswith("\n"):
                tag, text = hunk.lines[-1]
                hunk.lines[-1] = (tag, text[:-1])
            i += 1
            continue
        tag, text = (line[0], line[1:]) if line else (" ", "")
        if tag not in " -+":
            raise PatchError(f"unexpected line in hunk {header.strip()!r}: {line[:80]!r}")
        hunk.lines.append((tag, text + "\n"))
        want_old -= tag in " -"
        want_new -= tag in " +"
        i += 1
    if want_old or want_new:
        raise PatchError(f"truncated hunk {header.strip()!r}")
    return hunk, i


def _git_paths(line: str) -> tuple[str, str] | None:
    """(old, new) of a ``diff --git a/X b/Y`` line; an unchanged path containing `` b/`` splits in the middle."""
    m = _GIT_HEADER.match(line)
    if not m:
        return None
    body = line[len("diff --git a/"):]
    half = (len(body) - 3) // 2
    if body[:half] == body[half + 3:] and body[half:half + 3] == " b/":
        return body[:half], body[:half]
    return m[1], m[2]


def parse_patch(text: str) -> list[FilePatch]:
    """Parse a unified diff into per-file patches (empty text gives an empty list)."""
    lines = [ln[:-1] if ln.endswith("\n") else ln for ln in split_lines(text)]
    files: list[FilePatch] = []
    cur: FilePatch | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        git = _git_paths(line)
        if git:
            cur = FilePatch(_strip_prefix("a/" + git[0]), _strip_prefix("b/" + git[1]))
            files.append(cur)
        elif line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old, new = _strip_prefix(line[4:]), _strip_prefix(lines[i + 1][4:])
            if cur is None or cur.hunks or cur.binary:
                cur = FilePatch(old, new)
                files.append(cur)
            else:
                cur.old_path, cur.new_path = old, new
            i += 1
        elif cur is not None and line.startswith("new file mode"):
            cur.old_path = None
        elif cur is not None and line.startswith("deleted file mode"):
            cur.new_path = None
        elif cur is not None and line.startswith("rename from "):
            cur.old_path = safe_rel(line[len("rename from "):])
        elif cur is not None and line.startswith("rename to "):
            cur.new_path = safe_rel(line[len("rename to "):])
        elif cur is not None and (line.startswith("Binary files ") or line == "GIT binary patch"):
            cur.binary = True
        elif line.startswith("@@"):
            if cur is None:
                raise PatchError("hunk before any file header")
            hunk, i = _parse_hunk(line, lines, i + 1)
            cur.hunks.append(hunk)
            continue
        i += 1
    return files


def _find(content: list[str], needle: list[str], start: int, floor: int) -> int:
    """Index >= ``floor`` where ``needle`` matches exactly, nearest to ``start``; -1 if none."""
    if not needle:
        return start if floor <= start <= len(content) else -1
    last = len(content) - len(needle)
    for offset in range(0, max(last, start) + 1):
        for pos in (start + offset, start - offset) if offset else (start,):
            if floor <= pos <= last and content[pos:pos + len(needle)] == needle:
                return pos
    return -1


def apply_hunks(text: str | None, hunks: list[Hunk], *, reverse: bool = False) -> str:
    """Apply ``hunks`` (or their reverse) to ``text``; raises PatchError when a hunk does not match."""
    content = split_lines(text or "")
    out: list[str] = []
    cursor, delta = 0, 0
    for n, hunk in enumerate(hunks, 1):
        start, count, match, replace = hunk.side(reverse)
        expected = (start if count == 0 else start - 1) + delta
        pos = _find(content, match, max(expected, cursor), cursor)
        if pos < 0:
            raise PatchError(f"hunk {n} (@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},"
                             f"{hunk.new_count} @@) does not match the file")
        out.extend(content[cursor:pos])
        out.extend(replace)
        cursor = pos + len(match)
        delta += len(replace) - len(match)
    out.extend(content[cursor:])
    return "".join(out)
