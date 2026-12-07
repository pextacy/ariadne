"""Pure-python unified diff parser and applier used by ``ariadne verify-run``.

Understands what Ariadne writes to ``diff.patch``: ``git diff`` output (``diff --git``
headers, ``new file mode``/``deleted file mode``, renames, binary markers) followed by
difflib unified diffs for untracked files, and ``\\ No newline at end of file`` markers.

Hunks are matched exactly (no fuzz) at their recorded line, then at the nearest offset
either side, like ``patch`` does; every hunk is reported (applied at which offset, or why
it failed). A file whose hunks do not all apply forward is tried in reverse to tell
"already applied" apart from "does not apply".

Text is decoded as UTF-8 with ``surrogateescape`` so arbitrary bytes round-trip, and lines
are split on ``\\n`` only (CRLF files keep their ``\\r``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ariadne.features._shared import decode_text as decode, encode_text as encode

DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+$")


def split_lines(text: str) -> list[str]:
    """``text`` split after each ``\\n`` (line endings kept; no other separators honoured)."""
    return _LINE_RE.findall(text)


@dataclass
class Hunk:
    """One ``@@`` hunk; ``lines`` holds ``(tag, text)`` with tag in ``" -+"`` and text incl. its eol."""

    old_start: int
    old_len: int
    new_start: int
    new_len: int
    section: str = ""
    lines: list[tuple[str, str]] = field(default_factory=list)

    @property
    def header(self) -> str:
        return f"@@ -{self.old_start},{self.old_len} +{self.new_start},{self.new_len} @@"

    @property
    def old_lines(self) -> list[str]:
        return [t for tag, t in self.lines if tag in " -"]

    @property
    def new_lines(self) -> list[str]:
        return [t for tag, t in self.lines if tag in " +"]


@dataclass
class FilePatch:
    """All hunks for one file; a path of ``None`` means ``/dev/null`` (created or deleted file)."""

    old_path: str | None = None
    new_path: str | None = None
    hunks: list[Hunk] = field(default_factory=list)
    binary: bool = False
    header_seen: bool = False

    @property
    def path(self) -> str:
        return self.new_path or self.old_path or ""

    @property
    def change(self) -> str:
        if self.old_path is None:
            return "create"
        if self.new_path is None:
            return "delete"
        return "rename" if self.old_path != self.new_path else "modify"


def _unquote(path: str) -> str:
    """Undo git's C-style quoting of unusual paths (``"a/sp\\303\\251cial.py"``)."""
    if len(path) >= 2 and path[0] == path[-1] == '"':
        body = path[1:-1].encode("latin-1", "backslashreplace").decode("unicode_escape")
        return body.encode("latin-1", "surrogateescape").decode("utf-8", "surrogateescape")
    return path


def _clean_path(raw: str) -> str | None:
    """Path from a ``---``/``+++`` line: timestamp dropped, quotes undone, ``a/``/``b/`` stripped."""
    path = raw.rstrip("\r\n").split("\t", 1)[0].strip()
    path = _unquote(path)
    if path == DEV_NULL:
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    if not path:
        raise ValueError(f"empty path in patch header {raw!r}")
    return path


def _git_header_paths(rest: str) -> tuple[str | None, str | None]:
    """Best-effort ``a/X b/Y`` split of a ``diff --git`` line (used when no ---/+++ follows)."""
    rest = rest.rstrip("\r\n")
    if not rest.startswith("a/") or " b/" not in rest:
        return None, None
    body = rest[2:]
    half = (len(body) - 3) // 2  # same path on both sides: "X b/X", even when X contains " b/"
    if body[:half] == body[half + 3:] and body[half:half + 3] == " b/":
        return body[:half], body[:half]
    old, new = body.split(" b/", 1)
    return old, new


def _parse_hunk(lines: list[str], i: int, header: re.Match[str]) -> tuple[Hunk, int]:
    """Parse the hunk body that starts at ``lines[i]``; return the hunk and the next index."""
    hunk = Hunk(int(header.group(1)), int(header.group(2) or 1), int(header.group(3)),
                int(header.group(4) or 1), header.group(5).strip())
    old_left, new_left = hunk.old_len, hunk.new_len
    while old_left > 0 or new_left > 0:
        if i >= len(lines):
            raise ValueError(f"truncated hunk {hunk.header}: patch ended early")
        line = lines[i]
        tag = line[:1]
        if line in ("\n", "\r\n"):          # some tools strip the space of an empty context line
            tag, text = " ", line
        elif tag in (" ", "-", "+"):
            text = line[1:]
        elif tag == "\\":
            _strip_last_eol(hunk)
            i += 1
            continue
        else:
            raise ValueError(f"malformed hunk {hunk.header} at patch line {i + 1}: {line[:60]!r}")
        if tag in " -":
            old_left -= 1
        if tag in " +":
            new_left -= 1
        if old_left < 0 or new_left < 0:
            raise ValueError(f"hunk {hunk.header} has more lines than its header declares")
        hunk.lines.append((tag, text))
        i += 1
    if i < len(lines) and lines[i].startswith("\\"):
        _strip_last_eol(hunk)
        i += 1
    return hunk, i


def _strip_last_eol(hunk: Hunk) -> None:
    """Apply a ``\\ No newline at end of file`` marker to the line before it."""
    if hunk.lines:
        tag, text = hunk.lines[-1]
        hunk.lines[-1] = (tag, text[:-2] if text.endswith("\r\n") else text.rstrip("\n"))


def parse_patch(text: str) -> list[FilePatch]:
    """Parse a (possibly multi-file) unified diff; raise ``ValueError`` when it is malformed."""
    lines = split_lines(text)
    files: list[FilePatch] = []
    current: FilePatch | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            old, new = _git_header_paths(line[len("diff --git "):])
            current = FilePatch(old, new)
            files.append(current)
        elif line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            if current is None or current.header_seen or current.hunks:
                current = FilePatch()
                files.append(current)
            current.old_path, current.new_path = _clean_path(line[4:]), _clean_path(lines[i + 1][4:])
            current.header_seen = True
            i += 2
            continue
        elif line.startswith("@@"):
            m = _HUNK_RE.match(line.rstrip("\r\n"))
            if current is None or not m:
                raise ValueError(f"unexpected hunk header at patch line {i + 1}: {line.strip()[:80]!r}")
            hunk, i = _parse_hunk(lines, i + 1, m)
            current.hunks.append(hunk)
            continue
        elif current is not None:
            _git_extended_header(current, line)
        i += 1
    for fp in files:
        if not fp.path:
            raise ValueError("patch has a file section without a path")
    return files


def _git_extended_header(fp: FilePatch, line: str) -> None:
    """Record git's extended header lines that change what a file section means."""
    stripped = line.rstrip("\r\n")
    if stripped.startswith("new file mode"):
        fp.old_path = None
    elif stripped.startswith("deleted file mode"):
        fp.new_path = None
    elif stripped.startswith("rename from "):
        fp.old_path = _unquote(stripped[len("rename from "):])
    elif stripped.startswith("rename to "):
        fp.new_path = _unquote(stripped[len("rename to "):])
    elif stripped.startswith(("Binary files ", "GIT binary patch")):
        fp.binary = True


@dataclass
class HunkResult:
    index: int
    header: str
    applied: bool
    expected_line: int
    applied_line: int | None = None
    offset: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"index": self.index, "header": self.header,
                               "status": "applied" if self.applied else "failed",
                               "expected_line": self.expected_line}
        if self.applied:
            out.update(applied_line=self.applied_line, offset=self.offset)
        else:
            out["reason"] = self.reason
        return out


@dataclass
class FileOutcome:
    """Result for one file: ``status`` is applied | already-applied | failed | unsupported."""

    patch: FilePatch
    status: str
    hunks: list[HunkResult] = field(default_factory=list)
    new_text: str | None = None
    reason: str = ""


def _find(lines: list[str], needle: list[str], expected: int, lo: int) -> int | None:
    """Exact match of ``needle`` in ``lines`` at ``expected``, else the nearest position >= ``lo``."""
    hi = len(lines) - len(needle)
    if hi < lo:
        return None
    expected = min(max(expected, lo), hi)
    if not needle:
        return expected
    for delta in range(0, max(expected - lo, hi - expected) + 1):
        for pos in (expected - delta, expected + delta) if delta else (expected,):
            if lo <= pos <= hi and lines[pos:pos + len(needle)] == needle:
                return pos
    return None


def apply_hunks(lines: list[str], hunks: list[Hunk], *, reverse: bool = False) -> tuple[list[str], list[HunkResult]]:
    """Apply ``hunks`` in order to a copy of ``lines``; failed hunks are reported and skipped."""
    out = list(lines)
    results: list[HunkResult] = []
    shift = 0   # where the file now stands relative to the line numbers in the patch
    lo = 0      # hunks never overlap or go backwards
    for n, hunk in enumerate(hunks, 1):
        old, new = (hunk.new_lines, hunk.old_lines) if reverse else (hunk.old_lines, hunk.new_lines)
        start = hunk.new_start if reverse else hunk.old_start
        expected = (start if not old else start - 1) + shift
        pos = _find(out, old, expected, lo)
        if pos is None:
            reason = "context does not match" if old else "insertion point is past the end of the file"
            results.append(HunkResult(n, hunk.header, False, expected + 1, reason=reason))
            continue
        out[pos:pos + len(old)] = new
        results.append(HunkResult(n, hunk.header, True, expected + 1, pos + 1, pos - expected))
        shift += (pos - expected) + len(new) - len(old)
        lo = pos + len(new)
    return out, results


def apply_file(fp: FilePatch, current: str | None) -> FileOutcome:
    """Apply one file section to ``current`` (its text, or ``None`` if it does not exist)."""
    if fp.binary:
        return FileOutcome(fp, "unsupported", reason="binary patch: cannot be applied as text")
    if fp.old_path is None and current is not None:
        if current == "".join(line for h in fp.hunks for line in h.new_lines):
            return FileOutcome(fp, "already-applied", reason="file already exists with the patched content")
        return FileOutcome(fp, "failed", reason="patch creates the file but it already exists")
    if fp.old_path is not None and current is None:
        if fp.new_path is None:
            return FileOutcome(fp, "already-applied", reason="file to delete is already gone")
        return FileOutcome(fp, "failed", reason=f"file to patch does not exist: {fp.old_path}")
    lines = split_lines(current or "")
    patched, results = apply_hunks(lines, fp.hunks)
    if all(r.applied for r in results):
        text = "".join(patched)
        if fp.new_path is None and text:
            return FileOutcome(fp, "failed", results, reason="file is deleted by the patch but content remains")
        return FileOutcome(fp, "applied", results, new_text=text)
    _, back = apply_hunks(lines, fp.hunks, reverse=True)
    if fp.hunks and all(r.applied for r in back):
        return FileOutcome(fp, "already-applied", results, reason="every hunk applies in reverse")
    failed = sum(not r.applied for r in results)
    return FileOutcome(fp, "failed", results, reason=f"{failed} of {len(results)} hunk(s) do not apply")
