"""Lossless unified-diff segmentation for ``patch-split``.

Private helper (leading underscore: not loaded as a feature). Unlike ``diffstat.parse_patch`` (which
keeps counts and changed lines only) this keeps every raw line of every file section and hunk, so a
subset of a patch can be written back byte-for-byte: the file's header lines (``diff --git``,
``index``, mode/rename lines, ``---``/``+++``) followed by the chosen hunks. When only some hunks of
a file are kept, the ``+start`` of each kept hunk is recomputed from the hunks actually included
(:func:`render_file`), so every output patch applies to the original tree on its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ariadne.features.affected_tests import unquote_git_path

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_GIT_PREFIX = "diff --git "
_QUOTED_RE = re.compile(r'"(?:[^"\\]|\\.)*"')


class PatchParseError(ValueError):
    """The patch is not a well-formed unified diff."""


@dataclass
class RawHunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    section: str                     # text after the closing "@@" (function context), verbatim
    body: list[str] = field(default_factory=list)   # raw lines incl. "\ No newline at end of file"

    @property
    def added(self) -> list[str]:
        return [ln[1:] for ln in self.body if ln.startswith("+")]

    @property
    def removed(self) -> list[str]:
        return [ln[1:] for ln in self.body if ln.startswith("-")]

    def header(self, new_start: int | None = None) -> str:
        def rng(start: int, n: int) -> str:
            return f"{start}" if n == 1 else f"{start},{n}"
        ns = self.new_start if new_start is None else new_start
        return f"@@ -{rng(self.old_start, self.old_len)} +{rng(ns, self.new_len)} @@{self.section}"


@dataclass
class RawFile:
    path: str
    header: list[str] = field(default_factory=list)
    old_path: str | None = None
    status: str = "modified"         # modified | added | deleted | renamed
    binary: bool = False
    hunks: list[RawHunk] = field(default_factory=list)

    @property
    def insertions(self) -> int:
        return sum(len(h.added) for h in self.hunks)

    @property
    def deletions(self) -> int:
        return sum(len(h.removed) for h in self.hunks)

    @property
    def splittable(self) -> bool:
        """Hunks of this file may go to different patches (not for binary, new or deleted files)."""
        return not self.binary and self.status in ("modified", "renamed")


def _strip(path: str) -> str:
    path = unquote_git_path(path.strip().split("\t")[0])
    return path[2:] if path[:2] in ("a/", "b/") else path


def _git_new_path(line: str) -> str:
    """The new-side path of a ``diff --git`` line: quoted names, and unquoted names with spaces."""
    rest = line[len(_GIT_PREFIX):].rstrip()
    m = _QUOTED_RE.match(rest)
    if m:                                         # "a/old" then the new side, quoted or not
        return _strip(rest[m.end():])
    m = _QUOTED_RE.search(rest)
    if m and m.end() == len(rest):                # a/old "b/new"
        return _strip(m.group())
    half = len(rest) // 2
    if len(rest) % 2 and rest[half] == " " and _strip(rest[:half]) == _strip(rest[half + 1:]):
        return _strip(rest[half + 1:])            # same name on both sides, possibly with spaces
    cut = rest.find(" b/")
    return _strip(rest[cut + 1:] if cut >= 0 else rest.rsplit(" ", 1)[-1])


def _read_body(lines: list[str], i: int, hunk: RawHunk, lineno: int) -> int:
    old_left, new_left = hunk.old_len, hunk.new_len
    while i < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[i]
        tag = line[:1]
        if tag == "+":
            new_left -= 1
        elif tag == "-":
            old_left -= 1
        elif tag in (" ", ""):
            old_left, new_left = old_left - 1, new_left - 1
            if tag == "":
                line = " "       # some tools strip the space of empty context lines; git needs it back
        elif tag != "\\":
            raise PatchParseError(f"line {i + 1}: unexpected line inside the hunk at line {lineno}: {line[:80]!r}")
        hunk.body.append(line)
        i += 1
    if old_left > 0 or new_left > 0:
        raise PatchParseError(f"hunk at line {lineno} is truncated (expected {hunk.old_len}/{hunk.new_len} lines)")
    if old_left < 0 or new_left < 0:
        raise PatchParseError(f"hunk at line {lineno} has more lines than its header says")
    while i < len(lines) and lines[i].startswith("\\"):
        hunk.body.append(lines[i])
        i += 1
    return i


def parse(text: str) -> tuple[list[str], list[RawFile]]:
    """(preamble lines before the first file, file sections). PatchParseError on malformed input."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    files: list[RawFile] = []
    preamble: list[str] = []
    cur: RawFile | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(_GIT_PREFIX):
            cur = RawFile(path=_git_new_path(line), header=[line])
            files.append(cur)
            i += 1
            continue
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old, new = _strip(line[4:]), _strip(lines[i + 1][4:])
            if cur is None or cur.hunks:
                cur = RawFile(path=new if new != "/dev/null" else old)
                files.append(cur)
            cur.header += [line, lines[i + 1]]
            if new != "/dev/null":
                cur.path = new
            if old == "/dev/null":
                cur.status = "added"
            elif new == "/dev/null":
                cur.status, cur.path = "deleted", old
            elif old != new and cur.old_path is None:
                cur.old_path = old
            i += 2
            continue
        hm = HUNK_RE.match(line)
        if hm:
            if cur is None:
                raise PatchParseError(f"line {i + 1}: hunk header before any file header")
            a, b, c, d, section = hm.groups()
            hunk = RawHunk(int(a), int(b) if b is not None else 1, int(c), int(d) if d is not None else 1, section)
            i = _read_body(lines, i + 1, hunk, i + 1)
            cur.hunks.append(hunk)
            continue
        if line.startswith("@@"):
            raise PatchParseError(f"line {i + 1}: malformed hunk header {line[:80]!r}")
        if cur is None:
            preamble.append(line)
        elif cur.hunks:
            # trailing junk after a file's hunks (e.g. a mail signature "-- "): stop this file
            if line.strip() and not line.startswith(("index ", "similarity", "rename ", "new file", "deleted file")):
                preamble.append(line)
        else:
            cur.header.append(line)
            if line.startswith("new file mode"):
                cur.status = "added"
            elif line.startswith("deleted file mode"):
                cur.status = "deleted"
            elif line.startswith("rename from "):
                cur.status, cur.old_path = "renamed", unquote_git_path(line[len("rename from "):])
            elif line.startswith("rename to "):
                cur.path = unquote_git_path(line[len("rename to "):])
            elif line.startswith("Binary files ") or line == "GIT binary patch":
                cur.binary = True
        i += 1
    return preamble, files


def render_file(f: RawFile, keep: list[int] | None = None) -> str:
    """The file section with only the hunks at indexes ``keep`` (default all), ``+start`` recomputed."""
    idx = list(range(len(f.hunks))) if keep is None else sorted(keep)
    out = list(f.header)
    orig_delta = 0          # sum(new_len - old_len) of all earlier hunks in the source patch
    kept_delta = 0          # the same, over earlier hunks that are kept
    for j, h in enumerate(f.hunks):
        if j in idx:
            base = h.new_start - h.old_start - orig_delta      # 0, or +-1 for empty-side hunks
            out.append(h.header(h.old_start + base + kept_delta))
            out.extend(h.body)
            kept_delta += h.new_len - h.old_len
        orig_delta += h.new_len - h.old_len
    return "\n".join(out) + "\n"
