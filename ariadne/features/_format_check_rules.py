"""Formatting regression checks between two versions of one file (private helper of ``format_check``).

``compare(rel, before, after, max_len)`` returns findings; ``before`` is ``None`` for a file
the run created. Lines are split on ``\\n`` only so a ``\\r`` stays visible as a line ending.
Only *new* lines (``difflib`` insert/replace blocks of the after-text) are judged for trailing
whitespace, indentation and length, so formatting the run did not touch is never blamed on it.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

CHECKS = ("line-endings", "trailing-whitespace", "mixed-indent", "final-newline", "line-length", "encoding")
_BOM = b"\xef\xbb\xbf"
_INDENT = re.compile(r"^[ \t]*")
_MAX_LISTED = 20


@dataclass
class Finding:
    check: str
    detail: str
    lines: list[int]  # 1-based line numbers in the after-text (empty for whole-file checks)

    def to_dict(self) -> dict[str, object]:
        return {"check": self.check, "detail": self.detail, "lines": self.lines[:_MAX_LISTED],
                "n_lines": len(self.lines)}


def _lines(raw: bytes) -> list[str]:
    text = raw.decode("utf-8", "surrogateescape")
    parts = text.split("\n")
    out = [p + "\n" for p in parts[:-1]]
    return out + ([parts[-1]] if parts[-1] else [])


def eol_style(lines: list[str]) -> str:
    """``lf`` | ``crlf`` | ``cr`` | ``mixed`` | ``none`` (no line ending at all)."""
    kinds = {"crlf" if ln.endswith("\r\n") else "lf" for ln in lines if ln.endswith("\n")}
    if any("\r" in ln.rstrip("\r\n") for ln in lines):
        kinds.add("cr")
    if not kinds:
        return "none"
    return kinds.pop() if len(kinds) == 1 else "mixed"


def _body(line: str) -> str:
    return line.rstrip("\n").rstrip("\r")


def _indent_kind(lines: list[str]) -> str:
    """Dominant indentation of ``lines``: ``spaces``, ``tabs`` or ``none``."""
    tabs = sum(1 for ln in lines if ln.startswith("\t"))
    spaces = sum(1 for ln in lines if ln.startswith(" "))
    if not tabs and not spaces:
        return "none"
    return "tabs" if tabs > spaces else "spaces"


def new_line_numbers(before: list[str], after: list[str]) -> list[int]:
    """0-based indices of ``after`` lines that are inserted or replaced relative to ``before``."""
    sm = difflib.SequenceMatcher(None, [_body(x) for x in before], [_body(x) for x in after], autojunk=False)
    return [j for tag, _, _, j1, j2 in sm.get_opcodes() if tag in ("insert", "replace") for j in range(j1, j2)]


def _encoding(before: bytes | None, after: bytes) -> list[Finding]:
    out: list[Finding] = []
    had_bom = before is not None and before.startswith(_BOM)
    if had_bom != after.startswith(_BOM):
        out.append(Finding("encoding", "UTF-8 BOM " + ("removed" if had_bom else "added"), []))
    try:
        after.decode("utf-8")
    except UnicodeDecodeError as e:
        ok_before = before is None
        if before is not None:
            try:
                before.decode("utf-8")
                ok_before = True
            except UnicodeDecodeError:
                ok_before = False
        if ok_before:
            out.append(Finding("encoding", f"file is no longer valid UTF-8 (byte {e.start})", []))
    return out


def compare(rel: str, before: bytes | None, after: bytes, max_len: int | None) -> list[Finding]:
    """Formatting regressions of ``after`` vs ``before``; ``max_len`` None skips the length check."""
    old = _lines(before) if before is not None else []
    new = _lines(after)
    findings = _encoding(before, after)
    old_eol, new_eol = eol_style(old), eol_style(new)
    if new_eol == "mixed" and old_eol != "mixed":
        crlf = [i + 1 for i, ln in enumerate(new) if ln.endswith("\r\n")]
        lf = [i + 1 for i, ln in enumerate(new) if ln.endswith("\n") and not ln.endswith("\r\n")]
        minority = crlf if len(crlf) <= len(lf) else lf
        findings.append(Finding("line-endings", f"line endings became mixed (was {old_eol})", minority))
    elif old_eol not in ("none", "mixed") and new_eol not in ("none", old_eol, "mixed"):
        findings.append(Finding("line-endings", f"line endings changed from {old_eol} to {new_eol}", []))
    if new and not new[-1].endswith("\n") and (not old or old[-1].endswith("\n")):
        findings.append(Finding("final-newline", "file no longer ends with a newline", [len(new)]))
    added = new_line_numbers(old, new)
    trailing = [j + 1 for j in added if _body(new[j]) != _body(new[j]).rstrip(" \t")]
    if trailing:
        findings.append(Finding("trailing-whitespace", f"{len(trailing)} new line(s) end in whitespace", trailing))
    findings.extend(_indent_findings(old, new, added))
    if max_len is not None and rel.endswith((".py", ".pyi")):
        long_old = {_body(x) for x in old if len(_body(x)) > max_len}
        too_long = [j + 1 for j in added if len(_body(new[j])) > max_len and _body(new[j]) not in long_old]
        if too_long:
            findings.append(Finding("line-length", f"{len(too_long)} new line(s) longer than {max_len}", too_long))
    return findings


def _indent_findings(old: list[str], new: list[str], added: list[int]) -> list[Finding]:
    mixed = [j + 1 for j in added if " " in (ind := _INDENT.match(new[j]).group()) and "\t" in ind]  # type: ignore[union-attr]
    out = [Finding("mixed-indent", f"{len(mixed)} new line(s) indent with both tabs and spaces", mixed)] if mixed else []
    style = _indent_kind(old) if old else _indent_kind([new[j] for j in range(len(new)) if j not in set(added)])
    if style in ("spaces", "tabs"):
        other = "\t" if style == "spaces" else " "
        odd = [j + 1 for j in added if new[j].startswith(other) and _body(new[j]).strip()
               and (j + 1) not in mixed]
        if odd:
            what = "tabs" if style == "spaces" else "spaces"
            out.append(Finding("mixed-indent", f"{len(odd)} new line(s) indent with {what} in a file indented "
                                               f"with {style}", odd))
    return out
