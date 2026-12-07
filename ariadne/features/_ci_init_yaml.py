"""A deliberately small YAML subset: an emitter for generated CI files and a parser to check them.

The subset is block style only: mappings, sequences (``- item``, ``- key: value``), plain,
single-quoted and double-quoted scalars, ``null`` for an empty value, full-line comments and blank
lines. Flow collections (``[a, b]``, ``{a: b}``), anchors, tags and multi-line scalars are not
emitted and are rejected by the parser with a line number. Stdlib only.
"""
from __future__ import annotations

import json
import re
from typing import Any

INDENT = 2
_RESERVED = {"true", "false", "yes", "no", "on", "off", "y", "n", "null", "~", ""}
_INDICATORS = set("-?:,[]{}#&*!|>'\"%@`")
_NUMBER = re.compile(r"^[-+]?(\d[\d_]*(\.\d*)?|\.\d+)([eE][-+]?\d+)?$|^0[xo][0-9a-fA-F]+$")
_KEY = re.compile(r"^(?:'((?:[^']|'')*)'|\"((?:[^\"\\]|\\.)*)\"|([^\s'\"#\-?:,\[\]{}&*!|>%@`][^:#]*?))"
                  r"\s*:(?:\s+(.*))?$")


class YamlError(ValueError):
    """A document outside the supported subset, or malformed."""


def _plain_ok(s: str) -> bool:
    return (s.strip() == s and s.lower() not in _RESERVED and s[0] not in _INDICATORS
            and ": " not in s and " #" not in s and not s.endswith(":") and not _NUMBER.match(s)
            and "\t" not in s)


def scalar(value: Any) -> str:
    """One YAML scalar (plain if unambiguous, else single-quoted)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return json.dumps(value)
    if not isinstance(value, str):
        raise YamlError(f"cannot emit {type(value).__name__} as a scalar")
    if "\n" in value or "\r" in value:
        raise YamlError(f"multi-line scalars are not supported: {value!r}")
    return value if _plain_ok(value) else "'" + value.replace("'", "''") + "'"


def _key(k: Any) -> str:
    if not isinstance(k, str) or not k:
        raise YamlError(f"mapping keys must be non-empty strings, got {k!r}")
    return k if re.fullmatch(r"[A-Za-z_][\w.-]*", k) else scalar(k)


def _emit(node: Any, indent: int) -> list[str]:
    pad = " " * indent
    lines: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{_key(k)}:")
                lines += _emit(v, indent + INDENT)
            elif v is None:
                lines.append(f"{pad}{_key(k)}:")
            elif isinstance(v, (dict, list)):
                raise YamlError(f"empty collection for key {k!r} (flow style is not supported)")
            else:
                lines.append(f"{pad}{_key(k)}: {scalar(v)}")
        return lines
    if isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)) and item:
                child = _emit(item, indent + INDENT)
                lines.append(f"{pad}- {child[0].lstrip()}")
                lines += child[1:]
            elif isinstance(item, (dict, list)):
                raise YamlError("empty collection in a sequence (flow style is not supported)")
            else:
                lines.append(f"{pad}- {scalar(item)}")
        return lines
    return [pad + scalar(node)]


def dump(doc: dict[str, Any], header: list[str] | None = None) -> str:
    """The YAML text for ``doc`` with optional ``# comment`` header lines; top-level keys are separated
    by a blank line for readability."""
    out = [f"# {h}".rstrip() for h in header or []]
    for k, v in doc.items():
        if out:
            out.append("")
        out += _emit({k: v}, 0)
    return "\n".join(out) + "\n"


def _parse_scalar(text: str, lineno: int) -> Any:
    if text.startswith("'"):
        if len(text) < 2 or not text.endswith("'") or re.search(r"(?<!')'(?!')", text[1:-1]):
            raise YamlError(f"line {lineno}: malformed single-quoted scalar")
        return text[1:-1].replace("''", "'")
    if text.startswith('"'):
        try:
            value = json.loads(text)
        except json.JSONDecodeError as e:
            raise YamlError(f"line {lineno}: malformed double-quoted scalar: {e}") from e
        if not isinstance(value, str):
            raise YamlError(f"line {lineno}: malformed double-quoted scalar")
        return value
    if text[0] in "[{&*!|>":
        raise YamlError(f"line {lineno}: flow collections, anchors, tags and block scalars are not supported")
    if ": " in text or text.endswith(":") or " #" in text:
        raise YamlError(f"line {lineno}: ambiguous plain scalar {text!r} (quote it)")
    low = text.lower()
    if low in ("null", "~"):
        return None
    if low in ("true", "false"):
        return low == "true"
    if re.fullmatch(r"[-+]?\d+", text):
        return int(text)
    if _NUMBER.match(text):
        return float(text.replace("_", ""))
    return text


class _Parser:
    def __init__(self, text: str) -> None:
        self.lines: list[tuple[int, int, str]] = []  # (lineno, indent, content)
        for n, raw in enumerate(text.splitlines(), 1):
            body = raw.rstrip()
            if not body.strip() or body.lstrip().startswith("#"):
                continue
            stripped = body.lstrip(" ")
            if stripped.startswith("\t"):
                raise YamlError(f"line {n}: tabs are not allowed in indentation")
            self.lines.append((n, len(body) - len(stripped), stripped))
        self.i = 0

    def parse(self) -> Any:
        if not self.lines:
            return None
        if self.lines[0][1] != 0:
            raise YamlError(f"line {self.lines[0][0]}: the document must start at column 0")
        node = self._block(0)
        if self.i < len(self.lines):
            n, ind, _ = self.lines[self.i]
            raise YamlError(f"line {n}: unexpected indentation {ind}")
        return node

    def _block(self, indent: int) -> Any:
        _, _, content = self.lines[self.i]
        if content == "-" or content.startswith("- "):
            return self._sequence(indent)
        return self._mapping(indent)

    def _child(self, indent: int, allow_seq_same_level: bool) -> Any:
        """The nested block after ``key:`` or ``-`` at ``indent`` (None if there is none)."""
        if self.i >= len(self.lines):
            return None
        _, ind, content = self.lines[self.i]
        if ind > indent:
            return self._block(ind)
        if allow_seq_same_level and ind == indent and (content == "-" or content.startswith("- ")):
            return self._sequence(indent)
        return None

    def _sequence(self, indent: int) -> list[Any]:
        items: list[Any] = []
        while self.i < len(self.lines):
            n, ind, content = self.lines[self.i]
            if ind < indent:
                break
            if ind > indent:
                raise YamlError(f"line {n}: unexpected indentation {ind} (expected {indent})")
            if not (content == "-" or content.startswith("- ")):
                break
            rest = content[1:].lstrip(" ")
            if not rest:
                self.i += 1
                items.append(self._child(indent, False))
                continue
            offset = ind + len(content) - len(rest)
            if _KEY.match(rest):
                self.lines[self.i] = (n, offset, rest)  # "- key: v" opens a mapping at the item's column
                items.append(self._mapping(offset))
            else:
                self.i += 1
                items.append(_parse_scalar(rest, n))
        return items

    def _mapping(self, indent: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        while self.i < len(self.lines):
            n, ind, content = self.lines[self.i]
            if ind < indent:
                break
            if ind > indent:
                raise YamlError(f"line {n}: unexpected indentation {ind} (expected {indent})")
            if content == "-" or content.startswith("- "):
                break
            m = _KEY.match(content)
            if not m:
                raise YamlError(f"line {n}: expected 'key: value', got {content!r}")
            sq, dq, plain, value = m.groups()
            key = sq.replace("''", "'") if sq is not None else json.loads(f'"{dq}"') if dq is not None else plain
            if key in out:
                raise YamlError(f"line {n}: duplicate key {key!r}")
            self.i += 1
            out[key] = _parse_scalar(value.strip(), n) if value and value.strip() else self._child(indent, True)
        return out


def load(text: str) -> Any:
    """Parse ``text`` (the supported subset); raises :class:`YamlError` with a line number."""
    return _Parser(text).parse()
