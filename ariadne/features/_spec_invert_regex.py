"""Regex/template algebra behind ``spec-invert``: invert a ``match``/``replace`` rewrite rule.

A rule ``match -> replace`` is invertible when every piece of text the match consumes is either
a literal (reproduced verbatim by the inverse replacement) or a capture group the replacement
copies exactly once, so the forward rewrite loses no information. The match is tokenized into:

* ``lit``    literal text (plain characters, escaped metacharacters, literal non-capturing groups);
* ``group``  a capture group (numbered or named) with its pattern text and an optional quantifier;
* ``ws``     a whitespace run outside a group (``\\s+``, ``\\s*``, ``[ \\t]+``, ``[ \\t]*``): the inverse
             replacement writes one space (``+``) or nothing (``*``), i.e. whitespace is normalized;
* ``zw``     a zero-width assertion (``\\b``, ``^``, ``$``, ``\\A``, ``\\Z``, lookarounds), allowed
             only at the start or the end of the pattern (they are carried over to the inverse); a
             lookaround must be a short token-boundary guard such as ``(?<![\\w.])`` or ``(?!\\s*=)``, a
             longer one tests source-side context that no longer holds after the rewrite;
* anything else (character classes, ``.``, quantifiers on literals, alternation at the top level,
  optional or alternative non-capturing groups, backreferences, inline flags) makes the rule
  ambiguous, and ``why`` says which construct.

The replacement is split into literal text and group references (``\\1``, ``\\g<1>``,
``\\g<name>``). The inverse match is the replacement with its literals escaped and each reference
replaced by the referenced group's pattern (renumbered in order); the inverse replacement is the
original match with its groups replaced by references to the new numbers. ``invert`` also
verifies the result on a synthetic sample when one can be built (``verified``).
"""
from __future__ import annotations

import builtins
import keyword
import re
from dataclasses import dataclass, field

_META = set(".^$*+?{}[]()|\\")
_CLASS_ESC = set("dDwWsS")
_ZW_ESC = set("bBAZ")
MAX_LOOKAROUND = 16          # longer lookarounds test source-side context, not a token boundary
MIN_LITERAL_WORD_CHARS = 4   # an unverifiable inverse needs at least this much literal text
_QUANT_RX = re.compile(r"[*+?]\??|\{\d*(?:,\d*)?\}\??")


class Ambiguous(Exception):
    """The rule cannot be inverted unambiguously; the message says why."""


@dataclass
class Token:
    kind: str                  # lit | group | zw | ws
    text: str                  # lit: the literal text; group/zw: the pattern source
    quant: str = ""            # group quantifier
    name: str | None = None    # named group
    number: int = 0            # capture group number


@dataclass
class Inversion:
    match: str
    replace: str
    verified: bool | None = None   # None: no sample could be built
    sample: str = ""
    notes: list[str] = field(default_factory=list)


def _close(pattern: str, i: int) -> int:
    """Index of the ``)`` closing the group opened at ``pattern[i]``."""
    depth, j, in_class = 0, i, False
    while j < len(pattern):
        c = pattern[j]
        if c == "\\":
            j += 2
            continue
        if in_class:
            in_class = c != "]"
        elif c == "[":
            in_class = True
            if pattern[j + 1:j + 2] == "]":
                j += 1
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    raise Ambiguous("unbalanced parentheses")


def _literal_of(body: str) -> str | None:
    """The literal string ``body`` matches when it is a plain literal pattern, else None."""
    out, i = [], 0
    while i < len(body):
        c = body[i]
        if c == "\\":
            if i + 1 >= len(body):
                return None
            n = body[i + 1]
            if n.isalnum() and n not in "nt":
                return None
            out.append({"n": "\n", "t": "\t"}.get(n, n))
            i += 2
            continue
        if c in _META:
            return None
        out.append(c)
        i += 1
    return "".join(out)


def _quant_at(pattern: str, i: int) -> str:
    m = _QUANT_RX.match(pattern, i)
    return m.group(0) if m else ""


def _check_group_body(body: str) -> None:
    """A group body must stand alone: no nested captures, no references to other groups."""
    try:
        nested = re.compile(body).groups
    except re.error as e:
        raise Ambiguous(f"capture group refers to another group ({e})") from e
    if nested:
        raise Ambiguous("nested capture groups")


def tokenize(pattern: str) -> list[Token]:
    """Tokens of ``pattern``; raises Ambiguous for constructs that lose information."""
    toks: list[Token] = []
    i, number = 0, 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\":
            n = pattern[i + 1:i + 2]
            if not n:
                raise Ambiguous("trailing backslash")
            if n == "s" and pattern[i + 2:i + 3] in ("+", "*"):
                toks.append(Token("ws", "\\s", pattern[i + 2]))
                i += 3
                continue
            if n in _ZW_ESC:
                toks.append(Token("zw", "\\" + n))
            elif n in _CLASS_ESC:
                raise Ambiguous(f"character class \\{n} outside a capture group")
            elif n.isdigit():
                raise Ambiguous("backreference in the match")
            elif n.isalpha() and n not in "nt":
                raise Ambiguous(f"escape \\{n} outside a capture group")
            else:
                toks.append(Token("lit", {"n": "\n", "t": "\t"}.get(n, n)))
            i += 2
        elif c in "^$":
            toks.append(Token("zw", c))
            i += 1
        elif c == "(":
            j = _close(pattern, i)
            body = pattern[i + 1:j]
            q = _quant_at(pattern, j + 1)
            end = j + 1 + len(q)
            if body.startswith(("?=", "?!", "?<=", "?<!")):
                if q:
                    raise Ambiguous("quantified lookaround")
                inner = body[3:] if body.startswith("?<") else body[2:]
                if (len(inner) > MAX_LOOKAROUND or "(" in inner.replace("\\(", "") or "[\\s\\S]" in inner
                        or ".*" in inner):
                    raise Ambiguous(f"context lookaround ({body[:24]}...) describes the source side, not the target")
                toks.append(Token("zw", pattern[i:j + 1]))
            elif body.startswith("?:"):
                lit = _literal_of(body[2:])
                if lit is None or q:
                    raise Ambiguous(f"optional or alternative text dropped by ({body}){q}")
                toks.append(Token("lit", lit))
            elif body.startswith("?P<") or body.startswith("?<"):
                k = body.index(">")
                inner = body[k + 1:]
                number += 1
                _check_group_body(inner)
                toks.append(Token("group", inner, q, body[body.index("<") + 1:k], number))
            elif body.startswith("?"):
                raise Ambiguous(f"unsupported group construct ({body[:4]}...)")
            else:
                number += 1
                _check_group_body(body)
                toks.append(Token("group", body, q, None, number))
            i = end
            continue
        elif c == "[" and pattern[i:i + 6] in ("[ \\t]+", "[ \\t]*"):
            toks.append(Token("ws", "[ \\t]", pattern[i + 5]))
            i += 6
            continue
        elif c == "[":
            raise Ambiguous("character class outside a capture group")
        elif c == "|":
            raise Ambiguous("top-level alternation")
        elif c == ".":
            raise Ambiguous("'.' wildcard outside a capture group")
        elif c in "*+?{":
            raise Ambiguous(f"quantifier {c!r} on literal text")
        else:
            toks.append(Token("lit", c))
            i += 1
        # a quantifier straight after a literal/escape makes that literal optional/repeated
        if i < len(pattern) and toks and toks[-1].kind in ("lit", "zw") and _quant_at(pattern, i):
            raise Ambiguous(f"quantifier on {'literal text' if toks[-1].kind == 'lit' else 'an assertion'}")
    # merge consecutive literals; zero-width assertions only at the edges
    merged: list[Token] = []
    for t in toks:
        if t.kind == "lit" and merged and merged[-1].kind == "lit":
            merged[-1].text += t.text
        else:
            merged.append(t)
    core = [k for k, t in enumerate(merged) if t.kind != "zw"]
    if core:
        first, last = core[0], core[-1]
        if any(t.kind == "zw" for t in merged[first:last + 1]):
            raise Ambiguous("zero-width assertion in the middle of the pattern")
    return merged


_REF = re.compile(r"\\(?:g<([^>]+)>|(\d{1,2}))|\\(.)", re.DOTALL)


def template_parts(template: str, groups: dict[str, int]) -> list[tuple[str, str | int]]:
    """(``lit``, text) / (``ref``, group number) pieces of a replacement template."""
    out: list[tuple[str, str | int]] = []
    pos = 0
    for m in _REF.finditer(template):
        if m.start() > pos:
            out.append(("lit", template[pos:m.start()]))
        named, num, esc = m.groups()
        if esc is not None:
            out.append(("lit", {"n": "\n", "t": "\t", "\\": "\\"}.get(esc, "\\" + esc)))
        else:
            key = named if named is not None else num
            n = int(key) if str(key).isdigit() else groups.get(str(key))
            if n is None:
                raise Ambiguous(f"replace references unknown group {key!r}")
            out.append(("ref", n))
        pos = m.end()
    if pos < len(template):
        out.append(("lit", template[pos:]))
    merged: list[tuple[str, str | int]] = []
    for kind, val in out:
        if kind == "lit" and merged and merged[-1][0] == "lit":
            merged[-1] = ("lit", str(merged[-1][1]) + str(val))
        else:
            merged.append((kind, val))
    return merged


def _esc(text: str) -> str:
    return "".join("\\" + c if c in _META else ("\\n" if c == "\n" else c) for c in text)


def _tpl_esc(text: str) -> str:
    return text.replace("\\", "\\\\")


_SAMPLES = {"": "", r"\s*": "", r"\s+": " ", r"[ \t]*": "", r"[ \t]+": " ", r"\w+": "x", r"[\w.]+": "x",
            r"\d+": "1", r"[A-Za-z_]\w*": "x"}


def sample_for(token: Token) -> str | None:
    """A string the group matches (first alternative of a literal alternation, simple classes)."""
    if token.quant in ("?", "*", "??", "*?"):
        return ""
    body = token.text
    if body in _SAMPLES:
        return _SAMPLES[body]
    alts = body.split("|")
    lits = [_literal_of(a) for a in alts]
    if all(x is not None for x in lits):
        return lits[0]
    return None


def _ws_text(t: Token) -> str:
    return " " if t.quant == "+" else ""


def _zw_compatible(zw: str, neighbour: str) -> bool:
    """``\\b`` next to a non-word character no longer means a word boundary."""
    if zw not in ("\\b", "\\B") or not neighbour:
        return True
    return bool(re.match(r"\w", neighbour))


def invert(match: str, replace: str) -> Inversion:
    """The inverse rule of ``match -> replace``; raises Ambiguous when it is not unambiguous."""
    try:
        rx = re.compile(match, re.MULTILINE)
    except re.error as e:
        raise Ambiguous(f"invalid regex: {e}") from e
    if rx.flags & ~(re.MULTILINE | re.UNICODE):
        raise Ambiguous("inline flags")
    toks = tokenize(match)
    groups = {t.name: t.number for t in toks if t.kind == "group" and t.name}
    parts = template_parts(replace, groups)
    if any(k == "lit" and "\n" in str(v) for k, v in parts):
        raise Ambiguous("replacement spans several lines (one line becomes many)")
    refs = [int(v) for k, v in parts if k == "ref"]
    by_num = {t.number: t for t in toks if t.kind == "group"}
    for n in refs:
        if n not in by_num:
            raise Ambiguous(f"replace references group {n}, which the match does not define")
    dupes = sorted({n for n in refs if refs.count(n) > 1})
    if dupes:
        raise Ambiguous(f"group(s) {dupes} copied more than once")
    dropped = sorted(set(by_num) - set(refs))
    if dropped:
        raise Ambiguous(f"group(s) {dropped} matched but dropped by the replacement")
    if not any(k == "lit" and v for k, v in parts) and not refs:
        raise Ambiguous("empty replacement (deletion cannot be undone)")
    notes: list[str] = []
    lead = toks[:next((k for k, t in enumerate(toks) if t.kind != "zw"), len(toks))]
    trail_start = max((k for k, t in enumerate(toks) if t.kind != "zw"), default=-1) + 1
    trail = toks[trail_start:] if trail_start > 0 else []
    new_num: dict[int, int] = {n: i for i, n in enumerate(refs, start=1)}
    first_char = str(parts[0][1])[:1] if parts and parts[0][0] == "lit" else ""
    last_char = str(parts[-1][1])[-1:] if parts and parts[-1][0] == "lit" else ""
    body: list[str] = []
    for t in lead:
        if _zw_compatible(t.text, first_char):
            body.append(t.text)
        else:
            notes.append(f"dropped leading {t.text} (the inverse starts with {first_char!r})")
    for kind, val in parts:
        if kind == "lit":
            body.append(_esc(str(val)))
        else:
            g = by_num[int(val)]
            body.append(f"({g.text}){g.quant}")
    for t in trail:
        if _zw_compatible(t.text, last_char):
            body.append(t.text)
        else:
            notes.append(f"dropped trailing {t.text} (the inverse ends with {last_char!r})")
    inv_match = "".join(body)
    inv_replace = "".join(_tpl_esc(t.text) if t.kind == "lit" else _ws_text(t) if t.kind == "ws"
                          else f"\\g<{new_num[t.number]}>" for t in toks if t.kind != "zw")
    if any(t.kind == "ws" for t in toks):
        notes.append("whitespace runs are normalized (one space or none)")
    if not inv_match or inv_match == "".join(t.text for t in lead + trail):
        raise Ambiguous("inverse pattern would be empty")
    try:
        inv_rx = re.compile(inv_match, re.MULTILINE)
    except re.error as e:
        raise Ambiguous(f"inverse regex does not compile: {e}") from e
    inv = Inversion(inv_match, inv_replace, notes=notes)
    pieces: list[str | None] = [t.text if t.kind == "lit" else _ws_text(t) if t.kind == "ws" else sample_for(t)
                                for t in toks if t.kind != "zw"]
    sample = None
    if all(p is not None for p in pieces):
        base = "".join(p for p in pieces if p is not None)
        sample = next((c for c in (base, base + "x", base + "(x)", "x = " + base, base + " ") if rx.search(c)), None)
    core = re.sub(r"\\b|\(\?<?[=!][^)]*\)|\^|\$", "", inv_match).replace("\\", "")
    if core.isidentifier() and (core in dir(builtins) or keyword.iskeyword(core)):
        raise Ambiguous(f"the inverse would match every {core!r}, which existed before the migration")
    if sample is None:
        literal = "".join(str(v) for k, v in parts if k == "lit")
        if len(re.findall(r"\w", literal)) < MIN_LITERAL_WORD_CHARS:
            raise Ambiguous(f"the inverse pattern is too generic (literal text {literal!r}) and could not be verified")
        return inv
    if inv_rx.search(sample):
        raise Ambiguous(f"the inverse pattern also matches the original text {sample!r} (target text pre-exists)")
    forward = rx.sub(replace, sample)
    back = inv_rx.sub(inv_replace, forward)
    inv.sample, inv.verified = sample, back == sample
    if not inv.verified:
        raise Ambiguous(f"round trip failed on {sample!r}: -> {forward!r} -> {back!r}")
    return inv
