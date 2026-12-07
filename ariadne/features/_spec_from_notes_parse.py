"""Release-note parsing for ``spec-from-notes``: notes text -> API change findings.

The parser is pure (no I/O): :func:`parse_notes` takes the notes text and returns
:class:`Finding` objects with 1-based provenance line numbers. It understands
markdown and reStructuredText:

* fenced (```` ``` ````/``~~~``) and rst literal blocks (``::`` paragraphs,
  ``.. code-block::``) are skipped unless ``include_code`` is set;
* headings (``#``-style and rst underlined/overlined) form a heading path, which the
  ``section`` regex filters on and which gives context (a bullet under a
  "Deprecated"/"Removed" heading that names an API is a deprecation/removal);
* list items and paragraphs are joined into blocks (continuation lines included),
  inline code (`` `x` ``, rst ````x````, ``:func:`~pkg.x```) becomes a code token.

Recognised phrasings (case-insensitive), with ``X``/``Y`` an API name:
"X is deprecated[, use Y]", "deprecated X in favour of Y", "X was renamed to Y",
"renamed X to Y", "X -> Y" (also ``→``/``=>``), "X is replaced by Y",
"replace X with Y", "use Y instead of X", "removed X", "X has been removed",
and keyword-argument renames such as "argument a of f renamed to b" or
"`a=` -> `b=`".
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

KWARG_WORDS = frozenset({"keyword", "argument", "parameter", "kwarg", "arg", "param", "option"})
_KW = (r"(?:keyword[\s-]+argument|keyword|argument|parameter|kwarg|arg|param|option|function|method|class"
       r"|module|attribute|property|constant|exception|decorator|alias|setting|field|variable|member|type"
       r"|interface|enum|struct|define|helper|api)s?")
_STOP = ("use|used|uses|the|of|to|in|on|for|is|are|was|were|has|have|been|be|and|or|now|it|its|this|that|these"
         "|those|support|instead|with|by|which|deprecated|removed|renamed|replaced|not|no|new|old|from|into|as"
         "|all|any|some|also|please|should|will|can|may|you|we|our|your|see|note")
# A name: a code placeholder or a bare dotted identifier that is not a common English word.
_N = (r"(?<![\w.])(?:⟦\d+⟧|(?!(?:" + _STOP + r")(?![\w.]))[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?:\(\))?)(?!\w|\.\w)")
_SUBJ = (rf"(?:(?P<k1>{_KW})\s+)?(?P<src>{_N})(?:\s+(?P<k2>{_KW}))?"
         rf"(?:\s+(?:of|on|in|for|to)\s+(?:the\s+)?(?P<owner>{_N})(?:\s+(?P<k3>{_KW}))?)?")
_TGT = rf"(?:the\s+)?(?:(?P<k4>{_KW})\s+)?(?P<tgt>{_N})"
_BE = r"(?:(?:has|have)\s+been\s+|is\s+|are\s+|was\s+|were\s+|got\s+|gets\s+)?(?:now\s+)?"

# (pattern name, change kind, compiled regex); order = priority when two patterns find one pair.
_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (name, kind, re.compile(rx, re.IGNORECASE)) for name, kind, rx in (
        ("renamed-to", "renamed", rf"{_SUBJ}\s+{_BE}renamed\s+(?:to|as|into)\s+{_TGT}"),
        ("rename-x-to-y", "renamed", rf"\brenamed?\s+(?:the\s+)?{_SUBJ}\s+to\s+{_TGT}"),
        ("replaced-by", "replaced", rf"{_SUBJ}\s+{_BE}(?:replaced|superseded)\s+(?:by|with)\s+{_TGT}"),
        ("replace-x-with-y", "replaced", rf"\breplace[ds]?\s+(?:the\s+)?{_SUBJ}\s+(?:with|by)\s+{_TGT}"),
        ("use-y-instead-of-x", "replaced",
         rf"\buse\s+{_TGT}(?:\s+(?P<k5>{_KW}))?\s+instead\s+of\s+(?:the\s+)?{_SUBJ}"),
        ("is-deprecated", "deprecated",
         rf"{_SUBJ}\s+{_BE}(?:deprecated|obsolete|pending\s+deprecation)\b"),
        ("deprecate-x", "deprecated", rf"\bdeprecat(?:ed?|es|ing)\s+(?:the\s+)?(?:use\s+of\s+)?{_SUBJ}"),
        ("removed-x", "removed", rf"\b(?:removed|dropped|deleted)\s+(?:the\s+)?(?:deprecated\s+)?{_SUBJ}"),
        ("x-removed", "removed", rf"{_SUBJ}\s+{_BE}(?:removed|dropped|deleted)\b"),
        ("arrow", "renamed", rf"(?P<src>{_N})\s*(?:->|→|=>|⇒|⟶)\s*(?P<tgt>{_N})"),
    )
]
# A replacement named after a deprecation/removal: "..., use Y", "in favour of Y", ...
_REPL = re.compile(
    r"(?:\buse|\bin\s+favou?r\s+of|\breplaced\s+(?:by|with)|\bsuperseded\s+by|\bprefer|\bswitch\s+to"
    rf"|\bmigrate\s+to|\bmoved\s+to|\bsee)\s+{_TGT}(?:\s+instead)?", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.;!?](?=\s|$)")
_PLACEHOLDER = re.compile(r"⟦(\d+)⟧")
_CODE_SPAN = re.compile(r"(?::[\w:.+-]+:)?(?:``(?P<d>.+?)``|`(?P<s>[^`\n]+)`)_?")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_LIST_ITEM = re.compile(r"^(\s*)(?:[-*+•]|\d+[.)]|#\.)\s+")
_MD_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+:._])\1{2,}\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_RST_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+(?:code-block|code|sourcecode|highlight|doctest)::")
_IDENT = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
_KWARG_CODE = re.compile(r"([A-Za-z_]\w*)\s*=(?!=).*")
_CALL_CODE = re.compile(r"@?([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*(?:\(.*\))?\s*(?:->.*)?")
_RST_REF = re.compile(r".*?<([^<>]+)>")
_CONTEXT_WORDS = (("deprecat", "deprecated"), ("remov", "removed"), ("renam", "renamed"))


@dataclass
class Token:
    """One API name occurring in the notes."""
    raw: str
    name: str | None        # identifier (dotted) or None when the code span is not an identifier
    code: bool              # written as inline code
    kwarg: bool = False     # written as ``name=`` / ``name=value``

    @property
    def api_like(self) -> bool:
        """A bare word that still looks like code: dotted, called, snake_case or CamelCase."""
        if self.code:
            return self.name is not None
        n = self.name or ""
        camel = any(c.isupper() for c in n[1:]) and any(c.islower() for c in n)
        return "." in n or "()" in self.raw or "_" in n or camel


@dataclass
class Finding:
    """One API change: ``source`` becomes ``target`` (None when removed/deprecated without one)."""
    kind: str                       # renamed | replaced | deprecated | removed | kwarg-renamed
    source: str
    target: str | None
    line: int
    text: str
    confidence: float
    pattern: str
    function: str | None = None     # owning function of a keyword-argument rename
    headings: list[str] = field(default_factory=list)


@dataclass
class Block:
    """A paragraph or list item, joined into one line with an offset -> line map."""
    lines: list[int] = field(default_factory=list)
    starts: list[int] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)
    tokens: list[Token] = field(default_factory=list)
    headings: tuple[str, ...] = ()

    def add(self, lineno: int, text: str) -> None:
        start = sum(len(p) + 1 for p in self.parts)
        self.lines.append(lineno)
        self.starts.append(start)
        self.parts.append(_normalise(text, self.tokens))

    @property
    def text(self) -> str:
        return " ".join(self.parts)

    def line_at(self, offset: int) -> int:
        return self.lines[max(0, bisect.bisect_right(self.starts, offset) - 1)]


def code_token(raw: str) -> Token:
    """Interpret an inline code span: ``~pkg.f()`` -> ``pkg.f``, ``a=1`` -> kwarg ``a``."""
    s = raw.strip()
    ref = _RST_REF.fullmatch(s)
    if ref:
        s = ref.group(1)
    s = s.lstrip("~!").strip()
    kw = _KWARG_CODE.fullmatch(s)
    if kw:
        return Token(raw, kw.group(1), True, kwarg=True)
    call = _CALL_CODE.fullmatch(s)
    return Token(raw, call.group(1) if call else None, True)


def _normalise(line: str, tokens: list[Token]) -> str:
    """Strip markup and replace inline code spans by ``⟦i⟧`` placeholders into ``tokens``."""
    # A literal "⟦3⟧" in the notes would otherwise be read back as a reference to code token 3.
    line = _MD_LINK.sub(r"\1", line).replace("**", "").replace("⟦", "[").replace("⟧", "]")

    def repl(m: re.Match[str]) -> str:
        tokens.append(code_token(m.group("d") or m.group("s") or ""))
        return f"⟦{len(tokens) - 1}⟧"

    return _CODE_SPAN.sub(repl, line)


def _heading_level(store: dict[str, int], key: str) -> int:
    """rst heading levels follow the order in which underline styles first appear."""
    return store.setdefault(key, len(store) + 1)


class _Scanner:
    """Splits notes into blocks, tracking headings and skipping code blocks."""

    def __init__(self, text: str, include_code: bool) -> None:
        self.lines = text.splitlines()
        self.include_code = include_code
        self.stack: list[tuple[int, str]] = []
        self.rst_levels: dict[str, int] = {}
        self.blocks: list[Block] = []
        self.current: Block | None = None

    def _close(self) -> None:
        if self.current and self.current.parts:
            self.blocks.append(self.current)
        self.current = None

    def _heading(self, level: int, title: str) -> None:
        self._close()
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, title.strip()))

    def _rst_heading_at(self, i: int) -> str | None:
        """Underline style when line ``i`` is an rst heading title, else None."""
        if i + 1 >= len(self.lines) or not self.lines[i].strip():
            return None
        under = _RST_UNDERLINE.match(self.lines[i + 1])
        if under and len(self.lines[i + 1].strip()) >= len(self.lines[i].strip()) and not \
                _RST_UNDERLINE.match(self.lines[i]):
            over = i > 0 and self.lines[i - 1].strip() == self.lines[i + 1].strip()
            return ("o" if over else "u") + under.group(1)
        return None

    def run(self) -> list[Block]:
        i, fence, literal_indent = 0, None, None
        while i < len(self.lines):
            line = self.lines[i]
            if fence is not None:
                fence = None if line.strip().startswith(fence) else fence
                i += 1
                continue
            if literal_indent is not None:
                indent = len(line) - len(line.lstrip())
                if not line.strip() or indent > literal_indent:
                    i += 1
                    continue
                literal_indent = None
            i = self._line(i, line)
            if not self.include_code:
                fm = _FENCE.match(line)
                if fm:
                    self._close()
                    fence = fm.group(1)
                    continue
                directive = _RST_DIRECTIVE.match(line)
                if directive or (line.rstrip().endswith("::") and not line.strip().startswith("..")):
                    self._close()
                    literal_indent = len(line) - len(line.lstrip())
        self._close()
        return self.blocks

    def _line(self, i: int, line: str) -> int:
        """Consume line ``i`` (and an rst underline); return the next index."""
        md = _MD_HEADING.match(line)
        if md:
            self._heading(len(md.group(1)), md.group(2))
            return i + 1
        style = self._rst_heading_at(i)
        if style:
            self._heading(_heading_level(self.rst_levels, style), line)
            return i + 2
        if _RST_UNDERLINE.match(line) or (_FENCE.match(line) and not self.include_code):
            self._close()
            return i + 1
        if not line.strip():
            self._close()
            return i + 1
        item = _LIST_ITEM.match(line)
        if item or self.current is None:
            self._close()
            self.current = Block(headings=tuple(t for _, t in self.stack))
        text = line[item.end():] if item else line.strip()
        if line.rstrip().endswith("::"):
            text = text.rstrip()[:-1]
        self.current.add(i + 1, text)
        return i + 1


def split_blocks(text: str, include_code: bool = False) -> list[Block]:
    """Paragraph/list-item blocks of the notes, each with its heading path."""
    return _Scanner(text, include_code).run()


def _token(block: Block, raw: str | None) -> Token | None:
    if raw is None:
        return None
    ph = _PLACEHOLDER.fullmatch(raw)
    if ph:
        return block.tokens[int(ph.group(1))]
    return Token(raw, raw.removesuffix("()"), False)


def _sentence_window(text: str, start: int, sentences: int = 2) -> str:
    """Text from ``start`` through the end of the ``sentences``-th sentence boundary."""
    end = start
    for _ in range(sentences):
        m = _SENTENCE_END.search(text, end)
        if not m:
            return text[start:]
        end = m.end()
    return text[start:end]


def _replacement(block: Block, start: int) -> tuple[Token | None, bool]:
    """First acceptable "use Y"-style replacement after ``start`` (same or next sentence)."""
    window = _sentence_window(block.text, start)
    for m in _REPL.finditer(window):
        tok = _token(block, m.group("tgt"))
        if tok and tok.name and (tok.api_like or tok.kwarg):
            return tok, bool(m.group("k4") and _is_kwarg_word(m.group("k4")))
    return None, False


def _is_kwarg_word(word: str | None) -> bool:
    if not word:
        return False
    w = word.lower().rstrip("s")
    return w.split()[0].split("-")[0] in KWARG_WORDS


def _confidence(tokens: list[Token], pattern: str) -> float:
    coded = sum(t.code for t in tokens)
    if coded == len(tokens):
        return 0.9
    if coded:
        return 0.75
    return 0.5 if pattern == "arrow" else 0.6


def _snippet(block: Block, start: int, end: int, limit: int) -> str:
    """The match's sentence with code tokens restored, at most ``limit`` chars."""
    text = block.text
    dot = text.rfind(". ", 0, start)
    s = dot + 2 if dot >= 0 else 0
    m = _SENTENCE_END.search(text, end)
    e = m.end() if m else len(text)
    out = _PLACEHOLDER.sub(lambda p: f"`{block.tokens[int(p.group(1))].raw}`", text[s:e]).strip()
    return out if len(out) <= limit else out[: limit - 3] + "..."


def _qualify(owner: Token | None, name: str) -> str:
    if owner and owner.name and "." not in name:
        return f"{owner.name}.{name}"
    return name


def _finding(block: Block, m: re.Match[str], pattern: str, kind: str, limit: int) -> Finding | None:
    """Validate one regex match into a Finding, or None when a name is not an API name."""
    groups = m.groupdict()
    src = _token(block, groups.get("src"))
    owner = _token(block, groups.get("owner"))
    tgt = _token(block, groups.get("tgt"))
    tgt_kwarg_word = _is_kwarg_word(groups.get("k4")) or _is_kwarg_word(groups.get("k5"))
    if tgt is None and kind in ("deprecated", "removed"):
        tgt, tgt_kwarg_word = _replacement(block, m.end())
    kwarg_ctx = (any(_is_kwarg_word(groups.get(k)) for k in ("k1", "k2")) or tgt_kwarg_word
                 or bool(src and src.kwarg) or bool(tgt and tgt.kwarg))
    for tok in (src, tgt):
        if tok is not None and (not tok.name or not (tok.api_like or kwarg_ctx)):
            return None
    if src is None or (owner is not None and not (owner.name and owner.api_like)):
        return None
    if kwarg_ctx and (src.name and "." in src.name or tgt is not None and "." in (tgt.name or "")):
        return None  # a keyword argument is a plain identifier
    source = src.name if kwarg_ctx else _qualify(owner, src.name or "")
    target = None if tgt is None else (tgt.name if kwarg_ctx else _qualify(owner, tgt.name or ""))
    if kind == "renamed" and target and "." not in target and "." in source:
        target = f"{source.rpartition('.')[0]}.{target}"  # "renamed `A.b` to `c`" means A.c
    if source == target:
        return None
    toks = [t for t in (src, tgt) if t is not None]
    return Finding(
        kind="kwarg-renamed" if kwarg_ctx and target else kind,
        source=source or "", target=target, line=block.line_at(m.start()),
        text=_snippet(block, m.start(), m.end(), limit), confidence=_confidence(toks, pattern),
        pattern=pattern, function=owner.name if kwarg_ctx and owner else None, headings=list(block.headings),
    )


def _context_kind(headings: tuple[str, ...]) -> str | None:
    """"deprecated"/"removed"/"renamed" when the nearest heading names one of those changes."""
    for title in reversed(headings):
        low = title.lower()
        for stem, kind in _CONTEXT_WORDS:
            if stem in low:
                return kind
    return None


def _context_finding(block: Block, limit: int) -> Finding | None:
    """A bullet under e.g. "### Removed" whose first code token is an API name."""
    kind = _context_kind(block.headings)
    first = _PLACEHOLDER.search(block.text)
    if not kind or not first:
        return None
    src = block.tokens[int(first.group(1))]
    if not src.name or src.kwarg:
        return None
    tgt, _ = _replacement(block, first.end())
    if kind == "renamed" and tgt is None:
        return None
    return Finding(
        kind="renamed" if kind == "renamed" else kind, source=src.name, target=tgt.name if tgt else None,
        line=block.line_at(first.start()), text=_snippet(block, first.start(), first.end(), limit),
        confidence=0.6, pattern=f"heading:{kind}", headings=list(block.headings),
    )


def _block_findings(block: Block, limit: int) -> list[Finding]:
    found: list[Finding] = []
    claimed: list[tuple[int, int]] = []
    text = block.text
    for name, kind, rx in _PATTERNS:
        for m in rx.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in claimed) and kind in ("deprecated", "removed"):
                continue  # "X was replaced by Y" already explains this span
            f = _finding(block, m, name, kind, limit)
            if f is not None:
                found.append(f)
                claimed.append(m.span())
    if not found:
        ctx = _context_finding(block, limit)
        if ctx is not None:
            found.append(ctx)
    return found


def parse_notes(text: str, *, section: str | None = None, include_code: bool = False,
                snippet_chars: int = 200) -> list[Finding]:
    """Every API change the notes describe, in document order.

    ``section`` is a regex searched (case-insensitively) in each block's heading path;
    blocks whose path does not match are ignored (e.g. ``"^2\\.0"`` for one release).
    """
    try:
        sect = re.compile(section, re.IGNORECASE) if section else None
    except re.error as e:
        raise ValueError(f"--section {section!r} is not a valid regex: {e}") from e
    out: list[Finding] = []
    for block in split_blocks(text, include_code):
        if sect and not any(sect.search(h) for h in block.headings):
            continue
        out.extend(_block_findings(block, snippet_chars))
    return out


def is_identifier(name: str) -> bool:
    """True for a dotted Python identifier such as ``pkg.mod.func``."""
    return bool(_IDENT.fullmatch(name))
