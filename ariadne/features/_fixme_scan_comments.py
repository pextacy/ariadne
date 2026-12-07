"""Comment extraction for the ``fixmes`` feature: Python via :mod:`tokenize`, other text files by syntax.

Private helper of :mod:`ariadne.features.fixme_scan`. Yields ``(line, col, text)`` per comment line
(a block comment spanning several lines yields one entry per line), so string literals are never
mistaken for comments.
"""
from __future__ import annotations

import io
import tokenize
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterator

from ariadne.features.complexity import split_lines


@dataclass(frozen=True)
class Syntax:
    name: str
    line: tuple[str, ...] = ()                 # line-comment markers
    block: tuple[str, str] | None = None       # block comment delimiters
    quotes: tuple[str, ...] = ("'", '"')       # single-line string quotes to skip
    multiline_quotes: tuple[str, ...] = ()     # quotes whose strings may span lines (JS template strings)


HASH = Syntax("hash", line=("#",))
C_LIKE = Syntax("c", line=("//",), block=("/*", "*/"))
JS = Syntax("js", line=("//",), block=("/*", "*/"), multiline_quotes=("`",))
CSS = Syntax("css", block=("/*", "*/"))
SQL = Syntax("sql", line=("--",), block=("/*", "*/"))
LUA = Syntax("lua", line=("--",))
MARKUP = Syntax("markup", block=("<!--", "-->"), quotes=())
PHP = Syntax("php", line=("//", "#"), block=("/*", "*/"))
PYTHON = Syntax("python", line=("#",))
RST = Syntax("rst", quotes=())

_BY_SUFFIX: dict[str, Syntax] = {
    **dict.fromkeys((".py", ".pyi", ".pyw"), PYTHON),
    **dict.fromkeys((".sh", ".bash", ".zsh", ".fish", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".conf", ".rb",
                     ".pl", ".pm", ".r", ".tf", ".ps1", ".mk", ".cmake", ".pyx", ".pxd", ".nix", ".dockerfile",
                     ".properties", ".editorconfig", ".gitignore", ".dockerignore"), HASH),
    **dict.fromkeys((".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".cs", ".java", ".go", ".rs", ".swift",
                     ".kt", ".kts", ".scala", ".dart", ".proto", ".scss", ".less", ".groovy", ".gradle", ".m",
                     ".mm", ".zig", ".v", ".sv"), C_LIKE),
    **dict.fromkeys((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".vue", ".svelte"), JS),
    ".css": CSS,
    ".sql": SQL,
    **dict.fromkeys((".lua", ".hs", ".elm"), LUA),
    **dict.fromkeys((".html", ".htm", ".xml", ".md", ".markdown", ".svg", ".xhtml"), MARKUP),
    ".php": PHP,
    ".rst": RST,
}
_BY_NAME: dict[str, Syntax] = {
    **dict.fromkeys(("Makefile", "makefile", "GNUmakefile", "Dockerfile", "Containerfile", "CMakeLists.txt",
                     "Pipfile", "Gemfile", "Rakefile", "Vagrantfile", "Procfile", ".gitignore", ".dockerignore",
                     ".editorconfig", ".gitattributes", "tox.ini", "setup.cfg", ".pylintrc", ".flake8",
                     "requirements.txt", "constraints.txt"), HASH),
}


def syntax_for(rel: str) -> Syntax | None:
    p = PurePosixPath(rel)
    if p.name in _BY_NAME:
        return _BY_NAME[p.name]
    if p.name.startswith(("requirements", "constraints")) and p.suffix in (".txt", ".in"):
        return HASH
    if p.name.startswith("Dockerfile"):
        return HASH
    return _BY_SUFFIX.get(p.suffix.lower())


def python_comments(text: str) -> Iterator[tuple[int, int, str]]:
    """``#`` comments of a Python source via tokenize; falls back to the generic scanner on errors."""
    out: list[tuple[int, int, str]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO("\n".join(split_lines(text)) + "\n").readline):
            if tok.type == tokenize.COMMENT:
                out.append((tok.start[0], tok.start[1] + 1, tok.string[1:]))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = list(generic_comments(text, PYTHON))
    yield from out


def generic_comments(text: str, syn: Syntax) -> Iterator[tuple[int, int, str]]:
    """Comments by a small state machine that skips quoted strings; good enough for TODO hunting."""
    if syn is RST:
        for no, raw in enumerate(split_lines(text), 1):
            s = raw.lstrip()
            col = len(raw) - len(s) + 1
            if s.lower().startswith(".. todo::"):
                yield no, col, "TODO: " + s[9:].strip()
            elif s.startswith(".. ") and "::" not in s and not s[3:].startswith(("_", "|", "[")):
                yield no, col, s[3:]
        return
    in_block = False
    in_mquote: str | None = None
    for no, raw in enumerate(split_lines(text), 1):
        i, n = 0, len(raw)
        quote: str | None = None
        while i < n:
            if in_block:
                assert syn.block is not None
                end = raw.find(syn.block[1], i)
                chunk = raw[i:] if end < 0 else raw[i:end]
                if chunk.strip():
                    yield no, i + 1, chunk
                if end < 0:
                    i = n
                    break
                in_block = False
                i = end + len(syn.block[1])
                continue
            if in_mquote:
                end = raw.find(in_mquote, i)
                if end < 0:
                    i = n
                    break
                in_mquote = None
                i = end + 1
                continue
            ch = raw[i]
            if quote:
                if ch == "\\":
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if syn.block and raw.startswith(syn.block[0], i):
                in_block = True
                i += len(syn.block[0])
                continue
            hit = next((m for m in syn.line if raw.startswith(m, i)), None)
            if hit:
                yield no, i + 1, raw[i + len(hit):]
                break
            if ch in syn.multiline_quotes:
                in_mquote = ch
            elif ch in syn.quotes:
                quote = ch
            i += 1


def comments(text: str, syn: Syntax) -> Iterator[tuple[int, int, str]]:
    return python_comments(text) if syn is PYTHON else generic_comments(text, syn)
