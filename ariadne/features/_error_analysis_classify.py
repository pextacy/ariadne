"""Per-location classification for ``ariadne errors``: why a site was a false positive or missed.

``Classifier.classify(path, start, end)`` looks at the source lines (tokenized, so names in
code are told apart from strings and comments) plus the file's import bindings, and returns
one primary category with every tag that applies:

    import-only     the lines are an import statement
    dynamic-access  getattr / importlib / __import__ / mock.patch("...") style indirection
    string-mention  the API is named only inside strings, docstrings or comments
    aliased-call    code reaches the API through an alias or a from-imported bare name
    test-file       the file is a test module (tests/, test_*.py, *_test.py, conftest.py)
    other           none of the above (non-Python files, instance-method look-alikes, ...)

Precedence is the order above, with ``test-file`` only primary when nothing more specific fits.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

from ariadne.plan.planner import is_test_path

CATEGORIES = ("import-only", "dynamic-access", "string-mention", "aliased-call", "test-file", "other")
DYNAMIC_NAMES = frozenset({"getattr", "setattr", "hasattr", "delattr", "__import__", "import_module",
                           "eval", "exec", "patch", "globals", "locals", "vars"})


@dataclass
class _File:
    lines: list[str]
    python: bool
    bind: dict[str, str] = field(default_factory=dict)  # local name -> dotted source name
    names: dict[int, list[str]] = field(default_factory=dict)  # line -> NAME tokens in code
    prose: dict[int, list[str]] = field(default_factory=dict)  # line -> string/comment text on it
    tokenized: bool = False


@dataclass
class Verdict:
    category: str
    tags: list[str]
    reason: str
    refs: list[str]  # "local -> dotted" references found in code


class Classifier:
    """Classifies line ranges of one repo against a spec's ``source_api``."""

    def __init__(self, repo: Path | None, source_api: list[str]):
        self.repo = repo
        self.entries = sorted({e.strip() for e in source_api if e and e.strip()})
        self.roots = sorted({e.split(".")[0] for e in self.entries})
        self._files: dict[str, _File | None] = {}

    def _file(self, path: str) -> _File | None:
        if path in self._files:
            return self._files[path]
        info: _File | None = None
        if self.repo is not None:
            # path comes from run/truth JSON: "../../etc/passwd" or an absolute path must not be read
            root = self.repo.resolve()
            target = (root / path).resolve()
            try:
                text = target.read_text(encoding="utf-8", errors="replace") if root in target.parents else None
            except (OSError, ValueError):
                text = None
            if text is not None:
                info = _File(text.splitlines(), path.endswith(".py"))
                if info.python:
                    info.bind = self._bindings(text)
                    _index_tokens(info, text)
        self._files[path] = info
        return info

    def _bindings(self, text: str) -> dict[str, str]:
        from ariadne.eval.groundtruth import _bindings

        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError):
            return {}
        return _bindings(tree, self.entries)[0] if self.entries else {}

    def lines(self, path: str) -> list[str] | None:
        info = self._file(path)
        return None if info is None else info.lines

    def classify(self, path: str, start: int, end: int) -> Verdict:
        tags = ["test-file"] if is_test_path(path) else []
        info = self._file(path)
        if info is None:
            return _verdict(tags, "other", "file not readable (repo unavailable or file moved)", [])
        if not info.python:
            return _verdict(tags, "other", "non-Python file (config, docs or a dependency pin)", [])
        text = "\n".join(info.lines[max(start, 1) - 1:max(end, start)])
        if info.tokenized:
            span = range(start, max(end, start) + 1)
            code_names = [n for ln in span for n in info.names.get(ln, [])]
            prose = "\n".join(p for ln in span for p in info.prose.get(ln, []))
        else:
            code_names, prose = _split_tokens(text)
        refs = [f"{n} -> {info.bind[n]}" for n in dict.fromkeys(code_names) if n in info.bind]
        mentioned = any(re.search(rf"(?<![\w.]){re.escape(n)}\b", prose) for n in (*self.roots, *info.bind))
        stripped = text.lstrip()
        if stripped.startswith(("import ", "from ")) and (refs or any(r in text for r in self.roots)):
            tags.append("import-only")
        if DYNAMIC_NAMES & set(code_names) and (mentioned or refs):
            tags.append("dynamic-access")
        if mentioned and not refs:
            tags.append("string-mention")
        aliased = [n for n in dict.fromkeys(code_names) if n in info.bind and n != info.bind[n].split(".")[0]]
        if aliased:
            tags.append("aliased-call")
        primary = next((c for c in CATEGORIES if c in tags), "other")
        return _verdict(tags, primary, _REASONS[primary], refs)


_REASONS = {
    "import-only": "import statement of the source package",
    "dynamic-access": "reached through dynamic access (getattr / importlib / patch string)",
    "string-mention": "named only in a string, docstring or comment",
    "aliased-call": "used through an alias or a from-imported bare name",
    "test-file": "direct use inside a test module",
    "other": "no import, alias, string or dynamic pattern recognised",
}


def _verdict(tags: list[str], primary: str, reason: str, refs: list[str]) -> Verdict:
    return Verdict(primary, list(dict.fromkeys(tags)), reason, refs)


def _index_tokens(info: _File, text: str) -> None:
    """Fill ``info.names`` / ``info.prose`` per line from one tokenization of the whole file, so a
    line inside a multi-line docstring is seen as prose, not code."""
    prev = ""
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.NAME and prev != ".":  # attribute names are not bindings
                info.names.setdefault(tok.start[0], []).append(tok.string)
            elif tok.type in _PROSE_TOKENS:
                for ln in range(tok.start[0], tok.end[0] + 1):
                    info.prose.setdefault(ln, []).append(tok.string)
            if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT):
                prev = tok.string
    except (tokenize.TokenError, IndentationError, SyntaxError):
        info.names.clear()
        info.prose.clear()
        return
    info.tokenized = True


_PROSE_TOKENS = frozenset({tokenize.STRING, tokenize.COMMENT, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)})


def _split_tokens(text: str) -> tuple[list[str], str]:
    """(names in code, string+comment text) of a fragment, by regex: the fallback for files
    that do not tokenize as a whole."""
    code, _, comment = text.partition("#")
    strings = re.findall(r"(['\"])(.*?)\1", code)
    names = re.findall(r"(?<![\w.])[A-Za-z_]\w*", re.sub(r"(['\"]).*?\1", "", code))
    return names, "\n".join([s for _, s in strings] + [comment])
