"""Split a repository into symbol-level chunks.

Python files are parsed with tree-sitter and cut into one chunk per top-level
function, one per method (qualified ``Class.method``), class chunks holding the
class header, docstring and class-level statements, and ``<module>`` chunks for
runs of module-level statements (imports included). Configuration files
(pyproject/setup.cfg/tox.ini/JSON/YAML/requirements/setup.py ...) become
``kind="config"`` chunks, one per section where the format has sections.

Every chunk keeps exact 1-based line numbers into the original file, so a chunk's
``text`` always equals ``lines[start_line-1:end_line]`` of the file (except for a
single line longer than ``index.max_chunk_chars``, which is cut into pieces that
all carry that line number). Oversize chunks are split at line boundaries. Files
that tree-sitter cannot parse cleanly fall back to fixed line windows. Output
order is deterministic: files in sorted path order, chunks by line within a file.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import tree_sitter
import tree_sitter_python

from ariadne.core.types import Chunk

MAX_FILE_BYTES = 1_000_000
DEFAULT_MAX_CHUNK_CHARS = 4000
DEFAULT_WINDOW_LINES = 60
DEFAULT_EXCLUDE_DIRS = (".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist", ".tox")
# Tool caches are never source; they hold JSON/INI files that would pollute the config index.
ALWAYS_EXCLUDED_DIRS = frozenset({
    ".hg", ".svn", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".eggs", ".nox",
    ".ipynb_checkpoints", "site-packages",
})
MODULE_SYMBOL = "<module>"
CONFIG_PREAMBLE_SYMBOL = "<config>"

_CONFIG_EXACT: dict[str, str] = {
    "setup.py": "python",
    "setup.cfg": "ini",
    "tox.ini": "ini",
    "pytest.ini": "ini",
    "mypy.ini": "ini",
    ".flake8": "ini",
    ".coveragerc": "ini",
    "pipfile": "toml",
}
_CONFIG_SUFFIX: dict[str, str] = {
    ".toml": "toml",
    ".cfg": "ini",
    ".ini": "ini",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
}
# Machine-generated lock files: large, noisy, and never the place a migration edits.
_SKIPPED_FILES = frozenset({"package-lock.json", "npm-shrinkwrap.json", "composer.lock"})
_REQUIREMENTS_RE = re.compile(r"^(requirements|constraints)[\w.-]*\.(txt|in)$", re.IGNORECASE)
# INI sections sit at column 0 (indented lines are value continuations).
_INI_SECTION_RE = re.compile(r"^\[\s*([^\]]+?)\s*\]\s*(?:[#;].*)?$")
# TOML table headers: a dotted key path of bare or quoted keys, so array lines like ["a", "b"] never match.
_TOML_KEY = r"""(?:[A-Za-z0-9_-]+|"[^"\n]*"|'[^'\n]*')"""
_TOML_SECTION_RE = re.compile(
    rf"^\s*\[\[?\s*({_TOML_KEY}(?:\s*\.\s*{_TOML_KEY})*)\s*\]\]?\s*(?:#.*)?$"
)
_YAML_TOP_KEY_RE = re.compile(r"""^(?:"([^"]+)"|'([^']+)'|([^\s#:'"-][^:#]*?))\s*:(?:\s|$)""")

_DEF_TYPES = frozenset({"function_definition", "class_definition"})


@dataclass(frozen=True)
class _Settings:
    max_chunk_chars: int
    window_lines: int
    exclude_dirs: frozenset[str]  # directory names, or repo-relative posix paths like "tests/fixtures"


def _settings(cfg: dict[str, Any]) -> _Settings:
    index_cfg = cfg.get("index", {}) or {}
    max_chars = int(index_cfg.get("max_chunk_chars", DEFAULT_MAX_CHUNK_CHARS))
    window = int(index_cfg.get("fallback_window_lines", DEFAULT_WINDOW_LINES))
    if max_chars < 200:
        raise ValueError(f"index.max_chunk_chars must be >= 200, got {max_chars}")
    if window < 1:
        raise ValueError(f"index.fallback_window_lines must be >= 1, got {window}")
    excluded = frozenset(
        str(d).strip("/") for d in index_cfg.get("exclude_dirs", DEFAULT_EXCLUDE_DIRS)
    ) | ALWAYS_EXCLUDED_DIRS
    return _Settings(max_chunk_chars=max_chars, window_lines=window, exclude_dirs=excluded)


_PARSER: tree_sitter.Parser | None = None


def _parser() -> tree_sitter.Parser:
    global _PARSER
    if _PARSER is None:
        _PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_python.language()))
    return _PARSER


def chunk_repo(repo: Path, cfg: dict[str, Any]) -> list[Chunk]:
    """Chunk every Python and config file under ``repo``, honouring ``index.exclude_dirs``."""
    repo = Path(repo).resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"repository path is not a directory: {repo}")
    settings = _settings(cfg)
    chunks: list[Chunk] = []
    for path in sorted(_iter_files(repo, settings), key=lambda p: p.relative_to(repo).as_posix()):
        chunks.extend(_chunk_file(path, repo, settings))
    return chunks


def chunk_file(path: Path, repo: Path, cfg: dict[str, Any]) -> list[Chunk]:
    """Chunk one file. Returns [] for unsupported, binary or oversized (>1 MB) files."""
    repo = Path(repo).resolve()
    path = Path(path)
    if not path.is_absolute():
        path = repo / path
    path = path.resolve()
    if not path.is_relative_to(repo):
        raise ValueError(f"{path} is not inside repository {repo}")
    return _chunk_file(path, repo, _settings(cfg))


def _iter_files(repo: Path, settings: _Settings) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(repo):
        current = Path(dirpath)
        rel_dir = current.relative_to(repo).as_posix()
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in settings.exclude_dirs
            and (d if rel_dir == "." else f"{rel_dir}/{d}") not in settings.exclude_dirs
            and not d.endswith(".egg-info")
            and not (current / d).is_symlink()
        )
        for name in sorted(filenames):
            path = current / name
            if path.is_symlink() or _file_kind(path) is None:
                continue
            yield path


def _file_kind(path: Path) -> tuple[str, str] | None:
    """Return (kind, language) for supported files: ("python"|"config", language)."""
    name = path.name.lower()
    if name in _SKIPPED_FILES:
        return None
    if name in _CONFIG_EXACT:
        return "config", _CONFIG_EXACT[name]
    if _REQUIREMENTS_RE.match(name) or (path.parent.name.lower() == "requirements" and name.endswith(".txt")):
        return "config", "text"
    if name.endswith(".py"):
        return "python", "python"
    suffix = path.suffix.lower()
    if suffix in _CONFIG_SUFFIX:
        return "config", _CONFIG_SUFFIX[suffix]
    return None


def _read_text(path: Path) -> str | None:
    """Read a text file, or None if it is too large, binary or unreadable."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:8192]:
        return None
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    # Universal newlines, as ast, tokenize and the planner read files: line N is the same line everywhere.
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _chunk_file(path: Path, repo: Path, settings: _Settings) -> list[Chunk]:
    kind = _file_kind(path)
    if kind is None:
        return []
    text = _read_text(path)
    if text is None:
        return []
    rel = path.relative_to(repo).as_posix()
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # trailing newline does not start a new line
    if not lines:
        return []
    file_kind, language = kind
    if file_kind == "python":
        raw = _python_chunks(rel, text, lines, settings.window_lines)
    else:
        raw = _config_chunks(rel, language, lines)
        if language == "python":  # setup.py: keep its imports like any other Python file
            tree = _parser().parse(text.encode("utf-8")).root_node
            imports = tuple(_regex_imports(lines) if tree.has_error else _ts_imports(tree))
            raw = [_Span(s.path, s.language, s.kind, s.symbol, s.start, s.end, imports) for s in raw]
    return _finalise(raw, lines, settings)


@dataclass
class _Span:
    path: str
    language: str
    kind: str
    symbol: str
    start: int  # 1-based inclusive
    end: int    # 1-based inclusive
    imports: tuple[str, ...] = ()


def _finalise(spans: list[_Span], lines: list[str], settings: _Settings) -> list[Chunk]:
    """Turn spans into Chunks: drop blank spans, split oversize ones, sort, make ids unique."""
    chunks: list[Chunk] = []
    for span in sorted(spans, key=lambda s: (s.start, s.end, s.symbol)):
        if all(not lines[i].strip() for i in range(span.start - 1, span.end)):
            continue
        for start, end, text in _split_lines(lines, span.start, span.end, settings.max_chunk_chars):
            chunks.append(Chunk(
                id=f"{span.path}::{span.symbol}::{start}",
                path=span.path,
                language=span.language,
                kind=span.kind,
                symbol=span.symbol,
                start_line=start,
                end_line=end,
                text=text,
                imports=list(span.imports),
            ))
    seen: dict[str, int] = {}
    for chunk in chunks:
        n = seen.get(chunk.id, 0)
        seen[chunk.id] = n + 1
        if n:  # only possible for pieces of one overlong line
            chunk.id = f"{chunk.id}~{n}"
    return chunks


def _split_lines(lines: list[str], start: int, end: int, max_chars: int) -> Iterator[tuple[int, int, str]]:
    """Yield (start, end, text) pieces of lines[start..end] each at most max_chars long."""
    piece: list[str] = []
    piece_start = start
    size = 0
    for lineno in range(start, end + 1):
        line = lines[lineno - 1]
        added = len(line) + (1 if piece else 0)
        if piece and size + added > max_chars:
            yield piece_start, lineno - 1, "\n".join(piece)
            piece, size = [], 0
            added = len(line)
        if not piece:
            piece_start = lineno
        if len(line) > max_chars:
            for offset in range(0, len(line), max_chars):
                yield lineno, lineno, line[offset:offset + max_chars]
            continue
        piece.append(line)
        size += added
    if piece:
        yield piece_start, end, "\n".join(piece)


def _window_spans(path: str, n_lines: int, window: int, imports: tuple[str, ...]) -> list[_Span]:
    """Fixed line windows for Python files that tree-sitter cannot parse cleanly."""
    return [
        _Span(path, "python", "module", MODULE_SYMBOL, s, min(s + window - 1, n_lines), imports)
        for s in range(1, n_lines + 1, window)
    ]


def _python_chunks(rel: str, text: str, lines: list[str], window_lines: int) -> list[_Span]:
    tree = _parser().parse(text.encode("utf-8"))
    root = tree.root_node
    if root.has_error:
        imports = tuple(_regex_imports(lines))
        return _window_spans(rel, len(lines), window_lines, imports)
    imports = tuple(_ts_imports(root))
    spans: list[_Span] = []
    _walk_container(root.children, rel, "", imports, spans, None)
    return spans


def _end_line(node: tree_sitter.Node) -> int:
    """1-based inclusive last line of a node."""
    row, col = node.end_point
    if col == 0 and row > node.start_point[0]:
        row -= 1
    return row + 1


def _definition(node: tree_sitter.Node) -> tree_sitter.Node | None:
    """The function/class definition a statement holds (unwrapping decorators), else None."""
    if node.type in _DEF_TYPES:
        return node
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        if inner is not None and inner.type in _DEF_TYPES:
            return inner
    return None


def _walk_container(children: list[tree_sitter.Node], rel: str, prefix: str, imports: tuple[str, ...],
                    spans: list[_Span], class_header: tuple[int, str] | None) -> None:
    """Emit spans for the statements of a module (prefix "") or a class body (prefix "Cls.").

    Definitions get their own spans (leading comments attached). Consecutive other
    statements form runs: ``<module>`` chunks at module level, class chunks inside a
    class. ``class_header`` = (start_line, symbol) makes the first run of a class body
    extend back to the class header so header and docstring stay together.
    """
    in_class = class_header is not None
    named = [c for c in children if c.is_named]
    # Attach comments that sit directly above a definition to that definition.
    def_start: dict[int, int] = {}
    attached: set[int] = set()
    for i, node in enumerate(named):
        if _definition(node) is None:
            continue
        start = node.start_point[0] + 1
        j = i - 1
        while j >= 0 and named[j].type == "comment" and _end_line(named[j]) == start - 1:
            start = named[j].start_point[0] + 1
            attached.add(j)
            j -= 1
        def_start[i] = start

    run: list[tree_sitter.Node] = []
    header_pending = class_header

    def flush(next_start: int | None) -> None:
        nonlocal header_pending
        if header_pending is not None:
            h_start, h_symbol = header_pending
            if run:
                end = _end_line(run[-1])
            else:  # no statements before the first member: header runs up to it
                end = next_start - 1 if next_start else h_start
            spans.append(_Span(rel, "python", "class", h_symbol, h_start, max(end, h_start), imports))
            header_pending = None
        elif run:
            kind, symbol = ("class", prefix[:-1]) if in_class else ("module", MODULE_SYMBOL)
            spans.append(_Span(rel, "python", kind, symbol, run[0].start_point[0] + 1, _end_line(run[-1]), imports))
        run.clear()

    for i, node in enumerate(named):
        definition = _definition(node)
        if definition is None:
            if i not in attached:
                run.append(node)
            continue
        start = def_start[i]
        flush(start)
        name_node = definition.child_by_field_name("name")
        name = name_node.text.decode("utf-8", "replace") if name_node is not None and name_node.text else "<anonymous>"
        symbol = f"{prefix}{name}"
        if definition.type == "function_definition":
            spans.append(_Span(rel, "python", "method" if in_class else "function", symbol, start, _end_line(node), imports))
            continue
        _walk_container(_class_members(definition), rel, f"{symbol}.", imports, spans, (start, symbol))
    flush(None)


def _class_members(class_node: tree_sitter.Node) -> list[tree_sitter.Node]:
    """Statements of a class body, plus comments tree-sitter hangs on the class node itself.

    A comment between ``class X:`` and the first body statement is a child of the
    class_definition rather than of its block; include it so it can attach to the
    member that follows it.
    """
    body = class_node.child_by_field_name("body")
    if body is None:
        return []
    colon_end = max((c.end_byte for c in class_node.children if c.type == ":"), default=class_node.start_byte)
    header_row = class_node.start_point[0]
    leading = [
        c for c in class_node.children
        if c.type == "comment" and c.start_byte > colon_end and c.start_point[0] > header_row
        and c.end_byte <= body.start_byte
    ]
    return leading + list(body.children)


def _ts_imports(root: tree_sitter.Node) -> list[str]:
    """Module names imported anywhere in the file, in source order, de-duplicated."""
    found: list[str] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "import_statement":
            for child in node.children_by_field_name("name"):
                target = child.child_by_field_name("name") if child.type == "aliased_import" else child
                if target is not None and target.text:
                    found.append(target.text.decode("utf-8", "replace"))
        elif node.type == "import_from_statement":
            module = node.child_by_field_name("module_name")
            if module is not None and module.text:
                found.append(module.text.decode("utf-8", "replace"))
        elif node.type == "future_import_statement":
            found.append("__future__")
        else:
            stack.extend(reversed(node.children))
    return list(dict.fromkeys(found))


_IMPORT_RE = re.compile(r"^\s*import\s+(.+)$")
_FROM_RE = re.compile(r"^\s*from\s+(\.*[\w.]*)\s+import\b")


def _regex_imports(lines: list[str]) -> list[str]:
    """Best-effort import scan for files tree-sitter cannot parse."""
    found: list[str] = []
    for line in lines:
        m = _FROM_RE.match(line)
        if m:
            found.append(m.group(1))
            continue
        m = _IMPORT_RE.match(line)
        if m:
            for part in m.group(1).split("#", 1)[0].split(","):
                name = part.strip().strip("()").split(" as ")[0].strip()
                if re.fullmatch(r"[\w.]+", name):
                    found.append(name)
    return list(dict.fromkeys(found))


def _config_chunks(rel: str, language: str, lines: list[str]) -> list[_Span]:
    """Section chunks for TOML/INI (``[section]``) and YAML (top-level keys); whole file otherwise."""
    if language in ("toml", "ini"):
        section_re = _TOML_SECTION_RE if language == "toml" else _INI_SECTION_RE
        heads = [(i + 1, m.group(1)) for i, line in enumerate(lines) if (m := section_re.match(line))]
    elif language == "yaml":
        heads = []
        for i, line in enumerate(lines):
            m = _YAML_TOP_KEY_RE.match(line)
            if m:
                heads.append((i + 1, next(g for g in m.groups() if g is not None).strip()))
    else:
        heads = []
    if not heads:
        return [_Span(rel, language, "config", CONFIG_PREAMBLE_SYMBOL, 1, len(lines))]
    spans: list[_Span] = []
    if heads[0][0] > 1:
        spans.append(_Span(rel, language, "config", CONFIG_PREAMBLE_SYMBOL, 1, heads[0][0] - 1))
    for idx, (start, name) in enumerate(heads):
        end = heads[idx + 1][0] - 1 if idx + 1 < len(heads) else len(lines)
        spans.append(_Span(rel, language, "config", name, start, end))
    return spans
