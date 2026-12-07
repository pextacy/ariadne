"""LOC report: lines of code per language, directory and file, split into code/comment/blank/docstring.

Usage::

    ariadne loc --repo workspace/targets/simple-salesforce                 # JSON on stdout
    ariadne loc --repo REPO --format text --top 15                         # aligned tables
    ariadne loc --repo REPO --format md --depth 2 --out /tmp/loc.md        # markdown report
    ariadne loc --repo REPO --lang python --no-tests                       # only non-test Python

Files are found by walking ``--repo`` (skipping VCS/venv/cache/build directories, ``*.egg-info``
and the config's ``index.exclude_dirs``). The language comes from the file extension or, for files
without one, from a ``#!`` shebang (python, sh/bash/zsh, node, ruby, perl).

Every line is classified as exactly one of:

* **blank**      only whitespace;
* **comment**    only a comment (``#``, ``//``, ``--``, ``;`` or inside a ``/* */``/``<!-- -->`` block);
* **docstring**  Python only: a line belonging to a statement that consists solely of string
                 literals (module/class/function docstrings and bare string statements), found with
                 ``tokenize`` so ``#`` inside strings and multi-line strings in code are handled;
* **code**       everything else (a line with code and a trailing comment is code).

Python files that ``tokenize`` rejects fall back to the generic line classifier and are listed
under ``tokenize_errors``. Reported: totals, per-language, per-directory rollup (``--depth`` path
components, 0 = whole repo), the ``--top`` largest files by code lines, and a test vs non-test split
(``test_*.py``, ``*_test.py``, ``conftest.py``, ``*.spec.ts`` / ``*.test.js``, files under
``test``/``tests``/``testing`` directories). The repo is only read; ``--out`` is the sole write.

Config (``features.loc``, optional): ``top``, ``depth``, ``max_file_bytes``, ``exclude_dirs``.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

FEATURE = {
    "name": "loc",
    "summary": "lines of code per language/dir/file: code, comment, blank and Python docstring lines, "
               "top-N files, test vs non-test split (json, md or text)",
    "commands": ["loc"],
}

DEFAULTS: dict[str, Any] = {"top": 10, "depth": 1, "max_file_bytes": 2_000_000, "exclude_dirs": []}
FORMATS: tuple[str, ...] = ("json", "md", "text")
KINDS: tuple[str, ...] = ("code", "comment", "docstring", "blank")
SKIP_DIRS = frozenset({".git", ".hg", ".svn", ".venv", "venv", ".venv-sie", "env", "node_modules", "__pycache__",
                       "build", "dist", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".eggs",
                       ".idea", ".vscode", "htmlcov", ".index"})

# language -> (line comment prefixes, block comment (open, close) pairs)
SYNTAX: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] = {
    "Python": (("#",), ()),
    "Shell": (("#",), ()),
    "Ruby": (("#",), (("=begin", "=end"),)),
    "Perl": (("#",), ()),
    "YAML": (("#",), ()),
    "TOML": (("#",), ()),
    "INI": (("#", ";"), ()),
    "Makefile": (("#",), ()),
    "Dockerfile": (("#",), ()),
    "JavaScript": (("//",), (("/*", "*/"),)),
    "TypeScript": (("//",), (("/*", "*/"),)),
    "C": (("//",), (("/*", "*/"),)),
    "C++": (("//",), (("/*", "*/"),)),
    "Java": (("//",), (("/*", "*/"),)),
    "Go": (("//",), (("/*", "*/"),)),
    "Rust": (("//",), (("/*", "*/"),)),
    "CSS": ((), (("/*", "*/"),)),
    "SQL": (("--",), (("/*", "*/"),)),
    "HTML": ((), (("<!--", "-->"),)),
    "XML": ((), (("<!--", "-->"),)),
    "Markdown": ((), (("<!--", "-->"),)),
    "reStructuredText": ((), ()),
    "JSON": ((), ()),
    "Text": ((), ()),
    "Jupyter": ((), ()),
}
EXTENSIONS: dict[str, str] = {
    ".py": "Python", ".pyi": "Python", ".pyw": "Python", ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell",
    ".rb": "Ruby", ".pl": "Perl", ".pm": "Perl", ".yml": "YAML", ".yaml": "YAML", ".toml": "TOML",
    ".ini": "INI", ".cfg": "INI", ".js": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
    ".jsx": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript", ".c": "C", ".h": "C", ".cc": "C++",
    ".cpp": "C++", ".hpp": "C++", ".java": "Java", ".go": "Go", ".rs": "Rust", ".css": "CSS", ".scss": "CSS",
    ".sql": "SQL", ".html": "HTML", ".htm": "HTML", ".xml": "XML", ".md": "Markdown", ".rst": "reStructuredText",
    ".json": "JSON", ".txt": "Text", ".ipynb": "Jupyter",
}
FILENAMES: dict[str, str] = {"Makefile": "Makefile", "makefile": "Makefile", "Dockerfile": "Dockerfile",
                             "setup.cfg": "INI", "tox.ini": "INI", ".pylintrc": "INI", ".flake8": "INI"}
SHEBANGS: tuple[tuple[str, str], ...] = (("python", "Python"), ("bash", "Shell"), ("zsh", "Shell"),
                                         ("/sh", "Shell"), (" sh", "Shell"), ("node", "JavaScript"),
                                         ("ruby", "Ruby"), ("perl", "Perl"))
_TEST_DIRS = frozenset({"test", "tests", "testing"})
_TEST_FILE_RE = re.compile(r"^(test_.*\.py|.*_test\.py|conftest\.py|.*\.(test|spec)\.[jt]sx?)$")


@dataclass
class FileCount:
    path: str
    language: str
    code: int = 0
    comment: int = 0
    docstring: int = 0
    blank: int = 0
    test: bool = False

    @property
    def lines(self) -> int:
        return self.code + self.comment + self.docstring + self.blank

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "language": self.language, "lines": self.lines, "code": self.code,
                "comment": self.comment, "docstring": self.docstring, "blank": self.blank, "test": self.test}


def detect_language(path: Path, head: bytes = b"") -> str | None:
    """Language for ``path`` by name, extension, then shebang in ``head``; None when unknown."""
    if path.name in FILENAMES:
        return FILENAMES[path.name]
    ext = path.suffix.lower()
    if ext in EXTENSIONS:
        return EXTENSIONS[ext]
    if not ext and head.startswith(b"#!"):
        first = head.split(b"\n", 1)[0].decode("utf-8", "replace").lower()
        for needle, lang in SHEBANGS:
            if needle in first:
                return lang
    return None


def is_test_path(rel: str) -> bool:
    p = PurePosixPath(rel)
    return bool(_TEST_FILE_RE.match(p.name)) or any(part.lower() in _TEST_DIRS for part in p.parts[:-1])


def count_generic(text: str, language: str) -> dict[str, int]:
    """Blank/comment/code counts with line and block comment rules of ``language``."""
    line_prefixes, blocks = SYNTAX.get(language, ((), ()))
    out = dict.fromkeys(KINDS, 0)
    in_block: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if in_block is not None:
            if in_block in line:
                rest = line.split(in_block, 1)[1].strip()
                in_block = None
                out["code" if rest and not rest.startswith(line_prefixes or ("\0",)) else "comment"] += 1
            else:
                out["comment" if line else "blank"] += 1
            continue
        if not line:
            out["blank"] += 1
            continue
        if line_prefixes and line.startswith(line_prefixes):
            out["comment"] += 1
            continue
        kind = "code"
        for opener, closer in blocks:
            if line.startswith(opener):
                rest = line[len(opener):]
                if closer in rest:
                    tail = rest.split(closer, 1)[1].strip()
                    kind = "code" if tail else "comment"
                else:
                    in_block, kind = closer, "comment"
                break
        out[kind] += 1
    return out


_SKIP_TOKENS = frozenset({tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                          tokenize.ENDMARKER, tokenize.ENCODING})


def count_python(text: str) -> dict[str, int]:
    """Python line kinds with ``tokenize``; raises ``tokenize.TokenError``/``SyntaxError`` on bad input."""
    lines = io.StringIO(text).readlines()  # the lines tokenize numbers (splitlines also breaks on \f etc.)
    kind: dict[int, str] = {}
    rank = {"code": 3, "docstring": 2, "comment": 1}

    def mark(start: int, end: int, k: str) -> None:
        for n in range(start, end + 1):
            if rank[k] > rank.get(kind.get(n, ""), 0):
                kind[n] = k

    logical: list[tokenize.TokenInfo] = []
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            mark(tok.start[0], tok.end[0], "comment")
            continue
        if tok.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            if logical:
                only_strings = all(t.type == tokenize.STRING for t in logical)
                for t in logical:
                    mark(t.start[0], t.end[0], "docstring" if only_strings else "code")
            logical = []
            continue
        if tok.type in _SKIP_TOKENS:
            continue
        logical.append(tok)
    out = dict.fromkeys(KINDS, 0)
    for n, line in enumerate(lines, 1):
        k = kind.get(n)
        if k is None:
            k = "blank" if not line.strip() else "code"   # e.g. a line continuation inside brackets
        out[k] += 1
    return out


def count_file(path: Path, rel: str, language: str, errors: list[str]) -> FileCount:
    text = path.read_text(encoding="utf-8", errors="replace")
    counts: dict[str, int] | None = None
    if language == "Python":
        try:
            counts = count_python(text)
        except (tokenize.TokenError, SyntaxError, IndentationError):
            errors.append(rel)
    if counts is None:
        counts = count_generic(text, language)
    return FileCount(rel, language, test=is_test_path(rel), **counts)


def iter_files(repo: Path, exclude_dirs: set[str]) -> list[Path]:
    found: list[Path] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in exclude_dirs and not d.endswith(".egg-info")
                         and not os.path.islink(os.path.join(root, d))
                         and not os.path.isfile(os.path.join(root, d, "pyvenv.cfg")))  # any virtualenv
        for name in sorted(files):
            p = Path(root) / name
            if not p.is_symlink():
                found.append(p)
    return found


def _empty(**extra: Any) -> dict[str, Any]:
    return {**extra, "files": 0, "lines": 0, **dict.fromkeys(KINDS, 0)}


def _add(acc: dict[str, Any], f: FileCount) -> None:
    acc["files"] += 1
    acc["lines"] += f.lines
    for k in KINDS:
        acc[k] += getattr(f, k)


def dir_key(rel: str, depth: int) -> str:
    parts = PurePosixPath(rel).parts[:-1]
    if depth <= 0 or not parts:
        return "."
    return "/".join(parts[:depth])


def analyse(repo: Path, *, depth: int = 1, top: int = 10, max_bytes: int = 2_000_000,
            exclude_dirs: set[str] | None = None, languages: set[str] | None = None,
            tests: str = "all") -> dict[str, Any]:
    """Full LOC report for ``repo``; ``tests`` is ``all``, ``only`` or ``none``."""
    from ariadne.guard.policy import redact

    excl = set(SKIP_DIRS) | set(exclude_dirs or ())
    lang_filter = {lang.lower() for lang in languages} if languages else None
    files: list[FileCount] = []
    errors: list[str] = []
    skipped = {"unknown": 0, "too_large": 0, "unreadable": 0}
    for p in iter_files(repo, excl):
        rel = p.relative_to(repo).as_posix()
        try:
            size = p.stat().st_size
            with p.open("rb") as fh:
                head = fh.read(256)
        except OSError:
            skipped["unreadable"] += 1
            continue
        lang = detect_language(p, head)
        if lang is None or b"\0" in head:
            skipped["unknown"] += 1
            continue
        if lang_filter is not None and lang.lower() not in lang_filter:
            continue
        if size > max_bytes:
            skipped["too_large"] += 1
            continue
        if tests != "all" and is_test_path(rel) != (tests == "only"):
            continue
        try:
            files.append(count_file(p, redact(rel), lang, errors))
        except OSError:
            skipped["unreadable"] += 1
    totals = _empty()
    langs: dict[str, dict[str, Any]] = {}
    dirs: dict[str, dict[str, Any]] = {}
    split = {"test": _empty(), "non_test": _empty()}
    for f in files:
        _add(totals, f)
        _add(langs.setdefault(f.language, _empty(language=f.language)), f)
        d = dir_key(f.path, depth)
        _add(dirs.setdefault(d, _empty(dir=d)), f)
        _add(split["test" if f.test else "non_test"], f)
    code_total = totals["code"] or 1
    for row in langs.values():
        row["share"] = round(row["code"] / code_total, 4)
    ranked = sorted(files, key=lambda f: (-f.code, -f.lines, f.path))
    return {
        "repo": redact(str(repo)), "depth": depth, "totals": totals,
        "languages": sorted(langs.values(), key=lambda r: (-r["code"], r["language"])),
        "dirs": sorted(dirs.values(), key=lambda r: r["dir"]),
        "top_files": [f.to_dict() for f in ranked[:max(top, 0)]],
        "tests": {**split, "test_code_ratio": round(split["test"]["code"] / (split["non_test"]["code"] or 1), 4)},
        "skipped": skipped, "tokenize_errors": errors,
    }


_COLS = ("files", "lines", "code", "comment", "docstring", "blank")


def _table_text(title: str, key: str, rows: list[dict[str, Any]], cols: tuple[str, ...] = _COLS) -> list[str]:
    if not rows:
        return []
    width = max(len(key), *(len(str(r[key])) for r in rows))
    head = f"{key:<{width}}  " + "  ".join(f"{c:>9}" for c in cols)
    out = [title, head, "-" * len(head)]
    out += [f"{str(r[key]):<{width}}  " + "  ".join(f"{r[c]:>9}" for c in cols) for r in rows]
    return out + [""]


def render_text(rep: dict[str, Any]) -> str:
    t = rep["totals"]
    out = [f"LOC for {rep['repo']}: {t['files']} files, {t['code']} code, {t['comment']} comment, "
           f"{t['docstring']} docstring, {t['blank']} blank", ""]
    out += _table_text("By language", "language", rep["languages"])
    out += _table_text(f"By directory (depth {rep['depth']})", "dir", rep["dirs"])
    out += _table_text("Largest files", "path", rep["top_files"], _COLS[1:])
    s = rep["tests"]
    out.append(f"Tests: {s['test']['files']} files / {s['test']['code']} code lines; non-test: "
               f"{s['non_test']['files']} files / {s['non_test']['code']} code lines "
               f"(test:code ratio {s['test_code_ratio']})")
    if rep["tokenize_errors"]:
        out.append(f"tokenize fell back to generic counting for: {', '.join(rep['tokenize_errors'])}")
    return "\n".join(out) + "\n"


def _md_rows(key: str, rows: list[dict[str, Any]], label: str, cols: tuple[str, ...] = _COLS) -> list[str]:
    out = [f"| {label} | " + " | ".join(c.capitalize() for c in cols) + " |",
           "|---|" + "--:|" * len(cols)]
    for r in rows:
        name = str(r[key]).replace("|", "\\|")
        out.append(f"| `{name}` | " + " | ".join(str(r[c]) for c in cols) + " |")
    return out


def render_md(rep: dict[str, Any]) -> str:
    t = rep["totals"]
    s = rep["tests"]
    out = ["## Lines of code", "",
           f"**{t['files']} files, {t['code']} code lines** ({t['comment']} comment, {t['docstring']} docstring, "
           f"{t['blank']} blank)", "", "### By language", ""]
    out += _md_rows("language", rep["languages"], "Language")
    out += ["", f"### By directory (depth {rep['depth']})", ""] + _md_rows("dir", rep["dirs"], "Directory")
    out += ["", "### Largest files", ""] + _md_rows("path", rep["top_files"], "File", _COLS[1:])
    out += ["", "### Tests", "", "| Part | Files | Code |", "|---|--:|--:|",
            f"| test | {s['test']['files']} | {s['test']['code']} |",
            f"| non-test | {s['non_test']['files']} | {s['non_test']['code']} |", "",
            f"Test-to-code ratio: **{s['test_code_ratio']}**"]
    return "\n".join(out) + "\n"


def cmd_loc(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    conf = feature_config(cfg, "loc", DEFAULTS)
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repository not found: {args.repo}")
    depth = int(args.depth if args.depth is not None else conf["depth"])
    top = int(args.top if args.top is not None else conf["top"])
    if depth < 0 or top < 0:
        raise ValueError("--depth and --top must be >= 0")
    excl = set(conf.get("exclude_dirs") or ()) | set((cfg.get("index") or {}).get("exclude_dirs") or ())
    tests = "none" if args.no_tests else ("only" if args.tests_only else "all")
    rep = analyse(repo, depth=depth, top=top, max_bytes=int(conf["max_file_bytes"]), exclude_dirs=excl,
                  languages=set(args.lang) if args.lang else None, tests=tests)
    rendered = (render_text(rep) if args.format == "text" else render_md(rep) if args.format == "md"
                else json.dumps(rep, indent=2) + "\n")
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir() or out.exists() and not args.force:
            raise ValueError(f"--out must be a new file path (use --force to overwrite): {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        _emit({"out": str(out), "format": args.format, "files": rep["totals"]["files"],
               "code": rep["totals"]["code"]})
    else:
        print(rendered, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("loc", help="lines of code per language/dir/file (code, comment, blank, docstring)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True, help="repository to count (read-only)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--depth", type=int, default=None, help="directory rollup depth (0 = repo root; default 1)")
    p.add_argument("--top", type=int, default=None, help="how many largest files to list (default 10)")
    p.add_argument("--lang", action="append", help="only count this language (repeatable, e.g. python)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--no-tests", action="store_true", help="skip test files")
    g.add_argument("--tests-only", action="store_true", help="count only test files")
    p.add_argument("--out", type=Path, default=None, help="write the report here; prints a JSON summary instead")
    p.add_argument("--force", action="store_true", help="allow --out to overwrite an existing file")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_loc)
