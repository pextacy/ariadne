"""Scanning engine for the ``mentions`` feature: file discovery, file kinds and matching.

Kept separate from the CLI module so it can be unit-tested without argparse. Nothing
here writes files; every function is pure apart from reading the target repository.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator

KINDS: tuple[str, ...] = (
    "docs", "requirements", "config", "ci", "dockerfile", "shell", "makefile", "notebook",
)
CONFIDENCE_ORDER: dict[str, int] = {"low": 0, "medium": 1, "high": 2}

_DOC_SUFFIXES = frozenset({".md", ".markdown", ".rst", ".txt", ".adoc"})
_DOC_BARE_NAMES = frozenset({"readme", "changes", "changelog", "history", "news", "authors", "contributing"})
_CONFIG_SUFFIXES = frozenset({".yaml", ".yml", ".toml", ".ini", ".cfg", ".json", ".conf"})
_CONFIG_NAMES = frozenset({"pipfile", ".flake8", ".coveragerc", ".pylintrc"})
_SHELL_SUFFIXES = frozenset({".sh", ".bash", ".zsh", ".ksh"})
_MAKE_NAMES = frozenset({"makefile", "gnumakefile"})
_DOCKER_NAMES = frozenset({"dockerfile", "containerfile"})
_CI_NAMES = frozenset({
    ".gitlab-ci.yml", ".travis.yml", "azure-pipelines.yml", "bitbucket-pipelines.yml",
    "appveyor.yml", ".appveyor.yml", "jenkinsfile", "cloudbuild.yaml", "cloudbuild.yml",
})
_CI_DIRS = (".github/workflows", ".github/actions", ".circleci", ".buildkite", ".gitlab")
_SKIPPED_FILES = frozenset({"package-lock.json", "npm-shrinkwrap.json", "composer.lock"})
_REQUIREMENTS_RE = re.compile(r"^(requirements|constraints)[\w.-]*\.(txt|in)$", re.IGNORECASE)
_SHEBANG_SHELL_RE = re.compile(rb"^#!\s*\S*(?:/|env\s+)(?:ba|z|k|da)?sh\b")

_INSTALL_RE = re.compile(r"\b(?:pip3?|uv\s+pip|poetry|pipenv|conda|mamba|uv)\s+(?:install|add)\b|\bpip3?\b",
                         re.IGNORECASE)
_PROSE_PREFIX_RE = re.compile(
    r"\b(?:pull|merge|feature|change|http|https|api|web|network|incoming|outgoing|concurrent|many|multiple)\s+$",
    re.IGNORECASE)
_EXTRAS_OR_PIN_RE = re.compile(r"\[[\w,\s-]+\]|\s*(?:===?|[<>!~]=|[<>])\s*\d")
_QUOTED_KEY_RE = re.compile(r"[\"']\s*[:,\]}]?")
_SPEC_OPS = r"(?:===?|[<>!~]=|[<>])\s*[\w.*+!-]+"


@dataclass(frozen=True)
class ScanSettings:
    """Everything the scanner needs besides the repo and the spec."""
    exclude_dirs: frozenset[str]
    max_file_bytes: int = 1_000_000
    context_chars: int = 240
    kinds: frozenset[str] = frozenset(KINDS)


@dataclass(frozen=True)
class Needle:
    """One thing to look for: a dotted source symbol or a bare package name."""
    text: str
    match_type: str            # "symbol" | "package"
    suggested_target: str | None
    pattern: re.Pattern[str]
    pattern_ci: re.Pattern[str]  # case-insensitive twin, for pip names in requirements files


@dataclass
class Mention:
    """One reference to the source API in a non-Python file."""
    path: str
    kind: str
    line: int
    column: int
    symbol: str
    match_type: str
    confidence: str
    reason: str
    suggested_target: str | None
    context: str
    cell: int | None = None
    suggested_line: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "path": self.path, "kind": self.kind, "line": self.line, "column": self.column,
            "symbol": self.symbol, "match_type": self.match_type, "confidence": self.confidence,
            "reason": self.reason, "suggested_target": self.suggested_target, "context": self.context,
        }
        if self.cell is not None:
            out["cell"] = self.cell
        if self.suggested_line is not None:
            out["suggested_line"] = self.suggested_line
        return out


def file_kind(rel: PurePosixPath) -> str | None:
    """Classify a repo-relative path; None for Python and anything out of scope."""
    name = rel.name.lower()
    suffix = rel.suffix.lower()
    if suffix in (".py", ".pyi", ".pyc", ".pyx") or name in _SKIPPED_FILES:
        return None
    parent = rel.parent.as_posix().lower()
    in_ci_dir = any(parent == d or parent.startswith(d + "/") for d in _CI_DIRS)
    if name in _CI_NAMES or (in_ci_dir and suffix in (".yml", ".yaml")):
        return "ci"
    if name in _DOCKER_NAMES or name.startswith("dockerfile.") or suffix == ".dockerfile":
        return "dockerfile"
    if name in _MAKE_NAMES or suffix == ".mk":
        return "makefile"
    if suffix in _SHELL_SUFFIXES:
        return "shell"
    if suffix == ".ipynb":
        return "notebook"
    if _REQUIREMENTS_RE.match(rel.name):
        return "requirements"
    if suffix in _CONFIG_SUFFIXES or name in _CONFIG_NAMES:
        return "config"
    if suffix in _DOC_SUFFIXES or (suffix == "" and name in _DOC_BARE_NAMES):
        return "docs"
    return None


def _sniff_shell(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return bool(_SHEBANG_SHELL_RE.match(fh.read(64)))
    except OSError:
        return False


def iter_files(repo: Path, settings: ScanSettings) -> Iterator[tuple[Path, str, str]]:
    """Yield (absolute path, repo-relative posix path, kind), honouring ``exclude_dirs``."""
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
            if path.is_symlink():
                continue
            rel = PurePosixPath(name if rel_dir == "." else f"{rel_dir}/{name}")
            kind = file_kind(rel)
            if kind is None and "." not in name and _sniff_shell(path):
                kind = "shell"
            if kind is not None and kind in settings.kinds:
                yield path, rel.as_posix(), kind


def read_text(path: Path, max_bytes: int) -> str | None:
    """File text, or None when it is too large, binary or unreadable."""
    try:
        if path.stat().st_size > max_bytes:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")


def notebook_cells(text: str) -> list[tuple[int, str]]:
    """(cell index, source) of the markdown and raw cells of a Jupyter notebook."""
    try:
        nb = json.loads(text)
    except json.JSONDecodeError:
        return []
    cells = nb.get("cells") if isinstance(nb, dict) else None
    out: list[tuple[int, str]] = []
    for i, cell in enumerate(cells if isinstance(cells, list) else []):
        if not isinstance(cell, dict) or cell.get("cell_type") not in ("markdown", "raw"):
            continue
        src = cell.get("source", "")
        out.append((i, "".join(src) if isinstance(src, list) else str(src)))
    return out


def _top(symbol: str) -> str:
    return symbol.split(".", 1)[0]


def package_targets(source_api: list[str], target_api: list[str]) -> dict[str, str | None]:
    """Map each source top-level package to its most common paired target package."""
    votes: dict[str, Counter[str]] = {}
    paired = len(source_api) == len(target_api)
    for i, src in enumerate(source_api):
        tgt = target_api[i].strip() if paired else None
        bucket = votes.setdefault(_top(src.strip()), Counter())
        if tgt:
            bucket[_top(tgt)] += 1
    return {pkg: (c.most_common(1)[0][0] if c else None) for pkg, c in votes.items()}


def build_needles(source_api: list[str], target_api: list[str]) -> list[Needle]:
    """Dotted symbols (longest first) followed by bare package names."""
    paired = len(source_api) == len(target_api)
    symbols: dict[str, str | None] = {}
    for i, src in enumerate(source_api):
        src = src.strip()
        if "." in src and src not in symbols:
            symbols[src] = target_api[i].strip() if paired else None
    needles = [_needle(s, "symbol", t, rf"(?<![\w.]){re.escape(s)}(?![\w])")
               for s, t in sorted(symbols.items(), key=lambda kv: -len(kv[0]))]
    for pkg, tgt in package_targets(source_api, target_api).items():
        if pkg:
            needles.append(_needle(pkg, "package", tgt, rf"(?<![\w.\-/]){re.escape(pkg)}(?![\w\-])"))
    return needles


def _needle(text: str, match_type: str, target: str | None, regex: str) -> Needle:
    return Needle(text, match_type, target, re.compile(regex), re.compile(regex, re.IGNORECASE))


def _in_inline_code(line: str, col: int) -> bool:
    return line[:col].count("`") % 2 == 1


def _is_dependency_line(line: str, pkg: str, kind: str) -> bool:
    """A requirement-style line: ``pkg[extras]>=1.0``, ``- pkg``, ``pkg = "^2"``, ``"pkg": "2.x"``.

    A bare ``pkg`` line counts only in requirements/config files, where it is a pin.
    """
    p = re.escape(pkg)
    stripped = line.strip()
    if kind not in ("requirements", "config") and re.fullmatch(rf"[-*]?\s*[\"']?{p}[\"']?,?", stripped):
        return False
    pin = (rf"^(?:[-*]\s*)?[\"']?{p}(?:\s*\[[^\]]*\])?\s*(?:{_SPEC_OPS}(?:\s*,\s*{_SPEC_OPS})*)?"
           rf"\s*[\"']?\s*,?\s*(?:;.*)?(?:#.*)?$")
    toml = rf"^[\"']?{p}[\"']?\s*=\s*"
    json_dep = rf"^[\"']{p}[\"']\s*:\s*[\"'][^\"']*\d"
    return any(re.match(rx, stripped, re.IGNORECASE) for rx in (pin, toml, json_dep))


def _package_confidence(line: str, col: int, pkg: str, kind: str, in_fence: bool) -> tuple[str, str]:
    p = re.escape(pkg)
    if _PROSE_PREFIX_RE.search(line[:col]):
        return "low", "common English phrase"
    if re.search(rf"^\s*(?:>>>\s*)?(?:import\s+{p}\b|from\s+{p}(?:\.[\w.]+)?\s+import\b)", line):
        return "high", "import statement"
    if _is_dependency_line(line, pkg, kind):
        return "high", "dependency pin"
    if _INSTALL_RE.search(line):
        return "high", "package install command"
    if _EXTRAS_OR_PIN_RE.match(line, col + len(pkg)):
        return "high", "package extras or version pin"
    if _QUOTED_KEY_RE.match(line, col + len(pkg)) and line[col - 1:col] in ("'", '"'):
        return "medium", "quoted string or key"
    if in_fence or _in_inline_code(line, col):
        return "high", "code example"
    if kind == "docs" or kind == "notebook":
        return "low", "prose word"
    return "medium", f"bare name in {kind} file"


def compile_line_rules(rules: Iterable[dict[str, Any]]) -> list[tuple[re.Pattern[str], str]]:
    """The spec's line/import rules that compile; file-scoped and keep rules are skipped."""
    out: list[tuple[re.Pattern[str], str]] = []
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("scope", "line") not in ("line", "import"):
            continue
        match, replace = rule.get("match"), rule.get("replace")
        if not isinstance(match, str) or not isinstance(replace, str):
            continue
        try:
            out.append((re.compile(match, re.MULTILINE), replace))
        except re.error:
            continue
    return out


def suggest_line(line: str, rules: list[tuple[re.Pattern[str], str]]) -> str | None:
    """Apply every rule to the line; the rewritten line or None when nothing changed."""
    new = line
    for pattern, replace in rules:
        try:
            new = pattern.sub(replace, new)
        except (re.error, IndexError):
            continue
    return new if new != line else None


_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_RST_BLOCK_RE = re.compile(r"(?:^\s*\.\.\s+(?:code-block|code|sourcecode|highlight)::.*|::\s*)$")


def markup_flavor(path: str, kind: str) -> str | None:
    """"markdown" or "rst" when code blocks in the file can be told apart from prose."""
    suffix = PurePosixPath(path).suffix.lower()
    if kind == "notebook" or suffix in (".md", ".markdown"):
        return "markdown"
    if suffix == ".rst":
        return "rst"
    return None


def code_block_mask(lines: list[str], flavor: str | None) -> list[bool]:
    """Per line: True inside a markdown fence or an rst literal/code block (fence lines included)."""
    if flavor == "markdown":
        return _markdown_mask(lines)
    if flavor == "rst":
        return _rst_mask(lines)
    return [False] * len(lines)


def _markdown_mask(lines: list[str]) -> list[bool]:
    mask, inside = [], False
    for line in lines:
        fence = bool(_FENCE_RE.match(line))
        mask.append(inside or fence)
        if fence:
            inside = not inside
    return mask


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _rst_mask(lines: list[str]) -> list[bool]:
    mask: list[bool] = []
    base: int | None = None  # indent of the directive that opened the current block
    for line in lines:
        if base is not None and line.strip() and _indent(line) <= base:
            base = None
        mask.append(base is not None and bool(line.strip()))
        if base is None and _RST_BLOCK_RE.search(line):
            base = _indent(line)
    return mask


@dataclass
class LineScanner:
    """Find every needle in a block of text, one mention per matched span."""
    needles: list[Needle]
    rules: list[tuple[re.Pattern[str], str]]
    context_chars: int = 240

    def scan_text(self, text: str, path: str, kind: str, cell: int | None = None) -> list[Mention]:
        lines = text.splitlines()
        mask = code_block_mask(lines, markup_flavor(path, kind))
        out: list[Mention] = []
        for lineno, (line, in_code) in enumerate(zip(lines, mask), start=1):
            out.extend(self._scan_line(line, lineno, path, kind, cell, in_code))
        return out

    def _scan_line(self, line: str, lineno: int, path: str, kind: str, cell: int | None,
                   in_fence: bool) -> list[Mention]:
        taken: list[tuple[int, int]] = []
        found: list[Mention] = []
        for needle in self.needles:
            ci = needle.match_type == "package" and kind == "requirements"
            for m in (needle.pattern_ci if ci else needle.pattern).finditer(line):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                taken.append((m.start(), m.end()))
                found.append(self._mention(needle, m, line, lineno, path, kind, cell, in_fence))
        found.sort(key=lambda mm: mm.column)
        if found:
            suggestion = suggest_line(line, self.rules)
            for mm in found:
                mm.suggested_line = suggestion
        return found

    def _mention(self, needle: Needle, m: re.Match[str], line: str, lineno: int, path: str, kind: str,
                 cell: int | None, in_fence: bool) -> Mention:
        if needle.match_type == "symbol":
            confidence, reason = "high", "dotted source symbol"
        else:
            confidence, reason = _package_confidence(line, m.start(), needle.text, kind, in_fence)
        return Mention(
            path=path, kind=kind, line=lineno, column=m.start() + 1, symbol=needle.text,
            match_type=needle.match_type, confidence=confidence, reason=reason,
            suggested_target=needle.suggested_target, context=self._context(line, m.start()), cell=cell,
        )

    def _context(self, line: str, col: int) -> str:
        text = line.strip()
        if len(text) <= self.context_chars:
            return text
        offset = len(line) - len(line.lstrip())
        start = max(0, col - offset - self.context_chars // 2)
        end = start + self.context_chars
        return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")
