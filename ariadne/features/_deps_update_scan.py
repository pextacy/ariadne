"""Locate dependency declarations in Python manifests (private helper of ``deps_update``).

Every scanner returns :class:`Entry` objects: one per declared dependency, with the exact
character span to edit on its line, so a proposed change touches only the requirement text
and keeps indentation, quotes, commas, extras, markers and comments as they were.

Supported manifests (see :func:`manifest_kind`):

* ``requirements*.txt`` / ``constraints*.txt`` / ``*-requirements.txt`` / ``requirements/*.txt``
  and the pip-tools ``.in`` equivalents (one PEP 508 requirement per line);
* ``pyproject.toml``: ``[project] dependencies``, ``[project.optional-dependencies]``,
  ``[dependency-groups]``, ``[build-system] requires``, PDM/uv dev dependencies and the Poetry
  ``[tool.poetry.dependencies]`` / ``dev-dependencies`` / ``group.<g>.dependencies`` tables;
* ``Pipfile``: ``[packages]``, ``[dev-packages]`` and custom categories;
* ``setup.cfg``: ``[options] install_requires/setup_requires/tests_require`` and
  ``[options.extras_require]``;
* ``setup.py``: ``install_requires``/``extras_require``/``tests_require``/``setup_requires``
  of a ``setup()`` call, resolved through module-level names (via ``ast``, never executed);
* ``tox.ini``: ``deps`` of every ``[testenv*]`` section (factor prefixes such as ``py38:`` kept).
"""
from __future__ import annotations

import ast
import re
import tomllib
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal

from ariadne.features._shared import canonical_dist_name as canonical

Style = Literal["pep508", "key", "review"]

_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_REQ_RE = re.compile(rf"^(?P<name>{_NAME})(?P<extras>\s*\[[^\]]*\])?(?P<rest>.*)$", re.S)
_OP = r"(?:===|~=|==|!=|<=|>=|<|>)"
_SPEC_RE = re.compile(rf"^\(?\s*{_OP}\s*[\w.*+!-]+(?:\s*,\s*{_OP}\s*[\w.*+!-]+)*\s*\)?$")
_REQS_FILE_RE = re.compile(r"^(?:.*[-_.])?(?:requirements|constraints|reqs)(?:[-_.].*)?\.(?:txt|in)$", re.I)
_TOML_HEADER_RE = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(?:#.*)?$")
_TOML_KEY_RE = re.compile(r"""^(\s*)("[^"]*"|'[^']*'|[A-Za-z0-9_.-]+)\s*=""")
_INI_HEADER_RE = re.compile(r"^\[([^\]]+)\]\s*(?:[#;].*)?$")
_INI_KEY_RE = re.compile(r"^([A-Za-z_][\w.-]*)\s*[=:]\s*(.*)$")
_INI_COMMENT_RE = re.compile(r"(^|\s)[#;].*$")
_PIP_COMMENT_RE = re.compile(r"(^|\s)#.*$")
_PIP_OPTION_RE = re.compile(r"\s+--?[A-Za-z].*$")
_TOX_FACTOR_RE = re.compile(r"^([A-Za-z0-9_,.!{}-]+):\s+")
_PIPFILE_NON_DEPS = frozenset({"source", "requires", "scripts", "pipenv"})
_SETUP_KEYWORDS = ("install_requires", "extras_require", "tests_require", "setup_requires")
_SETUP_CFG_KEYS = frozenset({"install_requires", "setup_requires", "tests_require"})


@dataclass
class Entry:
    """One dependency declaration located on one line of a manifest."""
    path: str                 # repo-relative, POSIX
    kind: str                 # manifest kind: requirements | pyproject | pipfile | setup.cfg | setup.py | tox.ini
    line: int                 # 1-based
    group: str                # e.g. "project.dependencies", "options.install_requires", "testenv:lint.deps"
    name: str                 # declared distribution name as written
    style: Style              # pep508: a requirement string; key: a TOML `name = value`; review: located, not editable
    text: str                 # the requirement / entry text as written
    start: int = 0            # pep508: span of the requirement text on the line; key: span of the key token
    end: int = 0
    quote: str = ""           # pep508 inside a quoted literal: its quote character
    alone: bool = True        # the entry is the only item on its line (an added line can copy its layout)
    value_start: int = -1     # key style: span of the version string *contents* (-1: none / not a plain string)
    value_end: int = -1
    note: str = ""            # why an entry is review-only, or other context


@dataclass
class Requirement:
    """A PEP 508 requirement split into the parts a rename must keep or replace."""
    name: str
    extras: str               # "[socks]" (as written) or ""
    spec: str                 # version specifier as written (may be "")
    url: str                  # "@ https://..." direct reference, or ""
    marker: str               # "; python_version < '3.8'" including its leading whitespace, or ""


def parse_requirement(text: str) -> Requirement | None:
    """Split a PEP 508 requirement string; ``None`` when it is not one (an option, a path...)."""
    m = _REQ_RE.match(text.strip())
    if not m:
        return None
    rest = m.group("rest")
    marker = ""
    if ";" in rest:
        idx = rest.index(";")
        head = rest[:idx]
        marker = rest[len(head.rstrip()):]
        rest = head
    stripped = rest.strip()
    url = ""
    if stripped.startswith("@"):
        url, stripped = stripped, ""
    elif stripped and not _SPEC_RE.match(stripped):
        return None
    return Requirement(m.group("name"), (m.group("extras") or "").strip(), stripped, url, marker)


def manifest_kind(rel: str) -> str | None:
    """Manifest kind for a repo-relative path, or ``None`` when it is not a dependency manifest."""
    p = PurePosixPath(rel)
    name = p.name
    if name == "pyproject.toml":
        return "pyproject"
    if name == "Pipfile":
        return "pipfile"
    if name in ("setup.cfg", "setup.py", "tox.ini"):
        return name
    if p.suffix.lower() in (".txt", ".in") and (_REQS_FILE_RE.match(name) or
                                                 (p.parent.name.lower() in ("requirements", "reqs", "constraints"))):
        return "requirements"
    return None


def scan(rel: str, kind: str, text: str) -> list[Entry]:
    """Every dependency entry of one manifest (raises ValueError/SyntaxError when it cannot be parsed)."""
    lines = text.splitlines()
    if kind == "requirements":
        return _scan_requirements(rel, lines)
    if kind in ("pyproject", "pipfile"):
        tomllib.loads(text)  # refuse to edit a file that is not valid TOML
        return _scan_toml(rel, kind, lines)
    if kind in ("setup.cfg", "tox.ini"):
        return _scan_ini(rel, kind, lines)
    if kind == "setup.py":
        return _scan_setup_py(rel, text, lines)
    raise ValueError(f"unknown manifest kind {kind!r}")


def _scan_requirements(rel: str, lines: list[str]) -> list[Entry]:
    out: list[Entry] = []
    for no, line in enumerate(lines, 1):
        code = _PIP_COMMENT_RE.sub("", line)
        if not code.strip() or code.lstrip().startswith("-"):
            continue
        note = ""
        opt = _PIP_OPTION_RE.search(code)
        if opt:
            note = "per-requirement pip options (e.g. --hash) belong to the old package"
            code = code[:opt.start()]
        if code.rstrip().endswith("\\"):
            out.append(_review(rel, "requirements", no, "requirements", code.strip(),
                               "line continuation: edit by hand"))
            continue
        start = len(code) - len(code.lstrip())
        entry = _pep508(rel, "requirements", no, "requirements", code[start:].rstrip(), start)
        if entry:
            if note:
                entry.style, entry.note = "review", note
            out.append(entry)
    return out


def _toml_tokens(line: str) -> tuple[list[tuple[int, int, str]], str]:
    """Single-line string literals of a TOML line as (start, end, quote) and the code without comment."""
    tokens: list[tuple[int, int, str]] = []
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if ch == "#":
            return tokens, line[:i]
        if ch in "\"'":
            if line.startswith(ch * 3, i):  # multi-line string: not a dependency literal
                return tokens, line
            j = i + 1
            while j < n and line[j] != ch:
                j += 2 if (ch == '"' and line[j] == "\\") else 1
            tokens.append((i, min(j, n - 1), ch))
            i = j + 1
            continue
        i += 1
    return tokens, line


def _strip_strings(code: str, tokens: list[tuple[int, int, str]]) -> str:
    chars = list(code)
    for s, e, _ in tokens:
        for k in range(s, min(e + 1, len(chars))):
            chars[k] = " "
    return "".join(chars)


def _table_parts(header: str) -> tuple[str, ...]:
    return tuple(p.strip().strip("\"'") for p in header.split("."))


def _array_group(table: tuple[str, ...], key: str, kind: str) -> str | None:
    """Group name when strings of array ``key`` in ``table`` are PEP 508 requirements."""
    if kind != "pyproject":
        return None
    t = ".".join(table)
    if (t, key) in {("project", "dependencies"), ("build-system", "requires"),
                    ("tool.uv", "dev-dependencies"), ("tool.uv", "constraint-dependencies"),
                    ("tool.uv", "override-dependencies")}:
        return f"{t}.{key}"
    if t in ("project.optional-dependencies", "dependency-groups", "tool.pdm.dev-dependencies"):
        return f"{t}.{key}"
    return None


def _key_group(table: tuple[str, ...], kind: str) -> str | None:
    """Group name when ``table`` holds ``name = version`` dependency entries."""
    if kind == "pipfile":
        return table[0] if len(table) == 1 and table[0] not in _PIPFILE_NON_DEPS else None
    if table[:2] != ("tool", "poetry"):
        return None
    if table[2:] in (("dependencies",), ("dev-dependencies",)) or (
            len(table) == 5 and table[2] == "group" and table[4] == "dependencies"):
        return ".".join(table)
    return None


def _scan_toml(rel: str, kind: str, lines: list[str]) -> list[Entry]:
    out: list[Entry] = []
    table: tuple[str, ...] = ()
    key, depth = "", 0
    for no, line in enumerate(lines, 1):
        tokens, code = _toml_tokens(line)
        bare = _strip_strings(code, tokens)
        if depth == 0:
            header = _TOML_HEADER_RE.match(line)
            if header:
                table, key = _table_parts(header.group(1)), ""
                parent = table[:-1]
                if _key_group(parent, kind):  # [tool.poetry.dependencies.requests] sub-table
                    out.append(_review(rel, kind, no, ".".join(parent), table[-1],
                                       "dependency declared as a sub-table: edit by hand", name=table[-1]))
                continue
            km = _TOML_KEY_RE.match(line)
            if km:
                key = km.group(2).strip("\"'")
                kg = _key_group(table, kind)
                if kg:
                    out.append(_key_entry(rel, kind, no, kg, line, km, tokens, bare))
        group = _array_group(table, key, kind)
        if group and (depth > 0 or "[" in bare):
            out.extend(_array_strings(rel, kind, no, group, line, tokens, bare))
        depth = max(0, depth + bare.count("[") + bare.count("{") - bare.count("]") - bare.count("}"))
    return out


def _array_strings(rel: str, kind: str, no: int, group: str, line: str,
                   tokens: list[tuple[int, int, str]], bare: str) -> list[Entry]:
    out: list[Entry] = []
    items = [t for t in tokens if not bare[:t[0]].rstrip().endswith("=")]  # skip inline-table values
    for s, e, q in items:
        if "\\" in line[s + 1:e]:
            continue
        entry = _pep508(rel, kind, no, group, line[s + 1:e], s + 1, quote=q)
        if entry:
            entry.alone = len(items) == 1 and _only_item(line, s, e)
            out.append(entry)
    return out


def _only_item(line: str, s: int, e: int) -> bool:
    before, after = line[:s].strip(), line[e + 1:].strip()
    after = after.split("#", 1)[0].strip()
    return before == "" and after in ("", ",")


def _key_entry(rel: str, kind: str, no: int, group: str, line: str, km: re.Match[str],
               tokens: list[tuple[int, int, str]], bare: str) -> Entry:
    name = km.group(2).strip("\"'")
    kstart = km.start(2) + (1 if km.group(2)[0] in "\"'" else 0)
    kend = kstart + len(name)
    entry = Entry(rel, kind, no, group, name, "key", line.strip(), kstart, kend)
    value_tokens = [t for t in tokens if t[0] >= km.end()]
    rest = bare[km.end():].strip()
    if rest.startswith("{"):
        if bare.count("{") != bare.count("}"):
            return _as_review(entry, "multi-line inline table: edit by hand")
        if re.search(r"\b(git|path|url|file)\s*=", rest):
            return _as_review(entry, "VCS/path/url source belongs to the old package: edit by hand")
        for s, e, _ in value_tokens:
            if re.search(r"\bversion\s*=\s*$", bare[:s]):
                entry.value_start, entry.value_end = s + 1, e
        return entry
    if rest.startswith("["):
        return _as_review(entry, "multiple-constraint dependency: edit by hand")
    if value_tokens and not rest.replace(" ", ""):
        s, e, _ = value_tokens[0]
        entry.value_start, entry.value_end = s + 1, e
        return entry
    return _as_review(entry, f"unsupported value {line[km.end():].strip()[:40]!r}: edit by hand")


def _ini_group(kind: str, section: str, key: str) -> str | None:
    if kind == "setup.cfg":
        if section == "options" and key in _SETUP_CFG_KEYS:
            return f"options.{key}"
        if section == "options.extras_require":
            return f"options.extras_require.{key}"
        return None
    if section.startswith("testenv") and key == "deps":
        return f"{section}.deps"
    return None


def _scan_ini(rel: str, kind: str, lines: list[str]) -> list[Entry]:
    out: list[Entry] = []
    section, group = "", None
    for no, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip()[:1] in "#;":
            continue
        header = _INI_HEADER_RE.match(line)
        if header:
            section, group = header.group(1).strip(), None
            continue
        if not line[0].isspace():
            km = _INI_KEY_RE.match(line)
            group = _ini_group(kind, section, km.group(1)) if km else None
            if not (group and km and km.group(2).strip()):
                continue
            start = km.start(2)
        elif group is None:
            continue
        else:
            start = len(line) - len(line.lstrip())
        out.extend(_ini_value(rel, kind, no, group, line, start))
    return out


def _ini_value(rel: str, kind: str, no: int, group: str, line: str, start: int) -> list[Entry]:
    code = _INI_COMMENT_RE.sub("", line[start:])
    if kind == "tox.ini":
        factor = _TOX_FACTOR_RE.match(code)
        if factor:
            start, code = start + factor.end(), code[factor.end():]
    if not code.strip() or code.lstrip().startswith(("-", ".", "{")):
        return []
    entry = _pep508(rel, kind, no, group, code.rstrip(), start)
    return [entry] if entry else []


def _scan_setup_py(rel: str, text: str, lines: list[str]) -> list[Entry]:
    tree = ast.parse(text)
    names: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            names[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            names[node.target.id] = node.value
    out: list[Entry] = []
    seen: set[tuple[int, int]] = set()
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and _is_setup(call.func)):
            continue
        for kw in call.keywords:
            if kw.arg in _SETUP_KEYWORDS:
                for group, const in _setup_strings(kw.arg, kw.value, names, 0):
                    if (const.lineno, const.col_offset) not in seen:
                        seen.add((const.lineno, const.col_offset))
                        entry = _setup_entry(rel, group, const, lines)
                        if entry:
                            out.append(entry)
    return sorted(out, key=lambda e: (e.line, e.start))


def _is_setup(func: ast.expr) -> bool:
    return (isinstance(func, ast.Name) and func.id == "setup") or (
        isinstance(func, ast.Attribute) and func.attr == "setup")


def _setup_strings(group: str, node: ast.expr, names: dict[str, ast.expr],
                   depth: int) -> list[tuple[str, ast.Constant]]:
    if depth > 8:
        return []
    if isinstance(node, ast.Name) and node.id in names:
        return _setup_strings(group, names[node.id], names, depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [(group, node)]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [x for elt in node.elts for x in _setup_strings(group, elt, names, depth + 1)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _setup_strings(group, node.left, names, depth + 1) + _setup_strings(group, node.right, names, depth + 1)
    if isinstance(node, ast.Dict):
        out: list[tuple[str, ast.Constant]] = []
        for k, v in zip(node.keys, node.values):
            label = k.value if isinstance(k, ast.Constant) else "?"
            out.extend(_setup_strings(f"{group}.{label}", v, names, depth + 1))
        return out
    return []


def _setup_entry(rel: str, group: str, const: ast.Constant, lines: list[str]) -> Entry | None:
    value = str(const.value)
    req = parse_requirement(value)
    if req is None:
        return None
    if const.end_lineno != const.lineno:
        return _review(rel, "setup.py", const.lineno, group, value, "multi-line string literal: edit by hand",
                       name=req.name)
    line = lines[const.lineno - 1]
    raw = line.encode()
    s = len(raw[:const.col_offset].decode(errors="replace"))
    e = len(raw[:const.end_col_offset or 0].decode(errors="replace"))
    segment = line[s:e]
    if len(segment) < 2 or segment[0] not in "\"'" or segment[1:-1] != value or segment[:3] in ('"""', "'''"):
        return _review(rel, "setup.py", const.lineno, group, value,
                       "string literal with a prefix or escapes: edit by hand", name=req.name)
    entry = _pep508(rel, "setup.py", const.lineno, group, value, s + 1, quote=segment[0])
    if entry:
        entry.alone = _only_item(line, s, e - 1)
    return entry


def _pep508(rel: str, kind: str, no: int, group: str, text: str, start: int, quote: str = "") -> Entry | None:
    req = parse_requirement(text)
    if req is None:
        return None
    lead = len(text) - len(text.lstrip())
    body = text.strip()
    return Entry(rel, kind, no, group, req.name, "pep508", body, start + lead, start + lead + len(body), quote)


def _review(rel: str, kind: str, no: int, group: str, text: str, note: str, name: str | None = None) -> Entry:
    req = parse_requirement(text.rstrip("\\ ").strip())
    resolved = name or (req.name if req else text.split()[0] if text.split() else "")
    return Entry(rel, kind, no, group, resolved, "review", text, note=note)


def _as_review(entry: Entry, note: str) -> Entry:
    entry.style, entry.note = "review", note
    return entry


def toml_declared(kind: str, data: dict[str, Any]) -> dict[str, list[str]]:
    """Dependency names per group as ``tomllib`` sees them (cross-check for the line scanner)."""
    groups: dict[str, list[str]] = {}

    def add_reqs(group: str, values: Any) -> None:
        if isinstance(values, list):
            names = [r.name for v in values if isinstance(v, str) and (r := parse_requirement(v))]
            groups.setdefault(group, []).extend(names)

    def add_keys(group: str, table: Any) -> None:
        if isinstance(table, dict):
            groups.setdefault(group, []).extend(str(k) for k in table)

    if kind == "pipfile":
        for name, table in data.items():
            if name not in _PIPFILE_NON_DEPS:
                add_keys(name, table)
        return groups
    project = data.get("project") or {}
    add_reqs("project.dependencies", project.get("dependencies"))
    for extra, values in (project.get("optional-dependencies") or {}).items():
        add_reqs(f"project.optional-dependencies.{extra}", values)
    for name, values in (data.get("dependency-groups") or {}).items():
        add_reqs(f"dependency-groups.{name}", values)
    add_reqs("build-system.requires", (data.get("build-system") or {}).get("requires"))
    tool = data.get("tool") or {}
    for name, values in ((tool.get("pdm") or {}).get("dev-dependencies") or {}).items():
        add_reqs(f"tool.pdm.dev-dependencies.{name}", values)
    for key in ("dev-dependencies", "constraint-dependencies", "override-dependencies"):
        add_reqs(f"tool.uv.{key}", (tool.get("uv") or {}).get(key))
    poetry = tool.get("poetry") or {}
    add_keys("tool.poetry.dependencies", poetry.get("dependencies"))
    add_keys("tool.poetry.dev-dependencies", poetry.get("dev-dependencies"))
    for name, grp in (poetry.get("group") or {}).items():
        add_keys(f"tool.poetry.group.{name}.dependencies", (grp or {}).get("dependencies"))
    return groups
