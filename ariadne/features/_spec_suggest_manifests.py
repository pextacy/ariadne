"""Dependency manifests for ``spec-suggest``: which distributions a repo declares, and where.

Read (never executed): ``requirements*.txt`` / ``requirements/*.txt`` / ``*.in`` (pip lines; ``-r``
includes are not followed), ``pyproject.toml`` (PEP 621 ``dependencies`` and
``optional-dependencies``, Poetry ``dependencies``/groups, PDM/Hatch dev groups via ``tomllib``),
``setup.cfg`` (``install_requires``, ``extras_require``, ``tests_require``), ``setup.py``
(string literals of ``install_requires``/``extras_require``/``tests_require`` keyword arguments,
via ``ast``), ``Pipfile`` (``[packages]``/``[dev-packages]``) and ``tox.ini`` (``deps``).

``declared(repo)`` returns ``Requirement`` records: normalized distribution name, the raw text,
the file (repo-relative) and its line when known.
"""
from __future__ import annotations

import ast
import configparser
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ariadne.features._shared import canonical_dist_name as normalize

_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
# Import name -> distribution name, for the libraries whose names differ (used by spec modules).
MODULE_TO_DIST: dict[str, str] = {
    "pkg_resources": "setuptools", "yaml": "pyyaml", "dateutil": "python-dateutil", "PIL": "pillow",
    "bs4": "beautifulsoup4", "sklearn": "scikit-learn", "attr": "attrs", "google": "protobuf",
    "jwt": "pyjwt", "OpenSSL": "pyopenssl", "Crypto": "pycryptodome", "magic": "python-magic",
}
_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist", ".tox", "site-packages"})


@dataclass(frozen=True)
class Requirement:
    name: str          # normalized (PEP 503) distribution name
    text: str          # the requirement as written
    file: str          # repo-relative posix path
    line: int | None = None


def dist_for_module(module: str) -> str:
    return normalize(MODULE_TO_DIST.get(module, module))


def _req(text: str, file: str, line: int | None) -> Requirement | None:
    text = text.split("#", 1)[0].strip()
    if not text or text.startswith(("-", "git+", "http:", "https:", "file:", ".")):
        return None
    m = _NAME.match(text)
    return Requirement(normalize(m.group(1)), text, file, line) if m else None


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield from (v for v in value.splitlines() if v.strip())
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)


def _line_of(lines: list[str], needle: str) -> int | None:
    name = _NAME.match(needle)
    if not name:
        return None
    rx = re.compile(r"(?<![\w.-])" + re.escape(name.group(1)) + r"(?![\w.-])", re.IGNORECASE)
    return next((i + 1 for i, ln in enumerate(lines) if rx.search(ln)), None)


def parse_requirements_txt(text: str, file: str) -> list[Requirement]:
    out = []
    for i, ln in enumerate(text.splitlines(), start=1):
        r = _req(ln, file, i)
        if r:
            out.append(r)
    return out


def parse_pyproject(text: str, file: str) -> list[Requirement]:
    data = tomllib.loads(text)
    lines = text.splitlines()
    raw: list[str] = []
    project = data.get("project") or {}
    raw += list(_strings(project.get("dependencies") or []))
    raw += list(_strings(project.get("optional-dependencies") or {}))
    raw += list(_strings(data.get("dependency-groups") or {}))
    poetry = (data.get("tool") or {}).get("poetry") or {}
    for table in [poetry.get("dependencies") or {}, poetry.get("dev-dependencies") or {},
                  *[(g or {}).get("dependencies") or {} for g in (poetry.get("group") or {}).values()]]:
        raw += [k for k in table if k.lower() != "python"]
    pdm = (data.get("tool") or {}).get("pdm") or {}
    raw += list(_strings(pdm.get("dev-dependencies") or {}))
    out = []
    for item in raw:
        r = _req(item, file, None)
        if r:
            out.append(Requirement(r.name, r.text, file, _line_of(lines, r.text)))
    return out


def parse_setup_cfg(text: str, file: str) -> list[Requirement]:
    cp = configparser.ConfigParser(interpolation=None)
    cp.read_string(text)
    lines = text.splitlines()
    raw: list[str] = []
    if cp.has_section("options"):
        for key in ("install_requires", "tests_require", "setup_requires"):
            raw += list(_strings(cp.get("options", key, fallback="")))
    if cp.has_section("options.extras_require"):
        for _k, v in cp.items("options.extras_require"):
            raw += list(_strings(v))
    out = []
    for item in raw:
        r = _req(item, file, None)
        if r:
            out.append(Requirement(r.name, r.text, file, _line_of(lines, r.text)))
    return out


def parse_setup_py(text: str, file: str) -> list[Requirement]:
    tree = ast.parse(text)
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg not in ("install_requires", "extras_require", "tests_require", "setup_requires"):
                continue
            for sub in ast.walk(kw.value):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    if isinstance(kw.value, ast.Dict) and sub in kw.value.keys:
                        continue  # extras names, not requirements
                    r = _req(sub.value, file, sub.lineno)
                    if r:
                        out.append(r)
    return out


def parse_pipfile(text: str, file: str) -> list[Requirement]:
    data = tomllib.loads(text)
    lines = text.splitlines()
    out = []
    for section in ("packages", "dev-packages"):
        for name in data.get(section) or {}:
            r = _req(name, file, None)
            if r:
                out.append(Requirement(r.name, r.text, file, _line_of(lines, name)))
    return out


def parse_tox_ini(text: str, file: str) -> list[Requirement]:
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    cp.read_string(text)
    lines = text.splitlines()
    out = []
    for section in cp.sections():
        for item in _strings(cp.get(section, "deps", fallback="")):
            r = _req(item, file, None)
            if r:
                out.append(Requirement(r.name, r.text, file, _line_of(lines, r.text)))
    return out


def manifest_files(repo: Path, max_depth: int = 2) -> list[Path]:
    """Manifest files at the repo root and up to ``max_depth`` directories below it."""
    out: list[Path] = []
    stack = [(repo, 0)]
    while stack:
        d, depth = stack.pop()
        try:
            children = sorted(d.iterdir())
        except OSError:
            continue
        for p in children:
            if p.is_dir():
                if depth < max_depth and p.name not in _SKIP_DIRS and not p.name.endswith(".egg-info"):
                    stack.append((p, depth + 1))
            elif _parser_for(p) is not None:
                out.append(p)
    return sorted(out)


def _parser_for(p: Path) -> Any:
    n = p.name.lower()
    if n == "pyproject.toml":
        return parse_pyproject
    if n == "setup.cfg":
        return parse_setup_cfg
    if n == "setup.py":
        return parse_setup_py
    if n == "pipfile":
        return parse_pipfile
    if n == "tox.ini":
        return parse_tox_ini
    if (n.startswith("requirements") or p.parent.name.lower() == "requirements") and n.endswith((".txt", ".in")):
        return parse_requirements_txt
    return None


def declared(repo: Path) -> tuple[list[Requirement], list[dict[str, str]]]:
    """(requirements from every manifest, unreadable manifests with their error)."""
    reqs: list[Requirement] = []
    errors: list[dict[str, str]] = []
    for p in manifest_files(repo):
        rel = p.relative_to(repo).as_posix()
        try:
            reqs += _parser_for(p)(p.read_text(encoding="utf-8", errors="replace"), rel)
        except (OSError, SyntaxError, ValueError, configparser.Error, tomllib.TOMLDecodeError,
                AttributeError, TypeError) as e:  # TOML tables of the wrong type (e.g. project = "x")
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
    return reqs, errors
