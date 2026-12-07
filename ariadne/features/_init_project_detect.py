"""Repo detectors for the ``init`` feature: test runners, interpreters, packages, spec usage.

Every detector only reads files (no subprocess, no imports of target code).
"""
from __future__ import annotations

import ast
import configparser
import os
import re
import tomllib
from pathlib import Path
from typing import Any

SKIP_DIRS = {".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__", ".tox", ".nox",
             ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist", ".eggs", "site-packages", "htmlcov"}
# Directories worth adding to ``index.exclude_dirs`` when present at the repo top level.
EXCLUDE_CANDIDATES = (".venv", "venv", "env", ".tox", ".nox", ".eggs", ".mypy_cache", ".pytest_cache",
                      ".ruff_cache", "htmlcov", "site-packages", "build", "dist", "node_modules")
IN_REPO_VENVS = (".venv", "venv", "env")
TEST_DIR_NAMES = ("tests", "test", "testing")
NON_PACKAGE_MODULES = {"setup", "noxfile", "conftest", "fabfile", "tasks", "manage"}
MAX_PY_FILES = 5000


def read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError):
        return {}


def read_ini(path: Path) -> configparser.ConfigParser | None:
    if not path.is_file():
        return None
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        cp.read_string(path.read_text(encoding="utf-8", errors="replace"))
    except (configparser.Error, OSError):
        return None
    return cp


def iter_py_files(repo: Path) -> list[Path]:
    """Python files of ``repo`` (env/cache/build dirs skipped), capped at ``MAX_PY_FILES``."""
    out: list[Path] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for name in sorted(files):
            if name.endswith(".py"):
                out.append(Path(root) / name)
                if len(out) >= MAX_PY_FILES:
                    return out
    return out


def _deps_text(pyproject: dict[str, Any]) -> str:
    """All dependency strings of a pyproject (project deps, optional deps, groups, poetry) as one text."""
    proj = pyproject.get("project") or {}
    parts: list[str] = [str(d) for d in proj.get("dependencies") or []]
    for deps in (proj.get("optional-dependencies") or {}).values():
        parts += [str(d) for d in deps or []]
    for deps in (pyproject.get("dependency-groups") or {}).values():
        parts += [str(d) for d in deps or [] if isinstance(d, str)]
    poetry = (pyproject.get("tool") or {}).get("poetry") or {}
    parts += list((poetry.get("dependencies") or {}).keys()) + list((poetry.get("dev-dependencies") or {}).keys())
    for group in (poetry.get("group") or {}).values():
        parts += list(((group or {}).get("dependencies") or {}).keys())
    return "\n".join(parts)


def _tox_commands(cp: configparser.ConfigParser | None) -> str:
    if cp is None:
        return ""
    return "\n".join(cp.get(s, "commands", fallback="") for s in cp.sections() if s.startswith("testenv"))


def detect_test_runners(repo: Path, pyproject: dict[str, Any], test_files: list[str]) -> dict[str, list[str]]:
    """{runner: [evidence...]} for pytest, tox, nox and unittest."""
    found: dict[str, list[str]] = {}

    def add(runner: str, why: str) -> None:
        found.setdefault(runner, []).append(why)

    tool = pyproject.get("tool") or {}
    if "ini_options" in (tool.get("pytest") or {}):
        add("pytest", "pyproject.toml [tool.pytest.ini_options]")
    if re.search(r"(?im)^\s*pytest\b", _deps_text(pyproject)):
        add("pytest", "pytest listed in pyproject.toml dependencies")
    if (repo / "pytest.ini").is_file():
        add("pytest", "pytest.ini")
    setup_cfg, tox_ini = read_ini(repo / "setup.cfg"), read_ini(repo / "tox.ini")
    if setup_cfg is not None and setup_cfg.has_section("tool:pytest"):
        add("pytest", "setup.cfg [tool:pytest]")
    if tox_ini is not None and tox_ini.has_section("pytest"):
        add("pytest", "tox.ini [pytest]")
    if any(Path(f).name == "conftest.py" for f in test_files):
        add("pytest", "conftest.py present")
    tox_cmds = _tox_commands(tox_ini)
    if re.search(r"\bpytest\b", tox_cmds):
        add("pytest", "tox.ini testenv commands run pytest")
    if re.search(r"\bunittest\b", tox_cmds):
        add("unittest", "tox.ini testenv commands run unittest")
    if tox_ini is not None and (tox_ini.has_section("tox") or any(s.startswith("testenv") for s in tox_ini.sections())):
        add("tox", "tox.ini")
    elif setup_cfg is not None and setup_cfg.has_section("tox:tox"):
        add("tox", "setup.cfg [tox:tox]")
    elif "tox" in tool:
        add("tox", "pyproject.toml [tool.tox]")
    if (repo / "noxfile.py").is_file():
        add("nox", "noxfile.py")
    return found


def pytest_testpaths(repo: Path, pyproject: dict[str, Any]) -> list[str]:
    """``testpaths`` from the pytest config, if any."""
    ini: Any = pyproject if isinstance(pyproject, dict) else {}
    for key in ("tool", "pytest", "ini_options"):  # a malformed pyproject may hold a non-table anywhere
        ini = ini.get(key) if isinstance(ini, dict) else None
    paths = ini.get("testpaths") if isinstance(ini, dict) else None
    if isinstance(paths, list):
        return [str(p) for p in paths]
    if isinstance(paths, str):  # pytest also accepts a whitespace-separated string
        return paths.split()
    for name, section in (("pytest.ini", "pytest"), ("setup.cfg", "tool:pytest"), ("tox.ini", "pytest")):
        cp = read_ini(repo / name)
        if cp is not None and cp.has_option(section, "testpaths"):
            return cp.get(section, "testpaths").split()
    return []


def find_test_dirs(repo: Path) -> list[str]:
    """Top-level and one-level-down test directories (``tests``, ``pkg/tests``...)."""
    out = []
    for d in sorted(p for p in repo.iterdir() if p.is_dir() and p.name not in SKIP_DIRS):
        if d.name in TEST_DIR_NAMES:
            out.append(d.name)
            continue
        for sub in TEST_DIR_NAMES:
            if (d / sub).is_dir():
                out.append(f"{d.name}/{sub}")
    return out


def _venv_version(python: Path) -> str | None:
    cfg = python.parent.parent / "pyvenv.cfg"
    if not cfg.is_file():
        return None
    try:
        text = cfg.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r"(?im)^\s*(?:version|version_info)\s*=\s*([\d.]+)", text)
    return m.group(1) if m else None


def _python_in(env: Path) -> Path | None:
    for rel in ("bin/python", "bin/python3", "Scripts/python.exe"):
        p = env / rel
        if p.is_file():
            return p
    return None


def _poetry_cache_dirs() -> list[Path]:
    home = Path.home()
    dirs = [home / "Library" / "Caches" / "pypoetry" / "virtualenvs", home / ".cache" / "pypoetry" / "virtualenvs"]
    if os.environ.get("POETRY_VIRTUALENVS_PATH"):
        dirs.insert(0, Path(os.environ["POETRY_VIRTUALENVS_PATH"]).expanduser())
    return dirs


def poetry_env_prefix(name: str) -> str:
    """The prefix poetry gives a project's cached virtualenvs (``<sanitized-name>-<hash>-py3.x``)."""
    return re.sub(r'[ $`!*@"\\\r\n\t]', "_", name.lower())[:42]


def detect_interpreters(repo: Path, pyproject: dict[str, Any], workspace_venvs: Path) -> list[dict[str, Any]]:
    """Candidate interpreters: Ariadne workspace venv, poetry cache envs, in-repo venvs."""
    out: list[dict[str, Any]] = []

    def add(kind: str, python: Path | None) -> None:
        if python is None or any(c["path"] == str(python) for c in out):
            return
        inside = repo.resolve() in python.resolve().parents or repo.resolve() in python.parents
        out.append({"kind": kind, "path": str(python), "version": _venv_version(python), "inside_repo": inside})

    add("ariadne-workspace", _python_in(workspace_venvs / repo.name))
    poetry = (pyproject.get("tool") or {}).get("poetry") or {}
    name = poetry.get("name") or (pyproject.get("project") or {}).get("name")
    if (poetry or (repo / "poetry.lock").is_file()) and name:
        prefix = poetry_env_prefix(str(name))
        for cache in _poetry_cache_dirs():
            if cache.is_dir():
                for env in sorted(cache.glob(f"{prefix}-*")):
                    add("poetry", _python_in(env))
    for d in IN_REPO_VENVS:
        add("in-repo-venv", _python_in(repo / d))
    return out


def detect_packages(repo: Path) -> dict[str, Any]:
    """Importable source packages/modules (flat or ``src`` layout), test dirs excluded."""
    roots = [("src", repo / "src")] if (repo / "src").is_dir() else []
    roots.append(("flat", repo))
    packages: list[str] = []
    modules: list[str] = []
    layout = "flat"
    for label, root in roots:
        for p in sorted(root.iterdir()):
            if p.name in SKIP_DIRS or p.name in TEST_DIR_NAMES or p.name.startswith("."):
                continue
            if p.is_dir() and (p / "__init__.py").is_file():
                packages.append(p.relative_to(repo).as_posix())
                layout = label if label == "src" else layout
            elif label == "flat" and p.suffix == ".py" and p.stem not in NON_PACKAGE_MODULES \
                    and not p.stem.startswith("test"):
                modules.append(p.name)
    return {"layout": layout, "packages": packages, "modules": modules}


def imported_modules(source: str) -> set[str]:
    """Every module named by an import statement in ``source`` (dotted, absolute imports only)."""
    tree = ast.parse(source)
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            mods.add(node.module)
    return mods


def module_roots(entries: list[str]) -> set[str]:
    """Top-level module names of the ``source_api`` entries."""
    return {e.split(".")[0] for e in entries if e and e.split(".")[0].isidentifier()}
