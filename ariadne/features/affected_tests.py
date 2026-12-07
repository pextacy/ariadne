"""Test impact selection: which test files can see a change, and the pytest command to run just them.

Changed files come from any mix of:

* ``--files a.py b.py`` (repo-relative or absolute; ``--files -`` reads names from stdin),
* ``--run runs/<run>``: every path in the run's ``diff.patch`` (the repo defaults to the
  run's ``summary.json`` ``repo``),
* ``--git`` (the default when only ``--repo`` is given): ``git diff --name-only <base>``
  plus untracked files, run through the guard (``ariadne.guard.policy.Guard``).

The repo's Python files are parsed with ``ast`` into an import graph (see
``_affected_tests_graph``: package ``__init__`` re-exports, relative imports, conftest.py
scoping and ``pytest_plugins`` are followed) and walked backwards from the changed files.
Every test file reached, directly or transitively, is affected; each comes with the
import chain that links it to a change. A changed file matching ``global_files``
(``pyproject.toml``, ``tox.ini``, ``requirements*.txt``...) can affect every test, so the
suggested command becomes a full run (``--ignore-global`` turns that off).

Output (JSON by default): changed files, affected tests with depth and chain, changed
modules no test reaches (``untested_changes``) and ``pytest_argv`` built from config
``act.test_command`` (``null`` when nothing needs to run). ``--format argv`` prints only
the shell-quoted command, ``--format list`` one test path per line.

Usage::

    ariadne affected-tests --repo path/to/clone                       # git diff vs HEAD
    ariadne affected-tests --repo path/to/clone --git --base main
    ariadne affected-tests --run runs/<run>                           # files in diff.patch
    ariadne affected-tests --repo . --files pkg/api.py --format argv
    git diff --name-only | ariadne affected-tests --repo . --files -

Exit codes: 0 ok; 1 with ``--strict`` when a changed module is reached by no test;
2 bad input. Read-only: nothing in the repo is written or executed except the guarded git
queries.

Config (``features.affected-tests``, optional): ``test_patterns``, ``source_roots``,
``exclude_dirs``, ``global_files``, ``git_timeout_s``.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import shlex
import sys
from pathlib import Path, PurePosixPath
from typing import Any

FEATURE = {
    "name": "affected-tests",
    "summary": "select the test files a change can affect (ast import graph, conftest-aware) and build the pytest argv",
    "commands": ["affected-tests"],
}

DEFAULTS: dict[str, Any] = {
    "test_patterns": ["test_*.py", "*_test.py"],
    "source_roots": ["src", "lib"],
    "exclude_dirs": [],
    "global_files": ["pyproject.toml", "setup.py", "setup.cfg", "pytest.ini", "tox.ini", "noxfile.py",
                     "requirements*.txt", "constraints*.txt", "Pipfile", "Pipfile.lock", "poetry.lock", "uv.lock"],
    "git_timeout_s": 60,
}
DEFAULT_TEST_COMMAND = ["python", "-m", "pytest", "-x", "-q"]
FORMATS = ("json", "argv", "list")
_PATCH_PATH_RE = re.compile(r"^(?:\+\+\+|---) (?P<path>.+?)\s*$")
_DIFF_GIT_RE = re.compile(r"^diff --git a/(?P<a>.+?) b/(?P<b>.+?)\s*$")
_GIT_ESCAPES = {"a": "\a", "b": "\b", "t": "\t", "n": "\n", "v": "\v", "f": "\f", "r": "\r", '"': '"', "\\": "\\"}
_GIT_QUOTED_RE = re.compile(r'\\(?:([0-7]{3})|(.))')


def unquote_git_path(path: str) -> str:
    """Undo git's C-style quoting (``"caf\\303\\251.py"``) of non-ASCII or special path names."""
    if len(path) < 2 or not (path.startswith('"') and path.endswith('"')):
        return path
    raw = bytearray()
    pos = 0
    body = path[1:-1]
    for m in _GIT_QUOTED_RE.finditer(body):
        raw += body[pos:m.start()].encode("utf-8")
        raw += bytes([int(m[1], 8)]) if m[1] else _GIT_ESCAPES.get(m[2], m[2]).encode("utf-8")
        pos = m.end()
    raw += body[pos:].encode("utf-8")
    return raw.decode("utf-8", errors="replace")


def parse_patch_paths(text: str) -> list[str]:
    """Repo-relative paths touched by a unified/git diff (old and new names; /dev/null skipped).

    A ``---``/``+++`` pair counts only as adjacent header lines, so hunk lines that happen to
    start with ``--``/``++`` are never mistaken for file names.
    """
    lines = text.splitlines()
    paths: list[str] = []
    for i, line in enumerate(lines):
        m = _DIFF_GIT_RE.match(line)
        if m:
            paths.extend((m["a"], m["b"]))
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        prev = lines[i - 1] if i else ""
        is_header = (line.startswith("--- ") and nxt.startswith("+++ ")) or (
            line.startswith("+++ ") and prev.startswith("--- "))
        m = _PATCH_PATH_RE.match(line) if is_header else None
        if m:
            path = unquote_git_path(m["path"].split("\t", 1)[0])
            if path != "/dev/null":
                paths.append(path[2:] if path.startswith(("a/", "b/")) else path)
    return list(dict.fromkeys(paths))


def _read_run(run_dir: Path) -> tuple[list[str], Path | None]:
    """Changed paths from ``<run>/diff.patch`` and the repo recorded in ``summary.json``."""
    if not run_dir.is_dir():
        raise ValueError(f"--run {run_dir} is not a directory")
    patch = run_dir / "diff.patch"
    if not patch.is_file():
        raise ValueError(f"--run {run_dir} has no diff.patch")
    repo: Path | None = None
    summary = run_dir / "summary.json"
    if summary.is_file():
        try:
            recorded = json.loads(summary.read_text(encoding="utf-8")).get("repo")
        except (json.JSONDecodeError, UnicodeDecodeError, AttributeError) as e:
            raise ValueError(f"{summary} is not a JSON object: {e}") from e
        repo = Path(recorded) if isinstance(recorded, str) and recorded else None
    return parse_patch_paths(patch.read_text(encoding="utf-8", errors="replace")), repo


def _git_lines(guard: Any, repo: Path, argv: list[str], timeout: float) -> list[str]:
    proc = guard.run(argv, cwd=repo, timeout=timeout)
    if proc.returncode != 0:
        from ariadne.guard.policy import redact

        first = (proc.stderr.strip().splitlines() or [""])[0]
        raise RuntimeError(f"{' '.join(argv[:3])} failed ({proc.returncode}): {redact(first)[:300]}")
    return [unquote_git_path(line.strip()) for line in proc.stdout.splitlines() if line.strip()]


def git_changed(repo: Path, cfg: dict[str, Any], base: str, timeout: float) -> list[str]:
    """``git diff --name-only <base>`` plus untracked files, through the guard."""
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    if base.startswith("-"):
        raise ValueError(f"--base {base!r} must be a git revision, not an option")
    log = EventLog(None)
    sie = SIE(cfg, log, mode="offline")
    try:
        guard = Guard(cfg, sie, log, repo=repo)
        changed = _git_lines(guard, repo, ["git", "diff", "--name-only", base], timeout)
        changed += _git_lines(guard, repo, ["git", "ls-files", "--others", "--exclude-standard"], timeout)
    finally:
        sie.close()
    return list(dict.fromkeys(changed))


def _read_files_arg(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        if value == "-":
            out.extend(line.strip() for line in sys.stdin if line.strip())
        else:
            out.extend(v.strip() for v in value.split(",") if v.strip())
    return out


def normalise(repo: Path, raw: list[str]) -> tuple[list[str], list[str]]:
    """(repo-relative POSIX paths, inputs that are outside the repo)."""
    root = repo.resolve()
    inside: list[str] = []
    outside: list[str] = []
    for item in raw:
        p = Path(item)
        full = (p if p.is_absolute() else root / p).resolve()
        if full == root or root not in full.parents:
            outside.append(item)
        else:
            inside.append(full.relative_to(root).as_posix())
    return list(dict.fromkeys(inside)), outside


def _matches_any(rel: str, patterns: list[str]) -> bool:
    name = PurePosixPath(rel).name
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(rel, p) for p in patterns)


def build_pytest_argv(cfg: dict[str, Any], tests: list[str], run_all: bool) -> list[str] | None:
    """Configured ``act.test_command`` with the selected test paths appended (None: nothing to run)."""
    from ariadne.act.runner import _resolve_interpreter

    base = [str(a) for a in ((cfg.get("act") or {}).get("test_command") or DEFAULT_TEST_COMMAND)]
    base = _resolve_interpreter(base, cfg)
    if run_all:
        return base
    return [*base, *tests] if tests else None


def select(repo: Path, changed: list[str], fcfg: dict[str, Any], *, max_depth: int | None,
           ignore_global: bool) -> dict[str, Any]:
    """Affected tests for repo-relative ``changed`` paths (pure analysis, no I/O beyond reading)."""
    from ariadne.features._affected_tests_graph import DEFAULT_EXCLUDE_DIRS, build_graph, is_test_file, reverse_reach

    patterns = list(fcfg["test_patterns"])
    changed_py = [c for c in changed if c.endswith(".py")]
    deleted_py = {c for c in changed_py if not (repo / c).is_file()}
    graph = build_graph(repo, source_roots=list(fcfg["source_roots"]),
                        exclude_dirs=[*DEFAULT_EXCLUDE_DIRS, *fcfg["exclude_dirs"]],
                        test_patterns=patterns, extra_files=deleted_py)
    reached = reverse_reach(graph, changed_py, max_depth)
    tests = sorted((f for f in reached if is_test_file(f, patterns) and f not in deleted_py),
                   key=lambda f: (reached[f].depth, f))
    reaching: set[str] = set()
    for t in tests:
        reaching.update(reached[t].via)
    global_changes = [] if ignore_global else [c for c in changed if _matches_any(c, list(fcfg["global_files"]))]
    all_tests = [f for f in graph.files if is_test_file(f, patterns) and f not in deleted_py]
    return {
        "changed": changed,
        "changed_python": changed_py,
        "deleted_python": sorted(deleted_py),
        "non_python": [c for c in changed if not c.endswith(".py")],
        "global_changes": global_changes,
        "run_all": bool(global_changes),
        "n_test_files": len(all_tests),
        "n_affected": len(tests),
        "affected_tests": [{"path": t, "depth": reached[t].depth, "via": list(reached[t].via)} for t in tests],
        "untested_changes": [c for c in changed_py if c not in reaching and not is_test_file(c, patterns)],
        "graph": {"n_python_files": len(graph.files), "n_edges": graph.n_edges, "parse_errors": graph.parse_errors},
    }


def _resolve_repo(args: argparse.Namespace, run_repo: Path | None) -> Path:
    repo = args.repo or run_repo
    if repo is None:
        raise ValueError("give --repo (or a --run whose summary.json records the repo)")
    if not repo.is_dir():
        raise ValueError(f"repo {repo} is not a directory")
    return repo.resolve()


def _collect_changes(args: argparse.Namespace, cfg: dict[str, Any], fcfg: dict[str, Any]) -> tuple[Path, list[str], list[str]]:
    raw: list[str] = []
    sources: list[str] = []
    run_repo: Path | None = None
    if args.run:
        paths, run_repo = _read_run(args.run)
        raw += paths
        sources.append("run")
    if args.files:
        raw += _read_files_arg(args.files)
        sources.append("files")
    repo = _resolve_repo(args, run_repo)
    if args.git or not sources:
        raw += git_changed(repo, cfg, args.base, float(fcfg["git_timeout_s"]))
        sources.append("git")
    return repo, raw, sources


def _render(out: dict[str, Any], fmt: str) -> str:
    if fmt == "argv":
        return shlex.join(out["pytest_argv"]) if out["pytest_argv"] else ""
    if fmt == "list":
        return "\n".join(t["path"] for t in out["affected_tests"])
    return json.dumps(out, indent=2, default=str)


def cmd_affected_tests(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact

    if args.max_depth is not None and args.max_depth < 0:
        raise ValueError("--max-depth must be >= 0")
    cfg = _config(args)
    fcfg = feature_config(cfg, FEATURE["name"], DEFAULTS)
    repo, raw, sources = _collect_changes(args, cfg, fcfg)
    changed, outside = normalise(repo, raw)
    result = select(repo, changed, fcfg, max_depth=args.max_depth, ignore_global=args.ignore_global)
    tests = [t["path"] for t in result["affected_tests"]]
    argv = build_pytest_argv(cfg, tests, result["run_all"])
    out = {"repo": str(repo), "sources": sources, **result,
           "outside_repo": [redact(o) for o in outside],
           "pytest_argv": argv, "pytest_command": shlex.join(argv) if argv else None, "cwd": str(repo)}
    text = _render(out, args.format)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    if text:
        print(text)
    return 1 if args.strict and result["untested_changes"] else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("affected-tests", help="test files affected by changed files (import graph) + pytest argv",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="target repository (default: the --run's repo)")
    p.add_argument("--run", type=Path, default=None, help="run dir whose diff.patch lists the changed files")
    p.add_argument("--files", nargs="+", default=None, metavar="PATH",
                   help="changed files (repo-relative or absolute, comma lists ok; '-' reads stdin)")
    p.add_argument("--git", action="store_true",
                   help="also use `git diff --name-only BASE` + untracked files (default when no other source)")
    p.add_argument("--base", default="HEAD", help="git revision to diff against (default HEAD)")
    p.add_argument("--max-depth", type=int, default=None, help="max import hops from a change (default: unlimited)")
    p.add_argument("--ignore-global", action="store_true",
                   help="do not turn changes to global files (pyproject.toml, tox.ini...) into a full run")
    p.add_argument("--strict", action="store_true", help="exit 1 when a changed module is reached by no test")
    p.add_argument("--format", choices=FORMATS, default="json", help="json (default), argv (shell command) or list")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.set_defaults(func=cmd_affected_tests)
