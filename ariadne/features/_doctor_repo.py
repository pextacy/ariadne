"""Target-repo checks for ``ariadne doctor --repo``: directory, git state, test command.

Commands that run inside the target (``git status``) go through
:class:`ariadne.guard.policy.Guard` with an offline SIE, exactly like a migration would.
The test command is resolved and screened by the guard, never executed.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ariadne.features._doctor_checks import FAIL, OK, SKIP, WARN, Check, TEST_FILE_SCAN_LIMIT


def make_guard(cfg: dict[str, Any], repo: Path) -> Any:
    """A Guard pinned to ``repo`` backed by an offline SIE (no network)."""
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    log = EventLog(None)
    return Guard(cfg, SIE(cfg, log, mode="offline"), log, repo=repo)


def check_repo_dir(repo: Path) -> Check:
    data = {"path": str(repo)}
    if not repo.exists():
        return Check("repo", FAIL, f"{repo} does not exist", "pass --repo <path to a clone>", data)
    if not repo.is_dir():
        return Check("repo", FAIL, f"{repo} is not a directory", "pass --repo <path to a clone>", data)
    if not os.access(repo, os.R_OK | os.W_OK | os.X_OK):
        return Check("repo", FAIL, f"{repo} is not readable and writable", "fix permissions on the clone", data)
    return Check("repo", OK, f"{repo} is a writable directory", data=data)


def git_status(guard: Any, repo: Path, timeout_s: float) -> subprocess.CompletedProcess:
    """``git status --porcelain --untracked-files=no`` in ``repo`` through the guard."""
    return guard.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, timeout=timeout_s)


def check_repo_git(cfg: dict[str, Any], repo: Path, git_ok: bool, timeout_s: float) -> Check:
    from ariadne.guard.policy import redact

    if not (repo / ".git").exists():
        return Check("repo:git", WARN, "not a git repository; changes are tracked by file snapshots only",
                     "clone the target with git to get a work branch and a git diff", {"git": False})
    if not git_ok:
        return Check("repo:git", FAIL, "target is a git repo but git is not available",
                     "install git (see the git check)", {"git": True})
    try:
        proc = git_status(make_guard(cfg, repo), repo, timeout_s)
    except subprocess.TimeoutExpired:
        return Check("repo:git", WARN, f"git status timed out after {timeout_s}s", "check the repo for a stuck lock",
                     {"git": True})
    except Exception as e:  # GuardBlocked or OSError
        return Check("repo:git", FAIL, f"git status could not run: {redact(str(e))[:300]}",
                     "check guard.allow contains ['git', 'status']", {"git": True})
    if proc.returncode != 0:
        err = redact((proc.stderr or proc.stdout or "").strip())[:300]
        return Check("repo:git", FAIL, f"git status failed (rc={proc.returncode}): {err}",
                     "fix the repository (e.g. `git status` by hand) before migrating", {"git": True})
    dirty = [ln[3:] for ln in (proc.stdout or "").splitlines() if ln.strip()]
    data = {"git": True, "dirty": [redact(d) for d in dirty[:20]], "n_dirty": len(dirty)}
    if dirty:
        return Check("repo:git", WARN, f"{len(dirty)} tracked file(s) modified; `ariadne migrate` will refuse to start",
                     "commit, stash or discard the changes in the target first", data)
    return Check("repo:git", OK, "git repository with a clean tracked tree", data=data)


def resolve_executable(arg0: str, repo: Path) -> str | None:
    """Absolute path of the program ``arg0`` would run, or None if it does not resolve."""
    expanded = os.path.expanduser(arg0)
    if os.sep in expanded or "/" in expanded:
        full = Path(expanded) if os.path.isabs(expanded) else repo / expanded
        return str(full) if full.is_file() and os.access(full, os.X_OK) else None
    return shutil.which(expanded)


def _module_importable_here(argv: list[str], module: str) -> bool | None:
    """For ``<this python> -m <module>``: whether this interpreter can import it; None if not decidable."""
    if len(argv) < 3 or argv[1] != "-m" or argv[2] != module:
        return None
    try:
        same = Path(argv[0]).resolve() == Path(sys.executable).resolve()
    except OSError:
        return None
    return importlib.util.find_spec(module) is not None if same else None


def _count_test_files(repo: Path, exclude: set[str]) -> int:
    n, seen = 0, 0
    for _root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in exclude and not d.startswith(".")]
        for f in files:
            seen += 1
            if f.endswith(".py") and (f.startswith("test_") or f.endswith("_test.py")):
                n += 1
            if seen >= TEST_FILE_SCAN_LIMIT:
                return n
    return n


def check_test_command(cfg: dict[str, Any], repo: Path) -> Check:
    from ariadne.act.runner import _build_argv
    from ariadne.guard.policy import redact

    try:
        argv = _build_argv(cfg, None, False)
    except Exception as e:
        return Check("repo:tests", FAIL, f"cannot build the test command: {redact(str(e))}",
                     "set act.test_command to a list such as ['python', '-m', 'pytest', '-q']")
    shown = redact(" ".join(argv))
    exe = resolve_executable(argv[0], repo)
    data: dict[str, Any] = {"argv": shown, "executable": exe}
    if exe is None:
        return Check("repo:tests", FAIL, f"test program {argv[0]!r} not found",
                     "set act.python or act.test_command to an existing interpreter", data)
    decision = make_guard(cfg, repo).check_command(argv, cwd=repo)
    data["guard"] = decision.to_dict()
    if not decision.allowed:
        return Check("repo:tests", FAIL, f"guard refuses the test command: {'; '.join(decision.reasons)}",
                     "use an allow-listed runner (python -m pytest) or a trusted interpreter", data)
    if _module_importable_here([exe, *argv[1:]], "pytest") is False:
        return Check("repo:tests", FAIL, f"pytest is not importable by {exe}",
                     f"{exe} -m pip install pytest, or point act.python at the target's venv", data)
    exclude = set(cfg.get("index", {}).get("exclude_dirs") or []) if isinstance(cfg.get("index"), dict) else set()
    n_tests = _count_test_files(repo, exclude)
    data["n_test_files"] = n_tests
    if n_tests == 0:
        return Check("repo:tests", WARN, f"`{shown}` resolves but no test_*.py files were found",
                     "without tests every batch is only checked for collection errors", data)
    return Check("repo:tests", OK, f"`{shown}` resolves to {exe}; {n_tests} test file(s)", data=data)


def check_repo(cfg: dict[str, Any], repo: Path | None, git_ok: bool, timeout_s: float) -> list[Check]:
    if repo is None:
        return [Check("repo", SKIP, "no --repo given; target checks skipped")]
    repo = repo.expanduser().resolve()
    first = check_repo_dir(repo)
    if first.status == FAIL:
        return [first]
    return [first, check_repo_git(cfg, repo, git_ok, timeout_s), check_test_command(cfg, repo)]
