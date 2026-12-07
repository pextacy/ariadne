"""Read-only git through the guard, for ``blame`` (and ``patch-split --git-check``).

Private helper (leading underscore: not loaded as a feature). Every git call goes through
:class:`ariadne.guard.policy.Guard` backed by an offline SIE, like ``hotspots`` does, so the deny
patterns, the dangerous-option checks, the safe git config (no hooks, no fsmonitor, no pager) and
the path rules all apply. The guard's configured allow-list has no ``git blame`` or
``git apply --check`` entry, so this module builds a guard whose allow-list is the configured one
plus *exactly* the read-only prefixes in :data:`READONLY_PREFIXES`; and before the guard is even
asked, :func:`run_git` refuses any argv that does not start with one of those prefixes. Nothing in
this module can commit, reset, checkout, apply, push or otherwise change a repository or a remote.
"""
from __future__ import annotations

import copy
import subprocess
from pathlib import Path
from typing import Any

# The only git invocations this helper will ever run (argv prefixes; all of them only read).
READONLY_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("git", "rev-parse"),
    ("git", "blame", "--porcelain"),
    ("git", "log", "-1", "--format=%ct"),
    ("git", "apply", "--check"),
)
# Options that would turn an otherwise read-only command into a writing one.
_WRITE_OPTIONS = ("--index", "--cached", "--3way", "-3", "--apply", "--reject", "--output", "--build-fake-ancestor",
                  "--intent-to-add", "-N")


class GitUnavailable(RuntimeError):
    """git cannot answer: not a work tree, git missing, blocked by the guard, timed out or failed."""


def readonly_guard(cfg: dict[str, Any], repo: Path) -> Any:
    """A Guard pinned to ``repo`` (offline SIE) whose allow-list adds only :data:`READONLY_PREFIXES`."""
    from ariadne.features._doctor_repo import make_guard

    local = copy.deepcopy(cfg or {})
    guard_cfg = local.setdefault("guard", {})
    allow = [list(map(str, p)) for p in guard_cfg.get("allow") or [] if p]
    for prefix in READONLY_PREFIXES:
        if list(prefix) not in allow:
            allow.append(list(prefix))
    guard_cfg["allow"] = allow
    return make_guard(local, repo)


def is_readonly(argv: list[str]) -> bool:
    """True when ``argv`` starts with a read-only prefix and carries no writing option."""
    if not any(tuple(argv[: len(p)]) == p for p in READONLY_PREFIXES):
        return False
    return not any(_is_write_option(a) for a in argv[2:])


def _is_write_option(arg: str) -> bool:
    """``arg`` is a writing option, also spelled as git's accepted unambiguous abbreviation (``--outp=f``)."""
    name = arg.split("=", 1)[0]
    if name in _WRITE_OPTIONS:
        return True
    return name.startswith("--") and len(name) > 2 and any(o.startswith(name) for o in _WRITE_OPTIONS)


def run_git(guard: Any, argv: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess:
    """Run a read-only git command through ``guard``; raises :class:`GitUnavailable` when it cannot run.

    A non-zero exit status is returned (not raised) so callers can read git's error message.
    """
    from ariadne.guard.policy import GuardBlocked, redact

    if not is_readonly(argv):
        raise GitUnavailable(f"refusing non read-only git command: {' '.join(argv[:3])}")
    try:
        return guard.run(argv, cwd=cwd, timeout=timeout)
    except GuardBlocked as e:
        raise GitUnavailable(f"guard blocked git: {redact(str(e))[:300]}") from e
    except subprocess.TimeoutExpired as e:
        raise GitUnavailable(f"git timed out after {timeout}s") from e
    except OSError as e:
        raise GitUnavailable(f"git could not run: {redact(str(e))[:300]}") from e


def work_tree_root(guard: Any, repo: Path, timeout: float) -> Path:
    """The top level of the git work tree holding ``repo``; GitUnavailable when it is not one."""
    proc = run_git(guard, ["git", "rev-parse", "--show-toplevel"], repo, timeout)
    top = (proc.stdout or "").strip()
    if proc.returncode != 0 or not top:
        raise GitUnavailable(f"{repo} is not inside a git work tree")
    return Path(top).resolve()


def commit_time(guard: Any, repo: Path, rev: str, timeout: float) -> int | None:
    """Committer time (unix seconds) of ``rev``; None when it cannot be read (e.g. no commits yet)."""
    proc = run_git(guard, ["git", "log", "-1", "--format=%ct", rev, "--"], repo, timeout)
    text = (proc.stdout or "").strip()
    return int(text) if proc.returncode == 0 and text.isdigit() else None


def is_shallow(guard: Any, repo: Path, timeout: float) -> bool:
    """True when the clone is shallow (blame then stops at a boundary commit)."""
    try:
        proc = run_git(guard, ["git", "rev-parse", "--is-shallow-repository"], repo, timeout)
    except GitUnavailable:
        return False
    return proc.returncode == 0 and (proc.stdout or "").strip() == "true"
