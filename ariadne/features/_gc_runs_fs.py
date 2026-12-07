"""Filesystem helpers for ``ariadne gc``: symlink-safe sizing, containment checks and deletion.

Nothing here follows a symlink: sizes come from ``lstat`` over an ``os.walk`` that does not
descend into linked directories, and ``safe_rmtree`` refuses any path that is a symlink, is
the root itself, or does not resolve to a strict descendant of the root.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DirStats:
    """Total bytes, regular file count and newest mtime of a directory tree (links not followed)."""

    bytes: int
    files: int
    newest_mtime: float | None


def dir_stats(path: Path) -> DirStats:
    """Size of ``path`` without following symlinks; unreadable entries are skipped."""
    total = files = 0
    newest: float | None = None
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        for name in [*filenames, *dirnames]:
            try:
                st = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            newest = st.st_mtime if newest is None else max(newest, st.st_mtime)
            if name in filenames:
                total += st.st_size
                files += 1
    return DirStats(total, files, newest)


def human_size(n: int) -> str:
    """``1536`` -> ``'1.5 KiB'``."""
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def is_strictly_inside(path: Path, root: Path) -> bool:
    """True if ``path`` (resolved) is a proper descendant of ``root`` (resolved)."""
    try:
        real, base = path.resolve(), root.resolve()
    except OSError:
        return False
    return real != base and real.is_relative_to(base)


def deletion_refusal(path: Path, root: Path) -> str | None:
    """Why ``path`` must not be deleted under ``root``, or None when it is safe to remove."""
    if path.is_symlink():
        return "is a symlink"
    if not path.is_dir():
        return "not a directory"
    if not is_strictly_inside(path, root):
        return f"not strictly inside {root}"
    if path.resolve().parent != path.parent.resolve():
        return "resolves elsewhere"
    return None


def safe_rmtree(path: Path, root: Path) -> None:
    """Delete directory ``path`` after re-checking containment; raises OSError if refused."""
    reason = deletion_refusal(path, root)
    if reason:
        raise OSError(f"refusing to delete {path}: {reason}")
    if not shutil.rmtree.avoids_symlink_attacks:
        _check_no_dir_links(path)
    shutil.rmtree(path)


def _check_no_dir_links(path: Path) -> None:
    """On platforms where rmtree could be raced, refuse trees holding directory symlinks."""
    for dirpath, dirnames, _ in os.walk(path, followlinks=False):
        for name in dirnames:
            if os.path.islink(os.path.join(dirpath, name)):
                raise OSError(f"refusing to delete {path}: contains directory symlink {name!r}")
