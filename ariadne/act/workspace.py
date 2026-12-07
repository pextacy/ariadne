"""Work area in the TARGET repo: work branch, per-batch file snapshots, diff.

Snapshots are plain file copies under ``<run_dir>/snapshots/<token>/`` and do
not need git, so rollback works the same in git and non-git targets. Git is
only used (through the guard) to create the work branch and to produce the
diff when the target is a git repo.
"""
from __future__ import annotations

import difflib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Protocol

from ariadne.core.log import NULL_LOG, EventLog

_GIT_TIMEOUT_S = 60


def _text(out: str | bytes | None) -> str:
    if isinstance(out, bytes):
        return out.decode("utf-8", "replace")
    return out or ""


class WorkspaceError(Exception):
    """A workspace operation failed (git branch creation, unknown snapshot token, bad path)."""


class CommandGuard(Protocol):
    def run(self, argv: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess: ...


class Workspace:
    """Branch, snapshot/restore and diff for one migration run in ``repo``.

    ``run_dir`` holds the snapshots; it defaults to the event log's directory,
    or a fresh temporary directory when the log is not file-backed.
    """

    def __init__(self, repo: Path, guard: CommandGuard, log: EventLog = NULL_LOG, run_dir: Path | None = None):
        self.repo = Path(repo).resolve()
        if not self.repo.is_dir():
            raise WorkspaceError(f"target repo {self.repo} is not a directory")
        self.guard = guard
        self.log = log
        if run_dir is None:
            run_dir = log.path.parent if log.path is not None else Path(tempfile.mkdtemp(prefix="ariadne-ws-"))
        self.snapshot_root = Path(run_dir) / "snapshots"
        self.is_git = (self.repo / ".git").exists()
        self.branch: str | None = None
        # Untracked files present when start() ran; files untracked later were created by the run.
        self._untracked_at_start: set[str] | None = None
        # First snapshot of each path since start: the baseline for the non-git diff (None = did not exist).
        self._baseline: dict[str, bytes | None] = {}

    def _git(self, argv: list[str]) -> subprocess.CompletedProcess:
        try:
            return self.guard.run(argv, cwd=self.repo, timeout=_GIT_TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            raise WorkspaceError(f"{' '.join(argv)} timed out after {_GIT_TIMEOUT_S}s in {self.repo}") from exc

    def _untracked(self) -> set[str]:
        proc = self._git(["git", "ls-files", "--others", "--exclude-standard", "-z"])
        if proc.returncode != 0:
            raise WorkspaceError(f"git ls-files failed in {self.repo} (rc={proc.returncode}): {_text(proc.stderr).strip()}")
        return {p for p in _text(proc.stdout).split("\0") if p}

    def start(self, branch: str) -> str | None:
        """Create and switch to ``branch`` in a git target; return it, or None when the target is not git."""
        if not self.is_git:
            self.log.event("act.workspace.start", repo=str(self.repo), git=False, branch=None)
            return None
        status = self._git(["git", "status", "--porcelain", "--untracked-files=no"])
        if status.returncode != 0:
            raise WorkspaceError(f"git status failed in {self.repo} (rc={status.returncode}): "
                                 f"{_text(status.stderr).strip()}")
        dirty = [ln[3:] for ln in _text(status.stdout).splitlines() if ln.strip()]
        if dirty:
            self.log.event("act.workspace.start_refused", repo=str(self.repo), branch=branch, dirty=dirty[:50])
            raise WorkspaceError(
                f"target {self.repo} has uncommitted changes to tracked files ({', '.join(dirty[:10])}"
                f"{' ...' if len(dirty) > 10 else ''}); a new run would build on them. Commit, stash or "
                "discard them in the target first")
        proc = self._git(["git", "checkout", "-b", branch])
        if proc.returncode != 0:
            err = (_text(proc.stderr) or _text(proc.stdout)).strip()
            self.log.event("act.workspace.start_failed", repo=str(self.repo), branch=branch, returncode=proc.returncode, stderr=err[:500])
            raise WorkspaceError(f"git checkout -b {branch} failed in {self.repo} (rc={proc.returncode}): {err}")
        self.branch = branch
        self._untracked_at_start = self._untracked()
        self.log.event("act.workspace.start", repo=str(self.repo), git=True, branch=branch)
        return branch

    def _rel(self, path: str | Path) -> str:
        p = Path(path)
        full = (p if p.is_absolute() else self.repo / p).resolve()
        if self.repo not in full.parents:
            raise WorkspaceError(f"path {path!s} is outside the target repo {self.repo}")
        return full.relative_to(self.repo).as_posix()

    def snapshot(self, paths: Iterable[str | Path]) -> str:
        """Copy the files a batch will touch; return a token for ``restore``.

        Paths are repo-relative (or absolute inside the repo). Paths that do not
        exist yet are recorded so ``restore`` deletes them if the batch creates them.
        """
        rels = sorted({self._rel(p) for p in paths})
        dest = self._new_snapshot_dir()
        token = dest.name
        files_dir = dest / "files"
        files_dir.mkdir()
        existing: list[str] = []
        missing: list[str] = []
        new_dirs: set[str] = set()
        for rel in rels:
            src = self.repo / rel
            if src.is_file():
                (files_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, files_dir / rel)
                existing.append(rel)
                self._baseline.setdefault(rel, src.read_bytes())
            elif src.exists():
                raise WorkspaceError(f"cannot snapshot {rel}: not a regular file")
            else:
                missing.append(rel)
                self._baseline.setdefault(rel, None)
                parent = src.parent
                while parent != self.repo and not parent.exists():
                    new_dirs.add(parent.relative_to(self.repo).as_posix())
                    parent = parent.parent
        manifest = {"existing": existing, "missing": missing, "new_dirs": sorted(new_dirs)}
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
        self.log.event("act.workspace.snapshot", snapshot_id=token, files=existing, created_if_any=missing)
        return token

    def _new_snapshot_dir(self) -> Path:
        """Claim the next free ``sNNN`` directory; free across Workspaces sharing one run dir."""
        self.snapshot_root.mkdir(parents=True, exist_ok=True)
        n = 1 + max((int(d.name[1:]) for d in self.snapshot_root.glob("s[0-9][0-9][0-9]*") if d.name[1:].isdigit()), default=0)
        while True:
            dest = self.snapshot_root / f"s{n:03d}"
            try:
                dest.mkdir()
                return dest
            except FileExistsError:
                n += 1

    def restore(self, token: str) -> list[str]:
        """Put every snapshotted file back byte-for-byte and delete files that did not exist; return paths touched."""
        dest = self.snapshot_root / token
        manifest_path = dest / "manifest.json"
        if not manifest_path.is_file():
            raise WorkspaceError(f"unknown snapshot token {token!r} (no {manifest_path})")
        manifest = json.loads(manifest_path.read_text())
        touched: list[str] = []
        # One file that cannot be put back must not leave the rest of the batch on disk:
        # restore everything possible, then report every failure.
        errors: list[str] = []
        for rel in manifest["existing"]:
            target = self.repo / rel
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest / "files" / rel, target)
                touched.append(rel)
            except OSError as exc:
                errors.append(f"{rel}: {exc}")
        for rel in manifest["missing"]:
            target = self.repo / rel
            if target.is_file() or target.is_symlink():
                try:
                    target.unlink()
                    touched.append(rel)
                except OSError as exc:
                    errors.append(f"{rel}: {exc}")
        # Directories the batch created for new files, deepest first; only removed while empty.
        for rel in sorted(manifest.get("new_dirs", []), key=lambda r: r.count("/"), reverse=True):
            d = self.repo / rel
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        self.log.event("act.workspace.restore", snapshot_id=token, files=touched, errors=errors)
        if errors:
            raise WorkspaceError(f"snapshot {token} only partly restored; could not restore: {'; '.join(errors)}")
        return touched

    def include_baseline(self, other: Workspace) -> None:
        """Adopt ``other``'s pre-run file states for paths this workspace never snapshotted, so
        ``diff`` also covers files only ``other`` saw (e.g. files a batch edited that hold no site)."""
        for rel, raw in other._baseline.items():
            self._baseline.setdefault(rel, raw)

    def diff(self) -> str:
        """Unified diff of the work done so far.

        Git target: ``git diff`` plus untracked files the run created or changed
        (git does not show them; "created" needs ``start`` or a snapshot). Otherwise: difflib against the
        snapshot baselines, so only snapshotted paths appear.
        """
        if self.is_git:
            proc = self._git(["git", "diff", "--no-color", "--no-ext-diff"])
            if proc.returncode != 0:
                raise WorkspaceError(f"git diff failed in {self.repo} (rc={proc.returncode}): {_text(proc.stderr).strip()}")
            untracked = self._untracked()
            if self._untracked_at_start is not None:
                for rel in untracked - self._untracked_at_start:
                    self._baseline.setdefault(rel, None)
            # git diff misses untracked files: diff those (new or snapshotted-while-untracked) with difflib.
            extra = [rel for rel, raw in self._baseline.items() if raw is None or rel in untracked]
            return _text(proc.stdout) + self._difflib(extra)
        return self._difflib(list(self._baseline))

    def _difflib(self, rels: list[str]) -> str:
        parts: list[str] = []
        for rel in sorted(rels):
            before_raw = self._baseline[rel]
            target = self.repo / rel
            after_raw = target.read_bytes() if target.is_file() else None
            if before_raw == after_raw:
                continue
            before = before_raw.decode("utf-8", "replace").splitlines(keepends=True) if before_raw is not None else []
            after = after_raw.decode("utf-8", "replace").splitlines(keepends=True) if after_raw is not None else []
            a = f"a/{rel}" if before_raw is not None else "/dev/null"
            b = f"b/{rel}" if after_raw is not None else "/dev/null"
            for line in difflib.unified_diff(before, after, fromfile=a, tofile=b):
                parts.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
        return "".join(parts)
