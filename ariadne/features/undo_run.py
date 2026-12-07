"""Undo a migration run in its target repo: put every file the run changed back as it was.

Sources, per file:

* **snapshots** - byte-exact copies taken before any edit: ``<run>/baseline/snapshots/sNNN``
  (the whole site set, taken before the first batch) and the per-batch
  ``<run>/snapshots/sNNN`` (see ``ariadne.act.workspace``). The earliest snapshot of a path
  is its pre-run content; a path listed under ``missing`` did not exist before the run.
* **patch** - ``<run>/diff.patch`` reverse-applied to the current file (strict, no fuzz),
  used when no snapshot covers a path (or with ``--strategy patch``).

``diff.patch`` also defines the *post-run state*. Before writing anything, every file is
checked against it: ``post-run`` (unchanged since the run, safe to undo),
``already-undone`` (already back at baseline, nothing to do), ``drifted`` (edited since the
run), ``unverifiable`` (binary, or no diff.patch to compare with) or ``unrestorable``
(no snapshot and the reverse patch does not apply). Drifted or unverifiable files make
the command refuse unless ``--force``; unrestorable files are always left alone.

Default is a dry run that prints the file list and the undo diff (current -> restored);
``--yes`` writes. Writing never runs git: the work branch is left in place (delete it
yourself). Restored ``.py`` files get their cached bytecode removed.

Usage::

    ariadne undo --run-dir runs/<run>                    # dry run: files + undo diff
    ariadne undo --run-dir runs/<run> --diff-out undo.patch --no-diff
    ariadne undo --run-dir runs/<run> --yes              # restore files
    ariadne undo --run-dir runs/<run> --yes --force      # even over files edited since the run
    ariadne undo --run-dir runs/<run> --only pkg/api.py --strategy patch --repo /path/to/clone

Exit codes: 0 ready (dry run) or undone, 1 refused or partially undone, 2 bad input.

Config (``features.undo``, optional): ``strategy`` (``auto`` | ``snapshots`` | ``patch``),
``max_diff_chars`` (undo diff kept in the JSON output; 0 = no limit).
"""
from __future__ import annotations

import argparse
import difflib
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import read_json as _read_json

FEATURE = {
    "name": "undo",
    "summary": "undo a migration run in the target repo from its baseline snapshots or diff.patch (dry run unless --yes)",
    "commands": ["undo"],
}

DEFAULTS: dict[str, Any] = {"strategy": "auto", "max_diff_chars": 200_000}
STRATEGIES = ("auto", "snapshots", "patch")
_UNKNOWN = object()  # expected post-run content that cannot be determined
_BLOCKING = ("drifted", "unverifiable")


@dataclass
class Baseline:
    """Pre-run content of one path: bytes, or None when the run created the file."""
    content: bytes | None
    source: Path | None  # snapshot file (for mode-preserving copy); None for missing paths
    snapshot: str        # e.g. "baseline/s001" or "s003"


@dataclass
class FileUndo:
    path: str
    desired: bytes | None | object  # content to restore (None = delete); _UNKNOWN = unrestorable
    expected: bytes | None | object  # post-run content; _UNKNOWN = cannot verify
    source: str
    current: bytes | None = None
    state: str = ""
    action: str = "none"
    reason: str = ""
    snapshot_file: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {"path": self.path, "action": self.action, "state": self.state, "source": self.source}
        if self.reason:
            out["reason"] = self.reason
        return out


@dataclass
class RunInfo:
    run_dir: Path
    repo: Path
    summary: dict[str, Any]
    patch_text: str | None
    baselines: dict[str, Baseline] = field(default_factory=dict)
    new_dirs: set[str] = field(default_factory=set)


def _snapshot_dirs(root: Path) -> list[Path]:
    dirs = [d for d in root.glob("s*") if d.is_dir() and d.name[1:].isdigit()]
    return sorted(dirs, key=lambda d: int(d.name[1:]))


def load_baselines(run_dir: Path) -> tuple[dict[str, Baseline], set[str]]:
    """Earliest snapshot of every path (pre-run baseline first, then per-batch snapshots)."""
    from ariadne.features._undo_run_patch import safe_rel

    baselines: dict[str, Baseline] = {}
    new_dirs: set[str] = set()
    for root, label in ((run_dir / "baseline" / "snapshots", "baseline/"), (run_dir / "snapshots", "")):
        for snap in _snapshot_dirs(root):
            manifest_path = snap / "manifest.json"
            if not manifest_path.is_file():
                continue
            manifest = _read_json(manifest_path)
            if not isinstance(manifest, dict):
                raise ValueError(f"{manifest_path} must be a JSON object")
            name = label + snap.name
            for rel in map(safe_rel, manifest.get("existing", [])):
                src = snap / "files" / rel
                if rel not in baselines:
                    if not src.is_file():
                        raise ValueError(f"snapshot {name} lists {rel} but {src} is missing")
                    baselines[rel] = Baseline(src.read_bytes(), src, name)
            for rel in map(safe_rel, manifest.get("missing", [])):
                baselines.setdefault(rel, Baseline(None, None, name))
            new_dirs.update(map(safe_rel, manifest.get("new_dirs", [])))
    return baselines, new_dirs


def load_run(run_dir: Path, repo: Path | None) -> RunInfo:
    """Read a run directory; ``repo`` overrides the summary's target repo."""
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise ValueError(f"run dir {run_dir} is not a directory")
    summary_path = run_dir / "summary.json"
    summary = _read_json(summary_path) if summary_path.is_file() else {}
    if not isinstance(summary, dict):
        raise ValueError(f"{summary_path} must be a JSON object")
    if summary.get("dry_run"):
        raise ValueError(f"{run_dir} is a dry run (plan only); it changed nothing in the repo")
    target = repo or (Path(summary["repo"]) if summary.get("repo") else None)
    if target is None:
        raise ValueError(f"{run_dir} has no summary.json naming the target repo; pass --repo")
    target = Path(target).expanduser().resolve()
    if not target.is_dir():
        raise ValueError(f"target repo {target} is not a directory")
    patch_path = run_dir / "diff.patch"
    patch_text = patch_path.read_text(encoding="utf-8", errors="surrogateescape") if patch_path.is_file() else None
    baselines, new_dirs = load_baselines(run_dir)
    return RunInfo(run_dir, target, summary, patch_text, baselines, new_dirs)


def current_branch(repo: Path) -> str | None:
    """Branch checked out in ``repo`` (read from .git/HEAD, no git process); None if unknown."""
    head = repo / ".git" / "HEAD"
    try:
        text = head.read_text().strip()
    except OSError:
        return None
    return text.removeprefix("ref: refs/heads/") if text.startswith("ref: ") else f"(detached {text[:12]})"


def _target(repo: Path, rel: str) -> Path:
    path = repo / rel
    if path.is_symlink() or repo not in path.resolve().parents:
        raise ValueError(f"refusing to touch {rel}: it is a symlink or resolves outside {repo}")
    return path


def _read(repo: Path, rel: str) -> bytes | None:
    path = _target(repo, rel)
    if path.is_dir():
        raise ValueError(f"cannot undo {rel}: it is a directory in {repo}")
    return path.read_bytes() if path.is_file() else None


def _base_for(info: RunInfo, rel: str | None, strategy: str) -> Baseline | None:
    if rel is None or strategy == "patch":
        return None
    return info.baselines.get(rel)


def _entries_for(info: RunInfo, fp: Any, strategy: str) -> list[FileUndo]:
    """Undo entries for one file of diff.patch (two for a rename)."""
    from ariadne.features._undo_run_patch import PatchError, apply_hunks, decode, encode

    a, b = fp.old_path, fp.new_path
    snap = _base_for(info, a, strategy)
    if strategy == "snapshots" and a is not None and snap is None:
        raise ValueError(f"--strategy snapshots: no snapshot covers {a}")
    base: bytes | None | object = None if a is None else _UNKNOWN
    post: bytes | None | object = None if b is None else _UNKNOWN
    source, reason, snap_file = "patch", "", None
    if a is not None and snap is not None:
        base, source, snap_file = snap.content, f"snapshot {snap.snapshot}", snap.source
    if fp.binary:
        reason = "binary diff: post-run state cannot be verified"
        if snap is None and a is not None:
            reason = "binary diff and no snapshot: cannot restore"
    elif b is not None and base is not _UNKNOWN:
        try:
            post = encode(apply_hunks(None if base is None else decode(base), fp.hunks))
        except PatchError as e:
            reason = f"snapshot does not match diff.patch ({e}); cannot verify"
    elif a is not None:
        current = _read(info.repo, b) if b is not None else None
        try:
            base = encode(apply_hunks(None if current is None else decode(current), fp.hunks, reverse=True))
            post = current
        except PatchError as e:
            reason = f"reverse patch does not apply ({e})"
    if a == b:
        return [FileUndo(a, base, post, source, reason=reason, snapshot_file=snap_file)]
    entries = []
    if b is not None:
        entries.append(FileUndo(b, None, post, source, reason=reason))
    if a is not None:
        entries.append(FileUndo(a, base, None, source, reason=reason, snapshot_file=snap_file))
    return entries


def _entries_without_patch(info: RunInfo) -> list[FileUndo]:
    """No diff.patch: every snapshotted path (unchanged ones classify as already-undone)."""
    entries = []
    for rel, snap in sorted(info.baselines.items()):
        entries.append(FileUndo(rel, snap.content, _UNKNOWN, f"snapshot {snap.snapshot}",
                                reason="no diff.patch: post-run state cannot be verified", snapshot_file=snap.source))
    return entries


def _classify(entry: FileUndo, repo: Path) -> None:
    entry.current = _read(repo, entry.path)
    if entry.desired is _UNKNOWN:
        entry.state = "unrestorable"
    elif entry.current == entry.desired:
        entry.state, entry.reason = "already-undone", ""
    elif entry.expected is _UNKNOWN:
        entry.state = "unverifiable"
    elif entry.current == entry.expected:
        entry.state = "post-run"
    else:
        entry.state = "drifted"
        entry.reason = entry.reason or "file changed since the run"
    if entry.state in ("unrestorable", "already-undone"):
        return
    if entry.desired is None:
        entry.action = "delete" if entry.current is not None else "none"
    else:
        entry.action = "create" if entry.current is None else "restore"


def plan_undo(info: RunInfo, strategy: str = "auto", only: list[str] | None = None) -> list[FileUndo]:
    """Classify every file the run changed; nothing is written."""
    from ariadne.features._undo_run_patch import PatchError, parse_patch, safe_rel

    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}, got {strategy!r}")
    if info.patch_text is None:
        if strategy == "patch" or not info.baselines:
            raise ValueError(f"{info.run_dir} has no diff.patch" + ("" if info.baselines else " and no snapshots")
                             + "; nothing to undo from")
        entries = _entries_without_patch(info)
    else:
        try:
            patches = parse_patch(info.patch_text)
        except PatchError as e:
            raise ValueError(f"{info.run_dir / 'diff.patch'}: {e}") from e
        entries = [e for fp in patches for e in _entries_for(info, fp, strategy)]
    if only:
        wanted = {safe_rel(p) for p in only}
        unknown = wanted - {e.path for e in entries}
        if unknown:
            raise ValueError(f"--only path(s) not changed by this run: {', '.join(sorted(unknown))}")
        entries = [e for e in entries if e.path in wanted]
    seen: dict[str, FileUndo] = {}
    for entry in entries:
        if entry.path in seen:
            raise ValueError(f"diff.patch changes {entry.path} more than once")
        seen[entry.path] = entry
        _classify(entry, info.repo)
    return sorted(entries, key=lambda e: e.path)


def _text_lines(raw: bytes | None) -> list[str]:
    from ariadne.features._undo_run_patch import split_lines

    return split_lines(raw.decode("utf-8", "replace")) if raw else []


def undo_diff(entries: list[FileUndo]) -> str:
    """Unified diff from the current files to what ``--yes`` would write."""
    parts: list[str] = []
    for e in entries:
        if e.action == "none" or e.desired is _UNKNOWN:
            continue
        desired = e.desired if isinstance(e.desired, bytes) else None
        a = f"a/{e.path}" if e.current is not None else "/dev/null"
        b = f"b/{e.path}" if desired is not None else "/dev/null"
        if b"\0" in (e.current or b"") + (desired or b""):
            parts.append(f"Binary files {a} and {b} differ\n")
            continue
        for line in difflib.unified_diff(_text_lines(e.current), _text_lines(desired), fromfile=a, tofile=b):
            parts.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(parts)


def _write_atomic(path: Path, content: bytes, mode_from: Path | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".undo", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
        ref = mode_from if mode_from is not None and mode_from.is_file() else path if path.is_file() else None
        if ref is not None:
            shutil.copymode(ref, tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _drop_bytecode(path: Path) -> None:
    if path.suffix == ".py":
        for pyc in (path.parent / "__pycache__").glob(f"{path.stem}.*.pyc"):
            pyc.unlink(missing_ok=True)


def _prune_dirs(repo: Path, new_dirs: set[str]) -> list[str]:
    """Remove now-empty directories the run created, deepest first."""
    removed = []
    for rel in sorted(new_dirs, key=lambda r: r.count("/"), reverse=True):
        d = repo / rel
        if d.is_dir() and not d.is_symlink() and repo in d.resolve().parents and not any(d.iterdir()):
            d.rmdir()
            removed.append(rel)
    return removed


def apply_undo(info: RunInfo, entries: list[FileUndo]) -> tuple[list[str], list[str]]:
    """Write every actionable entry; returns (paths written, paths whose read-back failed)."""
    written: list[str] = []
    failed: list[str] = []
    for e in entries:
        if e.action == "none" or e.state == "unrestorable":
            continue
        path = _target(info.repo, e.path)
        if e.desired is None:
            path.unlink(missing_ok=True)
        else:
            assert isinstance(e.desired, bytes)
            _write_atomic(path, e.desired, e.snapshot_file)
        _drop_bytecode(path)
        written.append(e.path)
        if _read(info.repo, e.path) != e.desired:
            failed.append(e.path)
    _prune_dirs(info.repo, info.new_dirs)
    return written, failed


def _counts(entries: list[FileUndo], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in entries:
        out[getattr(e, key)] = out.get(getattr(e, key), 0) + 1
    return out


def _warnings(info: RunInfo, entries: list[FileUndo]) -> list[str]:
    warnings = []
    run_branch = info.summary.get("branch")
    here = current_branch(info.repo)
    if run_branch and here and here != run_branch:
        warnings.append(f"repo is on {here!r}, the run worked on {run_branch!r}")
    if info.patch_text is not None and not any(e.source.startswith("snapshot") for e in entries) and entries:
        warnings.append("no snapshots used: drift is only detected inside the patched hunks")
    if run_branch:
        warnings.append(f"work branch {run_branch!r} is not deleted; remove it with git yourself when done")
    return warnings


def cmd_undo(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact

    conf = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    strategy = args.strategy or conf["strategy"]
    info = load_run(args.run_dir, args.repo)
    entries = plan_undo(info, strategy, args.only)
    blocked = [e.path for e in entries if e.state in _BLOCKING]
    unrestorable = [e.path for e in entries if e.state == "unrestorable"]
    refused = bool(blocked) and not args.force
    diff = redact(undo_diff(entries))
    out: dict[str, Any] = {
        "run_dir": str(info.run_dir), "repo": str(info.repo), "strategy": strategy,
        "run_branch": info.summary.get("branch"), "current_branch": current_branch(info.repo),
        "dry_run": not args.yes, "force": args.force,
        "n_files": len(entries), "actions": _counts(entries, "action"), "states": _counts(entries, "state"),
        "files": [e.to_dict() for e in entries],
        "blocked": blocked, "unrestorable": unrestorable, "refused": refused,
        "written": [], "verify_failed": [], "warnings": _warnings(info, entries),
    }
    if refused:
        out["warnings"].insert(0, f"{len(blocked)} file(s) drifted or unverifiable; nothing written "
                                  "(re-run with --force to overwrite them)")
    if args.diff_out:
        args.diff_out.parent.mkdir(parents=True, exist_ok=True)
        args.diff_out.write_text(diff, encoding="utf-8")
        out["diff_file"] = str(args.diff_out)
    if not args.no_diff:
        limit = int(conf["max_diff_chars"] or 0)
        out["diff_truncated"] = bool(limit) and len(diff) > limit
        out["diff"] = diff[:limit] if limit else diff
    if args.yes and not refused:
        out["written"], out["verify_failed"] = apply_undo(info, entries)
    _emit(out)
    return 1 if refused or unrestorable or out["verify_failed"] else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("undo", help="undo a migration run in its target repo (dry run unless --yes)")
    _common(p, repo=False, spec=False)
    p.add_argument("--run-dir", type=Path, required=True, help="the run directory (runs/<spec>-<timestamp>)")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the repo in summary.json)")
    p.add_argument("--yes", action="store_true", help="write the restored files (default: dry run)")
    p.add_argument("--force", action="store_true", help="undo even files that changed since the run")
    p.add_argument("--strategy", choices=STRATEGIES, default=None,
                   help="auto: snapshots, else reverse patch (default); snapshots/patch: only that source")
    p.add_argument("--only", action="append", metavar="PATH", help="undo only this repo-relative path (repeatable)")
    p.add_argument("--diff-out", type=Path, default=None, help="also write the undo diff to this file")
    p.add_argument("--no-diff", action="store_true", help="leave the undo diff out of the JSON output")
    p.set_defaults(func=cmd_undo)
