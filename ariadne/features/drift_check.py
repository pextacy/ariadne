"""Drift check: has the target repo changed since a migration run?

For every file the run touched (each file in ``diff.patch`` plus every file the run
snapshotted), the current file is compared with the run's **post-run state** by sha256 and
a line diff. The post-run state is rebuilt from the pre-run snapshots
(``<run>/baseline/snapshots``, ``<run>/snapshots``) with ``diff.patch`` applied forward; a
file no snapshot covers is checked by applying ``diff.patch`` to the current file (reverse
applies: still post-run; forward applies: back at baseline). A snapshotted file that is not
in ``diff.patch`` (its batch was rolled back) should still be at its baseline.

States:

* ``unchanged``             identical to the post-run state;
* ``modified-after-run``    edited since the run (the line diff says how much);
* ``reverted-to-baseline``  back at its pre-run content (undone, or the edit was dropped);
* ``missing``               the run left the file in place but it is gone now;
* ``unverifiable``          binary diff, or no snapshot and the patch does not apply either way.

Run it before ``ariadne undo`` (undo refuses drifted files) or ``ariadne apply``. Read-only:
nothing in the repo or the run directory is written. Printed paths and diffs are redacted.

Usage::

    ariadne drift --run-dir runs/offline-migrate-final
    ariadne drift --run-dir RUN --repo /path/to/clone --only pkg/api.py --diff
    ariadne drift --run-dir RUN --strict      # unverifiable files count as drift too

Exit codes: 0 no drift, 1 drift found (or, with ``--strict``, a file could not be verified),
2 bad input.

Config (``features.drift``, optional): ``max_diff_chars`` (per-file diff text kept with
``--diff``; 0 = no limit).
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "drift",
    "summary": "detect repo drift since a run: compare every touched file with the run's post-run state "
               "(sha256 + line diff): unchanged / modified-after-run / reverted-to-baseline / missing; exit 1 on drift",
    "commands": ["drift"],
}

DEFAULTS: dict[str, Any] = {"max_diff_chars": 20_000}
STATES = ("unchanged", "modified-after-run", "reverted-to-baseline", "missing", "unverifiable")
DRIFT_STATES = ("modified-after-run", "reverted-to-baseline", "missing")
_UNKNOWN = object()  # content that cannot be determined


@dataclass
class Expected:
    """What one path looked like before and after the run (bytes, None = absent, _UNKNOWN)."""
    path: str
    baseline: bytes | None | object
    post: bytes | None | object
    source: str
    in_diff: bool
    note: str = ""


def _read_current(repo: Path, rel: str) -> bytes | None:
    path = repo / rel
    if path.is_symlink() or repo not in path.resolve().parents:
        raise ValueError(f"refusing to read {rel}: it is a symlink or resolves outside {repo}")
    if path.is_dir():
        raise ValueError(f"{rel} is a directory in {repo}")
    return path.read_bytes() if path.is_file() else None


def _from_current(repo: Path, fp: Any) -> tuple[bytes | None | object, bytes | None | object, str]:
    """(baseline, post) for a file no snapshot covers, derived from the current file and the patch."""
    from ariadne.features._undo_run_patch import PatchError, apply_hunks, decode, encode

    path = fp.new_path or fp.old_path
    current = _read_current(repo, path)
    text = None if current is None else decode(current)
    try:
        return encode(apply_hunks(text, fp.hunks, reverse=True)), current, ""
    except PatchError:
        pass
    try:
        return current, encode(apply_hunks(text, fp.hunks)), ""
    except PatchError:
        return _UNKNOWN, _UNKNOWN, "no snapshot and diff.patch applies neither forward nor reverse"


def expected_for_patch(info: Any, fp: Any) -> list[Expected]:
    """Expected baseline/post-run content for the path(s) of one file of diff.patch."""
    from ariadne.features._undo_run_patch import PatchError, apply_hunks, decode, encode

    a, b = fp.old_path, fp.new_path
    snap = info.baselines.get(a) if a is not None else None
    if fp.binary:
        base = snap.content if snap else (None if a is None else _UNKNOWN)
        out = [Expected(b or a, base if a == b or b is None else None, _UNKNOWN,
                        f"snapshot {snap.snapshot}" if snap else "patch", True,
                        "binary diff: post-run content is not in diff.patch")]
    elif a is None or snap is not None:
        base = None if a is None else snap.content
        source = f"snapshot {snap.snapshot}" if snap else "patch (created by the run)"
        try:
            post: bytes | None | object = None if b is None else encode(
                apply_hunks(None if base is None else decode(base), fp.hunks))
            note = ""
        except PatchError as e:
            post, note = _UNKNOWN, f"snapshot does not match diff.patch ({e})"
        out = [Expected(b or a, base if a == b or b is None else None, post, source, True, note)]
    else:
        base, post, note = _from_current(info.repo, fp)
        out = [Expected(b or a, base if a == b else None, post, "patch", True, note)]
    if a is not None and b is not None and a != b:  # rename: the old path should be gone
        out.append(Expected(a, snap.content if snap else _UNKNOWN, None,
                            f"snapshot {snap.snapshot}" if snap else "patch", True))
    return out


def expected_states(info: Any) -> list[Expected]:
    """Every path the run touched with its expected baseline and post-run content."""
    from ariadne.features._undo_run_patch import PatchError, parse_patch

    if info.patch_text is None:
        if not info.baselines:
            raise ValueError(f"{info.run_dir} has no diff.patch and no snapshots; nothing to compare with")
        return [Expected(rel, s.content, _UNKNOWN, f"snapshot {s.snapshot}", False,
                         "no diff.patch: post-run state unknown") for rel, s in sorted(info.baselines.items())]
    try:
        patches = parse_patch(info.patch_text)
    except PatchError as e:
        raise ValueError(f"{info.run_dir / 'diff.patch'}: {e}") from e
    out: dict[str, Expected] = {}
    for fp in patches:
        for exp in expected_for_patch(info, fp):
            if exp.path in out:
                raise ValueError(f"diff.patch changes {exp.path} more than once")
            out[exp.path] = exp
    for rel, snap in info.baselines.items():
        if rel not in out:  # snapshotted but not in the final diff: its batch was rolled back
            out[rel] = Expected(rel, snap.content, snap.content, f"snapshot {snap.snapshot}", False)
    return [out[k] for k in sorted(out)]


def sha256(content: bytes | None | object) -> str | None:
    return hashlib.sha256(content).hexdigest() if isinstance(content, bytes) else None


def classify(exp: Expected, current: bytes | None) -> str:
    """One of STATES for the current content against the expected states."""
    if exp.post is not _UNKNOWN and current == exp.post:
        return "unchanged"
    if exp.baseline is not _UNKNOWN and current == exp.baseline:
        return "reverted-to-baseline"
    if exp.post is _UNKNOWN:
        return "unverifiable"
    if current is None:
        return "missing"
    return "modified-after-run"


def _lines(content: bytes | None | object) -> list[str]:
    return content.decode("utf-8", "replace").splitlines(keepends=True) if isinstance(content, bytes) else []


def line_diff(path: str, before: bytes | None | object, after: bytes | None,
              with_text: bool, max_chars: int) -> dict[str, Any]:
    """Added/removed line counts from ``before`` (post-run) to ``after`` (current), optional diff text."""
    from ariadne.guard.policy import redact

    diff = list(difflib.unified_diff(_lines(before), _lines(after), f"post-run/{path}", f"current/{path}"))
    out: dict[str, Any] = {
        "added": sum(1 for d in diff if d.startswith("+") and not d.startswith("+++")),
        "removed": sum(1 for d in diff if d.startswith("-") and not d.startswith("---")),
    }
    if with_text:
        text = redact("".join(d if d.endswith("\n") else d + "\n" for d in diff))
        if max_chars and len(text) > max_chars:
            text, out["diff_truncated"] = text[:max_chars], True
        out["diff"] = text
    return out


def check_file(exp: Expected, repo: Path, with_diff: bool, max_chars: int) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    current = _read_current(repo, exp.path)
    state = classify(exp, current)
    row: dict[str, Any] = {
        "path": redact(exp.path), "state": state, "in_diff": exp.in_diff, "source": exp.source,
        "sha256": {"current": sha256(current), "post_run": sha256(exp.post), "baseline": sha256(exp.baseline)},
    }
    if state == "modified-after-run":
        row["vs_post_run"] = line_diff(exp.path, exp.post, current, with_diff, max_chars)
    if exp.note:
        row["note"] = redact(exp.note)
    return row


def advice(counts: Counter[str]) -> list[str]:
    """What the result means for ``undo`` and ``apply``."""
    tips = []
    if counts["modified-after-run"] or counts["missing"]:
        tips.append("files changed since the run: `ariadne undo` refuses them without --force; "
                    "review the drift (--diff) before undoing or re-applying")
    if counts["reverted-to-baseline"]:
        tips.append("some files are back at their pre-run content: the run is (partly) undone; "
                    "`ariadne apply` would re-apply those edits")
    if counts["unverifiable"]:
        tips.append("some files could not be verified (binary diff or no snapshot); check them by hand")
    if not tips:
        tips.append("no drift: the repo matches the run's post-run state; undo and apply can rely on it")
    return tips


def drift(run_dir: Path, repo: Path | None, *, only: list[str] | None = None, with_diff: bool = False,
          max_chars: int = DEFAULTS["max_diff_chars"]) -> dict[str, Any]:
    """Drift report of ``repo`` (default: the run's target repo) against ``run_dir``."""
    from ariadne.features._undo_run_patch import PatchError, safe_rel
    from ariadne.features.undo_run import current_branch, load_run

    try:
        info = load_run(run_dir, repo)
        expected = expected_states(info)
        wanted = {safe_rel(p) for p in only} if only else None
    except PatchError as e:
        raise ValueError(str(e)) from e
    if wanted is not None:
        unknown = wanted - {e.path for e in expected}
        if unknown:
            raise ValueError(f"--only path(s) not touched by this run: {', '.join(sorted(unknown))}")
        expected = [e for e in expected if e.path in wanted]
    files = [check_file(e, info.repo, with_diff, max_chars) for e in expected]
    counts = Counter(f["state"] for f in files)
    drifted = sum(counts[s] for s in DRIFT_STATES)
    return {
        "run_dir": str(info.run_dir), "repo": str(info.repo), "branch": current_branch(info.repo),
        "run_branch": info.summary.get("branch"), "has_patch": info.patch_text is not None,
        "n_files": len(files), "counts": {s: counts[s] for s in STATES},
        "drift": drifted > 0, "n_drifted": drifted, "advice": advice(counts), "files": files,
    }


def cmd_drift(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "drift", DEFAULTS)
    report = drift(args.run_dir, args.repo, only=args.only, with_diff=args.diff,
                   max_chars=int(conf["max_diff_chars"]))
    _emit(report)
    return 1 if report["drift"] or (args.strict and report["counts"]["unverifiable"]) else 0


def register(sub: Any) -> None:
    p = sub.add_parser("drift", help="detect whether the repo changed since a run (before undo/apply)",
                       description="Compare every file a run touched with the run's post-run state "
                                   "(snapshots + diff.patch) by sha256 and line diff. Read-only. "
                                   "Exit 1 on drift.")
    p.add_argument("--run-dir", type=Path, required=True, help="the run directory (needs diff.patch or snapshots)")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the run's summary.json repo)")
    p.add_argument("--only", action="append", default=None, metavar="PATH",
                   help="only check this repo-relative path (repeatable)")
    p.add_argument("--diff", action="store_true", help="include the post-run -> current diff of modified files")
    p.add_argument("--strict", action="store_true", help="exit 1 when a file cannot be verified too")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_drift)
