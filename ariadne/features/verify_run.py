"""Reproducibility check for a finished run (``ariadne verify-run``).

Usage::

    ariadne verify-run --run-dir runs/<run>                       # target repo from summary.json
    ariadne verify-run --run-dir runs/<run> --repo ~/clean-clone --baseline as-is
    ariadne verify-run --run-dir runs/<run> --run-tests           # also run the test command on the copy
    ariadne verify-run --run-dir runs/<run> --run-tests --baseline-tests --run-test-command
    ariadne verify-run --run-dir runs/<run> --git-check --keep /tmp/verify-copy --out verify.json

What it does, never touching the original repo:

1. copies the target repo (``--repo``, default the ``repo`` recorded in summary.json) into a
   fresh temporary directory (virtualenvs, caches and ``.git`` are skipped; ``.git`` is copied
   only for ``--git-check``; symlinks that leave the repo are dropped and reported);
2. rebuilds the pre-run baseline in the copy from the run's snapshots (``<run>/baseline/snapshots``
   then ``<run>/snapshots``: the first copy of each file is its state before the run, files the
   run created are removed). ``--baseline as-is`` uses the copy unchanged, e.g. a clean clone;
   ``auto`` (default) uses the snapshots when the run has any;
3. optionally runs ``git apply --check`` on the copy through the guard (``--git-check``; reported
   as blocked unless the configured ``guard.allow`` lists ``git apply``);
4. applies ``diff.patch`` with a pure-python unified diff applier and reports, per file and
   per hunk, what applied (and at which offset), what was already applied and what failed;
   each patched file is also compared with the current file in the source repo
   (``matches_source``), which shows whether baseline + patch reproduces the run's result;
5. optionally runs the configured test command (``act.test_command``, or with
   ``--run-test-command`` the exact argv the run used, from events.jsonl) through the guard in
   the copy, after the patch and, with ``--baseline-tests``, before it too.

The copy is deleted afterwards unless ``--keep DIR`` names a new or empty directory for it.
Prints JSON (``--brief`` drops per-hunk detail); ``--out`` also writes it to a file.

Exit codes: 0 the patch reproduces cleanly (and the tests passed when run); 1 a hunk failed,
the patch was already applied to the baseline, ``git apply --check`` failed or the tests
failed; 2 bad input. Config: ``features["verify-run"]`` (see ``DEFAULTS``).
"""
from __future__ import annotations

import argparse
import copy as copy_mod
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ariadne.core.log import EventLog
    from ariadne.features._verify_run_patch import FileOutcome
    from ariadne.guard.policy import Guard

FEATURE = {
    "name": "verify-run",
    "summary": "reproducibility check: apply a run's diff.patch to its pre-run baseline in a temp copy (opt. tests)",
    "commands": ["verify-run"],
}

DEFAULTS: dict[str, Any] = {
    # Directory names never copied (anywhere in the tree); ".git" is added unless --git-check.
    "ignore": [".venv", "venv", ".tox", ".nox", "node_modules", "__pycache__", ".mypy_cache",
               ".pytest_cache", ".ruff_cache", ".ariadne", ".eggs", "build", "dist"],
    "max_copy_mb": 512,     # refuse to copy a bigger tree
    "tmp_dir": None,        # parent of the temporary copy (default: the system temp dir)
    "git_timeout_s": 60,
}

BASELINE_MODES = ("auto", "snapshots", "as-is")
_SNAPSHOT_ROOTS = ("baseline/snapshots", "snapshots")
_OUTPUT_TAIL_CHARS = 2000


def _read_json(path: Path, what: str) -> Any:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{what} {path} is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{what} {path} must be a JSON object")
    return data


def resolve_source(run_dir: Path, repo: Path | None) -> Path:
    """``repo`` if given, else the ``repo`` recorded in the run's summary.json."""
    if repo is None:
        summary = run_dir / "summary.json"
        if not summary.is_file():
            raise ValueError(f"{run_dir} has no summary.json; pass --repo")
        recorded = _read_json(summary, "summary").get("repo")
        if not recorded:
            raise ValueError(f"{summary} records no repo; pass --repo")
        repo = Path(recorded)
    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"source repo {repo} is not a directory")
    return repo


def _safe_rel(rel: str) -> str:
    """``rel`` if it is a plain repo-relative path, else ``ValueError``."""
    p = PurePosixPath(rel.replace("\\", "/"))
    if not rel or p.is_absolute() or rel.startswith("~") or ".." in p.parts or ".git" in p.parts:
        raise ValueError(f"unsafe path {rel!r} (must be repo-relative, outside .git)")
    return p.as_posix()


def snapshot_baseline(run_dir: Path) -> dict[str, Path | None]:
    """Pre-run state of every snapshotted file: its first snapshot copy, or ``None`` if it did not exist."""
    baseline: dict[str, Path | None] = {}
    for root in _SNAPSHOT_ROOTS:
        base = run_dir / root
        if not base.is_dir():
            continue
        snaps = [d for d in base.iterdir() if d.is_dir() and (d / "manifest.json").is_file()]
        # s999 < s1000: order by the number, not the name
        for snap in sorted(snaps, key=lambda d: (int(d.name[1:]) if d.name[1:].isdigit() else -1, d.name)):
            manifest = _read_json(snap / "manifest.json", "snapshot manifest")
            for rel in manifest.get("existing", []):
                src = snap / "files" / _safe_rel(rel)
                if not src.is_file():
                    raise ValueError(f"snapshot {snap.name} lists {rel} but has no copy of it")
                baseline.setdefault(_safe_rel(rel), src)
            for rel in manifest.get("missing", []):
                baseline.setdefault(_safe_rel(rel), None)
    return baseline


def run_test_argv(run_dir: Path) -> list[str]:
    """The test argv of the run's first ``act.tests`` event (its baseline test run)."""
    events = run_dir / "events.jsonl"
    if not events.is_file():
        raise ValueError(f"{run_dir} has no events.jsonl to take the test command from")
    with events.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("event") == "act.tests" and isinstance(rec.get("argv"), list) and rec["argv"]:
                return [str(a) for a in rec["argv"]]
    raise ValueError(f"{events} has no act.tests event; drop --run-test-command")


def _check_keep(keep: Path, source: Path, run_dir: Path) -> Path:
    keep = keep.expanduser().resolve()
    for other, what in ((source, "source repo"), (run_dir, "run dir")):
        if keep == other or other in keep.parents or keep in other.parents:
            raise ValueError(f"--keep {keep} overlaps the {what} {other}")
    if keep.exists() and (not keep.is_dir() or any(keep.iterdir())):
        raise ValueError(f"--keep {keep} must be a new or empty directory")
    return keep


def _plan_copy(source: Path, ignore: set[str]) -> tuple[list[str], list[str], list[str], int]:
    """Walk ``source``: (dirs, files, symlinks) as relative paths, plus the total file bytes."""
    dirs: list[str] = []
    files: list[str] = []
    links: list[str] = []
    total = 0
    for root, dirnames, filenames in os.walk(source, followlinks=False):
        rel_root = Path(root).relative_to(source)
        kept = []
        for d in dirnames:
            full = Path(root) / d
            if d in ignore:
                continue
            if full.is_symlink():
                links.append((rel_root / d).as_posix())
            else:
                kept.append(d)
                dirs.append((rel_root / d).as_posix())
        dirnames[:] = kept
        for name in filenames:
            full = Path(root) / name
            rel = (rel_root / name).as_posix()
            if full.is_symlink():
                links.append(rel)
            elif full.is_file():
                files.append(rel)
                total += full.stat().st_size
    return dirs, files, links, total


def copy_repo(source: Path, dest: Path, ignore: set[str], max_bytes: int) -> dict[str, Any]:
    """Copy ``source`` into ``dest`` (regular files and in-repo symlinks only); return stats."""
    dirs, files, links, total = _plan_copy(source, ignore)
    if total > max_bytes:
        raise ValueError(f"{source} holds {total / 2**20:.0f} MiB to copy, over the "
                         f"{max_bytes / 2**20:.0f} MiB limit (features.verify-run.max_copy_mb)")
    dest.mkdir(parents=True, exist_ok=True)
    for rel in dirs:
        (dest / rel).mkdir(parents=True, exist_ok=True)
    for rel in files:
        shutil.copy2(source / rel, dest / rel, follow_symlinks=False)
    skipped: list[str] = []
    for rel in links:
        target = (source / rel).resolve()
        if target != source and source not in target.parents:
            skipped.append(rel)
            continue
        link = dest / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(dest / target.relative_to(source), link.parent))
    return {"n_files": len(files), "bytes": total, "n_symlinks": len(links) - len(skipped),
            "skipped_symlinks": skipped}


def restore_baseline(copy: Path, baseline: dict[str, Path | None]) -> dict[str, int]:
    """Overlay the snapshot baseline on ``copy``: restore snapshotted files, delete created ones."""
    from ariadne.guard.policy import repo_path_problems

    restored = removed = 0
    for rel, src in sorted(baseline.items()):
        problems = repo_path_problems(copy, rel)
        if problems:
            raise ValueError(f"cannot restore baseline file: {problems[0]}")
        target = copy / rel
        if src is None:
            if target.is_file():
                target.unlink()
                removed += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        restored += 1
    return {"restored": restored, "removed": removed}


def _read_text(path: Path) -> str | None:
    from ariadne.features._verify_run_patch import decode

    return decode(path.read_bytes()) if path.is_file() else None


def apply_patch(copy: Path, patch_text: str) -> list[FileOutcome]:
    """Apply every file section of ``patch_text`` inside ``copy``; write only fully applied files."""
    from ariadne.features._verify_run_patch import apply_file, encode, parse_patch
    from ariadne.guard.policy import repo_path_problems

    outcomes: list[FileOutcome] = []
    for fp in parse_patch(patch_text):
        for rel in filter(None, (fp.old_path, fp.new_path)):
            problems = repo_path_problems(copy, _safe_rel(rel))
            if problems:
                raise ValueError(f"patch touches an unsafe path: {problems[0]}")
        outcome = apply_file(fp, _read_text(copy / fp.old_path) if fp.old_path else None)
        if outcome.status == "applied":
            if fp.old_path and fp.old_path != fp.new_path:
                (copy / fp.old_path).unlink()
            if fp.new_path and outcome.new_text is not None:
                target = copy / fp.new_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(encode(outcome.new_text))
        outcomes.append(outcome)
    return outcomes


def _file_report(outcome: FileOutcome, copy: Path, source: Path, brief: bool) -> dict[str, Any]:
    fp = outcome.patch
    hunks = outcome.hunks
    out: dict[str, Any] = {
        "path": fp.path, "change": fp.change, "status": outcome.status,
        "n_hunks": len(fp.hunks), "n_applied": sum(h.applied for h in hunks),
        "n_failed": sum(not h.applied for h in hunks),
        "n_offset": sum(1 for h in hunks if h.applied and h.offset),
    }
    if fp.change == "rename":
        out["old_path"] = fp.old_path
    if outcome.reason:
        out["reason"] = outcome.reason
    if outcome.status == "applied":
        out["matches_source"] = _matches_source(fp.new_path, copy, source)
    if not brief:
        out["hunks"] = [h.to_dict() for h in hunks]
    return out


def _matches_source(rel: str | None, copy: Path, source: Path) -> bool:
    """Whether the reconstructed file equals the source repo's current file (both absent counts)."""
    if rel is None:
        return True
    ours, theirs = copy / rel, source / rel
    if not ours.is_file() or not theirs.is_file():
        return ours.is_file() == theirs.is_file()
    return ours.read_bytes() == theirs.read_bytes()


def _totals(files: list[dict[str, Any]]) -> dict[str, int]:
    def count(status: str) -> int:
        return sum(f["status"] == status for f in files)

    return {
        "files": len(files), "files_applied": count("applied"), "files_already_applied": count("already-applied"),
        "files_failed": count("failed"), "files_unsupported": count("unsupported"),
        "files_matching_source": sum(f.get("matches_source") is True for f in files),
        "hunks": sum(f["n_hunks"] for f in files), "hunks_applied": sum(f["n_applied"] for f in files),
        "hunks_failed": sum(f["n_failed"] for f in files), "hunks_offset": sum(f["n_offset"] for f in files),
    }


def _make_guard(cfg: dict[str, Any], copy: Path, log: EventLog) -> tuple[Guard, Any]:
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    sie = SIE(cfg, log, mode="offline")
    return Guard(cfg, sie, log, repo=copy), sie


def git_apply_check(guard: Guard, copy: Path, patch_file: Path, timeout: float) -> dict[str, Any]:
    """``git apply --check`` in the copy through the guard; never raises for blocks or timeouts."""
    import subprocess

    from ariadne.guard.policy import GuardBlocked, redact

    if not (copy / ".git").exists():
        return {"status": "skipped", "reason": "source is not a git repository"}
    argv = ["git", "apply", "--check", "--verbose", str(patch_file)]
    try:
        proc = guard.run(argv, cwd=copy, timeout=timeout)
    except GuardBlocked as e:
        reasons = e.decision.reasons if e.decision else [str(e)]
        return {"status": "blocked", "reason": "; ".join(reasons)}
    except subprocess.TimeoutExpired:
        return {"status": "error", "reason": f"timed out after {timeout:.0f}s"}
    except OSError as e:
        return {"status": "error", "reason": f"could not run git: {e}"}
    output = redact((proc.stdout or "") + (proc.stderr or ""))
    return {"status": "ok" if proc.returncode == 0 else "failed", "returncode": proc.returncode,
            "output_tail": output[-_OUTPUT_TAIL_CHARS:]}


def run_test_suite(guard: Guard, copy: Path, cfg: dict[str, Any], log: EventLog) -> dict[str, Any]:
    """The configured test command in the copy (every failure reported), output redacted."""
    from ariadne.act.runner import run_tests
    from ariadne.guard.policy import redact

    result = run_tests(copy, cfg, guard, log, full_run=True)
    keys = ("passed", "returncode", "duration_s", "summary", "collected", "n_passed", "n_failed",
            "n_errors", "n_skipped", "failed_ids", "tests_ran", "argv", "error")
    out = {k: result[k] for k in keys}
    out["summary"] = redact(out["summary"])
    out["output_tail"] = redact(result["output_tail"])[-_OUTPUT_TAIL_CHARS:]
    return out


def _new_failures(after: dict[str, Any], before: dict[str, Any] | None) -> list[str] | None:
    if before is None:
        return None
    return [i for i in after["failed_ids"] if i not in set(before["failed_ids"])]


def verdict(totals: dict[str, int], git: dict[str, Any] | None, tests: dict[str, Any] | None,
            baseline_tests: dict[str, Any] | None) -> tuple[str, bool]:
    """(verdict, ok): the first problem found, else "reproducible"."""
    if totals["files_failed"] or totals["files_unsupported"]:
        return "patch-does-not-apply", False
    if totals["files_already_applied"]:
        return "patch-already-applied", False
    if git and git["status"] == "failed":
        return "git-apply-check-failed", False
    if tests is not None and not tests["passed"]:
        new = _new_failures(tests, baseline_tests)
        if baseline_tests is None or baseline_tests["passed"] or new or tests["error"]:
            return "tests-failed", False
        return "reproducible-preexisting-failures", True
    return ("empty-patch" if totals["files"] == 0 else "reproducible"), True


def verify(args: argparse.Namespace, cfg: dict[str, Any], fcfg: dict[str, Any], work: Path) -> dict[str, Any]:
    """Run every step inside ``work`` (copy at ``work/repo`` or ``args.keep``) and build the report."""
    from ariadne.core.log import EventLog

    run_dir: Path = args.run_dir
    source: Path = args.source
    patch_path: Path = args.patch
    patch_text = _read_text(patch_path) or ""
    copy = args.keep or work / "repo"
    ignore = set(fcfg["ignore"]) - {".git"} if args.git_check else set(fcfg["ignore"]) | {".git"}
    copy_stats = copy_repo(source, copy, ignore, int(float(fcfg["max_copy_mb"]) * 2**20))

    baseline_info: dict[str, Any] = {"mode": args.baseline}
    snaps = snapshot_baseline(run_dir) if args.baseline != "as-is" else {}
    if args.baseline == "snapshots" and not snaps:
        raise ValueError(f"{run_dir} has no snapshots to rebuild the baseline from; use --baseline as-is")
    baseline_info["source"] = "snapshots" if snaps else "as-is"
    baseline_info.update(restore_baseline(copy, snaps) if snaps else {"restored": 0, "removed": 0})

    log = EventLog(None)
    guard, sie = _make_guard(cfg, copy, log)
    try:
        git = None
        if args.git_check:
            patch_copy = work / "diff.patch"
            shutil.copyfile(patch_path, patch_copy)
            git = git_apply_check(guard, copy, patch_copy, float(fcfg["git_timeout_s"]))
        baseline_tests = run_test_suite(guard, copy, cfg, log) if args.baseline_tests else None
        outcomes = apply_patch(copy, patch_text)
        files = [_file_report(o, copy, source, args.brief) for o in outcomes]
        tests = run_test_suite(guard, copy, cfg, log) if args.run_tests else None
    finally:
        sie.close()
    totals = _totals(files)
    name, ok = verdict(totals, git, tests, baseline_tests)
    report: dict[str, Any] = {
        "run_dir": str(run_dir), "patch": str(patch_path), "source": str(source),
        "verdict": name, "reproducible": ok,
        "copy": {"kept": str(copy) if args.keep is not None else None, **copy_stats},
        "baseline": baseline_info, "totals": totals, "files": files,
        "git_check": git, "tests": tests, "baseline_tests": baseline_tests,
    }
    if tests is not None and baseline_tests is not None:
        report["new_failures"] = _new_failures(tests, baseline_tests)
    return report


def _prepare(args: argparse.Namespace) -> None:
    """Validate and normalise the paths on ``args`` (``ValueError`` on bad input)."""
    args.run_dir = args.run_dir.expanduser().resolve()
    if not args.run_dir.is_dir():
        raise ValueError(f"run dir {args.run_dir} is not a directory")
    args.patch = (args.patch or args.run_dir / "diff.patch").expanduser().resolve()
    if not args.patch.is_file():
        raise ValueError(f"patch {args.patch} not found")
    args.source = resolve_source(args.run_dir, args.repo)
    if args.keep is not None:
        args.keep = _check_keep(args.keep, args.source, args.run_dir)
    if args.baseline_tests:
        args.run_tests = True


def cmd_verify_run(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    _prepare(args)
    cfg = copy_mod.deepcopy(_config(args))
    fcfg = feature_config(cfg, FEATURE["name"], DEFAULTS)
    if args.run_test_command:
        cfg.setdefault("act", {})["test_command"] = run_test_argv(args.run_dir)
    tmp_parent = fcfg.get("tmp_dir")
    work = Path(tempfile.mkdtemp(prefix="ariadne-verify-", dir=str(Path(tmp_parent).expanduser()) if tmp_parent else None))
    try:
        report = verify(args, cfg, fcfg, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    _emit(report)
    return 0 if report["reproducible"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("verify-run", help="check that a run's diff.patch re-applies to its pre-run baseline "
                                          "in a temp copy (optionally run the tests there)")
    p.add_argument("--run-dir", type=Path, required=True, help="run directory (diff.patch, summary.json, snapshots/)")
    p.add_argument("--repo", type=Path, default=None, help="repo to copy (default: summary.json's repo); never modified")
    p.add_argument("--patch", type=Path, default=None, help="patch to apply (default: <run-dir>/diff.patch)")
    p.add_argument("--baseline", choices=BASELINE_MODES, default="auto",
                   help="rebuild the pre-run state from the run's snapshots, or use the copy as-is (default: auto)")
    p.add_argument("--git-check", action="store_true", help="also run 'git apply --check' in the copy via the guard")
    p.add_argument("--run-tests", action="store_true", help="run the test command in the patched copy via the guard")
    p.add_argument("--baseline-tests", action="store_true",
                   help="also run the tests before patching and compare failures (implies --run-tests)")
    p.add_argument("--run-test-command", action="store_true",
                   help="use the test argv the run itself used (events.jsonl) instead of act.test_command")
    p.add_argument("--keep", type=Path, default=None, help="keep the patched copy in this new or empty directory")
    p.add_argument("--brief", action="store_true", help="omit per-hunk detail")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_verify_run)
