"""Batch bisect: which site edits of a rolled-back batch break the tests?

Usage::

    ariadne bisect --run runs/offline-migrate-final                    # dry run: the plan of test runs
    ariadne bisect --run runs/RUN --batch b02 --yes                    # bisect in a temp copy of the repo
    ariadne bisect --run runs/RUN --batch b02 --yes --tests tests/test_api.py --timeout 300
    ariadne bisect --run runs/RUN --yes --repo ~/clean-clone --base as-is --max-runs 20 --out bisect.json

A batch is rolled back as a whole when the test gate fails after it, although often only one
or two of its edits are to blame. This command finds them without touching the target repo:

1. copies the repo (``--repo``, default the run's recorded repo) into a temporary directory
   (virtualenvs, caches and ``.git`` skipped);
2. rebuilds the state right before the batch in the copy (``--base``): ``snapshots`` restores
   the run's pre-run baseline snapshots and replays the edits of every *kept* batch planned
   before it; ``as-is`` uses the copy unchanged (e.g. a clean clone already at that state);
   ``auto`` (default) picks ``snapshots`` when the run has any;
3. runs the configured test command (``act.test_command``) through the Guard on that state,
   the baseline for the same gate ``act`` uses (green baseline: any failure fails; red
   baseline: a new failing test fails);
4. applies all of the batch's edits and confirms the failure, then bisects: apply a half,
   test, recurse into the failing half; when neither half fails alone, the culprits interact
   and both halves are searched with the other half applied. Each subset is applied to the
   pre-batch files with the same editor (guard checks, exact old_text, python syntax check);
   a subset that cannot be applied counts as failing;
5. finally tests every edit *except* the culprits, to tell whether the rest of the batch can
   be kept.

Without ``--yes`` nothing is copied or run: the command prints the edits, how the base state
would be rebuilt, the test command, the first deterministic test runs and bounds on how many
runs the bisection needs. ``--max-runs`` caps the test runs (the report is then partial).

Output: JSON with ``culprits`` (edit index, path, lines, site ids, rationale),
``culprit_site_ids``, ``other_site_ids``, ``rest_passes``, every trial, and ``n_test_runs``.
Exit codes: 0 culprits found (or dry run), 1 the batch did not fail in isolation or the run
budget ran out, 2 bad input. Config (``features.bisect``): ``timeout_s``, ``max_runs``,
``copy_ignore``.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ariadne.features._shared import read_json_utf8 as _read_json, resolve_run as _resolve_run

if TYPE_CHECKING:
    from ariadne.core.types import Batch, Edit, Plan

FEATURE = {
    "name": "bisect",
    "summary": "bisect a rolled-back batch's edits in a temp copy of the repo to find the site edits that "
               "break the tests (dry-run plan unless --yes)",
    "commands": ["bisect"],
}

DEFAULTS: dict[str, Any] = {
    "timeout_s": 900,
    "max_runs": 64,
    "copy_ignore": [".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".tox", ".nox",
                    ".mypy_cache", ".pytest_cache", ".ruff_cache", "*.pyc"],
}

BASES: tuple[str, ...] = ("auto", "snapshots", "as-is")


class BudgetExhausted(Exception):
    """The ``--max-runs`` limit was reached before the bisection finished."""


@dataclass
class RunInput:
    run_dir: Path
    plan: Plan
    batch: Batch
    repo: Path
    other_rolled_back: list[str]


def _pick_batch(plan: Plan, batch_id: str | None) -> tuple[Batch, list[str]]:
    rolled = [b for b in plan.batches if b.status == "rolled_back" and b.edits]
    if batch_id is not None:
        batch = next((b for b in plan.batches if b.id == batch_id), None)
        if batch is None:
            raise ValueError(f"batch {batch_id!r} is not in plan.json "
                             f"(batches: {', '.join(b.id for b in plan.batches) or 'none'})")
        if not batch.edits:
            raise ValueError(f"batch {batch_id} has no recorded edits to bisect (status {batch.status})")
    elif rolled:
        batch = rolled[0]
    else:
        raise ValueError("the run has no rolled-back batch with recorded edits; nothing to bisect")
    return batch, [b.id for b in rolled if b.id != batch.id]


def load_input(run_dir: Path, batch_id: str | None, repo: Path | None) -> RunInput:
    """Plan, chosen batch and target repo of a run directory."""
    from ariadne.core.types import Plan

    plan_path = run_dir / "plan.json"
    if not plan_path.is_file():
        raise ValueError(f"{run_dir} has no plan.json")
    data = _read_json(plan_path)
    try:
        plan = Plan.from_dict(data)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{plan_path} is not a valid plan: {type(e).__name__}: {e}") from e
    batch, others = _pick_batch(plan, batch_id)
    if repo is None:
        summary = _read_json(run_dir / "summary.json") if (run_dir / "summary.json").is_file() else {}
        recorded = summary.get("repo") if isinstance(summary, dict) else None
        if not isinstance(recorded, str) or not recorded:
            raise ValueError(f"{run_dir} records no target repo; pass --repo")
        repo = Path(recorded)
    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"target repo {repo} is not a directory")
    return RunInput(run_dir, plan, batch, repo, others)


def prior_kept(plan: Plan, batch: Batch) -> list[Batch]:
    """Kept batches planned before ``batch`` (their edits were on disk when it ran)."""
    out: list[Batch] = []
    for b in plan.batches:
        if b.id == batch.id:
            break
        if b.status == "kept" and b.edits:
            out.append(b)
    return out


def resolve_base(run_dir: Path, base: str) -> str:
    from ariadne.features.undo_run import load_baselines

    if base not in BASES:
        raise ValueError(f"--base must be one of {', '.join(BASES)}, got {base!r}")
    if base == "as-is":
        return base
    has_snapshots = bool(load_baselines(run_dir)[0])
    if base == "snapshots" and not has_snapshots:
        raise ValueError(f"{run_dir} has no baseline snapshots; use --base as-is with a repo at the pre-batch state")
    return "snapshots" if has_snapshots else "as-is"


def edit_row(i: int, e: Edit) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    return {"index": i, "path": e.path, "lines": f"{e.start_line}-{e.end_line}", "site_ids": list(e.site_ids),
            "rationale": redact(e.rationale)[:200]}


def run_bounds(n: int) -> dict[str, int]:
    """Test runs needed for ``n`` edits: baseline + full batch + bisection + the rest check."""
    if n <= 1:
        return {"min": 2, "max": 2}
    depth = math.ceil(math.log2(n))
    # One culprit: one or two runs per level. Worst case: every node of the halving tree is tested twice.
    return {"min": 2 + depth + 1, "max": 2 + 2 * (2 * n - 2) + 1}


def dry_plan(inp: RunInput, base: str, argv: list[str], timeout: float) -> dict[str, Any]:
    from ariadne.features.undo_run import load_baselines

    edits = inp.batch.edits
    n = len(edits)
    half = (n + 1) // 2
    steps = ["baseline: run the tests on the pre-batch state",
             f"confirm: apply all {n} edit(s) [0..{n - 1}] and run the tests (must fail)"]
    if n > 1:
        steps += [f"bisect: apply edits {list(range(half))} and run the tests",
                  f"bisect: if that passes, apply edits {list(range(half, n))} and run the tests",
                  "bisect: recurse into the failing half (both halves, if the culprits only fail together)",
                  "rest: apply every edit except the culprits and run the tests"]
    restore = sorted(load_baselines(inp.run_dir)[0]) if base == "snapshots" else []
    bounds = run_bounds(n)
    per_run = inp.batch.test_result.get("duration_s") if isinstance(inp.batch.test_result, dict) else None
    return {
        "base": base, "restore_files": restore,
        "replay_batches": [b.id for b in prior_kept(inp.plan, inp.batch)] if base == "snapshots" else [],
        "test_command": argv, "timeout_s": timeout, "steps": steps, "test_runs": bounds,
        "estimated_seconds": ({k: round(v * float(per_run), 1) for k, v in bounds.items()}
                              if isinstance(per_run, (int, float)) and not isinstance(per_run, bool) else None),
    }


def rebuild_base(copy_root: Path, inp: RunInput, base: str, guard: Any) -> list[str]:
    """Bring the copy to the pre-batch state; returns the ids of the replayed kept batches."""
    from ariadne.act.editor import EditConflict, EditSyntaxError, apply_edits
    from ariadne.act.runner import _invalidate_bytecode
    from ariadne.features.undo_run import load_baselines
    from ariadne.guard.policy import GuardBlocked, repo_path_problems

    if base != "snapshots":
        return []
    baselines, _ = load_baselines(inp.run_dir)
    for rel, snap in baselines.items():
        problems = repo_path_problems(copy_root, rel)
        if problems:
            raise ValueError(f"snapshot path {rel!r} is unsafe: {problems[0]}")
        target = copy_root / rel
        if snap.content is None:
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(snap.content)
    _invalidate_bytecode(copy_root, list(baselines))
    replayed: list[str] = []
    for b in prior_kept(inp.plan, inp.batch):
        try:
            _invalidate_bytecode(copy_root, apply_edits(copy_root, b.edits, guard))
        except (EditConflict, EditSyntaxError, GuardBlocked) as e:
            raise RuntimeError(f"cannot rebuild the pre-batch state: kept batch {b.id} does not replay: "
                               f"{type(e).__name__}: {str(e).splitlines()[0]}") from e
        replayed.append(b.id)
    return replayed


@dataclass
class Bisector:
    """Applies subsets of ``edits`` to the pre-batch files in ``repo`` and runs the test gate."""
    repo: Path
    edits: list[Edit]
    cfg: dict[str, Any]
    guard: Any
    log: Any
    max_runs: int
    select: list[str] = field(default_factory=list)
    baseline: dict[str, Any] = field(default_factory=dict)
    trials: list[dict[str, Any]] = field(default_factory=list)
    runs: int = 0
    _pristine: dict[str, bytes | None] = field(default_factory=dict)
    _cache: dict[frozenset[int], bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from ariadne.guard.policy import repo_path_problems

        for e in self.edits:
            problems = repo_path_problems(self.repo, e.path)
            if problems:
                raise ValueError(f"edit path {e.path!r} is unsafe: {problems[0]}")
            p = self.repo / e.path
            self._pristine.setdefault(e.path, p.read_bytes() if p.is_file() else None)

    def _restore(self) -> None:
        from ariadne.act.runner import _invalidate_bytecode

        for rel, content in self._pristine.items():
            p = self.repo / rel
            if content is None:
                p.unlink(missing_ok=True)
            else:
                p.write_bytes(content)
        _invalidate_bytecode(self.repo, list(self._pristine))

    def _test(self) -> dict[str, Any]:
        from ariadne.act.runner import run_tests

        if self.runs >= self.max_runs:
            raise BudgetExhausted(f"--max-runs {self.max_runs} reached")
        self.runs += 1
        return run_tests(self.repo, self.cfg, self.guard, self.log, self.select or None,
                         full_run=not self.baseline or not self.baseline["passed"])

    def run_baseline(self) -> dict[str, Any]:
        from ariadne.act.runner import _PYTEST_BROKEN, _is_pytest

        self._restore()
        base = self._test()
        unusable = base["error"] or (
            f"test command failed to run (returncode {base['returncode']}): {base['summary']}"
            if base["returncode"] in _PYTEST_BROKEN and _is_pytest(base["argv"]) else "")
        if unusable:
            raise RuntimeError(f"baseline test run on the pre-batch state is unusable: {unusable}")
        self.baseline = base
        self.trials.append({"label": "baseline", "edits": [], "passed": base["passed"],
                            **self._brief(base)})
        return base

    @staticmethod
    def _brief(result: dict[str, Any]) -> dict[str, Any]:
        from ariadne.guard.policy import redact

        return {"summary": redact(result.get("summary") or ""), "returncode": result.get("returncode"),
                "duration_s": result.get("duration_s")}

    def fails(self, subset: list[int], label: str) -> bool:
        """Apply the edits ``subset`` (indices) to the pre-batch files, test, restore. True = gate fails."""
        from ariadne.act.editor import EditConflict, EditSyntaxError, apply_edits
        from ariadne.act.runner import _gate, _invalidate_bytecode
        from ariadne.guard.policy import GuardBlocked, redact

        key = frozenset(subset)
        if key in self._cache:
            return self._cache[key]
        self._restore()
        trial: dict[str, Any] = {"label": label, "edits": sorted(subset)}
        try:
            try:
                changed = apply_edits(self.repo, [self.edits[i] for i in sorted(subset)], self.guard, self.log)
            except (EditConflict, EditSyntaxError, GuardBlocked) as e:
                failed = True
                trial.update(fails=True, apply_error=redact(f"{type(e).__name__}: {str(e).splitlines()[0]}"))
            else:
                _invalidate_bytecode(self.repo, changed)
                result = self._test()
                ok, gate, new = _gate(result, self.baseline)
                failed = not ok
                trial.update(fails=failed, gate=gate, new_failures=new[:10], **self._brief(result))
        finally:
            self._restore()
        self.trials.append(trial)
        self.log.event("bisect.trial", label=label, edits=sorted(subset), fails=failed)
        self._cache[key] = failed
        return failed

    def search(self, cands: list[int], fixed: list[int]) -> list[int]:
        """Minimal subset of ``cands`` that, applied with ``fixed``, makes the gate fail.

        Precondition: ``fixed + cands`` fails and ``fixed`` alone does not.
        """
        if len(cands) == 1:
            return cands
        mid = (len(cands) + 1) // 2
        a, b = cands[:mid], cands[mid:]
        if self.fails(fixed + a, f"bisect {a} (+{len(fixed)} fixed)"):
            return self.search(a, fixed)
        if self.fails(fixed + b, f"bisect {b} (+{len(fixed)} fixed)"):
            return self.search(b, fixed)
        # Interaction: culprits on both sides; each side is searched with the other applied.
        in_a = self.search(a, fixed + b)
        in_b = self.search(b, fixed + in_a)
        return sorted(in_a + in_b)


def execute(inp: RunInput, base: str, cfg: dict[str, Any], fc: dict[str, Any], *, timeout: float,
            max_runs: int, select: list[str], workdir: Path | None, keep: bool) -> dict[str, Any]:
    """Copy the repo, rebuild the pre-batch state and bisect the batch; returns the result fields."""
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.features.gate_strength import copy_repo
    from ariadne.guard.policy import Guard

    run_cfg = copy.deepcopy(cfg)
    run_cfg.setdefault("act", {})["test_timeout_s"] = timeout
    log = EventLog(None)
    copy_root = copy_repo(inp.repo, workdir, list(fc["copy_ignore"]))
    sie = SIE(run_cfg, log, mode="offline")
    try:
        guard = Guard(run_cfg, sie, log, repo=copy_root)
        replayed = rebuild_base(copy_root, inp, base, guard)
        bis = Bisector(copy_root, list(inp.batch.edits), run_cfg, guard, log, max_runs, select)
        out: dict[str, Any] = {"replayed_batches": replayed}
        out.update(_bisect(bis))
        out["baseline"] = bis.trials[0] if bis.trials else None
        out.update(n_test_runs=bis.runs, trials=bis.trials)
        if keep:
            out["copy"] = str(copy_root)
        return out
    finally:
        sie.close()
        if not keep:
            shutil.rmtree(copy_root.parent, ignore_errors=True)


def _bisect(bis: Bisector) -> dict[str, Any]:
    everything = list(range(len(bis.edits)))
    try:
        bis.run_baseline()
        if not bis.fails(everything, f"all {len(everything)} edits"):
            return {"outcome": "not_reproduced", "culprits": [], "rest_passes": None}
        culprits = bis.search(everything, [])
        rest = [i for i in everything if i not in culprits]
        rest_passes = (not bis.fails(rest, "rest (all but the culprits)")) if rest else None
        return {"outcome": "found", "culprits": culprits, "rest_passes": rest_passes}
    except BudgetExhausted as e:
        return {"outcome": "budget_exhausted", "culprits": [], "rest_passes": None, "note": str(e)}


def report(inp: RunInput, result: dict[str, Any]) -> dict[str, Any]:
    """Final JSON: culprit edits and site ids next to the edits that are safe to keep."""
    edits = inp.batch.edits
    culprit_rows = [edit_row(i, edits[i]) for i in result.get("culprits", [])]
    bad_sites = sorted({s for r in culprit_rows for s in r["site_ids"]})
    other_sites = sorted({s for i, e in enumerate(edits) if i not in result.get("culprits", [])
                          for s in e.site_ids} - set(bad_sites))
    return {**result, "culprits": culprit_rows, "culprit_site_ids": bad_sites,
            "other_site_ids": other_sites if result.get("outcome") == "found" else []}


def _test_argv(cfg: dict[str, Any], select: list[str]) -> list[str]:
    from ariadne.act.runner import _build_argv

    return _build_argv(cfg, select or None, full_run=True)


def cmd_bisect(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact

    t0 = time.monotonic()
    cfg = _config(args)
    fc = feature_config(cfg, "bisect", DEFAULTS)
    timeout = float(args.timeout if args.timeout is not None else fc["timeout_s"])
    max_runs = int(args.max_runs if args.max_runs is not None else fc["max_runs"])
    if timeout <= 0:
        raise ValueError("--timeout must be > 0 seconds")
    if max_runs < 2:
        raise ValueError("--max-runs must be >= 2 (baseline + the full batch)")
    select = list(args.tests or [])
    bad = [t for t in select if not t or t.startswith("-")]
    if bad:
        raise ValueError(f"--tests takes test node ids or paths, not options: {bad}")
    if args.keep and not args.yes:
        raise ValueError("--keep only applies with --yes")
    run_dir = _resolve_run(args.run)
    inp = load_input(run_dir, args.batch, args.repo)
    base = resolve_base(run_dir, args.base)
    head = {"run": str(run_dir), "repo": str(inp.repo), "batch": inp.batch.id, "batch_status": inp.batch.status,
            "batch_notes": redact(inp.batch.notes)[:300], "n_edits": len(inp.batch.edits),
            "edits": [edit_row(i, e) for i, e in enumerate(inp.batch.edits)],
            "other_rolled_back": inp.other_rolled_back, "dry_run": not args.yes}
    if not args.yes:
        out = {**head, "plan": dry_plan(inp, base, _test_argv(cfg, select), timeout),
               "note": "dry run: nothing copied or run; pass --yes to bisect in a temp copy of the repo"}
        code = 0
    else:
        result = execute(inp, base, cfg, fc, timeout=timeout, max_runs=max_runs, select=select,
                         workdir=args.workdir, keep=args.keep)
        out = {**head, "base": base, **report(inp, result)}
        code = 0 if out["outcome"] == "found" else 1
    out["duration_s"] = round(time.monotonic() - t0, 2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, default=str) + "\n")
    _emit(out)
    return code


def register(sub: Any) -> None:
    p = sub.add_parser("bisect", help="find which edits of a rolled-back batch break the tests "
                                      "(bisects in a temp copy; dry run unless --yes)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--run", type=Path, required=True, help="run directory with plan.json")
    p.add_argument("--batch", default=None, help="batch id, e.g. b02 (default: the first rolled-back batch)")
    p.add_argument("--repo", type=Path, default=None, help="target repo to copy (default: the run's recorded repo)")
    p.add_argument("--base", choices=BASES, default="auto",
                   help="pre-batch state: run snapshots + replayed kept batches, or the repo as-is (default auto)")
    p.add_argument("--tests", action="append", metavar="NODE",
                   help="limit the test command to these node ids / paths (repeatable)")
    p.add_argument("--timeout", type=float, default=None, help="per test run timeout in seconds (default 900)")
    p.add_argument("--max-runs", type=int, default=None, help="stop after N test runs (default 64)")
    p.add_argument("--workdir", type=Path, default=None, help="where the temp copy is made (default: system temp)")
    p.add_argument("--keep", action="store_true", help="keep the temp copy (its path is reported)")
    p.add_argument("--yes", action="store_true", help="actually copy the repo and run the tests")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON result here")
    p.set_defaults(func=cmd_bisect)
