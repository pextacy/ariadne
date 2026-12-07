"""End-to-end migration pipeline: index -> search -> extract -> risk -> plan -> act -> report.

``run`` wires every stage together and writes its artifacts into ``run_dir``:

    events.jsonl     evidence log (every stage, SIE call, guard decision, test run)
    candidates.json  retrieved chunks (hybrid search + lexical safety net)
    sites.json       confirmed call sites with risk labels and final status
    eval.json        recall/precision of retrieval and of confirmed sites vs AST ground truth,
                     plus the frontier-only baseline estimate
    plan.json        risk-ordered batches (with edit previews on a dry run)
    diff.patch       unified diff of the kept edits (full run only)
    report.md/.json  the migration report (full run only)
    summary.json     the dict ``run`` returns

Sibling modules are imported inside functions so this module loads on its own.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ariadne.core.config import ROOT
from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import Candidate, MigrationSpec, Plan, Site

if TYPE_CHECKING:
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard
    from ariadne.index.store import VectorStore
    from ariadne.plan.planner import Planner

DEFAULT_OUT_DIR = "runs"
DEFAULT_INDEX_DIR = ".index"
DEFAULT_BRANCH_PREFIX = "ariadne/"
OFFLINE_PLANNER_MODE = "offline-rules"
_REQUIRED_SPEC_KEYS = ("id", "title", "description", "source_api", "target_api")
_SPEC_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# Files the test runs generate (bytecode, tool caches); kept out of diff.patch.
_GENERATED_PATH = re.compile(
    r"(^|/)(__pycache__|\.pytest_cache|\.mypy_cache|\.ruff_cache|\.hypothesis)/|\.py[co]$|(^|/)\.coverage(\.[^/]*)?$"
)
_DIFF_SECTION = re.compile(r"^(?=diff --git |--- (?:a/|/dev/null)[^\n]*\n\+\+\+ )", re.MULTILINE)
_DIFF_PATH = re.compile(r"^(?:diff --git a/(\S+)|\+\+\+ b/(.+)|--- a/(.+))$", re.MULTILINE)


class PipelineError(RuntimeError):
    """A pipeline input (repo, spec, run dir) is unusable."""


def resolve_path(p: str | Path) -> Path:
    """Absolute path; relative paths are taken from the Ariadne project root."""
    path = Path(p).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_spec(path: str | Path) -> MigrationSpec:
    """Read and validate a MigrationSpec JSON file."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise PipelineError(f"spec file not found: {p}")
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise PipelineError(f"spec {p} is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise PipelineError(f"spec {p} must be a JSON object")
    missing = [k for k in _REQUIRED_SPEC_KEYS if not data.get(k)]
    if missing:
        raise PipelineError(f"spec {p} is missing required field(s): {', '.join(missing)}")
    for key in ("source_api", "target_api", "rules", "queries"):
        if key in data and not isinstance(data[key], list):
            raise PipelineError(f"spec {p}: {key!r} must be a list")
    if not isinstance(data["id"], str) or not _SPEC_ID.match(data["id"]):
        raise PipelineError(f"spec {p}: id {data['id']!r} must match {_SPEC_ID.pattern} "
                            "(it names the run directory and the git work branch)")
    return MigrationSpec.from_dict(data)


def out_dir(cfg: dict[str, Any]) -> Path:
    return resolve_path(cfg.get("report", {}).get("out_dir", DEFAULT_OUT_DIR))


def new_run_dir(spec: MigrationSpec, cfg: dict[str, Any]) -> Path:
    """``<report.out_dir>/<spec.id>-<YYYYmmdd-HHMMSS>``, made unique if it already exists."""
    if not _SPEC_ID.match(spec.id) or ".." in spec.id:
        raise PipelineError(f"spec id {spec.id!r} must match {_SPEC_ID.pattern} and contain no '..'")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    root = out_dir(cfg).resolve()
    base = root / f"{spec.id}-{stamp}"
    if base.resolve().parent != root:
        raise PipelineError(f"run dir {base} for spec id {spec.id!r} is not inside {root}")
    d, n = base, 1
    while d.exists():
        n += 1
        d = base.with_name(f"{base.name}-{n}")
    return d


def index_dir(repo: Path, cfg: dict[str, Any]) -> Path:
    """Per-repo vector store cache: ``<index.cache_dir or out_dir/.index>/<name>-<hash of abs path>``."""
    configured = cfg.get("index", {}).get("cache_dir")
    root = resolve_path(configured) if configured else out_dir(cfg) / DEFAULT_INDEX_DIR
    repo = Path(repo).resolve()
    digest = hashlib.sha1(str(repo).encode(), usedforsecurity=False).hexdigest()[:10]  # a cache key, not a MAC
    return root / f"{repo.name}-{digest}"


def _check_repo(repo: Path) -> Path:
    repo = Path(repo).expanduser().resolve()
    if not repo.is_dir():
        raise PipelineError(f"target repo {repo} is not a directory")
    return repo


def _write_json(path: Path, obj: Any) -> Path:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    return path


def drop_generated(diff: str) -> tuple[str, list[str]]:
    """Remove sections of a unified diff that touch generated files (bytecode, tool caches).

    Returns the filtered diff and the sorted dropped paths.
    """
    kept: list[str] = []
    dropped: set[str] = set()
    for section in _DIFF_SECTION.split(diff):
        m = _DIFF_PATH.search(section)
        path = next((g for g in m.groups() if g), "") if m else ""
        if path and _GENERATED_PATH.search(path):
            dropped.add(path)
        else:
            kept.append(section)
    return "".join(kept), sorted(dropped)


class StageTimer:
    """Times named stages; each stage logs ``pipeline.stage`` with its duration and counts."""

    def __init__(self, log: EventLog):
        self.log = log
        self.timings: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[dict[str, Any]]:
        info: dict[str, Any] = {}
        self.log.event("pipeline.stage.start", stage=name)
        t0 = time.perf_counter()
        ok = False
        try:
            yield info
            ok = True
        finally:
            secs = round(time.perf_counter() - t0, 3)
            self.timings[name] = secs
            self.log.event("pipeline.stage", stage=name, seconds=secs, ok=ok, **info)


def build_index(repo: Path, cfg: dict[str, Any], sie: SIE, log: EventLog = NULL_LOG) -> VectorStore:
    """Chunk ``repo`` and refresh its cached vector store (unchanged files reuse their vectors)."""
    from ariadne.index.chunker import chunk_repo
    from ariadne.index.store import VectorStore

    repo = _check_repo(repo)
    chunks = chunk_repo(repo, cfg)
    if not chunks:
        raise PipelineError(f"no indexable files found in {repo}")
    store = VectorStore.refresh(index_dir(repo, cfg), chunks, sie, log=log)
    store.repo = repo  # lets the extractor parse whole files for exact alias resolution
    return store


def requested_sie_mode(cfg: dict[str, Any], mode: str | None) -> str:
    """The SIE mode asked for: ``mode`` if given, else config ``sie.mode``, else "auto"."""
    return (mode or cfg.get("sie", {}).get("mode") or "auto").lower()


def index_with_fallback(repo: Path, cfg: dict[str, Any], sie: SIE, log: EventLog = NULL_LOG, *,
                        mode: str | None = None) -> tuple[VectorStore, SIE]:
    """``build_index``; in "auto" mode, a live SIE whose encoder fails mid-build is replaced
    by an offline SIE for the whole run (the store must not mix live and offline vectors).

    Returns the store and the SIE to use from here on (closes ``sie`` when it was replaced).
    """
    from ariadne.core.sie import SIE
    from ariadne.index.store import EncodeFallback

    try:
        return build_index(repo, cfg, sie, log), sie
    except EncodeFallback as e:
        if sie.mode != "live" or requested_sie_mode(cfg, mode) != "auto":
            raise
        log.event("pipeline.sie_degraded", reason=str(e)[:300], to="offline",
                  note="live SIE encoder unavailable; whole run continues with offline fallbacks")
        sie.close()
        offline = SIE(cfg, log, mode="offline")
        return build_index(repo, cfg, offline, log), offline


def retrieve(store: VectorStore, sie: SIE, spec: MigrationSpec, queries: list[str], cfg: dict[str, Any],
             log: EventLog = NULL_LOG) -> list[Candidate]:
    """Hybrid search + rerank over ``queries``, merged with the exact-token lexical safety net."""
    from ariadne.index.search import hybrid_search, lexical_candidates, merge_candidates

    semantic = hybrid_search(store, sie, queries, cfg, log)
    lexical = lexical_candidates(store, spec, log)
    merged = merge_candidates(semantic, lexical)
    log.event("pipeline.retrieve", n_semantic=len(semantic), n_lexical=len(lexical), n_merged=len(merged))
    return merged


def evaluate(repo: Path, spec: MigrationSpec, candidates: list[Candidate], sites: list[Site] | None,
             log: EventLog = NULL_LOG) -> dict[str, Any]:
    """Recall/precision of retrieved chunks and confirmed sites against AST ground truth.

    ``retrieval`` is the merged candidate set (SIE hybrid search + lexical safety net);
    ``retrieval_semantic`` keeps only candidates some semantic query found (SIE alone) and
    ``retrieval_lexical`` only the lexical net's, so the report shows how much each carries.
    ``sites_vs_grep`` measures confirmed sites against the grep-style ground truth (every
    non-comment line naming a source module), a superset of real usages.
    Must run before any edit is applied: the ground truth is read from the files on disk.
    """
    from ariadne.eval.groundtruth import ast_ground_truth, grep_ground_truth
    from ariadne.eval.recall import recall_report

    repo = _check_repo(repo)
    truth = ast_ground_truth(repo, spec)
    grep_truth = grep_ground_truth(repo, spec)
    semantic = [c for c in candidates if any(not q.startswith("lexical:") for q in c.matched_queries)]
    lexical = [c for c in candidates if any(q.startswith("lexical:") for q in c.matched_queries)]
    # repo= widens each prediction to its full statement span(s), so a site on the second
    # line of a multi-line call still matches truth recorded at the call's first line.
    result: dict[str, Any] = {
        "ground_truth": {"method": "ast", "n_sites": len(truth), "grep_lines": len(grep_truth)},
        "retrieval": recall_report(candidates, truth, repo=repo),
        "retrieval_semantic": recall_report(semantic, truth, repo=repo),
        "retrieval_lexical": recall_report(lexical, truth, repo=repo),
    }
    if sites is not None:
        result["sites"] = recall_report(sites, truth, repo=repo)
        result["sites_vs_grep"] = recall_report(sites, grep_truth, repo=repo)
    log.event("pipeline.eval", n_truth=len(truth), n_grep=len(grep_truth),
              retrieval_recall=result["retrieval"].get("recall"),
              semantic_recall=result["retrieval_semantic"].get("recall"),
              lexical_recall=result["retrieval_lexical"].get("recall"),
              sites_recall=result.get("sites", {}).get("recall"))
    return result


def attach_owners(repo: Path, sites: list[Site]) -> int:
    """Put each site's CODEOWNERS owners in ``facts["owners"]`` (``[]`` = no owner) when the
    repo has a CODEOWNERS file; returns how many sites have an owner."""
    from ariadne.extract.extractor import codeowners
    from ariadne.extract.schemas import find_codeowners_file

    if find_codeowners_file(repo) is None:
        return 0
    owners = codeowners(repo)
    for s in sites:
        s.facts["owners"] = owners.get(s.path, [])
    return sum(1 for s in sites if s.facts["owners"])


def make_planner(cfg: dict[str, Any], log: EventLog, mode: str | None) -> Planner:
    """Planner; ``mode="offline"`` also keeps the planner off the network."""
    from ariadne.plan.planner import Planner

    return Planner(cfg, log, mode=OFFLINE_PLANNER_MODE if mode == "offline" else None)


def run(repo: Path, spec: MigrationSpec, cfg: dict[str, Any], run_dir: Path, *, mode: str | None = None,
        dry_run: bool = False) -> dict[str, Any]:
    """Run the whole migration of ``repo`` for ``spec``; artifacts go to ``run_dir``.

    ``mode`` is the SIE mode ("live" | "offline" | "auto"; None = config). ``dry_run`` stops
    after planning (with edit previews) and writes plan.json without touching the repo.
    Returns the run summary (also written to ``run_dir/summary.json``).
    """
    from ariadne.core.sie import SIE
    from ariadne.eval.baseline import frontier_baseline

    repo = _check_repo(repo)
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    log = EventLog(run_dir)
    timer = StageTimer(log)
    started = time.perf_counter()
    log.event("pipeline.start", repo=str(repo), spec=spec.id, run_dir=str(run_dir), dry_run=dry_run,
              requested_mode=requested_sie_mode(cfg, mode))

    sie = SIE(cfg, log, mode=mode)
    summary: dict[str, Any] = {
        "spec": spec.id, "repo": str(repo), "run_dir": str(run_dir), "dry_run": dry_run,
        "sie_mode": sie.mode, "timings": timer.timings, "artifacts": {},
    }
    artifacts: dict[str, str] = summary["artifacts"]
    try:
        planner = make_planner(cfg, log, mode)
        summary["planner"] = planner.name

        with timer.stage("index") as info:
            live_before = sie.mode == "live"
            store, sie = index_with_fallback(repo, cfg, sie, log, mode=mode)
            if live_before and sie.mode != "live":
                summary.update(sie_mode=sie.mode, sie_degraded="live encoder failed during indexing; ran offline")
            info.update(store.stats)

        with timer.stage("search") as info:
            queries = planner.expand_queries(spec)
            candidates = retrieve(store, sie, spec, queries, cfg, log)
            info.update(n_queries=len(queries), n_candidates=len(candidates))
        artifacts["candidates"] = str(_write_json(run_dir / "candidates.json",
                                                  {"queries": queries, "candidates": [c.to_dict() for c in candidates]}))

        with timer.stage("extract") as info:
            from ariadne.extract.extractor import confirm_sites

            sites = confirm_sites(candidates, store, sie, spec, log)
            info.update(n_sites=len(sites), n_files=len({s.path for s in sites}),
                        n_owned=attach_owners(repo, sites))

        with timer.stage("eval") as info:
            eval_results = evaluate(repo, spec, candidates, sites, log)
            info.update(retrieval_recall=eval_results["retrieval"].get("recall"),
                        sites_recall=eval_results["sites"].get("recall"))
        artifacts["eval"] = str(_write_json(run_dir / "eval.json", eval_results))

        with timer.stage("risk") as info:
            from ariadne.plan.risk import classify_sites

            sites = classify_sites(sites, sie, cfg, log)
            info.update({f"n_{lvl}": sum(s.risk == lvl for s in sites) for lvl in ("low", "medium", "high")})

        with timer.stage("plan") as info:
            plan = planner.plan(spec, sites, repo=repo if dry_run else None)
            info.update(n_batches=len(plan.batches), planner=plan.planner)
        artifacts["plan"] = str(_write_json(run_dir / "plan.json", plan.to_dict()))

        summary.update(n_candidates=len(candidates), n_sites=len(sites), n_batches=len(plan.batches),
                       eval={k: {m: v.get(m) for m in ("recall", "precision")}
                             for k, v in eval_results.items()
                             if k in ("retrieval", "retrieval_semantic", "retrieval_lexical", "sites", "sites_vs_grep")})

        guard = None
        if not dry_run and not plan.batches:
            log.event("pipeline.act.skipped", reason="plan has no batches; no branch created, repo untouched")
            summary.update(branch=None, batches={})
        elif not dry_run:
            branch, diff, guard = _act(plan, sites, repo, run_dir, planner, spec, cfg, sie, log, timer)
            summary["branch"] = branch
            (run_dir / "diff.patch").write_text(diff)
            artifacts["diff"] = str(run_dir / "diff.patch")
            summary["batches"] = {st: sum(b.status == st for b in plan.batches)
                                  for st in ("kept", "rolled_back", "skipped", "pending")}
            artifacts["plan"] = str(_write_json(run_dir / "plan.json", plan.to_dict()))

        with timer.stage("baseline") as info:
            eval_results["baseline"] = frontier_baseline(
                repo, cfg, n_sites=len(sites), events=log.events, sie_usage=sie.usage(),
                sie_path_wall_s=time.perf_counter() - started, log=log)
            info.update(baseline_fields=sorted(eval_results["baseline"]))
        _write_json(run_dir / "eval.json", eval_results)

        if not dry_run:
            with timer.stage("report"):
                from ariadne.report.report import write_report

                md, js = write_report(run_dir, spec, plan, sites, eval_results, sie.usage(), log, guard=guard)
            artifacts["report_md"], artifacts["report_json"] = str(md), str(js)

        summary["site_status"] = {st: sum(s.status == st for s in sites)
                                  for st in ("pending", "applied", "rolled_back", "skipped", "failed")}
        artifacts["sites"] = str(_write_json(run_dir / "sites.json", [s.to_dict() for s in sites]))
        summary["sie_usage"] = sie.usage()
        summary["planner_usage"] = planner.usage()
    except BaseException as e:
        summary["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        summary["total_s"] = round(time.perf_counter() - started, 3)
        log.event("pipeline.done", total_s=summary["total_s"], timings=timer.timings, dry_run=dry_run,
                  ok="error" not in summary)
        sie.close()
        artifacts["summary"] = str(run_dir / "summary.json")
        _write_json(run_dir / "summary.json", summary)
    return summary


def _act(plan: Plan, sites: list[Site], repo: Path, run_dir: Path, planner: Planner, spec: MigrationSpec, cfg: dict[str, Any],
         sie: SIE, log: EventLog, timer: StageTimer) -> tuple[str | None, str, Guard]:
    """Create the work branch, execute the plan with the test gate; return (branch, diff, guard)."""
    from ariadne.act.runner import execute_plan
    from ariadne.act.workspace import Workspace
    from ariadne.guard.policy import Guard, GuardBlocked

    guard = Guard(cfg, sie, log, repo=repo)
    with timer.stage("act") as info:
        # Own snapshot root: execute_plan keeps per-batch snapshots in <run_dir>/snapshots.
        ws = Workspace(repo, guard, log, run_dir=run_dir / "baseline")
        prefix = cfg.get("act", {}).get("work_branch_prefix", DEFAULT_BRANCH_PREFIX)
        branch_name = f"{prefix}{spec.id}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        try:
            branch = ws.start(branch_name)
        except GuardBlocked as e:
            raise PipelineError(f"guard refused to create work branch {branch_name}: {e}") from e
        site_files = sorted({s.path for s in sites})
        if site_files:
            ws.snapshot(site_files)  # baseline for the diff when the target is not a git repo
        batch_ws = Workspace(repo, guard, log)
        execute_plan(plan, {s.id: s for s in sites}, repo, planner, guard, cfg, log, ws=batch_ws)
        # Batches may edit files that hold no site (a module's paired tests); without their
        # baselines a non-git diff would leave those edits out of diff.patch.
        ws.include_baseline(batch_ws)
        diff, generated = drop_generated(ws.diff())
        if generated:
            log.event("pipeline.diff.generated_dropped", paths=generated)
        info.update(branch=branch, kept=sum(b.status == "kept" for b in plan.batches),
                    rolled_back=sum(b.status == "rolled_back" for b in plan.batches),
                    guard_blocks=len(guard.blocked()))
    return branch, diff, guard
