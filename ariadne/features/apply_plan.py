"""Apply an existing plan.json to a repo without re-planning (``ariadne apply``).

Usage::

    ariadne apply --repo <clone> --from runs/<plan-run>                 # dry run: what would run
    ariadne apply --repo <clone> --from runs/<plan-run> --yes           # execute, new run dir
    ariadne apply --repo <clone> --plan reviewed.json --sites sites.json --only b01,b03 --yes
    ariadne apply --repo <clone> --from runs/<run> --status rolled_back,skipped --yes   # retry
    ariadne apply ... --yes --out runs/my-apply                         # pick the run dir

Takes a plan (``ariadne plan`` dry run with edit previews, a finished run, or a plan someone
reviewed or hand-edited) and executes exactly its recorded edits through the same machinery
as ``ariadne migrate``: guard-checked edits, a git work branch (refused on a dirty tree),
per-batch snapshots, the configured test gate after every batch and rollback of any batch
that turns the tests red. Edits are relocated onto the current files by their ``old_text``
(see ``_apply_plan_replay``); a batch whose edits no longer fit is skipped whole, never
applied half-way. Nothing is planned, so no LLM is called.

Batch selection: ``--only``/``--skip`` take comma-separated batch ids; ``--status`` keeps
batches whose status in the input plan is one of the given values (e.g. retry what was
rolled back). Selected batches are reset to ``pending``; the rest are recorded as skipped.
Sites referenced by the plan but missing from sites.json are synthesised from the edits.

Without ``--yes`` the repo is not touched and nothing is written: the command prints, per
selected batch, where each edit would land, the guard's verdict on each edit and on the
test command. With ``--yes`` it writes events.jsonl, plan.json, sites.json, diff.patch,
report.md/.json and summary.json into a new run dir (default
``<report.out_dir>/<spec.id>-apply-<timestamp>``) and prints the summary.

Exit codes: 0 ok; 1 the dry run found unplaceable or guard-blocked edits, or the execution
rolled a batch back; 2 bad input. Config: ``features["apply-plan"]`` (see ``DEFAULTS``).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ariadne.core.log import EventLog
    from ariadne.core.types import Edit, Plan, Site
    from ariadne.features._apply_plan_replay import RecordedEdits
    from ariadne.guard.policy import Guard

FEATURE = {
    "name": "apply-plan",
    "summary": "execute an existing plan.json (no re-planning) with guard, snapshots and the test gate",
    "commands": ["apply"],
}

DEFAULTS: dict[str, Any] = {
    "run_suffix": "apply",      # default run dir: <out_dir>/<spec.id>-<run_suffix>-<timestamp>
    "anchor_search": True,      # relocate an edit by a unique old_text match when its line moved
}

_BATCH_STATUSES = ("pending", "kept", "rolled_back", "skipped")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_BRANCH = re.compile(r"[^A-Za-z0-9._/-]+")
NOT_SELECTED = "not selected for this apply run"


def _read_json(path: Path, what: str) -> Any:
    if not path.is_file():
        raise ValueError(f"{what} not found: {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{what} {path} is not valid JSON: {e}") from e


def load_plan(path: Path) -> Plan:
    """``Plan.from_dict`` with input errors reported as ``ValueError``."""
    from ariadne.core.types import Plan

    data = _read_json(path, "plan")
    if not isinstance(data, dict) or not isinstance(data.get("spec"), dict) or not isinstance(data.get("batches"), list):
        raise ValueError(f"plan {path} must be an object with 'spec' and a 'batches' list")
    try:
        plan = Plan.from_dict(data)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"plan {path} is malformed: {type(e).__name__}: {e}") from e
    ids = [b.id for b in plan.batches]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"plan {path} has duplicate batch id(s): {', '.join(dupes)}")
    bad = [b.id for b in plan.batches if b.status not in _BATCH_STATUSES]
    if bad:
        raise ValueError(f"plan {path}: unknown batch status in {', '.join(bad)}")
    return plan


def load_sites(path: Path | None) -> list[Site]:
    """Sites from sites.json; ``None`` (no sites file given or found) means no sites."""
    from ariadne.core.types import Site

    if path is None:
        return []
    data = _read_json(path, "sites")
    if not isinstance(data, list) or not all(isinstance(d, dict) for d in data):
        raise ValueError(f"sites {path} must be a JSON list of site objects")
    try:
        return [Site.from_dict(d) for d in data]
    except TypeError as e:
        raise ValueError(f"sites {path} is malformed: {e}") from e


def resolve_inputs(source: Path | None, plan: Path | None, sites: Path | None) -> tuple[Path, Path | None]:
    """(plan path, sites path or None) from ``--from`` and/or ``--plan``/``--sites``."""
    if source is None and plan is None:
        raise ValueError("give --from RUN_DIR or --plan PLAN.json")
    if source is not None and not source.is_dir():
        raise ValueError(f"--from {source} is not a directory")
    plan_path = plan or source / "plan.json"  # type: ignore[operator]
    if sites is None and source is not None and (source / "sites.json").is_file():
        sites = source / "sites.json"
    return plan_path, sites


def synthesize_missing_sites(plan: Plan, sites: dict[str, Site]) -> list[str]:
    """Add a minimal Site for every id an edit or batch names that sites.json lacks; return the ids."""
    from ariadne.core.types import Site

    added: list[str] = []
    for batch in plan.batches:
        for sid in batch.site_ids:
            if sid in sites:
                continue
            edit = next((e for e in batch.edits if sid in e.site_ids), None)
            path = edit.path if edit else sid.split("::", 1)[0]
            line = edit.start_line if edit else 0
            snippet = (edit.old_text.split("\n", 1)[0] if edit else "")
            sites[sid] = Site(id=sid, chunk_id=sid.split("#", 1)[0], path=path, line=line, snippet=snippet,
                              confirmed_by=["plan"], risk=batch.risk)
            added.append(sid)
    return added


def _id_list(raw: str | None) -> list[str]:
    return [p.strip() for p in (raw or "").split(",") if p.strip()]


def select_batches(plan: Plan, only: str | None, skip: str | None, statuses: str | None) -> list[str]:
    """Ids of the batches to execute, in plan order. Unknown ids or statuses are input errors."""
    known = {b.id for b in plan.batches}
    only_ids, skip_ids, wanted = _id_list(only), _id_list(skip), _id_list(statuses)
    unknown = sorted(set(only_ids + skip_ids) - known)
    if unknown:
        raise ValueError(f"unknown batch id(s): {', '.join(unknown)} (plan has {', '.join(sorted(known)) or 'none'})")
    bad = sorted(set(wanted) - set(_BATCH_STATUSES))
    if bad:
        raise ValueError(f"--status accepts {', '.join(_BATCH_STATUSES)}; got {', '.join(bad)}")
    return [b.id for b in plan.batches
            if (not only_ids or b.id in only_ids) and b.id not in skip_ids and (not wanted or b.status in wanted)]


def prepare(plan: Plan, sites: dict[str, Site], selected: list[str]) -> tuple[dict[str, list[Edit]], dict[str, str]]:
    """Reset selected batches/sites to pending, mark the rest skipped.

    Returns the recorded edits per selected batch and the prior skip reasons of their sites
    (so a site the plan already could not edit keeps its reason).
    """
    chosen = set(selected)
    recorded: dict[str, list[Edit]] = {}
    prior: dict[str, str] = {}
    for batch in plan.batches:
        batch_sites = [sites[i] for i in batch.site_ids if i in sites]
        if batch.id in chosen:
            recorded[batch.id] = list(batch.edits)
            for s in batch_sites:
                if s.skip_reason and s.status == "skipped":
                    prior[s.id] = s.skip_reason
                s.status, s.skip_reason = "pending", ""
            batch.status, batch.test_result, batch.notes = "pending", {}, ""
        else:
            for s in batch_sites:
                s.status, s.skip_reason = "skipped", NOT_SELECTED
            batch.status, batch.test_result, batch.notes = "skipped", {}, NOT_SELECTED
    return recorded, prior


def _guard_and_sie(cfg: dict[str, Any], log: EventLog, repo: Path, mode: str) -> tuple[Guard, Any]:
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    sie = SIE(cfg, log, mode=mode)
    return Guard(cfg, sie, log, repo=repo), sie


def _test_argv(repo: Path, cfg: dict[str, Any]) -> list[str]:
    """The baseline test command exactly as the runner will build it."""
    from ariadne.act.runner import _build_argv

    return _build_argv(cfg, None, True)


def preview(plan: Plan, sites: dict[str, Site], selected: list[str], replay: RecordedEdits, repo: Path,
            guard: Guard, cfg: dict[str, Any]) -> dict[str, Any]:
    """Where every selected batch's edits would land and what the guard says; touches nothing."""
    from ariadne.guard.policy import redact

    batches: list[dict[str, Any]] = []
    n_problems = 0
    for batch in (b for b in plan.batches if b.id in selected):
        located = replay.locate_batch(batch.id, repo)
        edits = []
        for loc in located:
            row = loc.to_dict()
            if loc.placed is not None:
                decision = guard.check_edit(loc.placed)
                row["guard"] = {"allowed": decision.allowed, "reasons": [redact(r) for r in decision.reasons]}
            edits.append(row)
        problems = [f"{r['path']}:{r['recorded_line']}: {r['how']} {redact(r['detail'])}".strip()
                    for r in edits if r["line"] is None]
        problems += [f"{r['path']}:{r['line']}: guard blocks: {'; '.join(r['guard']['reasons'])}"
                     for r in edits if r.get("guard") and not r["guard"]["allowed"]]
        n_problems += len(problems)
        missing = [i for i in batch.site_ids if i not in sites]
        batches.append({"id": batch.id, "risk": batch.risk, "n_sites": len(batch.site_ids), "n_edits": len(located),
                        "files": sorted({e.path for e in batch.edits}), "ready": bool(located) and not problems,
                        "problems": problems, "unknown_sites": missing, "edits": edits,
                        "note": "" if located else "no recorded edits: its sites will be skipped"})
    argv = _test_argv(repo, cfg)
    decision = guard.check_command(argv, repo)
    if not decision.allowed:
        n_problems += 1
    return {"batches": batches, "n_problems": n_problems,
            "test_command": {"argv": argv, "allowed": decision.allowed,
                             "reasons": [redact(r) for r in decision.reasons]}}


def default_run_dir(plan: Plan, cfg: dict[str, Any], suffix: str) -> Path:
    """``<report.out_dir>/<spec.id>-<suffix>-<timestamp>``, made unique."""
    from ariadne.pipeline import out_dir

    name = _SAFE_NAME.sub("-", f"{plan.spec.id}-{suffix}").strip("-.")[:80] or "apply"
    base = out_dir(cfg).resolve() / f"{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    d, n = base, 1
    while d.exists():
        n += 1
        d = base.with_name(f"{base.name}-{n}")
    return d


def _check_run_dir(run_dir: Path, repo: Path, source: Path | None) -> Path:
    run_dir = run_dir.expanduser().resolve()
    if run_dir.exists() and (not run_dir.is_dir() or any(run_dir.iterdir())):
        raise ValueError(f"run dir {run_dir} already exists and is not empty; pick a new --out")
    if source is not None and run_dir == source.resolve():
        raise ValueError("--out must differ from the --from run dir")
    if run_dir == repo or repo in run_dir.parents:
        raise ValueError(f"run dir {run_dir} must not be inside the target repo {repo}")
    return run_dir


def _write_json(path: Path, obj: Any) -> str:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    return str(path)


def _source_eval(source: Path | None) -> dict[str, Any] | None:
    """The input run's eval.json (recall numbers for the report), when there is one."""
    if source is None or not (source / "eval.json").is_file():
        return None
    try:
        data = json.loads((source / "eval.json").read_text())
    except (json.JSONDecodeError, OSError):
        return None
    return data if isinstance(data, dict) else None


def execute(plan: Plan, sites: dict[str, Site], replay: RecordedEdits, repo: Path, run_dir: Path,
            cfg: dict[str, Any], log: EventLog, guard: Guard, sie: Any, *,
            source: Path | None) -> dict[str, Any]:
    """Branch, baseline snapshot, ``execute_plan`` with the replay planner, then write the artifacts."""
    from ariadne.act.runner import execute_plan
    from ariadne.act.workspace import Workspace
    from ariadne.guard.policy import redact
    from ariadne.pipeline import DEFAULT_BRANCH_PREFIX, drop_generated
    from ariadne.report.report import write_report

    ws = Workspace(repo, guard, log, run_dir=run_dir / "baseline")
    prefix = cfg.get("act", {}).get("work_branch_prefix", DEFAULT_BRANCH_PREFIX)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    branch = ws.start(_SAFE_BRANCH.sub("-", f"{prefix}{plan.spec.id}-apply-{stamp}"))
    touched = sorted({s.path for b in plan.batches if b.status == "pending"
                      for s in (sites[i] for i in b.site_ids if i in sites)}
                     | {e.path for edits in replay.recorded.values() for e in edits})
    if touched:
        ws.snapshot(touched)  # baseline for the diff when the target is not a git repo
    execute_plan(plan, sites, repo, replay, guard, cfg, log)
    diff, generated = drop_generated(ws.diff())
    if generated:
        log.event("apply.diff.generated_dropped", paths=generated)

    artifacts = {"plan": _write_json(run_dir / "plan.json", plan.to_dict()),
                 "sites": _write_json(run_dir / "sites.json", [s.to_dict() for s in sites.values()])}
    (run_dir / "diff.patch").write_text(diff)
    artifacts["diff"] = str(run_dir / "diff.patch")
    md, js = write_report(run_dir, plan.spec, plan, sites, _source_eval(source), sie.usage(), log, guard=guard)
    artifacts["report_md"], artifacts["report_json"] = str(md), str(js)
    return {
        "branch": branch, "artifacts": artifacts,
        "batches": {st: sum(b.status == st for b in plan.batches) for st in _BATCH_STATUSES},
        "site_status": {st: sum(s.status == st for s in sites.values())
                        for st in ("pending", "applied", "rolled_back", "skipped", "failed")},
        "batch_results": [{"id": b.id, "status": b.status, "notes": redact(b.notes)[:300],
                           "files": sorted({e.path for e in b.edits}),
                           "tests": b.test_result.get("summary", "")}
                          for b in plan.batches if b.notes != NOT_SELECTED],
        "guard_blocks": len(guard.blocked()),
    }


def _mode(args: argparse.Namespace) -> str:
    """SIE mode for the guard: offline unless ``--mode`` asks otherwise (no network by default)."""
    return "offline" if args.offline or not args.mode else args.mode


def cmd_apply(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.core.log import EventLog
    from ariadne.features import feature_config
    from ariadne.features._apply_plan_replay import RecordedEdits

    cfg = _config(args)
    fcfg = feature_config(cfg, FEATURE["name"], DEFAULTS)
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"target repo {repo} is not a directory")
    source = args.source.expanduser().resolve() if args.source else None
    plan_path, sites_path = resolve_inputs(source, args.plan, args.sites)
    plan = load_plan(plan_path)
    sites = {s.id: s for s in load_sites(sites_path)}
    synthesized = synthesize_missing_sites(plan, sites)
    previous = {b.id: b.status for b in plan.batches}
    selected = select_batches(plan, args.only, args.skip, args.status)
    if not selected:
        raise ValueError("no batch selected (check --only/--skip/--status)")
    recorded, prior = prepare(plan, sites, selected)
    header: dict[str, Any] = {
        "spec": plan.spec.id, "repo": str(repo), "plan": str(plan_path), "sites": str(sites_path or ""),
        "source_planner": plan.planner, "selected": selected,
        "not_selected": [b for b in previous if b not in selected],
        "previous_status": {b: previous[b] for b in selected}, "synthesized_sites": synthesized,
    }

    if not args.yes:
        log = EventLog(None)
        guard, sie = _guard_and_sie(cfg, log, repo, _mode(args))
        try:
            replay = RecordedEdits(recorded, prior, log, anchor_search=bool(fcfg["anchor_search"]))
            result = preview(plan, sites, selected, replay, repo, guard, cfg)
        finally:
            sie.close()
        _emit({"dry_run": True, **header, **result,
               "hint": "nothing was changed; re-run with --yes to apply the selected batches"})
        return 1 if result["n_problems"] else 0

    run_dir = _check_run_dir(args.out or default_run_dir(plan, cfg, str(fcfg["run_suffix"])), repo, source)
    log = EventLog(run_dir)
    started = time.perf_counter()
    log.event("apply.start", repo=str(repo), plan=str(plan_path), spec=plan.spec.id, selected=selected,
              synthesized_sites=synthesized)
    guard, sie = _guard_and_sie(cfg, log, repo, _mode(args))
    summary: dict[str, Any] = {"dry_run": False, **header, "run_dir": str(run_dir), "sie_mode": sie.mode,
                               "planner": "recorded-plan"}
    try:
        replay = RecordedEdits(recorded, prior, log, anchor_search=bool(fcfg["anchor_search"]))
        summary.update(execute(plan, sites, replay, repo, run_dir, cfg, log, guard, sie, source=source))
    except BaseException as e:
        summary["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        sie.close()
        summary["total_s"] = round(time.perf_counter() - started, 3)
        log.event("apply.done", ok="error" not in summary, total_s=summary["total_s"])
        summary.setdefault("artifacts", {})["summary"] = _write_json(run_dir / "summary.json", summary)
    _emit(summary)
    return 1 if summary["batches"]["rolled_back"] else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("apply", help="execute an existing plan.json against a repo without re-planning (needs --yes)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common(p, spec=False)
    p.add_argument("--from", dest="source", type=Path, default=None,
                   help="run dir holding plan.json (and sites.json, eval.json); read-only")
    p.add_argument("--plan", type=Path, default=None, help="plan JSON (overrides --from's plan.json)")
    p.add_argument("--sites", type=Path, default=None, help="sites JSON (default: --from's sites.json)")
    p.add_argument("--only", default=None, metavar="IDS", help="comma-separated batch ids to run, e.g. b01,b03")
    p.add_argument("--skip", default=None, metavar="IDS", help="comma-separated batch ids to leave out")
    p.add_argument("--status", default=None, metavar="STATUSES",
                   help="only batches with this status in the input plan, e.g. rolled_back,skipped")
    p.add_argument("--out", type=Path, default=None,
                   help="new run dir for the artifacts (default: <report.out_dir>/<spec.id>-apply-<timestamp>)")
    p.add_argument("--yes", action="store_true", help="really edit the repo (default: dry run, nothing changes)")
    p.set_defaults(func=cmd_apply)
