"""What should I run next? A prioritized list of ariadne commands, each with the reason for it.

Usage::

    ariadne next-steps                          # JSON list for the current state
    ariadne next-steps --format text            # numbered, readable
    ariadne next-steps --run runs/verify-offline --format md
    ariadne next-steps --repo workspace/targets/simple-salesforce --limit 5

It reads (never writes) the state of this checkout and recommends commands in priority order:

* **config**: config/ariadne.json (``--config``, ``--set``) must load and pass ``config validate``;
  errors come first (``config validate``, ``doctor``); unknown keys add ``config-docs --check``.
* **specs**: no ``specs/*.json`` -> ``spec-new``; specs that no run has used yet -> a ``plan``.
* **runs** (under ``report.out_dir`` or ``--runs-dir``): none yet -> ``doctor --offline`` and a first
  ``plan``. For the latest run (or ``--run``):

  - failed / unfinished run (error, no summary, no ``pipeline.done``) -> ``run-doctor``;
  - a plan without a later migrate of the same spec -> ``plan-check``, ``review``, ``apply --from``;
  - rolled-back batches -> ``bisect`` on the first one and a retry with ``apply --status rolled_back``;
  - pending batches -> resume with ``apply --status pending``;
  - skipped / rolled-back / failed sites (left-over references) -> ``residue --run``;
  - site recall below 1 in eval.json -> ``errors --run``; no eval.json -> ``eval --out``;
  - a migrate run without report.md/report.json -> ``run-doctor``; kept batches with a diff ->
    ``verify-run``, ``checklist`` and ``pr-body``.

  Every spec whose most recent run is a plan with no later migrate gets its own ``apply`` item.

Each item has ``level`` (high / medium / low), ``id``, ``command`` (a shell-quoted command line that
the current parser accepts), ``reason`` and ``run`` / ``spec`` context. Paths are shown relative to
the current directory when possible and home paths as ``~``; text passes through
``guard.policy.redact``. Exit code 0 (``--fail-on high`` exits 1 when a high-level item exists).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "next-steps",
    "summary": "inspect config, specs and the latest run (plan without migrate, rollbacks, residue, missing "
               "report/eval) and recommend the next ariadne commands in priority order, with reasons",
    "commands": ["next-steps"],
}

DEFAULTS: dict[str, Any] = {"limit": 0, "max_unrun_specs": 3}
LEVELS = ("high", "medium", "low")
FORMATS = ("json", "text", "md")
REPO_PLACEHOLDER = "<repo>"


@dataclass
class Step:
    """One recommended command."""

    level: str
    id: str
    argv: list[str]
    reason: str
    run: str | None = None
    spec: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def command(self) -> str:
        return shlex.join(self.argv)

    def to_dict(self, rank: int) -> dict[str, Any]:
        from ariadne.guard.policy import redact

        d = {"priority": rank, "level": self.level, "id": self.id, "command": redact(self.command),
             "reason": redact(self.reason)}
        d.update({k: v for k, v in (("run", self.run), ("spec", self.spec)) if v})
        d.update(self.extra)
        return d


def show_path(path: Path | str) -> str:
    """``path`` relative to the cwd when inside it, else with the home dir as ``~``."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(Path.cwd().resolve())) or "."
    except (ValueError, OSError):
        pass
    home = str(Path.home())
    text = str(p)
    return "~" + text[len(home):] if text == home or text.startswith(home + os.sep) else text


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _run_spec_path(spec_id: str | None, specs: dict[str, Path]) -> str:
    if spec_id and spec_id in specs:
        return show_path(specs[spec_id])
    return f"specs/{spec_id}.json" if spec_id else "<spec.json>"


def load_specs(specs_dir: Path) -> dict[str, Path]:
    """``{spec id: path}`` for every readable spec JSON in ``specs_dir``."""
    out: dict[str, Path] = {}
    if not specs_dir.is_dir():
        return out
    for p in sorted(specs_dir.glob("*.json")):
        doc = _read_json(p)
        sid = doc.get("id") if isinstance(doc, dict) and isinstance(doc.get("id"), str) else p.stem
        out.setdefault(sid, p)
    return out


def _batch_ids(run_dir: Path, event: str) -> list[str]:
    """Batch ids of ``act.batch.<event>`` events, in order."""
    ids: list[str] = []
    try:
        with (run_dir / "events.jsonl").open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if f'"act.batch.{event}"' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                b = ev.get("batch") if isinstance(ev, dict) else None
                if isinstance(b, str) and b not in ids:
                    ids.append(b)
    except OSError:
        pass
    return ids


def _count(value: Any) -> int:
    """A batch/site count from run JSON; anything but a finite non-negative number counts as 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0
    return max(int(value), 0)


def _summary(run_dir: Path) -> dict[str, Any]:
    s = _read_json(run_dir / "summary.json")
    return s if isinstance(s, dict) else {}


def _repo_of(run_dir: Path, summary: dict[str, Any]) -> str | None:
    repo = summary.get("repo")
    if isinstance(repo, str) and repo:
        return repo
    try:
        with (run_dir / "events.jsonl").open(encoding="utf-8", errors="replace") as fh:
            first = json.loads(fh.readline() or "{}")
        repo = first.get("repo") if isinstance(first, dict) else None
        return repo if isinstance(repo, str) and repo else None
    except (OSError, ValueError):
        return None


def config_steps(cfg: dict[str, Any] | None, error: str | None) -> list[Step]:
    from ariadne.features._config_tools_schema import ERROR, validate
    from ariadne.features.config_docs import check_unknown

    if cfg is None:
        return [Step("high", "config-broken", ["ariadne", "config", "validate"],
                     f"the config does not load ({error}); nothing else can run until it does"),
                Step("high", "doctor", ["ariadne", "doctor", "--offline", "--format", "text"],
                     "check the environment once the config loads")]
    from ariadne.features.config_tools import _feature_names

    issues = validate(cfg, _feature_names())
    errors = [i for i in issues if i.level == ERROR]
    steps = []
    if errors:
        steps.append(Step("high", "config-errors", ["ariadne", "config", "validate"],
                          f"{len(errors)} config error(s), first: {errors[0].key}: {errors[0].message}"))
    unknown = check_unknown(cfg)
    if unknown:
        steps.append(Step("low", "config-unknown-keys", ["ariadne", "config-docs", "--check"],
                          f"{len(unknown)} config key(s) no feature reads, e.g. {unknown[0]['key']}"))
    return steps


def run_steps(run_dir: Path, *, specs: dict[str, Path], repo_arg: str | None, later_migrate: bool) -> list[Step]:
    """Recommendations for one run directory."""
    from ariadne.features.runs_list import read_run

    row = read_run(run_dir)
    s = _summary(run_dir)
    run = show_path(run_dir)
    spec_path = _run_spec_path(row.spec, specs)
    repo_rec = _repo_of(run_dir, s)
    repo = repo_arg or (show_path(repo_rec) if repo_rec else REPO_PLACEHOLDER)
    ctx = {"run": run_dir.name, "spec": row.spec}
    steps: list[Step] = []
    done = (run_dir / "events.jsonl").is_file() and _has_event(run_dir, "pipeline.done")

    if row.status in ("error", "broken", "incomplete"):
        why = f"run {run_dir.name} is {row.status}" + (f": {row.error}" if row.error else "")
        steps.append(Step("high", "run-failed", ["ariadne", "run-doctor", "--run", run, "--format", "text"],
                          why + "; check which artefacts are missing or inconsistent", **ctx))
        if row.status == "error" or not done:
            steps.append(Step("medium", "run-timeline", ["ariadne", "tail", "--run", run],
                              "read the event log to see the stage where it stopped", **ctx))
    dry = bool(s.get("dry_run")) if s else row.dry_run is True
    if dry and row.status == "ok":
        if not later_migrate:
            steps.append(Step("medium", "plan-check", ["ariadne", "plan-check", "--run", run],
                              f"{run_dir.name} is a plan ({row.n_batches or 0} batch(es), {row.n_sites or 0} "
                              "site(s)) with no later migrate: validate its edits against the repo first", **ctx))
            steps.append(Step("low", "plan-review", ["ariadne", "review", "--run", run, "--list"],
                              "approve or reject batches before applying them", **ctx))
            steps.append(Step("high", "apply-plan", ["ariadne", "apply", "--repo", repo, "--from", run],
                              "the plan was never applied: dry-run apply shows what would run (add --yes to "
                              f"execute), or run `ariadne migrate --repo {repo} --spec {spec_path}`", **ctx))
        return steps
    if dry:
        return steps

    batches = s.get("batches") if isinstance(s.get("batches"), dict) else {}
    sites = s.get("site_status") if isinstance(s.get("site_status"), dict) else {}
    rolled = _count(batches.get("rolled_back")) or _count(row.rolled_back)
    if rolled:
        ids = _batch_ids(run_dir, "rolled_back")
        first = ids[0] if ids else None
        argv = ["ariadne", "bisect", "--run", run] + (["--batch", first] if first else [])
        steps.append(Step("high", "rollbacks", argv,
                          f"{rolled} batch(es) rolled back ({', '.join(ids[:5]) or 'see events'}): find the "
                          f"edit that breaks the tests{' in ' + first if first else ''}", **ctx,
                          extra={"batches": ids}))
        steps.append(Step("medium", "retry-rolled-back",
                          ["ariadne", "apply", "--repo", repo, "--from", run, "--status", "rolled_back"],
                          "after fixing the cause (spec rule, test mocks), retry only the rolled-back batches "
                          "(dry run; add --yes to execute)", **ctx))
    pending = _count(batches.get("pending"))
    if pending:
        steps.append(Step("high", "pending-batches",
                          ["ariadne", "apply", "--repo", repo, "--from", run, "--status", "pending"],
                          f"{pending} batch(es) never ran (interrupted run): resume them", **ctx))
    left = {k: _count(sites.get(k)) for k in ("skipped", "rolled_back", "failed")}
    if sum(left.values()):
        detail = ", ".join(f"{v} {k}" for k, v in left.items() if v)
        steps.append(Step("medium", "residue", ["ariadne", "residue", "--run", run],
                          f"sites left on the old API ({detail}): list remaining references, expected vs "
                          "unexpected", **ctx))
    ev = _read_json(run_dir / "eval.json")
    if not isinstance(ev, dict):
        steps.append(Step("medium", "missing-eval",
                          ["ariadne", "eval", "--repo", repo, "--spec", spec_path, "--out", f"{run}/eval.json"],
                          "the run has no eval.json: measure retrieval and site recall against AST ground truth",
                          **ctx))
    else:
        recall = (ev.get("sites") or {}).get("recall") if isinstance(ev.get("sites"), dict) else None
        if isinstance(recall, (int, float)) and not isinstance(recall, bool) and recall < 1:
            steps.append(Step("medium", "missed-sites", ["ariadne", "errors", "--run", run],
                              f"site recall is {recall:.2f}: inspect the sites retrieval or extraction missed",
                              **ctx))
    if not (run_dir / "report.md").is_file() or not (run_dir / "report.json").is_file():
        steps.append(Step("medium", "missing-report", ["ariadne", "run-doctor", "--run", run, "--format", "text"],
                          "the migrate run has no report.md/report.json: the report stage did not finish", **ctx))
    kept = _count(batches.get("kept")) or _count(row.kept)
    if kept and (run_dir / "diff.patch").is_file():
        steps.append(Step("medium", "verify", ["ariadne", "verify-run", "--run-dir", run],
                          f"{kept} batch(es) kept: check that diff.patch applies cleanly to the repo", **ctx))
        steps.append(Step("low", "checklist", ["ariadne", "checklist", "--run", run, "--format", "md"],
                          "reviewer checklist of the kept edits", **ctx))
        steps.append(Step("low", "pr-body", ["ariadne", "pr-body", "--run-dir", run],
                          "draft the pull-request description (the PR is opened by the owner)", **ctx))
    return steps


def _has_event(run_dir: Path, name: str) -> bool:
    try:
        with (run_dir / "events.jsonl").open(encoding="utf-8", errors="replace") as fh:
            return any(f'"{name}"' in line for line in fh)
    except OSError:
        return False


@dataclass
class State:
    cfg: dict[str, Any] | None
    cfg_error: str | None
    runs_dir: Path
    specs_dir: Path
    run: Path | None = None
    repo: str | None = None
    max_unrun_specs: int = 3


def _runs(runs_dir: Path) -> list[Any]:
    from ariadne.features.runs_list import collect

    try:
        rows = collect(runs_dir)
    except OSError:
        return []
    return sorted(rows, key=lambda r: (r.ts or 0, r.name))


def recommend(state: State) -> list[Step]:
    """Every recommendation, ordered by level (high first) then by discovery order."""
    steps = config_steps(state.cfg, state.cfg_error)
    specs = load_specs(state.specs_dir)
    if not specs:
        steps.append(Step("high", "no-specs", ["ariadne", "spec-new", "--from", "OLD_MODULE", "--to", "NEW_MODULE",
                                               "--out", "specs/new-spec.json"],
                          f"no migration specs in {show_path(state.specs_dir)}: draft one from the two APIs"))
    rows = _runs(state.runs_dir)
    repo = state.repo
    if state.run is not None:
        target = state.run
    elif rows:
        target = Path(rows[-1].path)
    else:
        target = None
    if target is None:
        spec = show_path(next(iter(specs.values()))) if specs else "<spec.json>"
        steps.append(Step("high", "doctor", ["ariadne", "doctor", "--offline", "--format", "text"],
                          f"no runs under {show_path(state.runs_dir)} yet: check the environment first"))
        steps.append(Step("high", "first-plan", ["ariadne", "plan", "--repo", repo or REPO_PLACEHOLDER, "--spec", spec,
                                                 "--offline"],
                          "start with a dry run: retrieve, confirm and plan without editing anything"))
        return _order(steps)
    if not target.is_dir():
        raise ValueError(f"--run {target} is not a directory")

    def later_migrate(spec: str | None, ts: float | None) -> bool:
        return any(r.spec == spec and r.dry_run is False and (r.ts or 0) > (ts or 0) for r in rows)

    from ariadne.features.runs_list import read_run

    trow = read_run(target)
    steps += run_steps(target, specs=specs, repo_arg=repo, later_migrate=later_migrate(trow.spec, trow.ts))
    # other specs whose most recent run is an unapplied plan
    latest: dict[str, Any] = {}
    for r in rows:
        if r.spec:
            latest[r.spec] = r
    for spec, r in sorted(latest.items()):
        if spec == trow.spec or r.dry_run is not True or r.status != "ok" or later_migrate(spec, r.ts):
            continue
        rd = Path(r.path)
        rrepo = repo or (show_path(_repo_of(rd, _summary(rd)) or REPO_PLACEHOLDER))
        steps.append(Step("medium", "apply-plan", ["ariadne", "apply", "--repo", rrepo, "--from", show_path(rd)],
                          f"spec {spec}: latest run {rd.name} is a plan that was never migrated", run=rd.name,
                          spec=spec))
    used = {r.spec for r in rows if r.spec}
    unrun = [sid for sid in specs if sid not in used]
    if unrun and state.max_unrun_specs > 0:
        rrepo = repo or _guess_repo(rows)
        for sid in unrun[: state.max_unrun_specs]:
            steps.append(Step("low", "unrun-spec", ["ariadne", "plan", "--repo", rrepo, "--spec",
                                                    show_path(specs[sid]), "--offline"],
                              f"spec {sid} has never been run ({len(unrun)} unused spec(s) in total)", spec=sid))
    return _order(steps)


def _guess_repo(rows: list[Any]) -> str:
    for r in reversed(rows):
        rd = Path(r.path)
        rec = _repo_of(rd, _summary(rd))
        if rec:
            return show_path(rec)
    return REPO_PLACEHOLDER


def _order(steps: list[Step]) -> list[Step]:
    seen: set[str] = set()
    out = []
    for st in sorted(steps, key=lambda s: LEVELS.index(s.level)):
        if st.command in seen:
            continue
        seen.add(st.command)
        out.append(st)
    return out


def report(steps: list[Step], state: State, limit: int) -> dict[str, Any]:
    shown = steps[:limit] if limit > 0 else steps
    return {"runs_dir": show_path(state.runs_dir), "run": show_path(state.run) if state.run else None,
            "n_steps": len(steps), "counts": {lv: sum(1 for s in steps if s.level == lv) for lv in LEVELS},
            "steps": [s.to_dict(i) for i, s in enumerate(shown, 1)]}


def render_text(rep: dict[str, Any]) -> str:
    if not rep["steps"]:
        return "Nothing to do: config, specs and the latest run look complete.\n"
    out = []
    for s in rep["steps"]:
        out.append(f"{s['priority']:>2}. [{s['level']}] {s['command']}")
        out.append(f"      {s['reason']}")
    hidden = rep["n_steps"] - len(rep["steps"])
    if hidden:
        out.append(f"... {hidden} more (raise --limit)")
    return "\n".join(out) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    from ariadne.features._plan_ops_io import md_cell

    out = ["# Next steps", ""]
    if not rep["steps"]:
        return "\n".join(out + ["Nothing to do: config, specs and the latest run look complete."]) + "\n"
    out += ["| # | Level | Command | Why |", "|---|---|---|---|"]
    out += [f"| {s['priority']} | {s['level']} | `{s['command'].replace('|', '\\|')}` | {md_cell(s['reason'])} |"
            for s in rep["steps"]]
    return "\n".join(out) + "\n"


def cmd_next_steps(args: argparse.Namespace) -> int:
    from ariadne.core.config import ROOT
    from ariadne.features import feature_config
    from ariadne.features.config_tools import load_effective

    cfg: dict[str, Any] | None
    try:
        cfg, err = load_effective(args.config, args.set), None
    except (ValueError, OSError) as e:
        cfg, err = None, f"{type(e).__name__}: {e}"
    fc = feature_config(cfg or {}, FEATURE["name"], DEFAULTS)
    if args.runs_dir is not None:
        runs_dir = args.runs_dir.expanduser()
    else:
        from ariadne.pipeline import out_dir

        runs_dir = out_dir(cfg or {"report": {"out_dir": "runs"}})
    limit = int(args.limit if args.limit is not None else fc["limit"])
    if limit < 0:
        raise ValueError("--limit must be >= 0")
    state = State(cfg=cfg, cfg_error=err, runs_dir=runs_dir.resolve(),
                  specs_dir=(args.specs_dir.expanduser() if args.specs_dir else ROOT / "specs").resolve(),
                  run=args.run.expanduser().resolve() if args.run else None,
                  repo=show_path(args.repo.expanduser()) if args.repo else None,
                  max_unrun_specs=int(fc["max_unrun_specs"]))
    steps = recommend(state)
    rep = report(steps, state, limit)
    if args.format == "text":
        print(render_text(rep), end="")
    elif args.format == "md":
        print(render_md(rep), end="")
    else:
        print(json.dumps(rep, indent=2, default=str))
    if args.fail_on == "high" and rep["counts"]["high"]:
        return 1
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("next-steps", help="recommend the next ariadne commands from the config, specs and latest "
                                          "run, most important first, each with a reason",
                       description="Prioritized next commands for the current state (read-only).")
    p.add_argument("--run", type=Path, default=None, help="run directory to inspect (default: the latest run)")
    p.add_argument("--runs-dir", type=Path, default=None, help="run root (default: config report.out_dir)")
    p.add_argument("--specs-dir", type=Path, default=None, help="spec directory (default: specs/)")
    p.add_argument("--repo", type=Path, default=None, help="target repo for suggested commands "
                                                         "(default: the repo recorded in the run)")
    p.add_argument("--limit", type=int, default=None, help="show at most N steps (default: all)")
    p.add_argument("--fail-on", choices=("high", "never"), default="never",
                   help="exit 1 when a high-level step exists (default: never)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default: %(default)s)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_next_steps)
