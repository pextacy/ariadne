"""Static validation of a migration plan (plan.json) against a repo, without touching it.

Usage::

    ariadne plan-check --run runs/my-run                       # plan.json + sites.json + snapshots
    ariadne plan-check --run runs/my-run --repo path/to/clone  # repo defaults to summary.json "repo"
    ariadne plan-check --plan plan.json --sites sites.json --repo path/to/clone
    ariadne plan-check --run RUN --line-model base --strict --out report.json

Prints a JSON report and exits 0 when no error was found, 1 when at least one was (with
``--strict`` warnings count too), 2 on bad input (unreadable plan, missing repo...).

Checks, each reported as a finding ``{severity, code, message, batch, edit, path, line, ...}``:

* **edits** -- ``old-text-mismatch`` (old_text differs from the file's lines; the report says
  where the text does occur when it moved), ``bad-range``, ``overlap`` (two edits of one batch
  on overlapping lines of one file, ``./a.py`` and ``a.py`` counted as the same file),
  ``edit-outside-repo`` (absolute, ``..``, ``.git`` or through a symlink), ``missing-file``,
  ``not-a-file``, ``not-utf8``, ``malformed-edit``, ``noop-edit`` (warning);
* **python** -- ``syntax-error`` when a ``.py``/``.pyi`` file stops parsing after a batch
  (``syntax-preexisting`` warning if it never parsed), ``cumulative-syntax-error`` when every
  batch is fine alone but all of them together break the file, ``cross-batch-overlap`` (info:
  the runner re-plans a batch after earlier ones land) -- both in the base line model;
* **sites** (when sites.json, ``--sites`` or a ``sites`` list in the plan is available) --
  ``unknown-site`` (referenced by a batch or edit but missing), ``duplicate-site`` (in two
  batches), ``site-file-missing``, ``site-line-out-of-range``, ``site-path-mismatch``,
  ``edit-site-outside-batch``, ``edit-without-site`` (info), ``site-uncovered`` (info);
* **batches** -- ``empty-batch`` (no sites), ``batch-no-edits`` (severity depends on status),
  ``duplicate-batch-id``, ``invalid-risk``, ``invalid-status``, ``risk-order`` (a batch of
  lower risk after a riskier one; severity from config, default warning),
  ``batch-risk-understated`` (a batch labelled below its riskiest site).

Line model: the runner plans each batch's edits against the files as left by the batches
kept before it, while a dry-run plan previews every batch against the untouched repo.
``--line-model sequential`` simulates the former (a batch lands in memory when its status is
``kept`` or ``pending`` and it has no errors), ``base`` the latter; ``auto`` (default) picks
``base`` when every batch is pending and ``sequential`` otherwise. When the run directory has
``snapshots/``, the earliest pre-batch copy of each file is used as its starting content, so
a finished run is checked against the repo as it was before the run (``--no-snapshots``
uses the repo as it is now).

Snippets in the report pass through ``ariadne.guard.policy.redact``. Config
(``features.plan-check``): ``risk_order_severity`` ("warning" | "error" | "info"),
``snippet_chars``, ``max_findings``, ``use_snapshots``.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "plan-check",
    "summary": "statically validate a plan.json against a repo: old_text drift, overlaps, bad paths, "
               "python syntax, missing sites, empty batches, risk order (exit 1 on errors)",
    "commands": ["plan-check"],
}

DEFAULTS: dict[str, Any] = {
    "risk_order_severity": "warning",
    "snippet_chars": 240,
    "max_findings": 500,
    "use_snapshots": True,
}

SEVERITIES = ("error", "warning", "info")
RISK_RANK = {"low": 0, "medium": 1, "high": 2}
STATUSES = ("pending", "kept", "rolled_back", "skipped")
LANDING_STATUSES = ("pending", "kept")
LINE_MODELS = ("auto", "base", "sequential")
_RUN_ARTIFACTS = frozenset({"plan.json", "sites.json", "report.json", "report.md", "summary.json", "eval.json",
                            "events.jsonl", "diff.patch", "candidates.json"})


@dataclass
class Findings:
    """Collects findings; every user/repo text field is redacted and clipped on the way in."""
    snippet_chars: int = 240
    items: list[dict[str, Any]] = field(default_factory=list)

    def clip(self, text: str) -> str:
        from ariadne.guard.policy import redact

        text = redact(text)
        return text if len(text) <= self.snippet_chars else text[: self.snippet_chars] + "..."

    def add(self, severity: str, code: str, message: str, **context: Any) -> None:
        item: dict[str, Any] = {"severity": severity, "code": code, "message": self.clip(message)}
        for key, value in context.items():
            if value is None:
                continue
            item[key] = self.clip(value) if isinstance(value, str) else value
        self.items.append(item)

    def count(self, severity: str) -> int:
        return sum(1 for f in self.items if f["severity"] == severity)

    def errors_in(self, batch: str) -> int:
        return sum(1 for f in self.items if f["severity"] == "error" and f.get("batch") == batch)


@dataclass
class BatchInfo:
    """A batch of plan.json with its well-formed edits."""
    id: str
    risk: str
    status: str
    site_ids: list[str]
    n_raw_edits: int
    edits: list[Any] = field(default_factory=list)   # IndexedEdit
    landed: bool = False


def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{what} not found: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{what} {path} is not valid JSON: {exc}") from None


def load_sites(path: Path | None, plan_raw: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    """Sites by id from ``path`` (sites.json) or the plan's own ``sites`` list; None if neither exists."""
    if path is not None and path.is_file():
        raw = _read_json(path, "sites file")
    elif isinstance(plan_raw.get("sites"), list):
        raw = plan_raw["sites"]
    else:
        return None
    if not isinstance(raw, list):
        raise ValueError(f"sites must be a JSON list of site objects, got {type(raw).__name__}")
    return {str(s["id"]): s for s in raw if isinstance(s, dict) and "id" in s}


def resolve_inputs(args: argparse.Namespace) -> tuple[Path, Path | None, Path | None, Path]:
    """(plan path, sites path, run dir, repo) from ``--run``/``--plan``/``--sites``/``--repo``."""
    run: Path | None = args.run
    if run is not None and not run.is_dir():
        raise ValueError(f"run directory not found: {run}")
    if args.plan is None and run is None:
        raise ValueError("give --run RUN_DIR or --plan PLAN_JSON")
    plan_path = args.plan or run / "plan.json"
    sites_path = args.sites or (run / "sites.json" if run else None)
    if args.sites is not None and not args.sites.is_file():
        raise ValueError(f"sites file not found: {args.sites}")
    repo = args.repo
    if repo is None and run is not None and (run / "summary.json").is_file():
        summary = _read_json(run / "summary.json", "summary")
        recorded = summary.get("repo") if isinstance(summary, dict) else None
        repo = Path(recorded) if isinstance(recorded, str) and recorded else None
    if repo is None:
        raise ValueError("no --repo given and the run has no summary.json naming one")
    if not repo.is_dir():
        raise ValueError(f"repo directory not found: {repo}")
    return plan_path, sites_path, run, repo.resolve()


def parse_batches(plan_raw: Any, findings: Findings) -> list[BatchInfo]:
    """Batches with well-formed edits; malformed pieces become findings, a bad top level a ValueError."""
    from ariadne.features._plan_validate_edits import IndexedEdit, parse_edit

    if not isinstance(plan_raw, dict) or not isinstance(plan_raw.get("batches"), list):
        raise ValueError("plan must be a JSON object with a 'batches' list")
    out: list[BatchInfo] = []
    for pos, raw in enumerate(plan_raw["batches"]):
        if not isinstance(raw, dict):
            findings.add("error", "malformed-batch", f"batch #{pos} is a {type(raw).__name__}, not an object")
            continue
        bid = str(raw.get("id") or f"#{pos}")
        site_ids = raw.get("site_ids")
        if not isinstance(site_ids, list) or not all(isinstance(s, str) for s in site_ids):
            findings.add("error", "malformed-batch", f"batch {bid}: 'site_ids' is not a list of strings", batch=bid)
            site_ids = []
        edits_raw = raw.get("edits", [])
        if not isinstance(edits_raw, list):
            findings.add("error", "malformed-batch", f"batch {bid}: 'edits' is not a list", batch=bid)
            edits_raw = []
        info = BatchInfo(id=bid, risk=str(raw.get("risk", "")), status=str(raw.get("status", "pending")),
                         site_ids=site_ids, n_raw_edits=len(edits_raw))
        for i, e in enumerate(edits_raw):
            try:
                info.edits.append(IndexedEdit(bid, i, parse_edit(e)))
            except ValueError as exc:
                findings.add("error", "malformed-edit", f"batch {bid} edit {i}: {exc}", batch=bid, edit=i)
        out.append(info)
    return out


def check_batch_labels(batches: list[BatchInfo], findings: Findings, risk_order_severity: str) -> None:
    """Duplicate ids, invalid risk/status values and risk order (low before high)."""
    seen: set[str] = set()
    riskiest: BatchInfo | None = None
    for b in batches:
        if b.id in seen:
            findings.add("error", "duplicate-batch-id", f"batch id {b.id} appears more than once", batch=b.id)
        seen.add(b.id)
        if b.status not in STATUSES:
            findings.add("error", "invalid-status", f"batch {b.id}: status {b.status!r} is not one of {', '.join(STATUSES)}",
                         batch=b.id)
        if b.risk not in RISK_RANK:
            findings.add("error", "invalid-risk", f"batch {b.id}: risk {b.risk!r} is not low, medium or high", batch=b.id)
            continue
        if riskiest is not None and RISK_RANK[b.risk] < RISK_RANK[riskiest.risk]:
            findings.add(risk_order_severity, "risk-order",
                         f"batch {b.id} ({b.risk}) runs after the riskier batch {riskiest.id} ({riskiest.risk}); "
                         "plans should go low -> medium -> high", batch=b.id, after=riskiest.id)
        if riskiest is None or RISK_RANK[b.risk] > RISK_RANK[riskiest.risk]:
            riskiest = b


def check_batch_contents(b: BatchInfo, findings: Findings, line_model: str) -> None:
    """Empty batches and batches whose edit list contradicts their status."""
    if not b.site_ids:
        findings.add("error", "empty-batch",
                     f"batch {b.id} has no sites" + (f" but {b.n_raw_edits} edit(s)" if b.n_raw_edits else ""),
                     batch=b.id)
        return
    if b.n_raw_edits:
        return
    if b.status == "skipped":
        findings.add("info", "batch-no-edits", f"batch {b.id} was skipped without edits", batch=b.id)
    elif b.status in ("kept", "rolled_back"):
        findings.add("error", "batch-no-edits", f"batch {b.id} is {b.status} but records no edits", batch=b.id)
    elif line_model == "base":
        findings.add("warning", "batch-no-edits",
                     f"batch {b.id} has {len(b.site_ids)} site(s) but no planned edit: it will change nothing",
                     batch=b.id)


def check_site_refs(batches: list[BatchInfo], sites: dict[str, dict[str, Any]] | None, findings: Findings) -> None:
    """Sites referenced but missing, sites in two batches, edits pointing at sites of other batches."""
    owner: dict[str, str] = {}
    for b in batches:
        for sid in b.site_ids:
            if sites is not None and sid not in sites:
                findings.add("error", "unknown-site", f"batch {b.id} references site {sid!r}, which is not in sites",
                             batch=b.id, site=sid)
            if sid in owner and owner[sid] != b.id:
                findings.add("error", "duplicate-site", f"site {sid!r} is in batch {owner[sid]} and batch {b.id}",
                             batch=b.id, site=sid)
            owner.setdefault(sid, b.id)
        covered: set[str] = set()
        for ie in b.edits:
            _check_edit_sites(b, ie, sites, findings)
            covered.update(ie.edit.site_ids)
        if b.edits:
            for sid in b.site_ids:
                if sid not in covered:
                    findings.add("info", "site-uncovered", f"site {sid!r} of batch {b.id} has no edit; "
                                 "the runner would mark it skipped", batch=b.id, site=sid)


def _check_edit_sites(b: BatchInfo, ie: Any, sites: dict[str, dict[str, Any]] | None, findings: Findings) -> None:
    if not ie.edit.site_ids:
        findings.add("info", "edit-without-site", f"edit {ie.index} of batch {b.id} names no site", **ie.where)
    for sid in ie.edit.site_ids:
        if sites is not None and sid not in sites:
            findings.add("error", "unknown-site", f"edit references site {sid!r}, which is not in sites",
                         site=sid, **ie.where)
            continue
        if sid not in b.site_ids:
            findings.add("warning", "edit-site-outside-batch", f"edit names site {sid!r}, which is not in batch {b.id}",
                         site=sid, **ie.where)
        site_path = (sites or {}).get(sid, {}).get("path")
        if site_path and Path(str(site_path)).as_posix().removeprefix("./") != Path(ie.edit.path).as_posix().removeprefix("./"):
            findings.add("warning", "site-path-mismatch", f"edit is on {ie.edit.path} but site {sid!r} is in {site_path}",
                         site=sid, **ie.where)


def check_site_files(batches: list[BatchInfo], sites: dict[str, dict[str, Any]], state: Any, findings: Findings) -> None:
    """Every planned site's file exists (before the plan) and its line is inside it."""
    from ariadne.act.editor import _split_lines
    from ariadne.features._plan_validate_edits import resolve_path

    for b in batches:
        for sid in b.site_ids:
            site = sites.get(sid)
            if not site or not isinstance(site.get("path"), str):
                continue
            rel, problem = resolve_path(state.repo, site["path"])
            if rel is None:
                findings.add("error", "site-file-missing", f"site {sid!r}: {problem}", batch=b.id, site=sid,
                             path=site["path"])
                continue
            content = state.base(rel)
            if content is None:
                findings.add("error", "site-file-missing", f"site {sid!r}: {rel} does not exist in the repo",
                             batch=b.id, site=sid, path=rel)
                continue
            line, n = site.get("line"), len(_split_lines(content))
            if isinstance(line, int) and not 1 <= line <= n:
                findings.add("warning", "site-line-out-of-range", f"site {sid!r}: line {line} is outside {rel} ({n} lines)",
                             batch=b.id, site=sid, path=rel, line=line)


def check_risk_labels(batches: list[BatchInfo], sites: dict[str, dict[str, Any]], findings: Findings) -> None:
    """A batch labelled less risky than its riskiest site (the gate order would be wrong)."""
    for b in batches:
        if b.risk not in RISK_RANK:
            continue
        risks = [sites[s].get("risk") for s in b.site_ids if s in sites and sites[s].get("risk") in RISK_RANK]
        top = max(risks, key=RISK_RANK.__getitem__, default=None)
        if top is not None and RISK_RANK[top] > RISK_RANK[b.risk]:
            findings.add("warning", "batch-risk-understated", f"batch {b.id} is labelled {b.risk} but holds a {top}-risk site",
                         batch=b.id)


def _resolve_edit_paths(batches: list[BatchInfo], repo: Path, findings: Findings) -> None:
    """Fill ``rel`` on every edit; edits with an unsafe path are reported and dropped."""
    from ariadne.features._plan_validate_edits import resolve_path

    for b in batches:
        kept = []
        for ie in b.edits:
            rel, problem = resolve_path(repo, ie.edit.path)
            if rel is None:
                findings.add("error", "edit-outside-repo", problem, **ie.where)
                continue
            ie.rel = rel
            kept.append(ie)
        b.edits = kept


def _by_file(edits: list[Any]) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = defaultdict(list)
    for ie in edits:
        out[ie.rel].append(ie)
    return out


def _check_batch(b: BatchInfo, state: Any, findings: Findings) -> dict[str, str]:
    """New contents of every file the batch changes (only meaningful when it has no errors)."""
    from ariadne.features._plan_validate_edits import check_file_edits

    results: dict[str, str] = {}
    for rel, items in _by_file(b.edits).items():
        updated = check_file_edits(rel, items, state, findings.add, findings.clip)
        if updated is not None:
            results[rel] = updated
    return results


def simulate_sequential(batches: list[BatchInfo], state: Any, findings: Findings) -> None:
    """Check each batch against the files as left by the landed batches before it."""
    for b in batches:
        before = findings.errors_in(b.id)
        results = _check_batch(b, state, findings)
        b.landed = b.status in LANDING_STATUSES and findings.errors_in(b.id) == before
        if b.landed:
            for rel, content in results.items():
                state.set(rel, content)
        elif b.status == "kept" and b.edits:
            findings.add("warning", "kept-batch-not-replayable",
                         f"batch {b.id} is kept but its edits do not apply here; later batches are checked "
                         "without it", batch=b.id)


def simulate_base(batches: list[BatchInfo], state: Any, findings: Findings) -> None:
    """Check each batch against the untouched files, then all landing batches together."""
    from ariadne.features._plan_validate_edits import apply_in_memory, overlapping_pairs, syntax_check

    landing: list[Any] = []
    for b in batches:
        before = findings.errors_in(b.id)
        _check_batch(b, state, findings)
        b.landed = b.status in LANDING_STATUSES and findings.errors_in(b.id) == before
        if b.landed:
            landing.extend(b.edits)
    for rel, items in _by_file(landing).items():
        clashes = [(p, c) for p, c in overlapping_pairs(items) if p.batch != c.batch]
        for prev, cur in clashes:
            findings.add("info", "cross-batch-overlap",
                         f"{rel}: batch {cur.batch} edit {cur.index} and batch {prev.batch} edit {prev.index} touch the "
                         f"same lines ({prev.edit.start_line}-{prev.edit.end_line} / {cur.edit.start_line}-{cur.edit.end_line}); "
                         "the later one must be re-planned after the earlier lands", **cur.where, other_batch=prev.batch)
        if clashes or len({ie.batch for ie in items}) < 2:
            continue
        try:
            combined = apply_in_memory(rel, state.get(rel), [ie.edit for ie in items])
        except ValueError:
            continue
        syntax_check(rel, state.get(rel), combined, {"path": rel, "batch": items[-1].batch}, findings.add,
                     code="cumulative-syntax-error", scope=f"all {len({ie.batch for ie in items})} batches together")


def pick_line_model(requested: str, batches: list[BatchInfo]) -> str:
    if requested != "auto":
        return requested
    return "base" if all(b.status == "pending" for b in batches) else "sequential"


def validate(plan_raw: Any, repo: Path, *, sites: dict[str, dict[str, Any]] | None = None,
             overlay: dict[str, Path | None] | None = None, line_model: str = "auto",
             options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run every check; returns the report (``ok`` is False when any error was found)."""
    from ariadne.features._plan_validate_edits import FileState

    opts = {**DEFAULTS, **(options or {})}
    severity = opts["risk_order_severity"]
    if severity not in SEVERITIES:
        raise ValueError(f"risk_order_severity must be one of {', '.join(SEVERITIES)}, got {severity!r}")
    findings = Findings(snippet_chars=int(opts["snippet_chars"]))
    batches = parse_batches(plan_raw, findings)
    model = pick_line_model(line_model, batches)
    state = FileState(repo=repo, overlay=dict(overlay or {}))

    check_batch_labels(batches, findings, severity)
    for b in batches:
        check_batch_contents(b, findings, model)
    check_site_refs(batches, sites, findings)
    if sites is not None:
        check_site_files(batches, sites, state, findings)
        check_risk_labels(batches, sites, findings)
    _resolve_edit_paths(batches, repo, findings)
    (simulate_base if model == "base" else simulate_sequential)(batches, state, findings)
    return _report(batches, findings, model, sites, int(opts["max_findings"]))


def _report(batches: list[BatchInfo], findings: Findings, model: str, sites: dict[str, Any] | None,
            max_findings: int) -> dict[str, Any]:
    order = {s: i for i, s in enumerate(SEVERITIES)}
    items = sorted(findings.items, key=lambda f: order.get(f["severity"], 9))
    counts = {s: findings.count(s) for s in SEVERITIES}
    by_code: dict[str, int] = defaultdict(int)
    for f in items:
        by_code[f["code"]] += 1
    return {
        "ok": counts["error"] == 0,
        "line_model": model,
        "counts": counts,
        "by_code": dict(sorted(by_code.items())),
        "n_batches": len(batches),
        "n_edits": sum(b.n_raw_edits for b in batches),
        "n_files": len({ie.rel for b in batches for ie in b.edits if ie.rel}),
        "sites_checked": sites is not None,
        "batches": [{"id": b.id, "risk": b.risk, "status": b.status, "n_sites": len(b.site_ids),
                     "n_edits": b.n_raw_edits, "errors": findings.errors_in(b.id), "landed": b.landed}
                    for b in batches],
        "findings": items[:max_findings] if max_findings >= 0 else items,
        "findings_truncated": max(0, len(items) - max_findings) if max_findings >= 0 else 0,
    }


def cmd_plan_check(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._plan_validate_edits import load_snapshot_overlay

    opts = feature_config(_config(args), "plan-check", DEFAULTS)
    if args.max_findings is not None:
        opts["max_findings"] = args.max_findings
    plan_path, sites_path, run_dir, repo = resolve_inputs(args)
    plan_raw = _read_json(plan_path, "plan")
    if not isinstance(plan_raw, dict):
        raise ValueError(f"plan {plan_path} must be a JSON object")
    sites = load_sites(sites_path, plan_raw)
    use_snapshots = opts["use_snapshots"] and not args.no_snapshots and run_dir is not None
    overlay = load_snapshot_overlay(run_dir) if use_snapshots else {}
    report = validate(plan_raw, repo, sites=sites, overlay=overlay, line_model=args.line_model, options=opts)
    report = {"plan": str(plan_path), "repo": str(repo), "snapshot_files": len(overlay), **report}
    if args.out:
        out = args.out.expanduser().resolve()
        inputs = {p.expanduser().resolve() for p in (plan_path, sites_path) if p is not None}
        if out in inputs or out.is_dir() or (run_dir is not None and out.parent == run_dir.resolve()
                                             and out.name in _RUN_ARTIFACTS):
            raise ValueError(f"--out {out} would overwrite an input or a run artifact; write the report elsewhere")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    _emit(report)
    failing = report["counts"]["error"] + (report["counts"]["warning"] if args.strict else 0)
    return 1 if failing else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("plan-check", help="statically validate a plan.json against a repo (exit 1 on errors)",
                       description="Check a plan's edits, sites and batches against the repo without changing it.")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, default=None, help="run directory (plan.json, sites.json, snapshots/, summary.json)")
    p.add_argument("--plan", type=Path, default=None, help="plan JSON (default: RUN/plan.json)")
    p.add_argument("--sites", type=Path, default=None, help="sites JSON (default: RUN/sites.json or the plan's 'sites')")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the repo in RUN/summary.json)")
    p.add_argument("--line-model", choices=LINE_MODELS, default="auto",
                   help="base: every batch against the untouched repo; sequential: after the batches landed "
                        "before it; auto: base if all batches are pending")
    p.add_argument("--no-snapshots", action="store_true", help="ignore RUN/snapshots; check against the repo as it is now")
    p.add_argument("--strict", action="store_true", help="exit 1 on warnings too")
    p.add_argument("--max-findings", type=int, default=None, help="cap the findings listed (default: config, 500)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report to this file")
    p.set_defaults(func=cmd_plan_check)
