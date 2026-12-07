"""Run doctor: integrity check of one run directory (or every run).

Usage::

    ariadne run-doctor --run runs/offline-migrate-final            # JSON findings, exit 1 on errors
    ariadne run-doctor --run RUN --format text
    ariadne run-doctor --all --format text                         # every run under report.out_dir
    ariadne run-doctor --run RUN --strict                          # warnings fail too
    ariadne run-doctor --run RUN --kind migrate                    # do not guess dry vs migrate

Checks (all read-only):

* **files**      required artifacts per run kind. Every run: ``events.jsonl``, ``plan.json``,
                 ``sites.json``, ``summary.json``; a migrate run (``dry_run: false``) also
                 ``diff.patch``, ``report.json``, ``report.md`` and, when a batch was applied,
                 ``snapshots/``. The kind comes from ``summary.json`` (else the
                 ``pipeline.start`` event, else ``--kind``);
* **json**       every ``*.json`` (including snapshot manifests) parses and has the expected shape;
* **plan**       batch ids unique, statuses valid, every ``site_ids`` entry (batch and edit)
                 names a site in ``sites.json``, edits have a path and non-negative lines;
* **sites**      ids unique, statuses and risk levels valid, an ``applied`` site sits in a kept batch;
* **counts**     ``summary.json`` / ``report.json`` counts (sites, batches, batch and site
                 statuses, candidates) match the files;
* **events**     each line is a JSON object with ``event`` and a numeric ``ts``; timestamps never
                 go backwards; ``pipeline.start`` first and ``pipeline.done`` present; batch
                 outcomes logged agree with ``plan.json``;
* **diff**       ``diff.patch`` parses; every changed file belongs to a kept batch's edits; kept
                 batches with edits show up in the diff;
* **snapshots**  every ``sNNN`` has a manifest whose ``existing`` files are present (and no
                 others); each snapshot's files are files of plan edits, and every applied batch
                 has a snapshot of exactly its edit paths.

Each finding has a ``severity`` (``error`` | ``warning`` | ``info``), a ``check`` and a message.
Exit codes: 0 no errors, 1 errors (or warnings with ``--strict``), 2 bad input.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import as_dict as _obj

FEATURE = {
    "name": "run-doctor",
    "summary": "integrity check of a run directory: required files, JSON, plan/sites/summary/report consistency, "
               "event log order, diff.patch, snapshots (exit 1 on errors)",
    "commands": ["run-doctor"],
}

DEFAULTS: dict[str, Any] = {"max_findings_per_check": 50}
FORMATS: tuple[str, ...] = ("json", "text")
SEVERITIES: tuple[str, ...] = ("error", "warning", "info")
BATCH_STATUSES = frozenset({"pending", "kept", "rolled_back", "skipped"})
SITE_STATUSES = frozenset({"pending", "applied", "rolled_back", "skipped", "failed"})
RISKS = frozenset({"low", "medium", "high"})
COMMON_FILES: tuple[str, ...] = ("events.jsonl", "plan.json", "sites.json", "summary.json")
MIGRATE_FILES: tuple[str, ...] = ("diff.patch", "report.json", "report.md")
_OUTCOME_EVENTS = {"act.batch.kept": "kept", "act.batch.rolled_back": "rolled_back",
                   "act.batch.skipped": "skipped"}


class Doctor:
    """Collects findings for one run directory."""

    def __init__(self, run: Path, kind: str | None = None, limit: int = 50):
        self.run = run
        self.kind_override = kind
        self.limit = limit
        self.findings: list[dict[str, Any]] = []
        self._per_check: Counter[str] = Counter()
        self.data: dict[str, Any] = {}

    def add(self, severity: str, check: str, message: str, **extra: Any) -> None:
        from ariadne.guard.policy import redact

        self._per_check[check] += 1
        if self._per_check[check] > self.limit:
            return
        self.findings.append({"severity": severity, "check": check, "message": redact(message),
                              **{k: v for k, v in extra.items() if v is not None}})

    def load_json(self, name: str) -> Any:
        path = self.run / name
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            self.add("error", "json", f"{name} does not parse: {e}", file=name)
            return None

    def load_events(self) -> list[dict[str, Any]]:
        path = self.run / "events.jsonl"
        out: list[dict[str, Any]] = []
        if not path.is_file():
            return out
        last_ts: float | None = None
        backwards = 0
        for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                self.add("error", "events", f"line {no} is not JSON: {e.msg}", line=no)
                continue
            if not isinstance(rec, dict) or not isinstance(rec.get("event"), str):
                self.add("error", "events", f"line {no} is not an event object (needs an 'event' string)", line=no)
                continue
            ts = rec.get("ts")
            if not isinstance(ts, (int, float)) or isinstance(ts, bool):
                self.add("error", "events", f"line {no} ({rec['event']}) has no numeric ts", line=no)
            else:
                if last_ts is not None and ts < last_ts:
                    backwards += 1
                    self.add("warning", "events", f"line {no} ({rec['event']}): ts goes back {last_ts - ts:.3f}s",
                             line=no)
                last_ts = ts
            rec["_line"] = no
            out.append(rec)
        if not out and path.stat().st_size == 0:
            self.add("error", "events", "events.jsonl is empty")
        self.data["events_backwards"] = backwards
        return out

    def kind(self, summary: Any, events: list[dict[str, Any]]) -> str | None:
        if self.kind_override:
            return self.kind_override
        if isinstance(summary, dict) and isinstance(summary.get("dry_run"), bool):
            return "dry" if summary["dry_run"] else "migrate"
        start = next((e for e in events if e["event"] == "pipeline.start"), None)
        if start and isinstance(start.get("dry_run"), bool):
            return "dry" if start["dry_run"] else "migrate"
        return None

    def check_files(self, kind: str | None, plan: Any) -> None:
        for name in COMMON_FILES:
            if not (self.run / name).is_file():
                self.add("error", "files", f"required file {name} is missing", file=name)
        if kind is None:
            self.add("warning", "files", "run kind unknown (no summary.json / pipeline.start); migrate-only files "
                     "not checked (use --kind)")
            return
        if kind == "migrate":
            for name in MIGRATE_FILES:
                if not (self.run / name).is_file():
                    self.add("error", "files", f"migrate run lacks {name}", file=name)
            applied = [b for b in _batches(plan) if b.get("status") in ("kept", "rolled_back") and b.get("edits")]
            if applied and not (self.run / "snapshots").is_dir():
                self.add("error", "files", f"{len(applied)} batch(es) were applied but snapshots/ is missing")
        elif (self.run / "diff.patch").is_file() and (self.run / "diff.patch").stat().st_size:
            self.add("warning", "files", "dry run has a non-empty diff.patch", file="diff.patch")

    def check_plan_sites(self, plan: Any, sites: Any) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
        site_map: dict[str, dict[str, Any]] = {}
        if sites is not None and not isinstance(sites, list):
            self.add("error", "json", "sites.json must hold a list of sites", file="sites.json")
            sites = None
        for i, s in enumerate(sites or []):
            if not isinstance(s, dict) or not s.get("id"):
                self.add("error", "sites", f"sites.json entry {i} has no id")
                continue
            sid = str(s["id"])
            if sid in site_map:
                self.add("error", "sites", f"duplicate site id {sid}", site=sid)
            site_map[sid] = s
            if s.get("status") not in SITE_STATUSES:
                self.add("error", "sites", f"site {sid} has invalid status {s.get('status')!r}", site=sid)
            if s.get("risk") not in RISKS:
                self.add("warning", "sites", f"site {sid} has unknown risk {s.get('risk')!r}", site=sid)
        if plan is not None and not (isinstance(plan, dict) and isinstance(plan.get("batches"), list)):
            self.add("error", "json", "plan.json must be an object with a 'batches' list", file="plan.json")
        site_batch: dict[str, str] = {}
        seen: set[str] = set()
        for b in _batches(plan):
            bid = str(b.get("id") or "")
            if not bid:
                self.add("error", "plan", "a batch has no id")
                continue
            if bid in seen:
                self.add("error", "plan", f"duplicate batch id {bid}", batch=bid)
            seen.add(bid)
            if b.get("status") not in BATCH_STATUSES:
                self.add("error", "plan", f"batch {bid} has invalid status {b.get('status')!r}", batch=bid)
            for sid in b.get("site_ids") or []:
                if sites is not None and sid not in site_map:
                    self.add("error", "plan", f"batch {bid} references unknown site {sid}", batch=bid, site=sid)
                if sid in site_batch and site_batch[sid] != bid:
                    self.add("warning", "plan", f"site {sid} is in batches {site_batch[sid]} and {bid}", site=sid)
                site_batch[str(sid)] = bid
            for j, e in enumerate(b.get("edits") or []):
                if not isinstance(e, dict) or not e.get("path"):
                    self.add("error", "plan", f"batch {bid} edit {j} has no path", batch=bid)
                    continue
                if int(e.get("start_line") or 0) < 0 or int(e.get("end_line") or 0) < int(e.get("start_line") or 0):
                    self.add("error", "plan", f"batch {bid} edit {j} has a bad line range", batch=bid)
                for sid in e.get("site_ids") or []:
                    if sites is not None and sid not in site_map:
                        self.add("error", "plan", f"batch {bid} edit {j} references unknown site {sid}",
                                 batch=bid, site=sid)
            if b.get("status") == "kept" and isinstance(b.get("test_result"), dict) \
                    and b["test_result"].get("gate_passed") is False:
                self.add("error", "plan", f"batch {bid} is kept but its test gate did not pass", batch=bid)
        status = {str(b.get("id")): b.get("status") for b in _batches(plan)}
        for sid, s in site_map.items():
            if s.get("status") == "applied" and sid in site_batch and status.get(site_batch[sid]) != "kept":
                self.add("error", "sites", f"site {sid} is applied but its batch {site_batch[sid]} is "
                         f"{status.get(site_batch[sid])}", site=sid)
        self.data.update(site_map=site_map, status=status)
        return site_map, status

    def check_counts(self, summary: Any, report: Any, plan: Any, sites: Any, candidates: Any) -> None:
        batches = _batches(plan)
        actual = {"n_sites": len(sites) if isinstance(sites, list) else None,
                  "n_batches": len(batches) if isinstance(plan, dict) else None,
                  "n_candidates": len(candidates.get("candidates") or [])
                  if isinstance(candidates, dict) and isinstance(candidates.get("candidates"), list) else None}
        bstat = Counter(str(b.get("status")) for b in batches)
        sstat = Counter(str(s.get("status")) for s in sites if isinstance(s, dict)) if isinstance(sites, list) else None

        def cmp(source: str, key: str, claimed: Any, real: Any) -> None:
            if claimed is None or real is None:
                return
            if claimed != real:
                self.add("error", "counts", f"{source} {key}={claimed} but the files say {real}", file=source)

        if isinstance(summary, dict):
            for k, v in actual.items():
                cmp("summary.json", k, summary.get(k), v)
            for k, v in _obj(summary.get("batches")).items():
                cmp("summary.json", f"batches.{k}", v, bstat.get(k, 0) if isinstance(plan, dict) else None)
            for k, v in _obj(summary.get("site_status")).items():
                cmp("summary.json", f"site_status.{k}", v, sstat.get(k, 0) if sstat is not None else None)
        elif summary is not None:
            self.add("error", "json", "summary.json must hold an object", file="summary.json")
        if isinstance(report, dict):
            rs = report.get("summary") if isinstance(report.get("summary"), dict) else {}
            cmp("report.json", "summary.n_sites", rs.get("n_sites"), actual["n_sites"])
            cmp("report.json", "summary.n_batches", rs.get("n_batches"), actual["n_batches"])
            for k, v in _obj(rs.get("batch_status")).items():
                cmp("report.json", f"batch_status.{k}", v, bstat.get(k, 0) if isinstance(plan, dict) else None)
            if isinstance(report.get("batches"), list):
                cmp("report.json", "len(batches)", len(report["batches"]), actual["n_batches"])
            if isinstance(report.get("sites"), list):
                cmp("report.json", "len(sites)", len(report["sites"]), actual["n_sites"])
        elif report is not None:
            self.add("error", "json", "report.json must hold an object", file="report.json")

    def check_events(self, events: list[dict[str, Any]], status: dict[str, Any], has_summary: bool) -> None:
        if not events:
            return
        if events[0]["event"] != "pipeline.start":
            self.add("warning", "events", f"first event is {events[0]['event']}, not pipeline.start")
        done = [e for e in events if e["event"] == "pipeline.done"]
        if not done:
            self.add("error" if has_summary else "warning", "events",
                     "no pipeline.done event (run interrupted or still running)")
        elif done[-1] is not events[-1]:
            self.add("info", "events", "events were logged after pipeline.done", line=done[-1]["_line"])
        logged: dict[str, str] = {}
        for e in events:
            if e["event"] in _OUTCOME_EVENTS and e.get("batch"):
                logged[str(e["batch"])] = _OUTCOME_EVENTS[e["event"]]
            if e["event"] == "pipeline.stage" and e.get("ok") is False:
                self.add("error", "events", f"stage {e.get('stage')} failed: {e.get('error') or ''}".strip(),
                         line=e["_line"])
        for bid, outcome in sorted(logged.items()):
            if bid in status and status[bid] != outcome:
                self.add("error", "events", f"events log batch {bid} as {outcome}, plan.json says {status[bid]}",
                         batch=bid)
            elif status and bid not in status:
                self.add("error", "events", f"events mention batch {bid} that plan.json lacks", batch=bid)

    def check_diff(self, plan: Any) -> None:
        from ariadne.features.diffstat import parse_patch

        path = self.run / "diff.patch"
        if not path.is_file():
            return
        try:
            files = parse_patch(path.read_text(encoding="utf-8", errors="replace"))
        except ValueError as e:
            self.add("error", "diff", f"diff.patch does not parse: {e}", file="diff.patch")
            return
        kept_paths: set[str] = set()
        all_paths: set[str] = set()
        for b in _batches(plan):
            paths = {str(e.get("path")) for e in b.get("edits") or [] if isinstance(e, dict)}
            all_paths |= paths
            if b.get("status") == "kept":
                kept_paths |= paths
        diff_paths = {f.path for f in files}
        if isinstance(plan, dict):
            for p in sorted(diff_paths - kept_paths):
                sev = "warning" if p in all_paths else "error"
                self.add(sev, "diff", f"diff.patch changes {p}, which no kept batch edits", file=p)
            for p in sorted(kept_paths - diff_paths):
                self.add("warning", "diff", f"a kept batch edits {p} but diff.patch does not change it", file=p)
        self.data["diff_files"] = sorted(diff_paths)

    def check_snapshots(self, plan: Any) -> None:
        roots = [r for r in (self.run / "snapshots", self.run / "baseline" / "snapshots") if r.is_dir()]
        edit_paths: set[str] = set()
        batch_sets: dict[str, frozenset[str]] = {}
        for b in _batches(plan):
            paths = frozenset(str(e.get("path")) for e in b.get("edits") or [] if isinstance(e, dict) and e.get("path"))
            edit_paths |= paths
            if b.get("status") in ("kept", "rolled_back") and paths:
                batch_sets[str(b.get("id"))] = paths
        run_sets: list[frozenset[str]] = []
        n = 0
        for root in roots:
            is_baseline = root.parent.name == "baseline"
            for snap in sorted(d for d in root.iterdir() if d.is_dir()):
                n += 1
                label = f"{'baseline/' if is_baseline else ''}{snap.name}"
                man_path = snap / "manifest.json"
                if not man_path.is_file():
                    self.add("error", "snapshots", f"snapshot {label} has no manifest.json", snapshot=label)
                    continue
                try:
                    man = json.loads(man_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as e:
                    self.add("error", "json", f"snapshot {label} manifest does not parse: {e}", snapshot=label)
                    continue
                if not isinstance(man, dict) or not isinstance(man.get("existing"), list):
                    self.add("error", "snapshots", f"snapshot {label} manifest lacks an 'existing' list",
                             snapshot=label)
                    continue
                files_dir = snap / "files"
                present = {p.relative_to(files_dir).as_posix() for p in files_dir.rglob("*") if p.is_file()} \
                    if files_dir.is_dir() else set()
                listed = {str(p) for p in man["existing"]}
                for p in sorted(listed - present):
                    self.add("error", "snapshots", f"snapshot {label} lists {p} but the copy is missing",
                             snapshot=label, file=p)
                for p in sorted(present - listed):
                    self.add("warning", "snapshots", f"snapshot {label} holds {p}, which its manifest does not list",
                             snapshot=label, file=p)
                covered = listed | {str(p) for p in man.get("missing") or []}
                if not is_baseline:
                    run_sets.append(frozenset(covered))
                    if isinstance(plan, dict) and covered - edit_paths:
                        self.add("warning", "snapshots", f"snapshot {label} covers files no plan edit touches: "
                                 f"{', '.join(sorted(covered - edit_paths)[:5])}", snapshot=label)
        if isinstance(plan, dict):
            for bid, paths in sorted(batch_sets.items()):
                if paths not in run_sets:
                    self.add("error" if roots else "warning", "snapshots",
                             f"applied batch {bid} has no snapshot of exactly its files", batch=bid)
        self.data["n_snapshots"] = n

    def examine(self) -> dict[str, Any]:
        from ariadne.guard.policy import redact

        events = self.load_events()
        summary = self.load_json("summary.json")
        plan = self.load_json("plan.json")
        sites = self.load_json("sites.json")
        report = self.load_json("report.json")
        candidates = self.load_json("candidates.json")
        self.load_json("eval.json")
        kind = self.kind(summary, events)
        self.check_files(kind, plan)
        _, status = self.check_plan_sites(plan, sites)
        self.check_counts(summary, report, plan, sites, candidates)
        self.check_events(events, status, isinstance(summary, dict))
        self.check_diff(plan)
        self.check_snapshots(plan)
        counts = Counter(f["severity"] for f in self.findings)
        suppressed = {c: n - self.limit for c, n in self._per_check.items() if n > self.limit}
        return {"run": self.run.name, "path": redact(str(self.run)), "kind": kind,
                "ok": counts.get("error", 0) == 0,
                "counts": {s: counts.get(s, 0) for s in SEVERITIES},
                "n_events": len(events), "n_snapshots": self.data.get("n_snapshots", 0),
                "suppressed": suppressed, "findings": self.findings}


def _batches(plan: Any) -> list[dict[str, Any]]:
    if isinstance(plan, dict) and isinstance(plan.get("batches"), list):
        return [b for b in plan["batches"] if isinstance(b, dict)]
    return []


def diagnose(run: Path, *, kind: str | None = None, limit: int = 50) -> dict[str, Any]:
    """All findings for one run directory."""
    return Doctor(run, kind, limit).examine()


def render_text(results: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for r in results:
        c = r["counts"]
        out.append(f"{'OK ' if r['ok'] else 'BAD'} {r['run']} [{r['kind'] or 'unknown kind'}]  "
                   f"{c['error']} error(s), {c['warning']} warning(s), {c['info']} info")
        for f in r["findings"]:
            out.append(f"    {f['severity']:<7} {f['check']:<9} {f['message']}")
        for check, n in r["suppressed"].items():
            out.append(f"    ...     {check:<9} {n} more finding(s) not shown")
    return "\n".join(out) + "\n"


def cmd_run_doctor(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features.runs_list import is_run_dir
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    conf = feature_config(cfg, "run_doctor", DEFAULTS)
    limit = int(args.max_findings if args.max_findings is not None else conf["max_findings_per_check"])
    if limit < 1:
        raise ValueError("--max-findings must be >= 1")
    if bool(args.run) == bool(args.all):
        raise ValueError("give --run RUN (repeatable) or --all")
    if args.run:
        runs = [r.expanduser() for r in args.run]
        for r in runs:
            if not r.is_dir():
                raise ValueError(f"run directory not found: {r}")
    else:
        root = (args.dir or out_dir(cfg)).expanduser()
        if not root.is_dir():
            raise ValueError(f"runs directory not found: {root}")
        runs = [d for d in sorted(root.iterdir()) if is_run_dir(d)]
    results = [diagnose(r, kind=args.kind, limit=limit) for r in runs]
    if args.format == "text":
        print(render_text(results), end="")
    else:
        _emit({"n_runs": len(results), "n_bad": sum(not r["ok"] for r in results), "runs": results}
              if args.all or len(results) > 1 else results[0])
    failed = any(not r["ok"] or (args.strict and r["counts"]["warning"]) for r in results)
    return 1 if failed else 0


def register(sub: Any) -> None:
    p = sub.add_parser("run-doctor", help="integrity check of a run directory (exit 1 on errors)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, action="append", default=None, help="run directory (repeatable), read-only")
    p.add_argument("--all", action="store_true", help="check every run under --dir (default: report.out_dir)")
    p.add_argument("--dir", type=Path, default=None, help="runs root for --all")
    p.add_argument("--kind", choices=("dry", "migrate"), default=None,
                   help="run kind when summary.json cannot tell (default: detect)")
    p.add_argument("--strict", action="store_true", help="exit 1 on warnings too")
    p.add_argument("--max-findings", type=int, default=None, help="findings shown per check (default: config, 50)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_run_doctor)
