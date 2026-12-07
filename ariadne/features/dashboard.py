"""``ariadne dashboard``: one static, offline HTML dashboard over every run in the runs dir.

Usage::

    python -m ariadne dashboard                                   # runs/ -> runs/dashboard.html
    python -m ariadne dashboard --runs runs --out /tmp/dash.html
    python -m ariadne dashboard --spec requests-to-httpx --limit 20 --title "httpx migration"
    python -m ariadne dashboard --out -                           # HTML on stdout
    python -m ariadne dashboard --check                           # exit 1 on failed/incomplete
                                                                  # runs or a recall regression

A run is any non-hidden sub-directory of the runs dir holding ``events.jsonl`` or
``summary.json``. Each run is read (never modified) from whatever it left behind:
``summary.json`` first, then ``events.jsonl`` (start time, stage timings, failures),
``eval.json`` (recall/precision), ``sites.json`` (risk mix, applied sites) and ``plan.json``
(risk mix and batch outcomes when the others are missing). Runs are ordered oldest first by
their ``pipeline.start`` event.

The page holds stat tiles, a problems list, a recall-over-runs line chart, stacked stage
timing bars (seconds or share of run, toggled with CSS only), a per-run risk mix, and a runs
table linking to each run's directory and artifacts (links are relative to the output file;
``--absolute-links`` uses ``file://`` URIs instead). It is pure HTML/CSS/SVG: no JavaScript,
no CDN, a Content-Security-Policy forbids any fetch. Every string taken from a run is
secret-redacted (``ariadne.guard.policy.redact``) and HTML-escaped.

Prints a JSON summary on stdout (with ``--out -`` the JSON goes to stderr instead).
Exit codes: 0 ok, 1 ``--check`` found problems, 2 bad input (missing runs dir, bad --out).

Config (``features.dashboard`` in config/ariadne.json, all optional): ``title``,
``out_name`` (default file name inside the runs dir), ``limit`` (0 = all runs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "dashboard",
    "summary": "static offline HTML dashboard over all runs: runs table, recall/timing/risk SVG charts, links",
    "commands": ["dashboard"],
}

DEFAULTS: dict[str, Any] = {"title": "Ariadne runs dashboard", "out_name": "dashboard.html", "limit": 0}

ARTIFACT_FILES = ("summary.json", "report.md", "report.json", "report.html", "diff.patch", "plan.json",
                  "sites.json", "eval.json", "candidates.json", "events.jsonl")
RECALL_KEYS = ("retrieval", "retrieval_semantic", "retrieval_lexical", "sites", "sites_vs_grep")
_RISKS = ("low", "medium", "high")
_SITE_STATUSES = ("pending", "applied", "rolled_back", "skipped", "failed")
_BATCH_STATUSES = ("kept", "rolled_back", "skipped", "pending")
_ERROR_CHARS = 300


def _read_json(path: Path, warnings: list[str]) -> Any:
    """Parsed JSON of ``path``, or None when it is missing or unreadable (noted in ``warnings``)."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError) as e:
        warnings.append(f"{path.parent.name}/{path.name}: unreadable ({type(e).__name__})")
        return None


def read_events(path: Path) -> list[dict[str, Any]]:
    """Events of a JSONL log with a string ``event``; malformed lines are skipped."""
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and isinstance(rec.get("event"), str):
                events.append(rec)
    return events


def _num(v: Any) -> float | None:
    """A finite number, else None (``json`` accepts ``NaN``/``Infinity``, which break the charts)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _iso(ts: float) -> str:
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except (OverflowError, OSError, ValueError):  # e.g. a millisecond timestamp
        return "?"


def _first(events: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    return next((e for e in events if e["event"] == name), None)


def _stage_timings(summary: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, float]:
    """Seconds per stage: summary.json ``timings``, else the ``pipeline.stage`` events."""
    timings = summary.get("timings")
    if isinstance(timings, dict) and timings:
        return {str(k): v for k, v in ((k, _num(v)) for k, v in timings.items()) if v is not None}
    out: dict[str, float] = {}
    for e in events:
        secs = _num(e.get("seconds"))
        if e["event"] == "pipeline.stage" and isinstance(e.get("stage"), str) and secs is not None:
            out[e["stage"]] = secs
    return out


def _recall(eval_json: Any, summary: dict[str, Any], metric: str) -> dict[str, float]:
    """``metric`` ("recall"/"precision") per eval section; eval.json first, then summary.json."""
    for source in (eval_json, summary.get("eval")):
        if isinstance(source, dict):
            vals = {k: _num(source[k].get(metric)) for k in RECALL_KEYS if isinstance(source.get(k), dict)}
            vals = {k: v for k, v in vals.items() if v is not None}
            if vals:
                return vals
    return {}


def _risk_mix(sites: Any, plan: Any) -> dict[str, int]:
    """Sites per risk level from sites.json, else from plan.json batch site lists."""
    counts: Counter[str] = Counter()
    if isinstance(sites, list):
        counts.update(s.get("risk") for s in sites if isinstance(s, dict))
    elif isinstance(plan, dict) and isinstance(plan.get("batches"), list):
        for b in plan["batches"]:
            if isinstance(b, dict):
                counts[b.get("risk")] += len(b.get("site_ids") or [])
    return {lvl: counts.get(lvl, 0) for lvl in _RISKS}


def _batches(summary: dict[str, Any], plan: Any) -> dict[str, int]:
    """Batch outcomes from summary.json, else counted from plan.json (empty for a plan-only run)."""
    if isinstance(summary.get("batches"), dict):
        return {k: int(v) for k, v in summary["batches"].items() if isinstance(v, int)}
    if isinstance(plan, dict) and isinstance(plan.get("batches"), list) and summary.get("dry_run") is False:
        c = Counter(b.get("status") for b in plan["batches"] if isinstance(b, dict))
        return {st: c.get(st, 0) for st in _BATCH_STATUSES}
    return {}


def _site_status(summary: dict[str, Any], sites: Any) -> dict[str, int]:
    if isinstance(summary.get("site_status"), dict):
        return {k: int(v) for k, v in summary["site_status"].items() if isinstance(v, int)}
    if isinstance(sites, list):
        c = Counter(s.get("status") for s in sites if isinstance(s, dict))
        return {st: c.get(st, 0) for st in _SITE_STATUSES}
    return {}


def _status(summary: dict[str, Any], events: list[dict[str, Any]]) -> tuple[str, str]:
    """("ok" | "failed" | "incomplete", error text)."""
    if summary.get("error"):
        return "failed", str(summary["error"])
    failed = [e.get("stage") for e in events if e["event"] == "pipeline.stage" and e.get("ok") is False]
    if failed:
        return "failed", f"stage(s) failed: {', '.join(map(str, failed))}"
    done = _first(events, "pipeline.done")
    if done is not None and done.get("ok") is False:
        return "failed", "pipeline.done reported ok=false"
    if done is None and not summary:
        last = events[-1]["event"] if events else "no events"
        return "incomplete", f"no summary.json and no pipeline.done (last event: {last})"
    return "ok", ""


def _total_s(summary: dict[str, Any], events: list[dict[str, Any]]) -> float | None:
    done = _first(events, "pipeline.done") or {}
    for v in (summary.get("total_s"), done.get("total_s")):
        if _num(v) is not None:
            return _num(v)
    ts = [t for t in (_num(e.get("ts")) for e in events) if t is not None]
    return round(max(ts) - min(ts), 3) if len(ts) > 1 else None


def _started(run: Path, events: list[dict[str, Any]]) -> float:
    start = _first(events, "pipeline.start") or (events[0] if events else {})
    ts = _num(start.get("ts"))
    if ts is not None:
        return ts
    summary = run / "summary.json"
    return (summary if summary.is_file() else run).stat().st_mtime


def collect_run(run: Path) -> dict[str, Any]:
    """Everything the dashboard shows about one run directory (strings redacted)."""
    from ariadne.guard.policy import redact

    warnings: list[str] = []
    summary = _read_json(run / "summary.json", warnings)
    summary = summary if isinstance(summary, dict) else {}
    events = read_events(run / "events.jsonl")
    start_ev = _first(events, "pipeline.start") or {}
    plan = _read_json(run / "plan.json", warnings)
    sites = _read_json(run / "sites.json", warnings)
    eval_json = _read_json(run / "eval.json", warnings)
    status, error = _status(summary, events)
    started = _started(run, events)
    plan_spec = plan.get("spec", {}).get("id") if isinstance(plan, dict) and isinstance(plan.get("spec"), dict) else None
    spec = summary.get("spec") or start_ev.get("spec") or plan_spec
    dry_run = summary.get("dry_run", start_ev.get("dry_run"))
    n_batches = summary.get("n_batches")
    if n_batches is None and isinstance(plan, dict) and isinstance(plan.get("batches"), list):
        n_batches = len(plan["batches"])
    return {
        "name": redact(run.name),
        "path": str(run),
        "spec": redact(str(spec)) if spec else None,
        "repo": redact(Path(str(summary.get("repo") or start_ev.get("repo") or "")).name) or None,
        "started": started,
        "started_iso": _iso(started),
        "dry_run": dry_run if isinstance(dry_run, bool) else None,
        "sie_mode": summary.get("sie_mode") or (_first(events, "sie.mode") or {}).get("mode"),
        "planner": summary.get("planner") or (_first(events, "planner.init") or {}).get("mode"),
        "status": status,
        "error": redact(error)[:_ERROR_CHARS],
        "total_s": _total_s(summary, events),
        "timings": _stage_timings(summary, events),
        "recall": _recall(eval_json, summary, "recall"),
        "precision": _recall(eval_json, summary, "precision"),
        "n_candidates": summary.get("n_candidates"),
        "n_sites": summary.get("n_sites", len(sites) if isinstance(sites, list) else None),
        "n_batches": n_batches,
        "batches": _batches(summary, plan),
        "site_status": _site_status(summary, sites),
        "risk": _risk_mix(sites, plan),
        "files": [f for f in ARTIFACT_FILES if (run / f).is_file()],
        "warnings": warnings,
    }


def find_runs(runs_dir: Path) -> list[Path]:
    """Run directories under ``runs_dir`` (non-hidden, holding events.jsonl or summary.json)."""
    if not runs_dir.is_dir():
        raise OSError(f"runs dir {runs_dir} is not a directory")
    return sorted(d for d in runs_dir.iterdir()
                  if d.is_dir() and not d.name.startswith((".", "_"))
                  and ((d / "events.jsonl").is_file() or (d / "summary.json").is_file()))


def collect_runs(runs_dir: Path, *, spec: str | None = None, limit: int = 0) -> list[dict[str, Any]]:
    """All runs oldest first (optionally one spec, the newest ``limit``), numbered from 1."""
    runs = [collect_run(d) for d in find_runs(runs_dir)]
    if spec:
        runs = [r for r in runs if r["spec"] == spec]
    runs.sort(key=lambda r: (r["started"], r["name"]))
    if limit > 0:
        runs = runs[-limit:]
    for i, r in enumerate(runs, 1):
        r["index"] = i
    return runs


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Cross-run numbers for the stat tiles."""
    totals = [r["total_s"] for r in runs if r["total_s"] is not None]
    return {
        "by_status": dict(Counter(r["status"] for r in runs)),
        "sites_applied": sum(r["site_status"].get("applied", 0) for r in runs),
        "median_total_s": statistics.median(totals) if totals else None,
        "risk": {lvl: sum(r["risk"][lvl] for r in runs) for lvl in _RISKS},
    }


def find_problems(runs: list[dict[str, Any]]) -> list[str]:
    """Failed/incomplete runs, and the latest run of a spec whose recall fell below an earlier run's."""
    problems = [f'run {r["name"]}: {r["status"]}' + (f' ({r["error"]})' if r["error"] else "")
                for r in runs if r["status"] != "ok"]
    by_spec: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        if r["status"] == "ok":
            by_spec.setdefault(r["spec"] or "?", []).append(r)
    for spec, group in by_spec.items():
        latest, earlier = group[-1], group[:-1]
        for key in ("retrieval", "sites"):
            now = latest["recall"].get(key)
            best = max((r["recall"][key] for r in earlier if key in r["recall"]), default=None)
            if now is not None and best is not None and now < best - 1e-9:
                problems.append(f"spec {spec}: {key} recall regressed to {now:.4f} in latest run "
                                f"{latest['name']} (best earlier {best:.4f})")
    return problems


def link_maker(out: Path | None, absolute: bool):
    """Map an absolute path to an href: relative to ``out``'s directory, else a file:// URI."""
    from urllib.parse import quote

    base = None if (absolute or out is None) else out.resolve().parent

    def href(path: str) -> str:
        p = Path(path)
        if base is not None:
            try:
                return quote(Path(os.path.relpath(p, base)).as_posix())
            except ValueError:  # different drive (Windows)
                pass
        return p.resolve().as_uri()

    return href


def build_dashboard(runs_dir: Path, out: Path | None, *, title: str, spec: str | None = None, limit: int = 0,
                    absolute_links: bool = False) -> tuple[str, dict[str, Any]]:
    """(HTML document, JSON summary) for ``runs_dir``; ``out`` only decides relative links."""
    from ariadne.features._dashboard_page import render_page

    runs_dir = runs_dir.resolve()
    runs = collect_runs(runs_dir, spec=spec, limit=limit)
    stats = aggregate(runs)
    problems = find_problems(runs)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html = render_page(runs, stats, problems, title=title, runs_dir=str(runs_dir), generated=generated,
                       href=link_maker(out, absolute_links))
    summary = {
        "runs_dir": str(runs_dir),
        "n_runs": len(runs),
        **stats,
        "problems": problems,
        "warnings": [w for r in runs for w in r["warnings"]],
        "runs": [{"index": r["index"], "name": r["name"], "spec": r["spec"], "started": r["started_iso"],
                  "status": r["status"], "recall": r["recall"], "total_s": r["total_s"], "risk": r["risk"]}
                 for r in runs],
    }
    return html, summary


def _resolve_out(arg: str | None, runs_dir: Path, fcfg: dict[str, Any]) -> Path | None:
    """None for stdout ("-"); otherwise a file path that is not a directory."""
    if arg == "-":
        return None
    out = Path(arg).expanduser() if arg else runs_dir / str(fcfg["out_name"])
    if out.is_dir():
        raise ValueError(f"--out {out} is a directory; give a file name")
    return out.resolve()


def cmd_dashboard(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    fcfg = feature_config(cfg, "dashboard", DEFAULTS)
    runs_dir = (args.runs.expanduser() if args.runs else out_dir(cfg)).resolve()
    limit = args.limit if args.limit is not None else int(fcfg["limit"] or 0)
    if limit < 0:
        raise ValueError("--limit must be >= 0")
    out = _resolve_out(args.out, runs_dir, fcfg)
    html, summary = build_dashboard(runs_dir, out, title=args.title or str(fcfg["title"]), spec=args.spec,
                                    limit=limit, absolute_links=args.absolute_links)
    if out is None:
        sys.stdout.write(html)
        print(json.dumps({"out": "-", **summary}, default=str), file=sys.stderr)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
        _emit({"out": str(out), "bytes": len(html.encode()), **summary})
    return 1 if args.check and summary["problems"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("dashboard", help="static offline HTML dashboard over all runs (tables + SVG charts)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--runs", type=Path, default=None, help="runs directory (default: config report.out_dir)")
    p.add_argument("--out", default=None,
                   help="output HTML file (default: <runs>/dashboard.html); '-' writes HTML to stdout")
    p.add_argument("--spec", default=None, help="only runs of this spec id")
    p.add_argument("--limit", type=int, default=None, help="only the newest N runs (0 = all)")
    p.add_argument("--title", default=None, help="page title")
    p.add_argument("--absolute-links", action="store_true", help="link run files with file:// URIs")
    p.add_argument("--check", action="store_true",
                   help="exit 1 if a run failed/is incomplete or the latest run's recall regressed")
    p.set_defaults(func=cmd_dashboard)
