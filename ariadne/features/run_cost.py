"""Run cost: usage accounting and an estimated dollar cost for one run, or every run.

Usage::

    ariadne run-cost --run runs/offline-migrate-final                # JSON on stdout
    ariadne run-cost --run RUN --format md                           # markdown tables
    ariadne run-cost --all --format csv                              # one CSV row per run
    ariadne run-cost --all --dir /path/to/runs --spec 'requests-*' --since 2026-12-04
    ariadne run-cost --run RUN --set 'features.run_cost.prices.compute_usd_per_hour=1.2'
    ariadne run-cost --run RUN --set 'features.run_cost.prices.llm.claude-opus-5-5.input_per_mtok=5'

Sources (read-only): ``summary.json`` (``planner_usage``, ``sie_usage``, ``timings``,
``total_s``) first, then ``events.jsonl`` (``planner.call`` usage, ``sie.<capability>``
calls, ``pipeline.stage`` seconds, ``act.tests`` durations), then ``plan.json`` /
``sites.json`` for counts. Reported per run:

* **llm**       planner calls and tokens in/out/cache (actual, from the API usage) plus the
                planner's own estimate of input tokens; per stage (``plan`` vs ``act``) and
                per batch. Offline planners (``offline-rules``) make no LLM call: 0 tokens, $0;
* **sie**       calls, items, ms, live vs offline calls per capability;
* **time**      wall seconds per pipeline stage, ``total_s`` and test-gate seconds (baseline
                run + one entry per gated batch);
* **cost**      estimated USD = LLM tokens x price + live SIE items x price + wall-clock hours x
                compute price, with the per-site, per-applied-site and per-batch shares.

Honesty: a number the run did not record is ``null``, never ``0`` (a crashed run with no
summary has no SIE totals unless its events have them; an LLM planner with no usage logged has
unknown tokens and therefore unknown LLM cost). ``cost.complete`` says whether every component
was known. Prices are list-price estimates from config, not a bill.

Config (``features.run_cost``, optional): ``prices`` with ``llm`` (per model name or mode:
``input_per_mtok``, ``output_per_mtok``, ``cache_read_per_mtok``, ``cache_write_per_mtok``;
``default`` applies to unknown models), ``sie_per_1k_items`` (per capability or ``default``,
live calls only - offline SIE runs locally) and ``compute_usd_per_hour`` (wall-clock runner
cost). Exit codes: 0 ok, 2 bad input.
"""
from __future__ import annotations

import argparse
import copy
import csv
import fnmatch
import io
import json
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "run-cost",
    "summary": "cost/usage accounting of a run (or all runs): LLM tokens, SIE calls, stage and test-gate time, "
               "estimated USD per run/site/batch (json, md or csv)",
    "commands": ["run-cost"],
}

OFFLINE_MODELS: tuple[str, ...] = ("offline-rules", "offline", "rules", "none")
DEFAULTS: dict[str, Any] = {
    "prices": {
        "llm": {
            "default": {"input_per_mtok": 4.0, "output_per_mtok": 20.0, "cache_read_per_mtok": 0.4,
                        "cache_write_per_mtok": 5.0},
            "offline-rules": {"input_per_mtok": 0.0, "output_per_mtok": 0.0, "cache_read_per_mtok": 0.0,
                              "cache_write_per_mtok": 0.0},
        },
        "sie_per_1k_items": {"default": 0.0},
        "compute_usd_per_hour": 0.48,
    },
}
FORMATS: tuple[str, ...] = ("json", "md", "csv")
TOKEN_KEYS: tuple[str, ...] = ("input_tokens", "output_tokens", "cache_read_input_tokens",
                               "cache_creation_input_tokens")
CSV_COLUMNS: tuple[str, ...] = (
    "run", "spec", "dry_run", "planner_mode", "llm_calls", "input_tokens", "output_tokens", "sie_calls",
    "sie_live_calls", "total_s", "test_gate_s", "n_sites", "n_applied", "llm_usd", "sie_usd", "compute_usd",
    "total_usd", "usd_per_site", "complete")


def _json(path: Path, problems: list[str]) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError) as e:
        problems.append(f"{path.name}: {type(e).__name__}")
        return None


def _events(path: Path, problems: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.is_file():
        return out
    bad = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(rec, dict) and isinstance(rec.get("event"), str):
            out.append(rec)
        else:
            bad += 1
    if bad:
        problems.append(f"events.jsonl: {bad} malformed line(s)")
    return out


def _num(v: Any) -> float | int | None:
    """``v`` if it is a real number (ints stay ints), else None."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _llm_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Planner calls from ``planner.call`` events, split by stage and batch."""
    stage, batch = "plan", None
    calls: list[dict[str, Any]] = []
    for e in events:
        name = e["event"]
        if name == "pipeline.stage.start":
            stage = str(e.get("stage") or stage)
        elif name == "act.batch.start":
            batch = e.get("batch")
        elif name == "planner.call":
            usage = e.get("usage") if isinstance(e.get("usage"), dict) else {}
            calls.append({"stage": stage, "batch": e.get("batch") or (batch if stage == "act" else None),
                          "mode": e.get("mode"), "model": e.get("model"),
                          **{k: _num(usage.get(k)) for k in TOKEN_KEYS},
                          "est_input_tokens": _num(usage.get("est_input_tokens"))})
    return calls


def _sum(rows: list[dict[str, Any]], key: str) -> float | None:
    """Sum of ``key`` over ``rows``; None when any row did not record it (a partial sum would under-report)."""
    vals = [r.get(key) for r in rows]
    return sum(vals) if vals and None not in vals else None


def llm_usage(summary: dict[str, Any] | None, events: list[dict[str, Any]]) -> dict[str, Any]:
    pu = (summary or {}).get("planner_usage") if isinstance((summary or {}).get("planner_usage"), dict) else None
    calls = _llm_from_events(events)
    out: dict[str, Any] = {"mode": None, "model": None, "calls": None, "source": None,
                           **{k: None for k in TOKEN_KEYS}, "est_input_tokens": None, "by_stage": {}}
    if pu:
        out.update(source="summary", mode=pu.get("mode"), model=pu.get("model"), calls=pu.get("calls"))
        for k in (*TOKEN_KEYS, "est_input_tokens"):
            out[k] = _num(pu.get(k))
    elif calls:
        out.update(source="events", mode=calls[-1]["mode"], model=calls[-1]["model"], calls=len(calls))
        for k in (*TOKEN_KEYS, "est_input_tokens"):
            out[k] = _sum(calls, k)
    else:
        init = next((e for e in events if e["event"] == "planner.init"), None)
        if init:
            out.update(mode=init.get("mode"), model=init.get("model"), source="events")
    offline = out["mode"] in OFFLINE_MODELS
    if offline:
        for k in TOKEN_KEYS:  # rule-based planning makes no API call: zero is a real measurement
            out[k] = 0 if out[k] is None else out[k]
        out["calls"] = out["calls"] if out["calls"] is not None else len(calls)
    for stage in sorted({c["stage"] for c in calls}):
        rows = [c for c in calls if c["stage"] == stage]
        row = {"calls": len(rows), **{k: _sum(rows, k) for k in (*TOKEN_KEYS, "est_input_tokens")}}
        if offline:
            row.update({k: row[k] or 0 for k in TOKEN_KEYS})
        out["by_stage"][stage] = row
    out["_calls"] = calls
    return out


def sie_usage(summary: dict[str, Any] | None, events: list[dict[str, Any]]) -> dict[str, Any] | None:
    su = (summary or {}).get("sie_usage")
    if isinstance(su, dict) and su:
        return {cap: {k: v.get(k) for k in ("calls", "items", "total_ms", "live_calls", "offline_calls",
                                            "fallbacks", "mode")}
                for cap, v in sorted(su.items()) if isinstance(v, dict)}
    caps: dict[str, dict[str, Any]] = {}
    for e in events:
        name = e["event"]
        if not name.startswith("sie.") or name == "sie.mode":
            continue
        c = caps.setdefault(name[4:], {"calls": 0, "items": 0, "total_ms": 0.0, "live_calls": 0,
                                       "offline_calls": 0, "fallbacks": 0, "mode": None})
        c["calls"] += 1
        c["items"] += int(_num(e.get("n")) or 1)
        c["total_ms"] = round(c["total_ms"] + (_num(e.get("ms")) or 0.0), 3)
        mode = str(e.get("mode") or "")
        c["live_calls" if mode == "live" else "offline_calls"] += 1
        c["fallbacks"] += 1 if e.get("fallback") else 0
        c["mode"] = mode if c["mode"] in (None, mode) else "mixed"
    return caps or None


def stage_times(summary: dict[str, Any] | None, events: list[dict[str, Any]]) -> dict[str, Any]:
    timings = (summary or {}).get("timings")
    stages = {k: _num(v) for k, v in timings.items()} if isinstance(timings, dict) else {}
    if not stages:
        stages = {str(e.get("stage")): _num(e.get("seconds")) for e in events
                  if e["event"] == "pipeline.stage" and e.get("stage")}
    total = _num((summary or {}).get("total_s"))
    source = "summary" if total is not None else None
    if total is None:
        done = next((e for e in events if e["event"] == "pipeline.done"), None)
        total = _num((done or {}).get("total_s"))
        if total is None and len(events) >= 2 and _num(events[0].get("ts")) and _num(events[-1].get("ts")):
            total, source = round(events[-1]["ts"] - events[0]["ts"], 3), "event-span"
        elif total is not None:
            source = "events"
    return {"stages_s": stages or None, "total_s": total, "total_source": source}


def test_gate(events: list[dict[str, Any]]) -> dict[str, Any]:
    batch: str | None = None
    runs: list[dict[str, Any]] = []
    for e in events:
        if e["event"] == "act.batch.start":
            batch = e.get("batch")
        elif e["event"] == "act.tests":
            runs.append({"batch": batch or "(baseline)", "duration_s": _num(e.get("duration_s")),
                         "passed": e.get("passed")})
    durs = [r["duration_s"] for r in runs]
    total = round(sum(d for d in durs if d is not None), 3) if runs and None not in durs else None
    return {"runs": runs, "n_runs": len(runs), "total_s": total if runs else 0.0}


def _llm_price(prices: dict[str, Any], mode: Any, model: Any) -> dict[str, float]:
    table = prices.get("llm") or {}
    for key in (model, mode):
        if isinstance(key, str) and isinstance(table.get(key), dict):
            return {**(table.get("default") or {}), **table[key]}
    return dict(table.get("default") or {})


def llm_usd(tokens: dict[str, Any], price: dict[str, float]) -> float | None:
    pairs = (("input_tokens", "input_per_mtok"), ("output_tokens", "output_per_mtok"),
             ("cache_read_input_tokens", "cache_read_per_mtok"), ("cache_creation_input_tokens", "cache_write_per_mtok"))
    if tokens.get("input_tokens") is None or tokens.get("output_tokens") is None:
        return None
    return sum((tokens.get(t) or 0) / 1e6 * float(price.get(p) or 0.0) for t, p in pairs)


def sie_usd(sie: dict[str, Any] | None, prices: dict[str, Any]) -> float | None:
    if sie is None:
        return None
    table = prices.get("sie_per_1k_items") or {}
    total = 0.0
    for cap, c in sie.items():
        calls, live, items = c.get("calls") or 0, c.get("live_calls") or 0, c.get("items") or 0
        live_items = items * (live / calls) if calls else 0
        total += live_items / 1000 * float(table.get(cap, table.get("default", 0.0)) or 0.0)
    return total


def _r(x: float | None, n: int = 4) -> float | None:
    return None if x is None else round(x, n)


def _spec(summary: dict[str, Any] | None, plan: Any) -> str | None:
    if summary and isinstance(summary.get("spec"), str):
        return summary["spec"]
    spec = plan.get("spec") if isinstance(plan, dict) else None
    return spec.get("id") if isinstance(spec, dict) else (spec if isinstance(spec, str) else None)


def account(run: Path, prices: dict[str, Any]) -> dict[str, Any]:
    """Usage and estimated cost of one run directory."""
    from ariadne.guard.policy import redact

    problems: list[str] = []
    summary = _json(run / "summary.json", problems)
    summary = summary if isinstance(summary, dict) else None
    events = _events(run / "events.jsonl", problems)
    plan = _json(run / "plan.json", problems)
    sites = _json(run / "sites.json", problems)
    llm = llm_usage(summary, events)
    calls = llm.pop("_calls")
    sie = sie_usage(summary, events)
    times = stage_times(summary, events)
    gate = test_gate(events)
    price = _llm_price(prices, llm["mode"], llm["model"])
    rate = float(prices.get("compute_usd_per_hour") or 0.0)

    l_usd, s_usd = llm_usd(llm, price), sie_usd(sie, prices)
    c_usd = times["total_s"] / 3600 * rate if times["total_s"] is not None else None
    parts = [l_usd, s_usd, c_usd]
    total = sum(p for p in parts if p is not None) if any(p is not None for p in parts) else None
    n_sites = len(sites) if isinstance(sites, list) else _num((summary or {}).get("n_sites"))
    n_applied = (sum(1 for s in sites if isinstance(s, dict) and s.get("status") == "applied")
                 if isinstance(sites, list) else ((summary or {}).get("site_status") or {}).get("applied"))

    batches: list[dict[str, Any]] = []
    plan_batches = plan.get("batches") if isinstance(plan, dict) else None
    for b in plan_batches if isinstance(plan_batches, list) else []:
        if not isinstance(b, dict):
            continue
        bid = str(b.get("id"))
        bcalls = [c for c in calls if c["batch"] == bid]
        btok = {k: _sum(bcalls, k) for k in TOKEN_KEYS} if bcalls else {k: None for k in TOKEN_KEYS}
        if bcalls and llm["mode"] in OFFLINE_MODELS:
            btok = {k: v or 0 for k, v in btok.items()}
        gate_s = [r["duration_s"] for r in gate["runs"] if r["batch"] == bid]
        g = sum(d for d in gate_s if d is not None) if gate_s else (0.0 if events else None)
        bl = llm_usd(btok, price) if bcalls else (0.0 if events else None)
        bc = g * rate / 3600 if g is not None else None
        batches.append({"batch": bid, "status": b.get("status"), "n_sites": len(b.get("site_ids") or []),
                        "llm_calls": len(bcalls), "input_tokens": btok["input_tokens"],
                        "output_tokens": btok["output_tokens"], "test_gate_s": _r(g, 3), "llm_usd": _r(bl),
                        "test_gate_usd": _r(bc), "usd": _r((bl or 0) + (bc or 0) if bl is not None or bc is not None
                                                          else None)})
    return {
        "run": run.name, "path": redact(str(run)),
        "spec": _spec(summary, plan),
        "dry_run": (summary or {}).get("dry_run"),
        "llm": llm, "sie": sie, "time": {**times, "test_gate_s": gate["total_s"], "test_gate_runs": gate["runs"]},
        "counts": {"n_sites": n_sites, "n_applied": n_applied, "n_batches": len(batches) if isinstance(plan_batches, list) else None},
        "prices_used": {"llm": price, "compute_usd_per_hour": rate},
        "cost": {"llm_usd": _r(l_usd), "sie_usd": _r(s_usd), "compute_usd": _r(c_usd), "total_usd": _r(total),
                 "complete": None not in parts,
                 "usd_per_site": _r(total / n_sites, 6) if total is not None and n_sites else None,
                 "usd_per_applied_site": _r(total / n_applied, 6) if total is not None and n_applied else None},
        "batches": batches,
        "problems": problems,
    }


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if v else "0"
    return str(v)


def _flat(r: dict[str, Any]) -> dict[str, Any]:
    return {"run": r["run"], "spec": r["spec"], "dry_run": r["dry_run"], "planner_mode": r["llm"]["mode"],
            "llm_calls": r["llm"]["calls"], "input_tokens": r["llm"]["input_tokens"],
            "output_tokens": r["llm"]["output_tokens"],
            "sie_calls": sum(c.get("calls") or 0 for c in r["sie"].values()) if r["sie"] else None,
            "sie_live_calls": sum(c.get("live_calls") or 0 for c in r["sie"].values()) if r["sie"] else None,
            "total_s": r["time"]["total_s"], "test_gate_s": r["time"]["test_gate_s"],
            "n_sites": r["counts"]["n_sites"], "n_applied": r["counts"]["n_applied"],
            **{k: r["cost"][k] for k in ("llm_usd", "sie_usd", "compute_usd", "total_usd", "usd_per_site",
                                         "complete")}}


def render_csv(reports: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in reports:
        w.writerow({k: "" if v is None else v for k, v in _flat(r).items()})
    return buf.getvalue()


def render_md(reports: list[dict[str, Any]]) -> str:
    out = ["## Run cost", "", "| Run | Spec | Planner | LLM in/out tok | SIE calls (live) | Total s | Test gate s | "
           "USD total | USD/site | Complete |", "|---|---|---|--:|--:|--:|--:|--:|--:|---|"]
    for r in reports:
        f = _flat(r)
        out.append(f"| {f['run']} | {_fmt(f['spec'])} | {_fmt(f['planner_mode'])} | {_fmt(f['input_tokens'])}/"
                   f"{_fmt(f['output_tokens'])} | {_fmt(f['sie_calls'])} ({_fmt(f['sie_live_calls'])}) | "
                   f"{_fmt(f['total_s'])} | {_fmt(f['test_gate_s'])} | {_fmt(f['total_usd'])} | "
                   f"{_fmt(f['usd_per_site'])} | {'yes' if f['complete'] else 'no'} |")
    if len(reports) == 1:
        r = reports[0]
        out += ["", "### Stages (seconds)", "", "| Stage | Seconds |", "|---|--:|"]
        out += [f"| {k} | {_fmt(v)} |" for k, v in (r["time"]["stages_s"] or {}).items()]
        out += ["", "### SIE per capability", "", "| Capability | Calls | Items | ms | Live | Offline |",
                "|---|--:|--:|--:|--:|--:|"]
        out += [f"| {cap} | {_fmt(c.get('calls'))} | {_fmt(c.get('items'))} | {_fmt(c.get('total_ms'))} | "
                f"{_fmt(c.get('live_calls'))} | {_fmt(c.get('offline_calls'))} |" for cap, c in (r["sie"] or {}).items()]
        active = [b for b in r["batches"] if b["llm_calls"] or b["test_gate_s"]]
        if active:
            out += ["", "### Batches", "", "| Batch | Status | LLM calls | In tok | Out tok | Test gate s | USD |",
                    "|---|---|--:|--:|--:|--:|--:|"]
            out += [f"| {b['batch']} | {_fmt(b['status'])} | {b['llm_calls']} | {_fmt(b['input_tokens'])} | "
                    f"{_fmt(b['output_tokens'])} | {_fmt(b['test_gate_s'])} | {_fmt(b['usd'])} |" for b in active]
    return "\n".join(out) + "\n"


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _runs(args: argparse.Namespace, cfg: dict[str, Any]) -> list[Path]:
    from ariadne.features.runs_list import is_run_dir, parse_since, read_run
    from ariadne.pipeline import out_dir

    if bool(args.run) == bool(args.all):
        raise ValueError("give --run RUN (repeatable) or --all")
    if args.run:
        runs = [r.expanduser() for r in args.run]
        for r in runs:
            if not r.is_dir():
                raise ValueError(f"run directory not found: {r}")
        return runs
    root = (args.dir or out_dir(cfg)).expanduser()
    if not root.is_dir():
        raise ValueError(f"runs directory not found: {root}")
    since = parse_since(args.since)
    picked = []
    for d in sorted(root.iterdir()):
        if not is_run_dir(d):
            continue
        if args.spec or since is not None:
            row = read_run(d)
            if args.spec and not (row.spec and fnmatch.fnmatchcase(row.spec, args.spec)):
                continue
            if since is not None and (row.ts is None or row.ts < since):
                continue
        picked.append(d)
    return picked


def cmd_run_cost(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    conf = feature_config(cfg, "run_cost", {})
    prices = _merge(DEFAULTS["prices"], conf.get("prices") or {})
    if not isinstance(prices.get("llm"), dict):
        raise ValueError("features.run_cost.prices.llm must be an object")
    reports = [account(r, prices) for r in _runs(args, cfg)]
    if args.format == "csv":
        text = render_csv(reports)
    elif args.format == "md":
        text = render_md(reports)
    else:
        totals = [r["cost"]["total_usd"] for r in reports]
        doc = {"n_runs": len(reports), "prices": prices,
               "total_usd": _r(sum(t for t in totals if t is not None)) if any(t is not None for t in totals) else None,
               "runs_with_unknown_cost": [r["run"] for r in reports if not r["cost"]["complete"]],
               "runs": reports}
        text = json.dumps(doc, indent=2, default=str) + "\n"
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir() or out.name in ("summary.json", "plan.json", "report.json", "sites.json",
                                                         "events.jsonl", "eval.json", "diff.patch", "report.md"):
            raise ValueError(f"--out must be a new file path, not {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        _emit({"out": str(out), "format": args.format, "n_runs": len(reports)})
    else:
        print(text, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("run-cost", help="usage/cost accounting of a run or all runs (tokens, SIE, time, USD)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, action="append", default=None, help="run directory (repeatable), read-only")
    p.add_argument("--all", action="store_true", help="every run under --dir (default: report.out_dir)")
    p.add_argument("--dir", type=Path, default=None, help="runs root for --all")
    p.add_argument("--spec", default=None, help="with --all: spec id or shell glob")
    p.add_argument("--since", default=None, help="with --all: YYYY-MM-DD or ISO date-time")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. features.run_cost.prices.compute_usd_per_hour=1 (repeatable)")
    p.set_defaults(func=cmd_run_cost)
