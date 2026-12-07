"""Compare two Ariadne run directories: did the new run get better or worse?

``ariadne compare A B`` treats ``A`` as the baseline and ``B`` as the candidate and reports
(all read-only):

* **modes**      planner / planner model / SIE mode / per-capability SIE modes, dry run, spec
  and repo, flagging every difference (comparing two different specs is a warning);
* **metrics**    recall and precision of every eval group (retrieval, sites, retrieval_semantic,
  retrieval_lexical, sites_vs_grep ...) with deltas;
* **sites**      sites added / removed, and sites whose status, risk, tags or skip reason
  changed, plus per-status and per-risk count deltas;
* **batches**    batch outcome counts (kept / rolled_back / skipped / pending) and per-batch
  differences (status, risk, sites, test gate);
* **timings**    seconds per pipeline stage and in total, with deltas and ratios;
* **diff**       file-level ``diff.patch`` differences: files only in A or B, and files both
  runs edited but differently (line counts and hunk digest);
* **verdict**    ``regressed`` / ``mixed`` / ``improved`` / ``warnings`` / ``no-change`` from
  regressions (a recall metric dropped, more batches rolled back), warnings
  (precision dropped, fewer kept batches, more failed sites, different spec/repo) and
  improvements. Batch outcomes are only judged when both runs finished and both acted (or
  both were dry runs); otherwise a warning says why they were left out.

Usage::

    ariadne compare runs/offline-migrate-1 runs/offline-migrate-final            # JSON
    ariadne compare A B --format md --out /tmp/compare.md                        # markdown
    ariadne compare A B --fail-on-regression    # exit 1 if recall dropped or more rollbacks
    ariadne compare A B --max-items 20 --recall-tolerance 0.01

Missing artifacts are fine (a dry run has no diff.patch, an aborted run no summary.json):
each section says whether it was available in both runs. Text copied from the runs (paths,
skip reasons, repo) goes through the guard's secret redactor before it is printed.

Config (``features.compare`` in config/ariadne.json, all optional): ``recall_tolerance``,
``precision_tolerance`` (absolute drop allowed before flagging), ``max_items`` (rows per list).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "compare",
    "summary": "compare two run directories: recall/precision, sites, batches, timings, modes, diff files",
    "commands": ["compare"],
}

DEFAULTS: dict[str, Any] = {"recall_tolerance": 0.0, "precision_tolerance": 0.0, "max_items": 50}

SITE_FIELDS: tuple[str, ...] = ("status", "risk", "tags", "skip_reason")
_OUTCOME_FIELDS = frozenset({"status", "risk", "tags"})
_MODE_KEYS: tuple[str, ...] = ("spec", "repo", "dry_run", "planner", "planner_model", "sie_mode", "sie_degraded")
_EPS = 1e-9
_TEXT_MAX = 200


def _delta(a: float | None, b: float | None, digits: int = 4) -> float | None:
    return None if a is None or b is None else round(b - a, digits)


def _cap(items: list[Any], limit: int) -> list[Any]:
    return items if limit <= 0 else items[:limit]


def _redact_tree(obj: Any) -> Any:
    """Apply the guard's secret redactor to every string in a JSON-like tree."""
    from ariadne.guard.policy import redact

    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: _redact_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_tree(v) for v in obj]
    return obj


def compare_modes(a: Any, b: Any) -> dict[str, Any]:
    ma, mb = a.modes(), b.modes()
    fields = {k: _mode_row(ma.get(k), mb.get(k)) for k in _MODE_KEYS}
    caps = sorted(set(ma["sie_capabilities"]) | set(mb["sie_capabilities"]))
    cap_rows = {c: _mode_row(ma["sie_capabilities"].get(c), mb["sie_capabilities"].get(c)) for c in caps}
    differences = [k for k, v in fields.items() if v["same"] is False]
    differences += [f"sie.{c}" for c, v in cap_rows.items() if v["same"] is False]
    return {"fields": fields, "sie_capabilities": cap_rows, "differences": differences}


def _mode_row(va: Any, vb: Any) -> dict[str, Any]:
    """``same`` is None when only one run recorded the setting (unknown, not a difference)."""
    same = None if (va is None) != (vb is None) else va == vb
    return {"a": va, "b": vb, "same": same}


def compare_metrics(a: Any, b: Any) -> dict[str, Any]:
    ma, mb = a.metrics(), b.metrics()
    groups = list(dict.fromkeys([*ma, *mb]))
    out: dict[str, Any] = {}
    for g in groups:
        out[g] = {}
        for metric in ("recall", "precision"):
            va, vb = ma.get(g, {}).get(metric), mb.get(g, {}).get(metric)
            out[g][metric] = {"a": va, "b": vb, "delta": _delta(va, vb)}
    return {"available": {"a": bool(ma), "b": bool(mb)}, "groups": out}


def _site_brief(s: dict[str, Any]) -> dict[str, Any]:
    return {"id": s.get("id"), "path": s.get("path"), "line": s.get("line"),
            "risk": s.get("risk"), "status": s.get("status")}


def _count_delta(ca: Counter, cb: Counter) -> dict[str, dict[str, int]]:
    return {k: {"a": ca.get(k, 0), "b": cb.get(k, 0), "delta": cb.get(k, 0) - ca.get(k, 0)}
            for k in sorted(set(ca) | set(cb))}


def compare_sites(a: Any, b: Any, limit: int) -> dict[str, Any]:
    sa, sb = a.site_map(), b.site_map()
    if sa is None or sb is None:
        return {"available": {"a": sa is not None, "b": sb is not None}}
    added = [_site_brief(sb[i]) for i in sb if i not in sa]
    removed = [_site_brief(sa[i]) for i in sa if i not in sb]
    changed: list[dict[str, Any]] = []
    for sid in (i for i in sa if i in sb):
        diffs = {f: [_clip(sa[sid].get(f)), _clip(sb[sid].get(f))] for f in SITE_FIELDS
                 if _norm(sa[sid].get(f)) != _norm(sb[sid].get(f))}
        if diffs:
            changed.append({"id": sid, "path": sb[sid].get("path"), "line": sb[sid].get("line"), "changes": diffs})
    changed.sort(key=lambda c: not (set(c["changes"]) & _OUTCOME_FIELDS))  # status/risk changes first
    field_counts = Counter(f for c in changed for f in c["changes"])
    return {
        "available": {"a": True, "b": True},
        "n": {"a": len(sa), "b": len(sb), "delta": len(sb) - len(sa)},
        "n_added": len(added), "n_removed": len(removed), "n_changed": len(changed),
        "n_unchanged": len(set(sa) & set(sb)) - len(changed),
        "changed_fields": dict(field_counts),
        "by_status": _count_delta(Counter(s.get("status") for s in sa.values()),
                                  Counter(s.get("status") for s in sb.values())),
        "by_risk": _count_delta(Counter(s.get("risk") for s in sa.values()),
                                Counter(s.get("risk") for s in sb.values())),
        "added": _cap(added, limit), "removed": _cap(removed, limit), "changed": _cap(changed, limit),
    }


def _clip(v: Any) -> Any:
    """Long free text (skip reasons list every failing test id) is cut to ``_TEXT_MAX`` chars."""
    return v[:_TEXT_MAX - 1] + "…" if isinstance(v, str) and len(v) > _TEXT_MAX else v


def _norm(v: Any) -> Any:
    return sorted(map(str, v)) if isinstance(v, list) else v


def compare_batches(a: Any, b: Any, limit: int) -> dict[str, Any]:
    oa, ob = a.batch_outcomes(), b.batch_outcomes()
    outcomes = None
    if oa is not None or ob is not None:
        keys = list(dict.fromkeys([*(oa or {}), *(ob or {})]))
        outcomes = {k: {"a": (oa or {}).get(k, 0) if oa is not None else None,
                        "b": (ob or {}).get(k, 0) if ob is not None else None} for k in keys}
        for row in outcomes.values():
            row["delta"] = None if row["a"] is None or row["b"] is None else row["b"] - row["a"]
    ba, bb = a.batches(), b.batches()
    changed: list[dict[str, Any]] = []
    for bid in (i for i in ba if i in bb):
        changes = _batch_changes(ba[bid], bb[bid])
        if changes:
            changed.append({"id": bid, "changes": changes})
    return {
        "available": {"a": oa is not None, "b": ob is not None},
        "outcomes": outcomes,
        "n": {"a": len(ba), "b": len(bb)},
        "only_a": _cap([i for i in ba if i not in bb], limit),
        "only_b": _cap([i for i in bb if i not in ba], limit),
        "n_changed": len(changed),
        "changed": _cap(changed, limit),
    }


def _batch_changes(x: dict[str, Any], y: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {f: [x[f], y[f]] for f in ("status", "risk", "tests_passed", "n_failed") if x[f] != y[f]}
    sx, sy = set(x["site_ids"]), set(y["site_ids"])
    if sx != sy:
        out["sites"] = {"added": len(sy - sx), "removed": len(sx - sy)}
    return out


def compare_timings(a: Any, b: Any) -> dict[str, Any]:
    ta, tb = a.timings(), b.timings()
    stages: dict[str, Any] = {}
    for st in dict.fromkeys([*ta, *tb]):
        va, vb = ta.get(st), tb.get(st)
        ratio = round(vb / va, 3) if va and vb is not None and va > _EPS else None
        stages[st] = {"a": va, "b": vb, "delta": _delta(va, vb, 3), "ratio": ratio}
    tot_a, tot_b = a.total_s(), b.total_s()
    slower = sorted((s for s in stages if (stages[s]["delta"] or 0) > 0), key=lambda s: -stages[s]["delta"])
    return {"available": {"a": bool(ta), "b": bool(tb)}, "stages": stages,
            "total_s": {"a": tot_a, "b": tot_b, "delta": _delta(tot_a, tot_b, 3)},
            "slower_stages": slower}


def compare_diff(a: Any, b: Any, limit: int) -> dict[str, Any]:
    fa, fb = a.diff_files(), b.diff_files()
    if fa is None and fb is None:
        return {"available": {"a": False, "b": False}}
    fa, fb = fa or {}, fb or {}
    changed = [{"path": p, "a": _file_row(fa[p]), "b": _file_row(fb[p])}
               for p in fa if p in fb and fa[p]["digest"] != fb[p]["digest"]]
    identical = [p for p in fa if p in fb and fa[p]["digest"] == fb[p]["digest"]]
    return {
        "available": {"a": a.diff is not None, "b": b.diff is not None},
        "n_files": {"a": len(fa), "b": len(fb)},
        "lines": {side: {"added": sum(f["added"] for f in fs.values()),
                         "removed": sum(f["removed"] for f in fs.values())} for side, fs in (("a", fa), ("b", fb))},
        "only_a": _cap([{"path": p, **_file_row(fa[p])} for p in fa if p not in fb], limit),
        "only_b": _cap([{"path": p, **_file_row(fb[p])} for p in fb if p not in fa], limit),
        "changed": _cap(changed, limit),
        "n_identical": len(identical),
    }


def _file_row(f: dict[str, Any]) -> dict[str, Any]:
    return {"status": f["status"], "added": f["added"], "removed": f["removed"], "hunks": f["hunks"]}


def assess(report: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
    """Regressions (gate ``--fail-on-regression``), warnings and improvements."""
    regressions: list[str] = []
    warnings: list[str] = []
    improvements: list[str] = []
    r_tol, p_tol = float(opts["recall_tolerance"]), float(opts["precision_tolerance"])
    for group, m in report["metrics"]["groups"].items():
        _judge(m["recall"], f"{group} recall", r_tol, regressions, improvements)
        _judge(m["precision"], f"{group} precision", p_tol, warnings, improvements)
    reason = _batches_incomparable(report)
    if reason:
        warnings.append(f"batch outcomes not compared: {reason}")
    else:
        outcomes = report["batches"]["outcomes"] or {}
        _judge_count(outcomes.get("rolled_back"), "rolled-back batches", higher_is_worse=True,
                     bad=regressions, good=improvements)
        _judge_count(outcomes.get("kept"), "kept batches", higher_is_worse=False, bad=warnings, good=improvements)
    failed = (report["sites"].get("by_status") or {}).get("failed")
    _judge_count(failed, "failed sites", higher_is_worse=True, bad=warnings, good=improvements)
    for key in ("spec", "repo"):
        if report["modes"]["fields"][key]["same"] is False:
            warnings.append(f"runs use a different {key}: comparison may be meaningless")
    verdict = ("regressed" if regressions else "mixed" if improvements and warnings
               else "improved" if improvements else "warnings" if warnings else "no-change")
    return {"verdict": verdict, "regressions": regressions, "warnings": warnings, "improvements": improvements}


def _batches_incomparable(report: dict[str, Any]) -> str:
    """Why batch outcomes of the two runs cannot be compared ('' when they can)."""
    unfinished = [side.upper() for side in ("a", "b") if not report[side]["complete"]]
    if unfinished:
        return f"run {' and '.join(unfinished)} did not finish (no summary.json or pipeline.done event)"
    if report["modes"]["fields"]["dry_run"]["same"] is False:
        return "one run is a dry run (plan only), the other acted"
    return ""


def _judge(row: dict[str, Any], label: str, tol: float, bad: list[str], good: list[str]) -> None:
    d = row["delta"]
    if d is None:
        return
    if d < -tol - _EPS:
        bad.append(f"{label} dropped {row['a']} -> {row['b']} ({d:+.4f})")
    elif d > _EPS:
        good.append(f"{label} rose {row['a']} -> {row['b']} ({d:+.4f})")


def _judge_count(row: dict[str, Any] | None, label: str, *, higher_is_worse: bool,
                 bad: list[str], good: list[str]) -> None:
    if not row or row.get("delta") in (None, 0):
        return
    worse = (row["delta"] > 0) == higher_is_worse
    (bad if worse else good).append(f"{label} {row['a']} -> {row['b']} ({row['delta']:+d})")


def _run_info(run: Any) -> dict[str, Any]:
    return {"run_dir": str(run.path), "complete": run.complete(), "artifacts": run.present,
            "bad_event_lines": run.bad_event_lines}


def compare_runs(path_a: Path, path_b: Path, opts: dict[str, Any]) -> dict[str, Any]:
    """Full comparison report of two run directories (``A`` baseline, ``B`` candidate)."""
    from ariadne.features._run_compare_load import load_run

    a, b = load_run(path_a), load_run(path_b)
    limit = int(opts["max_items"])
    report: dict[str, Any] = {
        "a": _run_info(a),
        "b": _run_info(b),
        "modes": compare_modes(a, b),
        "metrics": compare_metrics(a, b),
        "sites": compare_sites(a, b, limit),
        "batches": compare_batches(a, b, limit),
        "timings": compare_timings(a, b),
        "diff": compare_diff(a, b, limit),
    }
    report = {**assess(report, opts), **report}
    return _redact_tree(report)


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list):
        return ", ".join(map(str, v)) or "[]"
    return str(v).replace("|", "\\|")


def _signed(v: Any) -> str:
    if v is None:
        return "–"
    return f"{v:+d}" if isinstance(v, int) else f"{v:+.4g}"


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(_fmt(c) if not isinstance(c, str) else c.replace("|", "\\|") for c in r) + " |"
            for r in rows]
    return out + [""]


def render_markdown(r: dict[str, Any]) -> str:
    lines = [f"# Run comparison: {r['verdict']}", "",
             f"- **A (baseline):** `{r['a']['run_dir']}`", f"- **B (candidate):** `{r['b']['run_dir']}`", ""]
    for title, key in (("Regressions", "regressions"), ("Warnings", "warnings"), ("Improvements", "improvements")):
        if r[key]:
            lines += [f"## {title}", "", *[f"- {x}" for x in r[key]], ""]
    lines += _md_modes(r["modes"]) + _md_metrics(r["metrics"]) + _md_batches(r["batches"])
    lines += _md_sites(r["sites"]) + _md_timings(r["timings"]) + _md_diff(r["diff"])
    return "\n".join(lines).rstrip() + "\n"


def _unavailable(title: str, avail: dict[str, bool]) -> list[str]:
    missing = [side.upper() for side, ok in avail.items() if not ok]
    return [f"## {title}", "", f"_Not available in run {' and '.join(missing)}._", ""]


def _same_mark(same: bool | None) -> str:
    return {True: "", False: "**differs**", None: "unknown"}[same]


def _md_modes(m: dict[str, Any]) -> list[str]:
    rows = [[k, _fmt(v["a"]), _fmt(v["b"]), _same_mark(v["same"])] for k, v in m["fields"].items()]
    rows += [[f"sie.{c}", _fmt(v["a"]), _fmt(v["b"]), _same_mark(v["same"])]
             for c, v in m["sie_capabilities"].items()]
    return ["## Modes", "", *_table(["setting", "A", "B", ""], rows)]


def _md_metrics(m: dict[str, Any]) -> list[str]:
    if not m["groups"]:
        return _unavailable("Eval metrics", m["available"])
    rows = [[g, met, _fmt(v[met]["a"]), _fmt(v[met]["b"]), _signed(v[met]["delta"])]
            for g, v in m["groups"].items() for met in ("recall", "precision")]
    return ["## Eval metrics", "", *_table(["group", "metric", "A", "B", "Δ"], rows)]


def _md_batches(bt: dict[str, Any]) -> list[str]:
    if not bt["outcomes"]:
        return _unavailable("Batches", bt["available"])
    rows = [[k, _fmt(v["a"]), _fmt(v["b"]), _signed(v["delta"])] for k, v in bt["outcomes"].items()]
    out = ["## Batches", "", *_table(["outcome", "A", "B", "Δ"], rows)]
    if bt["only_a"] or bt["only_b"]:
        out += [f"- only in A: {_fmt(bt['only_a'])}", f"- only in B: {_fmt(bt['only_b'])}", ""]
    if bt["changed"]:
        out += _table(["batch", "changes"], [[c["id"], json.dumps(c["changes"])] for c in bt["changed"]])
    return out


def _md_sites(s: dict[str, Any]) -> list[str]:
    if "n" not in s:
        return _unavailable("Sites", s["available"])
    out = ["## Sites", "",
           f"A: {s['n']['a']} · B: {s['n']['b']} · added {s['n_added']} · removed {s['n_removed']} · "
           f"changed {s['n_changed']} · unchanged {s['n_unchanged']}", ""]
    out += _table(["status", "A", "B", "Δ"], [[k, v["a"], v["b"], _signed(v["delta"])] for k, v in s["by_status"].items()])
    out += _table(["risk", "A", "B", "Δ"], [[k, v["a"], v["b"], _signed(v["delta"])] for k, v in s["by_risk"].items()])
    for title, key in (("Added", "added"), ("Removed", "removed")):
        if s[key]:
            out += [f"### {title} sites", "", *_table(["path", "line", "risk", "status"],
                                                      [[x["path"], x["line"], x["risk"], x["status"]] for x in s[key]])]
    if s["changed"]:
        rows = [[c["path"], c["line"], "; ".join(f"{f}: {_fmt(v[0])} → {_fmt(v[1])}" for f, v in c["changes"].items())]
                for c in s["changed"]]
        out += ["### Changed sites", "", *_table(["path", "line", "changes"], rows)]
    return out


def _md_timings(t: dict[str, Any]) -> list[str]:
    if not t["stages"]:
        return _unavailable("Timings", t["available"])
    rows = [[st, v["a"], v["b"], _signed(v["delta"]), "–" if v["ratio"] is None else f"×{v['ratio']}"]
            for st, v in t["stages"].items()]
    tot = t["total_s"]
    rows.append(["**total**", tot["a"], tot["b"], _signed(tot["delta"]), ""])
    return ["## Timings (s)", "", *_table(["stage", "A", "B", "Δ", "ratio"], rows)]


def _md_diff(d: dict[str, Any]) -> list[str]:
    if "n_files" not in d:
        return _unavailable("diff.patch", d["available"])
    out = ["## diff.patch files", "",
           f"A: {d['n_files']['a']} files (+{d['lines']['a']['added']}/-{d['lines']['a']['removed']}) · "
           f"B: {d['n_files']['b']} files (+{d['lines']['b']['added']}/-{d['lines']['b']['removed']}) · "
           f"identical {d['n_identical']}", ""]
    rows = [[x["path"], "only A", f"+{x['added']}/-{x['removed']}", "–"] for x in d["only_a"]]
    rows += [[x["path"], "only B", "–", f"+{x['added']}/-{x['removed']}"] for x in d["only_b"]]
    rows += [[x["path"], "differs", f"+{x['a']['added']}/-{x['a']['removed']}", f"+{x['b']['added']}/-{x['b']['removed']}"]
             for x in d["changed"]]
    return out + (_table(["file", "", "A", "B"], rows) if rows else [])


def _options(args: argparse.Namespace) -> dict[str, Any]:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    for key in ("recall_tolerance", "max_items"):
        if getattr(args, key) is not None:
            opts[key] = getattr(args, key)
    if float(opts["recall_tolerance"]) < 0 or float(opts["precision_tolerance"]) < 0:
        raise ValueError("tolerances must be >= 0")
    if int(opts["max_items"]) < 0:
        raise ValueError("--max-items must be >= 0 (0 = unlimited)")
    return opts


def cmd_compare(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    if args.run_a.resolve() == args.run_b.resolve():
        raise ValueError("compare needs two different run directories")
    report = compare_runs(args.run_a, args.run_b, _options(args))
    text = render_markdown(report) if args.format == "md" else json.dumps(report, indent=2, default=str) + "\n"
    if args.out:
        from ariadne.features._run_compare_load import ARTIFACTS

        out = args.out.expanduser().resolve()
        if out.parent in (args.run_a.resolve(), args.run_b.resolve()) and out.name in (*ARTIFACTS, "plan.json"):
            raise ValueError(f"--out {args.out} would overwrite a run artifact; choose another path")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        _emit({"out": str(args.out.resolve()), "format": args.format, "verdict": report["verdict"],
               "n_regressions": len(report["regressions"]), "n_warnings": len(report["warnings"])})
    else:
        print(text, end="")
    return 1 if args.fail_on_regression and report["regressions"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("compare", help="compare two run directories (A = baseline, B = candidate)")
    p.add_argument("run_a", type=Path, help="baseline run directory, e.g. runs/offline-migrate-1")
    p.add_argument("run_b", type=Path, help="candidate run directory, e.g. runs/offline-migrate-final")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the report here instead of stdout")
    p.add_argument("--fail-on-regression", action="store_true",
                   help="exit 1 if a recall metric dropped or more batches were rolled back")
    p.add_argument("--recall-tolerance", type=float, default=None,
                   help="absolute recall drop tolerated before it counts as a regression (default: config, 0)")
    p.add_argument("--max-items", type=int, default=None, help="rows per list, 0 = unlimited (default: config, 50)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_compare)
