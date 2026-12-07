"""Code complexity around migration sites, with risk-escalation suggestions.

For every site, the innermost enclosing Python function is measured with ``ast``:
cyclomatic complexity, nesting depth, length, parameter count and try/except counts
(see ``_complexity_metrics``). Each metric is compared with a medium and a high
threshold; the worst result becomes the site's *complexity level*. When that level is
above the site's classified risk, the command suggests escalating the site (a complex
function is harder to edit safely and its failures are harder to read in test output).
It also lists the top-N complexity hotspots across every file that contains a site,
whether or not the hotspot itself contains one.

Usage:
    ariadne complexity --run runs/offline-migrate-final            # sites.json; repo from summary.json
    ariadne complexity --repo path/to/clone --spec specs/requests-to-httpx.json   # sites = AST usages
    ariadne complexity --run RUN --top 5 --path simple_salesforce/api.py
    ariadne complexity --run RUN --fail-on-escalation               # exit 1 if any site should be escalated
    ariadne complexity --run RUN --fail-above 15 --format md --out /tmp/complexity.md

Sites from ``--spec`` have no risk label; they get the pipeline default ("medium").
Output is JSON on stdout (or a Markdown report with ``--format md``). Exit codes:
0 ok, 1 a ``--fail-*`` check tripped, 2 bad input.

Config (``features.complexity`` in config/ariadne.json, all optional):
    thresholds              {metric: [medium, high]} for cyclomatic, nesting, length, params, n_try
    medium_signals_for_high how many metrics at "medium" also make a function "high" (default 3)
    top                     hotspots listed (default 10)
    relocate_window         lines searched around a site whose snippet moved (default 40)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ariadne.features._shared import load_run_sites, read_source

if TYPE_CHECKING:
    from ariadne.features._complexity_metrics import FunctionMetrics

FEATURE = {
    "name": "complexity",
    "summary": "complexity of the functions around sites (cyclomatic, nesting, length, params, try) "
               "+ hotspots + risk-escalation hints",
    "commands": ["complexity"],
}

METRICS = ("cyclomatic", "nesting", "length", "params", "n_try")
LEVELS = ("low", "medium", "high")
_RANK = {lvl: i for i, lvl in enumerate(LEVELS)}
DEFAULT_RISK = "medium"  # the pipeline's Site default, used for sites without a risk label

DEFAULTS: dict[str, Any] = {
    "thresholds": {
        "cyclomatic": [10, 20],
        "nesting": [4, 6],
        "length": [60, 150],
        "params": [6, 9],
        "n_try": [2, 4],
    },
    "medium_signals_for_high": 3,
    "top": 10,
    "relocate_window": 40,
}

# McCabe grades as popularised by radon: upper bound of cyclomatic complexity -> grade.
_GRADES = ((5, "A"), (10, "B"), (20, "C"), (30, "D"), (40, "E"))


def _validate(opts: dict[str, Any]) -> dict[str, Any]:
    thresholds = opts.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("features.complexity.thresholds must be an object {metric: [medium, high]}")
    merged = {**DEFAULTS["thresholds"], **thresholds}
    for metric in METRICS:
        pair = merged[metric]
        if (not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(v, int) and v > 0 for v in pair)
                or pair[0] > pair[1]):
            raise ValueError(f"threshold {metric!r} must be [medium, high] positive ints with medium <= high, "
                             f"got {pair!r}")
    unknown = sorted(set(merged) - set(METRICS))
    if unknown:
        raise ValueError(f"unknown complexity threshold(s): {', '.join(unknown)} (known: {', '.join(METRICS)})")
    opts["thresholds"] = merged
    for key in ("medium_signals_for_high", "top", "relocate_window"):
        if not isinstance(opts.get(key), int) or opts[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer, got {opts.get(key)!r}")
    return opts


def options(cfg: dict[str, Any] | None, top: int | None = None) -> dict[str, Any]:
    """Feature config overlaid on DEFAULTS (thresholds merged per metric), validated."""
    from ariadne.features import feature_config

    opts = feature_config(cfg, FEATURE["name"], DEFAULTS)
    if top is not None:
        opts["top"] = top
    return _validate(opts)


def spec_sites(repo: Path, spec_path: Path) -> list[dict[str, Any]]:
    """One unclassified pseudo-site per AST ground-truth usage of ``spec.source_api``."""
    from ariadne.eval.groundtruth import ast_ground_truth
    from ariadne.pipeline import load_spec

    truth = ast_ground_truth(repo, load_spec(spec_path))
    lines_by_path: dict[str, list[str]] = {}
    sites = []
    for rel, line in truth:
        lines = lines_by_path.setdefault(rel, read_lines(repo / rel))
        snippet = lines[line - 1].strip() if 0 < line <= len(lines) else ""
        sites.append({"id": f"{rel}#{line}", "path": rel, "line": line, "snippet": snippet})
    return sites


def split_lines(text: str) -> list[str]:
    """Lines numbered like ``ast`` does (breaks at \\n, \\r\\n, \\r only; ``str.splitlines`` also breaks
    at form feeds and U+2028, which would shift every later line)."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def read_lines(path: Path) -> list[str]:
    try:
        return split_lines(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []


def locate(line: int, snippet: str, lines: list[str], window: int) -> tuple[int, str]:
    """(line, status) where status is ``exact`` / ``shifted`` (snippet found within ``window``
    lines) / ``stale`` (snippet not found; the recorded line is kept) / ``unchecked``."""
    want = snippet.strip().splitlines()
    if not want or not lines:
        return line, "unchecked"
    first = want[0].strip()
    if 0 < line <= len(lines) and lines[line - 1].strip() == first:
        return line, "exact"
    for delta in range(1, window + 1):
        for cand in (line - delta, line + delta):
            if 0 < cand <= len(lines) and lines[cand - 1].strip() == first:
                return cand, "shifted"
    return line, "stale"


def grade(cc: int) -> str:
    """McCabe letter grade A (simple) .. F (untestable) for a cyclomatic complexity."""
    return next((g for bound, g in _GRADES if cc <= bound), "F")


def assess(fm: FunctionMetrics, opts: dict[str, Any]) -> tuple[str, list[str]]:
    """(complexity level, reasons) of one function against the configured thresholds."""
    values = fm.to_dict()
    high: list[str] = []
    medium: list[str] = []
    for metric in METRICS:
        lo, hi = opts["thresholds"][metric]
        if values[metric] >= hi:
            high.append(f"{metric} {values[metric]} >= {hi}")
        elif values[metric] >= lo:
            medium.append(f"{metric} {values[metric]} >= {lo}")
    many = opts["medium_signals_for_high"]
    if high:
        return "high", high + medium
    if medium and many and len(medium) >= many:
        return "high", medium + [f"{len(medium)} metrics at medium (>= {many})"]
    return ("medium", medium) if medium else ("low", [])


def function_record(path: str, fm: FunctionMetrics, opts: dict[str, Any]) -> dict[str, Any]:
    level, reasons = assess(fm, opts)
    return {"path": path, **fm.to_dict(), "grade": grade(fm.cyclomatic), "level": level, "reasons": reasons}


def _hotspot_key(rec: dict[str, Any]) -> tuple[int, int, int, int]:
    return (_RANK[rec["level"]], rec["cyclomatic"], rec["nesting"], rec["length"])


@dataclass
class FileInfo:
    """One measured file: its lines and function metrics, or why it could not be measured."""
    lines: list[str] = field(default_factory=list)
    functions: list[FunctionMetrics] = field(default_factory=list)
    error: str = ""


def measure_file(repo: Path, rel: str) -> FileInfo:
    from ariadne.features._complexity_metrics import measure_source

    path = (repo / rel).resolve()
    if not path.is_relative_to(repo):
        return FileInfo(error="path escapes the repo")
    if not path.is_file():
        return FileInfo(error="file not found")
    try:
        source = read_source(path)
        return FileInfo(lines=split_lines(source), functions=measure_source(source, rel))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError) as e:
        return FileInfo(lines=read_lines(path), error=f"{type(e).__name__}: {e}")


def analyze_site(site: dict[str, Any], info: FileInfo | None, opts: dict[str, Any]) -> dict[str, Any]:
    """Complexity record of one site; ``info`` is ``None`` for non-Python files."""
    from ariadne.features._complexity_metrics import innermost
    from ariadne.guard.policy import redact

    risk = str(site.get("risk") or DEFAULT_RISK)
    risk = risk if risk in _RANK else DEFAULT_RISK
    rec: dict[str, Any] = {
        "id": str(site.get("id") or f"{site['path']}#{site['line']}"), "path": str(site["path"]),
        "line": int(site["line"]), "snippet": redact(str(site.get("snippet") or "").strip())[:200],
        "risk": risk, "risk_labelled": bool(site.get("risk")), "status": site.get("status", ""),
    }
    if info is None or info.error:
        scope = "non-python" if info is None else "unmeasured"
        rec.update(scope=scope, function=None, level="low", suggested_risk=risk, escalate=False,
                   reasons=[info.error] if info else [])
        return rec
    line, located = locate(rec["line"], str(site.get("snippet") or ""), info.lines, opts["relocate_window"])
    fm = innermost(info.functions, line)
    rec.update(line=line, located=located)
    if fm is None:
        rec.update(scope="module", function=None, level="low", suggested_risk=risk, escalate=False, reasons=[])
        return rec
    func = function_record(rec["path"], fm, opts)
    escalate = _RANK[func["level"]] > _RANK[risk]
    rec.update(scope=fm.kind, function={k: v for k, v in func.items() if k not in ("path", "level", "reasons")},
               level=func["level"], reasons=func["reasons"],
               suggested_risk=func["level"] if escalate else risk, escalate=escalate)
    return rec


def _functions_with_sites(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in records:
        if not r["function"]:
            continue
        key = (r["path"], r["function"]["qualname"], r["function"]["start_line"])
        entry = grouped.setdefault(key, {"path": r["path"], **r["function"], "level": r["level"],
                                         "reasons": r["reasons"], "site_ids": [], "max_risk": "low"})
        entry["site_ids"].append(r["id"])
        if _RANK[r["risk"]] > _RANK[entry["max_risk"]]:
            entry["max_risk"] = r["risk"]
    out = list(grouped.values())
    for entry in out:
        entry["escalate"] = _RANK[entry["level"]] > _RANK[entry["max_risk"]]
    return sorted(out, key=_hotspot_key, reverse=True)


def _hotspots(files: dict[str, FileInfo], records: list[dict[str, Any]], opts: dict[str, Any]) -> list[dict[str, Any]]:
    site_count: dict[tuple[str, int], int] = {}
    for r in records:
        if r["function"]:
            k = (r["path"], r["function"]["start_line"])
            site_count[k] = site_count.get(k, 0) + 1
    recs = [{**function_record(path, fm, opts), "n_sites": site_count.get((path, fm.start_line), 0)}
            for path, info in files.items() for fm in info.functions]
    return sorted(recs, key=_hotspot_key, reverse=True)[: opts["top"]]


def _summary(records: list[dict[str, Any]], functions: list[dict[str, Any]],
             files: dict[str, FileInfo]) -> dict[str, Any]:
    measured = [f for info in files.values() for f in info.functions]
    grades: dict[str, int] = {}
    for f in functions:
        grades[f["grade"]] = grades.get(f["grade"], 0) + 1
    return {
        "n_sites": len(records),
        "n_files": len({r["path"] for r in records}),
        "n_functions_measured": len(measured),
        "n_functions_with_sites": len(functions),
        "scopes": {s: sum(r["scope"] == s for r in records)
                   for s in ("function", "method", "module", "non-python", "unmeasured")},
        "levels": {lvl: sum(r["level"] == lvl for r in records) for lvl in LEVELS},
        "grades": dict(sorted(grades.items())),
        "n_escalations": sum(r["escalate"] for r in records),
        "n_stale": sum(r.get("located") == "stale" for r in records),
        "max_cyclomatic": max((f.cyclomatic for f in measured), default=0),
    }


def analyze(repo: Path, sites: list[dict[str, Any]], opts: dict[str, Any]) -> dict[str, Any]:
    """The complete complexity report for ``sites`` in ``repo``."""
    files: dict[str, FileInfo] = {}
    for rel in sorted({str(s["path"]) for s in sites if str(s["path"]).endswith(".py")}):
        files[rel] = measure_file(repo, rel)
    records = [analyze_site(s, files.get(str(s["path"])), opts) for s in sites]
    records.sort(key=lambda r: (not r["escalate"], -_RANK[r["level"]],
                                -(r["function"] or {}).get("cyclomatic", 0), r["path"], r["line"]))
    functions = _functions_with_sites(records)
    return {
        "repo": str(repo),
        "thresholds": opts["thresholds"],
        "summary": _summary(records, functions, files),
        "escalations": [{"id": r["id"], "path": r["path"], "line": r["line"],
                         "function": r["function"]["qualname"], "from": r["risk"], "to": r["suggested_risk"],
                         "reasons": r["reasons"]} for r in records if r["escalate"]],
        "sites": records,
        "functions": functions,
        "hotspots": _hotspots(files, records, opts),
        "errors": [{"path": p, "error": i.error} for p, i in files.items() if i.error],
    }


def _md_row(cells: list[Any]) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def to_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    out = [
        "# Complexity around migration sites", "",
        f"- Source: `{report.get('source', '')}`",
        f"- Sites: {s['n_sites']} in {s['n_files']} files; {s['n_functions_with_sites']} enclosing functions",
        "- Levels: " + ", ".join(f"{k} {v}" for k, v in s["levels"].items()),
        f"- Suggested risk escalations: **{s['n_escalations']}**", "",
    ]
    if report["escalations"]:
        out += ["## Suggested escalations", "", _md_row(["site", "function", "risk", "why"]),
                _md_row(["---"] * 4)]
        out += [_md_row([f"`{e['path']}:{e['line']}`", f"`{e['function']}`", f"{e['from']} -> {e['to']}",
                         "; ".join(e["reasons"])]) for e in report["escalations"]]
        out.append("")
    head = ["function", "file", "CC", "grade", "nesting", "lines", "params", "try", "level"]
    for title, rows, extra in (("Functions containing sites", report["functions"], "sites"),
                               ("Hotspots in site files", report["hotspots"], "n_sites")):
        if not rows:
            continue
        out += [f"## {title}", "", _md_row(head + ["sites"]), _md_row(["---"] * (len(head) + 1))]
        for f in rows:
            n = len(f["site_ids"]) if extra == "sites" else f["n_sites"]
            out.append(_md_row([f"`{f['qualname']}`", f"`{f['path']}:{f['start_line']}`", f["cyclomatic"],
                                f["grade"], f["nesting"], f["length"], f["params"], f["n_try"], f["level"], n]))
        out.append("")
    if report["errors"]:
        out += ["## Files not measured", ""] + [f"- `{e['path']}`: {e['error']}" for e in report["errors"]] + [""]
    return "\n".join(out)


def _inputs(args: argparse.Namespace) -> tuple[Path, list[dict[str, Any]], str]:
    if bool(args.run) == bool(args.spec):
        raise ValueError("give exactly one of --run RUN_DIR or --spec SPEC (with --repo)")
    if args.run:
        sites, recorded = load_run_sites(args.run.expanduser().resolve())
        repo = args.repo or recorded
        if repo is None:
            raise ValueError(f"{args.run} has no summary.json repo; pass --repo")
        source = f"run:{args.run}"
    else:
        if args.repo is None:
            raise ValueError("--spec needs --repo")
        repo = args.repo
        source = f"spec:{args.spec}"
    repo = Path(repo).expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    if args.spec:
        sites = spec_sites(repo, args.spec)
    if args.path:
        wanted = {p.strip().removeprefix("./") for item in args.path for p in item.split(",") if p.strip()}
        sites = [s for s in sites if str(s["path"]) in wanted]
    return repo, sites, source


def _checks(report: dict[str, Any], args: argparse.Namespace) -> bool:
    """Record the requested ``--fail-*`` checks in ``report``; True if one tripped."""
    check: dict[str, Any] = {}
    if args.fail_on_escalation:
        check["escalations"] = report["summary"]["n_escalations"]
    if args.fail_above is not None:
        over = [r["id"] for r in report["sites"] if r["function"] and r["function"]["cyclomatic"] >= args.fail_above]
        check.update(fail_above=args.fail_above, n_over=len(over), over=over[:50])
    if check:
        report["check"] = check
    return bool(check.get("escalations")) or bool(check.get("n_over"))


def cmd_complexity(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit

    if args.top is not None and args.top < 0:
        raise ValueError("--top must be >= 0")
    if args.fail_above is not None and args.fail_above < 1:
        raise ValueError("--fail-above must be >= 1")
    opts = options(_config(args), args.top)
    repo, sites, source = _inputs(args)
    report = {"source": source, **analyze(repo, sites, opts)}
    failed = _checks(report, args)
    text = to_markdown(report) if args.format == "md" else json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.format == "md":
        print(text)
    else:
        _emit(report)
    return 1 if failed else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("complexity", help="complexity of the functions around sites, hotspots and "
                                          "risk-escalation suggestions")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, default=None, help="run directory with sites.json (repo from summary.json)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec: sites = AST ground-truth usages")
    p.add_argument("--repo", type=Path, default=None, help="repository clone (required with --spec)")
    p.add_argument("--path", action="append", help="only sites in these files (comma list, repeatable)")
    p.add_argument("--top", type=int, default=None, help="hotspots to list (default 10)")
    p.add_argument("--fail-on-escalation", action="store_true",
                   help="exit 1 if any site's complexity suggests a higher risk than it has")
    p.add_argument("--fail-above", type=int, default=None,
                   help="exit 1 if a site's enclosing function has cyclomatic complexity >= N")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the report here")
    p.set_defaults(func=cmd_complexity)
