"""Spec statistics: one row of numbers per MigrationSpec, to compare specs and spot weak ones.

Usage::

    ariadne spec-stats                                   # every spec in specs/, JSON on stdout
    ariadne spec-stats --format md --sort coverage       # markdown table, lowest coverage first
    ariadne spec-stats --format csv --sort symbols --desc > stats.csv
    ariadne spec-stats specs/six-removal.json other/specs/  # files, directories or globs
    ariadne spec-stats --min-coverage 80                 # exit 1 if any spec covers < 80 percent of source_api

Per spec (row):

* **symbols**            entries in ``source_api`` (and how many are distinct);
* **pairs**              index-aligned ``source_api -> target_api`` pairs; ``pairs_with_rule`` have a
                         line/import/file rule that rewrites one of the symbol's synthetic probe lines
                         (``sym(x)``, ``import sym``, ``from parent import name``, ...), ``manual_only`` do not;
* **coverage_pct**       ``pairs_with_rule / pairs`` in percent (the offline planner can only rewrite
                         covered symbols mechanically; the rest are found but left for review);
* **rules**              total and per scope (line/import/file/keep);
* **queries**            retrieval queries;
* **description_chars**  length of the description (the planner's and reviewer's brief);
* **regex**              rule regex complexity: summed and max score, the most complex rule's index
                         (length/10 + 2*groups + alternations + quantifiers + 3*lookarounds + classes
                         + 4*backrefs);
* **warnings**           ``spec-lint`` errors/warnings (its checks are reused, not repeated) plus
                         stats-level ones: coverage below ``warn_coverage_pct``, no queries, a short
                         description, a very complex rule (score above ``warn_regex_score``).

A file that does not load with ``pipeline.load_spec`` is listed with its error and no numbers.
``--sort`` takes any numeric column (or ``id``); ``--desc`` reverses. Spec text is redacted.
Exit 0, 1 when ``--min-coverage`` is given and a spec is below it (or does not load), 2 bad input.

Config (``features.spec-stats``, all optional): ``dir`` ("specs"), ``warn_coverage_pct`` (50),
``warn_regex_score`` (150), ``min_description_chars`` (80).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

from ariadne.features._shared import md_cell_pipe as _cell, project_relpath as _rel, redact_str as _red

FEATURE = {
    "name": "spec-stats",
    "summary": "table over all specs: symbols, pairs with a rewrite rule vs manual-only, coverage %, queries, "
               "rule regex complexity, lint warnings; sortable; json|md|csv",
    "commands": ["spec-stats"],
}

DEFAULTS: dict[str, Any] = {"dir": "specs", "warn_coverage_pct": 50, "warn_regex_score": 150,
                            "min_description_chars": 80}
FORMATS = ("json", "md", "csv")
SCOPES = ("line", "import", "file", "keep")
COLUMNS: tuple[str, ...] = (
    "id", "symbols", "distinct_symbols", "pairs", "pairs_with_rule", "manual_only", "coverage_pct", "rules",
    "rules_line", "rules_import", "rules_file", "rules_keep", "queries", "description_chars", "regex_score_total",
    "regex_score_max", "lint_errors", "lint_warnings", "warnings",
)
SORT_KEYS: tuple[str, ...] = tuple(c for c in COLUMNS if c != "warnings")


def spec_paths(inputs: list[str], cfg: dict[str, Any] | None) -> list[Path]:
    """Files named by ``inputs`` (files, dirs, globs); default: every ``*.json`` of the spec dir."""
    from ariadne.features import feature_config
    from ariadne.features.spec_lint import expand_inputs
    from ariadne.pipeline import resolve_path

    if inputs:
        return expand_inputs(inputs)
    d = resolve_path(feature_config(cfg, "spec-stats", DEFAULTS)["dir"])
    if not d.is_dir():
        raise ValueError(f"spec directory not found: {d}")
    files = sorted(p for p in d.glob("*.json") if p.is_file() and not p.name.startswith("."))
    if not files:
        raise ValueError(f"no *.json specs in {d}")
    return files


def lint_counts(raw: dict[str, Any], path: Path) -> tuple[int, int, list[str]]:
    """(errors, warnings, messages) from ``spec-lint``'s checks."""
    from ariadne.features import spec_lint

    findings = spec_lint.lint_data(raw, path, dict(spec_lint.DEFAULTS))
    errs = [f for f in findings if f.severity == "error"]
    warns = [f for f in findings if f.severity == "warning"]
    return len(errs), len(warns), [f"lint {f.severity} {f.code} at {f.where}: {f.message}" for f in errs + warns]


def spec_row(path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """All statistics of one spec file (``error`` set and numbers absent when it does not load)."""
    from ariadne.features._spec_stats_cover import compiled_rules, load_spec_file, pairs, regex_complexity, symbol_rules

    try:
        spec, raw = load_spec_file(path)
    except (ValueError, OSError, UnicodeDecodeError, TypeError) as e:
        return {"id": path.stem, "file": _rel(path), "error": _red(e)}
    covered = symbol_rules(spec)
    prs = pairs(spec)
    with_rule = sum(1 for s, _ in prs if s and covered.get(s))
    scopes = {s: 0 for s in SCOPES}
    for r in spec.rules:
        sc = str(r.get("scope", "line")) if isinstance(r, dict) else "?"
        scopes[sc] = scopes.get(sc, 0) + 1
    scores: list[tuple[int, int]] = []
    for i, scope, _rx, _rep, _note in compiled_rules(spec):
        rule = spec.rules[i]
        pat = rule.get("match") if scope != "keep" else rule.get("file_match")
        if isinstance(pat, str):
            scores.append((regex_complexity(pat)["score"], i))
    coverage = round(100.0 * with_rule / len(prs), 1) if prs else 0.0
    n_err, n_warn, messages = lint_counts(raw, path)
    warnings = list(messages)
    if coverage < float(settings["warn_coverage_pct"]):
        warnings.append(f"only {coverage}% of source_api pairs have a rewrite rule")
    if not spec.queries:
        warnings.append("no retrieval queries")
    if len(spec.description) < int(settings["min_description_chars"]):
        warnings.append(f"description is short ({len(spec.description)} chars)")
    worst = max(scores, default=(0, -1))
    if worst[0] > int(settings["warn_regex_score"]):
        warnings.append(f"rules[{worst[1]}] regex is very complex (score {worst[0]})")
    if len(spec.source_api) != len(spec.target_api):
        warnings.append(f"source_api has {len(spec.source_api)} entries but target_api {len(spec.target_api)}")
    return {
        "id": spec.id, "file": _rel(path), "title": _red(spec.title),
        "symbols": len(spec.source_api), "distinct_symbols": len(set(spec.source_api)),
        "pairs": len(prs), "pairs_with_rule": with_rule, "manual_only": len(prs) - with_rule,
        "coverage_pct": coverage,
        "manual_symbols": [s for s, _ in prs if s and not covered.get(s)],
        "rules": len(spec.rules), **{f"rules_{s}": n for s, n in scopes.items() if s in SCOPES},
        "queries": len(spec.queries), "description_chars": len(spec.description),
        "regex_score_total": sum(s for s, _ in scores), "regex_score_max": worst[0],
        "most_complex_rule": worst[1] if worst[1] >= 0 else None,
        "lint_errors": n_err, "lint_warnings": n_warn,
        "warnings": [_red(w) for w in warnings],
    }


def sort_rows(rows: list[dict[str, Any]], key: str, desc: bool) -> list[dict[str, Any]]:
    """Rows by ``key`` (errors always last); ties broken by id."""
    if key not in SORT_KEYS:
        raise ValueError(f"--sort must be one of {', '.join(SORT_KEYS)}")
    ok = [r for r in rows if "error" not in r]
    bad = [r for r in rows if "error" in r]
    ok.sort(key=lambda r: str(r["id"]))
    ok.sort(key=lambda r: (r[key] if key != "id" else str(r[key])), reverse=desc)
    return ok + sorted(bad, key=lambda r: str(r["id"]))


def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if "error" not in r]
    pairs_n = sum(r["pairs"] for r in ok)
    with_rule = sum(r["pairs_with_rule"] for r in ok)
    return {"specs": len(rows), "loaded": len(ok), "failed": len(rows) - len(ok),
            "symbols": sum(r["symbols"] for r in ok), "pairs": pairs_n, "pairs_with_rule": with_rule,
            "manual_only": pairs_n - with_rule, "rules": sum(r["rules"] for r in ok),
            "queries": sum(r["queries"] for r in ok),
            "coverage_pct": round(100.0 * with_rule / pairs_n, 1) if pairs_n else 0.0,
            "specs_with_warnings": sum(1 for r in ok if r["warnings"])}


def build_report(paths: list[Path], settings: dict[str, Any], sort: str = "id", desc: bool = False) -> dict[str, Any]:
    rows = sort_rows([spec_row(p, settings) for p in paths], sort, desc)
    return {"sort": sort, "desc": desc, "totals": totals(rows), "specs": rows}


def render_md(report: dict[str, Any]) -> str:
    t = report["totals"]
    head = ["Spec", "Symbols", "Pairs", "With rule", "Manual", "Coverage", "Rules (l/i/f/k)", "Queries",
            "Desc", "Regex max", "Lint E/W", "Warnings"]
    out = ["## Spec statistics", "",
           f"{t['loaded']} specs, {t['symbols']} symbols, {t['pairs_with_rule']}/{t['pairs']} pairs with a rewrite "
           f"rule ({t['coverage_pct']}%), {t['rules']} rules, {t['queries']} queries"
           + (f", {t['failed']} failed to load" if t["failed"] else ""), "",
           "| " + " | ".join(head) + " |", "|---|" + "--:|" * (len(head) - 2) + "---|"]
    for r in report["specs"]:
        if "error" in r:
            out.append(f"| `{_cell(r['id'])}` | " + " | ".join(["-"] * (len(head) - 2)) + f" | error: {_cell(r['error'])} |")
            continue
        rules = f"{r['rules']} ({r['rules_line']}/{r['rules_import']}/{r['rules_file']}/{r['rules_keep']})"
        out.append(f"| `{_cell(r['id'])}` | {r['symbols']} | {r['pairs']} | {r['pairs_with_rule']} | {r['manual_only']} | "
                   f"{r['coverage_pct']}% | {rules} | {r['queries']} | {r['description_chars']} | "
                   f"{r['regex_score_max']} | {r['lint_errors']}/{r['lint_warnings']} | {len(r['warnings'])} |")
    warned = [r for r in report["specs"] if r.get("warnings") or r.get("manual_symbols")]
    if warned:
        out += ["", "### Details"]
        for r in warned:
            out += ["", f"**{_cell(r['id'])}**"]
            if r["manual_symbols"]:
                out.append(f"- manual only: {', '.join(f'`{_cell(s)}`' for s in r['manual_symbols'])}")
            out += [f"- {_cell(w)}" for w in r["warnings"]]
    return "\n".join(out) + "\n"


def render_csv(report: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["file", "error", *COLUMNS])
    for r in report["specs"]:
        if "error" in r:
            w.writerow([r["file"], r["error"], r["id"], *[""] * (len(COLUMNS) - 1)])
        else:
            w.writerow([r["file"], "", *[("; ".join(r[c]) if c == "warnings" else r[c]) for c in COLUMNS]])
    return buf.getvalue()


def cmd_spec_stats(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    settings = feature_config(cfg, "spec-stats", DEFAULTS)
    paths = spec_paths(list(args.specs or []), cfg)
    if args.min_coverage is not None and not 0 <= args.min_coverage <= 100:
        raise ValueError("--min-coverage must be between 0 and 100")
    report = build_report(paths, settings, args.sort, args.desc)
    rendered = (render_md(report) if args.format == "md" else render_csv(report) if args.format == "csv"
                else json.dumps(report, indent=2) + "\n")
    # A spec that does not load has no coverage at all: under a coverage gate it fails too.
    below = [r["id"] for r in report["specs"]
             if args.min_coverage is not None and ("error" in r or r["coverage_pct"] < args.min_coverage)]
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir() or out in {p.resolve() for p in paths}:
            raise ValueError(f"--out must be a new report file, not {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        _emit({"out": str(out), "format": args.format, "totals": report["totals"], "below_min_coverage": below})
    else:
        print(rendered, end="")
    return 1 if below else 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-stats", help="statistics table over specs: coverage, rules, queries, regex complexity",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("specs", nargs="*", help="spec files, directories or globs (default: the specs/ directory)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--sort", default="id", choices=SORT_KEYS, help="column to sort by (default id)")
    p.add_argument("--desc", action="store_true", help="sort descending")
    p.add_argument("--min-coverage", type=float, default=None,
                   help="exit 1 when a spec's rule coverage %% is below this")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_spec_stats)
