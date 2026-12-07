"""Error analysis of a run against ground truth: what was missed, what was wrong, and why.

Usage::

    ariadne errors --run runs/<run>                                # sites vs AST truth of the run's repo
    ariadne errors --run runs/<run> --truth ground_truth.json      # vs a labelled / fixture truth file
    ariadne errors --run runs/<run> --level retrieval --format md  # retrieved chunks instead of sites
    ariadne errors --run runs/<run> --repo R --spec S --context 3 --out errors.json

Predictions are the run's ``sites.json`` (``--level sites``, default) or ``candidates.json``
(``--level retrieval``). Truth is ``--truth`` (any shape ``ariadne label --export``, ``ariadne
fixture`` or ``GroundTruth.to_dict()`` writes) or else ``ast_ground_truth`` of the repo. Matching
is ``eval.recall.recall_report`` with statement widening, exactly like ``ariadne eval``.

Every false positive and false negative gets its code context and a category (import-only,
dynamic-access, string-mention, aliased-call, test-file, other; see
``_error_analysis_classify``). The report counts them per category and turns the counts into
suggestions, including concrete retrieval queries for missed aliased or plain uses.

AST truth is read from the repo as it is now; when the run kept edits, line numbers may have
drifted and a warning says so (use ``--truth`` with a file taken before the run for exact
numbers). Source text passes through ``guard.policy.redact``. Read-only; ``--out`` is the only
write. Exit codes: 0 no errors, 1 at least one false positive or negative, 2 bad input.

Config (``features.errors``, optional): ``context`` (2), ``max_items`` (200), ``max_queries`` (8).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "errors",
    "summary": "error analysis of a run vs ground truth: FPs/FNs with code context, categorized, "
               "counts per category, suggestions and queries to add (json|md)",
    "commands": ["errors"],
}

DEFAULTS: dict[str, Any] = {"context": 2, "max_items": 200, "max_queries": 8}
LINE_CHARS = 160

_FN_ADVICE = {
    "import-only": "missed import statements: the lexical net normally catches these; check the file is "
                   "indexed (index.languages, index.exclude_dirs)",
    "dynamic-access": "dynamic access (getattr/importlib/patch strings) cannot be resolved statically; "
                      "review by hand or add a query naming the string path",
    "string-mention": "truth counts string-only mentions here; decide whether they are in scope",
    "aliased-call": "uses through aliases / bare from-imported names were missed; add queries naming the alias",
    "test-file": "uses in tests were missed; check tests are indexed (index.exclude_dirs)",
    "other": "plain uses were missed; add queries describing these calls",
}
_FP_ADVICE = {
    "import-only": "imports of related but non-source_api names; add them to source_api if they must migrate",
    "dynamic-access": "dynamic look-alikes were confirmed; tighten site confirmation",
    "string-mention": "docstring/comment/string mentions were reported as sites; tighten site confirmation",
    "aliased-call": "alias uses that truth does not count; check source_api covers what the alias names",
    "test-file": "predictions in test modules; decide whether tests are in scope",
    "other": "predictions with no recognised reference (config pins, instance-method look-alikes); "
             "the `mentions`/`deps` features cover non-Python files",
}


def _context(lines: list[str] | None, start: int, end: int, n: int) -> list[str]:
    from ariadne.guard.policy import redact

    if not lines:
        return []
    lo, hi = max(1, start - n), min(len(lines), end + n)
    return [f"{'>' if start <= i <= end else ' '} {i:>5} | {redact(lines[i - 1])[:LINE_CHARS]}"
            for i in range(lo, hi + 1)]


def _item(clf: Any, path: str, start: int, end: int, ctx: int, extra: dict[str, Any]) -> dict[str, Any]:
    v = clf.classify(path, start, end)
    return {"path": path, "start_line": start, "end_line": end, **extra, "category": v.category,
            "tags": v.tags, "reason": v.reason, "refs": v.refs, "context": _context(clf.lines(path), start, end, ctx)}


def _queries(fns: list[dict[str, Any]], limit: int) -> list[str]:
    """Retrieval queries naming what the missed (non-import) uses reference."""
    out: list[str] = []
    for item in fns:
        if item["category"] in ("import-only", "string-mention"):
            continue
        for ref in item["refs"]:
            local, _, dotted = ref.partition(" -> ")
            q = f"{dotted} call" if local == dotted.split(".")[0] else f"{local} ({dotted}) call via alias"
            if q not in out:
                out.append(q)
    return out[:limit]


def _suggestions(fps: list[dict[str, Any]], fns: list[dict[str, Any]], predicted_files: set[str],
                 max_queries: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for kind, items, advice in (("false_negative", fns, _FN_ADVICE), ("false_positive", fps, _FP_ADVICE)):
        for cat, n in Counter(i["category"] for i in items).most_common():
            s: dict[str, Any] = {"kind": kind, "category": cat, "count": n, "advice": advice[cat]}
            if kind == "false_negative" and cat in ("aliased-call", "other", "test-file", "dynamic-access"):
                qs = _queries([i for i in items if i["category"] == cat], max_queries)
                if qs:
                    s["queries"] = qs
            out.append(s)
    files_missed = sorted({i["path"] for i in fns} - predicted_files)
    if files_missed:
        out.append({"kind": "false_negative", "category": "coverage", "count": len(files_missed),
                    "advice": "files with misses and no prediction at all; check they are indexed",
                    "files": files_missed[:20]})
    return out


def _warnings(run: dict[str, Any], truth_source: str) -> list[str]:
    summary = run["summary"]
    kept = summary["batches"].get("kept", 0) if isinstance(summary.get("batches"), dict) else 0
    if truth_source == "ast" and summary.get("dry_run") is False and kept:
        return [f"the run kept {kept} batch(es): the repo was edited after the sites were found, so AST truth "
                "and line numbers may have drifted; pass --truth from before the run for exact numbers"]
    return []


def analyze(run_dir: Path, *, repo: Path | None = None, spec_path: Path | None = None,
            truth_path: Path | None = None, level: str = "sites", context: int = 2,
            max_items: int = 200, max_queries: int = 8) -> dict[str, Any]:
    """The error report for one run (see the module docstring)."""
    from ariadne.eval.recall import recall_report
    from ariadne.features._error_analysis_classify import CATEGORIES, Classifier
    from ariadne.features._label_tool_truth import run_candidates, run_files, run_repo_spec, run_sites, truth_for

    if level not in ("sites", "retrieval"):
        raise ValueError(f"--level must be sites or retrieval, got {level!r}")
    run = run_files(run_dir)
    repo_path, spec = run_repo_spec(run, repo, spec_path)
    if spec is None:
        raise ValueError("the run has no plan.json spec; pass --spec")
    if truth_path is None and repo_path is None:
        raise ValueError("no readable repo for AST ground truth; pass --repo or --truth")
    truth, source = truth_for(repo_path, spec, truth_path)
    preds = run_sites(run["dir"]) if level == "sites" else run_candidates(run["dir"])
    report = recall_report(preds, truth, repo=repo_path)

    clf = Classifier(repo_path, spec.source_api)
    spans = getattr(truth, "spans", {})
    fps = [_item(clf, f["path"], f["start_line"], f["end_line"], context, {}) for f in report["false_positives"]]
    fns = []
    for m in report["missed"]:
        s, e = spans.get((m["path"], m["line"])) or (m["line"], m["line"])
        fns.append(_item(clf, m["path"], min(s, m["line"]), max(e, m["line"]), context, {"line": m["line"]}))
    return {
        "run": str(run["dir"]), "spec": spec.id, "repo": str(repo_path) if repo_path else None,
        "level": level, "truth_source": source,
        **{k: report[k] for k in ("recall", "precision", "tp", "fp", "fn", "n_truth", "n_predicted")},
        "counts": {"false_positives": {c: sum(i["category"] == c for i in fps) for c in CATEGORIES},
                   "false_negatives": {c: sum(i["category"] == c for i in fns) for c in CATEGORIES},
                   "tags": dict(Counter(t for i in fps + fns for t in i["tags"]).most_common())},
        "suggestions": _suggestions(fps, fns, {str(p["path"]) for p in preds}, max_queries),
        "warnings": _warnings(run, source),
        "false_positives": fps[:max_items], "false_negatives": fns[:max_items],
        "truncated": len(fps) > max_items or len(fns) > max_items,
    }


def _md_items(title: str, items: list[dict[str, Any]]) -> list[str]:
    out = [f"## {title} ({len(items)})", ""]
    for i in items:
        loc = f"{i['path']}:{i['start_line']}" + (f"-{i['end_line']}" if i["end_line"] != i["start_line"] else "")
        tags = ", ".join(t for t in i["tags"] if t != i["category"])
        out.append(f"### `{loc}`: {i['category']}" + (f" (also: {tags})" if tags else ""))
        out.append(f"{i['reason']}" + (f"; refs: {', '.join(i['refs'])}" if i["refs"] else ""))
        if i["context"]:
            out += ["", "```", *i["context"], "```"]
        out.append("")
    return out


def render_md(r: dict[str, Any]) -> str:
    from ariadne.features._error_analysis_classify import CATEGORIES

    out = [f"# Error analysis: {r['spec']} ({r['level']})", "",
           f"Run `{r['run']}` vs {r['truth_source']} truth: recall **{r['recall']}**, precision "
           f"**{r['precision']}** ({r['tp']} TP, {r['fp']} FP, {r['fn']} FN of {r['n_truth']} truth sites).", ""]
    out += [f"> warning: {w}" for w in r["warnings"]] + ([""] if r["warnings"] else [])
    out += ["| category | false positives | false negatives |", "|---|---:|---:|"]
    out += [f"| {c} | {r['counts']['false_positives'][c]} | {r['counts']['false_negatives'][c]} |" for c in CATEGORIES]
    out += ["", "## Suggestions", ""]
    for s in r["suggestions"] or [{"kind": "-", "category": "-", "count": 0, "advice": "no errors"}]:
        out.append(f"- **{s['kind']} / {s['category']}** ({s['count']}): {s['advice']}")
        out += [f"  - query: `{q}`" for q in s.get("queries", [])]
        out += [f"  - file: `{f}`" for f in s.get("files", [])]
    out.append("")
    out += _md_items("False negatives", r["false_negatives"]) + _md_items("False positives", r["false_positives"])
    return "\n".join(out).rstrip() + "\n"


def cmd_errors(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    fcfg = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    context = fcfg["context"] if args.context is None else args.context
    if not isinstance(context, int) or context < 0:
        raise ValueError(f"--context must be >= 0, got {context!r}")
    result = analyze(args.run, repo=args.repo, spec_path=args.spec, truth_path=args.truth, level=args.level,
                     context=context, max_items=int(fcfg["max_items"]), max_queries=int(fcfg["max_queries"]))
    text = render_md(result) if args.format == "md" else json.dumps(result, indent=2, default=str) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")
    return 1 if result["fp"] or result["fn"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser(
        "errors", help="false positives / negatives of a run vs ground truth, categorized, with suggestions",
        description="Error analysis of a run's sites (or retrieved chunks) against ground truth.",
    )
    p.add_argument("--run", type=Path, required=True, help="run directory (sites.json / candidates.json)")
    p.add_argument("--truth", type=Path, default=None,
                   help="ground-truth JSON (label --export, fixture, GroundTruth.to_dict); default: AST truth")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the run's summary.json repo)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the run's plan.json spec)")
    p.add_argument("--level", choices=("sites", "retrieval"), default="sites",
                   help="analyse confirmed sites (default) or retrieved chunks")
    p.add_argument("--context", type=int, default=None, help="lines of code context around each item (default 2)")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the report here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_errors)
