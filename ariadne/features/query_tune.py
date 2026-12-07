"""Offline ablation of a spec's retrieval queries: which ones earn their place?

Usage::

    ariadne query-tune --repo R --spec specs/requests-to-httpx.json                 # planner-expanded queries
    ariadne query-tune --repo R --spec S --spec-only --format md                   # only spec.queries
    ariadne query-tune --repo R --spec S --query "requests.get call" --query "..."  # explicit list
    ariadne query-tune --repo R --spec S --truth ground_truth.json --tolerance 0.01

The repo is indexed once with the offline SIE (hashed dense + sparse vectors and the
lexical-overlap reranker; no network) into a temporary cache (or ``--index-dir``). Then the
semantic half of retrieval (``index.search.hybrid_search``) is run with

* all queries,
* every query left out once (leave-one-out recall and its loss against "all"),
* every query alone (single-query recall),

and each result is scored with ``eval.recall.recall_report`` against ``--truth`` or the AST
ground truth. Per query the report also gives ``unique`` (truth sites only it finds among the
single-query runs), ``redundancy`` (share of its hits other queries also find) and
``beyond_lexical`` (hits the exact-token lexical net would not have found on its own).

Recommendation: ``keep`` a query whose removal loses more than ``--tolerance`` recall or that
finds a site no other query finds; otherwise ``drop`` it. The suggested set is then re-run to
verify it; if it falls short, dropped queries are added back (best single recall first) until
it recovers. Read-only for the repo; ``--out`` is the only other write.

Exit codes: 0 ok, 2 bad input. Config (``features.query-tune``, optional): ``tolerance`` (0.0),
``max_queries`` (60).
"""
from __future__ import annotations

import argparse
import copy
import json
import tempfile
import time
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "query-tune",
    "summary": "offline ablation of retrieval queries vs ground truth: all / leave-one-out / single-query "
               "recall, redundancy, drop/keep advice",
    "commands": ["query-tune"],
}

DEFAULTS: dict[str, Any] = {"tolerance": 0.0, "max_queries": 60}


class _Runner:
    """Runs offline hybrid search for query subsets against one index and one truth."""

    def __init__(self, repo: Path, spec: Any, truth: list[tuple[str, int]], cfg: dict[str, Any]):
        from ariadne.core.log import EventLog
        from ariadne.core.sie import SIE
        from ariadne.pipeline import build_index

        self.repo, self.spec, self.truth, self.cfg = repo, spec, truth, cfg
        self.log = EventLog(None)
        self.sie = SIE(cfg, self.log, mode="offline")
        self.store = build_index(repo, cfg, self.sie, self.log)
        self.runs = 0

    def close(self) -> None:
        self.sie.close()

    def score(self, preds: list[Any]) -> dict[str, Any]:
        from ariadne.eval.recall import recall_report

        rep = recall_report(preds, self.truth, repo=self.repo)
        missed = {(m["path"], m["line"]) for m in rep["missed"]}
        matched = {(str(p), int(ln)) for p, ln in self.truth} - missed
        return {"recall": rep["recall"], "precision": rep["precision"], "n_candidates": rep["n_predicted"],
                "matched": matched}

    def run(self, queries: list[str]) -> dict[str, Any]:
        from ariadne.index.search import hybrid_search

        self.runs += 1
        return self.score(hybrid_search(self.store, self.sie, queries, self.cfg, self.log) if queries else [])

    def lexical(self) -> dict[str, Any]:
        from ariadne.index.search import lexical_candidates

        return self.score(lexical_candidates(self.store, self.spec, self.log))


def _public(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k != "matched"}


def _query_rows(queries: list[str], origins: dict[str, str], runner: _Runner, full: dict[str, Any],
                lexical: set[tuple[str, int]], tol: float) -> list[dict[str, Any]]:
    singles = {q: runner.run([q]) for q in queries}
    rows = []
    for q in queries:
        loo = runner.run([o for o in queries if o != q])
        others: set[tuple[str, int]] = set().union(*(singles[o]["matched"] for o in queries if o != q))
        hits = singles[q]["matched"]
        loss = round(full["recall"] - loo["recall"], 4)
        unique = len(hits - others)
        if loss > tol or unique:
            rec, why = "keep", (f"removing it loses {loss} recall" if loss > tol else f"only query finding {unique} site(s)")
        elif loss < 0:
            rec, why = "drop", f"removing it raises recall by {-loss} (it crowds out better hits)"
        elif not hits:
            rec, why = "drop", "finds no ground-truth site on its own"
        else:
            rec, why = "drop", "every site it finds is found by other queries"
        rows.append({
            "query": q, "origin": origins.get(q, "cli"),
            "single": _public(singles[q]), "leave_one_out": _public(loo), "loo_loss": loss,
            "unique": unique, "redundancy": round(len(hits & others) / len(hits), 4) if hits else None,
            "beyond_lexical": len(hits - lexical), "recommendation": rec, "reason": why,
        })
    return rows


def _suggest(rows: list[dict[str, Any]], runner: _Runner, full: dict[str, Any], tol: float) -> dict[str, Any]:
    """Keep-set, verified; dropped queries are re-added (best single recall first) if it falls short."""
    keep = [r["query"] for r in rows if r["recommendation"] == "keep"]
    result = runner.run(keep)
    readded: list[str] = []
    spare = sorted((r for r in rows if r["recommendation"] == "drop"),
                   key=lambda r: (-r["single"]["recall"], r["query"]))
    for r in spare:
        if result["recall"] >= full["recall"] - tol:
            break
        keep.append(r["query"])
        readded.append(r["query"])
        result = runner.run(keep)
    return {"queries": keep, "n_queries": len(keep), "readded": readded, **_public(result),
            "recall_delta": round(result["recall"] - full["recall"], 4)}


def tune(repo: Path, spec: Any, queries: list[str], origins: dict[str, str], truth: list[tuple[str, int]],
         cfg: dict[str, Any], *, tolerance: float = 0.0) -> dict[str, Any]:
    """Ablation report for ``queries`` (see the module docstring). ``cfg`` must set the index cache."""
    if not queries:
        raise ValueError("no queries to tune (the spec has none; drop --spec-only or pass --query)")
    started = time.perf_counter()
    runner = _Runner(repo, spec, truth, cfg)
    try:
        full = runner.run(queries)
        lexical = runner.lexical()
        rows = _query_rows(queries, origins, runner, full, lexical["matched"], tolerance)
        suggested = _suggest(rows, runner, full, tolerance)
        n_chunks = len(runner.store.chunks)
        semantic_only = len(full["matched"] - lexical["matched"])
    finally:
        runner.close()
    return {
        "repo": str(repo), "spec": spec.id, "n_truth": len(truth), "n_chunks": n_chunks, "sie_mode": "offline",
        "tolerance": tolerance, "n_queries": len(queries), "all": _public(full), "lexical_net": _public(lexical),
        "semantic_beyond_lexical": semantic_only, "queries": rows, "suggested": suggested,
        "n_drop": sum(r["recommendation"] == "drop" for r in rows), "search_runs": runner.runs,
        "seconds": round(time.perf_counter() - started, 3),
    }


def pick_queries(spec: Any, cfg: dict[str, Any], explicit: list[str] | None, spec_only: bool
                 ) -> tuple[list[str], dict[str, str]]:
    """(queries, origin per query): explicit ``--query`` list, ``spec.queries``, or planner-expanded."""
    from ariadne.core.log import EventLog
    from ariadne.pipeline import make_planner

    spec_qs = {" ".join(q.split()).lower() for q in spec.queries}
    if explicit:
        qs = list(dict.fromkeys(" ".join(q.split()) for q in explicit if q.strip()))
        return qs, {q: "cli" for q in qs}
    if spec_only:
        qs = list(dict.fromkeys(" ".join(q.split()) for q in spec.queries if q.strip()))
    else:
        qs = make_planner(cfg, EventLog(None), "offline").expand_queries(spec)
    return qs, {q: "spec" if " ".join(q.split()).lower() in spec_qs else "planner" for q in qs}


def render_md(r: dict[str, Any]) -> str:
    a, s = r["all"], r["suggested"]
    out = [f"# Query ablation: {r['spec']}", "",
           f"{r['n_queries']} queries, {r['n_truth']} truth sites, {r['n_chunks']} chunks, offline SIE. "
           f"All queries: recall **{a['recall']}**, precision {a['precision']} ({a['n_candidates']} candidates). "
           f"Lexical net alone: recall {r['lexical_net']['recall']}; queries add {r['semantic_beyond_lexical']} "
           f"site(s) beyond it.", "",
           "| # | query | origin | single | LOO | loss | unique | redundancy | advice |",
           "|---:|---|---|---:|---:|---:|---:|---:|---|"]
    for i, q in enumerate(r["queries"], 1):
        text = q["query"].replace("|", "\\|")
        out.append(f"| {i} | {text} | {q['origin']} | {q['single']['recall']} | {q['leave_one_out']['recall']} | "
                   f"{q['loo_loss']} | {q['unique']} | {q['redundancy']} | **{q['recommendation']}** ({q['reason']}) |")
    out += ["", f"Suggested set: {s['n_queries']} queries, recall {s['recall']} ({s['recall_delta']:+}), "
                f"precision {s['precision']}, {s['n_candidates']} candidates."]
    if s["readded"]:
        out.append(f"Re-added to recover recall: {', '.join(s['readded'])}")
    return "\n".join(out) + "\n"


def cmd_query_tune(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._label_tool_truth import truth_for
    from ariadne.pipeline import load_spec

    cfg = _config(args)
    fcfg = feature_config(cfg, FEATURE["name"], DEFAULTS)
    tol = float(fcfg["tolerance"] if args.tolerance is None else args.tolerance)
    if not 0.0 <= tol <= 1.0:
        raise ValueError(f"--tolerance must be in [0, 1], got {tol}")
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"--repo {repo} is not a directory")
    spec = load_spec(args.spec)
    queries, origins = pick_queries(spec, cfg, args.query, args.spec_only)
    if len(queries) > int(fcfg["max_queries"]):
        raise ValueError(f"{len(queries)} queries exceed max_queries={fcfg['max_queries']} (each needs 2 searches)")
    truth, source = truth_for(repo, spec, args.truth)
    with tempfile.TemporaryDirectory(prefix="ariadne-qtune-") as tmp:
        run_cfg = copy.deepcopy(cfg)
        run_cfg.setdefault("index", {})["cache_dir"] = str(args.index_dir.expanduser().resolve()
                                                          if args.index_dir else Path(tmp))
        result = tune(repo, spec, queries, origins, truth, run_cfg, tolerance=tol)
    result["truth_source"] = source
    text = render_md(result) if args.format == "md" else json.dumps(result, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser(
        "query-tune", help="ablate retrieval queries offline: all / leave-one-out / single recall, drop/keep advice",
        description="Leave-one-out and single-query recall of each retrieval query against ground truth "
                    "(offline SIE, no network).",
    )
    p.add_argument("--repo", type=Path, required=True, help="target repository")
    p.add_argument("--spec", type=Path, required=True, help="MigrationSpec JSON")
    p.add_argument("--truth", type=Path, default=None, help="ground-truth JSON (default: AST ground truth)")
    p.add_argument("--query", action="append", help="query to evaluate (repeatable; replaces the default list)")
    p.add_argument("--spec-only", action="store_true", help="tune spec.queries only (default: planner-expanded)")
    p.add_argument("--tolerance", type=float, default=None,
                   help="recall loss still counted as no loss when dropping a query (default 0.0)")
    p.add_argument("--index-dir", type=Path, default=None, help="index cache dir to reuse (default: a temp dir)")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the report here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_query_tune)
