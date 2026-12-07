"""Score distributions of a run's retrieved chunks, true vs false positives, and a threshold to use.

Usage::

    ariadne score-dist --run runs/<run>                                 # rerank_score, JSON
    ariadne score-dist --run runs/<run> --format text --bins 12          # histograms + quantiles
    ariadne score-dist --run runs/<run> --score all --format md          # every score kind
    ariadne score-dist --run runs/<run> --score fused_score --min-recall 0.98
    ariadne score-dist --run runs/<run> --truth ground_truth.json --unscored drop

Each candidate of ``candidates.json`` is a true positive when it matches at least one ground-truth
line (``eval.recall`` rule; truth from ``--truth``, the AST of the run's repo or the run's
``eval.json``, see ``_recall_curve_rank``) and a false positive otherwise. Per score kind
(``rerank_score``, ``fused_score``, ``dense_score``, ``sparse_score``):

* per class: count, unscored count (candidates without that score, e.g. lexical-only hits),
  mean, std and quantiles (min, p10, p25, median, p75, p90, max);
* a shared-bin histogram (``--bins``) drawn with ASCII bars in text/md output;
* separation: ROC ``auc`` (Mann-Whitney, ties count 1/2: the chance a random true positive
  scores above a random false positive), Cohen's ``d`` and the Kolmogorov-Smirnov ``ks`` gap;
* a threshold sweep over every distinct score: keeping chunks with score >= t (unscored chunks
  are kept unless ``--unscored drop``), truth-level recall, chunk precision and F1. ``suggested``
  is the threshold with the best F1 (ties: higher recall, then higher threshold) or, with
  ``--min-recall R``, the highest-precision threshold whose recall stays >= R. For
  ``rerank_score`` the configured ``search.rerank_threshold`` is evaluated as ``current``.

Candidates under the configured threshold never reach ``candidates.json``, so a suggestion can only
raise it. Read-only; ``--out`` is the only write. Exit codes: 0 ok, 2 bad input.
Config (``features.score-dist``, optional): ``bins`` (10), ``bar_width`` (30), ``max_sweep_rows`` (25).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "score-dist",
    "summary": "retrieval/rerank score distributions of true vs false positive chunks: histograms, quantiles, "
               "AUC/separation and a suggested threshold (best F1 or --min-recall)",
    "commands": ["score-dist"],
}

DEFAULTS: dict[str, Any] = {"bins": 10, "bar_width": 30, "max_sweep_rows": 25}
QUANTILES: tuple[tuple[str, float], ...] = (("min", 0.0), ("p10", 0.1), ("p25", 0.25), ("median", 0.5),
                                            ("p75", 0.75), ("p90", 0.9), ("max", 1.0))


def quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation quantile of an ascending list (numpy's default method)."""
    if not sorted_vals:
        raise ValueError("quantile of an empty list")
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def describe(vals: list[float], unscored: int) -> dict[str, Any]:
    s = sorted(vals)
    out: dict[str, Any] = {"n": len(s), "unscored": unscored}
    if not s:
        return {**out, "mean": None, "std": None, **{name: None for name, _ in QUANTILES}}
    out["mean"] = round(statistics.fmean(s), 6)
    out["std"] = round(statistics.pstdev(s), 6) if len(s) > 1 else 0.0
    out.update({name: round(quantile(s, q), 6) for name, q in QUANTILES})
    return out


def auc(pos: list[float], neg: list[float]) -> float | None:
    """P(score(pos) > score(neg)) + 0.5 P(tie), via rank sums; None when a class is empty."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0  # 1-based average rank of the tie group
        rank_sum += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    u = rank_sum - len(pos) * (len(pos) + 1) / 2.0
    return round(u / (len(pos) * len(neg)), 4)


def cohen_d(pos: list[float], neg: list[float]) -> float | None:
    if len(pos) < 2 or len(neg) < 2:
        return None
    vp, vn = statistics.variance(pos), statistics.variance(neg)
    pooled = math.sqrt(((len(pos) - 1) * vp + (len(neg) - 1) * vn) / (len(pos) + len(neg) - 2))
    if pooled == 0:
        return None
    return round((statistics.fmean(pos) - statistics.fmean(neg)) / pooled, 4)


def ks_stat(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    sp, sn = sorted(pos), sorted(neg)
    best, i, j = 0.0, 0, 0
    for v in sorted(set(sp) | set(sn)):
        while i < len(sp) and sp[i] <= v:
            i += 1
        while j < len(sn) and sn[j] <= v:
            j += 1
        best = max(best, abs(i / len(sp) - j / len(sn)))
    return round(best, 4)


def histogram(pos: list[float], neg: list[float], bins: int) -> list[dict[str, Any]]:
    """Shared equal-width bins over [min, max] of both classes; the last bin is closed."""
    allv = pos + neg
    if not allv:
        return []
    lo, hi = min(allv), max(allv)
    width = (hi - lo) / bins if hi > lo else 1.0
    rows = [{"lo": round(lo + i * width, 6), "hi": round(lo + (i + 1) * width, 6) if hi > lo else round(hi, 6),
             "tp": 0, "fp": 0} for i in range(bins if hi > lo else 1)]

    def idx(v: float) -> int:
        return 0 if hi == lo else min(len(rows) - 1, int((v - lo) / width))

    for v in pos:
        rows[idx(v)]["tp"] += 1
    for v in neg:
        rows[idx(v)]["fp"] += 1
    return rows


def _metrics(keep: list[bool], covers: list[frozenset[Any]], weight: float) -> dict[str, Any]:
    covered: set[Any] = set()
    hits = kept = 0
    for k, c in zip(keep, covers):
        if k:
            kept += 1
            hits += bool(c)
            covered |= c
    recall = min(1.0, round(len(covered) * weight, 4))
    precision = round(hits / kept, 4) if kept else 0.0
    f1 = round(2 * recall * precision / (recall + precision), 4) if recall + precision else 0.0
    return {"kept": kept, "recall": recall, "precision": precision, "f1": f1}


def sweep(scores: list[float | None], covers: list[frozenset[Any]], weight: float,
          keep_unscored: bool) -> list[dict[str, Any]]:
    """One row per distinct score t (ascending): metrics when keeping score >= t."""
    rows = []
    for t in sorted({s for s in scores if s is not None}):
        keep = [(s is None and keep_unscored) or (s is not None and s >= t) for s in scores]
        rows.append({"threshold": round(t, 6), **_metrics(keep, covers, weight)})
    return rows


def suggest(rows: list[dict[str, Any]], min_recall: float | None) -> dict[str, Any] | None:
    if not rows:
        return None
    if min_recall is not None:
        ok = [r for r in rows if r["recall"] >= min_recall - 1e-9]
        if not ok:
            return None
        best = max(ok, key=lambda r: (r["precision"], r["threshold"]))
        return {**best, "criterion": f"max precision with recall >= {min_recall}"}
    best = max(rows, key=lambda r: (r["f1"], r["recall"], r["threshold"]))
    return {**best, "criterion": "max F1"}


def _sample(rows: list[dict[str, Any]], limit: int, keep: list[float]) -> list[dict[str, Any]]:
    if len(rows) <= limit:
        return rows
    step = (len(rows) - 1) / max(1, limit - 1)
    idx = {round(i * step) for i in range(limit)}
    idx |= {i for i, r in enumerate(rows) if r["threshold"] in keep}
    return [rows[i] for i in sorted(idx)]


def analyze_score(cands: list[dict[str, Any]], lab: dict[str, Any], key: str, *, bins: int,
                  keep_unscored: bool, min_recall: float | None, current: float | None,
                  max_rows: int) -> dict[str, Any]:
    from ariadne.features._recall_curve_rank import score_of

    scores = [score_of(c, key) for c in cands]
    pos = [s for s, r in zip(scores, lab["relevant"]) if r and s is not None]
    neg = [s for s, r in zip(scores, lab["relevant"]) if not r and s is not None]
    un_tp = sum(1 for s, r in zip(scores, lab["relevant"]) if r and s is None)
    un_fp = sum(1 for s, r in zip(scores, lab["relevant"]) if not r and s is None)
    rows = sweep(scores, lab["covers"], lab["weight"], keep_unscored)
    sug = suggest(rows, min_recall)
    out: dict[str, Any] = {
        "score": key, "n_scored": len(pos) + len(neg),
        "true_positives": describe(pos, un_tp), "false_positives": describe(neg, un_fp),
        "separation": {"auc": auc(pos, neg), "cohen_d": cohen_d(pos, neg), "ks": ks_stat(pos, neg)},
        "histogram": histogram(pos, neg, bins),
        "keep_all": _metrics([keep_unscored or s is not None for s in scores], lab["covers"], lab["weight"]),
        "suggested": sug,
        "current": None,
    }
    if current is not None:
        keep = [(s is None and keep_unscored) or (s is not None and s >= current) for s in scores]
        out["current"] = {"threshold": current, **_metrics(keep, lab["covers"], lab["weight"])}
    out["sweep"] = _sample(rows, max_rows, [sug["threshold"]] if sug else [])
    out["sweep_total"] = len(rows)
    return out


def build(run_dir: Path, *, scores: list[str], source: str = "auto", truth_path: Path | None = None,
          repo: Path | None = None, spec_path: Path | None = None, bins: int = 10, keep_unscored: bool = True,
          min_recall: float | None = None, rerank_threshold: float | None = None,
          max_rows: int = 25) -> dict[str, Any]:
    from ariadne.features._recall_curve_rank import SCORE_KEYS, labelled, resolve_truth

    if bins < 1:
        raise ValueError(f"--bins must be >= 1, got {bins}")
    if min_recall is not None and not 0.0 <= min_recall <= 1.0:
        raise ValueError(f"--min-recall must be in [0, 1], got {min_recall}")
    for s in scores:
        if s not in SCORE_KEYS:
            raise ValueError(f"--score must be one of {', '.join(SCORE_KEYS)} or all, got {s!r}")
    loaded = resolve_truth(run_dir, source=source, truth_path=truth_path, repo=repo, spec_path=spec_path)
    cands = loaded["candidates"]
    lab = labelled(loaded, cands)
    per = [analyze_score(cands, lab, k, bins=bins, keep_unscored=keep_unscored, min_recall=min_recall,
                         current=rerank_threshold if k == "rerank_score" else None, max_rows=max_rows)
           for k in scores]
    return {"run": str(loaded["run"]["dir"]), "spec": loaded["spec"].id if loaded["spec"] else None,
            "truth_source": loaded["source_label"], "exact": lab["exact"], "n_candidates": len(cands),
            "n_true": sum(lab["relevant"]), "n_false": len(cands) - sum(lab["relevant"]),
            "n_truth": lab["n_truth"], "unscored": "keep" if keep_unscored else "drop",
            "min_recall": min_recall, "scores": per, "warnings": loaded["warnings"]}


def _f(v: Any, nd: int = 4) -> str:
    if v is None:
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _bars(hist: list[dict[str, Any]], width: int) -> list[str]:
    peak = max([max(h["tp"], h["fp"]) for h in hist] or [1]) or 1
    out = []
    for h in hist:
        tp = "#" * round(h["tp"] / peak * width)
        fp = "x" * round(h["fp"] / peak * width)
        out.append(f"[{_f(h['lo'], 3):>7}, {_f(h['hi'], 3):>7}]  TP {h['tp']:>4} {tp:<{width}}  FP {h['fp']:>4} {fp}")
    return out


def _section(s: dict[str, Any], width: int, md: bool) -> list[str]:
    tp, fp, sep = s["true_positives"], s["false_positives"], s["separation"]
    head = f"## {s['score']}" if md else f"== {s['score']} =="
    cols = ["class", "n", "unscored", "mean", "std", *(q for q, _ in QUANTILES)]
    rows = [["TP", *(_f(tp[c]) for c in cols[1:])], ["FP", *(_f(fp[c]) for c in cols[1:])]]
    if md:
        table = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols), *("| " + " | ".join(r) + " |" for r in rows)]
    else:
        w = [max(len(cols[i]), *(len(r[i]) for r in rows)) for i in range(len(cols))]
        table = ["  ".join(c.rjust(x) for c, x in zip(cols, w)), *("  ".join(c.rjust(x) for c, x in zip(r, w)) for r in rows)]
    out = [head, "", *table, "",
           f"separation: AUC {_f(sep['auc'])}, Cohen's d {_f(sep['cohen_d'])}, KS {_f(sep['ks'])}"]
    if s["histogram"]:
        out += ["", "histogram (# true positives, x false positives):", *(["```"] if md else []),
                *_bars(s["histogram"], width), *(["```"] if md else [])]
    if sep["auc"] is not None and sep["auc"] < 0.5:
        out.append(f"note: AUC < 0.5, so higher {s['score']} means *less* likely relevant on this run")
    ka, sug, cur = s["keep_all"], s["suggested"], s["current"]
    out += ["", f"keep all: recall {_f(ka['recall'])}, precision {_f(ka['precision'])}, F1 {_f(ka['f1'])} ({ka['kept']} kept)"]
    if cur:
        out.append(f"current threshold {cur['threshold']}: recall {_f(cur['recall'])}, precision "
                   f"{_f(cur['precision'])}, F1 {_f(cur['f1'])} ({cur['kept']} kept)")
    if sug:
        out.append(f"suggested threshold {sug['threshold']} ({sug['criterion']}): recall {_f(sug['recall'])}, "
                   f"precision {_f(sug['precision'])}, F1 {_f(sug['f1'])} ({sug['kept']} kept)")
    else:
        out.append("suggested threshold: none (no scored candidates, or --min-recall unreachable)")
    return out + [""]


def render(r: dict[str, Any], width: int = 30, md: bool = False) -> str:
    title = f"# Score distributions: {r.get('spec') or Path(r['run']).name}" if md else f"score-dist: {r['run']}"
    out = [title, "", f"{r['n_candidates']} candidates: {r['n_true']} true, {r['n_false']} false positives; "
           f"truth {r['truth_source']} ({r['n_truth']} lines{'' if r['exact'] else ', approximate recall'}); "
           f"unscored candidates: {r['unscored']}", ""]
    for s in r["scores"]:
        out += _section(s, width, md)
    out += [f"{'> ' if md else ''}warning: {w}" for w in r["warnings"]]
    return "\n".join(out).rstrip() + "\n"


def cmd_score_dist(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._recall_curve_rank import SCORE_KEYS
    from ariadne.features._run_present_data import check_out
    from ariadne.guard.policy import redact

    cfg = _config(args)
    out = check_out(args.out, args.run) if args.out else None
    fc = feature_config(cfg, FEATURE["name"], DEFAULTS)
    scores = list(SCORE_KEYS) if args.score == "all" else [args.score]
    thr = (cfg.get("search") or {}).get("rerank_threshold")
    report = build(args.run, scores=scores, source=args.truth_source, truth_path=args.truth, repo=args.repo,
                   spec_path=args.spec, bins=int(args.bins if args.bins is not None else fc["bins"]),
                   keep_unscored=args.unscored == "keep", min_recall=args.min_recall,
                   rerank_threshold=float(thr) if isinstance(thr, (int, float)) and not isinstance(thr, bool)
                   and math.isfinite(thr) else None,
                   max_rows=int(fc["max_sweep_rows"]))
    if args.format in ("text", "md"):
        text = redact(render(report, int(fc["bar_width"]), md=args.format == "md"))
    else:
        text = json.dumps(report, indent=2) + "\n"
    if out:
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def register(sub: Any) -> None:
    from ariadne.features._recall_curve_rank import SCORE_KEYS, TRUTH_SOURCES

    p = sub.add_parser("score-dist", help="score distributions of true vs false positive chunks + threshold advice",
                       description="Histograms, quantiles, AUC and a suggested threshold for a run's candidate scores.")
    p.add_argument("--run", type=Path, required=True, help="run directory (needs candidates.json)")
    p.add_argument("--score", choices=(*SCORE_KEYS, "all"), default="rerank_score", help="score kind (default rerank_score)")
    p.add_argument("--truth", type=Path, default=None, help="ground-truth JSON (label --export / fixture / GroundTruth)")
    p.add_argument("--truth-source", choices=TRUTH_SOURCES, default="auto",
                   help="file, ast (repo now), eval (run's eval.json); auto = first available")
    p.add_argument("--repo", type=Path, default=None, help="repo for AST truth (default: the run's repo)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the run's plan.json spec)")
    p.add_argument("--bins", type=int, default=None, help="histogram bins (default 10)")
    p.add_argument("--unscored", choices=("keep", "drop"), default="keep",
                   help="whether candidates without the score survive a threshold (default keep)")
    p.add_argument("--min-recall", type=float, default=None, help="suggest the best-precision threshold keeping this recall")
    p.add_argument("--format", choices=("json", "text", "md"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_score_dist)
