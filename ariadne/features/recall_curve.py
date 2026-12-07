"""Rank-based retrieval metrics of a run: recall@k, precision@k, F1@k, nDCG@k, MRR and AP.

Usage::

    ariadne recall-curve --run runs/<run>                              # JSON, AST truth of the run's repo
    ariadne recall-curve --run runs/<run> --format text                # table + ASCII plot
    ariadne recall-curve --run runs/<run> --truth ground_truth.json --target 0.9 --svg curve.svg
    ariadne recall-curve --run runs/<run> --by fused_score --k 1,3,10,30 --format md
    ariadne recall-curve --run runs/<run> --truth-source eval --check  # exit 1 if --target is never reached

The ranking is the run's ``candidates.json`` in stored order (``--by file``, the pipeline's final
order) or re-sorted by one score (``--by rerank_score|fused_score|dense_score|sparse_score``,
descending, unscored candidates last). Each candidate is matched to ground truth with the
``eval.recall`` rule (see ``_recall_curve_rank`` for ``--truth`` / AST / ``eval.json`` truth;
``eval`` truth gives exact precision but approximate recall and no per-site MRR).

Per k: ``recall`` (distinct truth lines covered by the top k / all truth lines), ``precision``
(relevant chunks / k), ``f1``, ``ndcg`` (binary gains, ideal = all relevant chunks first).
Overall: ``rr`` (1 / rank of the first relevant chunk), ``mrr_truth`` (mean over truth lines of
1 / rank of the first chunk covering it, 0 for missed lines), ``ap`` (average precision over the
relevant chunks) and ``k_at_target``: the smallest k whose recall reaches ``--target``.

``--svg`` writes a standalone SVG line chart (recall and precision against k). Read-only for the
run and the repo; ``--out`` and ``--svg`` are the only writes. Exit codes: 0 ok, 1 ``--check`` and
the target is never reached, 2 bad input. Config (``features.recall-curve``, optional):
``target`` (0.95), ``ks`` ([1, 5, 10, 20, 50, 100]), ``plot_width`` (60), ``plot_height`` (11).
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "recall-curve",
    "summary": "recall@k / precision@k / F1 / nDCG / MRR of a run's candidate ranking vs ground truth; "
               "smallest k reaching a target recall; text table + ASCII plot + optional SVG",
    "commands": ["recall-curve"],
}

DEFAULTS: dict[str, Any] = {"target": 0.95, "ks": [1, 5, 10, 20, 50, 100], "plot_width": 60, "plot_height": 11}


def _f1(r: float, p: float) -> float:
    return round(2 * r * p / (r + p), 4) if r + p else 0.0


def curve(covers: list[frozenset[Any]], weight: float) -> list[dict[str, Any]]:
    """One row per k = 1..n: recall, precision, f1, ndcg, hits (relevant chunks in the top k)."""
    n_rel = sum(1 for c in covers if c)
    idcg_prefix = [0.0]
    for i in range(1, n_rel + 1):
        idcg_prefix.append(idcg_prefix[-1] + 1.0 / math.log2(i + 1))
    covered: set[Any] = set()
    hits, dcg = 0, 0.0
    rows: list[dict[str, Any]] = []
    for i, c in enumerate(covers, start=1):
        if c:
            hits += 1
            dcg += 1.0 / math.log2(i + 1)
        covered |= c
        recall = min(1.0, round(len(covered) * weight, 4))
        precision = round(hits / i, 4)
        idcg = idcg_prefix[min(i, n_rel)]
        rows.append({"k": i, "recall": recall, "precision": precision, "f1": _f1(recall, precision),
                     "ndcg": round(dcg / idcg, 4) if idcg else 0.0, "hits": hits})
    return rows


def summary_metrics(covers: list[frozenset[Any]], n_truth: int, exact: bool) -> dict[str, Any]:
    """rr, mrr_truth, ap and the rank of the first relevant chunk."""
    first = next((i for i, c in enumerate(covers, start=1) if c), None)
    n_rel = sum(1 for c in covers if c)
    ap, hits = 0.0, 0
    for i, c in enumerate(covers, start=1):
        if c:
            hits += 1
            ap += hits / i
    mrr_truth = None
    if exact:
        first_rank: dict[Any, int] = {}
        for i, c in enumerate(covers, start=1):
            for t in c:
                first_rank.setdefault(t, i)
        mrr_truth = round(sum(1.0 / r for r in first_rank.values()) / n_truth, 4) if n_truth else None
    return {"first_relevant_rank": first, "rr": round(1.0 / first, 4) if first else 0.0,
            "mrr_truth": mrr_truth, "ap": round(ap / n_rel, 4) if n_rel else 0.0, "n_relevant": n_rel}


def k_at(rows: list[dict[str, Any]], target: float) -> int | None:
    return next((r["k"] for r in rows if r["recall"] >= target - 1e-9), None)


def parse_ks(text: str | None, default: list[int]) -> list[int]:
    try:
        ks = [int(k) for k in default] if text is None else [int(x) for x in text.split(",") if x.strip()]
    except (TypeError, ValueError) as e:
        raise ValueError(f"--k (or features.recall-curve.ks) expects integers, got {text or default!r}") from e
    if not ks or any(k < 1 for k in ks):
        raise ValueError(f"--k (or features.recall-curve.ks) values must be >= 1, got {text or default!r}")
    return ks


def build(run_dir: Path, *, by: str = "file", source: str = "auto", truth_path: Path | None = None,
          repo: Path | None = None, spec_path: Path | None = None, ks: list[int] | None = None,
          target: float = 0.95) -> dict[str, Any]:
    """The recall-curve report of one run (see the module docstring)."""
    from ariadne.features._recall_curve_rank import labelled, rank, resolve_truth

    if not 0.0 < target <= 1.0:
        raise ValueError(f"--target must be in (0, 1], got {target}")
    loaded = resolve_truth(run_dir, source=source, truth_path=truth_path, repo=repo, spec_path=spec_path)
    ranked = rank(loaded["candidates"], by)
    lab = labelled(loaded, ranked)
    rows = curve(lab["covers"], lab["weight"])
    n = len(rows)
    wanted = sorted({k for k in (ks or DEFAULTS["ks"]) if k <= n} | ({n} if n else set()))
    k_target = k_at(rows, target)
    final = rows[-1] if rows else {"recall": 0.0, "precision": 0.0, "f1": 0.0, "ndcg": 0.0, "hits": 0}
    best_f1 = max(rows, key=lambda r: (r["f1"], -r["k"])) if rows else None
    return {
        "run": str(loaded["run"]["dir"]), "spec": loaded["spec"].id if loaded["spec"] else None,
        "repo": str(loaded["repo"]) if loaded["repo"] else None, "ranked_by": by,
        "truth_source": loaded["source_label"], "exact": lab["exact"], "n_candidates": n,
        "n_truth": lab["n_truth"], "target": target, "k_at_target": k_target,
        "target_reached": k_target is not None,
        "final": {k: final[k] for k in ("recall", "precision", "f1", "ndcg")},
        "best_f1": {"k": best_f1["k"], "f1": best_f1["f1"]} if best_f1 else None,
        **summary_metrics(lab["covers"], lab["n_truth"], lab["exact"]),
        "at_k": [rows[k - 1] for k in wanted],
        "curve": [[r["k"], r["recall"], r["precision"]] for r in rows],
        "warnings": loaded["warnings"],
    }


def ascii_plot(points: list[list[float]], *, target: float | None = None, width: int = 60,
               height: int = 11) -> str:
    """Recall (R) and precision (P) against k; ``*`` where they share a cell, ``-`` the target."""
    if not points:
        return "(no candidates)"
    width, height = max(10, width), max(4, height)
    n = len(points)
    cols = min(width, n)
    grid = [[" "] * cols for _ in range(height)]

    def row_of(v: float) -> int:
        return height - 1 - round(max(0.0, min(1.0, v)) * (height - 1))

    if target is not None:
        tr = row_of(target)
        grid[tr] = ["-"] * cols
    for j in range(cols):
        k = max(1, round((j + 1) * n / cols))
        _, rec, prec = points[k - 1]
        rr, pr = row_of(rec), row_of(prec)
        grid[pr][j] = "P"
        grid[rr][j] = "*" if rr == pr else "R"
    lines = []
    for i, cells in enumerate(grid):
        v = 1.0 - i / (height - 1)
        label = f"{v:4.2f}" if i in (0, height - 1) or i == (height - 1) // 2 else "    "
        lines.append(f"{label} |{''.join(cells)}")
    lines.append("     +" + "-" * cols)
    left, right = "k=1", f"k={n}"
    lines.append("      " + left + " " * max(1, cols - len(left) - len(right)) + right)
    lines.append("      R recall  P precision  * both" + ("  - target" if target is not None else ""))
    return "\n".join(lines)


def svg(report: dict[str, Any], width: int = 640, height: int = 360) -> str:
    """A standalone SVG chart of recall and precision against k."""
    pts = report["curve"]
    ml, mr, mt, mb = 48, 16, 28, 40
    pw, ph = width - ml - mr, height - mt - mb
    n = max(1, len(pts))

    def x(k: float) -> float:
        return ml + (pw * (k - 1) / (n - 1) if n > 1 else pw / 2)

    def y(v: float) -> float:
        return mt + ph * (1.0 - max(0.0, min(1.0, v)))

    def poly(idx: int) -> str:
        return " ".join(f"{x(p[0]):.2f},{y(p[idx]):.2f}" for p in pts)

    title = f"recall@k / precision@k: {report.get('spec') or 'run'} ({report['truth_source']}, by {report['ranked_by']})"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="11">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="{ml}" y="18" font-size="13" fill="#111">{html.escape(title)}</text>']
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y(v):.2f}" y2="{y(v):.2f}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{ml - 6}" y="{y(v) + 4:.2f}" text-anchor="end" fill="#555">{v:.2f}</text>')
    ticks = sorted({1, n, *[round(1 + (n - 1) * f) for f in (0.25, 0.5, 0.75)]})
    for k in ticks:
        out.append(f'<text x="{x(k):.2f}" y="{mt + ph + 16}" text-anchor="middle" fill="#555">{k}</text>')
    out.append(f'<text x="{ml + pw / 2:.2f}" y="{height - 6}" text-anchor="middle" fill="#333">k (top candidates)</text>')
    out.append(f'<line x1="{ml}" x2="{ml}" y1="{mt}" y2="{mt + ph}" stroke="#333"/>')
    out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}" stroke="#333"/>')
    t = report.get("target")
    if t is not None:
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y(t):.2f}" y2="{y(t):.2f}" stroke="#16a34a" '
                   f'stroke-dasharray="4 3"/>')
    if report.get("k_at_target"):
        kx = x(report["k_at_target"])
        out.append(f'<line x1="{kx:.2f}" x2="{kx:.2f}" y1="{mt}" y2="{mt + ph}" stroke="#16a34a" '
                   f'stroke-dasharray="2 3"/>')
        out.append(f'<text x="{kx + 4:.2f}" y="{mt + 12}" fill="#16a34a">k={report["k_at_target"]}</text>')
    if pts:
        out.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{poly(1)}"/>')
        out.append(f'<polyline fill="none" stroke="#d97706" stroke-width="2" points="{poly(2)}"/>')
    lx = ml + pw - 150
    out += [f'<line x1="{lx}" x2="{lx + 18}" y1="{mt + ph - 30}" y2="{mt + ph - 30}" stroke="#2563eb" stroke-width="2"/>',
            f'<text x="{lx + 22}" y="{mt + ph - 26}" fill="#111">recall</text>',
            f'<line x1="{lx}" x2="{lx + 18}" y1="{mt + ph - 14}" y2="{mt + ph - 14}" stroke="#d97706" stroke-width="2"/>',
            f'<text x="{lx + 22}" y="{mt + ph - 10}" fill="#111">precision</text>',
            "</svg>"]
    return "\n".join(out) + "\n"


def _num(v: Any) -> str:
    return "-" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


def _table(rows: list[dict[str, Any]], md: bool) -> list[str]:
    cols = ("k", "recall", "precision", "f1", "ndcg", "hits")
    body = [[_num(r[c]) for c in cols] for r in rows]
    if md:
        return ["| " + " | ".join(cols) + " |", "|" + "---:|" * len(cols),
                *("| " + " | ".join(b) + " |" for b in body)]
    widths = [max(len(c), *(len(b[i]) for b in body)) if body else len(c) for i, c in enumerate(cols)]
    fmt = lambda cells: "  ".join(c.rjust(w) for c, w in zip(cells, widths))  # noqa: E731
    return [fmt(list(cols)), fmt(["-" * w for w in widths]), *(fmt(b) for b in body)]


def _headline(r: dict[str, Any]) -> list[str]:
    tgt = (f"k={r['k_at_target']} reaches recall {r['target']}" if r["target_reached"]
           else f"recall {r['target']} is never reached (final {r['final']['recall']})")
    return [f"{r['n_candidates']} candidates ranked by {r['ranked_by']}, {r['n_truth']} truth lines "
            f"({r['truth_source']}{'' if r['exact'] else ', approximate recall'})",
            f"target: {tgt}",
            f"first relevant rank {_num(r['first_relevant_rank'])}, RR {_num(r['rr'])}, "
            f"MRR(truth) {_num(r['mrr_truth'])}, AP {_num(r['ap'])}, "
            f"best F1 {_num(r['best_f1']['f1']) if r['best_f1'] else '-'} at k={r['best_f1']['k'] if r['best_f1'] else '-'}"]


def render_text(r: dict[str, Any], width: int = 60, height: int = 11) -> str:
    out = [f"recall-curve: {r['run']}", *_headline(r), "", *_table(r["at_k"], md=False), "",
           ascii_plot(r["curve"], target=r["target"], width=width, height=height)]
    out += [f"warning: {w}" for w in r["warnings"]]
    return "\n".join(out) + "\n"


def render_md(r: dict[str, Any], width: int = 60, height: int = 11) -> str:
    out = [f"# Recall curve: {r.get('spec') or Path(r['run']).name}", "", *(f"- {h}" for h in _headline(r)), "",
           *_table(r["at_k"], md=True), "", "```", ascii_plot(r["curve"], target=r["target"], width=width,
                                                               height=height), "```"]
    out += [f"> warning: {w}" for w in r["warnings"]]
    return "\n".join(out) + "\n"


def cmd_recall_curve(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._run_present_data import check_out
    from ariadne.guard.policy import redact

    fc = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    svg_out = check_out(args.svg, args.run) if args.svg else None
    out = check_out(args.out, args.run) if args.out else None
    target = float(args.target if args.target is not None else fc["target"])
    report = build(args.run, by=args.by, source=args.truth_source, truth_path=args.truth, repo=args.repo,
                   spec_path=args.spec, ks=parse_ks(args.k, list(fc["ks"])), target=target)
    w, h = int(fc["plot_width"]), int(fc["plot_height"])
    if args.format == "text":
        text = redact(render_text(report, w, h))
    elif args.format == "md":
        text = redact(render_md(report, w, h))
    else:
        text = json.dumps(report, indent=2) + "\n"
    if svg_out:
        svg_out.write_text(svg(report), encoding="utf-8")
    if out:
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 1 if args.check and not report["target_reached"] else 0


def register(sub: Any) -> None:
    from ariadne.features._recall_curve_rank import RANK_KEYS, TRUTH_SOURCES

    p = sub.add_parser("recall-curve", help="recall@k / precision@k / nDCG / MRR of a run's candidate ranking",
                       description="Rank-based retrieval metrics of a run's candidates.json vs ground truth.")
    p.add_argument("--run", type=Path, required=True, help="run directory (needs candidates.json)")
    p.add_argument("--truth", type=Path, default=None, help="ground-truth JSON (label --export / fixture / GroundTruth)")
    p.add_argument("--truth-source", choices=TRUTH_SOURCES, default="auto",
                   help="file, ast (repo now), eval (run's eval.json); auto = first available")
    p.add_argument("--repo", type=Path, default=None, help="repo for AST truth (default: the run's repo)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the run's plan.json spec)")
    p.add_argument("--by", choices=RANK_KEYS, default="file", help="ranking: stored order or a score (default file)")
    p.add_argument("--k", default=None, help="comma-separated k values for the table (default 1,5,10,20,50,100)")
    p.add_argument("--target", type=float, default=None, help="target recall for k_at_target (default 0.95)")
    p.add_argument("--check", action="store_true", help="exit 1 when the target recall is never reached")
    p.add_argument("--svg", type=Path, default=None, help="also write an SVG chart here")
    p.add_argument("--format", choices=("json", "text", "md"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_recall_curve)
