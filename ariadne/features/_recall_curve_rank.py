"""Ranked candidates of a run labelled against ground truth; shared by ``recall-curve`` and ``score-dist``.

Each retrieved chunk of ``candidates.json`` gets the set of truth lines it matches, with the same
rule as ``eval.recall.recall_report`` (statement spans, widening through the repo's AST). Truth
comes from (``resolve_truth``):

* ``file``  a ground-truth / labels-export file (``--truth``, any shape ``_label_tool_truth``
  reads): exact;
* ``ast``   ``ast_ground_truth`` of the run's repo as it is now: exact, but line numbers may have
  drifted when the run kept edits (a warning says so);
* ``eval``  the run's own ``eval.json``: a candidate is relevant unless it is listed in
  ``retrieval.false_positives``. Which truth lines each relevant chunk covers is unknown, so
  per-line recall is *approximated* by spreading the run's final retrieval recall evenly over the
  relevant chunks (``exact: false``).

``auto`` picks file, else ast (repo and spec readable), else eval.
"""
from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Any

SCORE_KEYS: tuple[str, ...] = ("rerank_score", "fused_score", "dense_score", "sparse_score")
RANK_KEYS: tuple[str, ...] = ("file", *SCORE_KEYS)
TRUTH_SOURCES: tuple[str, ...] = ("auto", "file", "ast", "eval")


def _norm(p: Any) -> str:
    p = str(p).replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def score_of(cand: dict[str, Any], key: str) -> float | None:
    """The candidate's ``key`` score, None when it is missing, not a number, NaN or infinite."""
    v = cand.get(key)
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
        return None
    return float(v)


def rank(cands: list[dict[str, Any]], by: str) -> list[dict[str, Any]]:
    """Candidates in ranking order: ``file`` keeps the stored order, a score key sorts descending
    (stable; candidates without that score go last in stored order)."""
    if by not in RANK_KEYS:
        raise ValueError(f"--by must be one of {', '.join(RANK_KEYS)}, got {by!r}")
    if by == "file":
        return list(cands)
    scored = [c for c in cands if score_of(c, by) is not None]
    rest = [c for c in cands if score_of(c, by) is None]
    return sorted(scored, key=lambda c: -score_of(c, by)) + rest  # type: ignore[operator]


def match_sets(cands: list[dict[str, Any]], truth: list[tuple[str, int]],
               repo: Path | None) -> list[frozenset[tuple[str, int]]]:
    """Per candidate, the truth lines it matches (``recall_report``'s rule, tolerance 0)."""
    from ariadne.eval.recall import _StatementSpans

    given = getattr(truth, "spans", {}) or {}
    stmt = _StatementSpans(Path(repo)) if repo is not None else None
    by_file: dict[str, list[tuple[int, int, int]]] = {}
    for p, ln in truth:
        key = (_norm(p), int(ln))
        span = given.get((p, ln)) or given.get(key)
        s, e = (int(span[0]), int(span[1])) if span else (key[1], key[1])
        if stmt is not None and (s, e) == (key[1], key[1]):
            s, e = stmt.widen(key[0], key[1])
        by_file.setdefault(key[0], []).append((min(s, key[1]), max(e, key[1]), key[1]))
    for rows in by_file.values():
        rows.sort()
    out: list[frozenset[tuple[str, int]]] = []
    for c in cands:
        path, start, end = _norm(c["path"]), int(c["start_line"]), int(c["end_line"])
        if stmt is not None:
            start = min(start, stmt.widen(path, start)[0])
            end = max(end, stmt.widen(path, end)[1])
        rows = by_file.get(path, [])
        hits = {(path, ln) for s, e, ln in rows[: bisect.bisect_right(rows, (end, float("inf"), 0))] if e >= start}
        out.append(frozenset(hits))
    return out


def _int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return None


def eval_labels(cands: list[dict[str, Any]], eval_doc: Any) -> tuple[list[bool], int, float]:
    """(relevant per candidate, n_truth, final retrieval recall) from a run's eval.json."""
    ret = eval_doc.get("retrieval") if isinstance(eval_doc, dict) else None
    if not isinstance(ret, dict) or not isinstance(ret.get("false_positives"), list):
        raise ValueError("eval.json has no retrieval.false_positives list; pass --truth or a readable repo")
    fps = {(_norm(f.get("path")), _int(f.get("start_line", 0)), _int(f.get("end_line", 0)))
           for f in ret["false_positives"] if isinstance(f, dict)}
    rel = [(_norm(c["path"]), int(c["start_line"]), int(c["end_line"])) not in fps for c in cands]
    n_truth = ret.get("n_truth")
    recall = ret.get("recall")
    if isinstance(recall, bool) or not isinstance(recall, (int, float)) or not math.isfinite(recall):
        recall = 1.0 if any(rel) else 0.0
    return (rel, n_truth if isinstance(n_truth, int) and not isinstance(n_truth, bool) and n_truth > 0 else 0,
            min(1.0, max(0.0, float(recall))))


def resolve_truth(run_dir: Path, *, source: str = "auto", truth_path: Path | None = None,
                  repo: Path | None = None, spec_path: Path | None = None) -> dict[str, Any]:
    """Load the run and its truth. Returns ``{run, candidates, repo, spec, source, truth?, eval?, warnings}``."""
    from ariadne.features._label_tool_truth import load_truth, read_json, run_candidates, run_files, run_repo_spec

    if source not in TRUTH_SOURCES:
        raise ValueError(f"--truth-source must be one of {', '.join(TRUTH_SOURCES)}, got {source!r}")
    run = run_files(run_dir)
    if not (run["dir"] / "candidates.json").is_file():
        raise ValueError(f"{run['dir']} has no candidates.json")
    cands = run_candidates(run["dir"])
    for i, c in enumerate(cands):
        if not isinstance(c["path"], str) or not all(
                isinstance(c[k], int) and not isinstance(c[k], bool) for k in ("start_line", "end_line")):
            raise ValueError(f"candidates.json entry {i} needs a string path and integer start_line/end_line")
    repo_path, spec = run_repo_spec(run, repo, spec_path)
    if source == "auto":
        source = "file" if truth_path else ("ast" if repo_path is not None and spec is not None else "eval")
    out: dict[str, Any] = {"run": run, "candidates": cands, "repo": repo_path, "spec": spec, "source": source,
                           "warnings": []}
    if source == "file":
        if truth_path is None:
            raise ValueError("--truth-source file needs --truth")
        out["truth"] = load_truth(truth_path)
        out["source_label"] = f"file:{Path(truth_path).name}"
    elif source == "ast":
        if repo_path is None or spec is None:
            raise ValueError("AST truth needs a readable repo and a spec (pass --repo / --spec)")
        from ariadne.eval.groundtruth import ast_ground_truth

        out["truth"] = ast_ground_truth(repo_path, spec)
        out["source_label"] = "ast"
        kept = (run["summary"].get("batches") or {}).get("kept") if isinstance(run["summary"].get("batches"), dict) else 0
        if run["summary"].get("dry_run") is False and kept:
            out["warnings"].append(f"the run kept {kept} batch(es): AST truth is read from the repo as it is now, "
                                   "so line numbers may have drifted; pass --truth from before the run")
    else:
        if not (run["dir"] / "eval.json").is_file():
            raise ValueError(f"{run['dir']} has no eval.json and no truth was given (pass --truth or --repo)")
        out["eval"] = read_json(run["dir"] / "eval.json", "eval.json")
        out["source_label"] = "eval"
        out["warnings"].append("truth from eval.json: chunk relevance is exact, per-line recall is approximated")
    return out


def labelled(loaded: dict[str, Any], ranked: list[dict[str, Any]]) -> dict[str, Any]:
    """Relevance per ranked candidate plus what recall needs: ``{relevant, gains, n_truth, exact, covers}``.

    ``covers[i]`` is the set of truth ids the i-th candidate matches (exact sources) or a
    synthetic one-element set (eval source); ``weight`` is the recall one truth id is worth."""
    if "truth" in loaded:
        sets = match_sets(ranked, loaded["truth"], loaded["repo"])
        n_truth = len({(_norm(p), int(ln)) for p, ln in loaded["truth"]})
        return {"covers": sets, "relevant": [bool(s) for s in sets], "n_truth": n_truth,
                "weight": (1.0 / n_truth) if n_truth else 0.0, "exact": True}
    rel, n_truth, final_recall = eval_labels(ranked, loaded["eval"])
    n_rel = sum(rel)
    covers = [frozenset({("#", i)}) if r else frozenset() for i, r in enumerate(rel)]
    return {"covers": covers, "relevant": rel, "n_truth": n_truth,
            "weight": (final_recall / n_rel) if n_rel else 0.0, "exact": False}
