"""Recall / precision of predicted sites (or retrieved chunks) against AST ground truth.

Predictions may be ``Site`` objects (a single line), ``Candidate`` objects (a
line span: the retrieved chunk), ``(path, line)`` tuples, ``(path, start, end)``
tuples, or dicts carrying ``path`` and ``line`` or ``start_line``/``end_line``.

Matching rule: each truth usage ``(path, t)`` owns the line span ``[s, e]`` of the
statement it sits in (``truth.spans`` from ``ast_ground_truth``; ``(t, t)`` when
truth is a plain list). A prediction covering ``[start, end]`` in the same file
matches it when ``[start - tolerance, end + tolerance]`` overlaps ``[s, e]``, so a
site reported on any line of a multi-line call matches. When ``repo`` is given,
predictions are also widened to the statement span(s) their endpoints sit in,
and plain-list truth gets its statement spans by parsing the file.

Counts:
  tp  truth lines matched by at least one prediction (recall numerator)
  fn  truth lines matched by none (listed in ``missed``)
  fp  predictions that match no truth line (listed in ``false_positives``)
  recall    = tp / len(truth)
  precision = matched predictions / len(predictions)
For chunk-level predictions precision is per chunk, not per line; ``unit`` says which.
"""
from __future__ import annotations

import ast
import bisect
from pathlib import Path
from typing import Any, Iterable

from ariadne.core.types import Candidate, Site
from ariadne.eval.groundtruth import SCOPE_NODES, statement_span

Span = tuple[str, int, int]


def _norm_path(p: str) -> str:
    p = str(p).replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _to_span(pred: Any) -> tuple[Span, str]:
    """(path, start, end) and the unit ("line" or "span") of one prediction."""
    if isinstance(pred, Site):
        return (_norm_path(pred.path), pred.line, pred.line), "line"
    if isinstance(pred, Candidate):
        return (_norm_path(pred.path), pred.start_line, pred.end_line), "span"
    if isinstance(pred, dict):
        if "line" in pred:
            ln = int(pred["line"])
            return (_norm_path(pred["path"]), ln, ln), "line"
        if "start_line" in pred and "end_line" in pred:
            return (_norm_path(pred["path"]), int(pred["start_line"]), int(pred["end_line"])), "span"
        raise ValueError(f"prediction dict needs 'path' and 'line' or 'start_line'/'end_line': {pred!r}")
    if isinstance(pred, (tuple, list)):
        if len(pred) == 2:
            return (_norm_path(pred[0]), int(pred[1]), int(pred[1])), "line"
        if len(pred) == 3:
            return (_norm_path(pred[0]), int(pred[1]), int(pred[2])), "span"
    raise TypeError(f"unsupported prediction type {type(pred).__name__}: {pred!r}")


class _StatementSpans:
    """Per-file innermost-statement line spans, parsed lazily from ``repo``."""

    def __init__(self, repo: Path):
        self.repo = repo
        self._cache: dict[str, list[tuple[int, int]] | None] = {}

    def _spans(self, path: str) -> list[tuple[int, int]] | None:
        if path not in self._cache:
            f = self.repo / path
            try:
                tree = ast.parse(f.read_text(encoding="utf-8-sig", errors="replace"))
            except (OSError, SyntaxError, ValueError, RecursionError):
                self._cache[path] = None
                return None
            self._cache[path] = sorted(statement_span(n) for n in ast.walk(tree) if isinstance(n, SCOPE_NODES))
        return self._cache[path]

    def widen(self, path: str, line: int) -> tuple[int, int]:
        """Innermost statement span containing ``line``; ``(line, line)`` if unknown."""
        spans = self._spans(path)
        if not spans:
            return line, line
        best: tuple[int, int] | None = None
        hi = bisect.bisect_right(spans, (line, float("inf")))
        for s, e in spans[:hi]:
            if s <= line <= e and (best is None or e - s < best[1] - best[0]):
                best = (s, e)
        return best or (line, line)


def recall_report(
    sites_or_candidates: Iterable[Any],
    truth: Iterable[tuple[str, int]],
    *,
    tolerance: int = 0,
    repo: Path | None = None,
) -> dict[str, Any]:
    """Compare predictions to ground truth; see the module docstring for the rules."""
    if tolerance < 0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance}")
    truth = list(truth) if not isinstance(truth, list) else truth
    given_spans: dict[tuple[str, int], tuple[int, int]] = getattr(truth, "spans", {}) or {}
    truth_spans: dict[tuple[str, int], tuple[int, int]] = {}
    for p, ln in truth:
        key = (_norm_path(p), int(ln))
        span = given_spans.get((p, ln)) or given_spans.get(key)
        truth_spans[key] = (int(span[0]), int(span[1])) if span else (key[1], key[1])
    truth_set = sorted(truth_spans)
    preds: list[Span] = []
    units: set[str] = set()
    for p in sites_or_candidates:
        span, unit = _to_span(p)
        preds.append(span)
        units.add(unit)
    preds = sorted(set(preds))
    stmt = _StatementSpans(Path(repo)) if repo is not None else None

    truth_by_file: dict[str, list[tuple[int, int, int]]] = {}  # path -> [(span start, span end, line)]
    for (path, ln), (s, e) in truth_spans.items():
        if stmt is not None and (s, e) == (ln, ln):
            s, e = stmt.widen(path, ln)
        truth_by_file.setdefault(path, []).append((min(s, ln), max(e, ln), ln))
    for spans in truth_by_file.values():
        spans.sort()

    matched_truth: set[tuple[str, int]] = set()
    false_positives: list[Span] = []
    for path, start, end in preds:
        w_start, w_end = start, end
        if stmt is not None:
            w_start = min(start, stmt.widen(path, start)[0])
            w_end = max(end, stmt.widen(path, end)[1])
        lo_line, hi_line = w_start - tolerance, w_end + tolerance
        spans = truth_by_file.get(path, [])
        hit = False
        for _start, e, ln in spans[: bisect.bisect_right(spans, (hi_line, float("inf"), 0))]:
            if e >= lo_line:
                matched_truth.add((path, ln))
                hit = True
        if not hit:
            false_positives.append((path, start, end))

    tp = len(matched_truth)
    fn_list = [t for t in truth_set if t not in matched_truth]
    n_pred = len(preds)
    matched_preds = n_pred - len(false_positives)
    return {
        "recall": round(tp / len(truth_set), 4) if truth_set else 1.0,
        "precision": round(matched_preds / n_pred, 4) if n_pred else (1.0 if not truth_set else 0.0),
        "tp": tp,
        "fp": len(false_positives),
        "fn": len(fn_list),
        "n_truth": len(truth_set),
        "n_predicted": n_pred,
        "matched_predictions": matched_preds,
        "unit": "line" if units <= {"line"} else ("span" if units == {"span"} else "mixed"),
        "tolerance": tolerance,
        "statement_spans": bool(given_spans) or stmt is not None,
        "missed": [{"path": p, "line": ln} for p, ln in fn_list],
        "false_positives": [{"path": p, "start_line": s, "end_line": e} for p, s, e in false_positives],
    }
