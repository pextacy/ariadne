"""Leaderboard ranking and rendering for ``ariadne bench`` (JSON rows + a markdown table)."""
from __future__ import annotations

from typing import Any

# (header, row key, kind) for the markdown table; kind picks the cell formatter.
_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("Rank", "rank", "int"),
    ("Label", "label", "text"),
    ("Spec", "spec", "text"),
    ("Status", "status", "text"),
    ("Chunks", "n_chunks", "int"),
    ("Cands", "n_candidates", "int"),
    ("Sites", "n_sites", "int"),
    ("Truth", "n_truth", "int"),
    ("Retr R", "retrieval_recall", "ratio"),
    ("Retr P", "retrieval_precision", "ratio"),
    ("Sem R", "semantic_recall", "ratio"),
    ("Sites R", "sites_recall", "ratio"),
    ("Sites P", "sites_precision", "ratio"),
    ("Sites F1", "sites_f1", "ratio"),
    ("Time (s)", "total_s", "secs"),
)
SORT_KEYS = ("sites_f1", "sites_recall", "retrieval_recall", "total_s")


def f1(recall: float | None, precision: float | None) -> float | None:
    """Harmonic mean of recall and precision, rounded to 4 places; None when either is missing."""
    if recall is None or precision is None:
        return None
    if recall + precision == 0:
        return 0.0
    return round(2 * recall * precision / (recall + precision), 4)


def _sort_key(row: dict[str, Any], sort_by: str) -> tuple[Any, ...]:
    """Successful rows first; then ``sort_by`` (ascending for time, else descending); ties by
    sites F1, retrieval recall, time and label so the order is deterministic."""
    def desc(key: str) -> float:
        v = row.get(key)
        return -v if isinstance(v, (int, float)) else float("inf")

    def asc(key: str) -> float:
        v = row.get(key)
        return v if isinstance(v, (int, float)) else float("inf")

    primary = asc(sort_by) if sort_by == "total_s" else desc(sort_by)
    return (row.get("status") != "ok", primary, desc("sites_f1"), desc("retrieval_recall"),
            asc("total_s"), str(row.get("label", "")))


def rank_rows(rows: list[dict[str, Any]], sort_by: str = "sites_f1") -> list[dict[str, Any]]:
    """Rows sorted for the leaderboard with a 1-based ``rank`` (failed entries get none)."""
    if sort_by not in SORT_KEYS:
        raise ValueError(f"sort key must be one of {', '.join(SORT_KEYS)}, got {sort_by!r}")
    ranked = sorted(rows, key=lambda r: _sort_key(r, sort_by))
    n = 0
    out: list[dict[str, Any]] = []
    for row in ranked:
        if row.get("status") == "ok":
            n += 1
            out.append({"rank": n, **row})
        else:
            out.append({"rank": None, **row})
    return out


def _cell(value: Any, kind: str) -> str:
    if value is None or value == "":
        return "-"
    if kind == "ratio" and isinstance(value, (int, float)):
        return f"{value:.3f}"
    if kind == "secs" and isinstance(value, (int, float)):
        return f"{value:.2f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Means of the headline metrics over the successful rows."""
    ok = [r for r in rows if r.get("status") == "ok"]
    return {
        "n_entries": len(rows), "n_ok": len(ok), "n_failed": len(rows) - len(ok),
        **{f"mean_{k}": _mean(ok, k) for k in ("retrieval_recall", "retrieval_precision", "sites_recall",
                                               "sites_precision", "sites_f1", "total_s")},
    }


def render_markdown(board: dict[str, Any]) -> str:
    """The leaderboard as a markdown document: header, table, means and failures."""
    rows: list[dict[str, Any]] = board["leaderboard"]
    agg = board["aggregate"]
    lines = [
        "# Ariadne benchmark leaderboard",
        "",
        f"- matrix: `{board['matrix']}`",
        f"- generated: {board['generated_at']}",
        f"- SIE mode requested: {board['mode']} (planner: offline rules); sorted by `{board['sort_by']}`",
        f"- entries: {agg['n_entries']} ({agg['n_ok']} ok, {agg['n_failed']} failed)",
        "",
        "| " + " | ".join(h for h, _, _ in _COLUMNS) + " |",
        "|" + "|".join("---:" if kind != "text" else "---" for _, _, kind in _COLUMNS) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row.get(key), kind) for _, key, kind in _COLUMNS) + " |")
    lines += ["", "**Means over successful entries:** "
              + ", ".join(f"{k.removeprefix('mean_')} {_cell(v, 'secs' if k == 'mean_total_s' else 'ratio')}"
                          for k, v in agg.items() if k.startswith("mean_")), ""]
    failed = [r for r in rows if r.get("status") != "ok"]
    if failed:
        lines += ["## Failures", ""]
        lines += [f"- **{_cell(r.get('label'), 'text')}**: {_cell(r.get('error'), 'text')}" for r in failed]
        lines.append("")
    gate = board.get("gate") or {}
    if gate.get("violations"):
        lines += ["## Threshold violations", ""]
        lines += [f"- {_cell(v, 'text')}" for v in gate["violations"]]
        lines.append("")
    return "\n".join(lines)
