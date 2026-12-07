"""Ground-truth files and run inputs shared by ``label``, ``errors``, ``query-tune`` and ``sweep``.

Accepted ground-truth documents (``load_truth``):

* ``ariadne label --export`` / ``ariadne fixture`` files: ``{"truth": [[path, line], ...], ...}``;
* ``GroundTruth.to_dict()`` (``ariadne.eval.groundtruth``): ``{"usages": [...], "statement_spans":
  [[path, line, start, end], ...], "import_statements": [[path, line, start, end], ...]}``;
* a bare list of ``[path, line]`` pairs or ``{"path": ..., "line": ...}`` objects.

Whatever the shape, the result is a ``TruthList`` (``ast_ground_truth``'s return type) whose
``spans`` carry any statement spans the file provides, so ``recall_report`` matches exactly as
it does for AST truth.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ariadne.eval.groundtruth import TruthList

EXPORT_GENERATOR = "ariadne label"
EXPORT_VERSION = 1


def _pair(item: Any, where: str) -> tuple[str, int]:
    if isinstance(item, dict) and "path" in item and "line" in item:
        path, line = item["path"], item["line"]
    elif isinstance(item, (list, tuple)) and len(item) >= 2:
        path, line = item[0], item[1]
    else:
        raise ValueError(f"{where}: expected [path, line] or {{path, line}}, got {item!r}")
    if not isinstance(path, str) or not path or isinstance(line, bool) or not isinstance(line, int) or line < 1:
        raise ValueError(f"{where}: bad path/line {item!r}")
    return path.replace("\\", "/"), line


def _spans(rows: Any, where: str) -> dict[tuple[str, int], tuple[int, int]]:
    out: dict[tuple[str, int], tuple[int, int]] = {}
    for row in rows or []:
        if isinstance(row, (list, tuple)) and len(row) == 4:
            key = _pair(row[:2], where)
            if not all(isinstance(v, int) and not isinstance(v, bool) for v in row[2:]):
                raise ValueError(f"{where}: bad statement span {row!r}")
            out[key] = (row[2], row[3])
    return out


def truth_from_doc(doc: Any, where: str = "ground truth") -> TruthList:
    """``TruthList`` from any accepted ground-truth document (see the module docstring)."""
    spans: dict[tuple[str, int], tuple[int, int]] = {}
    if isinstance(doc, dict):
        if isinstance(doc.get("truth"), list):
            rows = doc["truth"]
        elif isinstance(doc.get("usages"), list):
            rows = list(doc["usages"]) + [r[:2] for r in doc.get("import_statements") or [] if isinstance(r, list)]
        else:
            raise ValueError(f"{where}: object needs a 'truth' or 'usages' list")
        spans.update(_spans(doc.get("import_statements"), where))
        spans.update(_spans(doc.get("statement_spans"), where))
    elif isinstance(doc, list):
        rows = doc
    else:
        raise ValueError(f"{where}: expected a JSON object or list, got {type(doc).__name__}")
    pairs = sorted({_pair(r, where) for r in rows})
    return TruthList(pairs, {k: v for k, v in spans.items() if k in set(pairs)})


def read_json(path: Path, what: str) -> Any:
    path = Path(path).expanduser()
    if not path.is_file():
        raise OSError(f"{what} not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{what} {path} is not valid JSON: {e}") from e


def load_truth(path: Path) -> TruthList:
    """Read a ground-truth file in any accepted shape."""
    return truth_from_doc(read_json(path, "ground truth file"), str(path))


def truth_for(repo: Path, spec: Any, truth_path: Path | None) -> tuple[TruthList, str]:
    """(truth, source): the file at ``truth_path`` when given, else AST ground truth of ``repo``."""
    if truth_path is not None:
        return load_truth(truth_path), f"file:{Path(truth_path).name}"
    from ariadne.eval.groundtruth import ast_ground_truth

    return ast_ground_truth(repo, spec), "ast"


def export_doc(pairs: list[tuple[str, int]], spans: dict[tuple[str, int], tuple[int, int]],
               meta: dict[str, Any]) -> dict[str, Any]:
    """Ground-truth document: ``truth`` like ``ariadne fixture`` and the ``GroundTruth.to_dict()`` keys."""
    pairs = sorted(set(pairs))
    full = {p: spans.get(p, (p[1], p[1])) for p in pairs}
    return {
        "generator": EXPORT_GENERATOR,
        "format_version": EXPORT_VERSION,
        **meta,
        "truth": [list(p) for p in pairs],
        "usages": [list(p) for p in pairs],
        "statement_spans": [[p, ln, *full[(p, ln)]] for p, ln in pairs],
        "imports": [],
        "import_statements": [],
        "symbols": {},
        "files_scanned": 0,
        "files_with_usages": len({p for p, _ in pairs}),
        "parse_errors": [],
    }


def run_files(run_dir: Path) -> dict[str, Any]:
    """Summary, plan spec and paths of a run directory (read-only); raises for a non-run."""
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise OSError(f"run directory not found: {run_dir}")
    if not any((run_dir / n).is_file() for n in ("sites.json", "candidates.json", "summary.json")):
        raise ValueError(f"{run_dir} is not an Ariadne run directory (no sites/candidates/summary JSON)")
    summary = read_json(run_dir / "summary.json", "summary") if (run_dir / "summary.json").is_file() else {}
    plan = read_json(run_dir / "plan.json", "plan") if (run_dir / "plan.json").is_file() else {}
    return {"dir": run_dir, "summary": summary if isinstance(summary, dict) else {},
            "spec": (plan.get("spec") if isinstance(plan, dict) else None) or None}


def run_sites(run_dir: Path) -> list[dict[str, Any]]:
    data = read_json(Path(run_dir) / "sites.json", "sites.json")
    if not isinstance(data, list):
        raise ValueError(f"{run_dir}/sites.json must be a JSON list")
    return [s for s in data if isinstance(s, dict) and "path" in s and "line" in s]


def run_candidates(run_dir: Path) -> list[dict[str, Any]]:
    data = read_json(Path(run_dir) / "candidates.json", "candidates.json")
    rows = data.get("candidates") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError(f"{run_dir}/candidates.json has no candidates list")
    return [c for c in rows if isinstance(c, dict) and {"path", "start_line", "end_line"} <= set(c)]


def run_repo_spec(run: dict[str, Any], repo: Path | None, spec_path: Path | None) -> tuple[Path | None, Any]:
    """Repo and MigrationSpec for a run: explicit arguments win over the run's own records."""
    from ariadne.core.types import MigrationSpec
    from ariadne.pipeline import load_spec

    spec = load_spec(spec_path) if spec_path else (MigrationSpec.from_dict(run["spec"]) if run["spec"] else None)
    raw_repo = repo or run["summary"].get("repo")
    path = Path(raw_repo).expanduser().resolve() if raw_repo else None
    return (path if path and path.is_dir() else None), spec


def statement_spans(repo: Path | None, pairs: list[tuple[str, int]]) -> dict[tuple[str, int], tuple[int, int]]:
    """Statement span of each (path, line) by parsing the repo's files; ``(line, line)`` when unknown."""
    from ariadne.eval.recall import _StatementSpans

    if repo is None:
        return {p: (p[1], p[1]) for p in pairs}
    stmt = _StatementSpans(Path(repo))
    return {(p, ln): stmt.widen(p, ln) for p, ln in pairs}
