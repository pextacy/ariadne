"""Benchmark harness: ``ariadne bench --matrix bench.json --out DIR``.

Runs the read-only half of the pipeline (index -> search -> confirm sites -> evaluate
against AST ground truth) for every ``{repo, spec, label}`` entry of a JSON matrix and
writes a leaderboard. Nothing is planned, edited or tested in the target repos.

Matrix file: a JSON list of entries, or an object ``{"entries": [...], "defaults": {...}}``
whose ``defaults`` are merged under each entry. Entry keys:

    repo     target repository directory (required)
    spec     MigrationSpec JSON (required)
    label    leaderboard name (default ``<repo dir name>/<spec id>``; duplicates get ``#2``...)
    set      list of ``dotted.key=VALUE`` config overrides, like the CLI ``--set``
    queries  retrieval queries to use instead of the planner-expanded spec queries

Relative paths are taken from the matrix file's directory, then from the Ariadne root.

Outputs in ``--out``: ``leaderboard.json``, ``leaderboard.md`` and ``entries/NN-<label>.json``
(the full eval: missed sites, false positives, SIE usage). The index cache defaults to
``<out>/.index`` so benchmarking never writes into ``runs/``. A failing entry is recorded
with its error and the run continues. SIE runs offline unless ``--mode`` says otherwise;
query expansion always uses the offline rule planner, so no LLM is ever called.

Exit codes: 0 all entries ok (and thresholds met), 1 an entry failed or a ``--min-*``
threshold was missed, 2 bad input (unreadable matrix, bad options).
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "bench",
    "summary": "benchmark retrieval/site recall+precision and timings over a {repo, spec, label} matrix; writes a leaderboard",
    "commands": ["bench"],
}

DEFAULTS: dict[str, Any] = {
    "sort_by": "sites_f1",       # leaderboard order: sites_f1 | sites_recall | retrieval_recall | total_s
    "repeat": 1,                 # runs per entry; timings are the median over runs
    "max_listed": 25,            # missed / false-positive locations kept per entry file
}
_STAGES = ("index", "search", "extract", "eval")
_ALLOWED_KEYS = {"repo", "spec", "label", "set", "queries"}
_SLUG = re.compile(r"[^A-Za-z0-9._-]+")


def _resolve(raw: Any, base: Path, what: str) -> Path:
    """Path of an entry field: absolute as is; relative to the matrix dir, else the Ariadne root."""
    from ariadne.pipeline import resolve_path

    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{what} must be a non-empty path string, got {raw!r}")
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    local = base / p
    return local if local.exists() else resolve_path(p)


def load_matrix(path: Path) -> list[dict[str, Any]]:
    """Raw entries of a matrix file (defaults merged); raises ValueError for a bad file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ValueError(f"matrix file not found: {path}") from e
    except OSError as e:
        raise ValueError(f"matrix {path} cannot be read: {e}") from e
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"matrix {path} is not valid JSON: {e}") from e
    defaults: dict[str, Any] = {}
    if isinstance(data, dict):
        defaults = data.get("defaults", {})
        defaults = {} if defaults is None else defaults
        data = data.get("entries")
        if not isinstance(defaults, dict):
            raise ValueError(f"matrix {path}: 'defaults' must be an object")
    if not isinstance(data, list) or not data:
        raise ValueError(f"matrix {path} must be a non-empty list of entries (or {{\"entries\": [...]}})")
    return [{**defaults, **e} if isinstance(e, dict) else e for e in data]


def _unique_label(label: str, seen: dict[str, int]) -> str:
    unique, n = label, 1
    while unique in seen:
        n += 1
        unique = f"{label}#{n}"
    seen[unique] = 1
    return unique


def _default_label(entry: Any, index: int) -> str:
    if isinstance(entry, dict) and isinstance(entry.get("label"), str) and entry["label"].strip():
        return entry["label"].strip()
    if isinstance(entry, dict):
        repo = Path(str(entry.get("repo") or "repo")).name or "repo"
        spec = Path(str(entry.get("spec") or "spec")).stem or "spec"
        return f"{repo}/{spec}"
    return f"entry-{index + 1}"


def validate_entry(entry: Any, base: Path) -> dict[str, Any]:
    """Resolved ``{repo, spec, overrides, queries}``; raises ValueError on a malformed entry."""
    if not isinstance(entry, dict):
        raise ValueError(f"entry must be an object, got {type(entry).__name__}")
    unknown = sorted(set(entry) - _ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"unknown entry key(s): {', '.join(unknown)}")
    overrides = entry.get("set") or []
    queries = entry.get("queries")
    if not isinstance(overrides, list) or not all(isinstance(s, str) for s in overrides):
        raise ValueError("'set' must be a list of 'dotted.key=VALUE' strings")
    if queries is not None and (not isinstance(queries, list) or not queries
                                or not all(isinstance(q, str) and q.strip() for q in queries)):
        raise ValueError("'queries' must be a non-empty list of strings")
    repo = _resolve(entry.get("repo"), base, "repo")
    if not repo.is_dir():
        raise ValueError(f"repo {repo} is not a directory")
    return {"repo": repo.resolve(), "spec": _resolve(entry.get("spec"), base, "spec"),
            "overrides": overrides, "queries": queries}


def _metrics(name: str, report: dict[str, Any] | None) -> dict[str, Any]:
    report = report or {}
    return {f"{name}_recall": report.get("recall"), f"{name}_precision": report.get("precision")}


def run_once(resolved: dict[str, Any], cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    """Index, search, confirm and evaluate one entry; returns metrics, timings and the eval."""
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.extract.extractor import confirm_sites
    from ariadne.pipeline import StageTimer, evaluate, index_with_fallback, load_spec, make_planner, retrieve

    spec = load_spec(resolved["spec"])
    repo: Path = resolved["repo"]
    log = EventLog(None)
    timer = StageTimer(log)
    started = time.perf_counter()
    sie = SIE(cfg, log, mode=mode)
    try:
        with timer.stage("index"):
            store, sie = index_with_fallback(repo, cfg, sie, log, mode=mode)
        with timer.stage("search"):
            queries = resolved["queries"] or make_planner(cfg, log, "offline").expand_queries(spec)
            candidates = retrieve(store, sie, spec, queries, cfg, log)
        with timer.stage("extract"):
            sites = confirm_sites(candidates, store, sie, spec, log)
        with timer.stage("eval"):
            result = evaluate(repo, spec, candidates, sites, log)
        usage = sie.usage()
    finally:
        sie.close()
    return {"spec": spec.id, "sie_mode": sie.mode, "n_chunks": store.stats.get("n_chunks"),
            "n_files": store.stats.get("n_files"), "n_queries": len(queries),
            "n_candidates": len(candidates), "n_sites": len(sites),
            "timings": dict(timer.timings), "total_s": round(time.perf_counter() - started, 3),
            "eval": result, "sie_usage": {cap: {"calls": u.get("calls"), "mode": u.get("mode")}
                                          for cap, u in usage.items()}}


def _median_timings(runs: list[dict[str, Any]]) -> tuple[dict[str, float], float]:
    timings = {st: round(statistics.median(r["timings"].get(st, 0.0) for r in runs), 3) for st in _STAGES}
    return timings, round(statistics.median(r["total_s"] for r in runs), 3)


def _trim(report: dict[str, Any], limit: int) -> dict[str, Any]:
    out = dict(report)
    for key in ("missed", "false_positives"):
        if isinstance(out.get(key), list) and len(out[key]) > limit:
            out[f"{key}_truncated"] = len(out[key]) - limit
            out[key] = out[key][:limit]
    return out


def bench_entry(resolved: dict[str, Any], cfg: dict[str, Any], mode: str, *, repeat: int,
                max_listed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """(leaderboard row fields, full detail) for one entry run ``repeat`` times."""
    from ariadne.cli import apply_overrides

    entry_cfg = apply_overrides(copy.deepcopy(cfg), resolved["overrides"])
    runs = [run_once(resolved, entry_cfg, mode) for _ in range(repeat)]
    last = runs[-1]
    ev = last["eval"]
    timings, total = _median_timings(runs)
    row = {
        "spec": last["spec"], "sie_mode": last["sie_mode"], "n_chunks": last["n_chunks"],
        "n_queries": last["n_queries"], "n_candidates": last["n_candidates"], "n_sites": last["n_sites"],
        "n_truth": ev["ground_truth"]["n_sites"],
        **_metrics("retrieval", ev.get("retrieval")), **_metrics("semantic", ev.get("retrieval_semantic")),
        **_metrics("lexical", ev.get("retrieval_lexical")), **_metrics("sites", ev.get("sites")),
        **_metrics("sites_vs_grep", ev.get("sites_vs_grep")),
        "timings": timings, "total_s": total,
    }
    detail = {**{k: v for k, v in last.items() if k not in ("eval", "timings", "total_s")},
              "timings": timings, "total_s": total, "total_s_runs": [r["total_s"] for r in runs],
              "eval": {k: _trim(v, max_listed) if isinstance(v, dict) else v for k, v in ev.items()}}
    return row, detail


def _error_text(e: BaseException) -> str:
    from ariadne.guard.policy import redact

    return redact(f"{type(e).__name__}: {e}")[:500]


def _gate(rows: list[dict[str, Any]], thresholds: dict[str, float | None]) -> dict[str, Any]:
    violations = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        for key, floor in thresholds.items():
            value = row.get(key)
            if floor is not None and (value is None or value < floor):
                violations.append(f"{row['label']}: {key} {value} < {floor}")
    return {"thresholds": {k: v for k, v in thresholds.items() if v is not None}, "violations": violations}


def run_matrix(matrix: Path, cfg: dict[str, Any], out: Path, *, mode: str = "offline", repeat: int = 1,
               sort_by: str = "sites_f1", only: list[str] | None = None, max_listed: int = 25,
               thresholds: dict[str, float | None] | None = None) -> dict[str, Any]:
    """Benchmark every matrix entry, write the leaderboard files into ``out`` and return it."""
    from ariadne.features._bench_render import aggregate, f1, rank_rows, render_markdown
    from ariadne.guard.policy import redact

    if repeat < 1:
        raise ValueError(f"--repeat must be >= 1, got {repeat}")
    matrix = Path(matrix).expanduser().resolve()
    raw = load_matrix(matrix)
    seen: dict[str, int] = {}
    labelled = [(_unique_label(_default_label(e, i), seen), e) for i, e in enumerate(raw)]
    if only:
        labelled = [(lab, e) for lab, e in labelled if lab in set(only)]
        if not labelled:
            raise ValueError(f"--only matched no entry label (have: {', '.join(seen)})")
    out = Path(out).expanduser().resolve()
    (out / "entries").mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("index", {}).setdefault("cache_dir", str(out / ".index"))

    rows: list[dict[str, Any]] = []
    for i, (label, entry) in enumerate(labelled, 1):
        row: dict[str, Any] = {"label": redact(label), "repo": None, "spec": None}
        detail: dict[str, Any] = {}
        try:
            resolved = validate_entry(entry, matrix.parent)
            row.update(repo=str(resolved["repo"]), spec=Path(resolved["spec"]).stem)
            fields, detail = bench_entry(resolved, cfg, mode, repeat=repeat, max_listed=max_listed)
            row.update(fields, status="ok", sites_f1=f1(fields["sites_recall"], fields["sites_precision"]))
        except Exception as e:  # one broken entry must not stop the benchmark
            row.update(status="error", error=_error_text(e))
        slug = _SLUG.sub("-", row["label"]).strip("-")[:60] or "entry"
        entry_file = out / "entries" / f"{i:02d}-{slug}.json"
        entry_file.write_text(json.dumps({**row, **detail}, indent=2, default=str) + "\n")
        rows.append({**row, "detail": str(entry_file)})

    board: dict[str, Any] = {
        "matrix": str(matrix), "out": str(out), "mode": mode, "repeat": repeat, "sort_by": sort_by,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "leaderboard": rank_rows(rows, sort_by), "aggregate": aggregate(rows),
        "gate": _gate(rows, thresholds or {}),
    }
    board["artifacts"] = {"json": str(out / "leaderboard.json"), "markdown": str(out / "leaderboard.md"),
                          "entries": str(out / "entries")}
    (out / "leaderboard.json").write_text(json.dumps(board, indent=2, default=str) + "\n")
    (out / "leaderboard.md").write_text(render_markdown(board))
    return board


def cmd_bench(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    opts = feature_config(cfg, "bench", DEFAULTS)
    mode = "offline" if args.offline else (args.mode or "offline")
    thresholds = {"sites_recall": args.min_sites_recall, "retrieval_recall": args.min_retrieval_recall}
    for name, value in thresholds.items():
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(f"--min-{name.replace('_', '-')} must be within 0..1, got {value}")
    if args.index_dir:
        cfg.setdefault("index", {})["cache_dir"] = str(args.index_dir.expanduser().resolve())
    board = run_matrix(args.matrix, cfg, args.out, mode=mode, repeat=int(args.repeat if args.repeat is not None else opts["repeat"]),
                       sort_by=args.sort_by or opts["sort_by"], only=args.only,
                       max_listed=int(opts["max_listed"]), thresholds=thresholds)
    _emit({k: v for k, v in board.items() if k != "leaderboard"}
          | {"leaderboard": [{k: r.get(k) for k in ("rank", "label", "status", "n_candidates", "n_sites",
                                                     "retrieval_recall", "retrieval_precision", "sites_recall",
                                                     "sites_precision", "sites_f1", "total_s", "error")}
                             for r in board["leaderboard"]]})
    failed = board["aggregate"]["n_failed"] or board["gate"]["violations"]
    return 1 if failed else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common
    from ariadne.features._bench_render import SORT_KEYS

    p = sub.add_parser("bench", help="benchmark index+search+confirm+eval over a {repo, spec, label} matrix "
                                     "and write a leaderboard (JSON + markdown)")
    _common(p, repo=False, spec=False)
    p.add_argument("--matrix", type=Path, required=True, help="JSON list of {repo, spec, label[, set, queries]}")
    p.add_argument("--out", type=Path, required=True, help="output dir for leaderboard.json/.md and entries/")
    p.add_argument("--repeat", type=int, default=None, help="runs per entry; timings are medians (default 1)")
    p.add_argument("--sort-by", choices=SORT_KEYS, default=None, help="leaderboard order (default sites_f1)")
    p.add_argument("--only", action="append", metavar="LABEL", help="run only this entry label (repeatable)")
    p.add_argument("--index-dir", type=Path, default=None, help="vector store cache root (default <out>/.index)")
    p.add_argument("--min-sites-recall", type=float, default=None, help="exit 1 if any entry's sites recall is lower")
    p.add_argument("--min-retrieval-recall", type=float, default=None,
                   help="exit 1 if any entry's retrieval recall is lower")
    p.set_defaults(func=cmd_bench)
