"""Per-symbol usage statistics of a spec's ``source_api`` (AST), to size and prune a migration.

Usage::

    python -m ariadne usage --repo path/to/clone --spec specs/requests-to-httpx.json
    python -m ariadne usage --run runs/<run>                          # repo + spec from the run
    python -m ariadne usage --repo R --spec S --format md
    python -m ariadne usage --repo R --spec S --format csv --csv-rows files > usage.csv

Every Python file is parsed and each reference to a ``source_api`` entry is classified as
``call``, ``attribute``, ``import``, ``isinstance`` (isinstance/issubclass), ``except``,
``annotation`` or ``subclass`` (see ``_api_usage_scan``). The report gives, per symbol, the
counts per kind, the files and top-level packages using it (the first path segment; files at
the repo root are ``<root>``), plus per-package totals, the files that use the most distinct
symbols, and the symbols that are **never used** (no reference at all: candidates to drop from
the spec) or **import-only** (imported but never used otherwise).

Formats: ``json`` (default), ``md``, or ``csv`` with one row per symbol (``--csv-rows symbols``)
or one row per symbol and file (``--csv-rows files``). ``--out`` writes a copy (the only write).
Paths pass through ``guard.policy.redact``. Exit codes: 0 ok, 2 bad input.

Config (``features.usage``, all optional): ``exclude_dirs`` ([]), ``top_files`` (15).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "usage",
    "summary": "per source_api symbol usage stats via AST (calls, attributes, imports, isinstance/except, "
               "annotations, subclasses) per file and package, top files, never-used symbols; json|md|csv",
    "commands": ["usage"],
}

DEFAULTS: dict[str, Any] = {"exclude_dirs": [], "top_files": 15}

ROOT_PACKAGE = "<root>"


def package_of(rel: str) -> str:
    return rel.split("/", 1)[0] if "/" in rel else ROOT_PACKAGE


def scan(repo: Path, entries: list[str], exclude_dirs: list[str]) -> tuple[list[Any], int, list[dict[str, str]]]:
    """(uses, files scanned, parse errors) over every ``.py`` file of ``repo``."""
    from ariadne.eval.groundtruth import DEFAULT_EXCLUDE_DIRS, _iter_py_files, _read_source
    from ariadne.features._api_usage_scan import scan_usage

    uses: list[Any] = []
    errors: list[dict[str, str]] = []
    n = 0
    for path in _iter_py_files(repo, set(DEFAULT_EXCLUDE_DIRS) | set(exclude_dirs)):
        rel = path.relative_to(repo).as_posix()
        n += 1
        try:
            uses.extend(scan_usage(_read_source(path), rel, entries))
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
    return uses, n, errors


def _kinds(counter: Counter[str]) -> dict[str, int]:
    from ariadne.features._api_usage_scan import KINDS

    return {k: counter.get(k, 0) for k in KINDS}


def summarize(entries: list[str], uses: list[Any], top_files: int) -> dict[str, Any]:
    """Symbol, file and package statistics from the raw uses."""
    per_symbol: dict[str, Counter[str]] = {e: Counter() for e in entries}
    sym_files: dict[str, Counter[str]] = defaultdict(Counter)
    sym_file_kinds: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    file_symbols: dict[str, set[str]] = defaultdict(set)
    file_total: Counter[str] = Counter()
    pkg: dict[str, Counter[str]] = defaultdict(Counter)
    pkg_symbols: dict[str, set[str]] = defaultdict(set)
    for u in uses:
        per_symbol[u.symbol][u.kind] += 1
        sym_files[u.symbol][u.path] += 1
        sym_file_kinds[(u.symbol, u.path)][u.kind] += 1
        file_symbols[u.path].add(u.symbol)
        file_total[u.path] += 1
        pkg[package_of(u.path)][u.kind] += 1
        pkg_symbols[package_of(u.path)].add(u.symbol)
    symbols = []
    for e in entries:
        c = per_symbol[e]
        files = sym_files[e]
        packages: Counter[str] = Counter()
        for path, n in files.items():
            packages[package_of(path)] += n
        symbols.append({
            "symbol": e, "total": sum(c.values()), "by_kind": _kinds(c), "n_files": len(files),
            "packages": dict(sorted(packages.items())), "files": dict(files.most_common()),
        })
    symbols.sort(key=lambda s: (-s["total"], s["symbol"]))
    ranked_files = sorted(file_symbols, key=lambda p: (-len(file_symbols[p]), -file_total[p], p))
    return {
        "symbols": symbols,
        "packages": {p: {"total": sum(c.values()), "by_kind": _kinds(c), "n_symbols": len(pkg_symbols[p])}
                     for p, c in sorted(pkg.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))},
        "top_files": [{"path": p, "n_symbols": len(file_symbols[p]), "total": file_total[p],
                       "symbols": sorted(file_symbols[p])} for p in ranked_files[:top_files]],
        "never_used": [s["symbol"] for s in symbols if s["total"] == 0],
        "import_only": [s["symbol"] for s in symbols if s["total"] and s["total"] == s["by_kind"]["import"]],
        "file_rows": [{"symbol": sym, "path": path, "package": package_of(path), **_kinds(c), "total": sum(c.values())}
                      for (sym, path), c in sorted(sym_file_kinds.items())],
    }


def build_report(repo: Path, spec: Any, opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    entries = sorted({str(e).strip() for e in spec.source_api if str(e).strip()})
    if not entries:
        raise ValueError(f"spec {spec.id!r} has an empty source_api")
    uses, n_files, errors = scan(repo, entries, list(opts["exclude_dirs"]))
    stats = summarize(entries, uses, int(opts["top_files"]))
    for s in stats["symbols"]:
        s["files"] = {redact(p): n for p, n in s["files"].items()}
    for f in stats["top_files"]:
        f["path"] = redact(f["path"])
    for r in stats["file_rows"]:
        r["path"] = redact(r["path"])
    totals = Counter(u.kind for u in uses)
    return {
        "spec": spec.id, "repo": str(repo), "n_symbols": len(entries), "files_scanned": n_files,
        "files_with_usage": len({u.path for u in uses}), "total_uses": len(uses), "by_kind": _kinds(totals),
        "n_used_symbols": len(entries) - len(stats["never_used"]), "parse_errors": errors, **stats,
    }


def to_markdown(report: dict[str, Any]) -> str:
    from ariadne.features._api_usage_scan import KINDS

    out = [f"# source_api usage: {report['spec']}", "",
           f"- {report['total_uses']} uses of {report['n_used_symbols']}/{report['n_symbols']} symbols "
           f"in {report['files_with_usage']} of {report['files_scanned']} files", "",
           "| symbol | total | " + " | ".join(KINDS) + " | files |", "|---" * (len(KINDS) + 3) + "|"]
    for s in report["symbols"]:
        out.append(f"| `{s['symbol']}` | {s['total']} | " + " | ".join(str(s["by_kind"][k]) for k in KINDS)
                   + f" | {s['n_files']} |")
    out += ["", "## Packages", "", "| package | total | symbols |", "|---|---|---|"]
    out += [f"| `{p}` | {v['total']} | {v['n_symbols']} |" for p, v in report["packages"].items()] or ["| - | 0 | 0 |"]
    out += ["", "## Files using the most distinct symbols", ""]
    out += [f"- `{f['path']}`: {f['n_symbols']} symbols, {f['total']} uses" for f in report["top_files"]] or ["_none_"]
    out += ["", "## Never used (candidates to drop from the spec)", ""]
    out += [f"- `{s}`" for s in report["never_used"]] or ["_none_"]
    if report["import_only"]:
        out += ["", "## Imported but never used otherwise", ""] + [f"- `{s}`" for s in report["import_only"]]
    return "\n".join(out)


def to_csv(report: dict[str, Any], rows: str) -> str:
    from ariadne.features._api_usage_scan import KINDS

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if rows == "files":
        w.writerow(["symbol", "path", "package", "total", *KINDS])
        for r in report["file_rows"]:
            w.writerow([r["symbol"], r["path"], r["package"], r["total"], *(r[k] for k in KINDS)])
    else:
        w.writerow(["symbol", "total", *KINDS, "n_files", "packages"])
        for s in report["symbols"]:
            w.writerow([s["symbol"], s["total"], *(s["by_kind"][k] for k in KINDS), s["n_files"],
                        ";".join(s["packages"])])
    return buf.getvalue()


def cmd_usage(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features.residue_scan import resolve_repo, resolve_spec

    opts = feature_config(_config(args), "usage", DEFAULTS)
    if args.top is not None:
        opts["top_files"] = args.top
    if int(opts["top_files"]) < 0:
        raise ValueError("--top must be >= 0")
    if args.exclude_dir:
        opts["exclude_dirs"] = [*opts["exclude_dirs"], *args.exclude_dir]
    run_dir = args.run.expanduser().resolve() if args.run else None
    if run_dir is not None and not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    report = build_report(resolve_repo(args.repo, run_dir), resolve_spec(args.spec, run_dir), opts)
    if args.format == "csv":
        text = to_csv(report, args.csv_rows)
    elif args.format == "md":
        text = to_markdown(report) + "\n"
    else:
        text = json.dumps(report, indent=2, default=str) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    if args.format == "json":
        _emit(report)
    else:
        print(text, end="")
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("usage", help="per source_api symbol usage stats (AST): kinds, files, packages, never-used")
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="repo to scan (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the spec in --run/plan.json)")
    p.add_argument("--run", type=Path, default=None, help="run dir to take the repo and spec from")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--top", type=int, default=None, help="files listed under top_files (default 15)")
    p.add_argument("--format", choices=("json", "md", "csv"), default="json", help="output format (default json)")
    p.add_argument("--csv-rows", choices=("symbols", "files"), default="symbols",
                   help="CSV granularity: one row per symbol (default) or per symbol and file")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.set_defaults(func=cmd_usage)
