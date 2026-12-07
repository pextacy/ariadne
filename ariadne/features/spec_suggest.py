"""Suggest which specs apply to a repository, ranked by how much of each spec's source API it uses.

Usage::

    ariadne spec-suggest --repo workspace/targets/simple-salesforce          # JSON, specs/ ranked
    ariadne spec-suggest --repo R --format md                                # markdown table + reasons
    ariadne spec-suggest --repo R --specs-dir other/specs --top 3 --exclude-dir docs
    ariadne spec-suggest --repo R --min-sites 5                              # only specs with >= 5 sites

Every Python file of ``--repo`` is parsed once (AST, never imported or executed) and every
reference to any spec's ``source_api`` symbol is found with the scanner behind ``ariadne usage``
(imports, aliases and ``from x import y`` resolved per file). The dependency manifests
(requirements*.txt, pyproject.toml, setup.cfg, setup.py, Pipfile, tox.ini) are read as text to
see which source libraries the repo *declares*. Per spec in ``--specs-dir`` (default ``specs/``):

* **symbols**        distinct source_api symbols used, out of the spec's total, with their use counts;
* **files**          files with at least one use;
* **sites**          estimated call sites: distinct ``(file, line)`` uses (what a run would confirm);
* **rewritable**     the sites whose symbol a spec rule rewrites mechanically (the rest need review);
* **declared**       manifest lines naming a source library (stdlib modules are marked ``stdlib``);
* **score**          ``sites + 2*files + 3*symbols`` (+2 when declared); specs that use nothing rank
                     last, and a spec whose library is declared but never imported says so;
* **why**            one sentence per reason, e.g. ``uses requests.Session in 4 files``.

A spec applies when it has at least ``--min-sites`` sites (default 1). Spec files that do not load
are listed under ``spec_errors``; files that do not parse under ``parse_errors``. Paths and spec
text are redacted. Read-only. Exit 0 (also when nothing applies), 2 bad input.

Config (``features.spec-suggest``, optional): ``specs_dir`` ("specs"), ``exclude_dirs`` ([]),
``top`` (0 = all), ``min_sites`` (1), ``max_examples`` (3).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ariadne.features._shared import md_cell_pipe as _cell, redact_str as _red

FEATURE = {
    "name": "spec-suggest",
    "summary": "rank which specs apply to a repo: source_api symbols used (AST), files, estimated sites, "
               "rewritable share, declared dependencies, with reasons; json|md",
    "commands": ["spec-suggest"],
}

DEFAULTS: dict[str, Any] = {"specs_dir": "specs", "exclude_dirs": [], "top": 0, "min_sites": 1, "max_examples": 3}
FORMATS = ("json", "md")


def load_specs(directory: Path) -> tuple[list[Any], list[dict[str, str]]]:
    """(MigrationSpecs, load errors) for every ``*.json`` in ``directory``."""
    from ariadne.features._spec_stats_cover import load_spec_file

    if not directory.is_dir():
        raise ValueError(f"specs directory not found: {directory}")
    specs, errors = [], []
    for p in sorted(directory.glob("*.json")):
        if p.name.startswith("."):
            continue
        try:
            specs.append(load_spec_file(p)[0])
        except (ValueError, OSError, UnicodeDecodeError, TypeError) as e:
            errors.append({"file": p.name, "error": _red(e)})
    if not specs and not errors:
        raise ValueError(f"no *.json specs in {directory}")
    return specs, errors


def scan_repo(repo: Path, entries: list[str], exclude_dirs: list[str]) -> tuple[list[Any], int, list[dict[str, str]]]:
    """(uses of any entry, files scanned, parse errors) over every ``.py`` file of ``repo``."""
    from ariadne.features.api_usage import scan

    if not entries:
        return [], 0, []
    return scan(repo, entries, exclude_dirs)


def _belongs(entry: str, spec_entries: set[str]) -> bool:
    """A use matched as ``entry`` counts for a spec listing ``entry`` or a parent of it."""
    return entry in spec_entries or any(entry.startswith(e + ".") for e in spec_entries)


def source_modules(spec: Any) -> list[str]:
    return list(dict.fromkeys(s.split(".")[0] for s in spec.source_api if s and s.split(".")[0].isidentifier()))


def declared_hits(spec: Any, reqs: list[Any]) -> list[dict[str, Any]]:
    from ariadne.features._spec_suggest_manifests import dist_for_module

    out: list[dict[str, Any]] = []
    for mod in source_modules(spec):
        if mod in sys.stdlib_module_names:
            out.append({"module": mod, "stdlib": True})
            continue
        dist = dist_for_module(mod)
        for r in reqs:
            if r.name == dist:
                out.append({"module": mod, "stdlib": False, "file": _red(r.file), "line": r.line,
                            "requirement": _red(r.text)})
    return out


def rank_spec(spec: Any, uses: list[Any], reqs: list[Any], *, max_examples: int = 3) -> dict[str, Any]:
    from ariadne.features._spec_stats_cover import symbol_rules

    entries = set(spec.source_api)
    mine = [u for u in uses if _belongs(u.symbol, entries)]
    covered = symbol_rules(spec)

    def spec_symbol(entry: str) -> str:
        return entry if entry in entries else max((e for e in entries if entry.startswith(e + ".")), key=len)

    per_sym: dict[str, list[Any]] = defaultdict(list)
    for u in mine:
        per_sym[spec_symbol(u.symbol)].append(u)
    sites = {(u.path, u.line) for u in mine}
    rewritable = {(u.path, u.line) for u in mine if covered.get(spec_symbol(u.symbol))}
    files = Counter(u.path for u in mine)
    declared = declared_hits(spec, reqs)
    third_party_declared = [d for d in declared if not d["stdlib"]]
    symbols = []
    for sym in spec.source_api:
        if sym in per_sym and sym not in {s["symbol"] for s in symbols}:
            us = per_sym[sym]
            symbols.append({
                "symbol": sym, "uses": len(us), "files": len({u.path for u in us}),
                "kinds": dict(Counter(u.kind for u in us).most_common()), "rewrite_rule": bool(covered.get(sym)),
                "examples": [f"{_red(u.path)}:{u.line}" for u in sorted(us, key=lambda u: (u.path, u.line))[:max_examples]],
            })
    symbols.sort(key=lambda s: (-s["uses"], s["symbol"]))
    score = len(sites) + 2 * len(files) + 3 * len(symbols) + (2 if third_party_declared else 0)
    why: list[str] = []
    for s in symbols[:max_examples]:
        why.append(f"uses {s['symbol']} {s['uses']}x in {s['files']} file{'s' if s['files'] != 1 else ''}"
                   + ("" if s["rewrite_rule"] else " (no rewrite rule: manual)"))
    if len(symbols) > max_examples:
        why.append(f"and {len(symbols) - max_examples} more symbol(s)")
    for d in third_party_declared[:max_examples]:
        why.append(f"declares {d['requirement']} in {d['file']}" + (f":{d['line']}" if d.get("line") else ""))
    if not symbols:
        why.append("declared but never imported or used" if third_party_declared
                   else "no source_api symbol is used")
    return {
        "id": spec.id, "title": _red(spec.title), "score": score if symbols else 0,
        "symbols_used": len(symbols), "symbols_total": len(set(spec.source_api)),
        "files": len(files), "sites": len(sites), "rewritable_sites": len(rewritable),
        "rewritable_pct": round(100.0 * len(rewritable) / len(sites), 1) if sites else 0.0,
        "declared": declared, "symbols": symbols,
        "top_files": [{"path": _red(p), "uses": n} for p, n in files.most_common(max_examples)],
        "why": [_red(w) for w in why],
    }


def suggest(repo: Path, specs: list[Any], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._spec_suggest_manifests import declared

    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    entries = sorted({s.strip() for spec in specs for s in spec.source_api if s and s.strip()})
    uses, n_files, parse_errors = scan_repo(repo, entries, list(opts.get("exclude_dirs") or []))
    reqs, manifest_errors = declared(repo)
    rows = [rank_spec(s, uses, reqs, max_examples=int(opts.get("max_examples", 3))) for s in specs]
    rows.sort(key=lambda r: (-r["score"], -r["sites"], r["id"]))
    min_sites = int(opts.get("min_sites", 1))
    for r in rows:
        r["applies"] = r["sites"] >= min_sites
    top = int(opts.get("top") or 0)
    applying = [r for r in rows if r["applies"]]
    return {
        "repo": _red(repo), "files_scanned": n_files, "specs_considered": len(specs),
        "manifests": sorted({_red(r.file) for r in reqs}),
        "applicable": [r["id"] for r in applying],
        "suggestions": (applying[:top] if top else applying),
        "not_applicable": [{"id": r["id"], "why": r["why"]} for r in rows if not r["applies"]],
        "parse_errors": [{**e, "path": _red(e["path"])} for e in parse_errors],
        "manifest_errors": manifest_errors,
    }


def render_md(rep: dict[str, Any]) -> str:
    out = ["## Spec suggestions", "", f"Repo `{_cell(rep['repo'])}`: {rep['files_scanned']} Python files scanned, "
           f"{rep['specs_considered']} specs considered, {len(rep['applicable'])} apply.", ""]
    if rep["suggestions"]:
        out += ["| # | Spec | Score | Symbols | Files | Sites | Rewritable | Declared |",
                "|--:|---|--:|--:|--:|--:|--:|---|"]
        for i, r in enumerate(rep["suggestions"], start=1):
            decl = ", ".join(sorted({d["module"] + (" (stdlib)" if d["stdlib"] else "") for d in r["declared"]})) or "-"
            out.append(f"| {i} | `{_cell(r['id'])}` | {r['score']} | {r['symbols_used']}/{r['symbols_total']} | "
                       f"{r['files']} | {r['sites']} | {r['rewritable_sites']} ({r['rewritable_pct']}%) | {_cell(decl)} |")
        for r in rep["suggestions"]:
            out += ["", f"### {_cell(r['id'])}: {_cell(r['title'])}", ""] + [f"- {_cell(w)}" for w in r["why"]]
            if r["top_files"]:
                out.append("- top files: " + ", ".join(f"`{_cell(f['path'])}` ({f['uses']})" for f in r["top_files"]))
    else:
        out.append("No spec applies to this repository.")
    if rep["not_applicable"]:
        out += ["", "### Not applicable", ""]
        out += [f"- `{_cell(r['id'])}`: {_cell('; '.join(r['why']))}" for r in rep["not_applicable"]]
    if rep["parse_errors"]:
        out += ["", f"{len(rep['parse_errors'])} file(s) did not parse and were skipped."]
    return "\n".join(out) + "\n"


def cmd_spec_suggest(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.pipeline import resolve_path

    opts = feature_config(_config(args), "spec-suggest", DEFAULTS)
    if args.exclude_dir:
        opts["exclude_dirs"] = list(opts.get("exclude_dirs") or []) + list(args.exclude_dir)
    for key in ("top", "min_sites"):
        if getattr(args, key) is not None:
            opts[key] = getattr(args, key)
    if int(opts["top"]) < 0 or int(opts["min_sites"]) < 1:
        raise ValueError("--top must be >= 0 and --min-sites >= 1")
    specs_dir = args.specs_dir.expanduser() if args.specs_dir else resolve_path(opts["specs_dir"])
    specs, spec_errors = load_specs(specs_dir)
    rep = suggest(args.repo, specs, opts)
    rep["spec_errors"] = spec_errors
    rendered = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2) + "\n"
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir() or (out.suffix == ".json" and out.parent == specs_dir.resolve()):
            raise ValueError(f"--out must be a report file outside the specs directory, not {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        _emit({"out": _red(out), "format": args.format, "applicable": rep["applicable"]})
    else:
        print(rendered, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-suggest", help="rank which specs apply to a repo (AST symbol use + manifests)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True, help="repository to scan (read-only)")
    p.add_argument("--specs-dir", type=Path, default=None, help="spec directory (default: config, specs/)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--top", type=int, default=None, help="show only the N best suggestions (0 = all)")
    p.add_argument("--min-sites", type=int, default=None, help="sites a spec needs to apply (default 1)")
    p.add_argument("--exclude-dir", action="append", default=None, help="directory name to skip (repeatable)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_spec_suggest)
