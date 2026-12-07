"""Spec catalog: browse, inspect, validate and search the MigrationSpec files in ``specs/``.

Every ``*.json`` file in the spec directory (default ``specs/`` under the project root,
``features.specs.dir`` in the config, or ``--dir``) is one catalog entry. Files are read
fresh on every call, so specs added by anyone at any time show up immediately; a file
that does not load is listed with its error instead of breaking the catalog.

Usage::

    ariadne specs list                         # JSON: id, title, symbols, rules, file
    ariadne specs list --format table          # aligned text table
    ariadne specs show requests-to-httpx       # full spec + stats (id, file stem or path)
    ariadne specs show requests-to-httpx --format markdown
    ariadne specs validate                     # every spec; exit 1 if any has errors
    ariadne specs validate requests-to-httpx --strict   # warnings count as errors
    ariadne specs search httpx timeout         # all terms must match (case-insensitive)
    ariadne specs search 'Session|Client' --regex --limit 5
    ariadne specs list --dir /path/to/other/specs

``validate`` loads each file with ``pipeline.load_spec`` (exactly what a run does) and adds
catalog-level checks: duplicate ids across files, rule regexes that do not compile
(``match`` / ``file_match``), source/target length mismatch, and a warning when the id
differs from the file name. For deeper per-file checks use ``ariadne spec-lint``.

Text taken from spec files (descriptions, notes, search snippets) passes through
``guard.policy.redact`` before it is printed.

Exit codes: 0 ok, 1 ``validate`` found problems (or ``show``/``search`` found nothing),
2 bad input (missing directory, unknown id, bad regex).

Config (``features.specs``, all optional): ``dir`` (``"specs"``), ``format``
(``"json"``), ``search_limit`` (0 = unlimited), ``snippet_chars`` (160).
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import project_relpath as _rel

FEATURE = {
    "name": "specs",
    "summary": "spec catalog for specs/: list, show, validate (load_spec), search",
    "commands": ["specs"],
}

DEFAULTS: dict[str, Any] = {"dir": "specs", "format": "json", "search_limit": 0, "snippet_chars": 160}

# Fields searched, with the weight a hit in each contributes to the score.
SEARCH_FIELDS: dict[str, int] = {
    "id": 5, "title": 4, "source_api": 3, "target_api": 3, "queries": 2, "rules": 1, "description": 1,
}
MAX_HITS_SHOWN = 10
_TABLE_COLUMNS: tuple[str, ...] = ("id", "title", "n_symbols", "n_rules", "file", "status")


@dataclass
class Entry:
    """One spec file in the catalog; ``spec`` is the raw dict when it loaded cleanly."""

    path: Path
    spec: dict[str, Any] | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def id(self) -> str | None:
        return (self.spec or {}).get("id")

    @property
    def ok(self) -> bool:
        return self.error is None and not self.errors


def spec_dir(cfg: dict[str, Any] | None, override: Path | None) -> Path:
    """The catalog directory: ``--dir`` if given, else config ``features.specs.dir``."""
    from ariadne.features import feature_config
    from ariadne.pipeline import resolve_path

    d = Path(override).expanduser() if override else resolve_path(feature_config(cfg, "specs", DEFAULTS)["dir"])
    if not d.is_dir():
        raise ValueError(f"spec directory not found: {d}")
    return d


def spec_files(directory: Path) -> list[Path]:
    """Every ``*.json`` file directly in ``directory`` (hidden files skipped), sorted by name."""
    return sorted(p for p in directory.glob("*.json") if p.is_file() and not p.name.startswith("."))


def load_entry(path: Path) -> Entry:
    """Load one file with ``pipeline.load_spec``; a failure becomes ``Entry.error``."""
    from ariadne.guard.policy import redact
    from ariadne.pipeline import load_spec

    try:
        spec = load_spec(path)
    except (OSError, UnicodeDecodeError, TypeError, ValueError, RuntimeError) as e:
        return Entry(path=path, error=redact(str(e)))
    return Entry(path=path, spec=spec.to_dict())


def load_catalog(directory: Path) -> list[Entry]:
    return [load_entry(p) for p in spec_files(directory)]


def find_entry(entries: list[Entry], key: str) -> Entry:
    """Resolve ``key`` as a spec id, then a file stem, then a file name/path."""
    for match in (lambda e: e.id == key, lambda e: e.path.stem == key,
                  lambda e: e.path.name == key or str(e.path) == key or _rel(e.path) == key):
        hits = [e for e in entries if match(e)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"spec {key!r} is ambiguous: {', '.join(_rel(e.path) for e in hits)}")
    known = sorted({e.id or e.path.stem for e in entries})
    raise ValueError(f"no spec {key!r}; known: {', '.join(known) or '(none)'}")


def _rule_scopes(rules: list[Any]) -> dict[str, int]:
    return dict(Counter(str(r.get("scope", "line")) if isinstance(r, dict) else "invalid" for r in rules))


def summarize(entry: Entry) -> dict[str, Any]:
    """One catalog row: id, title, counts and file (or the load error)."""
    from ariadne.guard.policy import redact

    row: dict[str, Any] = {"id": entry.id, "title": None, "n_symbols": 0, "n_targets": 0, "n_rules": 0,
                           "n_queries": 0, "file": _rel(entry.path), "status": "ok" if entry.ok else "error"}
    if entry.spec is None:
        row["error"] = entry.error
        return row
    s = entry.spec
    row.update(title=redact(str(s.get("title", ""))), n_symbols=len(s.get("source_api") or []),
               n_targets=len(s.get("target_api") or []), n_rules=len(s.get("rules") or []),
               n_queries=len(s.get("queries") or []))
    return row


def detail(entry: Entry) -> dict[str, Any]:
    """Everything ``show`` prints: the (redacted) spec plus derived stats."""
    from ariadne.guard.policy import redact

    if entry.spec is None:
        raise ValueError(f"spec {_rel(entry.path)} does not load: {entry.error}")
    s = entry.spec
    src, tgt = list(s.get("source_api") or []), list(s.get("target_api") or [])
    spec = {**s, "title": redact(str(s.get("title", ""))), "description": redact(str(s.get("description", "")))}
    spec["rules"] = [{**r, "note": redact(str(r["note"]))} if isinstance(r, dict) and "note" in r else r
                     for r in s.get("rules") or []]
    return {
        "file": _rel(entry.path),
        "spec": spec,
        "stats": {
            "n_symbols": len(src), "n_targets": len(tgt), "n_rules": len(s.get("rules") or []),
            "n_queries": len(s.get("queries") or []), "rule_scopes": _rule_scopes(s.get("rules") or []),
            "source_modules": sorted({x.split(".")[0] for x in src if isinstance(x, str) and x}),
            "target_modules": sorted({x.split(".")[0] for x in tgt if isinstance(x, str) and x}),
        },
        "mapping": [{"source": a, "target": b} for a, b in zip(src, tgt)] if len(src) == len(tgt) else [],
    }


def render_table(rows: list[dict[str, Any]]) -> str:
    """Aligned text table of catalog rows."""
    cells = [[str(r.get(c) if r.get(c) is not None else "-") for c in _TABLE_COLUMNS] for r in rows]
    widths = [max([len(c)] + [len(row[i]) for row in cells]) for i, c in enumerate(_TABLE_COLUMNS)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(_TABLE_COLUMNS, widths))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in cells]
    return "\n".join(line.rstrip() for line in lines)


def render_markdown(d: dict[str, Any]) -> str:
    """Human-readable markdown page for one spec."""
    s, st = d["spec"], d["stats"]
    out = [f"# {s.get('title', '')}", "", f"- **id:** `{s.get('id')}`", f"- **file:** `{d['file']}`",
           f"- **symbols:** {st['n_symbols']} | **rules:** {st['n_rules']} | **queries:** {st['n_queries']}",
           "", "## Description", "", s.get("description", ""), ""]
    if d["mapping"]:
        out += ["## API mapping", "", "| source | target |", "|---|---|"]
        out += [f"| `{m['source']}` | `{m['target']}` |" for m in d["mapping"]]
        out.append("")
    if s.get("rules"):
        out += ["## Rules", ""]
        out += [f"- `{r.get('scope', 'line')}`: {r.get('note') or r.get('match') or r.get('file_match', '')}"
                if isinstance(r, dict) else f"- (invalid rule) {r!r}" for r in s["rules"]]
        out.append("")
    if s.get("queries"):
        out += ["## Retrieval queries", ""] + [f"- {q}" for q in s["queries"]] + [""]
    return "\n".join(out)


def _check_rules(entry: Entry) -> None:
    for i, rule in enumerate((entry.spec or {}).get("rules") or []):
        if not isinstance(rule, dict):
            entry.errors.append(f"rules[{i}] is not an object")
            continue
        for key in ("match", "file_match"):
            pattern = rule.get(key)
            if pattern is None:
                continue
            try:
                re.compile(str(pattern), re.MULTILINE)
            except re.error as e:
                entry.errors.append(f"rules[{i}].{key} does not compile: {e}")


def check_entry(entry: Entry) -> None:
    """Per-file checks beyond ``load_spec`` (fills ``entry.errors`` / ``entry.warnings``)."""
    if entry.spec is None:
        return
    s = entry.spec
    if len(s.get("source_api") or []) != len(s.get("target_api") or []):
        entry.warnings.append(f"source_api has {len(s['source_api'])} entries but target_api has "
                              f"{len(s['target_api'])} (they are paired by index)")
    if entry.id != entry.path.stem:
        entry.warnings.append(f"id {entry.id!r} differs from file name {entry.path.name!r}")
    if not s.get("queries"):
        entry.warnings.append("no retrieval queries (the planner must invent them)")
    _check_rules(entry)


def check_duplicates(entries: list[Entry]) -> None:
    """Two files with the same id would write to the same run directories and branch."""
    by_id: dict[str, list[Entry]] = {}
    for e in entries:
        if e.id:
            by_id.setdefault(e.id, []).append(e)
    for spec_id, group in by_id.items():
        if len(group) > 1:
            for e in group:
                others = ", ".join(_rel(o.path) for o in group if o is not e)
                e.errors.append(f"duplicate id {spec_id!r} (also in {others})")


def validate(entries: list[Entry], strict: bool = False) -> dict[str, Any]:
    """Validation report; ``ok`` is false when any file has errors (or warnings if ``strict``)."""
    for e in entries:
        check_entry(e)
    results = []
    for e in entries:
        errors = ([e.error] if e.error else []) + e.errors
        failed = bool(errors) or (strict and bool(e.warnings))
        results.append({"file": _rel(e.path), "id": e.id, "ok": not failed, "errors": errors, "warnings": e.warnings})
    n_bad = sum(not r["ok"] for r in results)
    return {"n_specs": len(results), "n_ok": len(results) - n_bad, "n_failed": n_bad, "strict": strict,
            "ok": n_bad == 0, "results": results}


def _field_texts(spec: dict[str, Any], name: str) -> list[str]:
    value = spec.get(name)
    if name == "rules":
        return [" ".join(str(r.get(k, "")) for k in ("note", "match", "replace", "file_match"))
                if isinstance(r, dict) else str(r) for r in value or []]
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)] if value is not None else []


def _snippet(text: str, m: re.Match[str], width: int) -> str:
    start = max(0, m.start() - width // 2)
    end = min(len(text), max(m.end(), start + width))
    body = " ".join(text[start:end].split())
    return ("..." if start else "") + body + ("..." if end < len(text) else "")


def compile_terms(terms: list[str], regex: bool) -> list[re.Pattern[str]]:
    """Case-insensitive patterns; literal terms unless ``regex``."""
    if not terms or not any(t.strip() for t in terms):
        raise ValueError("search needs at least one non-empty term")
    try:
        return [re.compile(t if regex else re.escape(t), re.IGNORECASE) for t in terms if t.strip()]
    except re.error as e:
        raise ValueError(f"bad search regex: {e}") from e


def search_entry(entry: Entry, patterns: list[re.Pattern[str]], width: int) -> dict[str, Any] | None:
    """Score one spec; ``None`` unless every pattern matches somewhere in it."""
    from ariadne.guard.policy import redact

    if entry.spec is None:
        return None
    score, hits, matched = 0, [], set()
    for name, weight in SEARCH_FIELDS.items():
        for text in _field_texts(entry.spec, name):
            for i, rx in enumerate(patterns):
                m = rx.search(text)
                if m:
                    matched.add(i)
                    score += weight
                    hits.append({"field": name, "term": rx.pattern, "snippet": redact(_snippet(text, m, width))})
    if len(matched) < len(patterns):
        return None
    return {"id": entry.id, "title": redact(str(entry.spec.get("title", ""))), "file": _rel(entry.path),
            "score": score, "fields": sorted({h["field"] for h in hits}), "n_hits": len(hits),
            "hits": hits[:MAX_HITS_SHOWN]}


def search(entries: list[Entry], terms: list[str], *, regex: bool = False, limit: int = 0,
           width: int = 160) -> list[dict[str, Any]]:
    """Specs matching all ``terms``, best score first (ties by id)."""
    patterns = compile_terms(terms, regex)
    found = [r for e in entries if (r := search_entry(e, patterns, width)) is not None]
    found.sort(key=lambda r: (-r["score"], r["id"] or ""))
    return found[:limit] if limit > 0 else found


def _setup(args: argparse.Namespace) -> tuple[dict[str, Any], Path, list[Entry]]:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    cfg = _config(args)
    directory = spec_dir(cfg, args.dir)
    return feature_config(cfg, "specs", DEFAULTS), directory, load_catalog(directory)


def _fmt(args: argparse.Namespace, settings: dict[str, Any]) -> str:
    return args.format or str(settings.get("format", "json"))


def cmd_list(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    settings, directory, entries = _setup(args)
    rows = [summarize(e) for e in entries]
    if _fmt(args, settings) == "table":
        print(render_table(rows))
    else:
        _emit({"dir": _rel(directory),
               "n_specs": len(rows), "n_errors": sum(r["status"] != "ok" for r in rows), "specs": rows})
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    settings, _, entries = _setup(args)
    d = detail(find_entry(entries, args.id))
    if _fmt(args, settings) == "markdown":
        print(render_markdown(d))
    else:
        _emit(d)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    _, _, entries = _setup(args)
    check_duplicates(entries)
    if args.ids:
        entries = [find_entry(entries, k) for k in args.ids]
    if not entries:
        raise ValueError("no spec files to validate")
    report = validate(entries, strict=args.strict)
    _emit(report)
    return 0 if report["ok"] else 1


def cmd_search(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    settings, _, entries = _setup(args)
    limit = args.limit if args.limit is not None else int(settings.get("search_limit", 0))
    found = search(entries, args.terms, regex=args.regex, limit=limit, width=int(settings.get("snippet_chars", 160)))
    _emit({"terms": args.terms, "regex": args.regex, "n_matches": len(found), "matches": found})
    return 0 if found else 1


def _base_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--dir", type=Path, default=None, help="spec directory (default: config features.specs.dir, 'specs')")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    return p


def register(sub: Any) -> None:
    base = _base_parser()
    p = sub.add_parser("specs", help="spec catalog: list / show / validate / search the specs/ directory",
                       description="Browse the MigrationSpec files in specs/ (or --dir).")
    actions = p.add_subparsers(dest="specs_action", required=True, metavar="ACTION")

    a = actions.add_parser("list", parents=[base], help="id, title, n symbols, n rules, file for every spec")
    a.add_argument("--format", choices=("json", "table"), default=None)
    a.set_defaults(func=cmd_list)

    a = actions.add_parser("show", parents=[base], help="full spec with stats and the source->target mapping")
    a.add_argument("id", help="spec id, file stem, or file path")
    a.add_argument("--format", choices=("json", "markdown"), default=None)
    a.set_defaults(func=cmd_show)

    a = actions.add_parser("validate", parents=[base], help="load every spec with load_spec; exit 1 on errors")
    a.add_argument("ids", nargs="*", help="only these specs (id, file stem or path); default all")
    a.add_argument("--strict", action="store_true", help="treat warnings as errors")
    a.set_defaults(func=cmd_validate)

    a = actions.add_parser("search", parents=[base], help="find specs mentioning TEXT (all terms must match)")
    a.add_argument("terms", nargs="+", metavar="TEXT")
    a.add_argument("--regex", action="store_true", help="terms are regular expressions")
    a.add_argument("--limit", type=int, default=None, help="max results (0 = all)")
    a.set_defaults(func=cmd_search)
