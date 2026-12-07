"""Run search: grep across every run's events, sites, plan edits, report.md and diff.patch.

Usage::

    ariadne run-search 'rolled_back'                                  # JSON, all runs under report.out_dir
    ariadne run-search 'requests\\.Session' --in sites --in edits --format text
    ariadne run-search 'timeout' --in diff -C 2 --spec 'requests-*' --since 2026-12-04
    ariadne run-search 'HTTPError' --run runs/offline-migrate-final --run runs/verify-offline
    ariadne run-search 'b02' --in events --field event=act.batch.rolled_back
    ariadne run-search 'httpx>=' -F -i --max-per-run 5 --limit 50

The pattern is a Python regex (``-F`` for a literal string, ``-i`` to ignore case). Sources
(``--in``, repeatable; default all):

* ``events``  each line of ``events.jsonl`` (matched against the compact JSON); hits carry the
              event name and line number;
* ``sites``   each site of ``sites.json`` (id, path, line, snippet, status, risk, tags,
              skip reason); hits carry the site id;
* ``edits``   each edit of ``plan.json`` (path, old/new text, rationale); hits carry batch,
              batch status and edit index;
* ``report``  lines of ``report.md``;
* ``diff``    lines of ``diff.patch``; hits carry the file the hunk belongs to.

``--field KEY=GLOB`` (repeatable) keeps only records whose top-level ``KEY`` matches the shell
glob (events, sites and edits; e.g. ``status=rolled_back``, ``risk=high``, ``event=act.*``).
``-C N`` adds N lines of context around line-based hits (events, report, diff). Runs are picked
with ``--run`` (repeatable) or from ``--dir`` (default ``report.out_dir``) filtered by
``--spec`` (exact id or glob) and ``--since`` (``YYYY-MM-DD`` or ISO date-time).

Output is grouped by run: JSON (default) or text. All echoed text is passed through the
guard's secret redactor and long lines are cut to ``max_line`` characters. Everything is
read-only. Exit codes: 0 matches found, 1 no match, 2 bad input (bad regex, unknown run).
Config (``features.run_search``, optional): ``max_line`` (240), ``max_per_run`` (200).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
from pathlib import Path
from typing import Any, Iterator

from ariadne.features._shared import read_json_or_none as _load

FEATURE = {
    "name": "run-search",
    "summary": "regex search across all runs (events, sites, plan edits, report.md, diff.patch) with field, "
               "spec and date filters, context lines, grouped by run",
    "commands": ["run-search"],
}

SOURCES: tuple[str, ...] = ("events", "sites", "edits", "report", "diff")
DEFAULTS: dict[str, Any] = {"max_line": 240, "max_per_run": 200}
FORMATS: tuple[str, ...] = ("json", "text")
_SITE_FIELDS: tuple[str, ...] = ("id", "path", "line", "snippet", "status", "risk", "tags", "skip_reason")
_EDIT_FIELDS: tuple[str, ...] = ("path", "start_line", "end_line", "old_text", "new_text", "rationale", "site_ids")


def _clip(text: str, n: int) -> str:
    from ariadne.guard.policy import redact

    text = redact(text)
    return text if len(text) <= n else text[: n - 3] + "..."


def _field_ok(rec: dict[str, Any], filters: list[tuple[str, str]]) -> bool:
    for key, pat in filters:
        v = rec.get(key)
        if v is None:
            return False
        vals = v if isinstance(v, list) else [v]
        if not any(fnmatch.fnmatchcase(str(x), pat) for x in vals):
            return False
    return True


def _lines_hits(lines: list[str], rx: re.Pattern[str], context: int, max_line: int,
                meta: Any = None) -> Iterator[dict[str, Any]]:
    """Hits in a list of lines; ``meta(i)`` adds fields (event name, diff file) per line index."""
    for i, line in enumerate(lines):
        m = rx.search(line)
        if not m:
            continue
        hit: dict[str, Any] = {"line": i + 1, "text": _clip(line, max_line), "match": _clip(m.group(0), max_line)}
        if meta is not None:
            hit.update(meta(i))
        if context:
            hit["before"] = [_clip(x, max_line) for x in lines[max(0, i - context):i]]
            hit["after"] = [_clip(x, max_line) for x in lines[i + 1:i + 1 + context]]
        yield hit


def search_events(run: Path, rx: re.Pattern[str], filters: list[tuple[str, str]], context: int,
                  max_line: int) -> Iterator[dict[str, Any]]:
    path = run / "events.jsonl"
    if not path.is_file():
        return
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    parsed: list[dict[str, Any] | None] = []
    for line in lines:
        try:
            rec = json.loads(line)
            parsed.append(rec if isinstance(rec, dict) else None)
        except json.JSONDecodeError:
            parsed.append(None)
    for hit in _lines_hits(lines, rx, context, max_line,
                           lambda i: {"event": (parsed[i] or {}).get("event")}):
        rec = parsed[hit["line"] - 1]
        if filters and (rec is None or not _field_ok(rec, filters)):
            continue
        yield hit


def search_sites(run: Path, rx: re.Pattern[str], filters: list[tuple[str, str]],
                 max_line: int) -> Iterator[dict[str, Any]]:
    sites = _load(run / "sites.json") if (run / "sites.json").is_file() else None
    for s in sites if isinstance(sites, list) else []:
        if not isinstance(s, dict) or (filters and not _field_ok(s, filters)):
            continue
        for key in _SITE_FIELDS:
            val = s.get(key)
            text = " ".join(map(str, val)) if isinstance(val, list) else ("" if val is None else str(val))
            m = rx.search(text)
            if m:
                yield {"site": _clip(str(s.get("id")), max_line), "path": _clip(str(s.get("path")), max_line),
                       "line": s.get("line"), "status": s.get("status"), "risk": s.get("risk"), "field": key,
                       "text": _clip(text.strip(), max_line), "match": _clip(m.group(0), max_line)}
                break


def search_edits(run: Path, rx: re.Pattern[str], filters: list[tuple[str, str]],
                 max_line: int) -> Iterator[dict[str, Any]]:
    plan = _load(run / "plan.json") if (run / "plan.json").is_file() else None
    batches = plan.get("batches") if isinstance(plan, dict) else None
    for b in batches if isinstance(batches, list) else []:
        if not isinstance(b, dict):
            continue
        for j, e in enumerate(b.get("edits") or []):
            if not isinstance(e, dict):
                continue
            rec = {**e, "batch": b.get("id"), "status": b.get("status"), "risk": b.get("risk")}
            if filters and not _field_ok(rec, filters):
                continue
            for key in _EDIT_FIELDS:
                val = e.get(key)
                text = " ".join(map(str, val)) if isinstance(val, list) else ("" if val is None else str(val))
                for ln in text.splitlines() or [text]:
                    m = rx.search(ln)
                    if m:
                        break
                else:
                    continue
                yield {"batch": b.get("id"), "batch_status": b.get("status"), "edit": j,
                       "path": _clip(str(e.get("path")), max_line), "start_line": e.get("start_line"),
                       "field": key, "text": _clip(ln.strip(), max_line), "match": _clip(m.group(0), max_line)}
                break


def search_report(run: Path, rx: re.Pattern[str], context: int, max_line: int) -> Iterator[dict[str, Any]]:
    path = run / "report.md"
    if path.is_file():
        yield from _lines_hits(path.read_text(encoding="utf-8", errors="replace").splitlines(), rx, context, max_line)


def search_diff(run: Path, rx: re.Pattern[str], context: int, max_line: int) -> Iterator[dict[str, Any]]:
    path = run / "diff.patch"
    if not path.is_file():
        return
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    owner: list[str | None] = []
    cur: str | None = None
    for line in lines:
        if line.startswith("diff --git "):
            cur = line.split(" b/", 1)[-1] if " b/" in line else line[11:]
        elif line.startswith("+++ ") and line[4:].strip() != "/dev/null":
            cur = line[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
        owner.append(cur)
    yield from _lines_hits(lines, rx, context, max_line, lambda i: {"file": _clip(owner[i] or "?", max_line)})


def search_run(run: Path, rx: re.Pattern[str], sources: tuple[str, ...], *, filters: list[tuple[str, str]],
               context: int, max_line: int, max_per_run: int) -> dict[str, Any]:
    """Hits per source for one run (``truncated`` when ``max_per_run`` cut the list)."""
    hits: dict[str, list[dict[str, Any]]] = {}
    total = 0
    truncated = False
    for src in sources:
        if src == "events":
            gen = search_events(run, rx, filters, context, max_line)
        elif src == "sites":
            gen = search_sites(run, rx, filters, max_line)
        elif src == "edits":
            gen = search_edits(run, rx, filters, max_line)
        elif src == "report":
            gen = iter(()) if filters else search_report(run, rx, context, max_line)
        else:
            gen = iter(()) if filters else search_diff(run, rx, context, max_line)
        for hit in gen:
            if total >= max_per_run:
                truncated = True
                break
            hits.setdefault(src, []).append(hit)
            total += 1
    return {"run": run.name, "n_hits": total, "truncated": truncated, "hits": hits}


def compile_pattern(pattern: str, *, fixed: bool, ignore_case: bool) -> re.Pattern[str]:
    if not pattern:
        raise ValueError("the search pattern must not be empty")
    try:
        return re.compile(re.escape(pattern) if fixed else pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as e:
        raise ValueError(f"bad regex {pattern!r}: {e}") from e


def parse_fields(items: list[str] | None) -> list[tuple[str, str]]:
    out = []
    for item in items or []:
        key, sep, pat = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--field expects KEY=GLOB, got {item!r}")
        out.append((key.strip(), pat))
    return out


def pick_runs(args: argparse.Namespace, cfg: dict[str, Any]) -> list[Path]:
    from ariadne.features.runs_list import is_run_dir, parse_since, read_run
    from ariadne.pipeline import out_dir

    if args.run:
        runs = [r.expanduser() for r in args.run]
        for r in runs:
            if not r.is_dir():
                raise ValueError(f"run directory not found: {r}")
    else:
        root = (args.dir or out_dir(cfg)).expanduser()
        if not root.is_dir():
            raise ValueError(f"runs directory not found: {root}")
        runs = [d for d in sorted(root.iterdir()) if is_run_dir(d)]
    since = parse_since(args.since)
    if not args.spec and since is None:
        return runs
    kept = []
    for r in runs:
        row = read_run(r)
        if args.spec and not (row.spec and fnmatch.fnmatchcase(row.spec, args.spec)):
            continue
        if since is not None and (row.ts is None or row.ts < since):
            continue
        kept.append(r)
    return kept


def render_text(doc: dict[str, Any]) -> str:
    out: list[str] = []
    for r in doc["runs"]:
        if not r["n_hits"]:
            continue
        out.append(f"== {r['run']} ({r['n_hits']} hit(s){', truncated' if r['truncated'] else ''})")
        for src, hits in r["hits"].items():
            for h in hits:
                if src == "sites":
                    out.append(f"  sites   {h['site']} [{h['status']}/{h['risk']}] {h['field']}: {h['text']}")
                elif src == "edits":
                    out.append(f"  edits   {h['batch']} [{h['batch_status']}] {h['path']}:{h['start_line']} "
                               f"{h['field']}: {h['text']}")
                else:
                    where = {"events": h.get("event"), "diff": h.get("file")}.get(src)
                    for b in h.get("before", []):
                        out.append(f"  {src:<7} {'':>5}- {b}")
                    out.append(f"  {src:<7} {h['line']:>5}: {(where + '  ') if where else ''}{h['text']}")
                    for a in h.get("after", []):
                        out.append(f"  {src:<7} {'':>5}- {a}")
    out.append(f"{doc['n_hits']} hit(s) in {doc['n_runs_matched']} of {doc['n_runs_searched']} run(s)")
    return "\n".join(out) + "\n"


def cmd_run_search(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact

    cfg = _config(args)
    conf = feature_config(cfg, "run_search", DEFAULTS)
    max_line = int(conf["max_line"])
    max_per_run = int(args.max_per_run if args.max_per_run is not None else conf["max_per_run"])
    if args.context < 0 or max_per_run < 1 or max_line < 20:
        raise ValueError("-C must be >= 0, --max-per-run >= 1 and max_line >= 20")
    rx = compile_pattern(args.pattern, fixed=args.fixed_strings, ignore_case=args.ignore_case)
    sources = tuple(dict.fromkeys(args.sources)) if args.sources else SOURCES
    filters = parse_fields(args.field)
    runs = pick_runs(args, cfg)
    results = []
    total = 0
    for r in runs:
        if args.limit and total >= args.limit:
            break
        cap = min(max_per_run, args.limit - total) if args.limit else max_per_run
        res = search_run(r, rx, sources, filters=filters, context=args.context, max_line=max_line, max_per_run=cap)
        total += res["n_hits"]
        results.append(res)
    doc = {"pattern": redact(args.pattern), "sources": list(sources), "n_runs_searched": len(runs),
           "n_runs_matched": sum(1 for r in results if r["n_hits"]), "n_hits": total,
           "runs": [r for r in results if r["n_hits"]]}
    if args.format == "text":
        print(render_text(doc), end="")
    else:
        _emit(doc)
    return 0 if total else 1


def register(sub: Any) -> None:
    p = sub.add_parser("run-search", help="regex search across runs (events, sites, edits, report.md, diff.patch)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pattern", help="Python regex (or a literal with -F)")
    p.add_argument("--in", dest="sources", action="append", choices=SOURCES, default=None,
                   help="where to search (repeatable; default all)")
    p.add_argument("--field", action="append", metavar="KEY=GLOB",
                   help="keep records whose KEY matches GLOB (events/sites/edits; repeatable)")
    p.add_argument("--run", type=Path, action="append", default=None, help="run directory (repeatable)")
    p.add_argument("--dir", type=Path, default=None, help="runs root (default: report.out_dir)")
    p.add_argument("--spec", default=None, help="spec id or shell glob")
    p.add_argument("--since", default=None, help="runs started on/after YYYY-MM-DD or an ISO date-time")
    p.add_argument("-C", "--context", type=int, default=0, help="context lines around line-based hits")
    p.add_argument("-F", "--fixed-strings", action="store_true", help="treat the pattern as a literal string")
    p.add_argument("-i", "--ignore-case", action="store_true", help="case-insensitive match")
    p.add_argument("--max-per-run", type=int, default=None, help="hits kept per run (default: config, 200)")
    p.add_argument("--limit", type=int, default=0, help="stop after this many hits overall (0 = no limit)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_run_search)
