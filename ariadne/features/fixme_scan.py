"""TODO / FIXME / XXX / HACK / BUG comments of a repository (``ariadne fixmes``).

Usage::

    python -m ariadne fixmes --repo workspace/targets/simple-salesforce             # JSON report
    python -m ariadne fixmes --repo REPO --format text --group-by tag
    python -m ariadne fixmes --repo REPO --age --format md --group-by author --out fixmes.md
    python -m ariadne fixmes --repo REPO --tag FIXME --tag BUG --fail-on FIXME       # CI gate
    python -m ariadne fixmes --repo REPO --age --min-age 365 --now 2026-12-01        # stale ones

Only comments are searched: Python through :mod:`tokenize` (so strings and docstrings never
match), other text files by their comment syntax (``#`` for shell/YAML/TOML/INI/Makefile/Dockerfile/
requirements, ``//`` and ``/* */`` for C-like and JS/TS, ``--`` for SQL/Lua, ``<!-- -->`` for
HTML/XML/Markdown, ``..`` comments and ``.. todo::`` in reStructuredText). A tag must open the
comment (``# TODO: x``, ``// FIXME(bob): y``, `` * XXX z``); ``--anywhere`` also accepts it later in
the comment. Tags are upper case unless ``--ignore-case``.

Parsing: ``TODO(name)`` / ``TODO(name, JIRA-123)`` / ``TODO @name:`` give the ``author``; tickets
are ``ABC-123`` keys, ``#123`` issue refs and issue/PR URLs anywhere in the comment; a
``YYYY-MM-DD`` in the parentheses or text is kept as ``date``.

``--age`` adds the line's last-change commit, author and date from ``git blame --line-porcelain``
run read-only through :class:`ariadne.guard.policy.Guard` (this command adds ``git blame`` to its
own guard's allow-list; deny patterns and the guard model still apply). It is skipped, with a reason,
when the repo is not a git work tree or git is missing/blocked. Ages are counted to ``--now``
(default: today, UTC). ``--min-age DAYS`` keeps only older items (needs ``--age``).

Formats: ``json`` (default), ``text``, ``md``; ``--group-by tag|file|author|ticket`` orders the
text/md output and adds a ``groups`` table to JSON. Comment text is redacted. Exit codes: 0 ok,
1 when ``--fail-on TAG`` matched, 2 bad input. Config (``features.fixmes``): tags, include,
exclude, exclude_dirs, ignore_case, anywhere, max_items (5000), max_blame_files (300),
git_timeout_s (60).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "fixmes",
    "summary": "TODO/FIXME/XXX/HACK/BUG comments (Python via tokenize, other files by comment syntax) with "
               "author/ticket parsing, optional age via read-only git blame through the guard; grouped json|text|md",
    "commands": ["fixmes"],
}

FORMATS = ("json", "text", "md")
GROUPS = ("tag", "file", "author", "ticket")
DEFAULT_TAGS = ("TODO", "FIXME", "XXX", "HACK", "BUG")
DEFAULTS: dict[str, Any] = {
    "tags": list(DEFAULT_TAGS), "include": [], "exclude": [], "exclude_dirs": [],
    "ignore_case": False, "anywhere": False, "max_items": 5000, "max_blame_files": 300,
    "git_timeout_s": 60, "max_file_bytes": 2_000_000,
}
_TICKET_KEY = re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d+\b")
_ISSUE_REF = re.compile(r"(?<![\w&/])#\d{1,7}\b")
_ISSUE_URL = re.compile(r"https?://[^\s)>\]]+/(?:issues|pull|pulls|browse|merge_requests|tickets?)/[\w-]+")
_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_AT_AUTHOR = re.compile(r"^@([A-Za-z0-9][\w.-]*)")
_LEAD = re.compile(r"^[\s#*/!<>\-;%]*")
_SHA = re.compile(r"^([0-9a-f]{40}) \d+ (\d+)")


@dataclass
class Item:
    path: str
    line: int
    col: int
    tag: str
    text: str
    syntax: str
    author: str | None = None
    tickets: list[str] = field(default_factory=list)
    date: str | None = None
    blame: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tag_regex(tags: list[str], ignore_case: bool) -> re.Pattern[str]:
    alts = "|".join(re.escape(t) for t in sorted(tags, key=len, reverse=True))
    return re.compile(rf"(?<![\w-])({alts})(?![\w-])(?:\s*\(([^)]*)\))?\s*(?:[:\-]\s*)?(.*)",
                      re.I if ignore_case else 0)


def parse_comment(comment: str, rx: re.Pattern[str], anywhere: bool) -> tuple[str, str | None, str] | None:
    """(tag, parenthesised part, rest) when the comment carries a tag, else None."""
    body = comment[_LEAD.match(comment).end():] if comment else ""  # type: ignore[union-attr]
    m = rx.match(body) if not anywhere else rx.search(body)
    if not m:
        return None
    return m.group(1).upper(), m.group(2), (m.group(3) or "").strip()


def owner_and_tickets(paren: str | None, rest: str) -> tuple[str | None, list[str], str | None]:
    author: str | None = None
    tickets: list[str] = []
    when: str | None = None
    if paren:
        for tok in re.split(r"[,;\s]+", paren.strip()):
            if not tok:
                continue
            if _TICKET_KEY.fullmatch(tok) or _ISSUE_REF.fullmatch(tok) or _ISSUE_URL.fullmatch(tok):
                tickets.append(tok)
            elif _DATE.fullmatch(tok):
                when = tok
            elif author is None:
                author = tok.lstrip("@")
    at = _AT_AUTHOR.match(rest)
    if author is None and at:
        author = at.group(1)
    for rx in (_TICKET_KEY, _ISSUE_REF, _ISSUE_URL):
        tickets += [t for t in rx.findall(rest) if t not in tickets]
    if when is None:
        d = _DATE.search(rest)
        when = d.group(1) if d else None
    return author, tickets, when


def scan_text(text: str, rel: str, syn: Any, rx: re.Pattern[str], anywhere: bool) -> list[Item]:
    from ariadne.features._fixme_scan_comments import comments
    from ariadne.guard.policy import redact

    items: list[Item] = []
    for line, col, comment in comments(text, syn):
        hit = parse_comment(comment, rx, anywhere)
        if hit is None:
            continue
        tag, paren, rest = hit
        rest = rest.rstrip().removesuffix("*/").removesuffix("-->").rstrip()
        author, tickets, when = owner_and_tickets(paren, rest)
        flat = " ".join(rest.split())
        items.append(Item(rel, line, col, tag, redact(flat)[:200], syn.name, author, tickets, when))
    return items


def _blame_guard(cfg: dict[str, Any], repo: Path) -> Any:
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    gcfg = dict(cfg.get("guard") or {})
    allow = [list(p) for p in gcfg.get("allow", [])]
    for extra in (["git", "rev-parse"], ["git", "blame"]):
        if extra not in allow:
            allow.append(extra)
    overlay = {**cfg, "guard": {**gcfg, "allow": allow}}
    log = EventLog(None)
    return Guard(overlay, SIE(overlay, log, mode="offline"), log, repo=repo)


def parse_blame(out: str) -> dict[int, dict[str, Any]]:
    """final line -> {commit, author, time} from ``git blame --line-porcelain`` output."""
    res: dict[int, dict[str, Any]] = {}
    cur: dict[str, Any] | None = None
    for line in out.splitlines():
        m = _SHA.match(line)
        if m:
            cur = {"commit": m.group(1), "line": int(m.group(2)), "author": None, "time": None, "boundary": False}
            continue
        if cur is None:
            continue
        if line.startswith("author "):
            cur["author"] = line[7:]
        elif line.startswith("author-time "):
            cur["time"] = int(line[12:]) if line[12:].isdigit() else None
        elif line == "boundary":
            cur["boundary"] = True
        elif line.startswith("\t"):
            res[cur["line"]] = {k: cur[k] for k in ("commit", "author", "time", "boundary")}
            cur = None
    return res


def blame_items(cfg: dict[str, Any], base: Path, items: list[Item], now: date, opts: dict[str, Any]) -> dict[str, Any]:
    """Attach ``blame`` to items (in place); returns the status dict."""
    from ariadne.guard.policy import GuardBlocked, redact

    status: dict[str, Any] = {"requested": True, "available": False}
    timeout = float(opts["git_timeout_s"])
    guard = _blame_guard(cfg, base)
    try:
        probe = guard.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=base, timeout=timeout)
        if probe.returncode != 0 or probe.stdout.strip() != "true":
            return {**status, "reason": "not a git work tree; age skipped"}
    except GuardBlocked as e:
        return {**status, "reason": f"guard blocked git: {redact(str(e))[:300]}"}
    except (subprocess.TimeoutExpired, OSError) as e:
        return {**status, "reason": f"git could not run: {redact(str(e))[:300]}"}
    shallow = False
    try:
        sh = guard.run(["git", "rev-parse", "--is-shallow-repository"], cwd=base, timeout=timeout)
        shallow = sh.returncode == 0 and sh.stdout.strip() == "true"
    except (GuardBlocked, subprocess.TimeoutExpired, OSError):
        pass
    by_file: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_file[it.path].append(it)
    limit = int(opts["max_blame_files"])
    files = sorted(by_file)
    errors: list[str] = []
    blamed = 0
    now_ts = datetime(now.year, now.month, now.day, tzinfo=timezone.utc).timestamp()
    for rel in files[:limit]:
        argv = ["git", "blame", "--line-porcelain", "-w"]
        for ln in sorted({it.line for it in by_file[rel]}):
            argv += ["-L", f"{ln},{ln}"]
        argv += ["--", rel]
        try:
            proc = guard.run(argv, cwd=base, timeout=timeout)
        except GuardBlocked as e:
            return {**status, "reason": f"guard blocked git blame: {redact(str(e))[:300]}"}
        except (subprocess.TimeoutExpired, OSError, UnicodeDecodeError) as e:
            errors.append(f"{rel}: {type(e).__name__}")
            continue
        if proc.returncode != 0:
            errors.append(f"{rel}: {redact((proc.stderr or '').strip())[:160]}")
            continue
        blamed += 1
        info = parse_blame(proc.stdout)
        for it in by_file[rel]:
            b = info.get(it.line)
            if b is None:
                continue
            uncommitted = set(b["commit"]) == {"0"}
            when = datetime.fromtimestamp(b["time"], tz=timezone.utc) if b["time"] is not None else None
            it.blame = {"commit": None if uncommitted else b["commit"][:12], "uncommitted": uncommitted,
                        "author": None if uncommitted else b["author"],
                        "date": when.date().isoformat() if when and not uncommitted else None,
                        "age_days": max(0, int((now_ts - when.timestamp()) // 86400)) if when and not uncommitted else None,
                        "age_is_lower_bound": shallow and bool(b.get("boundary")) and not uncommitted}
    return {**status, "available": True, "now": now.isoformat(), "shallow": shallow,
            **({"note": "shallow clone: lines older than the boundary commit get its date (ages are lower bounds)"}
               if shallow else {}),
            "files_blamed": blamed,
            "files_skipped": max(0, len(files) - limit), "errors": errors[:20]}


def scan(base: Path, roots: list[Path], opts: dict[str, Any]) -> tuple[list[Item], int, list[dict[str, str]]]:
    from ariadne.features._fixme_scan_comments import syntax_for
    from ariadne.features._unsafe_calls_common import iter_files, skip_dirs

    rx = tag_regex(opts["tags"], bool(opts["ignore_case"]))
    items: list[Item] = []
    errors: list[dict[str, str]] = []
    n_files = 0
    for path, rel in iter_files(base, roots, suffixes=None, include=opts["include"], exclude=opts["exclude"],
                                skip_dirs=skip_dirs(opts)):
        syn = syntax_for(rel)
        if syn is None:
            continue
        try:
            if path.stat().st_size > int(opts["max_file_bytes"]):
                continue
            raw = path.read_bytes()
        except OSError as e:
            errors.append({"path": rel, "error": type(e).__name__})
            continue
        if b"\x00" in raw[:8192]:
            continue
        text = raw.decode("utf-8", errors="replace")
        n_files += 1
        items += scan_text(text, rel, syn, rx, bool(opts["anywhere"]))
    items.sort(key=lambda i: (i.path, i.line, i.col))
    return items, n_files, errors


def _group_key(it: dict[str, Any], by: str) -> list[str]:
    if by == "tag":
        return [it["tag"]]
    if by == "file":
        return [it["path"]]
    if by == "author":
        blame_author = (it.get("blame") or {}).get("author")
        return [it["author"] or blame_author or "(unassigned)"]
    return it["tickets"] or ["(no ticket)"]


def group(items: list[dict[str, Any]], by: str) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        for k in _group_key(it, by):
            buckets[k].append(it)
    return [{"key": k, "count": len(v), "by_tag": dict(sorted(Counter(i["tag"] for i in v).items()))}
            for k, v in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))]


def build_report(base: Path, items: list[Item], n_files: int, errors: list[dict[str, str]], opts: dict[str, Any],
                 blame: dict[str, Any], group_by: str | None) -> dict[str, Any]:
    dicts = [i.to_dict() for i in items]
    ages = [d["blame"]["age_days"] for d in dicts if d.get("blame") and d["blame"].get("age_days") is not None]
    limit = int(opts["max_items"])
    rep: dict[str, Any] = {
        "root": str(base), "files_scanned": n_files, "tags": opts["tags"], "blame": blame,
        "summary": {
            "n_items": len(dicts),
            "by_tag": {t: c for t, c in Counter(d["tag"] for d in dicts).most_common()},
            "by_file": dict(Counter(d["path"] for d in dicts).most_common(20)),
            "by_author": dict(Counter(d["author"] for d in dicts if d["author"]).most_common(20)),
            "by_syntax": dict(sorted(Counter(d["syntax"] for d in dicts).items())),
            "n_files_with_items": len({d["path"] for d in dicts}),
            "with_author": sum(1 for d in dicts if d["author"]),
            "with_ticket": sum(1 for d in dicts if d["tickets"]),
            "oldest_days": max(ages) if ages else None,
            "median_age_days": sorted(ages)[len(ages) // 2] if ages else None,
            "truncated": len(dicts) > limit,
        },
        "items": dicts[:limit], "read_errors": errors,
    }
    if group_by:
        rep["group_by"] = group_by
        rep["groups"] = group(dicts, group_by)
    return rep


def _ordered(rep: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    by = rep.get("group_by")
    if not by:
        return [("", rep["items"])]
    order = [g["key"] for g in rep["groups"]]
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in rep["items"]:
        for k in _group_key(it, by):
            buckets[k].append(it)
    return [(k, buckets[k]) for k in order if buckets.get(k)]


def _who(it: dict[str, Any]) -> str:
    bits = []
    if it["author"]:
        bits.append(f"@{it['author']}")
    bits += it["tickets"]
    b = it.get("blame") or {}
    if b.get("age_days") is not None:
        bits.append(f"{'>=' if b.get('age_is_lower_bound') else ''}{b['age_days']}d")
    return f" [{', '.join(bits)}]" if bits else ""


def render_text(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    tags = ", ".join(f"{t} {c}" for t, c in s["by_tag"].items()) or "none"
    out = [f"{s['n_items']} marker(s) in {s['n_files_with_items']} file(s) of {rep['files_scanned']} scanned: {tags}"]
    if rep["blame"].get("note"):
        out.append(f"age: {rep['blame']['note']}")
    if rep["blame"].get("requested") and not rep["blame"].get("available"):
        out.append(f"age: {rep['blame'].get('reason')}")
    for key, items in _ordered(rep):
        out.append("")
        if key:
            out.append(f"== {key} ({len(items)})")
        out += [f"{it['path']}:{it['line']}: {it['tag']}{_who(it)} {it['text']}".rstrip() for it in items]
    return "\n".join(out).rstrip() + "\n"


def render_md(rep: dict[str, Any]) -> str:
    from ariadne.features._unsafe_calls_common import md_cell

    s = rep["summary"]
    out = ["# TODO / FIXME markers", "",
           f"- Markers: **{s['n_items']}** in {s['n_files_with_items']} file(s) ({rep['files_scanned']} scanned)",
           f"- By tag: {', '.join(f'{t} {c}' for t, c in s['by_tag'].items()) or 'none'}",
           f"- With an owner: {s['with_author']}; with a ticket: {s['with_ticket']}"]
    b = rep["blame"]
    if b.get("available"):
        out.append(f"- Age (git blame to {b['now']}): oldest {s['oldest_days']} d, median {s['median_age_days']} d"
                   + (f" ({b['note']})" if b.get("note") else ""))
    elif b.get("requested"):
        out.append(f"- Age: skipped ({md_cell(b.get('reason'))})")
    out.append("")
    if rep.get("groups"):
        out += [f"| {rep['group_by'].title()} | Count | Tags |", "|---|--:|---|"]
        out += [f"| `{md_cell(g['key'])}` | {g['count']} | {', '.join(f'{t} {c}' for t, c in g['by_tag'].items())} |"
                for g in rep["groups"]]
        out.append("")
    for key, items in _ordered(rep):
        if key:
            out += [f"## {md_cell(key)}", ""]
        out += ["| Location | Tag | Owner / ticket | Age | Text |", "|---|---|---|--:|---|"]
        for it in items:
            age = (it.get("blame") or {}).get("age_days")
            owner = ", ".join(([f"@{it['author']}"] if it["author"] else []) + it["tickets"]) or "-"
            out.append(f"| `{md_cell(it['path'])}:{it['line']}` | {it['tag']} | {md_cell(owner)} | "
                       f"{'-' if age is None else age} | {md_cell(it['text'])} |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _parse_now(value: str | None) -> date:
    if not value:
        return datetime.now(timezone.utc).date()
    try:
        return date.fromisoformat(value)
    except ValueError as e:
        raise ValueError(f"--now must be YYYY-MM-DD, got {value!r}") from e


def resolve_options(args: argparse.Namespace) -> dict[str, Any]:
    from ariadne.features._unsafe_calls_common import config_list, scan_options

    opts = scan_options(args, FEATURE["name"], DEFAULTS)
    tags = list(args.tag or []) or config_list(opts, "tags")
    tags = [t.strip().upper() for t in tags if t.strip()]
    if not tags or any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", t) for t in tags):
        raise ValueError(f"tags must be words like TODO or FIXME, got {tags!r}")
    opts["tags"] = list(dict.fromkeys(tags))
    if args.ignore_case:
        opts["ignore_case"] = True
    if args.anywhere:
        opts["anywhere"] = True
    for key in ("max_items", "max_blame_files"):
        if int(opts[key]) < 1:
            raise ValueError(f"{key} must be >= 1")
    if args.min_age is not None and not args.age:
        raise ValueError("--min-age needs --age (git blame)")
    if args.min_age is not None and args.min_age < 0:
        raise ValueError("--min-age must be >= 0")
    return opts


def cmd_fixmes(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features._unsafe_calls_common import emit_output, resolve_roots

    opts = resolve_options(args)
    now = _parse_now(args.now)
    base, roots = resolve_roots(args)
    items, n_files, errors = scan(base, roots, opts)
    blame: dict[str, Any] = {"requested": False}
    if args.age and items:
        blame = blame_items(_config(args), base, items, now, opts)
        if args.min_age is not None and blame.get("available"):
            items = [i for i in items if i.blame and i.blame.get("age_days") is not None
                     and i.blame["age_days"] >= args.min_age]
    elif args.age:
        blame = {"requested": True, "available": False, "reason": "no markers to blame"}
    rep = build_report(base, items, n_files, errors, opts, blame, args.group_by)
    rendered = (render_text(rep) if args.format == "text" else render_md(rep) if args.format == "md"
                else json.dumps(rep, indent=2) + "\n")
    fail_tags = {t.upper() for t in (args.fail_on or [])}
    failing = sum(1 for i in items if i.tag in fail_tags)
    emit_output(args, rendered, {"n_items": rep["summary"]["n_items"], "by_tag": rep["summary"]["by_tag"],
                                 "failing": failing})
    return 1 if failing else 0


def register(sub: Any) -> None:
    from ariadne.features._unsafe_calls_common import add_scan_args

    p = sub.add_parser("fixmes", help=FEATURE["summary"], description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--tag", action="append", metavar="TAG", help="only these tags (repeatable; default TODO FIXME XXX HACK BUG)")
    p.add_argument("--group-by", choices=GROUPS, default=None, help="group the output by tag, file, author or ticket")
    p.add_argument("--ignore-case", action="store_true", help="also match lower-case tags (todo:, fixme)")
    p.add_argument("--anywhere", action="store_true", help="accept a tag anywhere in a comment, not only at its start")
    p.add_argument("--age", action="store_true", help="add last-change date/author via read-only git blame (guarded)")
    p.add_argument("--min-age", type=int, default=None, metavar="DAYS", help="with --age: only markers at least this old")
    p.add_argument("--now", default=None, metavar="YYYY-MM-DD", help="reference date for ages (default: today UTC)")
    p.add_argument("--fail-on", action="append", metavar="TAG", help="exit 1 if a marker with this tag exists (repeatable)")
    p.set_defaults(func=cmd_fixmes)
