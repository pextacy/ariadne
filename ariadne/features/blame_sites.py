"""Blame: who last touched each migration site, and how long ago (read-only ``git blame``).

Usage::

    python -m ariadne blame --run runs/<run>                          # repo from the run's summary.json
    python -m ariadne blame --run RUN --repo path/to/clone --rev HEAD --format md
    python -m ariadne blame --run RUN --status skipped --anonymize --format text
    python -m ariadne blame --run RUN --now 2026-12-01 --top 10       # ages relative to a fixed date

For every site of the run (``sites.json``) the site line is blamed with
``git blame --porcelain -L <line>,<line> <rev> -- <path>`` (one call per file, one ``-L`` per site),
run read-only through :class:`ariadne.guard.policy.Guard` like ``hotspots`` (see
``_blame_sites_git``: only read-only git prefixes are ever run). Per site: author, masked e-mail
(``j***@e***.com``), commit (12 hex), commit summary, author date, age in days, age bucket, and whether
the blamed line still matches the site snippet. Aggregates: per author (sites, files, commits, risk
mix, oldest/newest age), per age bucket and per commit.

Ages are measured from ``--now`` (``YYYY-MM-DD``) or, by default, from the committer time of
``--rev`` (default ``HEAD``), so the output is deterministic for a given commit. When the repo is not
a git work tree (or git is missing or blocked) the report says so and exits 0 with no blame data.

Output: JSON (default), ``--format text`` or ``--format md``; ``--out`` also writes it (the only write).
Author names, e-mails, paths and summaries are passed through the guard's secret redaction;
``--anonymize`` replaces author names with ``author-1``, ``author-2``... (most sites first).
Exit codes: 0 ok (including "not a git repo"), 2 bad input.

Config (``features.blame``, optional): ``age_buckets_days`` ([30, 90, 180, 365, 730]), ``top`` (20),
``git_timeout_s`` (60), ``rev`` ("HEAD").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from ariadne.features._shared import md_cell_dash as _cell

FEATURE = {
    "name": "blame",
    "summary": "read-only git blame of a run's site lines: author (masked e-mail), commit, age; "
               "aggregated per author / age bucket / commit; json|text|md",
    "commands": ["blame"],
}

DEFAULTS: dict[str, Any] = {
    "age_buckets_days": [30, 90, 180, 365, 730],
    "top": 20,
    "git_timeout_s": 60,
    "rev": "HEAD",
}
FORMATS = ("json", "text", "md")
UNCOMMITTED = "0" * 40
_HEADER_RE = re.compile(r"^([0-9a-f]{40}) (\d+) (\d+)(?: (\d+))?$")
_REV_RE = re.compile(r"^[A-Za-z0-9_./^~@{}-]+$")
_RISKS = ("high", "medium", "low")


def mask_email(mail: str) -> str:
    """``<jane.doe@example.com>`` -> ``j***@e***.com``; anything without an @ -> ``***``."""
    mail = mail.strip().strip("<>").strip()
    if "@" not in mail:
        return "***" if mail else ""
    local, _, domain = mail.rpartition("@")
    labels = domain.split(".")
    tld = labels[-1] if len(labels) > 1 else ""
    host = labels[0] if labels else ""
    masked_domain = (host[:1] + "***") + (f".{tld}" if tld else "")
    return f"{local[:1]}***@{masked_domain}"


def author_key(name: str, mail: str) -> str:
    """Stable id of an author (hash of the lower-cased e-mail, else the name); never the e-mail itself."""
    basis = mail.strip().strip("<>").lower() or name.strip().lower()
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:10]


def bucket_labels(edges: list[int]) -> list[str]:
    labels = [f"<{edges[0]}d"] if edges else []
    labels += [f"{a}-{b}d" for a, b in zip(edges, edges[1:])]
    labels.append(f">={edges[-1]}d" if edges else "all")
    return labels


def age_bucket(age_days: int | None, edges: list[int]) -> str:
    if age_days is None:
        return "uncommitted"
    labels = bucket_labels(edges)
    for i, edge in enumerate(edges):
        if age_days < edge:
            return labels[i]
    return labels[-1]


def parse_now(text: str | None) -> int | None:
    """``YYYY-MM-DD`` (or a full ISO timestamp) -> unix seconds (UTC); None passes through."""
    if text is None:
        return None
    try:
        dt = datetime.fromisoformat(text.strip())
    except ValueError as e:
        raise ValueError(f"--now must be a date like 2026-12-01, got {text!r}") from e
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _iso_day(ts: int | None) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).date().isoformat() if ts else None


def options(cfg: dict[str, Any] | None) -> dict[str, Any]:
    from ariadne.features import feature_config

    opts = feature_config(cfg, "blame", DEFAULTS)
    edges = opts.get("age_buckets_days")
    if (not isinstance(edges, list) or not edges or not all(isinstance(e, int) and e > 0 for e in edges)
            or edges != sorted(set(edges))):
        raise ValueError("features.blame.age_buckets_days must be a strictly increasing list of positive ints")
    if int(opts["top"]) < 0:
        raise ValueError("features.blame.top must be >= 0")
    return opts


@dataclass
class BlameLine:
    final_line: int
    sha: str
    content: str


@dataclass
class BlameResult:
    lines: dict[int, BlameLine] = field(default_factory=dict)
    commits: dict[str, dict[str, str]] = field(default_factory=dict)


def parse_porcelain(text: str) -> BlameResult:
    """Lines (by final line number) and commit metadata from ``git blame --porcelain`` output."""
    res = BlameResult()
    cur_sha: str | None = None
    cur_line = 0
    for raw in text.split("\n"):
        if cur_sha is None:
            m = _HEADER_RE.match(raw)
            if m:
                cur_sha, cur_line = m.group(1), int(m.group(3))
                res.commits.setdefault(cur_sha, {})
            continue
        if raw.startswith("\t"):
            res.lines[cur_line] = BlameLine(cur_line, cur_sha, raw[1:])
            cur_sha = None
            continue
        key, _, value = raw.partition(" ")
        meta = res.commits[cur_sha]
        if key in ("author", "author-mail", "author-time", "author-tz", "summary", "committer-time"):
            meta.setdefault(key, value)
        elif key == "boundary":
            meta["boundary"] = "1"
    return res


def _safe_rel(path: str) -> str | None:
    p = PurePosixPath(path.replace("\\", "/"))
    if not path or p.is_absolute() or ".." in p.parts:
        return None
    return p.as_posix()


def blame_file(guard: Any, repo: Path, rel: str, lines: list[int], rev: str | None,
               timeout: float) -> tuple[BlameResult, dict[int, str]]:
    """Blame ``lines`` of ``rel``: (result, per-line errors). One git call, per-line retry on failure."""
    from ariadne.features._blame_sites_git import run_git
    from ariadne.guard.policy import redact

    def call(ls: list[int]) -> tuple[BlameResult | None, str]:
        argv = ["git", "blame", "--porcelain"]
        for ln in ls:
            argv += ["-L", f"{ln},{ln}"]
        if rev:
            argv.append(rev)
        argv += ["--", rel]
        proc = run_git(guard, argv, repo, timeout)
        if proc.returncode != 0:
            lines = f"{proc.stderr or ''}\n{proc.stdout or ''}".strip().splitlines()
            return None, redact(lines[-1] if lines else "git blame failed")[:200]
        return parse_porcelain(proc.stdout or ""), ""

    uniq = sorted(set(lines))
    res, err = call(uniq)
    if res is not None:
        return res, {}
    if len(uniq) == 1:
        return BlameResult(), {uniq[0]: err}
    merged, errors = BlameResult(), {}
    for ln in uniq:
        one, e = call([ln])
        if one is None:
            errors[ln] = e
            continue
        merged.lines.update(one.lines)
        for sha, meta in one.commits.items():
            merged.commits.setdefault(sha, {}).update(meta)
    return merged, errors


def _site_row(site: dict[str, Any], bl: BlameLine | None, meta: dict[str, str], err: str | None,
              ref_ts: int | None, edges: list[int]) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    row: dict[str, Any] = {
        "id": redact(str(site.get("id") or f"{site['path']}#{site['line']}")),
        "path": redact(str(site["path"])), "line": int(site["line"]),
        "risk": str(site.get("risk") or "") or None, "status": str(site.get("status") or "") or None,
    }
    if bl is None:
        row.update({"blamed": False, "error": err or "line not blamed"})
        return row
    uncommitted = bl.sha == UNCOMMITTED
    name = meta.get("author", "")
    mail = meta.get("author-mail", "")
    ts = int(meta["author-time"]) if meta.get("author-time", "").isdigit() else None
    age = None if uncommitted or ts is None or ref_ts is None else max(0, (ref_ts - ts) // 86400)
    snippet = str(site.get("snippet") or "").strip().splitlines()
    row.update({
        "blamed": True,
        "commit": None if uncommitted else bl.sha[:12],
        "author": "(uncommitted)" if uncommitted else redact(name) or "(unknown)",
        "author_id": None if uncommitted else author_key(name, mail),
        "email": None if uncommitted else redact(mask_email(mail)),
        "date": None if uncommitted else _iso_day(ts),
        "age_days": age,
        "age_bucket": "uncommitted" if uncommitted else age_bucket(age, edges),
        "summary": None if uncommitted else redact(meta.get("summary", ""))[:120],
        "boundary": meta.get("boundary") == "1",
        "snippet_match": (bl.content.strip() == snippet[0].strip()) if snippet else None,
    })
    return row


def aggregate(rows: list[dict[str, Any]], edges: list[int]) -> dict[str, Any]:
    blamed = [r for r in rows if r.get("blamed")]
    authors: dict[str, dict[str, Any]] = {}
    for r in blamed:
        key = r["author_id"] or "uncommitted"
        a = authors.setdefault(key, {"author": r["author"], "email": r["email"], "author_id": r["author_id"],
                                     "sites": 0, "files": set(), "commits": set(),
                                     "risk": Counter(), "ages": []})
        a["sites"] += 1
        a["files"].add(r["path"])
        if r["commit"]:
            a["commits"].add(r["commit"])
        a["risk"][r["risk"] or "unknown"] += 1
        if r["age_days"] is not None:
            a["ages"].append(r["age_days"])
    by_author = sorted(({
        "author": a["author"], "email": a["email"], "author_id": a["author_id"], "sites": a["sites"],
        "files": len(a["files"]), "commits": len(a["commits"]),
        "risk": {k: a["risk"][k] for k in (*_RISKS, "unknown") if a["risk"][k]},
        "newest_age_days": min(a["ages"]) if a["ages"] else None,
        "oldest_age_days": max(a["ages"]) if a["ages"] else None,
    } for a in authors.values()), key=lambda a: (-a["sites"], a["author"], a["author_id"] or ""))

    order = [*bucket_labels(edges), "uncommitted"]
    counts = Counter(r["age_bucket"] for r in blamed)
    by_age = [{"bucket": b, "sites": counts[b], "share": round(counts[b] / len(blamed), 3) if blamed else 0.0}
              for b in order if counts[b] or b != "uncommitted"]

    commits: dict[str, dict[str, Any]] = {}
    for r in blamed:
        if not r["commit"]:
            continue
        c = commits.setdefault(r["commit"], {"commit": r["commit"], "author": r["author"], "date": r["date"],
                                             "age_days": r["age_days"], "summary": r["summary"], "sites": 0,
                                             "files": set()})
        c["sites"] += 1
        c["files"].add(r["path"])
    by_commit = sorted(({**c, "files": sorted(c["files"])} for c in commits.values()),
                       key=lambda c: (-c["sites"], c["commit"]))
    ages = sorted(r["age_days"] for r in blamed if r["age_days"] is not None)
    stats = {"median_age_days": ages[len(ages) // 2] if ages else None,
             "oldest_age_days": ages[-1] if ages else None, "newest_age_days": ages[0] if ages else None}
    return {"by_author": by_author, "by_age": by_age, "by_commit": by_commit, "age_stats": stats}


def anonymize(report: dict[str, Any]) -> None:
    """Replace author names (and masked e-mails) by ``author-N`` in place, most sites first."""
    alias = {a["author_id"]: f"author-{i}" for i, a in enumerate(
        (a for a in report["by_author"] if a["author_id"]), 1)}
    for a in report["by_author"]:
        if a["author_id"]:
            a["author"], a["email"] = alias[a["author_id"]], None
    for r in report["sites"]:
        if r.get("author_id"):
            r["author"], r["email"] = alias[r["author_id"]], None
    for c in report["by_commit"]:
        c["author"] = next((r["author"] for r in report["sites"] if r.get("commit") == c["commit"]), c["author"])


def build_report(cfg: dict[str, Any], run: Path | None, repo: Path | None, *, rev: str | None,
                 now: int | None, statuses: list[str], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._blame_sites_git import (GitUnavailable, commit_time, is_shallow, readonly_guard,
                                                   work_tree_root)
    from ariadne.features.residue_scan import load_run_sites, resolve_repo

    if run is None:
        raise ValueError("pass --run RUN_DIR (its sites.json is blamed)")
    run_dir = run.expanduser().resolve()
    sites = load_run_sites(run_dir)
    root = resolve_repo(repo, run_dir)
    if statuses:
        sites = [s for s in sites if str(s.get("status") or "") in statuses]
    sites = sorted(sites, key=lambda s: (str(s["path"]), int(s["line"]), str(s.get("id") or "")))
    edges = list(opts["age_buckets_days"])
    timeout = float(opts["git_timeout_s"])
    report: dict[str, Any] = {
        "run": str(run_dir), "repo": str(root), "rev": rev or "(working tree)", "n_sites": len(sites),
        "status_filter": statuses or None, "age_buckets_days": edges,
        "git": {"available": False}, "reference_date": None,
        "n_blamed": 0, "n_errors": 0, "sites": [], "by_author": [], "by_age": [], "by_commit": [],
        "age_stats": {}, "notes": [],
    }
    guard = readonly_guard(cfg, root)
    try:
        work_tree_root(guard, root, timeout)
        ref_ts = now if now is not None else commit_time(guard, root, rev or "HEAD", timeout)
    except GitUnavailable as e:
        report["git"] = {"available": False, "reason": f"{e}; no blame data"}
        report["notes"].append(f"{root.name} is not a git work tree (or git cannot run there): nothing to blame")
        return report
    shallow = is_shallow(guard, root, timeout)
    report["git"] = {"available": True, "shallow": shallow}
    report["reference_date"] = _iso_day(ref_ts)
    if ref_ts is None:
        report["notes"].append("no reference time (rev has no commit time); ages are omitted")

    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    for s in sites:
        rel = _safe_rel(str(s["path"]))
        if rel is None or int(s["line"]) < 1:
            rows.append(_site_row(s, None, {}, "unsafe path or line < 1; not blamed", ref_ts, edges))
        else:
            by_file[rel].append(s)
    for rel in sorted(by_file):
        group = by_file[rel]
        try:
            res, errors = blame_file(guard, root, rel, [int(s["line"]) for s in group], rev, timeout)
        except GitUnavailable as e:
            res, errors = BlameResult(), {int(s["line"]): str(e) for s in group}
        for s in group:
            ln = int(s["line"])
            bl = res.lines.get(ln)
            rows.append(_site_row(s, bl, res.commits.get(bl.sha, {}) if bl else {}, errors.get(ln), ref_ts, edges))
    rows.sort(key=lambda r: (r["path"], r["line"], r["id"]))
    report["sites"] = rows
    report["n_blamed"] = sum(1 for r in rows if r.get("blamed"))
    report["n_errors"] = len(rows) - report["n_blamed"]
    report.update(aggregate(rows, edges))
    boundary = sum(1 for r in rows if r.get("boundary"))
    if boundary:
        report["notes"].append(f"{boundary} site line(s) are attributed to a boundary commit"
                               + (" (shallow clone: older history is missing, so authors and ages are of the "
                                  "oldest fetched commit)" if shallow else ""))
    moved = sum(1 for r in rows if r.get("snippet_match") is False)
    if moved:
        report["notes"].append(f"{moved} site line(s) no longer match the site snippet at {report['rev']} "
                               "(the file changed since extraction); their blame is for the current line")
    return report


def truncate(report: dict[str, Any], top: int) -> dict[str, Any]:
    if not top:
        return report
    out = dict(report)
    for key in ("by_author", "by_commit"):
        out[key] = report[key][:top]
        out[f"{key}_truncated"] = len(report[key]) > top
    return out


def to_markdown(report: dict[str, Any]) -> str:
    out = [f"# Blame of migration sites ({report['rev']})", "",
           f"- run: `{report['run']}`", f"- repo: `{report['repo']}`"]
    if not report["git"]["available"]:
        return "\n".join([*out, f"- git: unavailable ({report['git'].get('reason', '')})"])
    st = report["age_stats"]
    out += [f"- {report['n_blamed']} of {report['n_sites']} site(s) blamed, {report['n_errors']} error(s); "
            f"ages relative to {report['reference_date']}; median {st.get('median_age_days')} days", "",
            "## By author", "", "| author | e-mail | sites | files | commits | newest (d) | oldest (d) |",
            "|---|---|---|---|---|---|---|"]
    for a in report["by_author"]:
        out.append(f"| {_cell(a['author'])} | {_cell(a['email'])} | {a['sites']} | {a['files']} | {a['commits']} "
                   f"| {_cell(a['newest_age_days'])} | {_cell(a['oldest_age_days'])} |")
    out += ["", "## By age", "", "| age | sites | share |", "|---|---|---|"]
    out += [f"| {b['bucket']} | {b['sites']} | {b['share']:.0%} |" for b in report["by_age"]]
    out += ["", "## By commit", "", "| commit | author | date | sites | summary |", "|---|---|---|---|---|"]
    out += [f"| `{c['commit']}` | {_cell(c['author'])} | {_cell(c['date'])} | {c['sites']} | {_cell(c['summary'])} |"
            for c in report["by_commit"]]
    errors = [r for r in report["sites"] if not r.get("blamed")]
    if errors:
        out += ["", "## Not blamed", ""] + [f"- `{r['path']}:{r['line']}`: {_cell(r['error'])}" for r in errors[:50]]
    if report["notes"]:
        out += ["", *[f"_{n}_" for n in report["notes"]]]
    return "\n".join(out)


def to_text(report: dict[str, Any]) -> str:
    head = f"blame {report['rev']}: {report['repo']}"
    if not report["git"]["available"]:
        return f"{head}\n  git unavailable: {report['git'].get('reason', '')}"
    lines = [head, f"  {report['n_blamed']}/{report['n_sites']} sites blamed, ages relative to "
                   f"{report['reference_date']}", "  authors:"]
    lines += [f"    {a['sites']:>4}  {a['author']} {a['email'] or ''}".rstrip() for a in report["by_author"]]
    lines.append("  age buckets:")
    lines += [f"    {b['sites']:>4}  {b['bucket']}" for b in report["by_age"]]
    lines.append("  sites:")
    for r in report["sites"]:
        if r.get("blamed"):
            lines.append(f"    {r['path']}:{r['line']}  {r['commit'] or '(uncommitted)'}  {r['author']}  "
                         f"{r['age_days'] if r['age_days'] is not None else '-'}d")
        else:
            lines.append(f"    {r['path']}:{r['line']}  ! {r['error']}")
    lines += [f"  note: {n}" for n in report["notes"]]
    return "\n".join(lines)


def cmd_blame(args: argparse.Namespace) -> int:
    from ariadne.cli import _config

    cfg = _config(args)
    opts = options(cfg)
    rev = args.rev if args.rev is not None else str(opts["rev"])
    if args.working_tree:
        rev = None
    elif not rev or rev.startswith("-") or not _REV_RE.match(rev):
        raise ValueError(f"--rev must be a git revision such as HEAD or a sha, got {rev!r}")
    top = int(opts["top"]) if args.top is None else args.top
    if top < 0:
        raise ValueError("--top must be >= 0")
    report = build_report(cfg, args.run, args.repo, rev=rev, now=parse_now(args.now),
                          statuses=list(args.status or []), opts=opts)
    if args.anonymize:
        anonymize(report)
    report = truncate(report, top)
    if args.format == "md":
        text = to_markdown(report)
    elif args.format == "text":
        text = to_text(report)
    else:
        text = json.dumps(report, indent=2, default=str)
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir():
            raise ValueError(f"--out must be a file path, not the directory {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("blame", help="read-only git blame of a run's site lines: author, commit, age, aggregated")
    p.add_argument("--run", type=Path, required=True, help="run dir whose sites.json is blamed (read-only)")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the repo recorded in --run)")
    p.add_argument("--rev", default=None, help="revision to blame (default HEAD)")
    p.add_argument("--working-tree", action="store_true", help="blame the working tree instead of --rev")
    p.add_argument("--now", default=None, help="reference date for ages, YYYY-MM-DD (default: --rev commit time)")
    p.add_argument("--status", action="append", default=None, metavar="STATUS",
                   help="only sites with this status (repeatable; e.g. skipped, applied)")
    p.add_argument("--anonymize", action="store_true", help="replace author names with author-N, drop e-mails")
    p.add_argument("--top", type=int, default=None, help="authors/commits listed (default 20; 0 = all)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_blame)
