"""Housekeeping for the runs directory: list runs and index caches, then prune them safely.

``ariadne gc`` scans the run root (``report.out_dir``, override with ``--dir``) and the index
cache root (``index.cache_dir``, else ``<out_dir>/.index``; override with ``--cache-dir``) and
prints every run and every cached vector store with its size and age. Without a selector it
only lists. Selectors mark entries for deletion:

* ``--keep-last N``     keep the newest N runs of every spec, select the older ones;
* ``--older-than DAYS`` select runs that started more than DAYS days ago;
* ``--only-dry-runs``   restrict run selection to plan-only (dry) runs;
* ``--spec GLOB``       restrict run selection to specs matching a shell glob;
* ``--index-caches``    select orphaned index caches (the repo they were built from no
                        longer exists) and broken ones (no manifest);
* ``--include-unknown`` with ``--index-caches``: also select caches whose repo cannot be
                        identified from any run or ``--repo`` hint.

Run selectors combine with AND; ``--keep-last`` counts within the population left by
``--only-dry-runs`` / ``--spec`` (``--only-dry-runs --keep-last 2`` keeps the two newest dry
runs per spec). An index cache's repo is recovered by matching its ``<name>-<sha1>`` directory
name against the repo paths recorded in run summaries / event logs and any ``--repo`` hints.

Safety: the default is a dry run that prints what would go and the totals; ``--yes`` deletes.
Only directories strictly inside the configured out_dir are ever deleted (resolved paths plus
a parent check); symlinks are listed but never followed or removed, unrecognised directories
are never touched, and runs or caches modified within ``active_grace_s`` seconds (default one
hour) that look unfinished are protected because they may still be in use.

Usage::

    ariadne gc                                      # list runs + caches, sizes, ages (JSON)
    ariadne gc --format table
    ariadne gc --keep-last 3                        # dry run: what would be pruned
    ariadne gc --older-than 14 --only-dry-runs --yes
    ariadne gc --index-caches --repo ~/src/myrepo --yes

Exit codes: 0 ok, 1 a deletion failed, 2 bad input.

Config (``features.gc`` in config/ariadne.json, all optional): ``active_grace_s`` (3600),
``format`` (``json`` | ``table``).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "gc",
    "summary": "list runs and index caches with sizes/ages; prune old/dry runs and orphaned caches (dry run by default)",
    "commands": ["gc"],
}

DEFAULTS: dict[str, Any] = {"active_grace_s": 3600, "format": "json"}

_DAY = 86400.0
_UNKNOWN_SPEC = "?"


@dataclass
class Entry:
    """One run directory or index cache as listed by ``ariadne gc``."""

    kind: str  # "run" | "index-cache" | "other"
    name: str
    path: str
    bytes: int = 0
    size: str = "0 B"
    files: int = 0
    date: str | None = None
    age_days: float | None = None
    action: str = "keep"  # keep | delete | deleted | protected | failed
    reason: str = ""
    spec: str | None = None
    dry_run: bool | None = None
    status: str | None = None
    repo: str | None = None
    ts: float | None = field(default=None, repr=False)
    mtime: float | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k not in ("ts", "mtime") and v is not None}


@dataclass
class Policy:
    """What to select for deletion."""

    keep_last: int | None = None
    older_than_days: float | None = None
    only_dry_runs: bool = False
    spec: str | None = None
    index_caches: bool = False
    include_unknown: bool = False
    active_grace_s: float = 3600.0

    @property
    def selects_runs(self) -> bool:
        return self.keep_last is not None or self.older_than_days is not None or self.only_dry_runs

    def validate(self) -> None:
        if self.keep_last is not None and self.keep_last < 0:
            raise ValueError(f"--keep-last must be >= 0, got {self.keep_last}")
        if self.older_than_days is not None and self.older_than_days < 0:
            raise ValueError(f"--older-than must be >= 0 days, got {self.older_than_days}")
        if self.active_grace_s < 0:
            raise ValueError(f"active_grace_s must be >= 0, got {self.active_grace_s}")
        if self.include_unknown and not self.index_caches:
            raise ValueError("--include-unknown only makes sense with --index-caches")


def _fill_size(entry: Entry, path: Path, now: float) -> None:
    from ariadne.features._gc_runs_fs import dir_stats, human_size

    stats = dir_stats(path)
    entry.bytes, entry.files, entry.size = stats.bytes, stats.files, human_size(stats.bytes)
    try:
        own = path.lstat().st_mtime
    except OSError:
        own = None
    known = [t for t in (own, stats.newest_mtime) if t is not None]
    entry.mtime = max(known) if known else None
    when = entry.ts if entry.ts is not None else entry.mtime
    if when is not None:
        entry.date = datetime.fromtimestamp(when).isoformat(timespec="seconds")
        entry.age_days = round(max(0.0, now - when) / _DAY, 2)


def _recorded_repo(run_dir: Path) -> str | None:
    """Target repo path recorded by a run (summary.json, else the pipeline.start event)."""
    try:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8", errors="replace"))
        if isinstance(summary, dict) and isinstance(summary.get("repo"), str):
            return summary["repo"]
    except (OSError, json.JSONDecodeError):
        pass
    try:
        with (run_dir / "events.jsonl").open(encoding="utf-8", errors="replace") as f:
            for _, line in zip(range(50), f):
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and rec.get("event") == "pipeline.start" and isinstance(rec.get("repo"), str):
                    return rec["repo"]
    except OSError:
        pass
    return None


def scan_runs(root: Path, skip: Path | None, now: float) -> tuple[list[Entry], list[Entry], set[str]]:
    """(runs, other directories, repo paths recorded by runs) directly under ``root``."""
    from ariadne.features.runs_list import is_run_dir, read_run

    runs: list[Entry] = []
    others: list[Entry] = []
    repos: set[str] = set()
    for child in sorted(root.iterdir()):
        if skip is not None and child.resolve() == skip.resolve():
            continue
        if child.is_symlink():
            others.append(Entry("other", child.name, str(child), action="protected", reason="symlink (never followed)"))
            continue
        if not child.is_dir():
            continue
        if not is_run_dir(child):
            entry = Entry("other", child.name, str(child), action="protected", reason="not an Ariadne run")
            _fill_size(entry, child, now)
            others.append(entry)
            continue
        row = read_run(child)
        entry = Entry("run", child.name, str(child), spec=row.spec, dry_run=row.dry_run, status=row.status, ts=row.ts)
        entry.repo = _recorded_repo(child)
        if entry.repo:
            repos.add(entry.repo)
        _fill_size(entry, child, now)
        runs.append(entry)
    return runs, others, repos


def cache_name(repo: str | Path) -> str:
    """Directory name ``pipeline.index_dir`` uses for ``repo``: ``<name>-<sha1(abs path)[:10]>``."""
    p = Path(repo).expanduser().resolve()
    return f"{p.name}-{hashlib.sha1(str(p).encode()).hexdigest()[:10]}"


def _repo_lookup(repos: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in sorted(repos):
        try:
            out.setdefault(cache_name(r), str(Path(r).expanduser().resolve()))
        except (OSError, RuntimeError):
            continue
    return out


def _manifest(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((path / "manifest.json").read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def scan_caches(cache_root: Path, repos: set[str], now: float) -> list[Entry]:
    """Every vector-store cache under ``cache_root`` with its repo and status.

    status: ``live`` (repo exists), ``orphaned`` (repo gone), ``unknown`` (repo not
    identifiable), ``broken`` (no readable manifest).
    """
    if not cache_root.is_dir():
        return []
    lookup = _repo_lookup(repos)
    out: list[Entry] = []
    for child in sorted(cache_root.iterdir()):
        if child.is_symlink():
            out.append(Entry("index-cache", child.name, str(child), action="protected",
                             reason="symlink (never followed)"))
            continue
        if not child.is_dir():
            continue
        manifest = _manifest(child)
        saved = manifest.get("saved_at") if manifest else None
        entry = Entry("index-cache", child.name, str(child),
                      ts=float(saved) if isinstance(saved, (int, float)) and not isinstance(saved, bool) else None)
        entry.repo = lookup.get(child.name)
        if manifest is None:
            entry.status = "broken"
        elif entry.repo is None:
            entry.status = "unknown"
        else:
            entry.status = "live" if Path(entry.repo).is_dir() else "orphaned"
        _fill_size(entry, child, now)
        out.append(entry)
    return out


def _recently_active(entry: Entry, now: float, grace_s: float) -> bool:
    return entry.mtime is not None and now - entry.mtime < grace_s


def select_runs(runs: list[Entry], policy: Policy, now: float) -> None:
    """Set ``action``/``reason`` on every run according to ``policy`` (in place)."""
    if not policy.selects_runs:
        return
    pool = [r for r in runs if r.action == "keep"]
    if policy.spec:
        pool = [r for r in pool if r.spec and fnmatch.fnmatchcase(r.spec, policy.spec)]
    if policy.only_dry_runs:
        pool = [r for r in pool if r.dry_run is True]
    kept_newest = _newest_per_spec(pool, policy.keep_last) if policy.keep_last is not None else set()
    for r in pool:
        if id(r) in kept_newest:
            r.reason = f"among the newest {policy.keep_last} of spec {r.spec or _UNKNOWN_SPEC}"
            continue
        if policy.older_than_days is not None and (r.age_days is None or r.age_days <= policy.older_than_days):
            continue
        if r.status in ("incomplete", "broken") and _recently_active(r, now, policy.active_grace_s):
            r.action, r.reason = "protected", "unfinished and modified recently (may still be running)"
            continue
        r.action, r.reason = "delete", _run_reason(r, policy)


def _newest_per_spec(pool: list[Entry], n: int) -> set[int]:
    groups: dict[str, list[Entry]] = {}
    for r in pool:
        groups.setdefault(r.spec or _UNKNOWN_SPEC, []).append(r)
    keep: set[int] = set()
    for members in groups.values():
        members.sort(key=lambda e: (e.ts if e.ts is not None else e.mtime or 0.0, e.name), reverse=True)
        keep.update(id(e) for e in members[:n])
    return keep


def _run_reason(r: Entry, policy: Policy) -> str:
    parts = []
    if policy.keep_last is not None:
        parts.append(f"older than the newest {policy.keep_last} of spec {r.spec or _UNKNOWN_SPEC}")
    if policy.older_than_days is not None:
        parts.append(f"{r.age_days} days old (> {policy.older_than_days:g})")
    if policy.only_dry_runs:
        parts.append("dry run")
    return "; ".join(parts)


def select_caches(caches: list[Entry], policy: Policy, now: float) -> None:
    """Mark orphaned/broken (and with ``include_unknown`` unidentified) caches for deletion."""
    if not policy.index_caches:
        return
    wanted = {"orphaned": "repo {repo} no longer exists", "broken": "no readable manifest (unusable cache)"}
    if policy.include_unknown:
        wanted["unknown"] = "repo not identifiable from any run or --repo hint"
    for c in caches:
        if c.action != "keep" or c.status not in wanted:
            continue
        if c.status != "orphaned" and _recently_active(c, now, policy.active_grace_s):
            c.action, c.reason = "protected", "modified recently (may still be being written)"
            continue
        c.action, c.reason = "delete", wanted[c.status].format(repo=c.repo)


def protect_outside(entries: list[Entry], out_root: Path) -> None:
    """Never delete anything that is not strictly inside ``out_root`` (e.g. an external cache_dir)."""
    from ariadne.features._gc_runs_fs import deletion_refusal

    for e in entries:
        if e.action == "delete":
            refusal = deletion_refusal(Path(e.path), out_root)
            if refusal:
                e.action, e.reason = "protected", f"{refusal}; only directories inside out_dir are deleted"


def apply(entries: list[Entry], out_root: Path) -> list[str]:
    """Delete every entry marked ``delete``; returns error messages (entries become failed/deleted)."""
    from ariadne.features._gc_runs_fs import safe_rmtree

    errors: list[str] = []
    for e in entries:
        if e.action != "delete":
            continue
        try:
            safe_rmtree(Path(e.path), out_root)
        except OSError as exc:
            e.action, e.reason = "failed", f"{type(exc).__name__}: {exc}"
            errors.append(f"{e.path}: {exc}")
        else:
            e.action = "deleted"
    return errors


def totals(entries: list[Entry]) -> dict[str, Any]:
    from ariadne.features._gc_runs_fs import human_size

    def block(items: list[Entry]) -> dict[str, Any]:
        n = sum(e.bytes for e in items)
        return {"count": len(items), "bytes": n, "size": human_size(n)}

    selected = [e for e in entries if e.action in ("delete", "deleted", "failed")]
    freed = [e for e in entries if e.action == "deleted"]
    out: dict[str, Any] = {}
    for kind in ("run", "index-cache", "other"):
        out[kind] = {"all": block([e for e in entries if e.kind == kind]),
                     "selected": block([e for e in selected if e.kind == kind]),
                     "freed": block([e for e in freed if e.kind == kind])}
    sel, fr = block(selected), block(freed)
    out.update(selected_bytes=sel["bytes"], selected_size=sel["size"], freed_bytes=fr["bytes"], freed_size=fr["size"])
    return out


_TABLE_COLS: tuple[tuple[str, str], ...] = (("kind", "KIND"), ("name", "NAME"), ("spec", "SPEC"),
                                             ("status", "STATUS"), ("size", "SIZE"), ("age_days", "AGE_D"),
                                             ("action", "ACTION"), ("reason", "REASON"))


def to_table(report: dict[str, Any]) -> str:
    rows = [*report["runs"], *report["index_caches"], *report["other"]]
    header = [t for _, t in _TABLE_COLS]
    body = [[_cell(r, c) for c, _ in _TABLE_COLS] for r in rows]
    widths = [max(len(x) for x in col) for col in zip(header, *body)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()
             for cells in (header, ["-" * w for w in widths], *body)]
    t = report["totals"]
    verb = "would free" if report["dry_run"] else "freed"
    amount = t["selected_size"] if report["dry_run"] else t["freed_size"]
    lines.append(f"{len(rows)} entr(ies) under {report['root']}; {verb} {amount}"
                 + (" (dry run, pass --yes to delete)" if report["dry_run"] else ""))
    return "\n".join(lines)


def _cell(row: dict[str, Any], col: str) -> str:
    value = row.get(col)
    if value is None or value == "":
        return "-"
    text = str(value).replace("\n", " ")
    return text if len(text) <= 70 else text[:67] + "..."


def build_report(out_root: Path, cache_root: Path, policy: Policy, *, repo_hints: list[Path], yes: bool,
                 now: float | None = None) -> dict[str, Any]:
    """Scan, select and (with ``yes``) delete; returns the JSON report."""
    policy.validate()
    now = time.time() if now is None else now
    out_root = out_root.expanduser()
    if not out_root.is_dir():
        raise OSError(f"run directory root {out_root} does not exist or is not a directory")
    out_root = out_root.resolve()
    cache_root = cache_root.expanduser().resolve()
    runs, others, repos = scan_runs(out_root, cache_root, now)
    repos.update(str(h) for h in repo_hints)
    caches = scan_caches(cache_root, repos, now)
    select_runs(runs, policy, now)
    select_caches(caches, policy, now)
    entries = [*runs, *caches, *others]
    protect_outside(entries, out_root)
    errors = apply(entries, out_root) if yes else []
    return {
        "root": str(out_root), "cache_root": str(cache_root), "dry_run": not yes,
        "now": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
        "policy": {k: v for k, v in asdict(policy).items() if v not in (None, False)},
        "totals": totals(entries),
        "runs": [e.to_dict() for e in runs],
        "index_caches": [e.to_dict() for e in caches],
        "other": [e.to_dict() for e in others],
        "errors": errors,
    }


def _cache_root(args: argparse.Namespace, cfg: dict[str, Any], out_root: Path) -> Path:
    from ariadne.pipeline import DEFAULT_INDEX_DIR, resolve_path

    if args.cache_dir:
        return Path(args.cache_dir)
    if args.dir:
        return Path(args.dir) / DEFAULT_INDEX_DIR
    configured = (cfg.get("index") or {}).get("cache_dir")
    return resolve_path(configured) if configured else out_root / DEFAULT_INDEX_DIR


def cmd_gc(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    fc = feature_config(cfg, "gc", DEFAULTS)
    out_root = Path(args.dir) if args.dir else out_dir(cfg)
    fmt = args.format or str(fc.get("format") or "json")
    if fmt not in ("json", "table"):
        raise ValueError(f"format must be json or table, got {fmt!r}")
    try:
        grace = float(fc.get("active_grace_s", DEFAULTS["active_grace_s"]))
    except (TypeError, ValueError) as e:
        raise ValueError(f"features.gc.active_grace_s must be a number: {e}") from e
    policy = Policy(keep_last=args.keep_last, older_than_days=args.older_than, only_dry_runs=args.only_dry_runs,
                    spec=args.spec, index_caches=args.index_caches, include_unknown=args.include_unknown,
                    active_grace_s=grace)
    report = build_report(out_root, _cache_root(args, cfg, out_root), policy,
                          repo_hints=list(args.repo or []), yes=args.yes)
    if fmt == "table":
        print(redact(to_table(report)))
    else:
        _emit(json.loads(redact(json.dumps(report, default=str))))
    return 1 if report["errors"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("gc", help="list/prune run directories and index caches (dry run unless --yes)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--dir", type=Path, default=None, help="run root (default: config report.out_dir)")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="index cache root (default: index.cache_dir, else <run root>/.index)")
    p.add_argument("--keep-last", type=int, default=None, metavar="N", help="keep the newest N runs per spec")
    p.add_argument("--older-than", type=float, default=None, metavar="DAYS",
                   help="select runs started more than DAYS days ago")
    p.add_argument("--only-dry-runs", action="store_true", help="only select plan-only (dry) runs")
    p.add_argument("--spec", default=None, help="only select runs of this spec id (shell glob allowed)")
    p.add_argument("--index-caches", action="store_true",
                   help="select orphaned (repo gone) and broken index caches")
    p.add_argument("--include-unknown", action="store_true",
                   help="with --index-caches: also select caches whose repo cannot be identified")
    p.add_argument("--repo", type=Path, action="append", default=None,
                   help="extra repo path used to identify index caches (repeatable)")
    p.add_argument("--format", choices=("json", "table"), default=None, help="output format (default: json)")
    p.add_argument("--yes", action="store_true", help="actually delete (default: dry run)")
    p.set_defaults(func=cmd_gc)
