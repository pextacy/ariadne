"""Watch mode: re-scan a repo for source-API residue whenever its Python files change.

Usage::

    ariadne watch --repo path/to/repo --spec specs/requests-to-httpx.json        # until Ctrl-C
    ariadne watch --run runs/<run>                     # repo and spec taken from the run
    ariadne watch --repo R --spec S --interval 1 --max-iterations 30 --format text
    ariadne watch --repo R --spec S --once --state /tmp/residue.state   # one scan, diff vs last time

The repo's ``.py`` files are polled by ``(mtime_ns, size)`` (stdlib only, no inotify). On the
first scan every reference to the spec's ``source_api`` is found with the ``residue`` feature's
AST scanner; after that only changed or new files are re-scanned, and only the difference is
printed: **new** references (added since the last scan) and **resolved** ones (gone). References
are compared by (file, kind, symbol, source text), so edits that only shift lines do not count
as changes. A file that stops parsing mid-edit keeps its previous references until it parses
again (it is reported under ``parse_errors``).

Output is JSON lines (one object per event: ``baseline``, ``change``, ``stopped``), or
``--format text``. ``--max-iterations N`` stops after N polls (0 = only the baseline), ``--once``
is the same as ``--max-iterations 0``. With ``--state FILE`` the reference counts are saved after
every scan and the first scan is diffed against the saved state, so repeated ``--once`` runs
report what changed between invocations. ``--state`` is the only file the command writes.

Config (``features.watch``, all optional): ``interval`` (seconds, default 2), ``exclude_dirs``
(added to the standard excludes), ``max_items`` (references listed per event, default 200).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "watch",
    "summary": "poll a repo's Python files and re-run the residue scan on change, printing only new and "
               "resolved source_api references (JSON lines or text)",
    "commands": ["watch"],
}

DEFAULTS: dict[str, Any] = {"interval": 2.0, "exclude_dirs": [], "max_items": 200}
STATE_VERSION = 1

Key = tuple[str, str, str, str]  # (path, kind, symbol, text)


class Watcher:
    """Incremental residue scanner over one repo."""

    def __init__(self, repo: Path, entries: list[str], exclude_dirs: list[str]):
        from ariadne.eval.groundtruth import DEFAULT_EXCLUDE_DIRS

        if not entries:
            raise ValueError("the spec has an empty source_api")
        self.repo = repo
        self.entries = entries
        self.exclude = set(DEFAULT_EXCLUDE_DIRS) | set(exclude_dirs)
        self.stats: dict[str, tuple[int, int]] = {}
        self.counts: dict[str, Counter[Key]] = {}
        self.rows: dict[Key, dict[str, Any]] = {}
        self.parse_errors: dict[str, str] = {}

    def snapshot(self) -> dict[str, tuple[int, int]]:
        """{repo-relative path: (mtime_ns, size)} of every Python file."""
        from ariadne.eval.groundtruth import _iter_py_files

        out: dict[str, tuple[int, int]] = {}
        for path in _iter_py_files(self.repo, self.exclude):
            try:
                st = path.stat()
            except OSError:  # deleted between listing and stat
                continue
            out[path.relative_to(self.repo).as_posix()] = (st.st_mtime_ns, st.st_size)
        return out

    def _scan_file(self, rel: str) -> Counter[Key] | None:
        """Reference counts of one file; None (and a parse error) when it cannot be scanned."""
        from ariadne.eval.groundtruth import _read_source
        from ariadne.features._residue_scan_ast import scan_source
        from ariadne.guard.policy import redact

        try:
            refs = scan_source(_read_source(self.repo / rel), rel, self.entries)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            self.parse_errors[rel] = f"{type(e).__name__}: {e}"
            return None
        self.parse_errors.pop(rel, None)
        counts: Counter[Key] = Counter()
        for r in refs:
            key = (r.path, r.kind, r.symbol, redact(r.text))  # keys go to --state on disk: no raw secrets
            counts[key] += 1
            self.rows[key] = {"path": r.path, "line": r.line, "kind": r.kind, "category": r.category,
                              "symbol": r.symbol, "text": r.text}
        return counts

    def total(self) -> Counter[Key]:
        out: Counter[Key] = Counter()
        for c in self.counts.values():
            out.update(c)
        return out

    def update(self) -> dict[str, list[str]]:
        """Re-scan changed files; returns {"changed", "added", "removed"} repo-relative paths."""
        snap = self.snapshot()
        added = sorted(set(snap) - set(self.stats))
        removed = sorted(set(self.stats) - set(snap))
        changed = sorted(p for p in set(snap) & set(self.stats) if snap[p] != self.stats[p])
        for rel in added + changed:
            counts = self._scan_file(rel)
            if counts is not None:
                self.counts[rel] = counts
        for rel in removed:
            self.counts.pop(rel, None)
            self.parse_errors.pop(rel, None)
        self.stats = snap
        return {"changed": changed, "added": added, "removed": removed}


def diff_counts(before: Counter[Key], after: Counter[Key]) -> tuple[list[Key], list[Key]]:
    """(new keys, resolved keys), each repeated by how many occurrences appeared / vanished."""
    new: list[Key] = []
    resolved: list[Key] = []
    for key in sorted(set(before) | set(after)):
        delta = after[key] - before[key]
        (new if delta > 0 else resolved).extend([key] * abs(delta))
    return new, resolved


def _row(watcher: Watcher, key: Key) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    row = dict(watcher.rows.get(key) or {"path": key[0], "line": None, "kind": key[1], "category": None,
                                          "symbol": key[2], "text": key[3]})
    row["text"] = redact(str(row["text"]))[:200]
    return row


def _by_category(watcher: Watcher, counts: Counter[Key]) -> dict[str, int]:
    out: Counter[str] = Counter()
    for key, n in counts.items():
        out[str((watcher.rows.get(key) or {}).get("category") or "unknown")] += n
    return dict(sorted(out.items()))


def load_state(path: Path | None) -> Counter[Key] | None:
    """Counts saved by a previous run, or None (no ``--state``, or the file does not exist yet)."""
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != STATE_VERSION:
            raise ValueError("unknown version")
        return Counter({tuple(item["key"]): int(item["n"]) for item in data["refs"]})  # type: ignore[misc]
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, ValueError) as e:
        raise ValueError(f"--state {path} is not a watch state file: {type(e).__name__}: {e}") from e


def save_state(path: Path, counts: Counter[Key], repo: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": STATE_VERSION, "repo": str(repo),
            "refs": [{"key": list(k), "n": n} for k, n in sorted(counts.items())]}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _event(watcher: Watcher, kind: str, iteration: int, before: Counter[Key] | None, after: Counter[Key],
           files: dict[str, list[str]] | None, max_items: int) -> dict[str, Any]:
    ev: dict[str, Any] = {"event": kind, "iteration": iteration, "ts": round(time.time(), 3),
                          "total": sum(after.values()), "by_category": _by_category(watcher, after)}
    if files is not None:
        ev.update(files)
    if before is not None:
        new, resolved = diff_counts(before, after)
        ev.update(n_new=len(new), n_resolved=len(resolved),
                  new=[_row(watcher, k) for k in new[:max_items]],
                  resolved=[_row(watcher, k) for k in resolved[:max_items]])
    if kind == "baseline":
        ev.update(files_scanned=len(watcher.stats), files_with_refs=sum(1 for c in watcher.counts.values() if c))
    ev["parse_errors"] = sorted(watcher.parse_errors)
    return ev


def run_watch(watcher: Watcher, emit: Callable[[dict[str, Any]], None], *, interval: float,
              max_iterations: int | None, max_items: int, state: Path | None = None,
              sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Baseline scan, then poll until ``max_iterations`` polls (None: until interrupted).

    Emits ``baseline`` (with new/resolved against ``state`` when saved), one ``change`` per poll with a
    difference, and a final ``stopped`` event, which is also returned.
    """
    previous = load_state(state)
    watcher.update()
    current = watcher.total()
    first = _event(watcher, "baseline", 0, previous, current, None, max_items)
    emit(first)
    start_total = previous if previous is not None else current
    if state is not None:
        save_state(state, current, watcher.repo)
    iteration = 0
    try:
        while max_iterations is None or iteration < max_iterations:
            sleep(interval)
            iteration += 1
            files = watcher.update()
            if not any(files.values()):
                continue
            after = watcher.total()
            if after != current or watcher.parse_errors:
                emit(_event(watcher, "change", iteration, current, after, files, max_items))
                if state is not None:
                    save_state(state, after, watcher.repo)
            current = after
    except KeyboardInterrupt:
        pass
    new, resolved = diff_counts(start_total, current)
    stopped = {"event": "stopped", "iterations": iteration, "total": sum(current.values()),
               "net_new": len(new), "net_resolved": len(resolved)}
    emit(stopped)
    return stopped


def render_text(ev: dict[str, Any]) -> str:
    """One event as human-readable lines."""
    stamp = time.strftime("%H:%M:%S", time.localtime(ev.get("ts", time.time())))
    if ev["event"] == "stopped":
        return (f"stopped after {ev['iterations']} poll(s): {ev['total']} reference(s) left, "
                f"{ev['net_new']} new and {ev['net_resolved']} resolved overall")
    cats = ", ".join(f"{k} {v}" for k, v in ev["by_category"].items()) or "none"
    if ev["event"] == "baseline":
        lines = [f"[{stamp}] baseline: {ev['total']} reference(s) in {ev['files_with_refs']} of "
                 f"{ev['files_scanned']} file(s) ({cats})"]
        if "new" in ev:
            lines.append(f"  since the saved state: +{ev['n_new']} new, -{ev['n_resolved']} resolved")
    else:
        touched = len(ev.get("changed", [])) + len(ev.get("added", [])) + len(ev.get("removed", []))
        lines = [f"[{stamp}] {touched} file(s) changed: +{ev['n_new']} new, -{ev['n_resolved']} resolved, "
                 f"{ev['total']} left ({cats})"]
    lines += [f"  + {r['path']}:{r['line']} {r['kind']} {r['symbol']}: {r['text']}" for r in ev.get("new", [])]
    lines += [f"  - {r['path']} {r['kind']} {r['symbol']}: {r['text']}" for r in ev.get("resolved", [])]
    lines += [f"  ! cannot parse {p} (keeping its previous references)" for p in ev["parse_errors"]]
    return "\n".join(lines)


def _printer(fmt: str) -> Callable[[dict[str, Any]], None]:
    def emit(ev: dict[str, Any]) -> None:
        print(render_text(ev) if fmt == "text" else json.dumps(ev, default=str), flush=True)
    return emit


def cmd_watch(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features.residue_scan import resolve_repo, resolve_spec

    opts = feature_config(_config(args), "watch", DEFAULTS)
    interval = float(args.interval if args.interval is not None else opts["interval"])
    if interval < 0:
        raise ValueError("--interval must be >= 0")
    max_iter = 0 if args.once else args.max_iterations
    if max_iter is not None and max_iter < 0:
        raise ValueError("--max-iterations must be >= 0")
    run_dir = args.run.expanduser().resolve() if args.run else None
    if run_dir is not None and not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    spec = resolve_spec(args.spec, run_dir)
    repo = resolve_repo(args.repo, run_dir)
    entries = sorted({str(e).strip() for e in spec.source_api if str(e).strip()})
    watcher = Watcher(repo, entries, [*opts["exclude_dirs"], *(args.exclude_dir or [])])
    if args.format == "text":
        print(f"watching {repo} for {spec.id} ({len(entries)} source_api entries), every {interval:g}s",
              file=sys.stderr, flush=True)
    run_watch(watcher, _printer(args.format), interval=interval, max_iterations=max_iter,
              max_items=int(opts["max_items"]), state=args.state.expanduser() if args.state else None)
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("watch", help="poll a repo and print new/resolved source_api references whenever "
                                     "its Python files change")
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="repo to watch (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the spec in --run/plan.json)")
    p.add_argument("--run", type=Path, default=None, help="run dir to take the repo and spec from")
    p.add_argument("--interval", type=float, default=None, help="seconds between polls (default 2)")
    p.add_argument("--max-iterations", type=int, default=None, help="stop after this many polls (default: never)")
    p.add_argument("--once", action="store_true", help="scan once and exit (same as --max-iterations 0)")
    p.add_argument("--state", type=Path, default=None,
                   help="save reference counts here and diff the first scan against the saved state")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--format", choices=("json", "text"), default="json",
                   help="JSON lines (default) or human-readable text")
    p.set_defaults(func=cmd_watch)
