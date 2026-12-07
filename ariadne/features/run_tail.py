"""Pretty-print (and follow) a run's events.jsonl.

Usage::

    ariadne tail --run runs/offline-migrate-final              # every event, one line each
    ariadne tail --run RUN -n 20                               # the last 20 (after filters)
    ariadne tail --run RUN --stage act --kind act.batch --kind act.tests
    ariadne tail --run RUN --grep 'rolled_back|failed' --since-s 60 --color
    ariadne tail --run RUN --raw | jq .                        # filtered JSON lines (redacted)
    ariadne tail --run RUN --follow --max-wait 600             # keep printing new events

A line looks like::

    +   12.345s  [act]      act.batch.rolled_back  batch=b02 stage=tests reason=...

i.e. the offset from the first event, the pipeline stage the event happened in (tracked
from ``pipeline.stage.start`` / ``pipeline.stage`` pairs), the event name and its fields.

Filters (all combine with AND): ``--stage S`` events inside stage S (repeatable);
``--kind K`` events named K or starting with ``K.`` (repeatable); ``--grep RE``
case-insensitive regex over the event's JSON; ``--since-s N`` events at least N seconds
after the first event. ``-n N`` keeps the last N matching events of what is already in the
file. ``--follow`` then polls the file every ``--interval`` seconds and prints new matching
events; it stops when ``pipeline.done`` is logged, after ``--max-wait`` seconds (if given)
or on Ctrl-C. A file that does not exist yet is waited for in ``--follow`` mode.

Output is plain text (``--color`` adds ANSI colours) or, with ``--raw``, the JSON lines.
Every printed value goes through the guard's secret redactor. Malformed lines are skipped
and counted on stderr. Exit codes: 0 ok, 2 bad input.
Config (``features.tail``, optional): ``interval_s`` (0.5), ``value_chars`` (120).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

FEATURE = {
    "name": "tail",
    "summary": "pretty-print / follow a run's events.jsonl with stage, kind, grep and time filters (--raw JSON)",
    "commands": ["tail"],
}

DEFAULTS: dict[str, Any] = {"interval_s": 0.5, "value_chars": 120}

_RESET = "\x1b[0m"
_COLORS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(rolled_back|blocked|error|failed|conflict)"), "\x1b[31m"),
    (re.compile(r"(kept|pipeline\.done|applied)"), "\x1b[32m"),
    (re.compile(r"(skipped|degraded|rejected|fallback)"), "\x1b[33m"),
    (re.compile(r"^pipeline\."), "\x1b[1;36m"),
    (re.compile(r"^(act|guard)\."), "\x1b[35m"),
    (re.compile(r"^sie\."), "\x1b[34m"),
)
_DIM = "\x1b[2m"


@dataclass
class Filters:
    stages: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()
    grep: re.Pattern[str] | None = None
    since_s: float | None = None


@dataclass
class Tracker:
    """Running state across events: the first timestamp and the current pipeline stage."""
    t0: float | None = None
    stage: str | None = None
    bad_lines: int = 0
    done: bool = False

    def annotate(self, ev: dict[str, Any]) -> tuple[float, str | None]:
        """(offset seconds, stage) of ``ev``; updates the current stage."""
        ts = ev.get("ts")
        ts = float(ts) if isinstance(ts, (int, float)) and not isinstance(ts, bool) else None
        if ts is not None and self.t0 is None:
            self.t0 = ts
        offset = 0.0 if ts is None or self.t0 is None else ts - self.t0
        name = ev["event"]
        if name == "pipeline.stage.start":
            self.stage = ev.get("stage") if isinstance(ev.get("stage"), str) else None
            stage = self.stage
        elif name == "pipeline.stage":
            stage = ev.get("stage") if isinstance(ev.get("stage"), str) else self.stage
            self.stage = None
        else:
            stage = self.stage
        if name == "pipeline.done":
            self.done = True
        return offset, stage


@dataclass
class Entry:
    event: dict[str, Any]
    offset: float
    stage: str | None
    raw: str = field(repr=False, default="")


def parse_line(line: str, tracker: Tracker) -> dict[str, Any] | None:
    """The event in ``line`` or None (blank, malformed or without a string ``event``)."""
    if not line.strip():
        return None
    try:
        rec = json.loads(line)
    except json.JSONDecodeError:
        tracker.bad_lines += 1
        return None
    if not isinstance(rec, dict) or not isinstance(rec.get("event"), str):
        tracker.bad_lines += 1
        return None
    return rec


def matches(entry: Entry, f: Filters) -> bool:
    name = entry.event["event"]
    if f.stages and entry.stage not in f.stages:
        return False
    if f.kinds and not any(name == k or name.startswith(k + ".") for k in f.kinds):
        return False
    if f.since_s is not None and entry.offset < f.since_s:
        return False
    return f.grep is None or bool(f.grep.search(entry.raw))


def entries(lines: Iterator[str], tracker: Tracker) -> Iterator[Entry]:
    for line in lines:
        ev = parse_line(line, tracker)
        if ev is None:
            continue
        offset, stage = tracker.annotate(ev)
        yield Entry(ev, offset, stage, json.dumps(ev, default=str))


def _value(v: Any, limit: int) -> str:
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    s = " ".join(s.split())
    if isinstance(v, str) and (not s or " " in s or "=" in s):
        s = json.dumps(s)
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _paint(name: str) -> str:
    for pat, code in _COLORS:
        if pat.search(name):
            return code
    return ""


def format_entry(entry: Entry, *, color: bool = False, value_chars: int = 120) -> str:
    """One redacted display line for ``entry``."""
    from ariadne.guard.policy import redact

    name = entry.event["event"]
    fields = " ".join(f"{k}={_value(v, value_chars)}" for k, v in entry.event.items() if k not in ("ts", "event"))
    head = f"+{entry.offset:>9.3f}s"
    stage = f"[{entry.stage or '-'}]".ljust(11)
    if color:
        code = _paint(name)
        line = f"{_DIM}{head}{_RESET}  {_DIM}{stage}{_RESET} {code}{name}{_RESET if code else ''}"
    else:
        line = f"{head}  {stage} {name}"
    return redact(f"{line}  {fields}".rstrip())


def format_raw(entry: Entry) -> str:
    from ariadne.guard.policy import redact

    return redact(entry.raw)


class Follower:
    """Incremental reader of a growing JSONL file; keeps partial last lines for the next poll."""

    def __init__(self, path: Path):
        self.path = path
        self.pos = 0
        self.partial = ""

    def read_new(self, *, final: bool = False) -> list[str]:
        """Complete new lines since the last call (``final`` also returns an unterminated tail)."""
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return []
        if size < self.pos:  # truncated or replaced: start over
            self.pos, self.partial = 0, ""
        with self.path.open("rb") as f:
            f.seek(self.pos)
            chunk = f.read()
        self.pos += len(chunk)
        text = self.partial + chunk.decode("utf-8", errors="replace")
        lines = text.split("\n")
        self.partial = lines.pop()
        if final and self.partial:
            lines.append(self.partial)
            self.partial = ""
        return lines


def events_file(run: Path) -> Path:
    """``run/events.jsonl`` for a directory, else ``run`` itself."""
    return run / "events.jsonl" if run.is_dir() else run


@dataclass
class Options:
    filters: Filters
    last: int | None = None
    follow: bool = False
    max_wait: float | None = None
    interval: float = 0.5
    raw: bool = False
    color: bool = False
    value_chars: int = 120


def tail(path: Path, opts: Options, out: TextIO, *, sleep: Callable[[float], None] = time.sleep,
         clock: Callable[[], float] = time.monotonic) -> Tracker:
    """Print the matching events of ``path`` to ``out`` (and follow it); returns the tracker."""
    tracker = Tracker()
    reader = Follower(path)

    def emit(batch: list[Entry]) -> None:
        for e in batch:
            out.write((format_raw(e) if opts.raw else
                       format_entry(e, color=opts.color, value_chars=opts.value_chars)) + "\n")
        out.flush()

    existing = list(entries(iter(reader.read_new(final=not opts.follow)), tracker))
    selected = [e for e in existing if matches(e, opts.filters)]
    if opts.last is not None:
        selected = list(deque(selected, maxlen=opts.last)) if opts.last else []
    emit(selected)
    if not opts.follow:
        return tracker
    started = clock()
    while not tracker.done:
        if opts.max_wait is not None and clock() - started >= opts.max_wait:
            break
        sleep(opts.interval)
        new = list(entries(iter(reader.read_new()), tracker))
        emit([e for e in new if matches(e, opts.filters)])
    emit([e for e in entries(iter(reader.read_new(final=True)), tracker) if matches(e, opts.filters)])
    return tracker


def _options(args: argparse.Namespace, fc: dict[str, Any]) -> Options:
    if args.n is not None and args.n < 0:
        raise ValueError("-n must be >= 0")
    if args.since_s is not None and args.since_s < 0:
        raise ValueError("--since-s must be >= 0")
    if args.max_wait is not None and args.max_wait < 0:
        raise ValueError("--max-wait must be >= 0")
    if args.max_wait is not None and not args.follow:
        raise ValueError("--max-wait only applies with --follow")
    interval = float(args.interval if args.interval is not None else fc["interval_s"])
    if interval <= 0:
        raise ValueError("--interval must be > 0")
    try:
        grep = re.compile(args.grep, re.I) if args.grep else None
    except re.error as e:
        raise ValueError(f"--grep {args.grep!r} is not a valid regex: {e}") from e
    return Options(filters=Filters(tuple(args.stage or ()), tuple(args.kind or ()), grep, args.since_s),
                   last=args.n, follow=args.follow, max_wait=args.max_wait, interval=interval,
                   raw=args.raw, color=args.color, value_chars=max(16, int(fc["value_chars"])))


def cmd_tail(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.pipeline import resolve_path

    fc = feature_config(_config(args), "tail", DEFAULTS)
    opts = _options(args, fc)
    run = args.run.expanduser()
    if not run.exists() and not args.follow:
        run = resolve_path(args.run)
    path = events_file(run)
    if not opts.follow and not path.is_file():
        raise OSError(f"no events.jsonl found at {path}")
    if path.exists() and not path.is_file():
        raise OSError(f"{path} is not a file")
    try:
        tracker = tail(path, opts, sys.stdout)
    except BrokenPipeError:  # e.g. piped into `head`
        return 0
    if tracker.bad_lines:
        print(f"ariadne tail: skipped {tracker.bad_lines} malformed line(s)", file=sys.stderr)
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("tail", help="pretty-print or follow a run's events.jsonl (filters, -n, --follow, --raw)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--run", type=Path, required=True, help="run directory or an events.jsonl file")
    p.add_argument("--stage", action="append", metavar="S", help="only events inside pipeline stage S (repeatable)")
    p.add_argument("--kind", action="append", metavar="K",
                   help="only events named K or K.* , e.g. act.batch or sie (repeatable)")
    p.add_argument("--grep", default=None, metavar="RE", help="only events whose JSON matches RE (case-insensitive)")
    p.add_argument("--since-s", type=float, default=None, metavar="N",
                   help="only events at least N seconds after the first event")
    p.add_argument("-n", type=int, default=None, metavar="N", help="only the last N matching events already logged")
    p.add_argument("--follow", "-f", action="store_true", help="keep polling for new events until pipeline.done")
    p.add_argument("--max-wait", type=float, default=None, metavar="S", help="with --follow: stop after S seconds")
    p.add_argument("--interval", type=float, default=None, metavar="S", help="--follow poll interval (default 0.5)")
    p.add_argument("--raw", action="store_true", help="print the matching JSON lines (redacted) instead of text")
    p.add_argument("--color", action="store_true", help="ANSI colours (plain by default)")
    p.set_defaults(func=cmd_tail)
