"""Diffstat: ``git diff --stat`` for a run's ``diff.patch``, per file, per directory and per batch.

Usage::

    ariadne diffstat --run runs/offline-migrate-final                    # JSON on stdout
    ariadne diffstat --run RUN --format text --width 72                  # like `git diff --stat`
    ariadne diffstat --run RUN --format md --out /tmp/diffstat.md        # markdown tables
    ariadne diffstat --patch some.diff --plan runs/RUN/plan.json         # any unified diff (+ optional plan)

The unified diff is parsed in pure Python (``diff --git`` headers or bare ``---``/``+++`` pairs;
new, deleted, renamed and binary files; ``\\ No newline at end of file`` markers). Hunk bodies
are read by the line counts in their ``@@`` headers, so content lines that look like headers
(``--- x``) are counted correctly.

Reported:

* **files**     insertions/deletions/hunks/status per file and a ``+++---`` histogram bar
                scaled like git's to ``--width`` columns;
* **dirs**      the same summed per directory (``--depth`` path components; default: the full
                parent directory);
* **batches**   every changed line mapped to the plan batch whose edit produced it: an added
                line to an edit of the same file whose ``new_text`` contains it, a removed line to
                one whose ``old_text`` contains it, preferring kept batches and the edit nearest
                the hunk. Lines no edit explains are reported as ``(unattributed)``;
* **totals**    ``N files changed, X insertions(+), Y deletions(-)``.

Paths are redacted with the guard's secret redaction. The run is only read; ``--out`` is the sole
write. Config (``features.diffstat``, optional): ``width``, ``depth``.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import parent_dir as directory, redact_str as _clean

FEATURE = {
    "name": "diffstat",
    "summary": "git-style diffstat of a run's diff.patch: per file/dir/batch insertions and deletions, "
               "histogram bars, totals (text, JSON or markdown)",
    "commands": ["diffstat"],
}

DEFAULTS: dict[str, Any] = {"width": 80, "depth": 0}
FORMATS: tuple[str, ...] = ("json", "text", "md")
UNATTRIBUTED = "(unattributed)"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_GIT_RE = re.compile(r"^diff --git (?:\"?a/)?(.+?)\"? (?:\"?b/)?(.+?)\"?$")
# Tried first: with the a/ b/ prefixes present, a path containing spaces is split at " b/", not at its first space.
_GIT_PREFIXED_RE = re.compile(r"^diff --git \"?a/(.+?)\"? \"?b/(.+?)\"?$")
_MIN_GRAPH = 10


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    added: list[tuple[int, str]] = field(default_factory=list)     # (new line no, text)
    removed: list[tuple[int, str]] = field(default_factory=list)   # (old line no, text)


@dataclass
class FileDiff:
    path: str
    status: str = "modified"           # modified | added | deleted | renamed | binary
    old_path: str | None = None
    binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def insertions(self) -> int:
        return sum(len(h.added) for h in self.hunks)

    @property
    def deletions(self) -> int:
        return sum(len(h.removed) for h in self.hunks)


def _strip_prefix(path: str) -> str:
    path = path.strip().split("\t")[0].strip('"')
    return path[2:] if path[:2] in ("a/", "b/") else path


def _read_hunk(lines: list[str], i: int, hunk: Hunk) -> int:
    """Consume the body of ``hunk`` starting at ``lines[i]``; returns the next index."""
    old_left, new_left = hunk.old_len, hunk.new_len
    old_no, new_no = hunk.old_start, hunk.new_start
    while i < len(lines) and (old_left > 0 or new_left > 0):
        line = lines[i]
        tag, text = line[:1], line[1:]
        if tag == "+":
            hunk.added.append((new_no, text))
            new_no, new_left = new_no + 1, new_left - 1
        elif tag == "-":
            hunk.removed.append((old_no, text))
            old_no, old_left = old_no + 1, old_left - 1
        elif tag in (" ", ""):
            old_no, new_no, old_left, new_left = old_no + 1, new_no + 1, old_left - 1, new_left - 1
        elif tag != "\\":
            raise ValueError(f"malformed hunk line {i + 1}: {line[:80]!r}")
        i += 1
    while i < len(lines) and lines[i].startswith("\\"):  # trailing "\ No newline at end of file"
        i += 1
    return i


def parse_patch(text: str) -> list[FileDiff]:
    """Every file of a unified diff, in order. ValueError on a malformed hunk."""
    lines = text.splitlines()
    files: list[FileDiff] = []
    cur: FileDiff | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _GIT_PREFIXED_RE.match(line) or _GIT_RE.match(line)
        if m:
            cur = FileDiff(path=m.group(2))
            files.append(cur)
        elif line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old, new = _strip_prefix(line[4:]), _strip_prefix(lines[i + 1][4:])
            if cur is None or cur.hunks:
                cur = FileDiff(path=new if new != "/dev/null" else old)
                files.append(cur)
            if new != "/dev/null":
                cur.path = new
            if old == "/dev/null":
                cur.status = "added"
            elif new == "/dev/null":
                cur.status, cur.path = "deleted", old
            i += 2
            continue
        elif cur is not None and line.startswith("new file mode"):
            cur.status = "added"
        elif cur is not None and line.startswith("deleted file mode"):
            cur.status = "deleted"
        elif cur is not None and line.startswith("rename from "):
            cur.status, cur.old_path = "renamed", line[len("rename from "):]
        elif cur is not None and line.startswith("rename to "):
            cur.path = line[len("rename to "):]
        elif cur is not None and (line.startswith("Binary files ") or line == "GIT binary patch"):
            cur.binary = True
        elif line.startswith("@@"):
            hm = _HUNK_RE.match(line)
            if cur is None or not hm:
                raise ValueError(f"line {i + 1}: hunk header outside a file or malformed: {line[:80]!r}")
            a, b, c, d = hm.groups()
            hunk = Hunk(int(a), int(b) if b is not None else 1, int(c), int(d) if d is not None else 1)
            cur.hunks.append(hunk)
            i = _read_hunk(lines, i + 1, hunk)
            continue
        i += 1
    return files


def _edit_index(plan: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Per path: the plan's edits with their batch id/status and old/new line sets."""
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in plan.get("batches") or []:
        if not isinstance(b, dict):
            continue
        for e in b.get("edits") or []:
            if not isinstance(e, dict) or not e.get("path"):
                continue
            start = e.get("start_line")
            by_path[str(e["path"])].append({
                "batch": str(b.get("id") or "?"), "status": str(b.get("status") or "pending"),
                # unknown (0) unless a real int: a string/float/bool start_line must not crash the stats
                "start": start if isinstance(start, int) and not isinstance(start, bool) else 0,
                "old": {ln.strip() for ln in str(e.get("old_text") or "").splitlines()},
                "new": {ln.strip() for ln in str(e.get("new_text") or "").splitlines()},
            })
    return by_path


def _attribute(text: str, line_no: int, edits: list[dict[str, Any]], side: str) -> dict[str, Any] | None:
    key = text.strip()
    hits = [e for e in edits if key in e[side]]
    if not hits:
        return None
    return min(hits, key=lambda e: (e["status"] != "kept", abs(e["start"] - line_no)))


def batch_breakdown(files: list[FileDiff], plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Insertions/deletions per batch (plus ``(unattributed)``), in plan order."""
    edits = _edit_index(plan)
    order = [str(b.get("id")) for b in plan.get("batches") or [] if isinstance(b, dict)]
    status = {str(b.get("id")): str(b.get("status") or "pending") for b in plan.get("batches") or []
              if isinstance(b, dict)}
    rows: dict[str, dict[str, Any]] = {}

    def row(bid: str) -> dict[str, Any]:
        return rows.setdefault(bid, {"batch": bid, "status": status.get(bid), "insertions": 0, "deletions": 0,
                                     "files": set()})

    for f in files:
        cand = edits.get(f.path, []) or edits.get(f.old_path or "", [])
        for h in f.hunks:
            for side, items, key in (("new", h.added, "insertions"), ("old", h.removed, "deletions")):
                for line_no, text in items:
                    hit = _attribute(text, line_no, cand, side)
                    r = row(hit["batch"] if hit else UNATTRIBUTED)
                    r[key] += 1
                    r["files"].add(f.path)
    ranked = sorted(rows.values(), key=lambda r: (r["batch"] == UNATTRIBUTED,
                                                  order.index(r["batch"]) if r["batch"] in order else len(order)))
    return [{**r, "files": sorted(r["files"])} for r in ranked]


def summarise(files: list[FileDiff], plan: dict[str, Any] | None, *, depth: int = 0) -> dict[str, Any]:
    """Per-file, per-directory, per-batch and total counts of a parsed diff."""
    rows = [{"path": _clean(f.path), "old_path": _clean(f.old_path) if f.old_path else None, "status": f.status,
             "binary": f.binary, "hunks": len(f.hunks), "insertions": f.insertions, "deletions": f.deletions,
             "changes": f.insertions + f.deletions} for f in files]
    dirs: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = dirs.setdefault(directory(r["path"], depth), {"dir": directory(r["path"], depth), "files": 0,
                                                         "insertions": 0, "deletions": 0})
        d["files"] += 1
        d["insertions"] += r["insertions"]
        d["deletions"] += r["deletions"]
    totals = {"files": len(rows), "insertions": sum(r["insertions"] for r in rows),
              "deletions": sum(r["deletions"] for r in rows)}
    out: dict[str, Any] = {"files": rows, "dirs": sorted(dirs.values(), key=lambda d: d["dir"]), "totals": totals,
                           "summary": summary_line(totals), "batches": None}
    if plan is not None:
        out["batches"] = [{**b, "files": [_clean(p) for p in b["files"]]} for b in batch_breakdown(files, plan)]
    return out


def summary_line(totals: dict[str, int]) -> str:
    """git's ``N files changed, X insertions(+), Y deletions(-)``."""
    n, ins, dels = totals["files"], totals["insertions"], totals["deletions"]
    parts = [f"{n} file{'s' if n != 1 else ''} changed"]
    if ins or not dels:
        parts.append(f"{ins} insertion{'s' if ins != 1 else ''}(+)")
    if dels or not ins:
        parts.append(f"{dels} deletion{'s' if dels != 1 else ''}(-)")
    return ", ".join(parts)


def bar(ins: int, dels: int, max_change: int, graph_width: int) -> str:
    """git's scaled ``+++---`` bar: every non-zero side keeps at least one mark."""
    total = ins + dels
    if total == 0:
        return ""
    if max_change <= graph_width:
        return "+" * ins + "-" * dels

    def scale(n: int) -> int:
        return 0 if n == 0 else 1 + (n * (graph_width - 1)) // max_change

    width = scale(total)
    plus = scale(ins)
    if dels and plus >= width:
        plus = width - 1
    return "+" * plus + "-" * max(width - plus, 1 if dels else 0)


def _stat_lines(rows: list[tuple[str, int, int, str]], width: int) -> list[str]:
    """``name | N +++---`` rows (name, insertions, deletions, override text for binaries)."""
    if not rows:
        return []
    name_w = max(len(n) for n, *_ in rows)
    num_w = max(len(str(i + d)) for _, i, d, _ in rows)
    graph_w = max(width - name_w - num_w - 4, _MIN_GRAPH)
    max_change = max(i + d for _, i, d, _ in rows)
    out = []
    for name, ins, dels, special in rows:
        tail = special or f"{ins + dels:>{num_w}} {bar(ins, dels, max_change, graph_w)}".rstrip()
        out.append(f" {name:<{name_w}} | {tail}")
    return out


def render_text(stats: dict[str, Any], width: int) -> str:
    files = [(f["path"] if not f["old_path"] else f"{f['old_path']} => {f['path']}", f["insertions"],
              f["deletions"], "Bin" if f["binary"] and not f["changes"] else "") for f in stats["files"]]
    out = _stat_lines(files, width) + [" " + stats["summary"]]
    if len(stats["dirs"]) > 1:
        out += ["", "By directory:"] + _stat_lines(
            [(d["dir"] + "/", d["insertions"], d["deletions"], "") for d in stats["dirs"]], width)
    if stats["batches"]:
        out += ["", "By batch:"] + _stat_lines(
            [(f"{b['batch']} [{b['status'] or '-'}]" if b["batch"] != UNATTRIBUTED else UNATTRIBUTED,
              b["insertions"], b["deletions"], "") for b in stats["batches"]], width)
    return "\n".join(out) + "\n"


def _md_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("`", "'")


def render_md(stats: dict[str, Any]) -> str:
    out = ["## Diffstat", "", f"**{stats['summary']}**", "", "| File | Status | + | - | Hunks |",
           "|---|---|--:|--:|--:|"]
    out += [f"| `{_md_cell(f['path'])}` | {f['status']}{' (binary)' if f['binary'] else ''} | {f['insertions']} | "
            f"{f['deletions']} | {f['hunks']} |" for f in stats["files"]]
    out += ["", "### By directory", "", "| Directory | Files | + | - |", "|---|--:|--:|--:|"]
    out += [f"| `{_md_cell(d['dir'])}` | {d['files']} | {d['insertions']} | {d['deletions']} |" for d in stats["dirs"]]
    if stats["batches"]:
        out += ["", "### By batch", "", "| Batch | Status | + | - | Files |", "|---|---|--:|--:|---|"]
        out += [f"| {_md_cell(b['batch'])} | {b['status'] or '-'} | {b['insertions']} | {b['deletions']} | "
                f"{', '.join(f'`{_md_cell(p)}`' for p in b['files'])} |" for b in stats["batches"]]
    return "\n".join(out) + "\n"


def _inputs(args: argparse.Namespace) -> tuple[str, dict[str, Any] | None, str]:
    """(patch text, plan dict or None, source label) from ``--run`` or ``--patch``/``--plan``."""
    if bool(args.run) == bool(args.patch):
        raise ValueError("give exactly one of --run or --patch")
    if args.run:
        run = args.run.expanduser()
        if not run.is_dir():
            raise ValueError(f"run directory not found: {run}")
        patch_path = run / "diff.patch"
        if not patch_path.is_file():
            raise ValueError(f"{run} has no diff.patch (a dry run makes none)")
        plan_path = args.plan or (run / "plan.json")
    else:
        patch_path, plan_path = args.patch.expanduser(), args.plan
        if not patch_path.is_file():
            raise ValueError(f"patch file not found: {patch_path}")
    plan = None
    if plan_path is not None and Path(plan_path).is_file():
        try:
            plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{plan_path} is not valid JSON: {e}") from e
        if not isinstance(plan, dict):
            raise ValueError(f"{plan_path} must hold a plan object")
    elif args.plan is not None:
        raise ValueError(f"plan file not found: {args.plan}")
    return patch_path.read_text(encoding="utf-8", errors="replace"), plan, str(patch_path)


def cmd_diffstat(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "diffstat", DEFAULTS)
    width = int(args.width if args.width is not None else conf["width"])
    depth = int(args.depth if args.depth is not None else conf["depth"])
    if width < 20:
        raise ValueError("--width must be >= 20")
    if depth < 0:
        raise ValueError("--depth must be >= 0")
    text, plan, source = _inputs(args)
    stats = summarise(parse_patch(text), plan, depth=depth)
    if args.format == "text":
        rendered = render_text(stats, width)
    elif args.format == "md":
        rendered = render_md(stats)
    else:
        rendered = json.dumps({"patch": source, **stats}, indent=2) + "\n"
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir() or out.name in ("diff.patch", "plan.json"):
            raise ValueError(f"--out must be a new file path, not {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        _emit({"out": str(out), "format": args.format, "summary": stats["summary"]})
    else:
        print(rendered, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("diffstat", help="git-style diffstat of a run's diff.patch (per file, dir and batch)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, default=None, help="run directory with diff.patch (+ plan.json), read-only")
    p.add_argument("--patch", type=Path, default=None, help="any unified diff file instead of --run")
    p.add_argument("--plan", type=Path, default=None, help="plan.json for the per-batch breakdown (default: the run's)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--width", type=int, default=None, help="total line width for text bars (default: config, 80)")
    p.add_argument("--depth", type=int, default=None,
                   help="directory depth for the per-dir rollup (0 = full parent dir; default: config, 0)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_diffstat)
