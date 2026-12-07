"""Render a plan.json's edits as a unified diff against a repo, in memory (the repo is only read).

Usage::

    ariadne plan-patch --run runs/RUN                          # repo from RUN/summary.json; prints the diff
    ariadne plan-patch --plan plan.json --repo path/to/clone --out /tmp/plan.patch
    ariadne plan-patch --run RUN --per-batch                   # one diff section per batch
    ariadne plan-patch --run RUN --batch b02,b03 --format json # structured: files, placements, problems
    ariadne plan-patch --run RUN --format text                 # placement summary only, no diff
    ariadne plan-patch --run RUN --no-snapshots                # diff against the repo as it is now

Edits are placed exactly the way ``ariadne apply`` places them (``_apply_plan_replay``): by
their ``old_text`` at the recorded line mapped through the batches landed before, then at the
recorded line as is, then (unless ``--no-anchor``) anywhere in the file where ``old_text``
occurs exactly once. A batch is all-or-nothing like in ``apply``: if any of its edits cannot
be placed (``stale`` = old_text not found, ``ambiguous``, ``missing-file``, ``bad-path``,
``conflict`` = overlapping edits) the whole batch is left out of the diff and reported, unless
``--partial`` renders its placeable edits anyway. Batches land in plan order, so the combined
diff is the repo before the plan -> after every batch that fits.

The starting content of each file is the repo (default: the ``repo`` in the run's
summary.json) overlaid, when the plan's directory has ``snapshots/``, with the earliest
pre-batch copy of each file (a finished run is rendered against the repo as it was before
the run; ``--no-snapshots`` uses the repo as it is now), as ``plan-check`` does.

``--per-batch`` renders each batch against the files as left by the batches before it; the
default is one combined diff. ``--batch`` / ``--status`` select batches (others are not
rendered and do not land). Output: the patch (default ``--format patch``; it can be fed to
``git apply``), ``json`` (patch + per-file stats + every placement + problems) or ``text``
(placement summary). ``--out FILE`` writes the patch to a file (never into a run directory)
and prints the JSON summary. Patch text passes through ``ariadne.guard.policy.redact``
unless ``--no-redact``. Exit 0 when every selected edit was placed, 1 when some were not,
2 on bad input. Config (``features.plan-patch``): ``context`` (3), ``anchor_search`` (true).
"""
from __future__ import annotations

import argparse
import difflib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ariadne.features import _plan_ops_io as io

FEATURE = {
    "name": "plan-patch",
    "summary": "render a plan.json's edits as a unified diff against a repo without touching it (per batch or "
               "combined); places edits like `apply` and reports edits whose old_text is not found",
    "commands": ["plan-patch"],
}

DEFAULTS: dict[str, Any] = {"context": 3, "anchor_search": True}
FORMATS = ("patch", "json", "text")
NO_EOL = "\\ No newline at end of file"


@dataclass
class Placement:
    """Where one edit of the plan lands (or why it does not)."""
    batch: str
    index: int
    edit: Any                                  # core.types.Edit as recorded
    placed: Any = None                         # relocated Edit, None when it cannot be placed
    how: str = ""                              # recorded | mapped | anchor | creation | stale | ambiguous | ...
    detail: str = ""
    rel: str = ""

    @property
    def ok(self) -> bool:
        return self.placed is not None

    def to_dict(self) -> dict[str, Any]:
        e = self.edit
        return {"batch": self.batch, "edit": self.index, "path": io.clean(e.path), "recorded_line": e.start_line,
                "line": self.placed.start_line if self.placed is not None else None, "how": self.how,
                "detail": io.clean(self.detail), "old_text": io.clean(e.old_text.split("\n")[0][:160])}


@dataclass
class BatchResult:
    id: str
    risk: str
    status: str
    placements: list[Placement] = field(default_factory=list)
    landed: bool = False
    files: list[str] = field(default_factory=list)
    patch: str = ""
    reason: str = ""


def locate(edit: Any, content: str | None, mapped: int, *, anchor_search: bool = True) -> tuple[Any, str, str]:
    """(placed edit or None, how, detail) -- mirrors ``RecordedEdits.locate`` on in-memory content."""
    from ariadne.features._apply_plan_replay import _matches_at, _occurrences, _old_lines

    creation = edit.old_text == "" and edit.start_line == 1 and edit.end_line == 0
    if content is None:
        if creation:
            return replace(edit), "creation", ""
        return None, "missing-file", f"{edit.path} does not exist"
    lines = _old_lines(content) if content else []  # split at \n only, exactly like apply's locate
    if edit.old_text == "":
        if 1 <= mapped <= len(lines) + 1:
            return (replace(edit, start_line=mapped, end_line=mapped - 1),
                    "mapped" if mapped != edit.start_line else "recorded", "")
        return None, "stale", f"insertion point {mapped} is outside the file"
    old = _old_lines(edit.old_text)
    for line, how in ((mapped, "mapped"), (edit.start_line, "recorded")):
        if _matches_at(lines, old, line):
            how = "recorded" if line == edit.start_line else how
            return replace(edit, start_line=line, end_line=line + len(old) - 1), how, ""
    found = _occurrences(lines, old) if anchor_search else []
    if len(found) == 1:
        return (replace(edit, start_line=found[0], end_line=found[0] + len(old) - 1), "anchor",
                f"moved from line {edit.start_line} to {found[0]}")
    if len(found) > 1:
        return None, "ambiguous", f"old_text occurs {len(found)} times and not at line {mapped}"
    return None, "stale", "old_text not found in the file"


def _diff_lines(text: str) -> list[str]:
    """Lines with their endings, broken at ``\n`` only, as git does (``splitlines`` would also break at
    form feeds and U+2028 and emit a bogus "No newline" marker mid-file)."""
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


_GIT_ESCAPES = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\t": "\\t", "\r": "\\r"}


def git_path(prefix: str, rel: str) -> str:
    """``prefix + rel`` quoted the way git quotes a path holding quotes, backslashes or control
    characters, so a crafted name cannot break out of its header line."""
    name = prefix + rel
    if not any(ch in _GIT_ESCAPES or ord(ch) < 0x20 or ord(ch) == 0x7f for ch in name):
        return name
    body = "".join(_GIT_ESCAPES.get(ch) or (f"\\{ord(ch):03o}" if ord(ch) < 0x20 or ord(ch) == 0x7f else ch)
                   for ch in name)
    return f'"{body}"'


def render_diff(rel: str, before: str | None, after: str, context: int) -> str:
    """``git``-style unified diff of one file (``/dev/null`` for a created file)."""
    a = _diff_lines(before or "")
    b = _diff_lines(after)
    if a == b:
        return ""
    old, new = git_path("a/", rel), git_path("b/", rel)
    out = [f"diff --git {old} {new}\n"]
    if before is None:
        out.append("new file mode 100644\n")
    for line in difflib.unified_diff(a, b, fromfile=old if before is not None else "/dev/null", tofile=new,
                                     n=context):
        if line.endswith("\n"):
            out.append(line)
        else:  # a last line without a line ending
            out.append(line + "\n" + NO_EOL + "\n")
    return "".join(out)


def diff_stat(patch: str) -> tuple[int, int]:
    lines = patch.split("\n")
    added = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
    return added, removed


class PatchBuilder:
    """Lands batches in memory, in order, and records every placement."""

    def __init__(self, repo: Path, overlay: dict[str, Path | None] | None = None, *, anchor_search: bool = True,
                 partial: bool = False, context: int = 3) -> None:
        from ariadne.features._apply_plan_replay import RecordedEdits
        from ariadne.features._plan_validate_edits import FileState

        self.repo = repo
        self.state = FileState(repo=repo, overlay=dict(overlay or {}))
        self.mapper = RecordedEdits({}, anchor_search=anchor_search)  # only its line mapping is used
        self.anchor_search = anchor_search
        self.partial = partial
        self.context = context
        self.base: dict[str, str | None] = {}

    def _content(self, rel: str) -> str | None:
        if rel not in self.base:
            self.base[rel] = self.state.get(rel)
        return self.state.get(rel)

    def place(self, batch_id: str, index: int, edit: Any) -> Placement:
        from ariadne.features._plan_validate_edits import resolve_path

        pl = Placement(batch=batch_id, index=index, edit=edit)
        rel, why = resolve_path(self.repo, edit.path)
        if rel is None:
            pl.how, pl.detail = "bad-path", why
            return pl
        pl.rel = rel
        if self.state.is_dir(rel):
            pl.how, pl.detail = "bad-path", f"{rel} is a directory"
            return pl
        content = self._content(rel)
        if content is None and self.state.undecodable(rel):
            pl.how, pl.detail = "not-utf8", f"{rel} is not valid UTF-8 text"
            return pl
        mapped = self.mapper.mapped_line(edit.path, edit.start_line)
        pl.placed, pl.how, pl.detail = locate(edit, content, mapped, anchor_search=self.anchor_search)
        return pl

    def run_batch(self, batch: dict[str, Any]) -> BatchResult:
        from ariadne.act.editor import EditConflict, _check_overlaps, _new_content
        from ariadne.features._plan_validate_edits import parse_edit

        res = BatchResult(id=str(batch["id"]), risk=str(batch.get("risk")), status=str(batch.get("status", "pending")))
        for k, raw in enumerate(batch.get("edits") or []):
            try:
                edit = parse_edit(raw)
            except ValueError as e:
                from ariadne.core.types import Edit
                bad = Edit(path=str(raw.get("path", "?")) if isinstance(raw, dict) else "?", start_line=0, end_line=0,
                           old_text="", new_text="")
                res.placements.append(Placement(batch=res.id, index=k, edit=bad, how="malformed", detail=str(e)))
                continue
            res.placements.append(self.place(res.id, k, edit))
        if not res.placements:
            res.reason = "batch has no edits"
            return res
        good = [p for p in res.placements if p.ok]
        bad = [p for p in res.placements if not p.ok]
        if bad and not self.partial:
            res.reason = f"{len(bad)} edit(s) cannot be placed; batch left out (as `apply` would skip it)"
            return res
        by_file: dict[str, list[Placement]] = {}
        for p in good:
            by_file.setdefault(p.rel, []).append(p)
        new_contents: dict[str, str] = {}
        for rel, items in by_file.items():
            try:
                _check_overlaps(rel, [p.placed for p in items])
                new_contents[rel] = _new_content(rel, self.state.get(rel), [p.placed for p in items])
            except EditConflict as exc:
                for p in items:
                    p.placed, p.how, p.detail = None, "conflict", str(exc).splitlines()[0]
        if any(p.how == "conflict" for p in res.placements) and not self.partial:
            res.reason = "overlapping edits; batch left out"
            return res
        before = {rel: self.state.get(rel) for rel in new_contents}
        parts = []
        for rel in sorted(new_contents):
            parts.append(render_diff(rel, before[rel], new_contents[rel], self.context))
            self.state.set(rel, new_contents[rel])
        self.mapper.note_kept([p.placed for p in res.placements if p.ok])
        res.landed = bool(new_contents)
        res.files = sorted(new_contents)
        res.patch = "".join(parts)
        if bad:
            res.reason = f"partial: {len(bad)} edit(s) left out"
        return res

    def combined(self) -> tuple[str, list[dict[str, Any]]]:
        """Diff of every changed file from its starting content to its final content."""
        parts, files = [], []
        for rel in sorted(self.base):
            before, after = self.base[rel], self.state.get(rel)
            if after is None or after == before:
                continue
            d = render_diff(rel, before, after, self.context)
            if d:
                parts.append(d)
                added, removed = diff_stat(d)
                files.append({"path": io.clean(rel), "added": added, "removed": removed, "new_file": before is None})
        return "".join(parts), files


def build(doc: dict[str, Any], repo: Path, *, overlay: dict[str, Path | None] | None = None,
          batches: list[str] | None = None, statuses: list[str] | None = None, per_batch: bool = False,
          anchor_search: bool = True, partial: bool = False, context: int = 3) -> dict[str, Any]:
    """The report: ``patch`` text plus placements, problems and per-file stats."""
    known = [str(b["id"]) for b in doc["batches"]]
    unknown = [b for b in batches or [] if b not in known]
    if unknown:
        raise ValueError(f"unknown batch id(s): {', '.join(unknown)}")
    builder = PatchBuilder(repo, overlay, anchor_search=anchor_search, partial=partial, context=context)
    results: list[BatchResult] = []
    for b in doc["batches"]:
        if batches and str(b["id"]) not in batches:
            continue
        if statuses and str(b.get("status", "pending")) not in statuses:
            continue
        results.append(builder.run_batch(b))
    if per_batch:
        sections = []
        for r in results:
            if r.patch:
                sections.append(f"# batch {r.id} (risk {r.risk}, status {r.status})\n{r.patch}")
        patch = "".join(sections)
        _, files = builder.combined()
    else:
        patch, files = builder.combined()
    placements = [p for r in results for p in r.placements]
    problems = [p.to_dict() for p in placements if not p.ok]
    by_how: dict[str, int] = {}
    for p in placements:
        by_how[p.how] = by_how.get(p.how, 0) + 1
    return {
        "mode": "per-batch" if per_batch else "combined",
        "batches_selected": len(results),
        "batches_landed": sum(1 for r in results if r.landed),
        "edits": len(placements),
        "edits_placed": sum(1 for p in placements if p.ok),
        "edits_not_placed": len(problems),
        "placement": dict(sorted(by_how.items())),
        "files": files,
        "lines_added": sum(f["added"] for f in files),
        "lines_removed": sum(f["removed"] for f in files),
        "batches": [{"id": r.id, "risk": r.risk, "status": r.status, "edits": len(r.placements),
                     "landed": r.landed, "files": [io.clean(f) for f in r.files], "reason": r.reason,
                     **dict(zip(("added", "removed"), diff_stat(r.patch)))} for r in results],
        "problems": problems,
        "relocated": [p.to_dict() for p in placements if p.ok and p.how in ("mapped", "anchor")],
        "patch": patch,
    }


def render_text(rep: dict[str, Any]) -> str:
    lines = [f"plan-patch ({rep['mode']}): {rep['edits_placed']}/{rep['edits']} edit(s) placed, "
             f"{rep['batches_landed']}/{rep['batches_selected']} batch(es) landed, {len(rep['files'])} file(s), "
             f"+{rep['lines_added']} -{rep['lines_removed']}"]
    if rep["placement"]:
        lines.append("placement: " + ", ".join(f"{k}={v}" for k, v in rep["placement"].items()))
    for f in rep["files"]:
        lines.append(f"  {f['path']}  +{f['added']} -{f['removed']}" + ("  (new)" if f["new_file"] else ""))
    editless = [b["id"] for b in rep["batches"] if not b["edits"]]
    if editless:
        lines.append(f"  {len(editless)} batch(es) without edits: {', '.join(editless)}")
    for b in rep["batches"]:
        if b["reason"] and b["edits"]:
            lines.append(f"  batch {b['id']}: {b['reason']}")
    for p in rep["problems"]:
        lines.append(f"  ! {p['batch']}#{p['edit']} {p['path']}:{p['recorded_line']} {p['how']}: {p['detail']}")
    if rep.get("out"):
        lines.append(f"written: {rep['out']}")
    return "\n".join(lines) + "\n"


def resolve_repo(args: argparse.Namespace, plan_path: Path) -> Path:
    repo = args.repo
    summary = plan_path.parent / "summary.json"
    if repo is None and summary.is_file():
        try:
            recorded = json.loads(summary.read_text(encoding="utf-8")).get("repo")
        except (json.JSONDecodeError, AttributeError) as e:
            raise ValueError(f"cannot read {summary}: {e}") from e
        if recorded is not None and not isinstance(recorded, str):
            raise ValueError(f"{summary}: 'repo' must be a path string")
        repo = Path(recorded) if recorded else None
    if repo is None:
        raise ValueError("no --repo given and the plan's directory has no summary.json naming one")
    repo = repo.expanduser()
    if not repo.is_dir():
        raise ValueError(f"repo directory not found: {repo}")
    return repo.resolve()


def cmd_plan_patch(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._plan_validate_edits import load_snapshot_overlay

    conf = feature_config(_config(args), "plan-patch", DEFAULTS)
    context = int(args.context if args.context is not None else conf["context"])
    if context < 0:
        raise ValueError("--context must be >= 0")
    plan_path = io.resolve_plan_path(args.plan, args.run)
    doc = io.load_doc(plan_path)
    repo = resolve_repo(args, plan_path)
    overlay = {} if args.no_snapshots else load_snapshot_overlay(plan_path.parent)
    rep = build(doc, repo, overlay=overlay, batches=io.id_list(args.batch),
                statuses=io.checked_values(args.status, io.BATCH_STATUSES, "status"), per_batch=args.per_batch,
                anchor_search=bool(conf["anchor_search"]) and not args.no_anchor, partial=args.partial,
                context=context)
    rep = {"plan": io.clean(plan_path), "repo": io.clean(repo), "snapshot_files": len(overlay), **rep}
    if not args.no_redact:
        rep["patch"] = io.clean(rep["patch"])
    code = 1 if rep["edits_not_placed"] else 0
    if args.out is not None:
        out = io.check_out_file(args.out, [plan_path], force=args.force)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rep["patch"], encoding="utf-8")
        rep["out"] = str(out)
        if args.format == "text":
            print(render_text(rep), end="")
        else:
            print(json.dumps({k: v for k, v in rep.items() if k != "patch"}, indent=2, default=str))
        return code
    if args.format == "json":
        print(json.dumps(rep, indent=2, default=str))
    elif args.format == "text":
        print(render_text(rep), end="")
    else:
        print(rep["patch"], end="")
        if rep["problems"] or not rep["patch"]:
            import sys
            print(render_text(rep), end="", file=sys.stderr)
    return code


def register(sub: Any) -> None:
    p = sub.add_parser("plan-patch", help="render a plan's edits as a unified diff against a repo (read-only)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", type=Path, default=None, help="plan.json (or a run dir holding one); read-only")
    p.add_argument("--run", type=Path, default=None, help="run directory: plan.json, summary.json, snapshots/")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the repo in summary.json)")
    p.add_argument("--batch", action="append", help="only these batch ids (comma list, repeatable)")
    p.add_argument("--status", default=None, help="only batches with these statuses (comma list)")
    p.add_argument("--per-batch", action="store_true", help="one diff section per batch instead of one combined diff")
    p.add_argument("--partial", action="store_true", help="render the placeable edits of a batch that has unplaceable ones")
    p.add_argument("--no-anchor", action="store_true", help="do not relocate edits by a unique old_text match")
    p.add_argument("--no-snapshots", action="store_true", help="ignore snapshots/; diff against the repo as it is now")
    p.add_argument("--context", type=int, default=None, help="context lines (default: config, 3)")
    p.add_argument("--no-redact", action="store_true", help="do not redact secrets in the patch text")
    p.add_argument("--out", type=Path, default=None, help="write the patch here (not in a run dir); prints a JSON summary")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    p.add_argument("--format", choices=FORMATS, default="patch", help="patch (default), json or text")
    io.add_config_args(p)
    p.set_defaults(func=cmd_plan_patch)
