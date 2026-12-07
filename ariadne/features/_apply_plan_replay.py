"""Replay planner for ``ariadne apply``: hands the runner the edits recorded in a plan.json.

``execute_plan`` asks its planner for each batch's edits. ``RecordedEdits`` never plans:
it returns the batch's recorded edits, relocated onto the file as it is now. A recorded
edit is found by its ``old_text``, tried in this order:

1. at its recorded line mapped through the edits of batches already kept in this run
   (a dry-run plan records every batch against the unmodified files);
2. at its recorded line as is (an executed plan records each batch after the earlier ones);
3. anywhere in the file, when ``old_text`` occurs there exactly once (``anchor_search``).

A batch is all-or-nothing: if any of its edits cannot be located, none are applied, so a
reviewed batch never lands half-done. Pure insertions (empty ``old_text``) cannot be
anchored and use the mapped line only.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import Batch, Edit, MigrationSpec, Site

REPLAY_PLANNER = "recorded-plan"
NO_EDITS_REASON = "plan has no recorded edits for this site (make the plan with `ariadne plan` for edit previews)"


@dataclass
class Located:
    """Where a recorded edit lands in the current file."""
    edit: Edit                 # the recorded edit
    placed: Edit | None        # relocated copy, None when it cannot be placed
    how: str                   # "recorded" | "mapped" | "anchor" | "creation" | "stale" | "ambiguous" | "missing-file"
                               # | "outside-repo"
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.placed is not None

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.edit.path, "recorded_line": self.edit.start_line,
                "line": self.placed.start_line if self.placed else None, "how": self.how,
                "detail": self.detail, "site_ids": list(self.edit.site_ids)}


def _old_lines(old_text: str) -> list[str]:
    lines = old_text.split("\n")
    return lines[:-1] if old_text.endswith("\n") else lines


def _matches_at(lines: list[str], old: list[str], start: int) -> bool:
    return start >= 1 and lines[start - 1:start - 1 + len(old)] == old


def _occurrences(lines: list[str], old: list[str]) -> list[int]:
    n = len(old)
    return [i + 1 for i in range(len(lines) - n + 1) if lines[i:i + n] == old]


class RecordedEdits:
    """Planner protocol for ``execute_plan`` (``edits_for_batch``, ``note_kept``, ``usage``)."""

    name = REPLAY_PLANNER

    def __init__(self, recorded: dict[str, list[Edit]], prior_reasons: dict[str, str] | None = None,
                 log: EventLog = NULL_LOG, *, anchor_search: bool = True):
        self.recorded = recorded
        self.prior_reasons = prior_reasons or {}
        self.log = log
        self.anchor_search = anchor_search
        # path -> per kept batch, its edits as (start, end, new line count) in that batch's coordinates
        self._kept: dict[str, list[list[tuple[int, int, int]]]] = {}
        self.located: dict[str, list[Located]] = {}

    def note_kept(self, edits: list[Edit]) -> None:
        by_path: dict[str, list[tuple[int, int, int]]] = {}
        for e in edits:
            n_new = len(_old_lines(e.new_text)) if e.new_text else 0
            by_path.setdefault(e.path, []).append((e.start_line, e.end_line, n_new))
        for path, spans in by_path.items():
            self._kept.setdefault(path, []).append(sorted(spans))

    def mapped_line(self, path: str, line: int) -> int:
        """``line`` mapped through the edits of every batch kept so far in this run."""
        for spans in self._kept.get(path, []):
            shift = 0
            for start, end, n_new in spans:
                if line > end:
                    shift += n_new - (end - start + 1)
                elif line >= start:
                    line = start + min(line - start, max(n_new - 1, 0))
                    break
            line += shift
        return line

    def locate(self, edit: Edit, repo: Path) -> Located:
        root = Path(repo).resolve()
        target = root / edit.path
        if root not in target.resolve().parents:
            return Located(edit, None, "outside-repo", f"{edit.path} resolves outside the repo")
        creation = edit.old_text == "" and edit.start_line == 1 and edit.end_line == 0
        if not target.is_file():
            if creation:
                return Located(edit, replace(edit), "creation")
            return Located(edit, None, "missing-file", f"{edit.path} does not exist")
        try:
            text = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return Located(edit, None, "stale", f"cannot read {edit.path}: {type(exc).__name__}")
        # Split only at line breaks the editor honours (not \f, \v or U+2028), so line numbers agree.
        lines = _old_lines(text) if text else []
        mapped = self.mapped_line(edit.path, edit.start_line)
        if edit.old_text == "":
            if 1 <= mapped <= len(lines) + 1:
                return Located(edit, replace(edit, start_line=mapped, end_line=mapped - 1),
                               "mapped" if mapped != edit.start_line else "recorded")
            return Located(edit, None, "stale", f"insertion point {mapped} is outside the file")
        old = _old_lines(edit.old_text)
        for line, how in ((mapped, "mapped"), (edit.start_line, "recorded")):
            if _matches_at(lines, old, line):
                how = "recorded" if line == edit.start_line else how
                return Located(edit, replace(edit, start_line=line, end_line=line + len(old) - 1), how)
        found = _occurrences(lines, old) if self.anchor_search else []
        if len(found) == 1:
            return Located(edit, replace(edit, start_line=found[0], end_line=found[0] + len(old) - 1), "anchor",
                           f"moved from line {edit.start_line} to {found[0]}")
        if len(found) > 1:
            return Located(edit, None, "ambiguous",
                           f"old_text occurs {len(found)} times and not at line {mapped}")
        return Located(edit, None, "stale", "old_text not found: the file changed since the plan was made")

    def locate_batch(self, batch_id: str, repo: Path) -> list[Located]:
        out = [self.locate(e, repo) for e in self.recorded.get(batch_id, [])]
        self.located[batch_id] = out
        return out

    def edits_for_batch(self, batch: Batch, sites: dict[str, Site], repo: Path, spec: MigrationSpec) -> list[Edit]:
        located = self.locate_batch(batch.id, repo)
        batch_sites = [sites[i] for i in batch.site_ids if i in sites]
        if not located:
            for s in batch_sites:
                s.skip_reason = self.prior_reasons.get(s.id) or NO_EDITS_REASON
            self.log.event("apply.batch.no_edits", batch=batch.id, n_sites=len(batch_sites))
            return []
        bad = [loc for loc in located if not loc.ok]
        self.log.event("apply.relocate", batch=batch.id, n_edits=len(located), n_unplaced=len(bad),
                       placements=[loc.to_dict() for loc in located])
        if bad:
            first = bad[0]
            reason = (f"recorded edit {first.edit.path}:{first.edit.start_line} cannot be placed ({first.how}: "
                      f"{first.detail}); batch not applied")
            for s in batch_sites:
                s.skip_reason = reason
            return []
        edits = [loc.placed for loc in located if loc.placed is not None]
        covered = {sid for e in edits for sid in e.site_ids}
        for s in batch_sites:
            if s.id not in covered:
                s.skip_reason = self.prior_reasons.get(s.id) or NO_EDITS_REASON
        return edits

    def usage(self) -> dict[str, Any]:
        return {"mode": REPLAY_PLANNER, "model": REPLAY_PLANNER, "calls": 0}
