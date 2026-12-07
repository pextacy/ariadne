"""Read-only loader for one Ariadne run directory, used by ``ariadne compare``.

A run directory holds some subset of ``summary.json``, ``eval.json``, ``sites.json``,
``plan.json``, ``diff.patch`` and ``events.jsonl`` (a dry run has no diff, an aborted run
may lack ``summary.json``). :class:`RunData` loads whatever exists and exposes normalised
views (metrics, timings, modes, batches, sites, diff files) that fall back from the summary
to the other artifacts and finally to the event log.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import as_dict as _dict, read_json as _read_json

ARTIFACTS: tuple[str, ...] = ("summary.json", "eval.json", "sites.json", "plan.json", "diff.patch", "events.jsonl")
BATCH_OUTCOMES: tuple[str, ...] = ("kept", "rolled_back", "skipped", "pending")
_BATCH_EVENTS = {"act.batch.kept": "kept", "act.batch.rolled_back": "rolled_back",
                 "act.batch.skipped": "skipped"}


def _read_events(path: Path) -> tuple[list[dict[str, Any]], int]:
    events: list[dict[str, Any]] = []
    bad = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(rec, dict) and isinstance(rec.get("event"), str):
                events.append(rec)
            else:
                bad += 1
    return events, bad


def parse_diff(text: str) -> dict[str, dict[str, Any]]:
    """File-level view of a unified git diff: ``{path: {status, added, removed, hunks, digest}}``.

    ``digest`` hashes the hunk bodies only (not the ``index`` blob line), so two runs that
    made the same edit to the same file compare equal.
    """
    files: dict[str, dict[str, Any]] = {}
    cur: dict[str, Any] | None = None
    body: list[str] = []

    def close() -> None:
        if cur is not None:
            cur["digest"] = hashlib.sha256("\n".join(body).encode()).hexdigest()[:16]

    for line in text.splitlines():
        if line.startswith("diff --git "):
            close()
            body = []
            parts = line[len("diff --git "):].rsplit(" b/", 1)
            path = parts[-1] if len(parts) == 2 else line.split()[-1]
            cur = {"status": "modified", "added": 0, "removed": 0, "hunks": 0}
            files[path] = cur
        elif cur is None:
            continue
        elif line.startswith("new file mode"):
            cur["status"] = "added"
        elif line.startswith("deleted file mode"):
            cur["status"] = "deleted"
        elif line.startswith("rename from "):
            cur["status"] = "renamed"
            cur["renamed_from"] = line[len("rename from "):]
        elif line.startswith("@@"):
            cur["hunks"] += 1
            body.append(line)
        elif cur["hunks"]:
            body.append(line)
            if line.startswith("+") and not line.startswith("+++"):
                cur["added"] += 1
            elif line.startswith("-") and not line.startswith("---"):
                cur["removed"] += 1
    close()
    return files


@dataclass
class RunData:
    """Everything ``compare`` needs from one run directory (all artifacts optional)."""
    path: Path
    summary: dict[str, Any] = field(default_factory=dict)
    eval: dict[str, Any] = field(default_factory=dict)
    sites: list[dict[str, Any]] | None = None
    plan: dict[str, Any] | None = None
    diff: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    bad_event_lines: int = 0
    present: list[str] = field(default_factory=list)

    def _last_event(self, name: str) -> dict[str, Any]:
        for ev in reversed(self.events):
            if ev.get("event") == name:
                return ev
        return {}

    def complete(self) -> bool:
        """True when the pipeline finished (summary.json written or ``pipeline.done`` logged)."""
        return bool(self.summary) or bool(self._last_event("pipeline.done"))

    def metrics(self) -> dict[str, dict[str, float]]:
        """``{group: {"recall": r, "precision": p}}`` from eval.json, else summary["eval"]."""
        src = self.eval or _dict(self.summary.get("eval"))
        out: dict[str, dict[str, float]] = {}
        for group, val in src.items():
            if isinstance(val, dict) and ("recall" in val or "precision" in val):
                out[group] = {k: float(val[k]) for k in ("recall", "precision") if isinstance(val.get(k), (int, float))}
        return out

    def timings(self) -> dict[str, float]:
        """Seconds per pipeline stage (summary first, then ``pipeline.stage`` events)."""
        t = self.summary.get("timings")
        if isinstance(t, dict) and t:
            return {k: float(v) for k, v in t.items() if isinstance(v, (int, float))}
        out: dict[str, float] = {}
        for ev in self.events:
            if ev.get("event") == "pipeline.stage" and isinstance(ev.get("seconds"), (int, float)):
                out[str(ev.get("stage"))] = float(ev["seconds"])
        return out

    def total_s(self) -> float | None:
        val = self.summary.get("total_s", self._last_event("pipeline.done").get("total_s"))
        return float(val) if isinstance(val, (int, float)) else None

    def modes(self) -> dict[str, Any]:
        """Planner / SIE configuration that produced the run."""
        start = self._last_event("pipeline.start")
        planner_usage = _dict(self.summary.get("planner_usage"))
        sie_usage = _dict(self.summary.get("sie_usage"))
        return {
            "spec": self.summary.get("spec") or start.get("spec") or _dict((self.plan or {}).get("spec")).get("id"),
            "repo": self.summary.get("repo") or start.get("repo"),
            "dry_run": self.summary.get("dry_run", start.get("dry_run")),
            "planner": (self.summary.get("planner") or (self.plan or {}).get("planner")
                        or self._last_event("planner.init").get("mode")),
            "planner_model": planner_usage.get("model") or self._last_event("planner.init").get("model"),
            "sie_mode": self.summary.get("sie_mode") or self._last_event("sie.mode").get("mode"),
            "sie_degraded": self.summary.get("sie_degraded"),
            "sie_capabilities": {cap: u.get("mode") for cap, u in sie_usage.items() if isinstance(u, dict)},
        }

    def batches(self) -> dict[str, dict[str, Any]]:
        """Plan batches by id: status, risk, site ids and the test gate outcome."""
        out: dict[str, dict[str, Any]] = {}
        for b in (self.plan or {}).get("batches") or []:
            if not isinstance(b, dict) or "id" not in b:
                continue
            tr = _dict(b.get("test_result"))
            out[str(b["id"])] = {
                "status": b.get("status", "pending"), "risk": b.get("risk"),
                "site_ids": [str(s) for s in b.get("site_ids") or []],
                "tests_passed": tr.get("passed") if tr else None,
                "n_failed": tr.get("n_failed") if tr else None,
            }
        return out

    def batch_outcomes(self) -> dict[str, int] | None:
        """Batch counts per outcome from the plan, else the summary, else the events."""
        batches = self.batches()
        if batches:
            c = Counter(b["status"] for b in batches.values())
            return {k: c.get(k, 0) for k in sorted(set(BATCH_OUTCOMES) | set(c), key=_outcome_order)}
        if isinstance(self.summary.get("batches"), dict):
            return {k: int(v) for k, v in self.summary["batches"].items() if isinstance(v, (int, float))}
        c = Counter(_BATCH_EVENTS[e["event"]] for e in self.events if e.get("event") in _BATCH_EVENTS)
        return {k: c.get(k, 0) for k in BATCH_OUTCOMES} if c else None

    def site_map(self) -> dict[str, dict[str, Any]] | None:
        if self.sites is None:
            return None
        return {str(s["id"]): s for s in self.sites if isinstance(s, dict) and "id" in s}

    def diff_files(self) -> dict[str, dict[str, Any]] | None:
        return None if self.diff is None else parse_diff(self.diff)


def _outcome_order(name: str) -> tuple[int, str]:
    return (BATCH_OUTCOMES.index(name) if name in BATCH_OUTCOMES else len(BATCH_OUTCOMES), name)


def load_run(path: Path) -> RunData:
    """Load a run directory read-only; ``OSError``/``ValueError`` for anything that isn't one."""
    if not path.exists():
        raise OSError(f"run directory not found: {path}")
    if not path.is_dir():
        raise ValueError(f"not a directory: {path} (pass the run directory, e.g. runs/offline-migrate-final)")
    present = [name for name in ARTIFACTS if (path / name).is_file()]
    if not present:
        raise ValueError(f"{path} is not an Ariadne run directory (none of {', '.join(ARTIFACTS)} found)")
    run = RunData(path=path.resolve(), present=present)
    if "summary.json" in present:
        run.summary = _expect(_read_json(path / "summary.json"), dict, path / "summary.json")
    if "eval.json" in present:
        run.eval = _expect(_read_json(path / "eval.json"), dict, path / "eval.json")
    if "sites.json" in present:
        run.sites = _expect(_read_json(path / "sites.json"), list, path / "sites.json")
    if "plan.json" in present:
        run.plan = _expect(_read_json(path / "plan.json"), dict, path / "plan.json")
    if "diff.patch" in present:
        run.diff = (path / "diff.patch").read_text(encoding="utf-8", errors="replace")
    if "events.jsonl" in present:
        run.events, run.bad_event_lines = _read_events(path / "events.jsonl")
    return run


def _expect(value: Any, kind: type, path: Path) -> Any:
    if not isinstance(value, kind):
        raise ValueError(f"{path}: expected a JSON {kind.__name__}, got {type(value).__name__}")
    return value
