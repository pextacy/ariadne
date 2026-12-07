"""Read-only, lenient view of one Ariadne run directory plus the headline metrics derived from it.

Shared by ``digest``, ``badge``, ``risk-matrix`` and ``release-notes``. Every artifact is
optional (a dry run has no diff, an aborted run may lack ``summary.json``): each metric falls
back from ``summary.json`` to ``plan.json`` / ``sites.json`` / ``eval.json`` / ``report.json``
and finally to ``events.jsonl``. Unknown values are ``None``, never guessed.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import as_dict as _dict, finite_number as _num

RISKS: tuple[str, ...] = ("high", "medium", "low")
STATUSES: tuple[str, ...] = ("applied", "rolled_back", "skipped", "failed", "pending")
BATCH_STATUSES: tuple[str, ...] = ("kept", "rolled_back", "skipped", "pending")
UNMIGRATED: frozenset[str] = frozenset({"rolled_back", "skipped", "failed", "pending"})
_RUN_FILES = ("summary.json", "plan.json", "sites.json", "events.jsonl", "report.json", "eval.json")
_COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|skipped|errors?|xfailed|xpassed)\b")


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line) if line.strip() else None
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and isinstance(rec.get("event"), str):
                out.append(rec)
    return out


def _count(value: Any) -> int:
    """A count from a JSON value (int, finite float or numeric string); anything else -> 0, never a crash."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return 0
    f = _num(value)
    return int(f) if f is not None else 0


def _tags(value: Any) -> list[str]:
    """Site tags: a list's items as strings; a bare string is one tag; anything else none."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [str(t) for t in value] if isinstance(value, list) else []


@dataclass
class RunView:
    """Raw artifacts of one run directory (all optional except that one must exist)."""
    path: Path
    summary: dict[str, Any] = field(default_factory=dict)
    plan: dict[str, Any] = field(default_factory=dict)
    sites: list[dict[str, Any]] = field(default_factory=list)
    eval: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)
    diff: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def batches(self) -> list[dict[str, Any]]:
        return [b for b in self.plan.get("batches") or [] if isinstance(b, dict)]

    @property
    def spec(self) -> dict[str, Any]:
        """The plan's spec, else the report's, else ``{"id": summary.spec}``."""
        spec = _dict(self.plan.get("spec")) or _dict(self.report.get("spec"))
        if not spec and self.summary.get("spec"):
            spec = {"id": str(self.summary["spec"])}
        return spec


def load_view(run: Path) -> RunView:
    """Load a run directory; ValueError when it holds none of the run artifacts."""
    run = Path(run).expanduser()
    if not run.is_dir():
        raise ValueError(f"run directory not found: {run}")
    if not any((run / f).is_file() for f in _RUN_FILES):
        raise ValueError(f"{run} holds no run artifacts ({', '.join(_RUN_FILES)}); is it an Ariadne run directory?")
    sites = _read_json(run / "sites.json")
    if sites is not None and not isinstance(sites, list):
        raise ValueError(f"{run / 'sites.json'} must hold a list of sites")
    diff_path = run / "diff.patch"
    return RunView(
        path=run,
        summary=_dict(_read_json(run / "summary.json")),
        plan=_dict(_read_json(run / "plan.json")),
        sites=[s for s in sites or [] if isinstance(s, dict)],
        eval=_dict(_read_json(run / "eval.json")),
        report=_dict(_read_json(run / "report.json")),
        diff=diff_path.read_text(encoding="utf-8", errors="replace") if diff_path.is_file() else None,
        events=_read_events(run / "events.jsonl"),
    )


def site_status(view: RunView) -> dict[str, int]:
    """Site counts per status (sites.json, else summary.site_status)."""
    if view.sites:
        c = Counter(str(s.get("status") or "pending") for s in view.sites)
        return {k: c.get(k, 0) for k in STATUSES} | {k: v for k, v in c.items() if k not in STATUSES}
    raw = _dict(view.summary.get("site_status")) or _dict(_dict(view.report.get("summary")).get("site_status"))
    return {k: _count(raw.get(k)) for k in STATUSES}


def batch_status(view: RunView) -> dict[str, int]:
    """Batch counts per status (plan.json, else summary.batches)."""
    if view.batches:
        c = Counter(str(b.get("status") or "pending") for b in view.batches)
        return {k: c.get(k, 0) for k in BATCH_STATUSES}
    raw = _dict(view.summary.get("batches"))
    return {k: _count(raw.get(k)) for k in BATCH_STATUSES}


def recall(view: RunView, which: str = "sites") -> float | None:
    """Site (or retrieval) recall vs ground truth, from summary, eval.json or report.json."""
    for source in (_dict(view.summary.get("eval")), view.eval, _dict(view.report.get("recall"))):
        value = _num(_dict(source.get(which)).get("recall"))
        if value is not None:
            return value
    return None


def parse_test_counts(summary: str) -> dict[str, int]:
    """``"1 failed, 199 passed, 24 skipped"`` -> ``{"failed": 1, "passed": 199, "skipped": 24}``."""
    out: dict[str, int] = {}
    for n, kind in _COUNT_RE.findall(summary or ""):
        key = "errors" if kind.startswith("error") else kind
        out[key] = out.get(key, 0) + int(n)
    return out


def _test_entry(source: str, result: dict[str, Any]) -> dict[str, Any]:
    text = str(result.get("summary") or "")
    counts = parse_test_counts(text)
    passed = result.get("passed")
    return {"source": source, "passed": passed if isinstance(passed, bool) else None, "summary": text,
            "counts": counts}


def final_tests(view: RunView) -> dict[str, Any] | None:
    """Test state of the code the run leaves behind: the last kept batch's gate, else the baseline."""
    for b in reversed(view.batches):
        if b.get("status") == "kept" and _dict(b.get("test_result")).get("summary"):
            return _test_entry(f"batch {b.get('id')}", _dict(b.get("test_result")))
    baseline = _dict(view.report.get("baseline_tests"))
    if baseline.get("summary"):
        return _test_entry("baseline", baseline)
    runs = [e for e in view.events if e["event"] == "act.tests" and e.get("summary")]
    return _test_entry("baseline", runs[0]) if runs else None


def test_runs(view: RunView) -> dict[str, int]:
    """How many gate runs (``act.tests`` events) passed and failed."""
    runs = [e for e in view.events if e["event"] == "act.tests"]
    return {"runs": len(runs), "passed": sum(e.get("passed") is True for e in runs),
            "failed": sum(e.get("passed") is False for e in runs)}


def rollbacks(view: RunView) -> list[dict[str, Any]]:
    """Rolled-back batches with the reason from the event log (else the batch notes)."""
    reasons = {str(e.get("batch")): str(e.get("reason") or "") for e in view.events
               if e["event"] == "act.batch.rolled_back"}
    out = [{"batch": str(b.get("id")), "risk": b.get("risk"), "sites": len(b.get("site_ids") or []),
            "reason": reasons.get(str(b.get("id"))) or str(b.get("notes") or "")}
           for b in view.batches if b.get("status") == "rolled_back"]
    if not view.batches:  # no plan: the events alone
        out = [{"batch": k, "risk": None, "sites": None, "reason": v} for k, v in reasons.items()]
    return out


def risk_rank(site: dict[str, Any]) -> tuple[int, float, int]:
    """Sort key: highest risk first, then higher score, unmigrated before applied."""
    level = RISKS.index(site.get("risk")) if site.get("risk") in RISKS else len(RISKS)
    return level, -(_num(site.get("risk_score")) or 0.0), 0 if site.get("status") in UNMIGRATED else 1


def top_risks(view: RunView, n: int) -> list[dict[str, Any]]:
    """The ``n`` riskiest sites: location, risk, score, tags, status."""
    ranked = sorted(view.sites, key=lambda s: (*risk_rank(s), str(s.get("path")), s.get("line") or 0))
    return [{"loc": f"{s.get('path')}:{s.get('line')}", "risk": s.get("risk"), "score": _num(s.get("risk_score")),
             "tags": _tags(s.get("tags")), "status": s.get("status"),
             "skip_reason": str(s.get("skip_reason") or "")} for s in ranked[:max(n, 0)]]


def residue_count(view: RunView) -> int:
    """Confirmed sites the run left un-migrated (skipped, rolled back, failed, pending)."""
    return sum(v for k, v in site_status(view).items() if k in UNMIGRATED)


def is_dry_run(view: RunView) -> bool | None:
    if isinstance(view.summary.get("dry_run"), bool):
        return view.summary["dry_run"]
    start = next((e for e in view.events if e["event"] == "pipeline.start"), None)
    return start.get("dry_run") if start and isinstance(start.get("dry_run"), bool) else None


def metrics(view: RunView, *, top: int = 3) -> dict[str, Any]:
    """Every headline number of a run, in one JSON-ready dict."""
    statuses = site_status(view)
    n_sites = sum(statuses.values())
    spec = view.spec
    return {
        "run": view.name,
        "spec": spec.get("id"),
        "title": spec.get("title"),
        "dry_run": is_dry_run(view),
        "planner": view.summary.get("planner") or view.plan.get("planner"),
        "sie_mode": view.summary.get("sie_mode"),
        "total_s": _num(view.summary.get("total_s")),
        "sites": {"total": n_sites, "migrated": statuses.get("applied", 0), "residue": residue_count(view),
                  "files": len({s.get("path") for s in view.sites}) or None, "status": statuses},
        "batches": batch_status(view),
        "recall": {"sites": recall(view, "sites"), "retrieval": recall(view, "retrieval")},
        "tests": {"final": final_tests(view), **test_runs(view)},
        "rollbacks": rollbacks(view),
        "top_risks": top_risks(view, top),
    }
