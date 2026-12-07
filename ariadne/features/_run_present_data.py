"""Presentation facts of one run, shared by ``slides``, ``demo-script``, ``card`` and ``metrics``.

Builds on ``_run_digest_data`` (lenient loading, headline metrics) and adds what a talk or a
dashboard needs on top: stage timings in pipeline order, precision, risk x status counts, guard
decisions and blocks, grouped skip reasons and a privacy-safe text scrubber.

``scrub`` redacts secrets (``guard.policy.redact``) and rewrites paths: the Ariadne install
root becomes a relative path, the home directory ``~`` and any other ``/Users/<name>`` or
``/home/<name>`` becomes ``/Users/<USER>``. Nothing here reads the clock, so the output of every
consumer is deterministic for a given run directory.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from ariadne.features._run_digest_data import RISKS, STATUSES, RunView, _dict, _num, load_view, metrics
from ariadne.features._unsafe_calls_common import RUN_ARTIFACTS

ARIADNE_ROOT = Path(__file__).resolve().parents[2]
_USER_PATH_RE = re.compile(r"(?<![\w.-])(/Users|/home)/(?!<USER>)[A-Za-z0-9._-]+")
_REASON_KEY_CHARS = 90

__all__ = ["ARIADNE_ROOT", "RISKS", "STATUSES", "RunView", "facts", "load_view", "scrub", "display_path",
           "stage_seconds", "precision", "guard_info", "skip_reasons", "risk_status", "fmt_seconds", "pct",
           "check_out"]


def scrub(text: Any, limit: int | None = None, *, fold: bool = True) -> str:
    """``text`` redacted, with local paths made relative / anonymous, optionally truncated.

    ``fold`` (default) also collapses all whitespace, so the result is one line."""
    return _scrub(str(text), limit, fold)


@lru_cache(maxsize=4096)
def _scrub(text: str, limit: int | None, fold: bool) -> str:
    from ariadne.guard.policy import redact

    s = redact(text)
    s = " ".join(s.split()) if fold else s
    root = str(ARIADNE_ROOT)
    s = re.sub(re.escape(root) + r"(?:/|(?![\w.-]))", lambda m: "" if m.group(0).endswith("/") else ".", s)
    home = str(Path.home())
    if home.count("/") >= 2:
        s = re.sub(re.escape(home) + r"(?![\w.-])", "~", s)
    s = _USER_PATH_RE.sub(r"\1/<USER>", s)
    if limit is not None and len(s) > limit:
        s = s[: max(limit - 3, 0)] + "..."
    return s


def display_path(path: Any) -> str:
    """A path as shown to people: relative to the Ariadne root when inside it, else scrubbed."""
    p = Path(str(path)).expanduser()
    try:
        return p.resolve().relative_to(ARIADNE_ROOT).as_posix() or "."
    except (ValueError, OSError):
        return scrub(str(path))


def fmt_seconds(s: float | None) -> str:
    """``0.132`` -> ``0.13 s``; ``366.6`` -> ``6m 07s``; ``None`` -> ``n/a``."""
    if s is None or not math.isfinite(s):
        return "n/a"
    if s < 60:
        return f"{s:.2f} s" if s < 10 else f"{s:.1f} s"
    m, sec = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {sec:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def pct(x: float | None, nd: int = 1) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x * 100:.{nd}f}%"


def check_out(out: Path, run_dir: Path | None = None) -> Path:
    """Resolve ``--out``; refuse a directory or a path that would overwrite an artifact of ``run_dir`` or of
    any other run directory (one holding ``events.jsonl`` or ``plan.json``)."""
    out = Path(out).expanduser().resolve()
    in_run = (run_dir is not None and out.parent == Path(run_dir).expanduser().resolve()) or \
        (out.parent / "events.jsonl").exists() or (out.parent / "plan.json").exists()
    if in_run and out.name in RUN_ARTIFACTS:
        raise ValueError(f"--out would overwrite the run artifact {out.name}; choose another path")
    if out.is_dir():
        raise ValueError(f"--out is a directory: {out}")
    return out


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def stage_seconds(view: RunView) -> list[tuple[str, float]]:
    """(stage, seconds) in pipeline order: summary ``timings`` (as logged), else ``pipeline.stage`` events."""
    timings = _dict(view.summary.get("timings"))
    pairs: dict[str, float] = {k: v for k, raw in timings.items() if (v := _num(raw)) is not None}
    if not pairs:
        for ev in view.events:
            if ev["event"] == "pipeline.stage" and isinstance(ev.get("stage"), str):
                secs = _num(ev.get("seconds"))
                if secs is not None:
                    pairs[ev["stage"]] = secs
    return list(pairs.items())


def precision(view: RunView, which: str = "sites") -> float | None:
    """Site (or retrieval) precision from summary, eval.json or report.json."""
    for source in (_dict(view.summary.get("eval")), view.eval, _dict(view.report.get("recall"))):
        value = _num(_dict(source.get(which)).get("precision"))
        if value is not None:
            return value
    return None


def guard_info(view: RunView) -> dict[str, Any]:
    """Guard decisions from the event log; blocks also from ``report.guard_blocks``."""
    decisions = [e for e in view.events if e["event"] == "guard.decision"]
    blocked = [e for e in decisions if e.get("allowed") is False]
    report_blocks = [b for b in _list(view.report.get("guard_blocks")) if isinstance(b, dict)]
    n_blocked = max(len(blocked), len(report_blocks))
    kinds = Counter(str(e.get("kind") or "unknown") for e in blocked)
    return {"decisions": len(decisions), "allowed": len(decisions) - len(blocked), "blocked": n_blocked,
            "blocked_by_kind": dict(sorted(kinds.items())),
            "commands_run": sum(e["event"] == "guard.run" for e in view.events)}


def _reason_key(reason: str) -> str:
    """Group key for a skip reason: the text before its first ``:`` (detail differs per site)."""
    text = scrub(reason)
    head = text.split(":", 1)[0].strip() if ":" in text[:_REASON_KEY_CHARS] else text
    return scrub(head, _REASON_KEY_CHARS) or "(no reason given)"


def skip_reasons(view: RunView, top: int = 5) -> list[dict[str, Any]]:
    """The most common reasons sites were not migrated (skipped / rolled back / failed)."""
    c: Counter[str] = Counter()
    example: dict[str, str] = {}
    loc: dict[str, str] = {}
    for s in view.sites:
        if s.get("status") in ("skipped", "rolled_back", "failed"):
            key = _reason_key(str(s.get("skip_reason") or ""))
            c[key] += 1
            example.setdefault(key, scrub(s.get("skip_reason") or "", 200))
            loc.setdefault(key, scrub(f"{s.get('path')}:{s.get('line')}", 160))
    ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:max(top, 0)]
    return [{"reason": k, "count": n, "example": example[k], "loc": loc[k]} for k, n in ranked]


def risk_status(view: RunView) -> dict[str, dict[str, int]]:
    """risk -> status -> site count (plus ``total``), for every risk level present."""
    out: dict[str, dict[str, int]] = {}
    for s in view.sites:
        risk = str(s.get("risk") or "unknown")
        row = out.setdefault(risk, {k: 0 for k in STATUSES} | {"total": 0})
        st = str(s.get("status") or "pending")
        row[st] = row.get(st, 0) + 1
        row["total"] += 1
    order = {r: i for i, r in enumerate(RISKS)}
    return dict(sorted(out.items(), key=lambda kv: (order.get(kv[0], len(order)), kv[0])))


def _start_event(view: RunView) -> dict[str, Any]:
    return next((e for e in view.events if e["event"] == "pipeline.start"), {})


def facts(view: RunView, *, top: int = 5) -> dict[str, Any]:
    """Everything the presentation features show about one run (scrubbed, JSON-ready)."""
    m = metrics(view, top=top)
    spec = view.spec
    start = _start_event(view)
    repo = view.summary.get("repo") or start.get("repo")
    done = next((e for e in reversed(view.events) if e["event"] == "pipeline.done"), None)
    final = m["tests"]["final"]
    stages = stage_seconds(view)
    total_s = m["total_s"]
    if total_s is None and done is not None:
        total_s = _num(done.get("total_s"))
    if total_s is None and stages:
        total_s = round(sum(s for _, s in stages), 3)
    src_api = [str(a) for a in _list(spec.get("source_api"))]
    return {
        "run": view.name,
        "run_path": display_path(view.path),
        "spec": {"id": scrub(spec.get("id") or "(unknown spec)", 80),
                 "title": scrub(spec.get("title") or spec.get("id") or "(untitled migration)", 160),
                 "description": scrub(spec.get("description") or "", 900),
                 "source_api": [scrub(a, 80) for a in src_api[:12]], "n_source_api": len(src_api),
                 "target_api": [scrub(a, 80) for a in _list(spec.get("target_api"))[:12]]},
        "repo": display_path(repo) if repo else None,
        "branch": scrub(view.summary.get("branch"), 120) if view.summary.get("branch") else None,
        "dry_run": m["dry_run"],
        "planner": scrub(m["planner"], 60) if m["planner"] else None,
        "sie_mode": scrub(m["sie_mode"] or start.get("requested_mode") or "", 30) or None,
        "finished": done is not None or bool(view.summary),
        "ok": done.get("ok") if done is not None else None,
        "total_s": total_s,
        "start_ts": _num(start.get("ts")) if start else (view.events[0]["ts"] if view.events
                                                         and _num(view.events[0].get("ts")) is not None else None),
        "stages": [{"stage": scrub(s, 40), "seconds": round(v, 3)} for s, v in stages],
        "n_candidates": view.summary.get("n_candidates"),
        "sites": m["sites"],
        "risk": risk_status(view),
        "batches": m["batches"],
        "n_batches": sum(m["batches"].values()),
        "rollbacks": [{**r, "reason": scrub(r.get("reason") or "", 240)} for r in m["rollbacks"]],
        "tests": {"final": None if final is None else {**final, "summary": scrub(final.get("summary") or "", 200)},
                  "runs": m["tests"]["runs"], "passed": m["tests"]["passed"], "failed": m["tests"]["failed"],
                  "green": None if final is None else final.get("passed")},
        "quality": {"recall": m["recall"]["sites"], "precision": precision(view, "sites"),
                    "retrieval_recall": m["recall"]["retrieval"],
                    "retrieval_precision": precision(view, "retrieval")},
        "skips": skip_reasons(view, top),
        "top_risks": [{**r, "loc": scrub(r["loc"], 120), "skip_reason": scrub(r["skip_reason"], 160)}
                      for r in m["top_risks"]],
        "guard": guard_info(view),
    }
