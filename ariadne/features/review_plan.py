"""Human review of a migration plan before acting: approve or reject sites and batches.

Usage::

    ariadne review --run RUN                          # status: decision counts per batch
    ariadne review --run RUN --list                   # batches, sites, decisions, edit previews (JSON)
    ariadne review --run RUN --list --text            # the same, readable in a terminal
    ariadne review --run RUN --list --batch b03,b04 --undecided
    ariadne review --run RUN --approve b01,b02
    ariadne review --run RUN --reject 'pkg/auth.py*' --reason "auth flow needs a manual port"
    ariadne review --run RUN --clear b02              # back to undecided (also recorded)
    ariadne review --run RUN --export OUT             # OUT/plan.reviewed.json (or the file OUT)
    ariadne review --run RUN --export OUT --approved-only --require-decided

``--run`` is a run directory holding ``plan.json`` (``--plan FILE`` overrides) and, when
present, ``sites.json`` for site details. IDS are comma-separated and repeatable; each one is
a batch id (``b03``: every site of that batch), a site id, or a glob over site ids
(``pkg/client.py*``). An id that matches nothing is an error (exit 2).

Decisions go to ``<run>/review.json`` (``--review-file`` overrides) as an append-only history:
every ``--approve``/``--reject``/``--clear`` appends one entry with a UTC timestamp, the plan's
sha256, the resolved site ids, the (redacted) reason and ``--reviewer``. The latest entry about a site
wins. If ``plan.json`` changed after a decision, the output says so (``plan_changed``).

``--export`` writes a plan that ``ariadne apply --plan`` (``Plan.from_dict``) consumes:

* rejected sites are removed from their batch; a batch left without sites is dropped;
* an edit that touches a rejected site is dropped, and any other site that edit covered is
  skipped too (applying the rest of its edits would land half a change) -- this cascades;
* kept batches are reset to ``pending`` with an empty ``test_result`` so they can be re-run;
* a top-level ``sites`` list carries every site, rejected ones as ``status: "skipped"`` with
  ``skip_reason: "rejected in review: <reason>"``; a ``review`` block records provenance.

``--approved-only`` treats undecided sites as rejected; ``--require-decided`` refuses to
export (exit 1) while any planned site is undecided. Snippets, edit previews and reasons in
the output pass through ``ariadne.guard.policy.redact``. Config (``features.review``):
``preview_lines``, ``snippet_chars``, ``review_file``, ``export_name``.
"""
from __future__ import annotations

import argparse
import difflib
import fnmatch
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import utc_now_iso as _now

FEATURE = {
    "name": "review",
    "summary": "human review of a plan: list batches/edits, approve or reject sites/batches, export plan.reviewed.json",
    "commands": ["review"],
}

DEFAULTS: dict[str, Any] = {
    "preview_lines": 12,
    "snippet_chars": 160,
    "review_file": "review.json",
    "export_name": "plan.reviewed.json",
}

REVIEW_VERSION = 1
ACTIONS = ("approve", "reject", "clear")
_DECISION_OF = {"approve": "approved", "reject": "rejected"}
_GLOB_CHARS = set("*?[")
_RUN_ARTIFACTS = frozenset({"plan.json", "sites.json", "report.json", "report.md", "summary.json", "eval.json",
                            "events.jsonl", "diff.patch", "candidates.json"})


@dataclass
class RunPlan:
    """A plan.json with an index of its sites and batches."""
    path: Path
    raw: dict[str, Any]
    sha256: str
    sites: dict[str, dict[str, Any]]          # site id -> site dict (sites.json or derived)
    batch_of: dict[str, str]                  # planned site id -> batch id
    order: list[str] = field(default_factory=list)  # planned site ids in plan order

    @property
    def batches(self) -> list[dict[str, Any]]:
        return self.raw["batches"]

    def batch(self, batch_id: str) -> dict[str, Any] | None:
        return next((b for b in self.batches if b.get("id") == batch_id), None)


def _read_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ValueError(f"{what} not found: {path}") from e
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{what} is not valid JSON: {path}: {e}") from e


def _derived_site(site_id: str) -> dict[str, Any]:
    """Site details from an id ``<path>::<symbol>::<n>#<line>`` when sites.json is missing."""
    chunk, _, line = site_id.rpartition("#")
    path = chunk.split("::", 1)[0] if chunk else site_id
    return {"id": site_id, "chunk_id": chunk, "path": path, "line": int(line) if line.isdigit() else 0,
            "snippet": "", "risk": "medium", "tags": [], "status": "pending", "skip_reason": ""}


def _validate_plan(raw: Any, path: Path) -> None:
    if not isinstance(raw, dict) or not isinstance(raw.get("batches"), list) or "spec" not in raw:
        raise ValueError(f"{path} is not a plan (needs 'spec' and a 'batches' list)")
    seen: set[str] = set()
    for b in raw["batches"]:
        if not isinstance(b, dict) or not isinstance(b.get("id"), str) or not isinstance(b.get("site_ids"), list):
            raise ValueError(f"{path}: every batch needs an 'id' and a 'site_ids' list")
        if b["id"] in seen:
            raise ValueError(f"{path}: duplicate batch id {b['id']!r}")
        seen.add(b["id"])


def load_run(run: Path, plan: Path | None = None) -> RunPlan:
    """Read ``plan.json`` (or ``plan``) and ``sites.json`` from a run directory."""
    run = Path(run)
    if not run.is_dir():
        raise ValueError(f"run directory not found: {run}")
    plan_path = Path(plan) if plan else run / "plan.json"
    try:
        data = plan_path.read_bytes()
    except FileNotFoundError as e:
        raise ValueError(f"plan not found: {plan_path}") from e
    raw = _read_json(plan_path, "plan")
    _validate_plan(raw, plan_path)
    sites_file = run / "sites.json"
    listed = _read_json(sites_file, "sites") if sites_file.is_file() else []
    if not isinstance(listed, list):
        raise ValueError(f"{sites_file} must hold a list of sites")
    sites = {s["id"]: s for s in listed if isinstance(s, dict) and isinstance(s.get("id"), str)}
    batch_of: dict[str, str] = {}
    order: list[str] = []
    for b in raw["batches"]:
        for sid in b["site_ids"]:
            if sid not in batch_of:
                batch_of[sid] = b["id"]
                order.append(sid)
            sites.setdefault(sid, _derived_site(sid))
    return RunPlan(plan_path, raw, hashlib.sha256(data).hexdigest(), sites, batch_of, order)


def split_ids(values: list[str] | None) -> list[str]:
    """``["b01,b02", "x"]`` -> ``["b01", "b02", "x"]`` (blank items dropped, order kept, deduplicated)."""
    out: list[str] = []
    for value in values or []:
        for item in value.split(","):
            item = item.strip()
            if item and item not in out:
                out.append(item)
    return out


def resolve_ids(tokens: list[str], rp: RunPlan) -> list[str]:
    """Expand batch ids, site ids and globs to site ids (plan order); unknown tokens raise ValueError."""
    known = rp.order + [s for s in rp.sites if s not in rp.batch_of]
    picked: set[str] = set()
    unknown: list[str] = []
    for tok in tokens:
        batch = rp.batch(tok)
        if batch is not None:
            matched = list(batch["site_ids"])
        elif tok in rp.sites:
            matched = [tok]
        elif _GLOB_CHARS & set(tok):
            matched = [s for s in known if fnmatch.fnmatchcase(s, tok)]
        else:
            matched = []
        if not matched:
            unknown.append(tok)
        picked.update(matched)
    if unknown:
        raise ValueError(f"no batch or site matches: {', '.join(unknown)}")
    return [s for s in known if s in picked]


def load_review(path: Path) -> dict[str, Any]:
    """The review document; an empty history when the file does not exist yet."""
    if not path.exists():
        return {"version": REVIEW_VERSION, "history": []}
    doc = _read_json(path, "review file")
    if not isinstance(doc, dict) or not isinstance(doc.get("history"), list):
        raise ValueError(f"{path} is not a review file (needs a 'history' list)")
    return doc


def _write_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def record(doc: dict[str, Any], rp: RunPlan, action: str, tokens: list[str], *, reason: str = "",
           reviewer: str = "") -> dict[str, Any]:
    """Append one decision entry (resolved against ``rp``) to ``doc`` and return it."""
    from ariadne.guard.policy import redact

    if action not in ACTIONS:
        raise ValueError(f"unknown review action {action!r}")
    if action == "reject" and not reason.strip():
        raise ValueError("--reject needs --reason TEXT")
    entry = {
        "ts": _now(), "action": action, "ids": tokens, "site_ids": resolve_ids(tokens, rp),
        "reason": redact(reason.strip()), "reviewer": reviewer.strip(), "plan_sha256": rp.sha256,
    }
    doc.setdefault("history", []).append(entry)
    return entry


def decisions(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Latest decision per site id: ``{"decision": "approved"|"rejected", "reason", "ts", "reviewer"}``."""
    state: dict[str, dict[str, Any]] = {}
    for entry in doc.get("history", []):
        if not isinstance(entry, dict):
            continue
        action = entry.get("action")
        for sid in entry.get("site_ids") or []:
            if action == "clear":
                state.pop(sid, None)
            elif action in _DECISION_OF:
                state[sid] = {"decision": _DECISION_OF[action], "reason": entry.get("reason", ""),
                              "ts": entry.get("ts", ""), "reviewer": entry.get("reviewer", "")}
    return state


def _plan_changed(doc: dict[str, Any], rp: RunPlan) -> bool:
    hashes = [e.get("plan_sha256") for e in doc.get("history", []) if isinstance(e, dict) and e.get("plan_sha256")]
    return bool(hashes) and hashes[-1] != rp.sha256


def _batch_decision(site_ids: list[str], state: dict[str, dict[str, Any]]) -> str:
    seen = {state.get(s, {}).get("decision", "pending") for s in site_ids}
    if not seen:
        return "empty"
    return seen.pop() if len(seen) == 1 else "partial"


def _counts(rp: RunPlan, state: dict[str, dict[str, Any]]) -> dict[str, int]:
    out = {"approved": 0, "rejected": 0, "pending": 0}
    for sid in rp.order:
        out[state.get(sid, {}).get("decision", "pending")] += 1
    return out


def status_view(rp: RunPlan, doc: dict[str, Any], review_path: Path) -> dict[str, Any]:
    """Decision counts overall and per batch."""
    from ariadne.guard.policy import redact

    state = decisions(doc)
    orphaned = sorted(s for s in state if s not in rp.batch_of)
    return {
        "run": str(rp.path.parent), "plan": str(rp.path), "review_file": str(review_path),
        "n_batches": len(rp.batches), "n_sites": len(rp.order), "n_history": len(doc.get("history", [])),
        "plan_changed": _plan_changed(doc, rp), "counts": _counts(rp, state),
        "batches": [{"id": b["id"], "risk": b.get("risk", ""), "n_sites": len(b["site_ids"]),
                     "decision": _batch_decision(b["site_ids"], state)} for b in rp.batches],
        "rejected": [{"site": s, "batch": rp.batch_of[s], "reason": redact(state[s]["reason"])}
                     for s in rp.order if state.get(s, {}).get("decision") == "rejected"],
        "orphaned_decisions": orphaned,
    }


def edit_preview(edit: dict[str, Any], max_lines: int) -> list[str]:
    """A redacted unified diff of one edit, truncated to ``max_lines`` lines."""
    from ariadne.guard.policy import redact

    old = str(edit.get("old_text", "")).splitlines()
    new = str(edit.get("new_text", "")).splitlines()
    start = int(edit.get("start_line", 1) or 1)
    lines = [ln for ln in difflib.unified_diff(old, new, lineterm="", n=1)][2:]  # drop ---/+++ headers
    lines = [f"@@ line {start} @@" if ln.startswith("@@") else ln for ln in lines]
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... {len(lines) - max_lines} more line(s)"]
    return [redact(ln) for ln in lines]


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: max(n - 3, 0)] + "..."


def _site_row(sid: str, rp: RunPlan, state: dict[str, dict[str, Any]], fc: dict[str, Any]) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    s = rp.sites.get(sid) or _derived_site(sid)
    d = state.get(sid, {})
    return {"id": sid, "path": s.get("path", ""), "line": s.get("line", 0), "risk": s.get("risk", ""),
            "tags": s.get("tags", []), "status": s.get("status", ""),
            "snippet": redact(_clip(s.get("snippet", ""), int(fc["snippet_chars"]))),
            "decision": d.get("decision", "pending"), "reason": redact(d.get("reason", "")),
            "decided_at": d.get("ts", "")}


def list_view(rp: RunPlan, doc: dict[str, Any], fc: dict[str, Any], *, batches: list[str] | None = None,
              undecided: bool = False) -> dict[str, Any]:
    """Batches with their sites, decisions and edit previews (optionally filtered)."""
    from ariadne.guard.policy import redact

    for bid in batches or []:
        if rp.batch(bid) is None:
            raise ValueError(f"unknown batch id: {bid}")
    state = decisions(doc)
    out: list[dict[str, Any]] = []
    for b in rp.batches:
        if batches and b["id"] not in batches:
            continue
        decision = _batch_decision(b["site_ids"], state)
        if undecided and decision not in ("pending", "partial"):
            continue
        out.append({
            "id": b["id"], "risk": b.get("risk", ""), "status": b.get("status", ""), "decision": decision,
            "notes": redact(str(b.get("notes", ""))),
            "sites": [_site_row(s, rp, state, fc) for s in b["site_ids"]],
            "edits": [{"path": e.get("path", ""), "lines": f"{e.get('start_line')}-{e.get('end_line')}",
                       "site_ids": e.get("site_ids", []), "rationale": redact(str(e.get("rationale", ""))),
                       "preview": edit_preview(e, int(fc["preview_lines"]))} for e in b.get("edits", [])],
        })
    unbatched = [s for s in rp.sites if s not in rp.batch_of]
    return {"run": str(rp.path.parent), "plan": str(rp.path), "planner": rp.raw.get("planner", ""),
            "spec": (rp.raw.get("spec") or {}).get("id", ""), "plan_changed": _plan_changed(doc, rp),
            "counts": _counts(rp, state), "n_batches": len(out), "batches": out,
            "unbatched_sites": [] if batches else [_site_row(s, rp, state, fc) for s in unbatched]}


def render_text(view: dict[str, Any]) -> str:
    """Terminal rendering of ``list_view``."""
    c = view["counts"]
    lines = [f"plan {view['plan']} (spec {view['spec']}, planner {view['planner']})",
             f"sites: {c['approved']} approved, {c['rejected']} rejected, {c['pending']} pending"]
    if view["plan_changed"]:
        lines.append("WARNING: plan.json changed since the last review decision")
    for b in view["batches"]:
        lines.append("")
        lines.append(f"[{b['id']}] risk={b['risk']} status={b['status']} review={b['decision']}")
        for s in b["sites"]:
            why = f" -- {s['reason']}" if s["reason"] else ""
            lines.append(f"  {s['decision']:<8} {s['id']}  ({s['risk']}){why}")
            if s["snippet"]:
                lines.append(f"           | {s['snippet']}")
        for e in b["edits"]:
            lines.append(f"  edit {e['path']}:{e['lines']}" + (f"  # {e['rationale']}" if e["rationale"] else ""))
            lines.extend(f"    {ln}" for ln in e["preview"])
        if not b["edits"]:
            lines.append("  (no recorded edits)")
    if view["unbatched_sites"]:
        lines.append("")
        lines.append(f"{len(view['unbatched_sites'])} site(s) outside any batch")
    return "\n".join(lines) + "\n"


def _drop_set(rp: RunPlan, state: dict[str, dict[str, Any]], approved_only: bool) -> dict[str, str]:
    """Site id -> skip reason for every planned site the export removes (before cascading)."""
    from ariadne.guard.policy import redact

    out: dict[str, str] = {}
    for sid in rp.order:
        d = state.get(sid)
        if d and d["decision"] == "rejected":
            out[sid] = f"rejected in review: {redact(d['reason'])}"
        elif approved_only and not d:
            out[sid] = "not approved in review (--approved-only)"
    return out


def _cascade(rp: RunPlan, dropped: dict[str, str]) -> None:
    """Drop sites that share an edit with a dropped site, until nothing changes."""
    changed = True
    while changed:
        changed = False
        for b in rp.batches:
            for e in b.get("edits", []):
                ids = e.get("site_ids") or []
                hit = next((s for s in ids if s in dropped), None)
                if hit is None:
                    continue
                for sid in ids:
                    if sid not in dropped:
                        dropped[sid] = f"skipped in review: shares an edit with dropped site {hit}"
                        changed = True


def _export_batch(b: dict[str, Any], dropped: dict[str, str]) -> dict[str, Any] | None:
    site_ids = [s for s in b["site_ids"] if s not in dropped]
    if not site_ids:
        return None
    untouched = len(site_ids) == len(b["site_ids"])
    # an edit without site_ids cannot be attributed, so it survives only in an untouched batch
    edits = [e for e in b.get("edits", [])
             if (not any(s in dropped for s in e["site_ids"]) if e.get("site_ids") else untouched)]
    return {**b, "site_ids": site_ids, "edits": edits, "status": "pending", "test_result": {}}


def _export_sites(rp: RunPlan, dropped: dict[str, str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sid, s in rp.sites.items():
        site = dict(s)
        if sid in dropped:
            site.update(status="skipped", skip_reason=dropped[sid])
        elif sid in rp.batch_of:
            prior = site.get("skip_reason", "") if site.get("status") == "skipped" else ""
            site.update(status="pending", skip_reason=prior)
        out.append(site)
    return out


def build_reviewed_plan(rp: RunPlan, doc: dict[str, Any], review_path: Path, *,
                        approved_only: bool = False) -> dict[str, Any]:
    """The reviewed plan dict (validated with ``Plan.from_dict``)."""
    from ariadne.core.types import Plan

    state = decisions(doc)
    dropped = _drop_set(rp, state, approved_only)
    _cascade(rp, dropped)
    batches = [nb for b in rp.batches if (nb := _export_batch(b, dropped)) is not None]
    n_rejected = sum(1 for s in dropped if state.get(s, {}).get("decision") == "rejected")
    counts = _counts(rp, state)
    notes = (rp.raw.get("notes") or "").rstrip()
    summary = (f"reviewed: {len(dropped)} site(s) removed ({n_rejected} rejected), "
               f"{len(rp.batches) - len(batches)} batch(es) dropped")
    out = {
        **rp.raw, "batches": batches, "notes": f"{notes}\n{summary}".strip(),
        "sites": _export_sites(rp, dropped),
        "review": {
            "source_plan": str(rp.path), "plan_sha256": rp.sha256, "review_file": str(review_path),
            "exported_at": _now(), "approved_only": approved_only, "plan_changed": _plan_changed(doc, rp),
            "counts": counts, "n_removed_sites": len(dropped), "n_batches_in": len(rp.batches),
            "n_batches_out": len(batches), "removed": dropped,
        },
    }
    Plan.from_dict(out)  # what `ariadne apply --plan` will do: fail here, not there
    return out


def export_path(out: Path, fc: dict[str, Any]) -> Path:
    """``out`` itself, or ``out/<export_name>`` when it is a directory (or ends with a separator)."""
    out = Path(out)
    if out.is_dir() or str(out).endswith(os.sep):
        return out / _plain_name(fc["export_name"], "export_name")
    return out


def _plain_name(value: Any, key: str) -> str:
    name = str(value)
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"features.review.{key} must be a plain file name, got {name!r}")
    return name


def _review_path(args: argparse.Namespace, fc: dict[str, Any]) -> Path:
    return Path(args.review_file) if args.review_file else Path(args.run) / _plain_name(fc["review_file"], "review_file")


def _do_decisions(args: argparse.Namespace, rp: RunPlan, doc: dict[str, Any]) -> list[dict[str, Any]]:
    plan = {a: split_ids(getattr(args, a)) for a in ACTIONS}
    sets = {a: set(resolve_ids(ids, rp)) for a, ids in plan.items() if ids}
    for a, b in (("approve", "reject"), ("approve", "clear"), ("reject", "clear")):
        clash = sets.get(a, set()) & sets.get(b, set())
        if clash:
            raise ValueError(f"site(s) both --{a} and --{b}: {', '.join(sorted(clash)[:5])}")
    if args.reason and not plan["reject"]:
        raise ValueError("--reason only applies to --reject")
    return [record(doc, rp, a, ids, reason=(args.reason or "") if a == "reject" else "", reviewer=args.reviewer or "")
            for a, ids in plan.items() if ids]


def _do_export(args: argparse.Namespace, rp: RunPlan, doc: dict[str, Any], review_path: Path,
               fc: dict[str, Any]) -> tuple[dict[str, Any], int]:
    pending = _counts(rp, decisions(doc))["pending"]
    if args.require_decided and pending:
        return {"exported": False, "error": f"{pending} planned site(s) are undecided (--require-decided)"}, 1
    reviewed = build_reviewed_plan(rp, doc, review_path, approved_only=args.approved_only)
    target = export_path(args.export, fc)
    resolved = target.expanduser().resolve()
    if resolved in (rp.path.resolve(), review_path.expanduser().resolve()) or (
            resolved.parent == Path(args.run).resolve() and resolved.name in _RUN_ARTIFACTS):
        raise ValueError(f"--export {target} would overwrite the reviewed plan, the review log or a run artifact")
    _write_atomic(target, reviewed)
    meta = reviewed["review"]
    return {"exported": True, "out": str(target), "n_batches": meta["n_batches_out"],
            "n_batches_dropped": meta["n_batches_in"] - meta["n_batches_out"],
            "n_sites": sum(len(b["site_ids"]) for b in reviewed["batches"]),
            "n_removed_sites": meta["n_removed_sites"], "plan_changed": meta["plan_changed"]}, 0


def cmd_review(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    fc = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    deciding = any(getattr(args, a) for a in ACTIONS)
    if args.list and (deciding or args.export):
        raise ValueError("--list cannot be combined with --approve/--reject/--clear/--export")
    if (args.batch or args.undecided or args.text) and not args.list:
        raise ValueError("--batch, --undecided and --text only apply to --list")
    if (args.approved_only or args.require_decided) and not args.export:
        raise ValueError("--approved-only and --require-decided only apply to --export")
    rp = load_run(args.run, args.plan)
    review_path = _review_path(args, fc)
    doc = load_review(review_path)
    if args.list:
        view = list_view(rp, doc, fc, batches=split_ids(args.batch), undecided=args.undecided)
        if args.text:
            print(render_text(view), end="")
        else:
            _emit(view)
        return 0
    out: dict[str, Any] = {}
    if deciding:
        entries = _do_decisions(args, rp, doc)
        doc.update(version=REVIEW_VERSION, run=str(Path(args.run)), plan=str(rp.path))
        _write_atomic(review_path, doc)
        out["recorded"] = [{"action": e["action"], "ids": e["ids"], "n_sites": len(e["site_ids"])} for e in entries]
    code = 0
    if args.export:
        out["export"], code = _do_export(args, rp, doc, review_path, fc)
    _emit({**out, **status_view(rp, doc, review_path)})
    return code


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("review", help="review a plan before acting: list, approve/reject sites or batches, export")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, required=True, help="run directory with plan.json (and sites.json)")
    p.add_argument("--plan", type=Path, default=None, help="plan JSON to review (default: <run>/plan.json)")
    p.add_argument("--review-file", type=Path, default=None, help="decision log (default: <run>/review.json)")
    p.add_argument("--list", action="store_true", help="show batches, sites, decisions and edit previews")
    p.add_argument("--text", action="store_true", help="with --list: readable text instead of JSON")
    p.add_argument("--batch", action="append", metavar="IDS", help="with --list: only these batch ids")
    p.add_argument("--undecided", action="store_true", help="with --list: only batches with undecided sites")
    for action, verb in (("approve", "approve"), ("reject", "reject"), ("clear", "clear the decision on")):
        p.add_argument(f"--{action}", action="append", metavar="IDS",
                       help=f"{verb} batch ids, site ids or site-id globs (comma-separated, repeatable)")
    p.add_argument("--reason", default=None, help="why the --reject ids are rejected (required with --reject)")
    p.add_argument("--reviewer", default=None, help="who decided (stored in review.json)")
    p.add_argument("--export", type=Path, default=None, metavar="OUT",
                   help="write the reviewed plan to OUT (a directory gets plan.reviewed.json)")
    p.add_argument("--approved-only", action="store_true", help="with --export: drop undecided sites too")
    p.add_argument("--require-decided", action="store_true",
                   help="with --export: exit 1 without writing while any site is undecided")
    p.set_defaults(func=cmd_review)
