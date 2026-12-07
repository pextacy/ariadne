"""Shared plumbing for the plan-transform features (plan-split, plan-reorder, plan-filter,
plan-rebatch, plan-diff).

Private helper (leading underscore: not loaded as a feature). Plans are handled as raw JSON
dicts so that every field the input carries survives a transform, and every plan written is
checked first with the same loader ``ariadne apply`` uses (``Plan.from_dict`` plus its
duplicate-id and status checks), so a transformed plan is always loadable by ``apply`` and
``plan-check``.
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ariadne.features._shared import redact_str as clean

RISKS: tuple[str, ...] = ("low", "medium", "high")
RISK_RANK: dict[str, int] = {r: i for i, r in enumerate(RISKS)}
BATCH_STATUSES: tuple[str, ...] = ("pending", "kept", "rolled_back", "skipped")
# a directory holding any of these is a run directory: transforms never write into it
RUN_MARKERS: tuple[str, ...] = ("events.jsonl", "summary.json", "report.json", "diff.patch", "snapshots")
RUN_ARTIFACTS: frozenset[str] = frozenset({"plan.json", "sites.json", "report.json", "report.md", "events.jsonl",
                                           "diff.patch", "summary.json", "eval.json", "candidates.json"})


def resolve_plan_path(plan: Path | None, run: Path | None = None) -> Path:
    """The plan file from ``--plan`` (a file or a run dir) or ``--run``."""
    if plan is None and run is None:
        raise ValueError("give --plan PLAN.json or --run RUN_DIR")
    if plan is not None and run is not None:
        raise ValueError("give only one of --plan or --run")
    p = (plan if plan is not None else run).expanduser()  # type: ignore[union-attr]
    if p.is_dir():
        p = p / "plan.json"
    if not p.is_file():
        raise ValueError(f"plan not found: {p}")
    return p


def load_doc(path: Path) -> dict[str, Any]:
    """The plan as a raw dict, validated by ``ariadne apply``'s own loader first."""
    from ariadne.features.apply_plan import load_plan

    load_plan(path)  # raises ValueError for anything apply would refuse
    doc = json.loads(path.read_text(encoding="utf-8"))
    for b in doc["batches"]:
        b.setdefault("edits", [])
        b.setdefault("site_ids", [])
        b.setdefault("status", "pending")
        b.setdefault("notes", "")
        b.setdefault("test_result", {})
    return doc


def verify_doc(doc: dict[str, Any], what: str = "output plan") -> None:
    """Raise ValueError unless ``doc`` loads like ``ariadne apply`` loads a plan."""
    from ariadne.core.types import Plan

    try:
        plan = Plan.from_dict(json.loads(json.dumps(doc)))
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise ValueError(f"{what} would not load: {type(e).__name__}: {e}") from e
    ids = [b.id for b in plan.batches]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"{what} would have duplicate batch id(s): {', '.join(dupes)}")
    bad = [b.id for b in plan.batches if b.status not in BATCH_STATUSES]
    if bad:
        raise ValueError(f"{what}: unknown batch status in {', '.join(bad)}")


def load_sites(plan_path: Path, explicit: Path | None) -> dict[str, dict[str, Any]] | None:
    """sites.json by id (``--sites`` or next to the plan); None when there is none."""
    path = explicit.expanduser() if explicit is not None else plan_path.parent / "sites.json"
    if explicit is not None and not path.is_file():
        raise ValueError(f"sites file not found: {path}")
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"sites {path} is not valid JSON: {e}") from e
    if isinstance(data, dict) and isinstance(data.get("sites"), list):
        data = data["sites"]
    if not isinstance(data, list):
        raise ValueError(f"sites {path} must be a JSON list of site objects")
    return {str(s["id"]): s for s in data if isinstance(s, dict) and s.get("id")}


def site_path(site_id: str) -> str:
    """Repo path encoded in a site id (``<path>::<symbol>::<n>#<line>``)."""
    from ariadne.features.plan_graph import parse_site_id

    return parse_site_id(site_id)[0]


def site_path_of(site_id: str, sites: dict[str, dict[str, Any]] | None) -> str:
    s = (sites or {}).get(site_id) or {}
    return str(s.get("path") or site_path(site_id))


def batch_files(batch: dict[str, Any], sites: dict[str, dict[str, Any]] | None = None) -> list[str]:
    """Files a batch touches: its edits' paths, or its sites' paths when it has no edits."""
    paths = {str(e.get("path")) for e in batch.get("edits") or []}
    if not paths:
        paths = {site_path_of(s, sites) for s in batch.get("site_ids") or []}
    return sorted(p for p in paths if p and p != "?")


def edit_key(edit: dict[str, Any]) -> tuple[str, int, str]:
    """How edits are matched across plans: (path, start_line, old_text)."""
    return str(edit.get("path")), int(edit.get("start_line") or 0), str(edit.get("old_text") or "")


def risk_rank(risk: Any) -> int:
    return RISK_RANK.get(str(risk), RISK_RANK["medium"])


def max_risk(risks: list[str]) -> str:
    return max(risks, key=risk_rank) if risks else "medium"


def id_list(raw: str | list[str] | None) -> list[str]:
    """Comma-separated (or repeated) values, stripped, order kept, duplicates removed."""
    items: list[str] = []
    for chunk in ([raw] if isinstance(raw, str) else raw or []):
        for part in str(chunk).split(","):
            part = part.strip()
            if part and part not in items:
                items.append(part)
    return items


def checked_values(raw: str | list[str] | None, allowed: tuple[str, ...], what: str) -> list[str]:
    vals = id_list(raw)
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise ValueError(f"unknown {what}: {', '.join(bad)} (choose from {', '.join(allowed)})")
    return vals


def renumber(batches: list[dict[str, Any]], prefix: str = "b") -> dict[str, str]:
    """Give batches ids ``b01``, ``b02``... in list order (in place); returns old id -> new id."""
    width = max(2, len(str(len(batches))))
    mapping: dict[str, str] = {}
    for i, b in enumerate(batches, start=1):
        new = f"{prefix}{i:0{width}d}"
        mapping[str(b.get("id"))] = new
        b["id"] = new
    return mapping


def append_note(existing: Any, text: str) -> str:
    existing = str(existing or "").strip()
    return f"{existing}; {text}" if existing else text


def add_provenance(doc: dict[str, Any], tool: str, source: Path | str, **details: Any) -> None:
    """Record a transform in the plan's top-level ``provenance`` list (ignored by the loaders)."""
    prov = doc.get("provenance")
    if not isinstance(prov, list):
        prov = []
    prov.append({"tool": tool, "source": str(source),
                 "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **details})
    doc["provenance"] = prov


def derive(doc: dict[str, Any], batches: list[dict[str, Any]]) -> dict[str, Any]:
    """A copy of ``doc`` (spec, planner, notes, extra keys) with the given batches."""
    out = {k: copy.deepcopy(v) for k, v in doc.items() if k != "batches"}
    out["batches"] = batches
    return out


def counts(batches: list[dict[str, Any]]) -> dict[str, Any]:
    by_risk = {r: 0 for r in RISKS}
    for b in batches:
        if b.get("risk") in by_risk:
            by_risk[b["risk"]] += 1
    return {"batches": len(batches), "edits": sum(len(b.get("edits") or []) for b in batches),
            "sites": sum(len(b.get("site_ids") or []) for b in batches), "by_risk": by_risk}


def is_run_dir(d: Path) -> bool:
    return d.is_dir() and any((d / m).exists() for m in RUN_MARKERS)


def check_out_file(out: Path, inputs: list[Path], *, force: bool = False) -> Path:
    """Resolve ``--out``; refuse run dirs, run artifacts, the inputs, and (without --force) existing files."""
    out = out.expanduser().resolve()
    if out.is_dir():
        raise ValueError(f"--out must be a file path, not the directory {out}")
    for p in inputs:
        if out == p.expanduser().resolve():
            raise ValueError(f"--out {out} would overwrite an input")
    if is_run_dir(out.parent):
        raise ValueError(f"--out {out} is inside a run directory; write transformed plans elsewhere")
    if out.name in RUN_ARTIFACTS and out.exists():
        raise ValueError(f"--out {out} would overwrite a run artifact")
    if out.exists() and not force:
        raise ValueError(f"--out {out} already exists (use --force to overwrite)")
    return out


def check_out_dir(out_dir: Path, inputs: list[Path]) -> Path:
    out_dir = out_dir.expanduser().resolve()
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--out-dir {out_dir} is not a directory")
    if is_run_dir(out_dir):
        raise ValueError(f"--out-dir {out_dir} is a run directory; pick a new directory")
    for p in inputs:
        if out_dir == p.expanduser().resolve().parent:
            raise ValueError(f"--out-dir {out_dir} holds the input plan; pick a new directory")
    return out_dir


def write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    return str(path)


def write_plan(path: Path, doc: dict[str, Any]) -> str:
    """Verify with apply's loader, then write."""
    verify_doc(doc)
    return write_json(path, doc)


def emit(rendered: str, out: Path | None, fmt: str, summary: dict[str, Any]) -> None:
    """Print ``rendered`` or, with ``--report-out``, write it and print a short JSON summary."""
    if out is None:
        print(rendered, end="" if rendered.endswith("\n") else "\n")
        return
    out = out.expanduser().resolve()
    if out.is_dir() or out.name in RUN_ARTIFACTS or is_run_dir(out.parent):
        raise ValueError(f"report path must be a new file outside run directories, not {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered if rendered.endswith("\n") else rendered + "\n", encoding="utf-8")
    print(json.dumps({"report": str(out), "format": fmt, **summary}, indent=2, default=str))


def md_cell(text: Any) -> str:
    return clean(text).replace("|", "\\|").replace("`", "'").replace("\n", " ")


def add_config_args(p: Any) -> None:
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")


def add_plan_args(p: Any) -> None:
    p.add_argument("--plan", type=Path, default=None, help="plan.json (or a run dir holding one); read-only")
    p.add_argument("--run", type=Path, default=None, help="run directory: uses its plan.json (read-only)")
    p.add_argument("--sites", type=Path, default=None,
                   help="sites.json for site tags/risks (default: sites.json next to the plan, if any)")


def restrict_batch(batch: dict[str, Any], keep_edit: Any, keep_site: Any) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """A copy of ``batch`` with only the edits ``keep_edit`` accepts.

    A site stays when a kept edit references it, or when no edit of the batch references it
    and ``keep_site`` accepts it; sites referenced only by dropped edits go with them.
    Returns (new batch, dropped edits, dropped site ids).
    """
    kept, dropped = [], []
    for e in batch.get("edits") or []:
        (kept if keep_edit(e) else dropped).append(e)
    covered_kept = {s for e in kept for s in e.get("site_ids") or []}
    covered_any = {s for e in batch.get("edits") or [] for s in e.get("site_ids") or []}
    sites, gone = [], []
    for s in batch.get("site_ids") or []:
        if s in covered_kept or (s not in covered_any and keep_site(s)):
            sites.append(s)
        else:
            gone.append(s)
    out = copy.deepcopy({k: v for k, v in batch.items() if k not in ("edits", "site_ids")})
    out["site_ids"] = sites
    out["edits"] = copy.deepcopy(kept)
    return out, dropped, gone
