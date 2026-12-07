"""Site inputs shared by ``hotspots``, ``owners`` and ``estimate``: a run's sites, or a fresh scan.

``load_site_set`` returns a :class:`SiteSet` either from a run directory (``sites.json`` plus the
batches of ``plan.json``) or from an AST usage scan of a spec's ``source_api`` over a repo. Scanned
sites get the pipeline's offline risk heuristic (``plan.risk.classify_sites`` without SIE), with the
enclosing function as the chunk symbol so the keyword signals see it, and proposed batches from
``plan.risk.make_batches``. ``enclosing_functions`` maps each site to the innermost Python function
around it (``complexity`` helpers), relocating lines whose snippet moved.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ariadne.features._complexity_metrics import FunctionMetrics

RISKS = ("low", "medium", "high")
DEFAULT_RISK = "medium"
RELOCATE_WINDOW = 40


@dataclass
class SiteSet:
    """Sites to analyse plus where they came from."""
    sites: list[dict[str, Any]]
    batches: list[dict[str, Any]]
    repo: Path | None
    source: str                     # "run" | "scan"
    spec_id: str = ""
    run_dir: Path | None = None
    notes: list[str] = field(default_factory=list)


def site_id(site: dict[str, Any]) -> str:
    return str(site.get("id") or f"{site['path']}#{site['line']}")


def site_risk(site: dict[str, Any]) -> str:
    risk = str(site.get("risk") or "")
    return risk if risk in RISKS else DEFAULT_RISK


def _plan_batches(run_dir: Path) -> tuple[list[dict[str, Any]], str]:
    """(batches, spec id) from ``plan.json``; empty when the run has no plan."""
    path = run_dir / "plan.json"
    if not path.is_file():
        return [], ""
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(plan, dict):
        raise ValueError(f"{path}: expected a JSON object")
    batches = [{"id": str(b.get("id", "")), "risk": str(b.get("risk", "")),
                "site_ids": [str(x) for x in b.get("site_ids") or []], "status": str(b.get("status", ""))}
               for b in plan.get("batches") or [] if isinstance(b, dict)]
    spec = plan.get("spec") if isinstance(plan.get("spec"), dict) else {}
    return batches, str(spec.get("id") or "")


def scan_sites(repo: Path, spec_path: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(sites, proposed batches) for every AST usage of the spec's source_api, risk-classified offline."""
    from ariadne.core.types import Site
    from ariadne.features.complexity import spec_sites
    from ariadne.plan.risk import classify_sites, make_batches

    raw = spec_sites(repo, spec_path)
    funcs = enclosing_functions(repo, raw)
    objs = []
    for s in raw:
        fm = funcs.get(s["id"])
        symbol, start = (fm.qualname, fm.start_line) if fm else ("<module>", 1)
        objs.append(Site(id=s["id"], chunk_id=f"{s['path']}::{symbol}::{start}", path=s["path"], line=s["line"],
                         snippet=s["snippet"], confirmed_by=["ast"]))
    classify_sites(objs, None, cfg)
    batches = [{"id": b.id, "risk": b.risk, "site_ids": list(b.site_ids), "status": "proposed"}
               for b in make_batches(objs, cfg)]
    return [o.to_dict() for o in objs], batches


def load_site_set(cfg: dict[str, Any], run: Path | None, repo: Path | None, spec: Path | None,
                  *, need_repo: bool = True) -> SiteSet:
    """Sites from ``run`` (repo from ``repo`` or the run's summary.json), else a scan of ``repo`` + ``spec``."""
    from ariadne.features.residue_scan import load_run_sites, resolve_repo

    if run is not None and spec is not None:
        raise ValueError("give either --run or --spec (with --repo), not both")
    if run is not None:
        run_dir = run.expanduser().resolve()
        sites = load_run_sites(run_dir)
        batches, spec_id = _plan_batches(run_dir)
        try:
            root: Path | None = resolve_repo(repo, run_dir)
        except ValueError:
            if need_repo:
                raise
            root = None
        return SiteSet(sites, batches, root, "run", spec_id, run_dir)
    if spec is None or repo is None:
        raise ValueError("pass --run RUN_DIR, or --repo REPO with --spec SPEC")
    from ariadne.pipeline import load_spec

    root = repo.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"repo is not a directory: {root}")
    spec_id = load_spec(spec).id
    sites, batches = scan_sites(root, spec, cfg)
    return SiteSet(sites, batches, root, "scan", spec_id,
                   notes=["sites from an AST usage scan; risk from the offline keyword heuristic; "
                          "batches proposed by make_batches"])


def enclosing_functions(repo: Path, sites: list[dict[str, Any]]) -> dict[str, FunctionMetrics | None]:
    """Site id -> innermost enclosing function (``None`` = module level, non-Python or unparsable)."""
    from ariadne.features._complexity_metrics import innermost
    from ariadne.features.complexity import locate, measure_file

    cache: dict[str, Any] = {}
    out: dict[str, FunctionMetrics | None] = {}
    for s in sites:
        rel = str(s["path"])
        if not rel.endswith(".py"):
            out[site_id(s)] = None
            continue
        if rel not in cache:
            cache[rel] = measure_file(repo, rel)
        info = cache[rel]
        if info.error:
            out[site_id(s)] = None
            continue
        line, _ = locate(int(s["line"]), str(s.get("snippet") or ""), info.lines, RELOCATE_WINDOW)
        out[site_id(s)] = innermost(info.functions, line)
    return out
