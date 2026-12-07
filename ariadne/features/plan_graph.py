"""Render a migration plan as a diagram: Mermaid flowchart, Graphviz DOT or Mermaid gantt.

Usage::

    ariadne plan-graph --run runs/offline-migrate-final                    # Mermaid flowchart on stdout
    ariadne plan-graph --run runs/offline-migrate-final/plan.json --format dot --out plan.dot
    ariadne plan-graph --run RUN --format gantt --fence --out batches.md   # gantt of batch order
    ariadne plan-graph --run RUN --level files --risk medium,high --status rolled_back
    ariadne plan-graph --run RUN --format json                             # the graph model itself

``--run`` is a run directory (reads ``plan.json``, falling back to the ``batches`` of
``report.json``) or a plan/report JSON file. Site details (path, line, snippet, risk,
status) come from ``sites.json`` next to it (or ``--sites FILE``, or ``report.json``'s
``sites``); without them they are derived from the site id (``<path>::<symbol>::<n>#<line>``)
and the batch's outcome. Everything is read-only.

Flowchart (``mermaid`` / ``dot``): batches -> sites -> files, a dotted chain shows the batch
order. ``--level`` picks the granularity: ``sites`` (default), ``files`` (batch -> file with
the number of sites on the edge) or ``batches`` (only the ordered chain). Fill colour shows
``--color-by`` (``status`` by default, or ``risk``); the border shows the other dimension.
Files take the worst risk and the most alarming status of their sites. ``--max-sites``
caps the sites drawn per batch (the rest collapse into one "+N more" node).

Gantt (``gantt``): one bar per batch in plan order, length = the batch's test-gate
``duration_s`` (pending batches use ``pending_s`` as an estimate), sections follow runs of
the same risk; kept = done, rolled back = crit, skipped = milestone, pending = active.

Without ``--out`` the diagram goes to stdout; with ``--out`` it is written to that file and a
JSON summary is printed. Snippets and notes from the repo pass through
``ariadne.guard.policy.redact``. Config (``features.plan-graph``): ``max_sites``,
``snippet_chars``, ``pending_s``, ``direction``.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "plan-graph",
    "summary": "render a plan/run as a Mermaid or Graphviz flowchart (batches -> sites -> files) or a Mermaid gantt",
    "commands": ["plan-graph"],
}

MERMAID_MAX_EDGES = 500  # Mermaid's default ``maxEdges``; bigger graphs fail to render
DEFAULTS: dict[str, Any] = {"max_sites": 12, "snippet_chars": 48, "pending_s": 60.0, "direction": "LR"}

FORMATS = ("mermaid", "dot", "gantt", "json")
LEVELS = ("sites", "files", "batches")
RISKS = ("low", "medium", "high")
BATCH_STATUSES = ("pending", "kept", "rolled_back", "skipped")
SITE_STATUSES = ("pending", "applied", "rolled_back", "skipped", "failed")
_RISK_RANK = {r: i for i, r in enumerate(RISKS)}
# Most alarming first: a file shows the worst outcome among its sites.
_STATUS_ALARM = ("failed", "rolled_back", "pending", "skipped", "applied")
_RUN_ARTIFACTS = frozenset({"plan.json", "sites.json", "report.json", "report.md", "summary.json", "eval.json",
                            "events.jsonl", "diff.patch", "candidates.json"})
_SITE_FROM_BATCH = {"kept": "applied", "rolled_back": "rolled_back", "skipped": "skipped", "pending": "pending"}


@dataclass
class Node:
    id: str
    kind: str                      # "batch" | "site" | "file" | "more"
    label: list[str]               # display lines (raw text; renderers escape)
    risk: str = "medium"
    status: str = "pending"
    ref: str = ""                  # batch id / site id / file path


@dataclass
class Edge:
    src: str
    dst: str
    label: str = ""
    style: str = "solid"           # "solid" | "order"


@dataclass
class PlanGraph:
    title: str
    planner: str
    batches: list[dict[str, Any]]
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    truncated_sites: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "planner": self.planner, "notes": self.notes,
                "truncated_sites": self.truncated_sites,
                "counts": counts(self),
                "nodes": [asdict(n) for n in self.nodes], "edges": [asdict(e) for e in self.edges]}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    except UnicodeDecodeError as e:
        raise ValueError(f"{path} is not UTF-8 text: {e}") from e


def _plan_from_doc(doc: Any, path: Path) -> dict[str, Any]:
    if not isinstance(doc, dict) or not isinstance(doc.get("batches"), list):
        raise ValueError(f"{path} has no 'batches' list (expected a plan.json or report.json)")
    for i, b in enumerate(doc["batches"]):
        if not isinstance(b, dict) or not isinstance(b.get("id"), str):
            raise ValueError(f"{path}: batch #{i} is not an object with a string 'id'")
    return doc


def _sites_from_doc(doc: Any) -> list[dict[str, Any]] | None:
    if isinstance(doc, dict):
        doc = doc.get("sites")
    if isinstance(doc, list):
        return [s for s in doc if isinstance(s, dict) and isinstance(s.get("id"), str)]
    return None


def load_plan(source: Path, sites_file: Path | None = None) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[str]]:
    """Return (plan-like dict with 'batches', sites by id, notes) from a run dir or JSON file."""
    notes: list[str] = []
    if source.is_dir():
        plan_path = source / "plan.json"
        if not plan_path.is_file():
            plan_path = source / "report.json"
            if not plan_path.is_file():
                raise ValueError(f"{source} has neither plan.json nor report.json")
            notes.append("plan.json missing: batches taken from report.json")
        base = source
    elif source.is_file():
        plan_path, base = source, source.parent
    else:
        raise ValueError(f"not found: {source}")
    raw = _read_json(plan_path)
    plan = _plan_from_doc(raw, plan_path)

    sites: list[dict[str, Any]] | None = None
    if sites_file is not None:
        if not sites_file.is_file():
            raise ValueError(f"sites file not found: {sites_file}")
        sites = _sites_from_doc(_read_json(sites_file))
        if sites is None:
            raise ValueError(f"{sites_file} has no list of sites")
    elif (base / "sites.json").is_file():
        sites = _sites_from_doc(_read_json(base / "sites.json"))
    if sites is None:
        sites = _sites_from_doc(raw)
    if sites is None and (base / "report.json").is_file() and plan_path.name != "report.json":
        sites = _sites_from_doc(_read_json(base / "report.json"))
    if sites is None:
        notes.append("no sites.json: site details derived from site ids and batch outcomes")
    return plan, {s["id"]: s for s in sites or []}, notes


def parse_site_id(site_id: str) -> tuple[str, int]:
    """``<path>::<symbol>::<n>#<line>`` -> (path, line); unknown parts become ('?', 0)."""
    head, _, line = site_id.rpartition("#")
    path = (head or site_id).split("::", 1)[0] or "?"
    return path, int(line) if line.isdigit() else 0


def site_view(site_id: str, batch: dict[str, Any], known: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Merge a site's details from sites.json with fallbacks from its id and batch."""
    s = known.get(site_id, {})
    path, line = parse_site_id(site_id)
    risk = s.get("risk") if s.get("risk") in RISKS else batch.get("risk", "medium")
    status = s.get("status") if s.get("status") in SITE_STATUSES else \
        _SITE_FROM_BATCH.get(str(batch.get("status")), "pending")
    return {"id": site_id, "path": str(s.get("path") or path), "line": int(s.get("line") or line),
            "snippet": str(s.get("snippet") or ""), "risk": risk if risk in RISKS else "medium",
            "status": status, "skip_reason": str(s.get("skip_reason") or "")}


def _split(value: str | None, allowed: tuple[str, ...], what: str) -> set[str] | None:
    if not value:
        return None
    items = {v.strip() for v in value.split(",") if v.strip()}
    bad = sorted(items - set(allowed))
    if bad:
        raise ValueError(f"unknown {what}: {', '.join(bad)} (choose from {', '.join(allowed)})")
    return items


def select_batches(plan: dict[str, Any], risks: set[str] | None, statuses: set[str] | None) -> list[dict[str, Any]]:
    """Batches in plan order, filtered by batch risk and batch status."""
    return [b for b in plan["batches"]
            if (risks is None or b.get("risk") in risks) and (statuses is None or b.get("status", "pending") in statuses)]


def _short(text: str, limit: int) -> str:
    from ariadne.guard.policy import redact

    text = " ".join(redact(text).split())
    return text if limit <= 0 or len(text) <= limit else text[: max(limit - 1, 1)] + "…"


def _batch_node(idx: int, b: dict[str, Any]) -> Node:
    tr = b.get("test_result") or {}
    n_sites, n_edits = len(b.get("site_ids") or []), len(b.get("edits") or [])
    label = [f"{b['id']} · {b.get('risk', 'medium')} · {str(b.get('status', 'pending')).replace('_', ' ')}",
             f"{n_sites} site{'s' if n_sites != 1 else ''} · {n_edits} edit{'s' if n_edits != 1 else ''}"]
    if tr.get("tests_ran", "duration_s" in tr):
        label.append(f"tests: {tr.get('n_passed', '?')} passed / {tr.get('n_failed', 0)} failed"
                     f" in {float(tr.get('duration_s') or 0):.0f}s")
    return Node(f"B{idx}", "batch", label, b.get("risk", "medium") if b.get("risk") in RISKS else "medium",
                str(b.get("status", "pending")), b["id"])


def _worst_status(statuses: list[str]) -> str:
    return min(statuses, key=lambda s: _STATUS_ALARM.index(s) if s in _STATUS_ALARM else len(_STATUS_ALARM))


def build_graph(plan: dict[str, Any], known: dict[str, dict[str, Any]], *, level: str = "sites",
                risks: set[str] | None = None, statuses: set[str] | None = None,
                max_sites: int = 12, snippet_chars: int = 48) -> PlanGraph:
    """Build the batches -> sites -> files graph (nodes, edges) for the selected batches."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r} (choose from {', '.join(LEVELS)})")
    spec = plan.get("spec") if isinstance(plan.get("spec"), dict) else {}
    batches = select_batches(plan, risks, statuses)
    g = PlanGraph(title=str(spec.get("title") or spec.get("id") or "migration plan"),
                  planner=str(plan.get("planner") or ""), batches=batches)
    files: dict[str, list[dict[str, Any]]] = {}
    file_edges: dict[tuple[str, str], int] = {}
    prev: Node | None = None
    for i, b in enumerate(batches, 1):
        bn = _batch_node(i, b)
        g.nodes.append(bn)
        if prev is not None:
            g.edges.append(Edge(prev.id, bn.id, style="order"))
        prev = bn
        if level == "batches":
            continue
        views = [site_view(sid, b, known) for sid in b.get("site_ids") or []]
        for v in views:
            files.setdefault(v["path"], []).append(v)
        if level == "files":
            for v in views:
                file_edges[(bn.id, v["path"])] = file_edges.get((bn.id, v["path"]), 0) + 1
            continue
        _add_sites(g, bn, views, max_sites, snippet_chars)
    _add_files(g, files, file_edges, level)
    return g


def _add_sites(g: PlanGraph, bn: Node, views: list[dict[str, Any]], max_sites: int, snippet_chars: int) -> None:
    shown = views if max_sites <= 0 else views[:max_sites]
    for v in shown:
        sid = f"S{len(g.nodes)}"
        label = [f"{Path(v['path']).name}:{v['line']}"]
        if v["snippet"]:
            label.append(_short(v["snippet"], snippet_chars))
        g.nodes.append(Node(sid, "site", label, v["risk"], v["status"], v["id"]))
        g.edges.append(Edge(bn.id, sid))
        v["_node"] = sid
    hidden = views[len(shown):]
    if hidden:
        g.truncated_sites += len(hidden)
        mid = f"M{bn.id[1:]}"
        g.nodes.append(Node(mid, "more", [f"+{len(hidden)} more site{'s' if len(hidden) != 1 else ''}"],
                            max((v["risk"] for v in hidden), key=_RISK_RANK.__getitem__),
                            _worst_status([v["status"] for v in hidden]), bn.ref))
        g.edges.append(Edge(bn.id, mid))
        for v in hidden:
            v["_node"] = mid


def _add_files(g: PlanGraph, files: dict[str, list[dict[str, Any]]],
               file_edges: dict[tuple[str, str], int], level: str) -> None:
    for i, (path, views) in enumerate(sorted(files.items()), 1):
        fid = f"F{i}"
        g.nodes.append(Node(fid, "file", [_short(path, 0), f"{len(views)} site{'s' if len(views) != 1 else ''}"],
                            max((v["risk"] for v in views), key=_RISK_RANK.__getitem__),
                            _worst_status([v["status"] for v in views]), path))
        if level == "sites":
            seen: set[str] = set()
            for v in views:
                if v["_node"] not in seen:
                    seen.add(v["_node"])
                    g.edges.append(Edge(v["_node"], fid))
    if level == "files":
        ids = {n.ref: n.id for n in g.nodes if n.kind == "file"}
        for (bid, path), n in file_edges.items():
            g.edges.append(Edge(bid, ids[path], label=f"{n} site{'s' if n != 1 else ''}"))


def counts(g: PlanGraph) -> dict[str, int]:
    kinds = [n.kind for n in g.nodes]
    return {"batches": kinds.count("batch"), "sites": kinds.count("site"), "files": kinds.count("file"),
            "nodes": len(g.nodes), "edges": len(g.edges)}


def render(g: PlanGraph, fmt: str, *, color_by: str = "status", direction: str = "LR",
           legend: bool = True, fence: bool = False, pending_s: float = 60.0) -> str:
    """Render the graph in one of ``FORMATS``."""
    from ariadne.features import _plan_graph_render as r

    if fmt == "json":
        return json.dumps(g.to_dict(), indent=2, default=str) + "\n"
    if fmt == "dot":
        return r.to_dot(g, color_by=color_by, direction=direction, legend=legend)
    if fmt == "gantt":
        text = r.to_gantt(g, pending_s=pending_s)
    elif fmt == "mermaid":
        text = r.to_mermaid(g, color_by=color_by, direction=direction, legend=legend)
    else:
        raise ValueError(f"unknown format {fmt!r} (choose from {', '.join(FORMATS)})")
    return f"```mermaid\n{text}```\n" if fence else text


def cmd_plan_graph(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "plan-graph", DEFAULTS)
    direction = (args.direction or str(conf["direction"])).upper()
    if direction not in ("LR", "TB", "RL", "BT"):
        raise ValueError(f"bad direction {direction!r} (LR, TB, RL or BT)")
    plan, known, notes = load_plan(args.run, args.sites)
    g = build_graph(plan, known, level=args.level,
                    risks=_split(args.risk, RISKS, "risk"),
                    statuses=_split(args.status, BATCH_STATUSES, "batch status"),
                    max_sites=int(args.max_sites if args.max_sites is not None else conf["max_sites"]),
                    snippet_chars=int(conf["snippet_chars"]))
    if args.format == "mermaid" and len(g.edges) > MERMAID_MAX_EDGES:
        notes.append(f"{len(g.edges)} edges exceed Mermaid's default maxEdges ({MERMAID_MAX_EDGES}): "
                     "use --level files, --max-sites or a filter, or raise maxEdges in your renderer")
    g.notes = notes
    text = render(g, args.format, color_by=args.color_by, direction=direction, legend=not args.no_legend,
                  fence=args.fence, pending_s=float(conf["pending_s"]))
    if args.out is None:
        print(text, end="")
        return 0
    out = args.out.expanduser().resolve()
    source = args.run.expanduser().resolve()
    base = source if source.is_dir() else source.parent
    if out.is_dir() or out == source or (out.parent == base and out.name in _RUN_ARTIFACTS):
        raise ValueError(f"--out {out} would overwrite the plan or a run artifact; write the diagram elsewhere")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    _emit({"out": str(out), "format": args.format, "level": args.level, "title": g.title,
           "planner": g.planner, **counts(g), "truncated_sites": g.truncated_sites, "notes": notes})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("plan-graph", help="render a plan.json or run dir as a Mermaid/DOT flowchart "
                                          "(batches -> sites -> files) or a Mermaid gantt of batch order")
    p.add_argument("--run", type=Path, required=True, help="run directory, plan.json or report.json")
    p.add_argument("--sites", type=Path, default=None, help="sites.json to use (default: next to the plan)")
    p.add_argument("--format", choices=FORMATS, default="mermaid", help="output format (default mermaid)")
    p.add_argument("--out", type=Path, default=None, help="write the diagram here and print a JSON summary")
    p.add_argument("--level", choices=LEVELS, default="sites",
                   help="flowchart granularity: sites (batch->site->file), files (batch->file), batches")
    p.add_argument("--color-by", choices=("status", "risk"), default="status",
                   help="fill colour dimension; the border shows the other one (default status)")
    p.add_argument("--risk", default=None, help="only batches of these risks, e.g. medium,high")
    p.add_argument("--status", default=None, help="only batches with these statuses, e.g. kept,rolled_back")
    p.add_argument("--max-sites", type=int, default=None,
                   help="max sites drawn per batch, rest collapse into '+N more' (0 = all; default config, 12)")
    p.add_argument("--direction", default=None, help="flowchart direction LR|TB|RL|BT (default config, LR)")
    p.add_argument("--no-legend", action="store_true", help="omit the colour legend")
    p.add_argument("--fence", action="store_true", help="wrap Mermaid output in a ```mermaid code fence")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_plan_graph)
