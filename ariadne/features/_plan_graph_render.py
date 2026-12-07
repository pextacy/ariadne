"""Renderers for ``plan_graph``: Mermaid flowchart, Graphviz DOT and Mermaid gantt.

Private helper of :mod:`ariadne.features.plan_graph`; it only turns a ``PlanGraph`` into
text and never reads or writes files.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ariadne.features.plan_graph import Node, PlanGraph

# Fill (light) and stroke (dark) colours per status and per risk.
STATUS_FILL = {"kept": "#c8f7c5", "applied": "#c8f7c5", "rolled_back": "#f9c0c0", "failed": "#f4a3a3",
               "skipped": "#e0e0e0", "pending": "#cfe3ff"}
STATUS_STROKE = {"kept": "#2e7d32", "applied": "#2e7d32", "rolled_back": "#c62828", "failed": "#8e0000",
                 "skipped": "#757575", "pending": "#1565c0"}
RISK_FILL = {"low": "#dcedc8", "medium": "#fff3c4", "high": "#ffcdd2"}
RISK_STROKE = {"low": "#2e7d32", "medium": "#f9a825", "high": "#c62828"}
_DEFAULT_FILL, _DEFAULT_STROKE = "#ffffff", "#424242"
_GANTT_BASE = datetime(2000, 1, 1)
_GANTT_TAG = {"kept": "done", "rolled_back": "crit", "skipped": "milestone", "pending": "active"}


def colours(node: Node, color_by: str) -> tuple[str, str]:
    """(fill, stroke) of a node: ``color_by`` decides the fill, the other dimension the border."""
    if color_by == "risk":
        return RISK_FILL.get(node.risk, _DEFAULT_FILL), STATUS_STROKE.get(node.status, _DEFAULT_STROKE)
    return STATUS_FILL.get(node.status, _DEFAULT_FILL), RISK_STROKE.get(node.risk, _DEFAULT_STROKE)


def _class_name(node: Node, color_by: str) -> str:
    first, second = (node.risk, node.status) if color_by == "risk" else (node.status, node.risk)
    # statuses come straight from the plan: keep only identifier characters so a crafted value
    # cannot end the line and inject Mermaid directives (click handlers, links)
    return "c_" + "".join(c if c.isascii() and (c.isalnum() or c == "_") else "_" for c in f"{first}_{second}")


def _legend_entries(g: PlanGraph, color_by: str) -> list[tuple[str, str, str]]:
    """(key, label, fill) for every fill value used in the graph, in a stable order."""
    used = {n.risk if color_by == "risk" else n.status for n in g.nodes}
    table = RISK_FILL if color_by == "risk" else STATUS_FILL
    return [(k, f"{color_by}: {k.replace('_', ' ')}", fill) for k, fill in table.items() if k in used]


def mermaid_escape(text: str) -> str:
    """Escape text for a quoted Mermaid label."""
    text = text.replace("#", "#35;")
    for raw, ent in (("&", "#amp;"), ('"', "#quot;"), ("<", "#lt;"), (">", "#gt;")):
        text = text.replace(raw, ent)
    return " ".join(text.replace("`", "'").split())  # a raw newline would end the node statement


_MERMAID_SHAPES = {"batch": ('["', '"]'), "site": ('("', '")'), "file": ('[["', '"]]'), "more": ('{{"', '"}}')}


def to_mermaid(g: PlanGraph, *, color_by: str = "status", direction: str = "LR", legend: bool = True) -> str:
    lines = ["---", f"title: {json.dumps(g.title)}", "---", f"flowchart {direction}"]
    classes: dict[str, tuple[str, str]] = {}
    for n in g.nodes:
        open_, close = _MERMAID_SHAPES.get(n.kind, ('["', '"]'))
        cls = _class_name(n, color_by)
        classes[cls] = colours(n, color_by)
        label = "<br/>".join(mermaid_escape(part) for part in n.label)
        lines.append(f"    {n.id}{open_}{label}{close}:::{cls}")
    for e in g.edges:
        arrow = "-.->" if e.style == "order" else "-->"
        label = f'|"{mermaid_escape(e.label)}"|' if e.label else ""
        lines.append(f"    {e.src} {arrow}{label} {e.dst}")
    if legend and g.nodes:
        lines.append('    subgraph legend["Legend"]')
        for key, text, fill in _legend_entries(g, color_by):
            lines.append(f'        L_{key}["{mermaid_escape(text)}"]:::lg_{key}')
            lines.append(f"    classDef lg_{key} fill:{fill},stroke:{_DEFAULT_STROKE},color:#000")
        lines.append("    end")
    for cls, (fill, stroke) in sorted(classes.items()):
        lines.append(f"    classDef {cls} fill:{fill},stroke:{stroke},stroke-width:2px,color:#000")
    return "\n".join(lines) + "\n"


def dot_escape(text: str) -> str:
    """Escape text for a double-quoted DOT string."""
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


_DOT_SHAPES = {"batch": "box", "site": "box", "file": "folder", "more": "hexagon"}


def to_dot(g: PlanGraph, *, color_by: str = "status", direction: str = "LR", legend: bool = True) -> str:
    lines = ["digraph plan {", f'    label="{dot_escape(g.title)}";', "    labelloc=t;",
             f"    rankdir={direction};",
             '    node [fontname="Helvetica", fontsize=10, penwidth=2];', '    edge [fontname="Helvetica", fontsize=9];']
    for n in g.nodes:
        fill, stroke = colours(n, color_by)
        style = "filled,rounded" if n.kind == "site" else "filled"
        label = "\\n".join(dot_escape(part) for part in n.label)
        lines.append(f'    {n.id} [label="{label}", shape={_DOT_SHAPES.get(n.kind, "box")}, style="{style}", '
                     f'fillcolor="{fill}", color="{stroke}", tooltip="{dot_escape(n.ref)}"];')
    for e in g.edges:
        attrs = ['style=dashed', 'color="#9e9e9e"', "constraint=false"] if e.style == "order" else []
        if e.label:
            attrs.append(f'label="{dot_escape(e.label)}"')
        lines.append(f"    {e.src} -> {e.dst}" + (f" [{', '.join(attrs)}]" if attrs else "") + ";")
    if legend and g.nodes:
        lines += ["    subgraph cluster_legend {", '        label="Legend";', "        style=dashed;"]
        for key, text, fill in _legend_entries(g, color_by):
            lines.append(f'        L_{key} [label="{dot_escape(text)}", shape=box, style=filled, '
                         f'fillcolor="{fill}", color="{_DEFAULT_STROKE}", penwidth=1];')
        lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def gantt_name(text: str) -> str:
    """Task/section names cannot contain ':' ';' or '#' in Mermaid gantt syntax."""
    return " ".join(text.replace(":", " ").replace(";", ",").replace("#", "no.").split())


def _stamp(seconds: float) -> str:
    return (_GANTT_BASE + timedelta(seconds=round(seconds))).strftime("%Y-%m-%d %H:%M:%S")


def batch_duration(batch: dict, pending_s: float) -> float:
    """Seconds a batch took (its test gate), an estimate for pending ones, 0 for skipped."""
    status = batch.get("status", "pending")
    if status == "skipped":
        return 0.0
    dur = (batch.get("test_result") or {}).get("duration_s")
    if isinstance(dur, (int, float)) and dur > 0:
        return float(dur)
    return float(pending_s) if status == "pending" else 1.0


def to_gantt(g: PlanGraph, *, pending_s: float = 60.0) -> str:
    """Mermaid gantt: one bar per batch in plan order, sections are runs of equal risk."""
    total = sum(batch_duration(b, pending_s) for b in g.batches)
    lines = ["gantt", f"    title {gantt_name(g.title)}", "    dateFormat YYYY-MM-DD HH:mm:ss",
             f"    axisFormat {'%H:%M' if total >= 3600 else '%M:%S'}", "    todayMarker off"]
    t, section = 0.0, None
    for b in g.batches:
        risk = str(b.get("risk", "medium"))
        if risk != section:
            section = risk
            lines.append(f"    section {gantt_name(risk)} risk")
        status = str(b.get("status", "pending"))
        dur = batch_duration(b, pending_s)
        n_sites = len(b.get("site_ids") or [])
        name = gantt_name(f"{b['id']} {status.replace('_', ' ')} ({n_sites} site{'s' if n_sites != 1 else ''})")
        tag = _GANTT_TAG.get(status, "active")
        task_id = "t_" + "".join(c if c.isalnum() else "_" for c in b["id"])
        lines.append(f"    {name} :{tag}, {task_id}, {_stamp(t)}, {_stamp(t + dur)}")
        t += dur
    return "\n".join(lines) + "\n"
