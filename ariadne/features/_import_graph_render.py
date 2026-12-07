"""Mermaid and Graphviz DOT rendering for the ``graph`` feature.

Private helper of :mod:`ariadne.features.import_graph`. Both renderers take the plain-dict
view (``nodes`` / ``edges`` as produced by ``ImportGraph.view``) so they stay free of the
scanning model. Colours: direct users of the source API red, transitive importers amber,
external source packages grey; test modules get a dashed border,
lazy (function-level) and ``TYPE_CHECKING`` imports a dotted edge.
"""
from __future__ import annotations

from typing import Any

_FILL = {"direct": "#f8d7da", "transitive": "#fff3cd", "other": "#ffffff", "external": "#e2e3e5"}
_STROKE = {"direct": "#c0392b", "transitive": "#d39e00", "other": "#6c757d", "external": "#495057"}


def _node_label(n: dict[str, Any]) -> list[str]:
    if n["kind"] == "external":
        return [n["id"], f"external · {n['source_hits']} hits"]
    lines = [n["id"], f"in {n['fan_in']} · out {n['fan_out']}"]
    if n["source_hits"]:
        lines.append(f"{n['source_hits']} source hits")
    elif n["role"] == "transitive":
        lines.append(f"{n['distance']} hop(s) from source")
    return lines


def _edge_dotted(e: dict[str, Any]) -> bool:
    return bool(e.get("lazy") or e.get("type_only"))


def _mm_text(s: str) -> str:
    return (s.replace("&", "&amp;").replace('"', "#quot;").replace("<", "&lt;").replace(">", "&gt;"))


def to_mermaid(view: dict[str, Any], *, direction: str = "LR", fence: bool = False) -> str:
    ids = {n["id"]: f"n{i}" for i, n in enumerate(view["nodes"])}
    out = [f"flowchart {direction}"]
    for role in ("direct", "transitive", "other", "external"):
        out.append(f"  classDef {role} fill:{_FILL[role]},stroke:{_STROKE[role]},color:#212529")
    out.append("  classDef test stroke-dasharray:4 3")
    for n in view["nodes"]:
        label = "<br/>".join(_mm_text(x) for x in _node_label(n))
        shape = f'[("{label}")]' if n["kind"] == "external" else f'["{label}"]'
        out.append(f"  {ids[n['id']]}{shape}")
    for e in view["edges"]:
        arrow = "-.->" if _edge_dotted(e) else "-->"
        out.append(f"  {ids[e['src']]} {arrow} {ids[e['dst']]}")
    for role in ("direct", "transitive", "other", "external"):
        members = [ids[n["id"]] for n in view["nodes"] if (n["role"] if n["kind"] == "module" else "external") == role]
        if members:
            out.append(f"  class {','.join(members)} {role}")
    tests = [ids[n["id"]] for n in view["nodes"] if n.get("is_test")]
    if tests:
        out.append(f"  class {','.join(tests)} test")
    text = "\n".join(out) + "\n"
    return f"```mermaid\n{text}```\n" if fence else text


def _dot_text(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def to_dot(view: dict[str, Any], *, direction: str = "LR", title: str = "imports") -> str:
    out = [f'digraph "{_dot_text(title)}" {{', f"  rankdir={direction};",
           '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
           '  edge [color="#6c757d", arrowsize=0.7];']
    for n in view["nodes"]:
        role = n["role"] if n["kind"] == "module" else "external"
        style = "rounded,filled,dashed" if n.get("is_test") else "rounded,filled"
        shape = "cylinder" if n["kind"] == "external" else "box"
        label = "\\n".join(_dot_text(x) for x in _node_label(n))
        out.append(f'  "{_dot_text(n["id"])}" [label="{label}", shape={shape}, style="{style}", '
                   f'fillcolor="{_FILL[role]}", color="{_STROKE[role]}"];')
    for e in view["edges"]:
        attrs = ' [style=dotted]' if _edge_dotted(e) else ""
        out.append(f'  "{_dot_text(e["src"])}" -> "{_dot_text(e["dst"])}"{attrs};')
    out.append("}")
    return "\n".join(out) + "\n"
