"""Risk matrix: risk level x tag cross-table of a run's sites (counts and statuses).

Usage::

    ariadne risk-matrix --run runs/offline-migrate-final                   # JSON on stdout
    ariadne risk-matrix --run RUN --format text                            # aligned text tables
    ariadne risk-matrix --run RUN --format svg --out /tmp/risk.svg         # accessible SVG heatmap
    ariadne risk-matrix --run RUN --by dir --top 5 --format text           # one matrix per directory
    ariadne risk-matrix --run RUN --status skipped --status rolled_back    # only un-migrated sites

Rows are the risk levels (high, medium, low, then any other level found), columns the site tags
ordered by frequency (``(untagged)`` for sites without tags). A site with several tags counts in
each of its tag columns, so the ``sites`` totals per row and per group count each site once.
Every cell carries the per-status breakdown (applied / rolled_back / skipped / failed / pending).

``--by file|dir`` adds one matrix per file or per directory (the ``--top`` locations with the
most sites, ranked by high-risk count first). The SVG heatmap shades cells on a sequential scale
by count, gives every cell a ``<title>`` tooltip and an ``aria-label``, and the document has a
``<title>`` and ``<desc>``. Paths and tags pass through the guard's secret redaction. The run
directory is only read; ``--out`` is the sole write.

Config (``features.risk-matrix``, all optional): ``top`` (locations with ``--by``),
``max_tags`` (columns; the rest fold into ``(other)``), ``colours`` (low/high hex of the scale).
"""
from __future__ import annotations

import argparse
import json
import posixpath
from collections import Counter
from pathlib import Path
from typing import Any
from html import escape  # quote=True: values also land in attributes

FEATURE = {
    "name": "risk-matrix",
    "summary": "risk level x tag matrix of a run's sites (counts, statuses) as text, JSON or an accessible SVG "
               "heatmap; --by file|dir breakdown",
    "commands": ["risk-matrix"],
}

DEFAULTS: dict[str, Any] = {"top": 10, "max_tags": 8, "colours": {"low": "#fde8d7", "high": "#a63603"}}
FORMATS: tuple[str, ...] = ("json", "text", "svg")
UNTAGGED = "(untagged)"
OTHER = "(other)"
_RUN_ARTIFACTS = frozenset({"plan.json", "sites.json", "summary.json", "diff.patch", "events.jsonl", "report.md",
                            "report.json", "eval.json", "candidates.json"})


def _clean(text: Any) -> str:
    from ariadne.guard.policy import redact

    return " ".join(redact(str(text)).split())[:200]


def _site_tags(site: dict[str, Any], keep: set[str] | None) -> list[str]:
    tags = sorted({_clean(t) for t in site.get("tags") or [] if str(t).strip()})
    if not tags:
        return [UNTAGGED]
    if keep is None:
        return tags
    return sorted({t if t in keep else OTHER for t in tags})


def risk_order(sites: list[dict[str, Any]]) -> list[str]:
    """``high, medium, low`` (always) then any other level present, alphabetically."""
    from ariadne.features._run_digest_data import RISKS

    extra = sorted({str(s.get("risk") or "unknown") for s in sites} - set(RISKS))
    return [*RISKS, *extra]


def tag_columns(sites: list[dict[str, Any]], max_tags: int) -> tuple[list[str], set[str] | None]:
    """Columns by frequency (ties alphabetical); beyond ``max_tags`` the rest fold into ``(other)``."""
    freq = Counter(t for s in sites for t in _site_tags(s, None))
    ordered = sorted(freq, key=lambda t: (t == UNTAGGED, -freq[t], t))
    if max_tags < 1 or len(ordered) <= max_tags:
        return ordered, None
    keep = set(ordered[:max_tags])
    return [*ordered[:max_tags], OTHER] + ([UNTAGGED] if UNTAGGED in freq and UNTAGGED not in keep else []), \
        keep | {UNTAGGED}


def matrix(sites: list[dict[str, Any]], risks: list[str], tags: list[str], keep: set[str] | None) -> dict[str, Any]:
    """Counts and status breakdowns of ``sites`` on the ``risks`` x ``tags`` grid."""
    from ariadne.features._run_digest_data import STATUSES

    cells = {r: {t: {"sites": 0, "statuses": dict.fromkeys(STATUSES, 0)} for t in tags} for r in risks}
    rows = {r: {"sites": 0, "statuses": dict.fromkeys(STATUSES, 0)} for r in risks}
    cols = dict.fromkeys(tags, 0)
    for s in sites:
        risk, status = str(s.get("risk") or "unknown"), str(s.get("status") or "pending")
        rows[risk]["sites"] += 1
        rows[risk]["statuses"][status] = rows[risk]["statuses"].get(status, 0) + 1
        for t in _site_tags(s, keep):
            cell = cells[risk][t]
            cell["sites"] += 1
            cell["statuses"][status] = cell["statuses"].get(status, 0) + 1
            cols[t] += 1
    return {"n_sites": len(sites), "cells": cells, "rows": rows, "columns": cols,
            "max_cell": max((c["sites"] for r in cells.values() for c in r.values()), default=0)}


def location(site: dict[str, Any], by: str) -> str:
    path = _clean(site.get("path") or "?")
    return path if by == "file" else (posixpath.dirname(path) or ".")


def build(sites: list[dict[str, Any]], *, by: str | None = None, top: int = DEFAULTS["top"],
          max_tags: int = DEFAULTS["max_tags"], statuses: list[str] | None = None) -> dict[str, Any]:
    """The overall matrix plus, with ``by``, one matrix per location (top ``top`` by risk)."""
    if top < 1:
        raise ValueError("--top must be >= 1")
    if by not in (None, "file", "dir"):
        raise ValueError(f"--by must be file or dir, got {by!r}")
    if statuses:
        sites = [s for s in sites if str(s.get("status") or "pending") in statuses]
    risks = risk_order(sites)
    tags, keep = tag_columns(sites, max_tags)
    out: dict[str, Any] = {"risks": risks, "tags": tags, "status_filter": statuses or None,
                           "overall": matrix(sites, risks, tags, keep), "by": by, "groups": {}}
    if by:
        groups: dict[str, list[dict[str, Any]]] = {}
        for s in sites:
            groups.setdefault(location(s, by), []).append(s)
        ranked = sorted(groups.items(), key=lambda kv: (-sum(s.get("risk") == "high" for s in kv[1]),
                                                        -len(kv[1]), kv[0]))
        out["groups"] = {loc: matrix(ss, risks, tags, keep) for loc, ss in ranked[:top]}
        out["n_groups"], out["groups_truncated"] = len(groups), len(groups) > top
    return out


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h))
              for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" if i == 0 else f"{{:>{w}}}" for i, w in enumerate(widths))
    return [fmt.format(*headers).rstrip(), fmt.format(*("-" * w for w in widths))] + \
        [fmt.format(*map(str, r)).rstrip() for r in rows]


def _matrix_text(m: dict[str, Any], risks: list[str], tags: list[str]) -> list[str]:
    from ariadne.features._run_digest_data import STATUSES

    rows = [[r, *(m["cells"][r][t]["sites"] or "." for t in tags), m["rows"][r]["sites"]] for r in risks]
    rows.append(["tag total", *(m["columns"][t] for t in tags), m["n_sites"]])
    out = _table(["risk \\ tag", *tags, "sites"], rows)
    status_rows = [[r, *(m["rows"][r]["statuses"].get(s, 0) for s in STATUSES)] for r in risks]
    return out + [""] + _table(["risk \\ status", *STATUSES], status_rows)


def render_text(result: dict[str, Any]) -> str:
    risks, tags = result["risks"], result["tags"]
    filt = f" (status: {', '.join(result['status_filter'])})" if result["status_filter"] else ""
    out = [f"Risk matrix: {result['overall']['n_sites']} site(s){filt}", ""]
    out += _matrix_text(result["overall"], risks, tags)
    for loc, m in result["groups"].items():
        out += ["", f"== {result['by']}: {loc} ({m['n_sites']} site(s))"] + _matrix_text(m, risks, tags)
    if result.get("groups_truncated"):
        out += ["", f"... {result['n_groups'] - len(result['groups'])} more location(s) not shown (raise --top)"]
    return "\n".join(out) + "\n"


def _hex_rgb(h: str) -> tuple[int, int, int]:
    s = h.lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6 or any(c not in "0123456789abcdefABCDEF" for c in s):
        raise ValueError(f"not a #rrggbb colour: {h!r}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def shade(value: int, vmax: int, low: str, high: str) -> str:
    """Sequential colour for ``value`` in ``1..vmax`` (0 is a neutral grey)."""
    if value <= 0 or vmax <= 0:
        return "#f3f3f3"
    t = value / vmax if vmax > 1 else 1.0
    a, b = _hex_rgb(low), _hex_rgb(high)
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def _ink(fill: str) -> str:
    """Black or white text, whichever contrasts more with ``fill`` (WCAG relative luminance)."""
    def lin(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in _hex_rgb(fill))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#111111" if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else "#ffffff"


def _cell_label(risk: str, tag: str, cell: dict[str, Any]) -> str:
    parts = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in cell["statuses"].items() if v)
    return f"{risk} risk, {tag}: {cell['sites']} site(s)" + (f" ({parts})" if parts else "")


def _panel(m: dict[str, Any], risks: list[str], tags: list[str], title: str, y0: int, colours: dict[str, str],
           vmax: int, geo: dict[str, int]) -> list[str]:
    cw, ch, lw = geo["cell_w"], geo["cell_h"], geo["label_w"]
    out = [f'<g role="group" aria-label="{escape(title)}">',
           f'<text x="0" y="{y0 + 14}" font-weight="bold">{escape(title)}</text>']
    head_y = y0 + 22
    for j, tag in enumerate(tags):
        x = lw + j * cw + cw / 2
        out.append(f'<text x="{x}" y="{head_y + 12}" text-anchor="middle" font-size="10">{escape(tag[:18])}'
                   f"<title>{escape(tag)}</title></text>")
    for i, risk in enumerate(risks):
        y = head_y + 20 + i * ch
        out.append(f'<text x="{lw - 8}" y="{y + ch / 2 + 4}" text-anchor="end">{escape(risk)} '
                   f'({m["rows"][risk]["sites"]})</text>')
        for j, tag in enumerate(tags):
            cell = m["cells"][risk][tag]
            fill = shade(cell["sites"], vmax, colours["low"], colours["high"])
            label = escape(_cell_label(risk, tag, cell))
            x = lw + j * cw
            out.append(f'<g role="img" aria-label="{label}"><title>{label}</title>'
                       f'<rect x="{x}" y="{y}" width="{cw - 2}" height="{ch - 2}" rx="2" fill="{fill}"/>'
                       f'<text x="{x + (cw - 2) / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" '
                       f'fill="{_ink(fill)}">{cell["sites"] or ""}</text></g>')
    out.append("</g>")
    return out


def render_svg(result: dict[str, Any], colours: dict[str, str] | None = None) -> str:
    """The matrix (and any per-location panels) as one accessible SVG heatmap."""
    colours = {**DEFAULTS["colours"], **(colours or {})}
    risks, tags = result["risks"], result["tags"]
    geo = {"cell_w": 96, "cell_h": 30, "label_w": 110}
    panels = [("All sites", result["overall"])] + [(f"{result['by']}: {loc}", m) for loc, m in result["groups"].items()]
    vmax = max((m["max_cell"] for _, m in panels), default=0)
    panel_h = 22 + 20 + len(risks) * geo["cell_h"] + 24
    width = geo["label_w"] + max(len(tags), 1) * geo["cell_w"] + 10
    height = 40 + panel_h * len(panels) + 30
    n = result["overall"]["n_sites"]
    desc = (f"Heatmap of {n} site(s): rows are risk levels ({', '.join(risks)}), columns are tags "
            f"({', '.join(tags) or 'none'}); darker cells hold more sites. Each cell lists its status counts.")
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="rm-title rm-desc" '
            f'font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="12" fill="#222">',
            '<title id="rm-title">Risk level by tag</title>', f'<desc id="rm-desc">{escape(desc)}</desc>',
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            f'<text x="0" y="18" font-size="15" font-weight="bold">Risk level x tag ({n} sites)</text>']
    for k, (title, m) in enumerate(panels):
        body += _panel(m, risks, tags, title, 28 + k * panel_h, colours, vmax, geo)
    ly = height - 18
    body.append(f'<g aria-hidden="true"><text x="0" y="{ly + 10}" font-size="10">fewer</text>')
    for k in range(5):
        fill = shade(k + 1, 5, colours["low"], colours["high"])
        body.append(f'<rect x="{36 + k * 18}" y="{ly}" width="16" height="12" fill="{fill}"/>')
    body.append(f'<text x="{36 + 5 * 18 + 4}" y="{ly + 10}" font-size="10">more (max {vmax})</text></g>')
    return "\n".join(body) + "\n</svg>\n"


def _load_sites(run: Path) -> list[dict[str, Any]]:
    from ariadne.features._run_digest_data import load_view

    view = load_view(run)
    if not view.sites:
        raise ValueError(f"{run} has no sites.json (or it is empty); nothing to tabulate")
    return view.sites


def _check_out(out: Path, run: Path) -> Path:
    out = out.expanduser().resolve()
    if out.parent == run.expanduser().resolve() and out.name in _RUN_ARTIFACTS:
        raise ValueError(f"--out would overwrite the run artefact {out.name}; choose another path")
    if out.is_dir():
        raise ValueError(f"--out is a directory: {out}")
    return out


def cmd_risk_matrix(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "risk-matrix", DEFAULTS)
    out = _check_out(args.out, args.run) if args.out else None
    result = build(_load_sites(args.run), by=args.by, top=int(args.top if args.top is not None else conf["top"]),
                   max_tags=int(conf["max_tags"]), statuses=args.status)
    if args.format == "svg":
        text = render_svg(result, conf.get("colours"))
    elif args.format == "text":
        text = render_text(result)
    else:
        text = json.dumps(result, indent=2) + "\n"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        _emit({"out": str(out), "format": args.format, "n_sites": result["overall"]["n_sites"],
               "risks": result["risks"], "tags": result["tags"], "groups": list(result["groups"])})
    else:
        print(text, end="")
    return 0


def register(sub: Any) -> None:
    from ariadne.features._run_digest_data import STATUSES

    p = sub.add_parser("risk-matrix", help="risk level x tag matrix of a run's sites (text, JSON or SVG heatmap)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory with sites.json (read-only)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--by", choices=("file", "dir"), default=None, help="also break the matrix down per file or dir")
    p.add_argument("--top", type=int, default=None, help="locations shown with --by (default: config, 10)")
    p.add_argument("--status", action="append", choices=STATUSES,
                   help="only count sites with this status (repeatable)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_risk_matrix)
