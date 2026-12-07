"""Run heatmap: a file x batch matrix of a run's planned edits, kept vs rolled back.

Usage::

    ariadne run-heatmap --run runs/final-offline-migrate                       # JSON matrix
    ariadne run-heatmap --run RUN --format text                                # text grid
    ariadne run-heatmap --run RUN --metric edits --top 10 --sort name
    ariadne run-heatmap --run RUN --format svg --out /tmp/heatmap.svg          # standalone SVG
    ariadne run-heatmap --run RUN --all-batches                                # keep batches without edits

Rows are files, columns are plan batches (in plan order), and each cell holds what the batch
did to that file, from ``plan.json`` (``report.json`` batches as fallback):

* ``edits``  the number of edits;
* ``lines``  changed lines (default): lines removed + lines added by the edits, from a line diff
             of each edit's ``old_text`` and ``new_text``.

Every cell carries the batch outcome: ``kept`` (K), ``rolled_back`` (R), ``skipped`` (S) or
``pending`` (P), so the totals split into kept vs rolled back per file and per batch. Rows are
sorted by total (default; ``--sort kept`` / ``rolled_back`` / ``name``) and cut to the ``--top``
N files. Batches with no edits are dropped unless ``--all-batches``.

Formats: ``json`` (matrix + totals), ``text`` (grid: value + outcome letter per cell) and ``svg``
(standalone, accessible: ``role="img"``, a ``<title>``/``<desc>``, one ``<title>`` tooltip per
cell, magnitude as a single-hue blue ramp, outcome shown by an outcome letter in every cell and a
hatched texture on rolled-back cells, never by colour alone, light and dark mode). ``--out``
writes the output to a new file (never over a run artifact). The run is only read; paths are
redacted. Exit codes: 0 ok, 2 bad input. Config (``features.run_heatmap``, optional):
``metric``, ``top``, ``cell`` (SVG cell size in px).
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "run-heatmap",
    "summary": "file x batch heatmap of a run's edits / changed lines (kept vs rolled back) as text grid, "
               "JSON or accessible standalone SVG",
    "commands": ["run-heatmap"],
}

DEFAULTS: dict[str, Any] = {"metric": "lines", "top": 0, "cell": 34}
FORMATS: tuple[str, ...] = ("json", "text", "svg")
METRICS: tuple[str, ...] = ("lines", "edits")
SORTS: tuple[str, ...] = ("total", "kept", "rolled_back", "name")
LETTER = {"kept": "K", "rolled_back": "R", "skipped": "S", "pending": "P"}
_RUN_ARTIFACTS = frozenset({"plan.json", "sites.json", "report.json", "report.md", "summary.json", "eval.json",
                            "events.jsonl", "diff.patch", "candidates.json"})
# Single-hue sequential ramp (light -> dark) and text inks; see the dataviz reference palette.
_RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
_RAMP_DARK = ("#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#338ced", "#6aabf1")


def changed_lines(old: str, new: str) -> tuple[int, int]:
    """(removed, added) lines between two texts."""
    a, b = old.splitlines(), new.splitlines()
    removed = added = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1
    return removed, added


def load_batches(run: Path) -> list[dict[str, Any]]:
    for name in ("plan.json", "report.json"):
        path = run / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} is not valid JSON: {e}") from e
        bs = data.get("batches") if isinstance(data, dict) else None
        if isinstance(bs, list):
            return [b for b in bs if isinstance(b, dict)]
    raise ValueError(f"{run} has no plan.json (or report.json) with batches")


def build(batches: list[dict[str, Any]], *, metric: str = "lines", sort: str = "total", top: int = 0,
          all_batches: bool = False) -> dict[str, Any]:
    """The matrix: ``files`` (rows with per-batch cells and totals) and ``batches`` (columns)."""
    from ariadne.guard.policy import redact

    cols: list[dict[str, Any]] = []
    cells: dict[str, dict[str, dict[str, Any]]] = {}
    for b in batches:
        bid, status = str(b.get("id") or "?"), str(b.get("status") or "pending")
        edits = [e for e in b.get("edits") or [] if isinstance(e, dict) and e.get("path")]
        if not edits and not all_batches:
            continue
        cols.append({"batch": bid, "status": status, "risk": b.get("risk"), "edits": len(edits),
                     "lines": 0, "files": 0})
        for e in edits:
            path = redact(str(e["path"]))
            rem, add = changed_lines(str(e.get("old_text") or ""), str(e.get("new_text") or ""))
            c = cells.setdefault(path, {}).setdefault(bid, {"status": status, "edits": 0, "lines": 0,
                                                             "added": 0, "removed": 0})
            c["edits"] += 1
            c["lines"] += rem + add
            c["added"] += add
            c["removed"] += rem
            cols[-1]["lines"] += rem + add
    for col in cols:
        col["files"] = sum(1 for row in cells.values() if col["batch"] in row)
        col["value"] = col[metric]
    rows = []
    for path, row in cells.items():
        def total(st: str | None = None) -> int:
            return sum(c[metric] for c in row.values() if st is None or c["status"] == st)
        rows.append({"path": path, "total": total(), "kept": total("kept"), "rolled_back": total("rolled_back"),
                     "other": total() - total("kept") - total("rolled_back"), "n_batches": len(row),
                     "cells": {bid: {**c, "value": c[metric]} for bid, c in row.items()}})
    if sort == "name":
        rows.sort(key=lambda r: r["path"])
    else:
        rows.sort(key=lambda r: (-r[sort], r["path"]))
    n_files = len(rows)
    if top:
        rows = rows[:top]
    vmax = max((c["value"] for r in rows for c in r["cells"].values()), default=0)
    return {"metric": metric, "n_files": n_files, "n_shown": len(rows), "max_value": vmax, "batches": cols,
            "files": rows, "totals": {"kept": sum(r["kept"] for r in rows),
                                      "rolled_back": sum(r["rolled_back"] for r in rows),
                                      "other": sum(r["other"] for r in rows),
                                      "total": sum(r["total"] for r in rows)}}


def render_text(m: dict[str, Any]) -> str:
    if not m["files"]:
        return f"no edits in this run's plan (metric: {m['metric']})\n"
    cols = m["batches"]
    name_w = min(max(len(r["path"]) for r in m["files"]), 60)
    cw = max(5, max(len(c["batch"]) for c in cols) + 1, max(len(str(r["total"])) for r in m["files"]) + 2)
    head = f"{'file':<{name_w}} " + "".join(f"{c['batch']:>{cw}}" for c in cols) + f" | {'total':>6} {'kept':>6} {'rb':>6}"
    out = [f"metric: {m['metric']} (cell = value + K kept / R rolled back / S skipped / P pending)", head,
           f"{'':<{name_w}} " + "".join(f"{LETTER.get(c['status'], '?'):>{cw}}" for c in cols), "-" * len(head)]
    for r in m["files"]:
        name = r["path"] if len(r["path"]) <= name_w else "..." + r["path"][-(name_w - 3):]
        cells = "".join(f"{(str(r['cells'][c['batch']]['value']) + LETTER.get(c['status'], '?')) if c['batch'] in r['cells'] else '.':>{cw}}"
                        for c in cols)
        out.append(f"{name:<{name_w}} {cells} | {r['total']:>6} {r['kept']:>6} {r['rolled_back']:>6}")
    t = m["totals"]
    out += ["-" * len(head), f"{'total':<{name_w}} " + "".join(f"{c['value']:>{cw}}" for c in cols)
            + f" | {t['total']:>6} {t['kept']:>6} {t['rolled_back']:>6}"]
    if m["n_shown"] < m["n_files"]:
        out.append(f"({m['n_files'] - m['n_shown']} more file(s) not shown; raise --top)")
    return "\n".join(out) + "\n"


def _step(v: int, vmax: int) -> int:
    if vmax <= 0:
        return 0
    # square-root scale: one huge whole-file edit must not flatten every other cell to the lightest step
    return min(len(_RAMP) - 1, max(1 if v > 0 else 0, int((v / vmax) ** 0.5 * (len(_RAMP) - 1) + 0.5)))


def render_svg(m: dict[str, Any], *, run_name: str, cell: int = 34) -> str:
    esc = html.escape
    cols, rows = m["batches"], m["files"]
    label_w = min(max([len(r["path"]) for r in rows] + [10]) * 7 + 16, 460)
    top_h, pad, legend_h = 64, 16, 56
    width = pad + label_w + max(len(cols), 1) * cell + 90 + pad
    height = top_h + max(len(rows), 1) * cell + legend_h + pad
    title = f"Edit heatmap of run {run_name}"
    desc = (f"{m['n_shown']} of {m['n_files']} files by {len(cols)} batches, metric {m['metric']}. "
            f"Kept {m['totals']['kept']}, rolled back {m['totals']['rolled_back']}, other {m['totals']['other']}.")
    light = "".join(f".q{i}{{fill:{c}}}" for i, c in enumerate(_RAMP))
    dark = "".join(f".q{i}{{fill:{c}}}" for i, c in enumerate(_RAMP_DARK))
    # cell labels in text inks: light ink on the dark ramp steps, dark ink on the light ones (per mode)
    labels_light = "".join(f".l{i}{{fill:{'#ffffff' if i >= 3 else '#191919'}}}" for i in range(len(_RAMP)))
    labels_dark = "".join(f".l{i}{{fill:{'#191919' if i >= 5 else '#efefef'}}}" for i in range(len(_RAMP)))
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-labelledby="t d" font-family="system-ui, sans-serif" font-size="12">',
        f'<title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>',
        "<style>.bg{fill:#ffffff}.ink{fill:#191919}.ink2{fill:#666666}.grid{stroke:#e6e6e6}"
        f".empty{{fill:#f5f5f5}}{light}{labels_light}"
        ".hatch line{stroke:#191919;stroke-opacity:.55}"
        "@media (prefers-color-scheme: dark){.bg{fill:#191919}.ink{fill:#efefef}.ink2{fill:#9c9c9c}"
        f".grid{{stroke:#2e2e2e}}.empty{{fill:#222222}}{dark}{labels_dark}"
        ".hatch line{stroke:#efefef}}"
        "rect.cell:hover{stroke:#191919;stroke-width:2}</style>",
        '<defs><pattern id="hatch" class="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke-width="1.5"/></pattern></defs>',
        f'<rect class="bg" width="{width}" height="{height}"/>',
        f'<text class="ink" x="{pad}" y="22" font-size="14" font-weight="600">{esc(title)}</text>',
        f'<text class="ink2" x="{pad}" y="40">{esc(m["metric"])} per file and batch; '
        'K kept, R rolled back (hatched), S skipped, P pending</text>',
    ]
    x0, y0 = pad + label_w, top_h
    for j, c in enumerate(cols):
        x = x0 + j * cell + cell / 2
        out.append(f'<text class="ink2" x="{x}" y="{y0 - 6}" text-anchor="middle">{esc(c["batch"])}</text>')
    out.append(f'<text class="ink2" x="{x0 + len(cols) * cell + 8}" y="{y0 - 6}">total</text>')
    vmax = m["max_value"]
    for i, r in enumerate(rows):
        y = y0 + i * cell
        name = r["path"] if len(r["path"]) * 7 <= label_w - 8 else "..." + r["path"][-((label_w - 8) // 7 - 3):]
        out.append(f'<text class="ink" x="{x0 - 8}" y="{y + cell / 2 + 4}" text-anchor="end">'
                   f'<title>{esc(r["path"])}</title>{esc(name)}</text>')
        for j, c in enumerate(cols):
            x = x0 + j * cell
            cl = r["cells"].get(c["batch"])
            if cl is None:
                out.append(f'<rect class="empty" x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="4">'
                           f'<title>{esc(r["path"])} / {esc(c["batch"])}: no edit</title></rect>')
                continue
            q = _step(cl["value"], vmax)
            tip = (f'{r["path"]} / {c["batch"]} ({c["status"]}): {cl["edits"]} edit(s), {cl["lines"]} changed '
                   f'line(s) (+{cl["added"]} -{cl["removed"]})')
            out.append(f'<g><title>{esc(tip)}</title><rect class="cell q{q}" x="{x + 1}" y="{y + 1}" '
                       f'width="{cell - 2}" height="{cell - 2}" rx="4"/>')
            if c["status"] == "rolled_back":
                out.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="4" '
                           'fill="url(#hatch)" pointer-events="none"/>')
            out.append(f'<text class="l{q}" x="{x + cell / 2}" y="{y + cell / 2 + 4}" text-anchor="middle" '
                       f'font-size="11" pointer-events="none">{cl["value"]}{LETTER.get(c["status"], "?")}</text></g>')
        out.append(f'<text class="ink" x="{x0 + len(cols) * cell + 8}" y="{y + cell / 2 + 4}">'
                   f'<title>kept {r["kept"]}, rolled back {r["rolled_back"]}, other {r["other"]}</title>{r["total"]}</text>')
    ly = y0 + max(len(rows), 1) * cell + 24
    out.append(f'<text class="ink2" x="{pad}" y="{ly}">0</text>')
    for i in range(len(_RAMP)):
        out.append(f'<rect class="q{i}" x="{pad + 14 + i * 18}" y="{ly - 11}" width="16" height="14" rx="3"/>')
    out.append(f'<text class="ink2" x="{pad + 18 + len(_RAMP) * 18}" y="{ly}">{vmax} {esc(m["metric"])}</text>')
    hx = pad + 110 + len(_RAMP) * 18
    out.append(f'<rect class="q3" x="{hx}" y="{ly - 11}" width="16" height="14" rx="3"/>'
               f'<rect x="{hx}" y="{ly - 11}" width="16" height="14" rx="3" fill="url(#hatch)"/>'
               f'<text class="ink2" x="{hx + 22}" y="{ly}">rolled back (R)</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def cmd_run_heatmap(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "run_heatmap", DEFAULTS)
    metric = args.metric or conf["metric"]
    top = int(args.top if args.top is not None else conf["top"])
    cell = int(conf["cell"])
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(METRICS)}")
    if top < 0 or cell < 16:
        raise ValueError("--top must be >= 0 and cell >= 16")
    run = args.run.expanduser()
    if not run.is_dir():
        raise ValueError(f"run directory not found: {run}")
    m = build(load_batches(run), metric=metric, sort=args.sort, top=top, all_batches=args.all_batches)
    if args.format == "svg":
        text = render_svg(m, run_name=run.name, cell=cell)
    elif args.format == "text":
        text = render_text(m)
    else:
        text = json.dumps({"run": run.name, **m}, indent=2) + "\n"
    if args.out:
        out = args.out.expanduser().resolve()
        if out.exists() or out.name in _RUN_ARTIFACTS or run.resolve() in out.parents:
            raise ValueError(f"--out must be a new file outside the run directory, not {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        _emit({"out": str(out), "format": args.format, "n_files": m["n_files"], "n_batches": len(m["batches"])})
    else:
        print(text, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("run-heatmap", help="file x batch heatmap of a run's edits (text, JSON or SVG)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory with plan.json, read-only")
    p.add_argument("--metric", choices=METRICS, default=None, help="cell value (default: config, lines)")
    p.add_argument("--sort", choices=SORTS, default="total", help="row order (default total)")
    p.add_argument("--top", type=int, default=None, help="show only the top N files (0 = all)")
    p.add_argument("--all-batches", action="store_true", help="also show batches without edits")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output to this new file")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_run_heatmap)
