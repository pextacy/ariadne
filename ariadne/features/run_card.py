"""``ariadne card``: an SVG summary card of one run (social-preview size, 1200x630 by default).

Usage::

    ariadne card --run runs/offline-migrate-final                       # SVG on stdout
    ariadne card --run RUN --theme light --out /tmp/card.svg            # write it; JSON summary on stdout
    ariadne card --run RUN --width 600 --height 315 --out card.svg      # same layout, scaled

The card shows the spec title and id, the target repo, then four tiles: sites migrated
(``migrated/total``), tests (the final gate of the code the run leaves behind: ``200 passed`` in
green, ``3 failed`` in red), site recall vs the AST ground truth and the run time, and a footer
with the run name, planner, SIE mode and batches kept / rolled back. A dry run says so in the
tests tile ("plan only").

The SVG is self-contained (no fonts, images or links are loaded); it carries ``role="img"``,
``aria-labelledby`` pointing at a ``<title>`` and a ``<desc>`` that state every number in
words. All text is XML-escaped, secret-redacted and has local paths made relative / anonymous;
long text is shortened with an ellipsis using an estimated text width. The layout is drawn on a
1200x630 ``viewBox``; ``--width`` / ``--height`` only change the rendered size. Output is
deterministic. The run is only read; ``--out`` is the only write. Exit codes: 0 ok, 2 bad input.

Config (``features.card``, optional): ``theme`` (``dark`` | ``light``, default ``dark``),
``width`` / ``height`` (default 1200 / 630).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape, quoteattr

FEATURE = {
    "name": "card",
    "summary": "SVG summary card of a run (1200x630): spec, sites migrated, tests, recall, time; "
               "accessible, escaped, --theme light|dark",
    "commands": ["card"],
}

DEFAULTS: dict[str, Any] = {"theme": "dark", "width": 1200, "height": 630}
VIEW_W, VIEW_H = 1200, 630
BOLD_FACTOR = 1.16  # bold Verdana is about this much wider than regular
FONT = "Verdana, 'DejaVu Sans', Geneva, sans-serif"
THEMES: dict[str, dict[str, str]] = {
    "dark": {"bg": "#0f1419", "panel": "#1a222c", "fg": "#e6e1cf", "muted": "#8a9199", "accent": "#ffb454",
             "ok": "#aad94c", "bad": "#f07178", "warn": "#ffb454", "kicker": "#95e6cb"},
    "light": {"bg": "#fafafa", "panel": "#ffffff", "fg": "#1f2328", "muted": "#59636e", "accent": "#b35c00",
              "ok": "#1a7f37", "bad": "#cf222e", "warn": "#9a6700", "kicker": "#00796b"},
}


def text_px(text: str, size: float) -> float:
    """Estimated width in px of ``text`` at ``size`` px Verdana (badge width table scaled)."""
    from ariadne.features.badges import text_width

    return text_width(text) * size / 11.0


def fit_text(text: str, size: float, max_px: float) -> str:
    """``text`` shortened with an ellipsis until its estimated width fits ``max_px``."""
    if text_px(text, size) <= max_px:
        return text
    out = text
    while out and text_px(out + "…", size) > max_px:
        out = out[:-1]
    return out.rstrip() + "…"


def fit_size(text: str, size: float, max_px: float, *, bold: bool = False, min_size: float = 26) -> float:
    """The largest font size <= ``size`` (>= ``min_size``) at which ``text`` fits ``max_px``."""
    width = text_px(text, size) * (BOLD_FACTOR if bold else 1.0)
    if width <= max_px:
        return size
    return max(min_size, float(int(size * max_px / width)))


def _t(x: float, y: float, text: str, size: float, fill: str, *, weight: str = "normal", anchor: str = "start",
       max_px: float | None = None) -> str:
    factor = BOLD_FACTOR if weight == "bold" else 1.0
    shown = fit_text(text, size, max_px / factor) if max_px else text
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{escape(shown)}</text>')


def card_values(f: dict[str, Any]) -> dict[str, Any]:
    """The four tiles (label, value, tone) and the accessible sentence for run facts ``f``."""
    from ariadne.features._run_present_data import fmt_seconds, pct

    s, t, q = f["sites"], f["tests"], f["quality"]
    final = t["final"]
    if f["dry_run"] and final is None:
        tests, tone, tests_words = "plan only", "muted", "not run (plan only)"
    elif final is None:
        tests, tone, tests_words = "n/a", "muted", "unknown"
    elif final.get("passed") is True:
        n = (final.get("counts") or {}).get("passed")
        tests, tone = (f"{n} passed" if n is not None else "green"), "ok"
        tests_words = f"green ({tests})"
    else:
        n = (final.get("counts") or {}).get("failed")
        tests, tone = (f"{n} failed" if n is not None else "red"), "bad"
        tests_words = f"red ({tests})"
    rec = q["recall"]
    rec_tone = "muted" if rec is None or not math.isfinite(rec) else "ok" if rec >= 0.95 else "warn" if rec >= 0.8 else "bad"
    mig_tone = "muted" if not s["total"] else "ok" if s["migrated"] == s["total"] else "fg"
    tiles = [("sites migrated", f"{s['migrated']}/{s['total']}", mig_tone),
             ("tests", tests, tone), ("site recall", pct(rec, 0 if rec in (0.0, 1.0) else 1), rec_tone),
             ("run time", fmt_seconds(f["total_s"]), "fg")]
    b = f["batches"]
    desc = (f"Ariadne run {f['run']} for {f['spec']['title']} (spec {f['spec']['id']})"
            f"{' on ' + f['repo'] if f['repo'] else ''}: {s['migrated']} of {s['total']} sites migrated, "
            f"tests {tests_words}, site recall {pct(rec)}, run time {fmt_seconds(f['total_s'])}, "
            f"{b['kept']} batches kept and {b['rolled_back']} rolled back.")
    return {"tiles": tiles, "desc": desc}


def render_card(f: dict[str, Any], *, theme: str = "dark", width: int = VIEW_W, height: int = VIEW_H) -> str:
    """The SVG document for run facts ``f``."""
    from ariadne.features._run_present_data import scrub

    if theme not in THEMES:
        raise ValueError(f"theme must be one of {', '.join(THEMES)}, got {theme!r}")
    if not (100 <= width <= 4000 and 50 <= height <= 4000):
        raise ValueError("--width must be 100..4000 and --height 50..4000")
    c = THEMES[theme]
    v = card_values(f)
    pad = 64
    inner = VIEW_W - 2 * pad
    title = f["spec"]["title"]
    kind = "plan (dry run)" if f["dry_run"] else "migration run"
    sub = f"{f['spec']['id']}" + (f"  ·  {f['repo']}" if f["repo"] else "")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {VIEW_W} {VIEW_H}" role="img" aria-labelledby="card-title card-desc" '
        f'font-family={quoteattr(FONT)}>',
        f'<title id="card-title">{escape(scrub("Ariadne: " + title, 200))}</title>',
        f'<desc id="card-desc">{escape(scrub(v["desc"], 600))}</desc>',
        f'<rect width="{VIEW_W}" height="{VIEW_H}" fill="{c["bg"]}"/>',
        f'<rect width="{VIEW_W}" height="10" fill="{c["accent"]}"/>',
        _t(pad, 86, f"ARIADNE  ·  {kind.upper()}", 22, c["kicker"], weight="bold", max_px=inner),
        _t(pad, 160, title, fit_size(title, 50, inner, bold=True, min_size=38), c["fg"], weight="bold", max_px=inner),
        _t(pad, 210, sub, 26, c["muted"], max_px=inner),
    ]
    gap = 24
    tile_w = (inner - 3 * gap) / 4
    top, tile_h = 262, 210
    for i, (label, value, tone) in enumerate(v["tiles"]):
        x = pad + i * (tile_w + gap)
        colour = c[tone] if tone in c else c["fg"]
        parts += [f'<rect x="{x:g}" y="{top}" width="{tile_w:g}" height="{tile_h}" rx="16" fill="{c["panel"]}"/>',
                  _t(x + tile_w / 2, top + 118, value, fit_size(value, 52, tile_w - 28, bold=True), colour,
                     weight="bold", anchor="middle", max_px=tile_w - 28),
                  _t(x + tile_w / 2, top + 168, label, 22, c["muted"], anchor="middle", max_px=tile_w - 28)]
    b = f["batches"]
    foot = (f"run {scrub(f['run'], 80)}  ·  planner {f['planner'] or 'n/a'}  ·  SIE {f['sie_mode'] or 'n/a'}  ·  "
            f"batches {b['kept']} kept / {b['rolled_back']} rolled back")
    parts += [_t(pad, 548, foot, fit_size(foot, 22, inner, min_size=18), c["muted"], max_px=inner),
              _t(VIEW_W - pad, 600, "test-gated migrations, guarded", 18, c["accent"], anchor="end"),
              "</svg>"]
    return "\n".join(parts) + "\n"


def cmd_card(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._run_present_data import check_out, facts, load_view

    conf = feature_config(_config(args), "card", DEFAULTS)
    theme = args.theme or str(conf["theme"])
    width = int(args.width if args.width is not None else conf["width"])
    height = int(args.height if args.height is not None else conf["height"])
    out = check_out(args.out, args.run) if args.out and str(args.out) != "-" else None
    f = facts(load_view(args.run))
    svg = render_card(f, theme=theme, width=width, height=height)
    if out is None:
        print(svg, end="")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    _emit({"written": str(out), "run": f["run"], "theme": theme, "width": width, "height": height,
           "bytes": len(svg.encode("utf-8")), "desc": card_values(f)["desc"]})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("card", help="SVG summary card of a run (1200x630; spec, sites, tests, recall, time)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory (read-only)")
    p.add_argument("--theme", choices=tuple(THEMES), default=None, help="colour theme (default dark)")
    p.add_argument("--width", type=int, default=None, help="rendered width in px (default 1200)")
    p.add_argument("--height", type=int, default=None, help="rendered height in px (default 630)")
    p.add_argument("--out", type=Path, default=None, help="write the SVG here (default or '-': stdout)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_card)
