"""Badges: shields.io-style flat SVG badges for a run (offline; no shields.io call).

Usage::

    ariadne badge --run runs/offline-migrate-final --metric recall          # one SVG on stdout
    ariadne badge --run RUN                                                  # all metrics as JSON
    ariadne badge --run RUN --out-dir /tmp/badges                            # recall.svg, sites.svg, ...
    ariadne badge --run RUN --metric tests --metric residue --style flat-square --out-dir DIR

Metrics:

* ``recall``   site recall vs ground truth (``eval``), e.g. ``recall | 98%``;
* ``sites``    sites migrated, ``migrated | 12/40``;
* ``tests``    final test state of the code the run leaves (last kept batch's gate, else the
               baseline), ``tests | 200 passed`` or ``tests | 3 failed``;
* ``residue``  confirmed sites the run left un-migrated (skipped, rolled back, failed, pending).

Colours come from thresholds (``features.badge.thresholds``): ratio metrics pick the first
``[min, colour]`` pair whose minimum they reach; ``residue`` picks the first ``[max, colour]``
whose maximum it does not exceed. Unknown values render ``n/a`` in light grey.

Text width is estimated from a per-character width table of 11px Verdana (the shields.io font),
so no font is needed. Every SVG carries ``role="img"``, an ``aria-label`` and a ``<title>``.
The run directory is only read; ``--out-dir`` is the only place written.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

FEATURE = {
    "name": "badge",
    "summary": "shields-style flat SVG badges (recall %, sites migrated, tests, residue) from a run, "
               "threshold colours, --out-dir writes one SVG per metric",
    "commands": ["badge"],
}

METRICS: tuple[str, ...] = ("recall", "sites", "tests", "residue")
STYLES: tuple[str, ...] = ("flat", "flat-square")
COLOURS: dict[str, str] = {
    "brightgreen": "#4c1", "green": "#97ca00", "yellowgreen": "#a4a61d", "yellow": "#dfb317",
    "orange": "#fe7d37", "red": "#e05d44", "blue": "#007ec6", "lightgrey": "#9f9f9f", "grey": "#555",
}
DEFAULTS: dict[str, Any] = {
    "style": "flat",
    "labels": {"recall": "recall", "sites": "migrated", "tests": "tests", "residue": "residue"},
    "thresholds": {
        "recall": [[0.95, "brightgreen"], [0.85, "green"], [0.7, "yellow"], [0.5, "orange"], [0, "red"]],
        "sites": [[1.0, "brightgreen"], [0.75, "green"], [0.5, "yellowgreen"], [0.25, "yellow"], [0, "orange"]],
        "residue": [[0, "brightgreen"], [5, "yellow"], [20, "orange"], [math.inf, "red"]],
    },
    "label_colour": "grey",
}

# Advance widths (px) of 11px Verdana for printable ASCII; anything else uses _WIDE.
_WIDTHS: dict[str, float] = {
    " ": 3.9, "!": 4.7, '"': 5.6, "#": 9.6, "$": 7.0, "%": 11.9, "&": 8.0, "'": 3.0, "(": 4.9, ")": 4.9,
    "*": 7.0, "+": 9.2, ",": 4.0, "-": 5.0, ".": 4.0, "/": 5.0, ":": 5.0, ";": 5.0, "<": 9.2, "=": 9.2,
    ">": 9.2, "?": 6.0, "@": 11.0, "[": 4.9, "\\": 5.0, "]": 4.9, "^": 9.2, "_": 7.0, "`": 7.0, "{": 7.0,
    "|": 5.0, "}": 7.0, "~": 9.2,
    **dict.fromkeys("0123456789", 7.0),
    "A": 7.5, "B": 7.6, "C": 7.7, "D": 8.5, "E": 7.0, "F": 6.3, "G": 8.5, "H": 8.3, "I": 4.6, "J": 5.0,
    "K": 7.6, "L": 6.1, "M": 9.3, "N": 8.2, "O": 8.7, "P": 6.6, "Q": 8.7, "R": 7.7, "S": 7.5, "T": 6.8,
    "U": 8.1, "V": 7.5, "W": 10.9, "X": 7.5, "Y": 6.8, "Z": 7.5,
    "a": 6.6, "b": 6.8, "c": 5.8, "d": 6.8, "e": 6.6, "f": 3.8, "g": 6.8, "h": 7.0, "i": 3.0, "j": 3.8,
    "k": 6.5, "l": 3.0, "m": 10.7, "n": 7.0, "o": 6.7, "p": 6.8, "q": 6.8, "r": 4.7, "s": 5.7, "t": 4.3,
    "u": 7.0, "v": 6.5, "w": 9.0, "x": 6.5, "y": 6.5, "z": 5.8,
}
_WIDE = 7.5
_PAD = 6          # horizontal padding on each side of a text block
_HEIGHT = 20


def text_width(text: str) -> float:
    """Estimated rendered width in px of ``text`` at 11px Verdana."""
    return sum(_WIDTHS.get(ch, _WIDE) for ch in text)


def colour_hex(name: str) -> str:
    """A named shields colour or a ``#rgb``/``#rrggbb`` hex colour."""
    if name in COLOURS:
        return COLOURS[name]
    s = str(name)
    if s.startswith("#") and len(s) in (4, 7) and all(c in "0123456789abcdefABCDEF" for c in s[1:]):
        return s
    raise ValueError(f"unknown colour {name!r}; use a name ({', '.join(COLOURS)}) or #rrggbb")


def pick_colour(value: float | None, steps: list[list[Any]], *, upper: bool = False) -> str:
    """First colour whose bound ``value`` meets (``>= min``; ``<= max`` when ``upper``)."""
    if value is None:
        return "lightgrey"
    for bound, colour in steps:
        b = float(bound)
        if (value <= b) if upper else (value >= b):
            return str(colour)
    return str(steps[-1][1]) if steps else "lightgrey"


def metric_value(view: Any, metric: str, thresholds: dict[str, Any]) -> tuple[str, str, float | None]:
    """``(value text, colour name, numeric value)`` of one metric for a loaded run."""
    from ariadne.features._run_digest_data import final_tests, recall, residue_count, site_status

    if metric == "recall":
        r = recall(view, "sites")
        return ("n/a" if r is None else f"{r * 100:.0f}%"), pick_colour(r, thresholds["recall"]), r
    if metric == "sites":
        st = site_status(view)
        total, done = sum(st.values()), st.get("applied", 0)
        ratio = done / total if total else None
        return (f"{done}/{total}" if total else "n/a"), pick_colour(ratio, thresholds["sites"]), ratio
    if metric == "tests":
        final = final_tests(view)
        if not final or final["passed"] is None:
            return "n/a", "lightgrey", None
        c = final["counts"]
        failed = c.get("failed", 0) + c.get("errors", 0)
        if not final["passed"] or failed:
            return f"{failed} failed" if failed else "failing", "red", 0.0
        return (f"{c['passed']} passed" if "passed" in c else "passing"), "brightgreen", 1.0
    if metric == "residue":
        n = residue_count(view) if (view.sites or view.summary) else None
        return ("n/a" if n is None else str(n)), pick_colour(n, thresholds["residue"], upper=True), n
    raise ValueError(f"unknown metric {metric!r}; choose from {', '.join(METRICS)}")


def _xml(text: str) -> str:
    """Escape for SVG text *and* double-quoted attribute values (``aria-label``)."""
    return escape(text, {'"': "&quot;"})


def render_svg(label: str, value: str, colour: str, *, style: str = "flat", label_colour: str = "grey") -> str:
    """A shields-style badge as a standalone SVG document."""
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; choose one of {', '.join(STYLES)}")
    lw = round(text_width(label)) + 2 * _PAD
    vw = round(text_width(value)) + 2 * _PAD
    total = lw + vw
    title = _xml(f"{label}: {value}")
    lab, val = _xml(label), _xml(value)
    lx, vx = lw / 2, lw + vw / 2
    radius = 3 if style == "flat" else 0
    gradient = ('<linearGradient id="s" x2="0" y2="100%"><stop offset="0" stop-color="#bbb" stop-opacity=".1"/>'
                '<stop offset="1" stop-opacity=".1"/></linearGradient>') if style == "flat" else ""
    overlay = f'<rect width="{total}" height="{_HEIGHT}" fill="url(#s)"/>' if style == "flat" else ""
    texts = "".join(
        f'<text x="{x}" y="15" fill="#010101" fill-opacity=".3" aria-hidden="true">{t}</text>'
        f'<text x="{x}" y="14" fill="#fff">{t}</text>' for x, t in ((lx, lab), (vx, val)))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="{_HEIGHT}" '
        f'viewBox="0 0 {total} {_HEIGHT}" role="img" aria-label="{title}">'
        f"<title>{title}</title>{gradient}"
        f'<clipPath id="r"><rect width="{total}" height="{_HEIGHT}" rx="{radius}" fill="#fff"/></clipPath>'
        f'<g clip-path="url(#r)"><rect width="{lw}" height="{_HEIGHT}" fill="{colour_hex(label_colour)}"/>'
        f'<rect x="{lw}" width="{vw}" height="{_HEIGHT}" fill="{colour_hex(colour)}"/>{overlay}</g>'
        f'<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" '
        f'text-rendering="geometricPrecision" font-size="11">{texts}</g></svg>\n'
    )


def build_badges(view: Any, metrics: list[str], conf: dict[str, Any], *, style: str) -> dict[str, dict[str, Any]]:
    """``{metric: {label, value, colour, number, svg}}`` for the requested metrics."""
    from ariadne.guard.policy import redact

    thresholds = {**DEFAULTS["thresholds"], **(conf.get("thresholds") or {})}
    labels = {**DEFAULTS["labels"], **(conf.get("labels") or {})}
    out: dict[str, dict[str, Any]] = {}
    for metric in metrics:
        value, colour, number = metric_value(view, metric, thresholds)
        label = redact(str(labels[metric]))[:40]
        out[metric] = {"label": label, "value": value, "colour": colour, "number": number,
                       "svg": render_svg(label, value, colour, style=style,
                                         label_colour=str(conf.get("label_colour") or "grey"))}
    return out


def cmd_badge(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._run_digest_data import load_view

    conf = feature_config(_config(args), "badge", DEFAULTS)
    style = args.style or str(conf["style"])
    metrics = list(dict.fromkeys(args.metric or METRICS))
    badges = build_badges(load_view(args.run), metrics, conf, style=style)
    if args.out_dir:
        out_dir = args.out_dir.expanduser().resolve()
        if out_dir.exists() and not out_dir.is_dir():
            raise ValueError(f"--out-dir is not a directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        written = {}
        for metric, b in badges.items():
            path = out_dir / f"{metric}.svg"
            if path.is_symlink():
                raise ValueError(f"refusing to write through symlink {path}")
            path.write_text(b["svg"], encoding="utf-8")
            written[metric] = str(path)
        _emit({"run": str(args.run), "style": style, "written": written,
               "badges": {m: {k: v for k, v in b.items() if k != "svg"} for m, b in badges.items()}})
    elif len(badges) == 1 and not args.json:
        print(next(iter(badges.values()))["svg"], end="")
    else:
        _emit({"run": str(args.run), "style": style, "badges": badges})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("badge", help="shields-style SVG badges (recall, sites migrated, tests, residue) for a run",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory (read-only)")
    p.add_argument("--metric", action="append", choices=METRICS,
                   help="badge to make (repeatable; default all). One metric without --out-dir prints the SVG")
    p.add_argument("--style", choices=STYLES, default=None, help="badge style (default: config, flat)")
    p.add_argument("--out-dir", type=Path, default=None, help="write <metric>.svg files here; prints a JSON summary")
    p.add_argument("--json", action="store_true", help="print JSON (with the SVG strings) even for one metric")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_badge)
