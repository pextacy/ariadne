"""Inline SVG chart primitives for ``ariadne dashboard`` (private helper, stdlib only).

Every chart is a self-contained ``<svg>`` string: colours come from CSS classes defined by
the page (``.c1``..``.c8``, ``.cother``, ``.risk-low``...), hover text from ``<title>``
elements, so the output needs no JavaScript and no network. All text is HTML-escaped here;
callers pass plain strings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from html import escape

_FONT_PX = 12
_LABEL_CHARS = 28


@dataclass(frozen=True)
class Series:
    """One line of a line chart: ``values[i]`` belongs to x position ``i`` (None = no data)."""
    label: str
    css: str
    values: list[float | None]


@dataclass(frozen=True)
class Segment:
    """One stacked-bar segment kind (e.g. a pipeline stage or a risk level)."""
    label: str
    css: str


def shorten(text: str, n: int = _LABEL_CHARS) -> str:
    """``text`` cut to ``n`` characters with an ellipsis."""
    return text if len(text) <= n else text[: max(1, n - 1)] + "…"


def nice_ticks(vmax: float, n: int = 5) -> list[float]:
    """0..>=vmax in about ``n`` round steps (1, 2, 2.5, 5 x 10^k)."""
    if vmax <= 0 or not math.isfinite(vmax):
        return [0.0, 1.0]
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    count = math.ceil(vmax / step - 1e-9)
    return [round(i * step, 10) for i in range(count + 1)]


def fmt_num(v: float) -> str:
    """Compact number: 0.5, 12, 1.2k."""
    if abs(v) >= 1000:
        return f"{v / 1000:.1f}k"
    if v == int(v):
        return str(int(v))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def fmt_seconds(s: float) -> str:
    """Human duration: 850ms, 12.3s, 6m05s."""
    if s < 1:
        return f"{s * 1000:.0f}ms"
    if s < 60:
        return f"{s:.1f}s"
    m, sec = divmod(int(round(s)), 60)
    return f"{m}m{sec:02d}s"


def _svg_open(width: int, height: int, label: str) -> str:
    return (f'<svg class="chart" viewBox="0 0 {width} {height}" width="100%" role="img" '
            f'aria-label="{escape(label)}" xmlns="http://www.w3.org/2000/svg">')


def empty_chart(message: str, width: int = 720, height: int = 80) -> str:
    """Placeholder SVG for a chart without data."""
    return (_svg_open(width, height, message)
            + f'<text class="muted" x="{width / 2}" y="{height / 2}" text-anchor="middle">{escape(message)}</text></svg>')


def line_chart(x_labels: list[str], series: list[Series], *, y_max: float = 1.0, width: int = 720,
               height: int = 260, value_fmt: str = "{:.3f}") -> str:
    """Lines over x positions 1..N; points carry a hover title. ``y`` is 0..``y_max``."""
    if not x_labels or not any(v is not None for s in series for v in s.values):
        return empty_chart("no recall data in any run")
    left, right, top, bottom = 44, 16, 12, 34
    pw, ph = width - left - right, height - top - bottom
    n = len(x_labels)

    def x(i: int) -> float:
        return left + (pw / 2 if n == 1 else pw * i / (n - 1))

    def y(v: float) -> float:
        return top + ph * (1 - min(max(v / y_max, 0.0), 1.0))

    parts = [_svg_open(width, height, "line chart: " + ", ".join(s.label for s in series))]
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y(t * y_max)
        parts.append(f'<line class="{"axis" if t == 0 else "grid"}" x1="{left}" x2="{width - right}" '
                     f'y1="{yy:.1f}" y2="{yy:.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 6}" y="{yy + 4:.1f}" text-anchor="end">{fmt_num(t * y_max)}</text>')
    step = max(1, math.ceil(n / 20))
    for i in range(0, n, step):
        parts.append(f'<text class="tick" x="{x(i):.1f}" y="{height - bottom + 16}" text-anchor="middle">{i + 1}</text>')
    parts.append(f'<text class="tick" x="{left + pw / 2:.1f}" y="{height - 4}" text-anchor="middle">run # (oldest first)</text>')
    for s in series:
        parts.append(_polyline(s, x, y))
    for s in series:
        for i, v in enumerate(s.values):
            if v is None:
                continue
            tip = f"#{i + 1} {x_labels[i]}\n{s.label}: {value_fmt.format(v)}"
            parts.append(f'<g class="pt"><title>{escape(tip)}</title>'
                         f'<circle class="hit" cx="{x(i):.1f}" cy="{y(v):.1f}" r="9"/>'
                         f'<circle class="dot {s.css}" cx="{x(i):.1f}" cy="{y(v):.1f}" r="4"/></g>')
    parts.append("</svg>")
    return "".join(parts)


def _polyline(s: Series, x, y) -> str:
    """Path for one series; ``None`` values break the line instead of bridging it."""
    d: list[str] = []
    pen_down = False
    for i, v in enumerate(s.values):
        if v is None:
            pen_down = False
            continue
        d.append(f'{"L" if pen_down else "M"}{x(i):.1f},{y(v):.1f}')
        pen_down = True
    return f'<path class="line {s.css}" d="{" ".join(d)}"/>' if d else ""


def stacked_bars(rows: list[tuple[str, list[float]]], segments: list[Segment], *, normalize: bool,
                 unit: str = "s", width: int = 720, bar_h: int = 18, gap: int = 8,
                 totals: list[str] | None = None) -> str:
    """Horizontal stacked bars, one row per ``(label, values-per-segment)``.

    ``normalize`` draws every bar as 100% (share of its own total); otherwise all bars share
    one linear axis. ``totals`` (optional, one per row) is printed right of each bar.
    """
    if not rows or not any(sum(v) > 0 for _, v in rows):
        return empty_chart("no data in any run")
    left, right, top = 190, 70, 8
    bottom = 26
    pw = width - left - right
    height = top + len(rows) * (bar_h + gap) + bottom
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0] if normalize else nice_ticks(max(sum(v) for _, v in rows))
    scale_max = ticks[-1] or 1.0
    parts = [_svg_open(width, height, "stacked bar chart: " + ", ".join(s.label for s in segments))]
    axis_y = top + len(rows) * (bar_h + gap)
    for t in ticks:
        xx = left + pw * t / scale_max
        parts.append(f'<line class="grid" x1="{xx:.1f}" x2="{xx:.1f}" y1="{top}" y2="{axis_y}"/>')
        if normalize:
            label = f"{t * 100:.0f}%"
        else:
            label = fmt_seconds(t) if unit == "s" and t else fmt_num(t)
        parts.append(f'<text class="tick" x="{xx:.1f}" y="{axis_y + 16}" text-anchor="middle">{label}</text>')
    for r, (label, values) in enumerate(rows):
        yy = top + r * (bar_h + gap)
        total = sum(values)
        parts.append(f'<text class="label" x="{left - 8}" y="{yy + bar_h / 2 + 4:.1f}" text-anchor="end">'
                     f'<title>{escape(label)}</title>{escape(shorten(label))}</text>')
        parts.extend(_bar_segments(values, segments, yy, left, pw, bar_h,
                                   (total if normalize else scale_max) or 1.0, label, unit))
        if totals:
            parts.append(f'<text class="tick" x="{left + pw + 6}" y="{yy + bar_h / 2 + 4:.1f}">{escape(totals[r])}</text>')
    parts.append(f'<line class="axis" x1="{left}" x2="{left}" y1="{top}" y2="{axis_y}"/></svg>')
    return "".join(parts)


def _bar_segments(values: list[float], segments: list[Segment], yy: float, left: float, pw: float,
                  bar_h: int, denom: float, row_label: str, unit: str) -> list[str]:
    """Rects of one bar; a 2px surface gap separates adjacent segments."""
    out: list[str] = []
    total = sum(values) or 1.0
    xx = left
    for seg, v in zip(segments, values):
        if v <= 0:
            continue
        w = pw * v / denom
        shown = fmt_seconds(v) if unit == "s" else fmt_num(v)
        tip = f"{row_label}\n{seg.label}: {shown} ({v / total * 100:.1f}%)"
        out.append(f'<g class="seg"><title>{escape(tip)}</title><rect class="{seg.css}" x="{xx:.2f}" '
                   f'y="{yy}" width="{max(w - 2, 0.75):.2f}" height="{bar_h}"/></g>')
        xx += w
    return out
