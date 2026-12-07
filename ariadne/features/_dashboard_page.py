"""HTML page assembly for ``ariadne dashboard`` (private helper).

``render_page`` turns the collected run records (see ``dashboard.collect_runs``) into one
standalone HTML document: stat tiles, the runs table with links to every artifact, and three
inline SVG charts (recall over runs, stacked stage timings with a CSS-only seconds/share
toggle, risk mix). A Content-Security-Policy forbids loading anything; links to run files
are plain navigation. Light and dark themes follow the OS setting.
"""
from __future__ import annotations

from collections.abc import Callable
from html import escape
from typing import Any

from ariadne.features._dashboard_svg import Segment, Series, fmt_seconds, line_chart, stacked_bars

STAGE_ORDER = ("index", "search", "extract", "eval", "risk", "plan", "act", "baseline", "report")
MAX_STAGE_SLOTS = 7  # categorical slots for stages; the rest fold into "other"
RECALL_SERIES = (("retrieval", "retrieval recall"), ("retrieval_semantic", "semantic-only recall"),
                 ("sites", "confirmed-sites recall"))
RISK_LEVELS = ("low", "medium", "high")
_STATUS_BADGE = {"ok": ("good", "✓"), "failed": ("critical", "✕"), "incomplete": ("warning", "!")}

_CSS = """

:root{color-scheme:light;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;
--axis:#c2c2c2;--ring:rgba(11,11,11,.10);--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;
--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;--other:#a3a3a3;--r1:#84b9f3;--r2:#2370cd;--r3:#0e3d7e;
--good:#0aac23;--warning:#fbb315;--critical:#dc3c3d;--link:#1b64be}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;
--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--ring:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;
--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;--other:#6b6b6b;--r1:#9dc8f7;--r2:#338ced;
--r3:#1757ac;--link:#84b9f3}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{padding:24px;max-width:1280px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 8px}
.sub,.muted{color:var(--ink2);fill:var(--ink2)}
a{color:var(--link)}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:8px;padding:16px;margin:16px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:16px 0}
.tile{background:var(--surface);border:1px solid var(--ring);border-radius:8px;padding:12px 14px}
.tile .v{font-size:24px;font-weight:600}.tile .k{color:var(--ink2);font-size:12px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:0 16px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;margin:0 0 6px;font-size:12px;color:var(--ink2)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
svg.chart{display:block;max-width:100%;font:11px system-ui,-apple-system,"Segoe UI",sans-serif}
.tick{fill:var(--ink2);font-variant-numeric:tabular-nums}.label{fill:var(--ink)}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.line{fill:none;stroke-width:2;stroke-linejoin:round}
.dot{stroke:var(--surface);stroke-width:2}.hit{fill:transparent}
.pt:hover .dot{r:6}.seg:hover rect{opacity:.8}
.c1{fill:var(--s1);stroke:var(--s1)}.c2{fill:var(--s2);stroke:var(--s2)}.c3{fill:var(--s3);stroke:var(--s3)}
.c4{fill:var(--s4);stroke:var(--s4)}.c5{fill:var(--s5);stroke:var(--s5)}.c6{fill:var(--s6);stroke:var(--s6)}
.c7{fill:var(--s7);stroke:var(--s7)}.c8{fill:var(--s8);stroke:var(--s8)}.cother{fill:var(--other);stroke:var(--other)}
svg .line{fill:none}
.risk-low{fill:var(--r1)}.risk-medium{fill:var(--r2)}.risk-high{fill:var(--r3)}
i.c1{background:var(--s1)}i.c2{background:var(--s2)}i.c3{background:var(--s3)}i.c4{background:var(--s4)}
i.c5{background:var(--s5)}i.c6{background:var(--s6)}i.c7{background:var(--s7)}i.c8{background:var(--s8)}
i.cother{background:var(--other)}i.risk-low{background:var(--r1)}i.risk-medium{background:var(--r2)}
i.risk-high{background:var(--r3)}
.toggle input{position:absolute;opacity:0}
.toggle label{display:inline-block;padding:2px 10px;border:1px solid var(--ring);border-radius:12px;cursor:pointer;
font-size:12px;margin:0 4px 8px 0;color:var(--ink2)}
.toggle input:checked+label{background:var(--ink);color:var(--surface)}
.toggle input:focus-visible+label{outline:2px solid var(--link)}
#tm-abs:checked~.pane-share,#tm-share:checked~.pane-abs{display:none}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top;white-space:nowrap}
th{color:var(--ink2);font-weight:600;position:sticky;top:0;background:var(--surface)}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.badge{display:inline-flex;gap:4px;align-items:center;font-weight:600}
.badge i{width:8px;height:8px;border-radius:50%;display:inline-block}
.b-good i{background:var(--good)}.b-warning i{background:var(--warning)}.b-critical i{background:var(--critical)}
.files a{margin-right:6px}.err{color:var(--ink2);white-space:normal;max-width:360px}
ul.problems{margin:0;padding-left:18px}
"""


def _legend(items: list[tuple[str, str]]) -> str:
    return '<div class="legend">' + "".join(f'<span><i class="{css}"></i>{escape(lbl)}</span>'
                                            for lbl, css in items) + "</div>"


def stage_segments(runs: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """(stages that get their own colour, stages folded into "other"); slots go to the
    stages with the most total time, then are shown in pipeline order."""
    totals: dict[str, float] = {}
    for r in runs:
        for st, secs in r["timings"].items():
            totals[st] = totals.get(st, 0.0) + secs
    known = [s for s in STAGE_ORDER if s in totals] + sorted(s for s in totals if s not in STAGE_ORDER)
    if len(known) <= MAX_STAGE_SLOTS + 1:
        return known, []
    top = set(sorted(known, key=lambda s: -totals[s])[:MAX_STAGE_SLOTS])
    return [s for s in known if s in top], [s for s in known if s not in top]


def _timings_chart(runs: list[dict[str, Any]]) -> str:
    own, folded = stage_segments(runs)
    segs = [Segment(s, f"c{i + 1}") for i, s in enumerate(own)]
    if folded:
        segs.append(Segment("other (" + ", ".join(folded) + ")", "cother"))
    rows = []
    for r in runs:
        vals = [float(r["timings"].get(s, 0.0)) for s in own]
        if folded:
            vals.append(sum(float(r["timings"].get(s, 0.0)) for s in folded))
        rows.append((f'#{r["index"]} {r["name"]}', vals))
    totals = [fmt_seconds(sum(v)) for _, v in rows]
    legend = _legend([(s.label, s.css) for s in segs])
    return (
        '<div class="toggle">'
        '<input type="radio" name="tm" id="tm-abs" checked><label for="tm-abs">seconds</label>'
        '<input type="radio" name="tm" id="tm-share"><label for="tm-share">share of run</label>'
        f'{legend}<div class="pane-abs">{stacked_bars(rows, segs, normalize=False, totals=totals, width=1180)}</div>'
        f'<div class="pane-share">{stacked_bars(rows, segs, normalize=True, totals=totals, width=1180)}</div></div>'
    )


def _recall_chart(runs: list[dict[str, Any]]) -> str:
    series = [Series(label, f"c{i + 1}", [r["recall"].get(key) for r in runs])
              for i, (key, label) in enumerate(RECALL_SERIES)]
    series = [s for s in series if any(v is not None for v in s.values)]
    return (_legend([(s.label, s.css) for s in series])
            + line_chart([r["name"] for r in runs], series))


def _risk_chart(runs: list[dict[str, Any]]) -> str:
    segs = [Segment(lvl, f"risk-{lvl}") for lvl in RISK_LEVELS]
    with_risk = [r for r in runs if sum(r["risk"].values())]
    rows = [(f'#{r["index"]} {r["name"]}', [float(r["risk"].get(lvl, 0)) for lvl in RISK_LEVELS])
            for r in with_risk]
    totals = [f"{int(sum(v))} sites" for _, v in rows]
    return (_legend([(s.label + " risk", s.css) for s in segs])
            + stacked_bars(rows, segs, normalize=True, unit="n", totals=totals))


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.1f}%"


def _num(v: Any) -> str:
    return "–" if v is None else escape(str(v))


def _badge(status: str) -> str:
    tone, icon = _STATUS_BADGE.get(status, ("warning", "?"))
    return f'<span class="badge b-{tone}"><i></i>{icon} {escape(status)}</span>'


def _row(r: dict[str, Any], href: Callable[[str], str]) -> str:
    b = r["batches"]
    batches = "–" if not b else f'{b.get("kept", 0)}/{b.get("rolled_back", 0)}/{b.get("skipped", 0)}'
    files = " ".join(f'<a href="{escape(href(r["path"] + "/" + f))}">{escape(f)}</a>' for f in r["files"])
    kind = "plan" if r["dry_run"] else ("migrate" if r["dry_run"] is False else "–")
    err = f'<div class="err">{escape(r["error"])}</div>' if r["error"] else ""
    return (
        f'<tr><td class="n">{r["index"]}</td>'
        f'<td><a href="{escape(href(r["path"]))}">{escape(r["name"])}</a>{err}</td>'
        f'<td>{escape(r["started_iso"] or "–")}</td><td>{_num(r["spec"])}</td><td>{kind}</td>'
        f'<td>{_num(r["sie_mode"])} / {_num(r["planner"])}</td><td>{_badge(r["status"])}</td>'
        f'<td class="n">{_num(r["n_candidates"])}</td><td class="n">{_num(r["n_sites"])}</td>'
        f'<td class="n">{_pct(r["recall"].get("retrieval"))}</td><td class="n">{_pct(r["recall"].get("sites"))}</td>'
        f'<td class="n">{_pct(r["precision"].get("sites"))}</td><td class="n">{batches}</td>'
        f'<td class="n">{fmt_seconds(r["total_s"]) if r["total_s"] is not None else "–"}</td>'
        f'<td class="files">{files}</td></tr>'
    )


def _table(runs: list[dict[str, Any]], href: Callable[[str], str]) -> str:
    head = ("#", "run", "started", "spec", "kind", "SIE / planner", "status", "cands", "sites",
            "retrieval recall", "sites recall", "sites precision", "batches k/rb/sk", "total", "files")
    body = "".join(_row(r, href) for r in reversed(runs))  # newest first
    return ('<div class="scroll"><table><thead><tr>' + "".join(f"<th>{escape(h)}</th>" for h in head)
            + f"</tr></thead><tbody>{body}</tbody></table></div>")


def _tiles(runs: list[dict[str, Any]], stats: dict[str, Any]) -> str:
    latest = runs[-1] if runs else None
    items = [
        ("runs", str(len(runs))),
        ("completed ok", str(stats["by_status"].get("ok", 0))),
        ("failed / incomplete", f'{stats["by_status"].get("failed", 0)} / {stats["by_status"].get("incomplete", 0)}'),
        ("latest sites recall", _pct(latest["recall"].get("sites")) if latest else "–"),
        ("sites applied (all runs)", str(stats["sites_applied"])),
        ("median run time", fmt_seconds(stats["median_total_s"]) if stats["median_total_s"] is not None else "–"),
    ]
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="v">{escape(v)}</div><div class="k">{escape(k)}</div></div>'
        for k, v in items) + "</div>"


def _problems(problems: list[str]) -> str:
    if not problems:
        return ""
    return ('<div class="card"><h2>Problems</h2><ul class="problems">'
            + "".join(f"<li>{escape(p)}</li>" for p in problems) + "</ul></div>")


def render_page(runs: list[dict[str, Any]], stats: dict[str, Any], problems: list[str], *, title: str,
                runs_dir: str, generated: str, href: Callable[[str], str]) -> str:
    """The whole dashboard document; ``href`` maps an absolute path to a link target."""
    body = (
        f'<h1>{escape(title)}</h1><div class="sub">{len(runs)} run(s) in '
        f'<a href="{escape(href(runs_dir))}">{escape(runs_dir)}</a> · generated {escape(generated)}</div>'
        f"{_tiles(runs, stats)}{_problems(problems)}"
        '<div class="grid2">'
        f'<div class="card"><h2>Recall over runs</h2>{_recall_chart(runs)}</div>'
        f'<div class="card"><h2>Risk mix per run</h2>{_risk_chart(runs)}</div></div>'
        f'<div class="card"><h2>Stage timings</h2>{_timings_chart(runs)}</div>'
        f'<div class="card"><h2>Runs</h2>{_table(runs, href)}</div>'
    )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{_CSS}</style></head>"
        f'<body><main class="viz-root">{body}</main></body></html>\n'
    )
