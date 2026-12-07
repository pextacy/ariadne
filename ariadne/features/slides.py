"""``ariadne slides``: a standalone, offline HTML slide deck of one run, for the demo presentation.

Usage::

    ariadne slides --run runs/offline-migrate-final                       # HTML on stdout
    ariadne slides --run runs/offline-migrate-final --out /tmp/deck.html  # write it; JSON summary on stdout
    ariadne slides --run RUN --title "Ariadne @ Infer-a-thon" --top 8 --out deck.html

Slides, in order: title (spec, repo, run, headline numbers), the problem (spec description and
source API), pipeline stages with their timings (bars to scale), sites by risk and status,
batches kept / rolled back (with the rollback reasons), tests (final gate, gate runs), recall
and precision, why sites were skipped, the riskiest sites, and a closing summary. Slides with
nothing to say (e.g. no batches in a dry run) still appear with a short "not in this run" note,
so the deck has the same shape for every run.

Navigation: Right / Down / PageDown / Space / Enter = next, Left / Up / PageUp / Backspace = back,
Home / End = first / last, ``#5`` in the URL opens slide 5; clicking the right / left half of a
slide also moves. Printing (or "Save as PDF") gives one slide per landscape page.

Everything is HTML-escaped, secret-redacted and has local paths made relative or anonymous; a
Content-Security-Policy forbids any network access. The deck holds no timestamps of its own, so
the same run always gives the same file. The run directory is only read; ``--out`` is the only
write. Exit codes: 0 ok, 2 bad input.

Config (``features.slides``, optional): ``top`` (riskiest sites / skip reasons listed, default 6),
``title`` (deck title; default: the spec title).
"""
from __future__ import annotations

import argparse
import math
from html import escape
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "slides",
    "summary": "standalone offline HTML slide deck of a run (spec, stage timings, risk, batches, tests, "
               "recall/precision, skips); keyboard nav, print CSS",
    "commands": ["slides"],
}

DEFAULTS: dict[str, Any] = {"top": 6, "title": None}

_CSS = """
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:#0f1419;color:#e6e1cf;font:18px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.slide{display:none;position:absolute;inset:0;padding:5vh 7vw;overflow:auto;flex-direction:column;justify-content:center}
.slide.active{display:flex}
h1{font-size:2.6em;margin:.2em 0;line-height:1.1}
h2{font-size:1.8em;margin:0 0 .6em;color:#ffb454}
.kicker{color:#95e6cb;text-transform:uppercase;letter-spacing:.12em;font-size:.8em}
.muted{color:#8a9199}
.big{font-size:1.25em}
.stats{display:flex;gap:1.2em;flex-wrap:wrap;margin-top:1.2em}
.stat{background:#1a222c;border-radius:10px;padding:.7em 1.1em;min-width:9em}
.stat b{display:block;font-size:1.9em;color:#fff}
table{border-collapse:collapse;margin:.4em 0;min-width:50%}
th,td{padding:.35em .9em;text-align:left;border-bottom:1px solid #2a3440}
th{color:#95e6cb;font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:.9em;background:#ffb454;border-radius:3px;min-width:2px}
.ok{color:#aad94c}.bad{color:#f07178}.warn{color:#ffb454}
code{font-family:ui-monospace,Menlo,Consolas,monospace;background:#1a222c;padding:.05em .35em;border-radius:4px;font-size:.9em}
.nw{display:inline-block;min-width:12em}
ul{margin:.3em 0}li{margin:.25em 0}
footer{position:fixed;bottom:1.2vh;right:2vw;color:#8a9199;font-size:.75em}
@media print{
  @page{size:landscape;margin:0}
  html,body{height:auto;background:#fff;color:#111}
  .slide{display:flex!important;position:relative;inset:auto;height:100vh;page-break-after:always;break-after:page;overflow:hidden}
  .slide:last-of-type{page-break-after:auto;break-after:auto}
  .stat,code{background:#f1f1f1}.stat b{color:#111}h2{color:#b35c00}.kicker,th{color:#00796b}
  footer{display:none}
}
"""

_NOSCRIPT_CSS = ".slide{display:flex;position:relative;inset:auto;min-height:100vh}footer{display:none}"

_JS = """
(function(){
  var s=document.querySelectorAll('.slide'),i=0,f=document.getElementById('pos');
  function go(n){i=Math.max(0,Math.min(s.length-1,n));
    for(var k=0;k<s.length;k++){s[k].classList.toggle('active',k===i);s[k].setAttribute('aria-hidden',k===i?'false':'true');}
    f.textContent=(i+1)+' / '+s.length;
    if(location.hash!=='#'+(i+1)){history.replaceState(null,'','#'+(i+1));}}
  document.addEventListener('keydown',function(e){
    var k=e.key;
    if(k==='ArrowRight'||k==='ArrowDown'||k==='PageDown'||k===' '||k==='Enter'){go(i+1);e.preventDefault();}
    else if(k==='ArrowLeft'||k==='ArrowUp'||k==='PageUp'||k==='Backspace'){go(i-1);e.preventDefault();}
    else if(k==='Home'){go(0);e.preventDefault();}
    else if(k==='End'){go(s.length-1);e.preventDefault();}});
  document.addEventListener('click',function(e){if(e.target.closest('a'))return;go(e.clientX>innerWidth/2?i+1:i-1);});
  window.addEventListener('hashchange',function(){var n=parseInt(location.hash.slice(1),10);if(n)go(n-1);});
  var n=parseInt(location.hash.slice(1),10);go(n?n-1:0);
})();
"""


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def _n(value: Any) -> str:
    return "n/a" if value is None else _e(value)


def _table(header: list[str], rows: list[list[Any]], numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    head = "".join(f'<th{" class=n" if i in numeric else ""}>{_e(h)}</th>' for i, h in enumerate(header))
    body = "".join("<tr>" + "".join(f'<td{" class=n" if i in numeric else ""}>{c}</td>' for i, c in enumerate(r))
                   + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _stat(label: str, value: str, cls: str = "") -> str:
    return f'<div class="stat"><b class="{cls}">{value}</b>{_e(label)}</div>'


def _slide(kicker: str, title: str, body: str, *, h1: bool = False) -> str:
    tag = "h1" if h1 else "h2"
    return (f'<section class="slide" aria-label="{_e(title)}"><div class="kicker">{_e(kicker)}</div>'
            f"<{tag}>{_e(title)}</{tag}>{body}</section>")


def _tests_text(f: dict[str, Any]) -> tuple[str, str]:
    final = f["tests"]["final"]
    if final is None:
        return "n/a", "muted"
    counts = final.get("counts") or {}
    if final.get("passed") is True:
        return f"{counts.get('passed', '?')} passed", "ok"
    if final.get("passed") is False:
        return f"{counts.get('failed', '?')} failed", "bad"
    return "unknown", "muted"


def slide_title(f: dict[str, Any], title: str) -> str:
    from ariadne.features._run_present_data import fmt_seconds, pct

    s = f["sites"]
    tests, cls = _tests_text(f)
    kind = "plan (dry run)" if f["dry_run"] else "migration run"
    body = (f'<p class="big">{_e(f["spec"]["id"])} on <code>{_n(f["repo"])}</code></p>'
            f'<p class="muted">{_e(kind)} <code>{_e(f["run_path"])}</code> &middot; planner {_n(f["planner"])} '
            f'&middot; SIE {_n(f["sie_mode"])}</p><div class="stats">'
            + _stat("sites migrated", f'{s["migrated"]}/{s["total"]}')
            + _stat("tests", _e(tests), cls)
            + _stat("site recall", _e(pct(f["quality"]["recall"])))
            + _stat("run time", _e(fmt_seconds(f["total_s"]))) + "</div>")
    return _slide("Ariadne migration", title, body, h1=True)


def slide_problem(f: dict[str, Any]) -> str:
    spec = f["spec"]
    apis = ", ".join(f"<code>{_e(a)}</code>" for a in spec["source_api"])
    more = spec["n_source_api"] - len(spec["source_api"])
    body = f'<p>{_e(spec["description"]) or "<span class=muted>(no description in the spec)</span>"}</p>'
    if apis:
        tail = f" and {more} more" if more > 0 else ""
        body += f'<p class="muted">Source API ({spec["n_source_api"]}): {apis}{tail}</p>'
    if spec["target_api"]:
        body += ('<p class="muted">Target API: '
                 + ", ".join(f"<code>{_e(a)}</code>" for a in dict.fromkeys(spec["target_api"])) + "</p>")
    return _slide("The problem", spec["title"], body)


def slide_pipeline(f: dict[str, Any]) -> str:
    from ariadne.features._run_present_data import fmt_seconds

    stages = f["stages"]
    if not stages:
        return _slide("Pipeline", "index → extract → plan → act → guard → report",
                      '<p class="muted">No stage timings in this run.</p>')
    secs = [st["seconds"] if math.isfinite(st["seconds"]) and st["seconds"] > 0 else 0.0 for st in stages]
    peak = max(secs) or 1.0
    total = sum(secs) or 1.0
    rows = [[f'<code>{_e(st["stage"])}</code>', _e(fmt_seconds(st["seconds"])), _e(f'{sec / total:.1%}'),
             f'<div class="bar" style="width:{max(sec / peak * 18, 0.1):.2f}em"></div>'] for st, sec in zip(stages, secs)]
    body = _table(["stage", "time", "share", ""], rows, {1, 2})
    body += f'<p class="muted">Total {_e(fmt_seconds(f["total_s"]))}'
    if f["n_candidates"] is not None:
        body += f' &middot; {_e(f["n_candidates"])} candidate chunks retrieved'
    body += "</p>"
    return _slide("Pipeline", "Stages and timings", body)


def slide_sites(f: dict[str, Any]) -> str:
    from ariadne.features._run_present_data import STATUSES

    risk = f["risk"]
    if not risk:
        return _slide("Sites", "Call sites by risk", '<p class="muted">No confirmed sites in this run.</p>')
    cols = [st for st in STATUSES if any(r.get(st) for r in risk.values())] or ["pending"]
    rows = [[_e(level)] + [_e(r.get(st, 0)) for st in cols] + [f"<b>{_e(r['total'])}</b>"] for level, r in risk.items()]
    total = [f"<b>{_e(sum(r.get(st, 0) for r in risk.values()))}</b>" for st in cols]
    rows.append(["<b>all</b>"] + total + [f"<b>{_e(f['sites']['total'])}</b>"])
    body = _table(["risk"] + cols + ["total"], rows, set(range(1, len(cols) + 2)))
    if f["sites"]["files"]:
        body += f'<p class="muted">{_e(f["sites"]["total"])} confirmed sites in {_e(f["sites"]["files"])} files</p>'
    return _slide("Sites", "Call sites by risk and outcome", body)


def slide_batches(f: dict[str, Any]) -> str:
    b = f["batches"]
    if not f["n_batches"]:
        return _slide("Act", "Test-gated batches", '<p class="muted">No batches in this run.</p>')
    body = ('<div class="stats">' + _stat("kept", _e(b["kept"]), "ok") + _stat("rolled back", _e(b["rolled_back"]),
                                                                            "bad" if b["rolled_back"] else "")
            + _stat("skipped", _e(b["skipped"])) + _stat("pending", _e(b["pending"])) + "</div>")
    if f["dry_run"]:
        body += '<p class="muted">Dry run: batches were planned, not applied.</p>'
    if f["rollbacks"]:
        body += "<p>Rolled back (tests went red, the batch was undone):</p><ul>" + "".join(
            f'<li><code>{_e(r["batch"])}</code> ({_n(r["risk"])} risk, {_n(r["sites"])} sites): {_e(r["reason"])}</li>'
            for r in f["rollbacks"]) + "</ul>"
    return _slide("Act", "Test-gated batches", body)


def slide_tests(f: dict[str, Any]) -> str:
    t = f["tests"]
    final = t["final"]
    text, cls = _tests_text(f)
    body = '<div class="stats">' + _stat("final test state", _e(text), cls)
    body += _stat("gate runs", _e(t["runs"])) + _stat("green", _e(t["passed"]), "ok")
    body += _stat("red", _e(t["failed"]), "bad" if t["failed"] else "") + "</div>"
    if final is not None:
        body += f'<p class="muted">From {_e(final["source"])}: <code>{_e(final["summary"])}</code></p>'
    else:
        body += '<p class="muted">No test run recorded in this run.</p>'
    return _slide("Guard rails", "Tests after every batch", body)


def slide_quality(f: dict[str, Any]) -> str:
    from ariadne.features._run_present_data import pct

    q = f["quality"]
    rows = [["confirmed sites", _e(pct(q["recall"])), _e(pct(q["precision"]))],
            ["retrieval", _e(pct(q["retrieval_recall"])), _e(pct(q["retrieval_precision"]))]]
    body = _table(["vs AST ground truth", "recall", "precision"], rows, {1, 2})
    g = f["guard"]
    body += (f'<p class="muted">Guard: {_e(g["decisions"])} decisions, {_e(g["blocked"])} blocked, '
             f'{_e(g["commands_run"])} guarded commands run</p>')
    return _slide("Quality", "Recall and precision", body)


def slide_skips(f: dict[str, Any]) -> str:
    if not f["skips"]:
        return _slide("Honesty", "What was not migrated", '<p class="muted">Every confirmed site was handled.</p>')
    rows = [[_e(s["count"]), f'<span class="nw">{_e(s["reason"])}</span>',
             f'<span class="muted">{_e(s["example"])}</span>']
            for s in f["skips"]]
    body = f'<p>{_e(f["sites"]["residue"])} of {_e(f["sites"]["total"])} sites left on the source API, by reason:</p>'
    return _slide("Honesty", "What was not migrated, and why", body + _table(["sites", "reason", "example"], rows, {0}))


def slide_risks(f: dict[str, Any]) -> str:
    if not f["top_risks"]:
        return _slide("Risk", "Riskiest sites", '<p class="muted">No sites.</p>')
    rows = [[f'<code>{_e(r["loc"])}</code>', _n(r["risk"]), _n(r["score"]), _e(", ".join(r["tags"])), _n(r["status"])]
            for r in f["top_risks"]]
    return _slide("Risk", "Riskiest sites", _table(["site", "risk", "score", "tags", "status"], rows, {2}))


def slide_close(f: dict[str, Any]) -> str:
    from ariadne.features._run_present_data import fmt_seconds, pct

    s, b = f["sites"], f["batches"]
    text, _ = _tests_text(f)
    items = [f"{s['migrated']} of {s['total']} sites migrated; {s['residue']} left with a stated reason",
             f"{b['kept']} batches kept, {b['rolled_back']} rolled back by the test gate",
             f"tests: {text}", f"site recall {pct(f['quality']['recall'])}, precision {pct(f['quality']['precision'])}",
             f"{f['guard']['blocked']} commands blocked by the guard",
             f"total time {fmt_seconds(f['total_s'])}"]
    body = "<ul class=big>" + "".join(f"<li>{_e(i)}</li>" for i in items) + "</ul>"
    if f["branch"]:
        body += (f'<p class="muted">Branch <code>{_e(f["branch"])}</code>; '
                 "the PR is opened only with owner approval.</p>")
    return _slide("Summary", "Takeaways", body)


def build_deck(f: dict[str, Any], *, title: str | None = None) -> str:
    """The complete HTML document for the run facts ``f``."""
    deck_title = title or f["spec"]["title"]
    first = slide_title(f, deck_title).replace('class="slide"', 'class="slide active"', 1)
    slides = [first, slide_problem(f), slide_pipeline(f), slide_sites(f), slide_batches(f),
              slide_tests(f), slide_quality(f), slide_skips(f), slide_risks(f), slide_close(f)]
    csp = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:"
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="generator" content="ariadne slides"><title>{_e(deck_title)}</title>'
            f"<style>{_CSS}</style><noscript><style>{_NOSCRIPT_CSS}</style></noscript></head><body>\n"
            + "\n".join(slides)
            + f'\n<footer><span id="pos"></span> &middot; {_e(f["run"])}</footer>'
            + f"<script>{_JS}</script></body></html>\n")


def cmd_slides(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._run_present_data import check_out, facts, load_view, scrub

    conf = feature_config(_config(args), "slides", DEFAULTS)
    top = int(args.top if args.top is not None else conf["top"])
    if top < 1:
        raise ValueError("--top must be >= 1")
    title = args.title or conf.get("title")
    out = check_out(args.out, args.run) if args.out and str(args.out) != "-" else None
    f = facts(load_view(args.run), top=top)
    html = build_deck(f, title=scrub(title, 160) if title else None)
    if out is None:
        print(html, end="")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    _emit({"written": str(out), "run": f["run"], "spec": f["spec"]["id"], "slides": html.count('<section class="slide'),
           "bytes": len(html.encode("utf-8"))})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("slides", help="standalone offline HTML slide deck of a run (keyboard nav, print CSS)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory (read-only)")
    p.add_argument("--out", type=Path, default=None, help="write the deck here (default or '-': stdout)")
    p.add_argument("--title", default=None, help="deck title (default: the spec title)")
    p.add_argument("--top", type=int, default=None, help="riskiest sites / skip reasons to show (default 6)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_slides)

