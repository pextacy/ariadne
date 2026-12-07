"""HTML rendering for the ``html-report`` feature.

Every value that reaches the page goes through :func:`esc` (HTML-escaped); the run data
was already secret-redacted by the loader. The output references no external resources
and carries a Content-Security-Policy that forbids them, so it works fully offline.
"""
from __future__ import annotations

import html
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from ariadne.features._html_report_assets import CSS, JS

_OK = {"kept", "applied", "green", "passed", "live", "allowed"}
_BAD = {"rolled_back", "failed", "error", "blocked", "red"}
_WARN = {"skipped", "medium", "mixed", "fallback"}
_RISK_CLASS = {"low": "b-ok", "medium": "b-warn", "high": "b-bad"}
_RISK_ORDER = {"high": 0, "medium": 1, "low": 2}
_PY_KEYWORDS = (
    "False None True and as assert async await break class continue def del elif else except "
    "finally for from global if import in is lambda nonlocal not or pass raise return try while with yield"
).split()
_TOKEN_RE = re.compile(
    r"(?P<com>#.*$)"
    r"|(?P<str>[rbfuRBFU]{0,2}(?:'''|\"\"\"|'(?:[^'\\\n]|\\.)*'?|\"(?:[^\"\\\n]|\\.)*\"?))"
    r"|(?P<num>\b\d[\d_]*(?:\.\d+)?\b)"
    r"|(?P<kw>\b(?:" + "|".join(_PY_KEYWORDS) + r")\b)"
)
_CODE_EXT = (".py", ".pyi", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".sh")


def esc(value: Any) -> str:
    """HTML-escape any value (``None`` becomes an empty string)."""
    return "" if value is None else html.escape(str(value), quote=True)


def badge(value: Any, cls: str | None = None) -> str:
    text = str(value or "-")
    if cls is None:
        cls = ("b-ok" if text in _OK else "b-bad" if text in _BAD else
               "b-warn" if text in _WARN else _RISK_CLASS.get(text, "b-neutral"))
    return f'<span class="badge {cls}">{esc(text)}</span>'


def pct(value: Any) -> str:
    return f"{value * 100:.1f}%" if isinstance(value, (int, float)) else "-"


def _count(value: Any) -> float:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _num(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.2f}"
    return f"{value:,}" if isinstance(value, int) else esc(value if value is not None else "-")


def _maps(value: Any) -> list[Mapping[str, Any]]:
    """The mapping items of ``value`` ([] unless it is a list): run JSON may hold anything."""
    return [v for v in value if isinstance(v, Mapping)] if isinstance(value, list) else []


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _strs(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else []


def table(headers: list[str], rows: Iterable[list[str]], *, num_cols: Iterable[int] = (),
          sortable: bool = False, table_id: str = "") -> str:
    """A table from pre-rendered (already escaped) cells."""
    nums = set(num_cols)
    sort_cls = " sortable" if sortable else ""
    head = "".join(f'<th class="{"num" if i in nums else ""}{sort_cls}">{esc(h)}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"num" if i in nums else ""}">{c}</td>' for i, c in enumerate(row)) + "</tr>"
        for row in rows)
    id_attr = f' id="{esc(table_id)}"' if table_id else ""
    if not body:
        body = f'<tr><td colspan="{len(headers)}" class="empty">none</td></tr>'
    return f"<table{id_attr}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _section(sid: str, title: str, body: str) -> str:
    return f'<section id="{esc(sid)}"><h2>{esc(title)}</h2>{body}</section>'


def _card(key: str, value: str, sub: str = "") -> str:
    return (f'<div class="card"><div class="k">{esc(key)}</div><div class="v">{esc(value)}</div>'
            f'<div class="s">{esc(sub)}</div></div>')


def render_header(m: Mapping[str, Any]) -> str:
    spec = m["spec"]
    summary = m["summary"]
    items = [("spec", spec.get("id")), ("planner", m.get("planner")), ("SIE mode", summary.get("sie_mode")),
             ("branch", summary.get("branch")), ("generated", m.get("generated_at")),
             ("dry run", summary.get("dry_run")), ("run", m.get("run_name"))]
    meta = "".join(f"<span><b>{esc(k)}:</b> {esc(v)}</span>" for k, v in items if v not in (None, ""))
    title = m.get("title") or spec.get("title") or spec.get("id") or "Ariadne migration report"
    desc = f'<p class="meta">{esc(spec["description"])}</p>' if spec.get("description") else ""
    return f'<header><h1>{esc(title)}</h1><div class="meta">{meta}</div>{desc}</header>'


def render_cards(m: Mapping[str, Any]) -> str:
    summary, site_status, batch_status = m["summary"], m["site_status"], m["batch_status"]
    evals = m["eval"]
    retrieval, sites_eval = _map(evals.get("retrieval")), _map(evals.get("sites"))
    n_files = len({str(s.get("path")) for s in m["sites"] if s.get("path")})
    baseline = m.get("baseline_tests") or {}
    total_s = summary.get("total_s")
    cards = [
        _card("Sites", str(len(m["sites"])), f"{n_files} files"),
        _card("Applied", str(site_status.get("applied", 0)), "sites edited and kept"),
        _card("Rolled back", str(site_status.get("rolled_back", 0)), "sites reverted by the test gate"),
        _card("Skipped", str(site_status.get("skipped", 0)), f"{site_status.get('failed', 0)} failed"),
        _card("Batches", str(len(m["batches"])),
              f"{batch_status.get('kept', 0)} kept / {batch_status.get('rolled_back', 0)} rolled back / "
              f"{batch_status.get('skipped', 0)} skipped"),
        _card("Retrieval recall", pct(retrieval.get("recall")), f"precision {pct(retrieval.get('precision'))}"),
        _card("Site recall", pct(sites_eval.get("recall")), f"precision {pct(sites_eval.get('precision'))}"),
        _card("Baseline tests", "green" if baseline.get("passed") else ("red" if baseline else "-"),
              str(baseline.get("summary") or "")),
        _card("SIE calls", str(sum(_count(c.get("calls")) for c in m["capabilities"])),
              f"{sum(_count(c.get('total_ms')) for c in m['capabilities']):,.0f} ms total"),
        _card("Wall time", f"{total_s:,.1f}s" if isinstance(total_s, (int, float)) else "-",
              f"diff: {m['diff_stats']['files']} files, +{m['diff_stats']['added']} -{m['diff_stats']['removed']}"),
    ]
    return _section("overview", "Overview", f'<div class="cards">{"".join(cards)}</div>')


def _location_list(items: list[Mapping[str, Any]]) -> str:
    if not items:
        return '<span class="muted">none</span>'
    lis = "".join(f"<li><code>{esc(i.get('path'))}:{esc(i.get('start_line'))}"
                  f"{'-' + esc(i.get('end_line')) if i.get('end_line') not in (None, i.get('start_line')) else ''}"
                  f"</code></li>" for i in items)
    return f'<ul class="plain">{lis}</ul>'


def render_eval(m: Mapping[str, Any]) -> str:
    evals = m["eval"]
    rows, details = [], []
    for level in ("retrieval", "sites"):
        e = evals.get(level)
        if not isinstance(e, Mapping):
            continue
        rows.append([esc(level), pct(e.get("recall")), pct(e.get("precision")), _num(e.get("tp")), _num(e.get("fp")),
                     _num(e.get("fn")), _num(e.get("n_truth")), _num(e.get("n_predicted")), esc(e.get("unit"))])
        missed, fps = _maps(e.get("missed")), _maps(e.get("false_positives"))
        details.append(f"<details><summary>{esc(level)}: {len(missed)} missed, {len(fps)} false positives</summary>"
                       f'<div class="body"><h3>Missed</h3>{_location_list(missed)}'
                       f"<h3>False positives</h3>{_location_list(fps)}</div></details>")
    gt = _map(evals.get("ground_truth"))
    note = (f'<p class="meta">Ground truth: {esc(gt.get("method"))}, {esc(gt.get("n_sites"))} sites.</p>'
            if gt else "")
    if not rows:
        return _section("eval", "Recall / precision", '<p class="empty">No evaluation in this run.</p>')
    body = table(["level", "recall", "precision", "TP", "FP", "FN", "truth", "predicted", "unit"], rows,
                 num_cols=range(1, 8)) + note + "".join(details)
    return _section("eval", "Recall / precision", body)


def render_risk(m: Mapping[str, Any]) -> str:
    risk_rows = []
    for risk, row in sorted(m["risk_table"].items(), key=lambda kv: _RISK_ORDER.get(kv[0], 9)):
        row = _map(row)
        tags = " ".join(f'<span class="tag">{esc(t)}: {esc(n)}</span>' for t, n in _map(row.get("tags")).items())
        risk_rows.append([badge(risk), _num(row.get("sites")), _num(row.get("applied")), _num(row.get("rolled_back")),
                          _num(row.get("skipped")), _num(row.get("failed")), tags])
    summary = table(["risk", "sites", "applied", "rolled back", "skipped", "failed", "tags"], risk_rows,
                    num_cols=range(1, 6))
    return _section("risk", "Risk", summary + _sites_table(m))


def _options(element_id: str, label: str, values: Iterable[str]) -> str:
    opts = "".join(f'<option value="{esc(v)}">{esc(v)}</option>' for v in values)
    return f'<label>{esc(label)} <select id="{esc(element_id)}"><option value="">all</option>{opts}</select></label>'


def _sites_table(m: Mapping[str, Any]) -> str:
    sites, site_batch, limit = m["sites"], m["site_batch"], m["max_snippet_chars"]
    risks = sorted({str(s.get("risk") or "") for s in sites} - {""}, key=lambda r: _RISK_ORDER.get(r, 9))
    statuses = sorted({str(s.get("status") or "") for s in sites} - {""})
    tags = sorted({t for s in sites for t in _strs(s.get("tags"))})
    filters = (f'<div class="filters">{_options("f-risk", "risk", risks)}{_options("f-status", "status", statuses)}'
               f'{_options("f-tag", "tag", tags)}<input id="f-q" type="search" placeholder="path, snippet, reason">'
               f'<button id="f-reset" type="button">reset</button><span class="count" id="f-count"></span></div>')
    rows = []
    for s in sites:
        snippet = str(s.get("snippet") or "").strip()
        snippet = snippet if len(snippet) <= limit else snippet[:limit] + " ..."
        loc = f"{s.get('path', '')}:{s.get('line', '')}"
        text = " ".join([loc, snippet, str(s.get("skip_reason") or "")]).lower()
        tag_list = _strs(s.get("tags"))
        attrs = (f'data-risk="{esc(s.get("risk"))}" data-status="{esc(s.get("status"))}" '
                 f'data-tags="{esc(" ".join(tag_list))}" data-text="{esc(text)}"')
        score = s.get("risk_score")
        cells = [
            f'<td><code>{esc(loc)}</code></td>',
            f'<td data-sort="{_RISK_ORDER.get(str(s.get("risk")), 9)}">{badge(s.get("risk"))}</td>',
            f'<td class="num">{esc(f"{score:.2f}" if isinstance(score, (int, float)) else "-")}</td>',
            f'<td>{badge(s.get("status"))}</td>',
            f'<td><code>{esc(site_batch.get(str(s.get("id")), "-"))}</code></td>',
            f'<td>{"".join(f"<span class=tag>{esc(t)}</span>" for t in tag_list)}</td>',
            f'<td class="snip"><pre>{esc(snippet)}</pre></td>',
            f'<td class="reason muted">{esc(s.get("skip_reason"))}</td>',
        ]
        rows.append(f"<tr {attrs}>{''.join(cells)}</tr>")
    heads = ["location", "risk", "score", "status", "batch", "tags", "snippet", "reason"]
    head = "".join(f'<th class="sortable{" num" if h == "score" else ""}">{esc(h)}</th>' for h in heads)
    body = "".join(rows) or f'<tr><td colspan="{len(heads)}" class="empty">no sites</td></tr>'
    return (f"<h3>Sites</h3>{filters}<div class=\"scroll\"><table id=\"sites-table\"><thead><tr>{head}</tr>"
            f"</thead><tbody>{body}</tbody></table></div>")


def _test_cell(tr: Mapping[str, Any]) -> str:
    if not tr:
        return '<span class="muted">not run</span>'
    gate = tr.get("gate_passed", tr.get("passed"))
    head = badge("passed" if gate else "failed") + f' <span class="muted">{esc(tr.get("gate") or "")}</span>'
    duration = tr.get("duration_s")
    dur = f' <span class="muted">({duration:.1f}s)</span>' if isinstance(duration, (int, float)) else ""
    err = f'<div class="minus">{esc(tr.get("error"))}</div>' if tr.get("error") else ""
    return f"{head}{dur}<div>{esc(tr.get('summary'))}</div>{err}"


def _edit_block(edit: Mapping[str, Any]) -> str:
    path = str(edit.get("path") or "")
    lines = [f'<span class="l hunk">{esc(path)}:{esc(edit.get("start_line"))}-{esc(edit.get("end_line"))}</span>']
    lines += [_diff_line("-" + ln, path) for ln in str(edit.get("old_text") or "").splitlines()]
    lines += [_diff_line("+" + ln, path) for ln in str(edit.get("new_text") or "").splitlines()]
    rationale = f'<div class="muted">{esc(edit.get("rationale"))}</div>' if edit.get("rationale") else ""
    return f'{rationale}<div class="diff">{"".join(lines)}</div>'


def render_batches(m: Mapping[str, Any]) -> str:
    rows, blocks = [], []
    for b in m["batches"]:
        tr = _map(b.get("test_result"))
        edits = _maps(b.get("edits"))
        rows.append([f"<code>{esc(b.get('id'))}</code>", badge(b.get("risk")), badge(b.get("status")),
                     _num(len(_strs(b.get("site_ids")))), _num(len(edits)), _test_cell(tr), esc(b.get("notes"))])
        failures = _strs(tr.get("new_failures")) or _strs(tr.get("failed_ids"))
        if not edits and not failures:
            continue
        fail_html = ("<h3>Failing tests</h3><ul class=\"plain\">" +
                     "".join(f"<li><code>{esc(f)}</code></li>" for f in failures) + "</ul>") if failures else ""
        edit_html = "".join(_edit_block(e) for e in edits)
        blocks.append(f"<details><summary>{esc(b.get('id'))} - {esc(b.get('status'))} - {len(edits)} edit(s)"
                      f"</summary><div class=\"body\">{fail_html}{edit_html}</div></details>")
    body = table(["batch", "risk", "status", "sites", "edits", "tests", "notes"], rows, num_cols=(3, 4))
    if blocks:
        body += "<h3>Batch edits and failures</h3>" + "".join(blocks)
    return _section("batches", "Batches", body)


def highlight(code: str, path: str) -> str:
    """Escape ``code`` and wrap comments, strings, numbers and keywords in token spans."""
    if not path.endswith(_CODE_EXT):
        return esc(code)
    is_py = path.endswith((".py", ".pyi"))
    out, pos = [], 0
    for mt in _TOKEN_RE.finditer(code):
        kind = mt.lastgroup
        if kind == "kw" and not is_py:
            continue
        out.append(esc(code[pos:mt.start()]))
        out.append(f'<span class="tk-{kind}">{esc(mt.group())}</span>')
        pos = mt.end()
    out.append(esc(code[pos:]))
    return "".join(out)


def _diff_line(line: str, path: str) -> str:
    if line.startswith("@@"):
        return f'<span class="l hunk">{esc(line)}</span>'
    if line.startswith(("diff --git", "index ", "--- ", "+++ ", "new file", "deleted file", "similarity",
                        "rename ", "old mode", "new mode", "Binary files", "\\ No newline")):
        return f'<span class="l meta">{esc(line)}</span>'
    cls = {"+": "add", "-": "del"}.get(line[:1], "ctx")
    return f'<span class="l {cls}">{esc(line[:1])}{highlight(line[1:], path)}</span>'


def render_diff(m: Mapping[str, Any]) -> str:
    files = m["diff_files"]
    if not files:
        return _section("diff", "Diff", '<p class="empty">No diff in this run (diff.patch missing or empty).</p>')
    controls = ('<div class="filters"><button id="diff-expand" type="button">expand all</button>'
                '<button id="diff-collapse" type="button">collapse all</button></div>')
    blocks = []
    for f in files:
        lines = "".join(_diff_line(ln, f["path"]) for ln in f["lines"])
        blocks.append(f'<details open><summary>{esc(f["path"])} <span class="plus">+{f["added"]}</span> '
                      f'<span class="minus">-{f["removed"]}</span></summary><div class="diff">{lines}</div></details>')
    note = (f'<p class="meta">Diff truncated to {m["max_diff_lines"]:,} lines.</p>' if m.get("diff_truncated") else "")
    return _section("diff", "Diff", controls + note + "".join(blocks))


def render_skipped(m: Mapping[str, Any]) -> str:
    not_applied = [s for s in m["sites"] if s.get("status") in ("skipped", "rolled_back", "failed")]
    if not not_applied:
        return _section("skipped", "Skipped sites", '<p class="empty">Every site was applied.</p>')
    by_reason: dict[str, list[Mapping[str, Any]]] = {}
    for s in not_applied:
        by_reason.setdefault(str(s.get("skip_reason") or "(no reason recorded)"), []).append(s)
    blocks = []
    for reason, group in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        statuses = Counter(str(s.get("status")) for s in group)
        badges = " ".join(f"{badge(st)} {n}" for st, n in statuses.most_common())
        rows = [[f"<code>{esc(s.get('path'))}:{esc(s.get('line'))}</code>", badge(s.get("risk")),
                 badge(s.get("status")), f"<pre>{esc(s.get('snippet'))}</pre>"] for s in group]
        blocks.append(f"<details><summary>{len(group)} site(s): {esc(reason)}</summary><div class=\"body\">"
                      f"<p>{badges}</p>{table(['location', 'risk', 'status', 'snippet'], rows)}</div></details>")
    intro = f'<p class="meta">{len(not_applied)} site(s) not applied, grouped into {len(by_reason)} reason(s).</p>'
    return _section("skipped", "Skipped sites", intro + "".join(blocks))


def render_capabilities(m: Mapping[str, Any]) -> str:
    rows = []
    for c in m["capabilities"]:
        models = ", ".join(f"{mo.get('model')} ({mo.get('calls')})" for mo in _maps(c.get("models")))
        rows.append([esc(c.get("capability")), badge(c.get("mode")), _num(c.get("calls")), _num(c.get("items")),
                     _num(c.get("total_ms")), _num(c.get("live_calls")), _num(c.get("offline_calls")),
                     _num(c.get("fallbacks")), f"<code>{esc(models)}</code>"])
    body = table(["capability", "mode", "calls", "items", "ms", "live", "offline", "fallbacks", "models"], rows,
                 num_cols=range(2, 8))
    pu = m.get("planner_usage") or {}
    if pu:
        prow = [[esc(mo.get("model")), esc(mo.get("mode")), _num(mo.get("calls")), _num(mo.get("input_tokens")),
                 _num(mo.get("output_tokens"))] for mo in _maps(pu.get("models"))]
        body += "<h3>Planner</h3>" + table(["model", "mode", "calls", "input tokens", "output tokens"], prow,
                                           num_cols=range(2, 5))
    return _section("sie", "SIE capability usage", body)


def render_extras(m: Mapping[str, Any]) -> str:
    timings = _map(m["summary"].get("timings"))
    parts = []
    if timings:
        rows = [[esc(k), _num(v)] for k, v in timings.items()]
        parts.append("<h3>Stage timings (s)</h3>" + table(["stage", "seconds"], rows, num_cols=(1,)))
    blocks = m.get("guard_blocks") or []
    if blocks:
        rows = [[esc(b.get("kind")), f"<code>{esc(b.get('subject'))}</code>",
                 esc("; ".join(_strs(b.get("reasons"))))] for b in blocks]
        parts.append("<h3>Guard blocks</h3>" + table(["kind", "subject", "reasons"], rows))
    lims = m.get("limitations") or []
    if lims:
        parts.append("<h3>Limitations</h3><ul class=\"plain\">" + "".join(f"<li>{esc(x)}</li>" for x in lims) + "</ul>")
    return _section("notes", "Run notes", "".join(parts)) if parts else ""


_NAV = [("overview", "Overview"), ("eval", "Recall"), ("risk", "Risk"), ("batches", "Batches"), ("diff", "Diff"),
        ("skipped", "Skipped"), ("sie", "SIE"), ("notes", "Notes")]


def render_page(m: Mapping[str, Any]) -> str:
    """The complete standalone HTML document for a normalized run model."""
    sections = [render_cards(m), render_eval(m), render_risk(m), render_batches(m), render_diff(m),
                render_skipped(m), render_capabilities(m), render_extras(m)]
    nav = "".join(f'<a href="#{sid}">{esc(label)}</a>' for sid, label in _NAV
                  if sid != "notes" or sections[-1])
    title = m.get("title") or m["spec"].get("title") or "Ariadne migration report"
    csp = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:"
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc(title)}</title><style>{CSS}</style></head><body>"
        f"{render_header(m)}<nav>{nav}</nav><main>{''.join(sections)}</main>"
        f"<script>{JS}</script></body></html>\n"
    )
