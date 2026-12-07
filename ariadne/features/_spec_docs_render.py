"""Block model and Markdown/HTML renderers for ``spec-docs`` (private helper).

A guide is a list of blocks, each a tuple whose first item names its kind:

* ``("h", level, text)``                 heading
* ``("p", text)``                        paragraph
* ``("ul", [text, ...])``                bullet list
* ``("table", [header, ...], [[cell, ...], ...])``
* ``("code", language, text)``           fenced code / ``<pre>``

Inline text supports one markup: a span wrapped in backticks is code. Both renderers
escape everything else, so spec and repo text can never inject Markdown or HTML.
"""
from __future__ import annotations

import html
import re
from typing import Any

from ariadne.features._shared import fence as _fence

Block = tuple[Any, ...]
_TICKED = re.compile(r"`([^`\n]*)`")

_CSS = """
body{font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:980px;margin:2rem auto;
padding:0 1.25rem;color:#1d1f23;background:#fff}
h1,h2,h3{line-height:1.25}h1{border-bottom:2px solid #d8dbe0;padding-bottom:.4rem}
h2{margin-top:2.2rem;border-bottom:1px solid #e4e6ea;padding-bottom:.25rem}
code,pre{font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
code{background:#f1f3f5;padding:.05rem .3rem;border-radius:3px}
pre{background:#f6f8fa;border:1px solid #e4e6ea;border-radius:6px;padding:.75rem;overflow-x:auto}
pre code{background:none;padding:0}
table{border-collapse:collapse;width:100%;margin:.75rem 0}
th,td{border:1px solid #d8dbe0;padding:.35rem .55rem;text-align:left;vertical-align:top}
th{background:#f1f3f5}tr:nth-child(even) td{background:#fafbfc}
.add{color:#116329}.del{color:#a40e26}.hunk{color:#6e7781}
@media (prefers-color-scheme:dark){body{background:#111316;color:#e4e6ea}
code,th{background:#22262b}pre{background:#181b1f;border-color:#2c3036}th,td{border-color:#2c3036}
tr:nth-child(even) td{background:#15181b}.add{color:#56d364}.del{color:#f85149}}
"""


def _md_inline(text: str, *, cell: bool = False) -> str:
    """Escape Markdown syntax outside backtick spans; in a table ``cell`` also pipes inside them."""
    parts = _TICKED.split(" ".join(str(text).split()) if cell else str(text))
    out = []
    for i, part in enumerate(parts):
        if i % 2:
            out.append("`" + (part.replace("|", "\\|") if cell else part) + "`")
        else:
            out.append(re.sub(r"([\\*_\[\]<|])", r"\\\1", part))
    joined = "".join(out)
    return "\\" + joined if joined[:1] in ("#", ">") else joined


def render_markdown(blocks: list[Block]) -> str:
    out: list[str] = []
    for b in blocks:
        kind = b[0]
        if kind == "h":
            out += ["#" * b[1] + " " + _md_inline(b[2]), ""]
        elif kind == "p":
            out += [_md_inline(b[1]), ""]
        elif kind == "ul":
            out += [f"- {_md_inline(item)}" for item in b[1]] + [""]
        elif kind == "table":
            out += ["| " + " | ".join(_md_inline(h, cell=True) for h in b[1]) + " |",
                    "|" + "---|" * len(b[1])]
            out += ["| " + " | ".join(_md_inline(c, cell=True) for c in row) + " |" for row in b[2]] + [""]
        elif kind == "code":
            fence = _fence(b[2])
            out += [f"{fence}{b[1]}", b[2], fence, ""]
    return "\n".join(out).rstrip() + "\n"


def _html_inline(text: str) -> str:
    parts = _TICKED.split(str(text))
    return "".join(f"<code>{html.escape(p)}</code>" if i % 2 else html.escape(p) for i, p in enumerate(parts))


def _html_code(lang: str, text: str) -> str:
    if lang != "diff":
        return html.escape(text)
    rows = []
    for line in text.split("\n"):
        cls = {"+": "add", "-": "del", "@": "hunk"}.get(line[:1])
        rows.append(f'<span class="{cls}">{html.escape(line)}</span>' if cls else html.escape(line))
    return "\n".join(rows)


def render_html(blocks: list[Block], title: str) -> str:
    body: list[str] = []
    for b in blocks:
        kind = b[0]
        if kind == "h":
            body.append(f"<h{b[1]}>{_html_inline(b[2])}</h{b[1]}>")
        elif kind == "p":
            body.append(f"<p>{_html_inline(b[1])}</p>")
        elif kind == "ul":
            body.append("<ul>" + "".join(f"<li>{_html_inline(i)}</li>" for i in b[1]) + "</ul>")
        elif kind == "table":
            head = "".join(f"<th>{_html_inline(h)}</th>" for h in b[1])
            rows = "".join("<tr>" + "".join(f"<td>{_html_inline(c)}</td>" for c in row) + "</tr>" for row in b[2])
            body.append(f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>")
        elif kind == "code":
            body.append(f'<pre><code class="language-{html.escape(b[1] or "text")}">{_html_code(b[1], b[2])}'
                        "</code></pre>")
    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{html.escape(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n"
            + "\n".join(body) + "\n</body>\n</html>\n")
