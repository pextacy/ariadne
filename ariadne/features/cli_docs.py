"""CLI reference generator: every ariadne command, documented straight from argparse.

Usage::

    ariadne cli-docs                                  # markdown on stdout
    ariadne cli-docs --out docs-out/CLI.md            # write it, print a JSON summary
    ariadne cli-docs --format html --out cli.html     # standalone offline HTML page
    ariadne cli-docs --only timeline --only explain   # just these top-level commands

The parser is built at runtime (``ariadne.cli.build_parser``), so the reference always matches
the code. Commands are grouped into **core** commands (defined in ``ariadne/cli.py``) and
**feature** commands, listed under the plug-in that registers them with the plug-in's summary
from ``ariadne.features.catalog()``. Each command gets its usage line, description and an
arguments table (flags / positional, required, default, choices, help with ``%(default)s``
expanded); nested subcommands (``config show``) are documented under their parent. A table of
contents links every command; plug-ins without commands (spec packs) and plug-ins that failed
to load are listed at the end. Text from the parser passes through ``guard.policy.redact``.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "cli-docs",
    "summary": "markdown/HTML CLI reference of every command from argparse (usage, arguments table with "
               "defaults/choices), core vs feature groups, table of contents",
    "commands": ["cli-docs"],
}

FORMATS = ("md", "html")


def _anchor(cmd: Any) -> str:
    return "cmd-" + re.sub(r"[^a-z0-9]+", "-", cmd.name.lower()).strip("-")


def _default(opt: Any) -> str:
    """The default as shown in the table ('' when there is nothing worth showing)."""
    v = opt.default
    if v is None or (v is False and not opt.takes_value) or v == []:
        return ""
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, default=str)
    return str(v)


def _arg_row(opt: Any) -> dict[str, str]:
    from ariadne.guard.policy import redact

    return {"argument": opt.display, "required": "yes" if opt.required else "",
            "default": redact(_default(opt)), "choices": ", ".join(opt.choices),
            "help": redact(opt.help)}


def _command_doc(cmd: Any) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    desc = redact(cmd.description)
    return {"name": cmd.name, "anchor": _anchor(cmd), "help": redact(cmd.help),
            "description": "" if desc.strip() == cmd.help.strip() else desc,
            "usage": redact(cmd.usage),
            "arguments": [_arg_row(o) for o in cmd.options if not o.is_help],
            "subcommands": [_command_doc(c) for c in cmd.children]}


def build_reference(root: Any, catalog: dict[str, Any], only: list[str] | None = None) -> dict[str, Any]:
    """Grouped command docs: ``core`` commands, ``features`` with their commands, extras."""
    by_name = {c.path[-1]: c for c in root.children}
    if only:
        unknown = sorted(set(only) - set(by_name))
        if unknown:
            raise ValueError(f"unknown command(s) {', '.join(unknown)}; see `ariadne --help`")
    wanted = set(only or by_name)
    owned: set[str] = set()
    features = []
    for f in catalog.get("features", []):
        cmds = [c for c in f.get("commands") or [] if c in by_name]
        owned.update(cmds)
        docs = [_command_doc(by_name[c]) for c in cmds if c in wanted]
        if docs:
            features.append({"name": f.get("name"), "module": f.get("module"), "summary": f.get("summary", ""),
                             "commands": docs})
    core = [_command_doc(c) for name, c in by_name.items() if name not in owned and name in wanted]
    no_cmds = [{"name": f.get("name"), "summary": f.get("summary", "")} for f in catalog.get("features", [])
               if not f.get("commands")] if not only else []
    n = sum(len(_flatten(d)) for d in core) + sum(len(_flatten(d)) for f in features for d in f["commands"])
    return {"prog": root.usage.split()[0] if root.usage else "ariadne", "description": root.description,
            "usage": root.usage, "n_commands": n, "core": core, "features": features,
            "no_command_features": no_cmds, "errors": dict(catalog.get("errors") or {}) if not only else {}}


def _flatten(doc: dict[str, Any]) -> list[dict[str, Any]]:
    out = [doc]
    for s in doc["subcommands"]:
        out.extend(_flatten(s))
    return out


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|") or " "


def _md_command(doc: dict[str, Any], level: int) -> list[str]:
    out = [f'<a id="{doc["anchor"]}"></a>', "", f"{'#' * min(level, 6)} `ariadne {doc['name']}`", ""]
    if doc["help"]:
        out += [doc["help"], ""]
    if doc["description"]:
        if "\n" in doc["description"]:
            out += ["<details><summary>Description</summary>", "", "```text", doc["description"], "```", "",
                    "</details>", ""]
        else:
            out += [doc["description"], ""]
    out += ["```text", f"usage: {doc['usage']}", "```", ""]
    if doc["arguments"]:
        out += ["| Argument | Required | Default | Choices | Description |", "|---|---|---|---|---|"]
        for a in doc["arguments"]:
            code = f"`{a['argument']}`"
            out.append(f"| {code} | {a['required']} | {_cell(a['default'] and '`' + a['default'] + '`')} "
                       f"| {_cell(a['choices'])} | {_cell(a['help'])} |")
        out.append("")
    for sub in doc["subcommands"]:
        out += _md_command(sub, level + 1)
    return out


def _md_toc_entry(doc: dict[str, Any], indent: str) -> list[str]:
    line = f"{indent}- [`{doc['name']}`](#{doc['anchor']})" + (f": {doc['help']}" if doc["help"] else "")
    return [line] + [ln for s in doc["subcommands"] for ln in _md_toc_entry(s, indent + "  ")]


def render_markdown(ref: dict[str, Any]) -> str:
    """The reference as GitHub-flavoured markdown."""
    out = [f"# {ref['prog']} CLI reference", "",
           f"{ref['description']} Generated from the argparse parser by `ariadne cli-docs`: "
           f"{ref['n_commands']} command(s).", "", "```text", f"usage: {ref['usage']}", "```", "",
           "## Contents", ""]
    if ref["core"]:
        out.append("- [Core commands](#core-commands)")
        for d in ref["core"]:
            out += _md_toc_entry(d, "  ")
    if ref["features"]:
        out.append("- [Feature commands](#feature-commands)")
        for f in ref["features"]:
            for d in f["commands"]:
                out += _md_toc_entry(d, "  ")
    out.append("")
    if ref["core"]:
        out += ['<a id="core-commands"></a>', "", "## Core commands", ""]
        for d in ref["core"]:
            out += _md_command(d, 3)
    if ref["features"]:
        out += ['<a id="feature-commands"></a>', "", "## Feature commands", ""]
        for f in ref["features"]:
            out += [f"### Feature `{f['name']}`", "", f"{f['summary']} (module `ariadne/features/{f['module']}.py`)", ""]
            for d in f["commands"]:
                out += _md_command(d, 4)
    if ref["no_command_features"]:
        out += ["## Plug-ins without commands", ""]
        out += [f"- `{f['name']}`: {f['summary']}" for f in ref["no_command_features"]] + [""]
    if ref["errors"]:
        out += ["## Plug-ins that failed to load", ""]
        out += [f"- `{m}`: {_cell(e)}" for m, e in sorted(ref["errors"].items())] + [""]
    return "\n".join(out).rstrip() + "\n"


_CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1d2430}
code,pre{font:13px ui-monospace,Menlo,monospace}pre{background:#f4f6f8;padding:.6rem .8rem;overflow-x:auto;border-radius:6px}
table{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}th,td{border:1px solid #d8dee4;padding:.3rem .5rem;
text-align:left;vertical-align:top}th{background:#f4f6f8}section.cmd{border-top:1px solid #e5e9ee;padding-top:.5rem}
nav ul{columns:2}a{color:#0b5cad}h3 code,h4 code,h5 code{font-size:1em}.summary{color:#4a5563}"""


def _e(text: str) -> str:
    return html.escape(text, quote=True)


def _html_command(doc: dict[str, Any], level: int) -> list[str]:
    h = min(level, 6)
    out = [f'<section class="cmd" id="{doc["anchor"]}">', f"<h{h}><code>ariadne {_e(doc['name'])}</code></h{h}>"]
    if doc["help"]:
        out.append(f"<p>{_e(doc['help'])}</p>")
    if doc["description"]:
        if "\n" in doc["description"]:
            out.append(f"<details><summary>Description</summary><pre>{_e(doc['description'])}</pre></details>")
        else:
            out.append(f"<p>{_e(doc['description'])}</p>")
    out.append(f"<pre>usage: {_e(doc['usage'])}</pre>")
    if doc["arguments"]:
        out.append("<table><tr><th>Argument</th><th>Required</th><th>Default</th><th>Choices</th>"
                   "<th>Description</th></tr>")
        for a in doc["arguments"]:
            default = f"<code>{_e(a['default'])}</code>" if a["default"] else ""
            out.append(f"<tr><td><code>{_e(a['argument'])}</code></td><td>{_e(a['required'])}</td><td>{default}</td>"
                       f"<td>{_e(a['choices'])}</td><td>{_e(a['help'])}</td></tr>")
        out.append("</table>")
    for sub in doc["subcommands"]:
        out += _html_command(sub, level + 1)
    out.append("</section>")
    return out


def _html_toc(docs: list[dict[str, Any]]) -> str:
    items = []
    for d in docs:
        sub = _html_toc(d["subcommands"]) if d["subcommands"] else ""
        items.append(f'<li><a href="#{d["anchor"]}"><code>{_e(d["name"])}</code></a>{sub}</li>')
    return "<ul>" + "".join(items) + "</ul>"


def render_html(ref: dict[str, Any]) -> str:
    """The reference as one standalone offline HTML page."""
    title = f"{ref['prog']} CLI reference"
    body = [f"<h1>{_e(title)}</h1>",
            f"<p>{_e(ref['description'])} Generated from the argparse parser by <code>ariadne cli-docs</code>: "
            f"{ref['n_commands']} command(s).</p>", f"<pre>usage: {_e(ref['usage'])}</pre>", "<nav><h2>Contents</h2>"]
    if ref["core"]:
        body.append(f'<h3><a href="#core-commands">Core commands</a></h3>{_html_toc(ref["core"])}')
    if ref["features"]:
        body.append(f'<h3><a href="#feature-commands">Feature commands</a></h3>'
                    f'{_html_toc([d for f in ref["features"] for d in f["commands"]])}')
    body.append("</nav>")
    if ref["core"]:
        body.append('<h2 id="core-commands">Core commands</h2>')
        for d in ref["core"]:
            body += _html_command(d, 3)
    if ref["features"]:
        body.append('<h2 id="feature-commands">Feature commands</h2>')
        for f in ref["features"]:
            body.append(f"<h3>Feature <code>{_e(str(f['name']))}</code></h3>"
                        f"<p class=\"summary\">{_e(f['summary'])} (module <code>ariadne/features/"
                        f"{_e(str(f['module']))}.py</code>)</p>")
            for d in f["commands"]:
                body += _html_command(d, 4)
    if ref["no_command_features"]:
        body.append("<h2>Plug-ins without commands</h2><ul>" + "".join(
            f"<li><code>{_e(str(f['name']))}</code>: {_e(f['summary'])}</li>" for f in ref["no_command_features"])
            + "</ul>")
    if ref["errors"]:
        body.append("<h2>Plug-ins that failed to load</h2><ul>" + "".join(
            f"<li><code>{_e(m)}</code>: {_e(e)}</li>" for m, e in sorted(ref["errors"].items())) + "</ul>")
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{_e(title)}</title>'
            f"<style>{_CSS}</style></head><body>\n" + "\n".join(body) + "\n</body></html>\n")


def generate(fmt: str = "md", only: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    """(document text, reference model) for the live ariadne CLI."""
    from ariadne.features import catalog
    from ariadne.features._shell_completion_model import ariadne_model

    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
    ref = build_reference(ariadne_model(), catalog(), only)
    return (render_markdown(ref) if fmt == "md" else render_html(ref)), ref


def cmd_cli_docs(args: argparse.Namespace) -> int:
    text, ref = generate(args.format, args.only)
    if args.out is None:
        print(text, end="")
        return 0
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(json.dumps({"out": str(out.resolve()), "format": args.format, "n_commands": ref["n_commands"],
                      "n_core": len(ref["core"]), "n_features": len(ref["features"]),
                      "bytes": len(text.encode())}, indent=2))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("cli-docs", help="generate a markdown or HTML reference of every ariadne command",
                       description="CLI reference from the live argparse parser, grouped by core vs feature.")
    p.add_argument("--format", choices=FORMATS, default="md", help="output format (default: %(default)s)")
    p.add_argument("--out", type=Path, default=None, help="write the document here and print a JSON summary")
    p.add_argument("--only", action="append", metavar="COMMAND",
                   help="document only this top-level command (repeatable)")
    p.set_defaults(func=cmd_cli_docs)
