"""Unix man pages (roff, section 1) for ariadne and every subcommand, from the live argparse tree.

Usage::

    ariadne man                          # ariadne(1), the overview page, on stdout
    ariadne man doctor                   # ariadne-doctor(1) on stdout (also: ariadne man ariadne-doctor)
    ariadne man doctor | man -l -        # read it with man(1)
    ariadne man --out man/man1           # write ariadne.1 + one ariadne-<cmd>.1 per command, JSON summary
    ariadne man --list                   # names of every page that would be written
    ariadne man --date 2026-12-07        # fixed date in the .TH header (also SOURCE_DATE_EPOCH)

Pages are built from the same command model as ``cli-docs`` and ``completion``
(:mod:`ariadne.features._shell_completion_model`), so they always match the code:

* ``ariadne.1``: NAME, SYNOPSIS, DESCRIPTION, COMMANDS (core commands, then feature commands, each
  with its one-line help), FILES and SEE ALSO;
* ``ariadne-<cmd>.1``: NAME (with the command's help line), SYNOPSIS (argparse usage), DESCRIPTION,
  ARGUMENTS and OPTIONS (flag, metavar, help, default, choices, required), SUBCOMMANDS for nested
  parsers (``config show`` ...), DETAILS (the feature module's docstring, for plug-in commands),
  FEATURE (plug-in name and summary) and SEE ALSO (ariadne(1) and the plug-in's other commands).

All text is escaped for roff: backslashes become ``\\e``, hyphens ``\\-``, a line starting with ``.`` or
``'`` is protected with ``\\&``, and non-ASCII characters become ``\\[uXXXX]`` (or a named glyph such
as ``\\(em``), so the output is plain ASCII and safe for ``man``/``mandoc``/``groff``. Docstring
markup is lightly converted: ````code```` becomes bold, indented blocks become no-fill examples and
``*``/``-`` items become bullets. Text passes through ``guard.policy.redact``.

The date in the header is ``--date``, else ``SOURCE_DATE_EPOCH``, else the modification date of
ariadne/cli.py, so repeated runs give identical pages. ``--out`` is the only write.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "man",
    "summary": "roff man pages from the live argparse tree: ariadne(1) overview + one ariadne-<cmd>(1) per "
               "command; print one or write all to a directory",
    "commands": ["man"],
}

DEFAULTS: dict[str, Any] = {"section": "1", "manual": "Ariadne Manual"}

_GLYPHS = {"\u2014": "\\(em", "\u2013": "\\(en", "\u2018": "\\(oq", "\u2019": "\\(cq", "\u201c": "\\(lq",
           "\u201d": "\\(rq", "\u2192": "\\(->", "\u2190": "\\(<-", "\u00d7": "\\(mu", "\u2026": "...",
           "\u00a0": "\\ ", "\u2022": "\\(bu", "\u2265": "\\(>=", "\u2264": "\\(<="}
_CODE_RE = re.compile(r"``(.+?)``")
_BULLET_RE = re.compile(r"^\s*[*-]\s+")


def roff_escape(text: str) -> str:
    """``text`` made safe as roff body text (any number of lines)."""
    text = str(text).replace("\\", "\\e").replace("-", "\\-")
    out = []
    for ch in text:
        if ord(ch) < 128:
            out.append(ch if ch == "\n" or ch == "\t" or ord(ch) >= 32 else "")
        else:
            out.append(_GLYPHS.get(ch) or f"\\[u{ord(ch):04X}]")
    lines = "".join(out).split("\n")
    return "\n".join("\\&" + ln if ln.startswith((".", "'")) else ln for ln in lines)


def _line(text: str) -> str:
    """One filled line of escaped text (newlines folded into spaces)."""
    return roff_escape(" ".join(str(text).split()))


def _quote_arg(text: str) -> str:
    """An escaped macro argument in double quotes (``"`` doubled as roff wants)."""
    return '"' + _line(text).replace('"', '""') + '"'


def _inline_code(escaped: str) -> str:
    return _CODE_RE.sub(lambda m: f"\\fB{m.group(1)}\\fR", escaped)


def prose(text: str) -> list[str]:
    """Docstring-ish text to roff lines: paragraphs, bullets and indented no-fill examples."""
    from ariadne.guard.policy import redact

    lines = redact(text).replace("\t", "    ").split("\n")
    out: list[str] = []
    para: list[str] = []
    block: list[str] = []
    bullet: list[str] | None = None

    def flush_para() -> None:
        nonlocal bullet
        if bullet is not None:
            out.extend([".IP \\(bu 2", _inline_code(_line(" ".join(bullet)))])
            bullet = None
        if para:
            if out and not out[-1].startswith((".PP", ".SH", ".SS")):
                out.append(".PP")
            out.append(_inline_code(_line(" ".join(para))))
            para.clear()

    def flush_block() -> None:
        if block:
            while block and not block[-1].strip():
                block.pop()
            indent = min(len(b) - len(b.lstrip()) for b in block if b.strip())
            out.extend([".PP", ".RS 4", ".nf"] + [roff_escape(b[indent:]) for b in block] + [".fi", ".RE"])
            block.clear()

    for raw in lines:
        stripped = raw.strip()
        indented = raw.startswith("  ") and stripped and not _BULLET_RE.match(raw)
        if block and (indented or not stripped):
            block.append(raw)
            continue
        flush_block()
        if not stripped:
            flush_para()
            continue
        if bullet is not None and indented:
            bullet.append(stripped)
            continue
        if indented and not para:
            flush_para()
            block.append(raw)
            continue
        if _BULLET_RE.match(raw):
            flush_para()
            bullet = [_BULLET_RE.sub("", raw, count=1)]
            continue
        if bullet is not None:
            flush_para()
        para.append(stripped[:-1] if stripped.endswith("::") else stripped)
    flush_block()
    flush_para()
    return out


def page_name(cmd_name: str | None) -> str:
    """``ariadne`` for the overview, ``ariadne-<cmd>`` for a command (spaces become dashes)."""
    return "ariadne" if not cmd_name else "ariadne-" + "-".join(cmd_name.split())


def header_date(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    epoch = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if epoch.isdigit():
        try:
            return time.strftime("%Y-%m-%d", time.gmtime(int(epoch)))
        except (OverflowError, OSError, ValueError):
            pass  # out of range for this platform: fall back to the mtime
    from ariadne import cli

    try:
        return time.strftime("%Y-%m-%d", time.gmtime(Path(cli.__file__).stat().st_mtime))
    except OSError:
        return ""


def ariadne_version() -> str:
    import importlib.metadata

    try:
        return importlib.metadata.version("ariadne")
    except importlib.metadata.PackageNotFoundError:
        return "dev"


def _th(name: str, ctx: dict[str, Any]) -> list[str]:
    date = re.sub(r"[^0-9A-Za-z ,]", lambda m: "-" if m.group(0) == "-" else "", ctx["date"])
    return [f'.TH {_quote_arg(name.upper())} {ctx["section"]} "{date}" '
            f'{_quote_arg("ariadne " + ctx["version"])} {_quote_arg(ctx["manual"])}',
            ".\\\" Generated by `ariadne man` from the argparse parser; do not edit."]


def _option_lines(opt: Any) -> list[str]:
    from ariadne.guard.policy import redact

    if opt.positional:
        head = f"\\fI{_line(opt.metavar)}\\fR"
    elif opt.takes_value:
        head = ", ".join(f"\\fB{_line(f)}\\fR \\fI{_line(opt.metavar)}\\fR" for f in opt.flags)
    else:
        head = ", ".join(f"\\fB{_line(f)}\\fR" for f in opt.flags)
    body = redact(opt.help) or ""
    extra = []
    if opt.choices:
        extra.append("choices: " + ", ".join(opt.choices))
    default = opt.default
    if default is not None and default is not False and default not in ([], "") and opt.takes_value \
            and "default" not in body.lower():
        extra.append("default: " + (json.dumps(default, default=str) if isinstance(default, (list, dict, tuple))
                                    else str(default)))
    if opt.required and not opt.positional:
        extra.append("required")
    if opt.repeatable and "repeatable" not in body.lower():
        extra.append("repeatable")
    text = body + (f" ({'; '.join(extra)})" if extra else "")
    return [".TP", head, _line(redact(text)) if text.strip() else "\\&"]


def _options_sections(cmd: Any, level: str = ".SH") -> list[str]:
    out: list[str] = []
    pos = [o for o in cmd.positionals if not o.is_help]
    flags = [o for o in cmd.flags if not o.is_help]
    if pos:
        out.append(f"{level} ARGUMENTS" if level == ".SH" else ".PP\nArguments:")
        for o in pos:
            out += _option_lines(o)
    if flags:
        out.append(f"{level} OPTIONS" if level == ".SH" else ".PP\nOptions:")
        for o in flags:
            out += _option_lines(o)
    return out


def _synopsis(cmd: Any) -> list[str]:
    from ariadne.guard.policy import redact

    usage = redact(cmd.usage)
    prefix = "ariadne " + cmd.name
    rest = usage[len(prefix):].strip() if usage.startswith(prefix) else usage
    return [".SH SYNOPSIS", f".B {roff_escape(prefix)}", _line(rest)] if rest else \
        [".SH SYNOPSIS", f".B {roff_escape(prefix)}"]


def command_page(cmd: Any, ctx: dict[str, Any]) -> str:
    """The man page of one top-level command (``cmd`` is a model Command)."""
    from ariadne.guard.policy import redact

    name = page_name(cmd.name)
    feat = ctx["owner"].get(cmd.path[-1])
    out = _th(name, ctx)
    out += [".SH NAME", f"{roff_escape(name)} \\- {_line(redact(cmd.help) or 'ariadne ' + cmd.name)}"]
    out += _synopsis(cmd)
    out.append(".SH DESCRIPTION")
    desc = cmd.description.strip()
    body = prose(desc) if desc and desc != cmd.help.strip() else []
    out += body if body else [_line(redact(cmd.help) or f"The {cmd.name} command.")]
    out += _options_sections(cmd)
    if cmd.children:
        out.append(".SH SUBCOMMANDS")
        for child in [c for top in cmd.children for c in top.walk()]:
            out += [f".SS {_quote_arg('ariadne ' + child.name)}", _line(redact(child.help) or "")]
            out += [".PP", f"\\fBusage:\\fR {_line(redact(child.usage))}"]
            out += _options_sections(child, ".SS")
    if feat:
        doc = (feat["doc"] or "").strip()
        if doc:
            out += [".SH DETAILS"] + prose(doc)
        out += [".SH FEATURE", f"Provided by the plug-in \\fB{_line(feat['name'])}\\fR "
                f"(ariadne/features/{_line(feat['module'])}.py): {_line(redact(feat['summary']))}"]
    else:
        out += [".SH FEATURE", "A core command, defined in ariadne/cli.py."]
    see = [f"\\fBariadne\\fR({ctx['section']})"]
    if feat:
        see += [f"\\fB{roff_escape(page_name(c))}\\fR({ctx['section']})" for c in feat["commands"]
                if c != cmd.path[-1] and c in ctx["names"]]
    out += [".SH SEE ALSO", ",\n".join(see)]
    return "\n".join(out) + "\n"


def overview_page(root: Any, ctx: dict[str, Any]) -> str:
    """ariadne(1): what the tool is and every command with its one-line help."""
    from ariadne.guard.policy import redact

    out = _th("ariadne", ctx)
    out += [".SH NAME", f"ariadne \\- {_line(redact(root.description) or 'code migration agent')}",
            ".SH SYNOPSIS", ".B ariadne", "\\fICOMMAND\\fR [\\fIOPTIONS\\fR]", ".br",
            ".B ariadne", "\\fICOMMAND\\fR \\fB\\-\\-help\\fR",
            ".SH DESCRIPTION",
            _line("Ariadne maps a repository, finds every call site affected by a migration spec, plans "
                  "small risk-labelled batches of edits, applies them with test-gated rollback, guards every "
                  "command and writes a report. Every subcommand prints JSON on stdout unless told otherwise."),
            ".PP", _line("Exit status: 0 ok, 1 a check or gate failed, 2 bad input or a failed stage."),
            ".SH COMMANDS"]
    core = [c for c in root.children if c.path[-1] not in ctx["owner"]]
    feats = [c for c in root.children if c.path[-1] in ctx["owner"]]
    for title, group in (("Core commands", core), ("Feature commands", feats)):
        if not group:
            continue
        out.append(f".SS {_quote_arg(title)}")
        for c in group:
            out += [".TP", f"\\fB{roff_escape(c.name)}\\fR", _line(redact(c.help) or "") or "\\&"]
    out += [".SH FILES", ".TP", "\\fIconfig/ariadne.json\\fR",
            _line("non-secret settings (SIE, planner, act, guard, report, features.<name>)"),
            ".TP", "\\fIruns/\\fR", _line("run directories: plan.json, sites.json, events.jsonl, report, diff"),
            ".TP", "\\fIspecs/*.json\\fR", _line("migration specs"),
            ".SH SEE ALSO",
            ",\n".join(f"\\fB{roff_escape(page_name(c.name))}\\fR({ctx['section']})" for c in root.children)]
    return "\n".join(out) + "\n"


def build_context(root: Any, section: str, date: str, manual: str) -> dict[str, Any]:
    from ariadne.features import discover

    mods, _ = discover()
    owner: dict[str, dict[str, Any]] = {}
    for mod_name, mod in mods.items():
        cmds = list(mod.FEATURE.get("commands") or [])
        for c in cmds:
            owner[c] = {"name": str(mod.FEATURE.get("name")), "module": mod_name, "summary":
                        str(mod.FEATURE.get("summary") or ""), "doc": mod.__doc__ or "", "commands": cmds}
    return {"section": section, "date": date, "manual": manual, "version": ariadne_version(), "owner": owner,
            "names": {c.path[-1] for c in root.children}}


def find_command(root: Any, name: str) -> Any:
    import difflib

    key = name.strip()
    if key.startswith("ariadne-"):
        key = key[len("ariadne-"):]
    key = key.removesuffix(".1")
    for c in root.children:
        if c.path[-1] == key:
            return c
    close = difflib.get_close_matches(key, [c.path[-1] for c in root.children], n=3)
    hint = f"; did you mean {', '.join(close)}?" if close else "; see `ariadne --help`"
    raise ValueError(f"unknown command {name!r}{hint}")


def render_all(root: Any, ctx: dict[str, Any]) -> dict[str, str]:
    """``{file name: page}`` for the overview and every top-level command."""
    sec = ctx["section"]
    pages = {f"ariadne.{sec}": overview_page(root, ctx)}
    for c in root.children:
        pages[f"{page_name(c.name)}.{sec}"] = command_page(c, ctx)
    return pages


def cmd_man(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._shell_completion_model import ariadne_model

    fc = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    section = str(args.section or fc["section"])
    if not re.fullmatch(r"[1-9][a-z]*", section):
        raise ValueError(f"--section must look like 1 or 1p, got {section!r}")
    root = ariadne_model()
    ctx = build_context(root, section, header_date(args.date), str(fc["manual"]))
    single = args.command and args.command not in ("ariadne", f"ariadne.{section}")
    if args.list:
        names = [f"ariadne.{section}"] + [f"{page_name(c.name)}.{section}" for c in root.children]
        print(json.dumps({"n_pages": len(names), "pages": names}, indent=2))
        return 0
    if args.out is None:
        page = command_page(find_command(root, args.command), ctx) if single else overview_page(root, ctx)
        print(page, end="")
        return 0
    out = args.out.expanduser()
    if out.exists() and not out.is_dir():
        raise ValueError(f"--out must be a directory, not the file {out}")
    if single:
        cmd = find_command(root, args.command)
        pages = {f"{page_name(cmd.name)}.{section}": command_page(cmd, ctx)}
    else:
        pages = render_all(root, ctx)
    links = [fname for fname in pages if (out / fname).is_symlink()]
    if links:
        raise ValueError(f"refusing to write through symlink(s) in {out}: {', '.join(links)}")
    out.mkdir(parents=True, exist_ok=True)
    for fname, text in pages.items():
        (out / fname).write_text(text, encoding="ascii")
    print(json.dumps({"out": str(out.resolve()), "n_pages": len(pages), "section": section, "date": ctx["date"],
                      "bytes": sum(len(t) for t in pages.values()), "pages": sorted(pages)}, indent=2))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("man", help="roff man pages: ariadne(1) and ariadne-<cmd>(1) from the argparse tree",
                       description="Generate man pages for ariadne and every subcommand from the live parser.")
    p.add_argument("command", nargs="?", default=None,
                   help="command whose page to print (default: the ariadne(1) overview); with --out, write only it")
    p.add_argument("--out", type=Path, default=None, metavar="DIR",
                   help="write the pages (all of them unless COMMAND is given) into DIR and print a JSON summary")
    p.add_argument("--list", action="store_true", help="list the page file names and exit")
    p.add_argument("--section", default=None, help="man section (default: 1)")
    p.add_argument("--date", default=None, help="date in the page header (default: SOURCE_DATE_EPOCH or the "
                                                "mtime of ariadne/cli.py)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_man)
