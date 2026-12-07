"""Examples: a searchable catalog of the usage examples in every command's docs.

Usage::

    ariadne examples                                   # every example, JSON
    ariadne examples --command diffstat --format md    # one command, markdown
    ariadne examples --grep 'runs/offline' --format sh # matching examples as a commented script
    ariadne examples --grep 'format (md|html)'         # PATTERN is a case-insensitive regex
    ariadne examples --missing                         # also list commands without any example

Examples are read from the module docstring of every feature plug-in, the ``ariadne/cli.py``
docstring, and each subcommand's argparse description and epilog (built at runtime, so the
catalog always matches the code). An example is an *indented* line starting with ``ariadne ``
(also ``$ ariadne``, ``python -m ariadne``); ``\\`` continuations are joined and a trailing
``# comment`` (outside quotes) becomes its description. Each example is attributed to the command
it invokes (its first word, plus a nested subcommand such as ``config show``), not to the file it
was found in; examples naming a command that does not exist are reported as ``stale``. Duplicates
are listed once, with every source.

Formats: ``json`` (default), ``md`` (a section per command) and ``sh`` (a shell script in which
every example is commented out: nothing is ever executed, by this command or by running the file).
Example text is redacted with the guard's secret redaction.

Exit codes: 0 ok (also when nothing matches), 2 bad input (unknown --command, invalid regex).
Config (``features.examples``, optional): ``prefixes`` (extra command prefixes recognised).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from ariadne.features._shared import redact_str as _r, subparser_map as _subparsers

FEATURE = {
    "name": "examples",
    "summary": "searchable catalog of the usage examples in every command's docstring/description "
               "(--command, --grep regex), stale-example detection; json, markdown or commented sh",
    "commands": ["examples"],
}

DEFAULTS: dict[str, Any] = {"prefixes": []}
FORMATS = ("json", "md", "sh")
BASE_PREFIXES = ("ariadne ", "$ ariadne ", "python -m ariadne ", "python3 -m ariadne ", ".venv/bin/python -m ariadne ")
_MIN_INDENT = 2


def split_comment(line: str) -> tuple[str, str]:
    """(command, comment): a ``#`` preceded by whitespace and outside quotes starts the comment."""
    quote = ""
    escaped = False
    word_start = True  # previous character was unquoted, unescaped whitespace (or line start)
    for i, ch in enumerate(line):
        at_start, word_start = word_start, False
        if escaped:
            escaped = False
        elif ch == "\\" and quote != "'":
            escaped = True
        elif quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and at_start:
            return line[:i].rstrip(), line[i + 1:].strip()
        elif ch.isspace():
            word_start = True
    return line.rstrip(), ""


def extract(text: str, prefixes: tuple[str, ...] = BASE_PREFIXES) -> list[dict[str, str]]:
    """Example command lines in ``text`` (indented lines starting with a known prefix)."""
    out: list[dict[str, str]] = []
    lines = (text or "").splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip())
        i += 1
        prefix = next((p for p in prefixes if stripped.startswith(p)), None)
        if prefix is None or indent < _MIN_INDENT:
            continue
        body = stripped[len(prefix):]
        while body.endswith("\\") and i < len(lines):  # shell continuation
            body = body[:-1].rstrip() + " " + lines[i].strip()
            i += 1
        cmd, comment = split_comment(body)
        cmd = " ".join(cmd.split())
        if cmd:
            out.append({"argv": cmd, "comment": comment})
    return out


def attribute(argv_text: str, tree: dict[str, set[str]]) -> tuple[str, str | None]:
    """(command, nested subcommand or None) an example invokes."""
    words = argv_text.split()
    cmd = words[0] if words else ""
    sub = words[1] if len(words) > 1 and words[1] in tree.get(cmd, set()) else None
    return cmd, sub


def gather_sources() -> tuple[list[tuple[str, str]], dict[str, set[str]], dict[str, str]]:
    """(source label, text) pairs, the command tree {cmd: nested subcommands} and {cmd: help/summary}."""
    from ariadne import cli
    from ariadne.features import discover

    parser = cli.build_parser()
    sources: list[tuple[str, str]] = [("ariadne/cli.py", cli.__doc__ or "")]
    mods, _ = discover()
    owner: dict[str, str] = {}
    for name, mod in mods.items():
        sources.append((f"ariadne/features/{name}.py", mod.__doc__ or ""))
        for c in mod.FEATURE.get("commands") or []:
            owner.setdefault(c, str(mod.FEATURE.get("summary") or ""))
    tree: dict[str, set[str]] = {}
    helps: dict[str, str] = {}
    sub_action = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)
    choice_help = {a.dest: a.help or "" for a in (sub_action._choices_actions if sub_action else [])}
    for cmd, p in _subparsers(parser).items():
        tree[cmd] = set(_subparsers(p))
        helps[cmd] = choice_help.get(cmd) or owner.get(cmd, "")
        for label, text in ((f"{cmd} description", p.description), (f"{cmd} epilog", p.epilog)):
            if text:
                sources.append((label, text))
        for nested, np in _subparsers(p).items():
            for label, text in ((f"{cmd} {nested} description", np.description), (f"{cmd} {nested} epilog", np.epilog)):
                if text:
                    sources.append((label, text))
    return sources, tree, helps


def build_catalog(sources: list[tuple[str, str]], tree: dict[str, set[str]],
                  prefixes: tuple[str, ...] = BASE_PREFIXES) -> list[dict[str, Any]]:
    """De-duplicated examples, sorted by command then order of appearance."""
    seen: dict[str, dict[str, Any]] = {}
    for label, text in sources:
        for ex in extract(text, prefixes):
            key = ex["argv"]
            if key in seen:
                if label not in seen[key]["sources"]:
                    seen[key]["sources"].append(label)
                if not seen[key]["comment"] and ex["comment"]:
                    seen[key]["comment"] = _r(ex["comment"])
                continue
            cmd, sub = attribute(key, tree)
            seen[key] = {"command": cmd, "subcommand": sub, "example": _r("ariadne " + key),
                         "comment": _r(ex["comment"]), "sources": [label], "stale": cmd not in tree}
    order = {c: i for i, c in enumerate(sorted(tree))}
    return sorted(seen.values(), key=lambda e: (e["stale"], order.get(e["command"], len(order)), e["command"]))


def filter_catalog(catalog: list[dict[str, Any]], *, commands: list[str] | None, grep: str | None,
                   tree: dict[str, set[str]]) -> list[dict[str, Any]]:
    out = catalog
    if commands:
        if any(not c.split() for c in commands):
            raise ValueError("--command needs a command name")
        unknown = sorted({c.split()[0] for c in commands} - set(tree))
        if unknown:
            raise ValueError(f"unknown command(s): {', '.join(unknown)}")
        wanted = [c.split() for c in commands]
        out = [e for e in out if any(e["command"] == w[0] and (len(w) == 1 or e["subcommand"] == w[1])
                                     for w in wanted)]
    if grep:
        try:
            pat = re.compile(grep, re.I)
        except re.error as e:
            raise ValueError(f"--grep {grep!r} is not a valid regex: {e}") from e
        out = [e for e in out if pat.search(e["example"]) or pat.search(e["comment"])]
    return out


def render_md(entries: list[dict[str, Any]], helps: dict[str, str]) -> str:
    lines = ["# Ariadne examples", "", f"{len(entries)} example(s).", ""]
    current = None
    for e in entries:
        head = e["command"] if not e["stale"] else f"{e['command']} (stale: no such command)"
        if head != current:
            current = head
            lines += ["", f"## `{head}`" if not e["stale"] else f"## {head}"]
            if helps.get(e["command"]):
                lines.append(helps[e["command"]].replace("%%", "%"))
            lines.append("")
        lines.append(f"- `{e['example'].replace('`', chr(39))}`" + (f" - {e['comment']}" if e["comment"] else ""))
    return "\n".join(lines).replace("\n\n\n", "\n\n") + "\n"


def render_sh(entries: list[dict[str, Any]]) -> str:
    lines = ["#!/bin/sh", "# Ariadne usage examples (generated by `ariadne examples --format sh`).",
             "# Every example is commented out on purpose: nothing here runs. Copy a line to use it.",
             "exit 0"]
    current = None
    for e in entries:
        if e["command"] != current:
            current = e["command"]
            lines += ["", f"# ---- {current}{' (stale: no such command)' if e['stale'] else ''}"]
        if e["comment"]:
            lines.append(f"# {e['comment']}")
        for part in e["example"].splitlines() or [""]:
            lines.append(f"# {part}")
    return "\n".join(lines) + "\n"


def cmd_examples(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "examples", DEFAULTS)
    extra = conf.get("prefixes") or []
    if not isinstance(extra, list) or not all(isinstance(p, str) and p.strip() for p in extra):
        raise ValueError("features.examples.prefixes must be a list of non-empty strings")
    prefixes = BASE_PREFIXES + tuple(p.rstrip() + " " for p in extra)
    sources, tree, helps = gather_sources()
    catalog = build_catalog(sources, tree, prefixes)
    entries = filter_catalog(catalog, commands=args.command, grep=args.grep, tree=tree)
    if args.format == "md":
        sys.stdout.write(render_md(entries, helps))
    elif args.format == "sh":
        sys.stdout.write(render_sh(entries))
    else:
        documented = {e["command"] for e in catalog if not e["stale"]}
        out: dict[str, Any] = {
            "n_examples": len(entries), "n_total": len(catalog),
            "n_commands_with_examples": len(documented), "n_commands": len(tree),
            "stale": [e["example"] for e in catalog if e["stale"]],
            "examples": entries,
        }
        if args.missing:
            out["commands_without_examples"] = sorted(set(tree) - documented)
        _emit(out)
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("examples", help="searchable catalog of usage examples from every command's docs "
                                        "(--command, --grep; json|md|sh)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--command", action="append", metavar="CMD",
                   help="only examples of this command (repeatable; 'config show' for a nested one)")
    p.add_argument("--grep", default=None, metavar="PATTERN", help="case-insensitive regex on example and comment")
    p.add_argument("--missing", action="store_true", help="JSON: also list commands without examples")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_examples)

