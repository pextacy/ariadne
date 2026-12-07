"""Export a MigrationSpec to other tools: semgrep rules, ruff/flake8 banned-api config, grep patterns.

Usage::

    ariadne spec-export specs/requests-to-httpx.json --format semgrep > httpx.semgrep.yml
    ariadne spec-export specs/six-removal.json --format ruff-banned            # pyproject.toml snippet
    ariadne spec-export specs/six-removal.json --format ruff-banned --flavor ruff-toml
    ariadne spec-export specs/six-removal.json --format ruff-banned --flavor flake8   # setup.cfg [flake8]
    ariadne spec-export specs/mock-to-unittest-mock.json --format grep --out /tmp/mock.grep
    grep -rnE -f /tmp/mock.grep src/                                           # use the grep file

Formats:

* ``semgrep``      a YAML ``rules:`` list, one rule per distinct ``source_api`` symbol. Dotted symbols
                   use ``pattern: <symbol>`` (semgrep resolves imports and aliases itself); a bare
                   module uses ``pattern-either`` over ``import <m>`` and ``<m>.$ATTR``. A ``fix:`` is
                   added only where a 1:1 mapping exists: the symbol has exactly one target, the target
                   is a plain dotted name different from the source (``builtins.str`` becomes ``str``;
                   methods like ``builtins.dict.items`` and module-only symbols get no fix), and some
                   spec rule actually rewrites the symbol mechanically (otherwise the spec itself says
                   the change needs review). The message names the target and the rule note.
* ``ruff-banned``  a ``flake8-tidy-imports`` ``banned-api`` table (ruff rule ``TID251``):
                   ``"<symbol>".msg = "..."`` per symbol, for ``pyproject.toml`` (``--flavor
                   ruff-pyproject``, default) or ``ruff.toml`` (``ruff-toml``); ``--flavor flake8``
                   writes the ``banned-modules`` option of the flake8-tidy-imports plugin instead.
* ``grep``         a plain POSIX ERE pattern file (one pattern per line, for ``grep -E -f``):
                   a whole-word pattern per symbol, an ``import``/``from`` line pattern per source
                   module and a ``from <parent> import ... <name>`` pattern per symbol.

Output goes to stdout or ``--out`` (then a JSON receipt is printed); ``--out`` refuses to overwrite an
existing file without ``--force`` and never writes over the spec itself. The spec is only read.
Text from the spec passes through ``guard.policy.redact``. Exit 0, 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from ariadne.features._shared import redact_str as _red

FEATURE = {
    "name": "spec-export",
    "summary": "export a spec's symbols/rules to semgrep YAML (with fixes for 1:1 mappings), ruff/flake8 "
               "banned-api (TID251) config, or a grep -E pattern file",
    "commands": ["spec-export"],
}

DEFAULTS: dict[str, Any] = {"severity": "WARNING", "flavor": "ruff-pyproject"}
FORMATS = ("semgrep", "ruff-banned", "grep")
FLAVORS = ("ruff-pyproject", "ruff-toml", "flake8")
SEVERITIES = ("INFO", "WARNING", "ERROR")
_DOTTED = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")
_ERE_SPECIAL = re.compile(r"([.^$*+?()\[\]{}|\\])")


def _comment(text: Any) -> str:
    """Redacted text on one line, safe after ``#`` (a newline would start a live YAML/TOML line)."""
    return " ".join(_red(text).split())


def _q(text: str) -> str:
    """A double-quoted YAML/TOML scalar (JSON string escaping is valid in both)."""
    return json.dumps(text, ensure_ascii=False)


def symbol_targets(spec: Any) -> dict[str, list[str]]:
    """Distinct source symbol -> its distinct targets, in spec order (only dotted names)."""
    from ariadne.features._spec_stats_cover import pairs

    out: dict[str, list[str]] = {}
    for s, t in pairs(spec):
        if not s or not _DOTTED.match(s.strip()):
            continue
        targets = out.setdefault(s.strip(), [])
        if t and t.strip() not in targets:
            targets.append(t.strip())
    return out


def fix_text(source: str, targets: list[str], covered: bool) -> str | None:
    """The semgrep ``fix`` for a 1:1 mapping, else None."""
    if len(targets) != 1 or not covered or "." not in source:
        return None
    t = targets[0]
    if not _DOTTED.match(t) or t == source:
        return None
    if t.startswith("builtins."):
        rest = t[len("builtins."):]
        return rest if "." not in rest else None  # builtins.dict.items is a method, not a drop-in name
    return t


def entries(spec: Any) -> list[dict[str, Any]]:
    """Per distinct source symbol: targets, covering rule notes, fix (or None) and the message."""
    from ariadne.features._spec_stats_cover import symbol_rules

    covered = symbol_rules(spec)
    out = []
    for sym, targets in symbol_targets(spec).items():
        idx = covered.get(sym, [])
        notes = [str(spec.rules[i].get("note") or "") for i in idx if str(spec.rules[i].get("note") or "")]
        fix = fix_text(sym, targets, bool(idx))
        if targets:
            msg = f"{sym} is replaced by {' or '.join(targets)} ({spec.id})"
        else:
            msg = f"{sym} is deprecated by migration {spec.id}"
        if notes:
            msg += f": {notes[0]}"
        if not idx:
            msg += "; no mechanical rewrite, review by hand"
        out.append({"symbol": sym, "targets": targets, "rules": idx, "fix": fix, "message": _red(msg)})
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def render_semgrep(spec: Any, items: list[dict[str, Any]], severity: str = "WARNING") -> str:
    out = [f"# semgrep rules exported from MigrationSpec {_comment(spec.id)} by `ariadne spec-export`",
           f"# {_comment(spec.title)}", "rules:"]
    for it in items:
        sym = it["symbol"]
        out += [f"  - id: {_q(spec.id + '.' + _slug(sym))}", "    languages: [python]",
                f"    severity: {severity}", f"    message: {_q(it['message'])}"]
        if "." in sym:
            out.append(f"    pattern: {sym}")
        else:
            out += ["    pattern-either:", f"      - pattern: import {sym}", f"      - pattern: {sym}.$ATTR"]
        if it["fix"]:
            out.append(f"    fix: {it['fix']}")
        out += ["    metadata:", f"      spec: {_q(spec.id)}",
                f"      targets: [{', '.join(_q(t) for t in it['targets'])}]",
                f"      autofix: {'true' if it['fix'] else 'false'}"]
    return "\n".join(out) + "\n"


def render_ruff(spec: Any, items: list[dict[str, Any]], flavor: str = "ruff-pyproject") -> str:
    head = f"# banned-api exported from MigrationSpec {_comment(spec.id)} by `ariadne spec-export`"
    if flavor == "flake8":
        out = [head, "# needs the flake8-tidy-imports plugin; add to setup.cfg / tox.ini / .flake8", "[flake8]",
               "banned-modules ="]
        out += [f"    {it['symbol']} = {_comment(it['message'])}" for it in items]
        return "\n".join(out) + "\n"
    section = "tool.ruff.lint" if flavor == "ruff-pyproject" else "lint"
    out = [head, f"# enable rule TID251 too, e.g. [{section}] extend-select = [\"TID251\"]",
           f"[{section}.flake8-tidy-imports.banned-api]"]
    out += [f"{_q(it['symbol'])}.msg = {_q(it['message'])}" for it in items]
    return "\n".join(out) + "\n"


def _ere(text: str) -> str:
    return _ERE_SPECIAL.sub(r"\\\1", text)


_WB_L, _WB_R = "(^|[^[:alnum:]_.])", "([^[:alnum:]_]|$)"


def grep_patterns(items: list[dict[str, Any]]) -> list[str]:
    """POSIX ERE patterns (``grep -E -f``), deduplicated, in a stable order."""
    pats: list[str] = []
    modules = list(dict.fromkeys(it["symbol"].split(".")[0] for it in items))
    for m in modules:
        pats.append(rf"^[[:space:]]*(import|from)[[:space:]]+{_ere(m)}([^[:alnum:]_]|$)")
    for it in items:
        sym = it["symbol"]
        pats.append(_WB_L + _ere(sym) + _WB_R)
        if "." in sym:
            parent, name = sym.rsplit(".", 1)
            pats.append(rf"^[[:space:]]*from[[:space:]]+{_ere(parent)}[[:space:]]+import[[:space:]].*"
                        rf"[^[:alnum:]_.]{_ere(name)}([^[:alnum:]_]|$)")
    return list(dict.fromkeys(pats))


def render_grep(items: list[dict[str, Any]]) -> str:
    return "\n".join(grep_patterns(items)) + "\n"


def export(spec: Any, fmt: str, *, flavor: str = "ruff-pyproject", severity: str = "WARNING") -> tuple[str, dict[str, Any]]:
    """(rendered text, stats) for one format."""
    items = entries(spec)
    if not items:
        raise ValueError(f"spec {spec.id} has no dotted source_api symbols to export")
    if fmt == "semgrep":
        text = render_semgrep(spec, items, severity)
    elif fmt == "ruff-banned":
        text = render_ruff(spec, items, flavor)
    elif fmt == "grep":
        text = render_grep(items)
    else:
        raise ValueError(f"--format must be one of {', '.join(FORMATS)}")
    stats = {"symbols": len(items), "with_fix": sum(1 for i in items if i["fix"]),
             "manual_only": sum(1 for i in items if not i["rules"]),
             "no_fix": [i["symbol"] for i in items if not i["fix"]]}
    if fmt == "grep":
        stats["patterns"] = len(text.splitlines())
    return text, stats


def cmd_spec_export(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._spec_stats_cover import load_spec_file

    conf = feature_config(_config(args), "spec-export", DEFAULTS)
    flavor = args.flavor or str(conf["flavor"])
    severity = (args.severity or str(conf["severity"])).upper()
    if flavor not in FLAVORS:
        raise ValueError(f"flavor must be one of {', '.join(FLAVORS)}")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {', '.join(SEVERITIES)}")
    spec_path = args.spec.expanduser()
    spec, _raw = load_spec_file(spec_path)
    text, stats = export(spec, args.format, flavor=flavor, severity=severity)
    if not args.out:
        print(text, end="")
        return 0
    out = args.out.expanduser().resolve()
    if out.is_dir():
        raise ValueError(f"--out is a directory: {out}")
    if out == spec_path.resolve():
        raise ValueError("--out must not be the spec file itself")
    if out.exists() and not args.force:
        raise ValueError(f"{out} exists; pass --force to overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    _emit({"out": _red(out), "format": args.format, "spec": spec.id, **stats})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-export", help="export a spec to semgrep / ruff banned-api / grep pattern formats",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", type=Path, help="MigrationSpec JSON file")
    p.add_argument("--format", choices=FORMATS, required=True, help="target tool format")
    p.add_argument("--flavor", choices=FLAVORS, default=None,
                   help="ruff-banned: ruff-pyproject (default), ruff-toml or flake8")
    p.add_argument("--severity", choices=SEVERITIES, default=None, help="semgrep severity (default WARNING)")
    p.add_argument("--out", type=Path, default=None, help="write here instead of stdout (prints a JSON receipt)")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_spec_export)
