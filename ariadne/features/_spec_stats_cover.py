"""Shared spec analysis for ``spec-stats``, ``spec-suggest`` and ``spec-export``.

* ``load_spec_file(path)``  -- ``pipeline.load_spec`` plus the raw JSON dict (ValueError on failure);
* ``pairs(spec)``           -- index-aligned ``(source, target)`` pairs (unpaired entries get ``None``);
* ``probes(symbol)``        -- synthetic source lines a rule for ``symbol`` would be expected to rewrite;
* ``symbol_rules(spec)``    -- per source symbol, the indexes of the line/import/file rules that rewrite
                               one of its probes (a rule "covers" a symbol when ``rx.sub`` changes a probe);
* ``regex_complexity(rx)``  -- a rough complexity score of one regex (length, groups, alternations,
                               quantifiers, lookarounds, backreferences, character classes).

Probes follow the shapes the offline planner rewrites: calls (``sym()`` / ``sym(x)`` / ``sym(a, b)`` / ``sym('x')``, also
inside an ``await`` expression), references
(``y = sym``, ``except sym:``), imports (``import sym``, ``from parent import name``), the symbol
without its leading module(s) (``datetime.utcnow()`` for ``datetime.datetime.utcnow``) and method
calls on an instance (``self.assertEquals(x)`` for ``unittest.TestCase.assertEquals``).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

LINE_SCOPES = ("line", "import", "file")


def load_spec_file(path: Path) -> tuple[Any, dict[str, Any]]:
    """(MigrationSpec, raw dict) of one spec file; ValueError when it does not load."""
    from ariadne.pipeline import PipelineError, load_spec

    p = Path(path).expanduser()
    try:
        spec = load_spec(p)
    except PipelineError as e:
        raise ValueError(str(e)) from e
    raw = json.loads(p.read_text(encoding="utf-8"))
    return spec, raw


def pairs(spec: Any) -> list[tuple[str | None, str | None]]:
    src, dst = list(spec.source_api), list(spec.target_api)
    n = max(len(src), len(dst))
    return [(src[i] if i < len(src) else None, dst[i] if i < len(dst) else None) for i in range(n)]


def probes(symbol: str) -> list[str]:
    parts = [p for p in symbol.strip().split(".") if p]
    if not parts:
        return []
    sym = ".".join(parts)
    out = [f"{sym}()", f"{sym}(x)", f"{sym}(a, b)", f"y = {sym}(a, b)", f"{sym}('x')", f"y = {sym}", f"except {sym}:",
           f"import {sym}", f"await f({sym}())"]
    if len(parts) > 1:
        parent, name = ".".join(parts[:-1]), parts[-1]
        out.append(f"from {parent} import {name}")
        for k in range(1, len(parts)):
            tail = ".".join(parts[k:])
            out += [f"{tail}()", f"{tail}(x)", f"{tail}(a, b)", f"{tail}('x')", f"y = {tail}"]
        out += [f"self.{name}(x)", f"obj.{name}(x)"]
    return list(dict.fromkeys(out))


def compiled_rules(spec: Any) -> list[tuple[int, str, re.Pattern[str] | None, str, str]]:
    """(index, scope, compiled match or None, replace, note) for every rule; bad regexes give None."""
    out: list[tuple[int, str, re.Pattern[str] | None, str, str]] = []
    for i, rule in enumerate(spec.rules):
        if not isinstance(rule, dict):
            continue
        scope = str(rule.get("scope", "line"))
        rx: re.Pattern[str] | None = None
        if scope in LINE_SCOPES and isinstance(rule.get("match"), str) and rule.get("match"):
            try:
                rx = re.compile(rule["match"], re.MULTILINE)
            except re.error:
                rx = None
        out.append((i, scope, rx, str(rule.get("replace", "")), str(rule.get("note", ""))))
    return out


def rewrites(rx: re.Pattern[str], replace: str, text: str) -> str | None:
    """``rx.sub(replace, text)`` when it changes ``text``; None when it does not (or the template is bad)."""
    if not rx.search(text):
        return None
    try:
        new = rx.sub(replace, text)
    except (re.error, IndexError):
        return None
    return new if new != text else None


def symbol_rules(spec: Any) -> dict[str, list[int]]:
    """Source symbol -> indexes of the rules that rewrite one of its probes (empty list: manual only)."""
    rules = [(i, rx, rep) for i, scope, rx, rep, _ in compiled_rules(spec) if rx is not None]
    out: dict[str, list[int]] = {}
    for sym in spec.source_api:
        if sym in out:
            continue
        ps = probes(sym)
        out[sym] = [i for i, rx, rep in rules if any(rewrites(rx, rep, p) is not None for p in ps)]
    return out


_QUANT = re.compile(r"(?<!\\)(?:[*+?]|\{\d+(?:,\d*)?\})")
_LOOK = re.compile(r"\(\?<?[=!]")
_GROUP = re.compile(r"(?<!\\)\((?!\?)|\(\?P<")
_CLASS = re.compile(r"(?<!\\)\[")
_BACKREF = re.compile(r"\\[1-9]|\(\?P=")
_ALT = re.compile(r"(?<!\\)\|")


def regex_complexity(pattern: str) -> dict[str, int]:
    """Counts of the costly constructs in ``pattern`` and a weighted ``score``."""
    d = {"length": len(pattern), "groups": len(_GROUP.findall(pattern)), "alternations": len(_ALT.findall(pattern)),
         "quantifiers": len(_QUANT.findall(pattern)), "lookarounds": len(_LOOK.findall(pattern)),
         "classes": len(_CLASS.findall(pattern)), "backrefs": len(_BACKREF.findall(pattern))}
    d["score"] = (d["length"] // 10 + 2 * d["groups"] + d["alternations"] + d["quantifiers"]
                  + 3 * d["lookarounds"] + d["classes"] + 4 * d["backrefs"])
    return d
