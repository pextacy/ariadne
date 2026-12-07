"""Pair source and target symbols and build a MigrationSpec dict (helper for ``ariadne spec-new``).

Pairing tiers, tried in order for each source symbol (the first tier with exactly one
best candidate wins; several equally good candidates make the symbol *ambiguous*):

1. ``manual``  pairs given with ``--map``;
2. ``exact``   same name;
3. ``case``    same name ignoring case (``session`` -> ``Session``);
4. ``suffix``  same stem once a known suffix is stripped (``Timeout`` -> ``TimeoutException``,
   ``RequestException`` -> ``RequestError``); both sides must be the same kind.

Exceptions only ever pair with exceptions. Within a tier a candidate of the same kind beats
one of a different kind (a function ``session`` prefers a function over a class).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ariadne.features._spec_new_introspect import ModuleInfo, Symbol


@dataclass(frozen=True)
class Pair:
    source: Symbol
    target: Symbol
    how: str                                   # "manual" | "exact" | "case" | "suffix"


@dataclass
class Pairing:
    pairs: list[Pair]
    unmatched_source: list[Symbol]
    unmatched_target: list[Symbol]
    ambiguous: list[tuple[Symbol, list[Symbol]]]


def _compatible(a: Symbol, b: Symbol) -> bool:
    return (a.kind == "exception") == (b.kind == "exception")


def _stem(name: str, suffixes: list[str]) -> str:
    low = name.lower()
    for suf in sorted(suffixes, key=len, reverse=True):
        s = suf.lower()
        if low.endswith(s) and len(low) - len(s) >= 3:
            return low[: -len(s)]
    return low


def _tier_candidates(src: Symbol, targets: list[Symbol], tier: str, suffixes: list[str]) -> list[Symbol]:
    if tier == "exact":
        hits = [t for t in targets if t.name == src.name]
    elif tier == "case":
        hits = [t for t in targets if t.name.lower() == src.name.lower() and t.name != src.name]
    else:
        stem = _stem(src.name, suffixes)
        hits = [t for t in targets if t.kind == src.kind and t.name.lower() != src.name.lower()
                and _stem(t.name, suffixes) == stem]
    hits = [t for t in hits if _compatible(src, t)]
    same_kind = [t for t in hits if t.kind == src.kind]
    return same_kind or hits


def resolve_symbol(ref: str, info: ModuleInfo) -> Symbol:
    """A ``--map`` side: a bare name, a dotted path/alias of ``info``, or a new dotted path."""
    for sym in info.symbols:
        if ref == sym.name or ref in sym.paths:
            return sym
    if ref.startswith(info.module + "."):
        return Symbol(name=ref.rsplit(".", 1)[1], path=ref, kind="function")
    raise ValueError(f"--map: {ref!r} is not a public symbol of {info.module} "
                     f"(give a dotted path starting with {info.module}. to name one anyway)")


def pair_symbols(source: ModuleInfo, target: ModuleInfo, *, manual: list[tuple[str, str]],
                 suffixes: list[str]) -> Pairing:
    """Pair every source symbol with at most one target symbol (targets may be reused)."""
    forced: dict[str, Symbol] = {}
    extra_sources: list[Symbol] = []
    for old, new in manual:
        src = resolve_symbol(old, source)
        if src not in source.symbols:
            extra_sources.append(src)
        forced[src.path] = resolve_symbol(new, target)
    pairs: list[Pair] = []
    unmatched: list[Symbol] = []
    ambiguous: list[tuple[Symbol, list[Symbol]]] = []
    for src in [*source.symbols, *extra_sources]:
        if src.path in forced:
            pairs.append(Pair(src, forced[src.path], "manual"))
            continue
        for tier in ("exact", "case", "suffix"):
            hits = _tier_candidates(src, target.symbols, tier, suffixes)
            if len(hits) == 1:
                pairs.append(Pair(src, hits[0], tier))
                break
            if hits:
                ambiguous.append((src, hits))
                break
        else:
            unmatched.append(src)
    used = {p.target.path for p in pairs}
    return Pairing(pairs=pairs, unmatched_source=unmatched,
                   unmatched_target=[t for t in target.symbols if t.path not in used], ambiguous=ambiguous)


def _path_alternation(paths: tuple[str, ...]) -> str:
    alts = sorted(dict.fromkeys(paths), key=len, reverse=True)
    body = "|".join(re.escape(p) for p in alts)
    return f"(?<![\\w.])(?:{body})\\b" if len(alts) > 1 else f"(?<![\\w.]){body}\\b"


def line_rules(pairs: list[Pair]) -> list[dict[str, Any]]:
    """One ``scope="line"`` rule per pair: every access path of the source -> the target path."""
    rules = []
    for p in sorted(pairs, key=lambda p: (-len(p.source.path), p.source.path)):
        if p.source.paths == (p.target.path,):
            continue
        rules.append({"scope": "line", "match": _path_alternation(p.source.paths), "replace": p.target.path,
                      "note": f"{p.source.path} -> {p.target.path} ({p.how} match)"})
    return rules


def _parents(sym: Symbol) -> list[str]:
    return list(dict.fromkeys(path.rsplit(".", 1)[0] for path in sym.paths))


def import_rules(pairs: list[Pair], src_mod: str, dst_mod: str) -> list[dict[str, Any]]:
    """``scope="import"`` rules: renamed ``from X import Name`` names first, then the module rewrites."""
    rules: list[dict[str, Any]] = []
    from_modules: list[str] = [src_mod]
    for p in pairs:
        parents = _parents(p.source)
        from_modules.extend(parents)
        top_level_target = p.target.path == f"{dst_mod}.{p.target.name}"
        if p.source.name == p.target.name or not top_level_target:
            continue
        mods = "|".join(re.escape(m) for m in sorted(parents, key=len, reverse=True))
        head = f"(from\\s+(?:{mods})\\s+import\\b[\\s\\S]*?)(?<![\\w.]){re.escape(p.source.name)}"
        rules.append({"scope": "import", "match": head + "(\\s+as\\s+\\w+)", "replace": f"\\1{p.target.name}\\2",
                      "note": f"from {parents[0]} import {p.source.name} as X -> from {dst_mod} import {p.target.name} as X"})
        rules.append({"scope": "import", "match": head + "\\b(?!\\s+as\\b)",
                      "replace": f"\\1{p.target.name} as {p.source.name}",
                      "note": f"from {parents[0]} import {p.source.name} -> "
                              f"from {dst_mod} import {p.target.name} as {p.source.name}"})
    mods = "|".join(re.escape(m) for m in sorted(dict.fromkeys(from_modules), key=len, reverse=True))
    rules.append({"scope": "import", "match": f"^(\\s*)from\\s+(?:{mods})(\\s+import\\b)",
                  "replace": f"\\1from {dst_mod}\\2", "note": f"from {src_mod}[...] import -> from {dst_mod} import"})
    rules.append({"scope": "import", "match": f"^(\\s*)import\\s+{re.escape(src_mod)}\\b(?!\\.)",
                  "replace": f"\\1import {dst_mod}", "note": f"import {src_mod} -> import {dst_mod}"})
    return rules


def api_lists(pairing: Pairing, *, include_unmatched: bool) -> tuple[list[str], list[str]]:
    """Index-aligned ``source_api``/``target_api``; unmatched sources trail ``source_api`` only."""
    source_api: list[str] = []
    target_api: list[str] = []
    for p in pairing.pairs:
        for path in p.source.paths:
            source_api.append(path)
            target_api.append(p.target.path)
    if include_unmatched:
        leftovers = [*pairing.unmatched_source, *(s for s, _ in pairing.ambiguous)]
        source_api.extend(path for s in leftovers for path in s.paths)
    return source_api, target_api


def queries(pairing: Pairing, src_mod: str, dst_mod: str, limit: int) -> list[str]:
    """Retrieval queries: imports, calls, classes, exception handling, unmapped usage, dependency pins."""
    by_kind: dict[str, list[str]] = {k: [] for k in ("function", "class", "exception")}
    for p in pairing.pairs:
        by_kind.setdefault(p.source.kind, []).append(p.source.path)
    out = [f"import {src_mod}", f"from {src_mod} import names used in the module"]
    out += [f"{path} call with its arguments" for path in by_kind["function"]]
    out += [f"{path} instantiated, subclassed or used as a type annotation" for path in by_kind["class"]]
    if by_kind["exception"]:
        names = ", ".join(path.rsplit(".", 1)[1] for path in by_kind["exception"][:6])
        out.append(f"except {src_mod} exceptions ({names}) error handling")
    out += [f"use of {s.path}, which has no {dst_mod} equivalent" for s in pairing.unmatched_source[:3]]
    tail = f"{src_mod} listed as a dependency in requirements.txt, setup.py or pyproject.toml"
    out = list(dict.fromkeys(out))[: max(1, limit - 1)]
    return [*out, tail]


def description(pairing: Pairing, src_mod: str, dst_mod: str, max_listed: int) -> str:
    """Description template with the mapping summarised and TODO markers for the human pass."""
    renamed = [p for p in pairing.pairs if p.source.name != p.target.name]
    same = len(pairing.pairs) - len(renamed)
    shown = ", ".join(f"{p.source.path} -> {p.target.path}" for p in renamed[:max_listed])
    more = f" (and {len(renamed) - max_listed} more)" if len(renamed) > max_listed else ""
    parts = [f"Replace {src_mod} with {dst_mod}."]
    if same:
        parts.append(f"{same} symbol(s) keep their name under {dst_mod}.")
    if renamed:
        parts.append(f"Renamed: {shown}{more}.")
    left = len(pairing.unmatched_source) + len(pairing.ambiguous)
    if left:
        parts.append(f"{left} {src_mod} symbol(s) have no automatic {dst_mod} counterpart and need review "
                     "(see notes.unmatched_source / notes.ambiguous).")
    parts.append("TODO: describe behavioural differences (defaults, return types, error semantics, renamed "
                 "keyword arguments) and anything that must be migrated by hand.")
    return " ".join(parts)


def pair_notes(pairs: list[Pair]) -> list[dict[str, Any]]:
    """Per-pair review notes, including parameter names that differ between the two signatures."""
    out = []
    for p in pairs:
        note: dict[str, Any] = {"source": p.source.path, "target": p.target.path, "kind": p.source.kind,
                                "match": p.how}
        if p.source.aliases:
            note["aliases"] = list(p.source.aliases)
        if p.source.params is not None and p.target.params is not None:
            removed = [n for n in p.source.params if n not in p.target.params and n != "self"]
            added = [n for n in p.target.params if n not in p.source.params and n != "self"]
            if removed or added:
                note["params_removed"], note["params_added"] = removed, added
        if p.source.kind == "exception" and p.source.bases != p.target.bases:
            note["source_bases"], note["target_bases"] = list(p.source.bases), list(p.target.bases)
        if p.target.kind != p.source.kind:
            note["kind_change"] = f"{p.source.kind} -> {p.target.kind}"
        out.append(note)
    return out
