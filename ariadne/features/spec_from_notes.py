"""spec-from-notes: draft a MigrationSpec from release notes, a CHANGELOG or deprecation text.

Usage::

    ariadne spec-from-notes --notes CHANGELOG.md --package mylib            # JSON report on stdout
    ariadne spec-from-notes --notes CHANGES.rst --package mylib --section '^3\\.0' \\
        --out specs/mylib-3.json                                           # write the draft spec
    cat notes.txt | ariadne spec-from-notes --notes - --package mylib

The notes (markdown or reStructuredText) are scanned with heuristics
(see ``_spec_from_notes_parse``) for API changes:

* "X is deprecated, use Y" / "deprecated X in favour of Y" / "X is replaced by Y" /
  "use Y instead of X"                                -> source/target pair
* "renamed X to Y" / "X was renamed to Y" / "X -> Y"  -> source/target pair
* "removed X" / "X has been removed"                  -> source with no replacement (a following
  "use Y" in the same or next sentence makes it a pair)
* "argument a of f renamed to b" / "`a=` -> `b=`"     -> keyword-argument rename
* a bullet naming an API under a "Deprecated"/"Removed" heading.

With ``--package NAME`` names written relative to the package (``Session.get``) are
qualified (``mylib.Session.get``); dotted names whose first segment is lowercase and not the
package (``httpx.get``) are taken as already fully qualified. ``--no-qualify`` keeps names as
written.

The draft spec contains index-aligned ``source_api``/``target_api`` (pairs first, then
removed APIs with no target, which the planner leaves for manual review), ``rules`` the
offline planner can apply (``scope="line"`` renames, ``scope="import"`` rebinding of
``from module import old`` and keyword-argument renames), retrieval ``queries`` and a
``description``. Every finding and rule carries provenance: the notes file and line
number(s). The output file also holds ``x_provenance`` (ignored by ``load_spec``).

Exit codes: 0 at least one change found, 1 nothing usable was found, 2 bad input.
``--out`` never overwrites an existing file unless ``--force`` is given.
Config: ``features["spec-from-notes"]`` with the keys of ``DEFAULTS``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "spec-from-notes",
    "summary": "draft a migration spec (source/target pairs, rules, queries, provenance lines) from "
               "release notes / CHANGELOG / deprecation text",
    "commands": ["spec-from-notes"],
}

DEFAULTS: dict[str, Any] = {
    "min_confidence": 0.5,      # findings below this are reported as dropped, not used
    "max_bytes": 5_000_000,     # refuse larger notes files
    "max_queries": 30,
    "snippet_chars": 200,
    "method_rules": True,       # also emit `.old(` -> `.new(` rules for renamed methods
}

_SPEC_ID_BAD = re.compile(r"[^A-Za-z0-9._-]+")
_KIND_ORDER = {"renamed": 0, "replaced": 1, "deprecated": 2, "kwarg-renamed": 3, "removed": 4}


@dataclass
class Change:
    """Findings merged per (source, function): one API change with all its provenance lines."""
    kind: str
    source: str
    target: str | None
    function: str | None
    confidence: float
    lines: list[int] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    patterns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "source": self.source, "target": self.target, "function": self.function,
                "confidence": self.confidence, "lines": self.lines, "texts": self.texts,
                "patterns": self.patterns}


def qualify(name: str, package: str | None) -> str:
    """``Session.get`` -> ``pkg.Session.get`` unless already package-qualified or a foreign module path."""
    if not package or name == package or name.startswith(package + "."):
        return name
    first = name.split(".", 1)[0]
    if "." in name and first[:1].islower():
        return name  # e.g. httpx.get: already a module path
    return f"{package}.{name}"


def _parent(name: str) -> str:
    return name.rpartition(".")[0]


def _last(name: str) -> str:
    return name.rpartition(".")[2]


def merge_findings(findings: list[Any], package: str | None, qualify_names: bool,
                   min_confidence: float) -> tuple[list[Change], list[str], list[dict[str, Any]]]:
    """Qualify, filter and merge findings into changes; returns (changes, warnings, dropped)."""
    changes: dict[tuple[str, str | None], Change] = {}
    warnings: list[str] = []
    dropped: list[dict[str, Any]] = []
    q = (lambda n: qualify(n, package)) if qualify_names else (lambda n: n)
    for f in findings:
        if f.confidence < min_confidence:
            dropped.append({"line": f.line, "source": f.source, "target": f.target,
                            "confidence": f.confidence, "reason": "below min_confidence"})
            continue
        kwarg = f.kind == "kwarg-renamed"
        source = f.source if kwarg else q(f.source)
        target = f.target if kwarg or f.target is None else q(f.target)
        function = q(f.function) if f.function else None
        key = (source, function if kwarg else None)
        ch = changes.get(key)
        if ch is None:
            changes[key] = Change(f.kind, source, target, function, f.confidence, [f.line], [f.text], [f.pattern])
            continue
        if target and ch.target and target != ch.target:
            warnings.append(f"line {f.line}: {source} -> {target} conflicts with {source} -> {ch.target} "
                            f"(line {ch.lines[0]}); kept the first")
        elif target and not ch.target:
            ch.target, ch.kind = target, f.kind
        ch.confidence = max(ch.confidence, f.confidence)
        if f.line not in ch.lines:
            ch.lines.append(f.line)
            ch.texts.append(f.text)
        if f.pattern not in ch.patterns:
            ch.patterns.append(f.pattern)
    ordered = sorted(changes.values(), key=lambda c: (c.target is None, _KIND_ORDER.get(c.kind, 9), c.lines[0]))
    return ordered, warnings, dropped


def _prov(notes: str, ch: Change) -> dict[str, Any]:
    return {"file": notes, "lines": list(ch.lines)}


def pair_rules(ch: Change, notes: str, method_rules: bool) -> list[dict[str, Any]]:
    """Line/import rules for an API pair ``source -> target``."""
    src, tgt = ch.source, ch.target or ""
    prov = _prov(notes, ch)
    where = f"notes line {', '.join(map(str, ch.lines))}"
    rules: list[dict[str, Any]] = [{
        "scope": "line", "match": rf"(?<![\w.]){re.escape(src)}\b", "replace": tgt,
        "note": f"{src} -> {tgt} ({ch.kind}, {where})", "provenance": prov,
    }]
    old, new = _last(src), _last(tgt)
    module = _parent(src)
    if module and module == _parent(tgt) and old != new and module[:1].islower():
        head = rf"(from\s+{re.escape(module)}\s+import\b[\s\S]*?)(?<![\w.]){re.escape(old)}"
        rules.append({"scope": "import", "match": head + r"(\s+as\s+\w+)", "replace": rf"\g<1>{new}\g<2>",
                      "note": f"from {module} import {old} as X -> {new} as X ({where})", "provenance": prov})
        rules.append({"scope": "import", "match": head + r"\b(?!\s+as\b)", "replace": rf"\g<1>{new} as {old}",
                      "note": f"from {module} import {old} -> {new} as {old} ({where})", "provenance": prov})
    owner = _last(module) if module else ""
    if method_rules and old != new and owner[:1].isupper() and _parent(tgt) and _last(_parent(tgt))[:1].isupper():
        rules.append({"scope": "line", "match": rf"\.{re.escape(old)}(?=\s*\()", "replace": f".{new}",
                      "note": f"method {owner}.{old}() -> .{new}() on instances; review the receiver ({where})",
                      "provenance": prov})
    return rules


def kwarg_rule(ch: Change, notes: str) -> dict[str, Any]:
    """Rewrite ``old=`` to ``new=`` inside calls (of ``ch.function`` when known)."""
    old, new = re.escape(ch.source), ch.target or ""
    where = f"notes line {', '.join(map(str, ch.lines))}"
    if ch.function:
        fn = re.escape(_last(ch.function))
        return {"scope": "line", "match": rf"(\b{fn}\([^)\n]*?)(?<![\w.]){old}(\s*)=(?!=)",
                "replace": rf"\g<1>{new}\g<2>=", "note": f"{ch.function}({ch.source}=) -> {new}= ({where})",
                "provenance": _prov(notes, ch)}
    return {"scope": "line", "match": rf"([(,]\s*){old}(\s*)=(?!=)", "replace": rf"\g<1>{new}\g<2>=",
            "note": f"keyword argument {ch.source}= -> {new}= in any call; review ({where})",
            "provenance": _prov(notes, ch)}


def _check_rules(rules: list[dict[str, Any]]) -> None:
    for r in rules:
        try:
            re.compile(r["match"], re.MULTILINE)
        except re.error as e:  # names are escaped, so this is a bug guard
            raise RuntimeError(f"generated an invalid rule regex {r['match']!r}: {e}") from e


def _slug(text: str) -> str:
    s = _SPEC_ID_BAD.sub("-", text).strip("-._") or "notes"
    return s[:64].rstrip("-._") or "notes"


def _queries(changes: list[Change], package: str | None, limit: int) -> list[str]:
    out: list[str] = []
    for ch in changes:
        if ch.kind == "kwarg-renamed":
            fn = ch.function or "a function"
            out.append(f"{fn} called with keyword argument {ch.source}=")
        elif ch.target:
            out.append(f"call or reference to {ch.source} ({ch.kind}, use {ch.target} instead)")
        else:
            out.append(f"use of {ch.source}, which was {ch.kind} without a replacement")
    if package:
        out.append(f"import {package} or from {package} import ...")
    return list(dict.fromkeys(out))[:limit]


def _description(changes: list[Change], notes: str, package: str | None) -> str:
    head = f"Drafted by spec-from-notes from {notes}" + (f" for package {package}" if package else "") + "."
    parts = [head]
    for ch in changes:
        lines = ", ".join(map(str, ch.lines))
        if ch.kind == "kwarg-renamed":
            parts.append(f"Keyword argument {ch.source}= of {ch.function or 'some calls'} becomes {ch.target}= "
                         f"(line {lines}).")
        elif ch.target:
            parts.append(f"{ch.source} is {ch.kind}; use {ch.target} (line {lines}).")
        else:
            parts.append(f"{ch.source} is {ch.kind} with no replacement named; its call sites must be "
                         f"reviewed by hand (line {lines}).")
    return " ".join(parts)


def build_spec(changes: list[Change], *, notes: str, package: str | None, spec_id: str | None,
               title: str | None, method_rules: bool, max_queries: int) -> tuple[dict[str, Any], list[str]]:
    """The draft MigrationSpec dict (plus ``x_provenance``) and spec-level warnings."""
    warnings: list[str] = []
    pairs = [c for c in changes if c.target and c.kind != "kwarg-renamed"]
    kwargs = [c for c in changes if c.kind == "kwarg-renamed"]
    removed = [c for c in changes if not c.target]
    source_api: list[str] = []
    target_api: list[str] = []
    for c in pairs:
        if c.source not in source_api:
            source_api.append(c.source)
            target_api.append(c.target or "")
    for c in kwargs:
        if c.function and c.function not in source_api:
            source_api.append(c.function)
            target_api.append(c.function)
    rules: list[dict[str, Any]] = []
    for c in pairs:
        rules.extend(pair_rules(c, notes, method_rules))
    rules.extend(kwarg_rule(c, notes) for c in kwargs)
    _check_rules(rules)
    source_api.extend(c.source for c in removed if c.source not in source_api)
    if changes and not target_api:
        warnings.append("no replacement API was found: `ariadne plan` needs a non-empty target_api; "
                        "edit the draft before using it")
    stem = Path(notes).stem if notes != "<stdin>" else "notes"
    spec = {
        "id": _slug(spec_id or f"{package or stem}-notes-migration"),
        "title": title or f"Migrate {package or 'code'} away from APIs changed in {Path(notes).name}",
        "description": _description(changes, notes, package),
        "source_api": source_api,
        "target_api": target_api,
        "rules": rules,
        "queries": _queries(changes, package, max_queries),
    }
    return spec, warnings


def _read_notes(path: str, max_bytes: int) -> tuple[str, str]:
    """(text, display name); ``-`` reads stdin."""
    if path == "-":
        text = sys.stdin.read()
        name = "<stdin>"
    else:
        p = Path(path).expanduser()
        if not p.is_file():
            raise ValueError(f"notes file not found: {p}")
        if p.stat().st_size > max_bytes:
            raise ValueError(f"notes file {p} is larger than {max_bytes} bytes (features.spec-from-notes.max_bytes)")
        text = p.read_bytes().decode("utf-8", errors="replace")
        name = p.name
    if len(text.encode("utf-8", errors="replace")) > max_bytes:
        raise ValueError(f"notes are larger than {max_bytes} bytes")
    return text, name


def _write_out(out: Path, doc: dict[str, Any], force: bool) -> None:
    if out.exists() and not force:
        raise ValueError(f"{out} exists; pass --force to overwrite it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _redacted(changes: list[Change]) -> list[dict[str, Any]]:
    from ariadne.guard.policy import redact

    return [{**c.to_dict(), "texts": [redact(t) for t in c.texts]} for c in changes]


def draft(text: str, notes_name: str, *, package: str | None = None, section: str | None = None,
          spec_id: str | None = None, title: str | None = None, include_code: bool = False,
          qualify_names: bool = True, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Parse ``text`` and return ``{"spec", "changes", "warnings", "dropped", "stats"}``."""
    from ariadne.features._spec_from_notes_parse import is_identifier, parse_notes

    opts = {**DEFAULTS, **(options or {})}
    if package and not is_identifier(package):
        raise ValueError(f"--package {package!r} is not a (dotted) Python module name")
    findings = parse_notes(text, section=section, include_code=include_code,
                           snippet_chars=int(opts["snippet_chars"]))
    changes, warnings, dropped = merge_findings(findings, package, qualify_names, float(opts["min_confidence"]))
    spec, spec_warnings = build_spec(changes, notes=notes_name, package=package, spec_id=spec_id, title=title,
                                     method_rules=bool(opts["method_rules"]), max_queries=int(opts["max_queries"]))
    by_kind: dict[str, int] = {}
    for c in changes:
        by_kind[c.kind] = by_kind.get(c.kind, 0) + 1
    return {
        "spec": spec,
        "changes": _redacted(changes),
        "warnings": warnings + spec_warnings,
        "dropped": dropped,
        "stats": {"n_findings": len(findings), "n_changes": len(changes), "by_kind": by_kind,
                  "n_rules": len(spec["rules"]), "n_queries": len(spec["queries"])},
    }


def cmd_spec_from_notes(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    if args.min_confidence is not None:
        opts["min_confidence"] = args.min_confidence
    text, name = _read_notes(args.notes, int(opts["max_bytes"]))
    result = draft(text, name, package=args.package, section=args.section, spec_id=args.id, title=args.title,
                   include_code=args.include_code, qualify_names=not args.no_qualify, options=opts)
    if args.out:
        out = args.out.expanduser()
        _write_out(out, {**result["spec"], "x_provenance": {"generated_by": "ariadne spec-from-notes",
                                                            "notes": name, "changes": result["changes"],
                                                            "warnings": result["warnings"]}}, args.force)
        result["out"] = str(out.resolve())
    _emit(result)
    return 0 if result["stats"]["n_changes"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("spec-from-notes", help="draft a migration spec from release notes / CHANGELOG / deprecations")
    p.add_argument("--notes", required=True, help="notes file (markdown or rst); '-' reads stdin")
    p.add_argument("--package", default=None, help="package the notes describe; qualifies relative names")
    p.add_argument("--section", default=None, metavar="REGEX",
                   help="only use text under headings matching REGEX (e.g. '^3\\.0')")
    p.add_argument("--id", default=None, help="spec id (default: <package>-notes-migration)")
    p.add_argument("--title", default=None, help="spec title")
    p.add_argument("--min-confidence", type=float, default=None, help="drop findings below this (default 0.5)")
    p.add_argument("--include-code", action="store_true", help="also scan fenced / literal code blocks")
    p.add_argument("--no-qualify", action="store_true", help="keep names exactly as written in the notes")
    p.add_argument("--out", type=Path, default=None, help="write the draft spec JSON here")
    p.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_spec_from_notes)
