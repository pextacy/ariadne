"""JSON Schemas (draft 2020-12) for Ariadne's files, and a built-in validator for them.

Usage::

    python -m ariadne schema --kind spec                    # schema for a MigrationSpec file
    python -m ariadne schema                                # all four schemas, keyed by kind
    python -m ariadne schema --kind plan --out plan.schema.json
    python -m ariadne schema --validate specs/requests-to-httpx.json --kind spec
    python -m ariadne schema --validate runs/R/plan.json runs/R/sites.json runs/R/report.json  # kind guessed

Kinds: ``spec`` (MigrationSpec JSON), ``plan`` (``plan.json``), ``sites`` (``sites.json``) and
``report`` (``report.json``). The object schemas are derived from the dataclasses in
``ariadne/core/types.py`` by introspection: field types become ``type``/``items``/``enum`` (``Literal``)
/ ``anyOf`` with ``null`` (``X | None``), fields without a default are ``required``, nested dataclasses
are ``$ref``s into ``$defs`` and each field's trailing source comment becomes its ``description``.
Hand-tuned constraints are layered on top: the spec id pattern the pipeline enforces, non-empty
title/description/source_api, rule scopes, batch ids ``bNN``, line numbers >= 1, risk scores in
[0, 1]. Extra properties stay allowed, since producers add diagnostics (e.g. ``test_result`` keys).

``--validate`` checks each file with a small built-in validator (``type``, ``required``, ``properties``,
``items``, ``enum``, ``pattern`` and a few more; see ``_json_schemas_validate``) and reports every error
with a JSON pointer into the file. Exit codes: 0 valid; 1 a file is invalid; 2 bad input (unreadable
file, not JSON, unknown kind).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import inspect
import json
import re
import types
import typing
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "schema",
    "summary": "emit JSON Schema (2020-12) for MigrationSpec, plan.json, sites.json and report.json, derived "
               "from core/types.py; --validate files with JSON-pointer errors",
    "commands": ["schema"],
}

DRAFT = "https://json-schema.org/draft/2020-12/schema"
KINDS = ("spec", "plan", "sites", "report")
_COMMENT = re.compile(r"^\s+(\w+)\s*:[^#]*#\s*(.+?)\s*$")
_SIMPLE = {str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null"}


def field_comments(cls: type) -> dict[str, str]:
    """Trailing ``# comment`` of each field line in the dataclass source (empty if unavailable)."""
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError):
        return {}
    names = {f.name for f in dataclasses.fields(cls)}
    out = {}
    for line in source.splitlines():
        m = _COMMENT.match(line)
        if m and m.group(1) in names:
            out[m.group(1)] = m.group(2)
    return out


def type_schema(tp: Any, defs: dict[str, Any]) -> dict[str, Any]:
    """The schema for one Python type annotation; dataclasses are added to ``defs``."""
    if tp is Any:
        return {}
    if tp in _SIMPLE:
        return {"type": _SIMPLE[tp]}
    if dataclasses.is_dataclass(tp):
        add_dataclass(tp, defs)
        return {"$ref": f"#/$defs/{tp.__name__}"}
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is typing.Literal:
        kinds = {_SIMPLE[type(a)] for a in args}
        return {"type": kinds.pop(), "enum": list(args)} if len(kinds) == 1 else {"enum": list(args)}
    if origin in (types.UnionType, typing.Union):
        members = [type_schema(a, defs) for a in args]
        simple = [m["type"] for m in members if set(m) == {"type"} and isinstance(m["type"], str)]
        return {"type": simple} if len(simple) == len(members) else {"anyOf": members}
    if origin is list:
        return {"type": "array", "items": type_schema(args[0], defs)} if args else {"type": "array"}
    if origin is dict:
        value = type_schema(args[1], defs) if len(args) == 2 else {}
        return {"type": "object", **({"additionalProperties": value} if value else {})}
    raise TypeError(f"no JSON Schema mapping for annotation {tp!r}")


def _has_default(f: dataclasses.Field) -> bool:
    return f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING


def add_dataclass(cls: type, defs: dict[str, Any]) -> None:
    """Add ``cls`` (and the dataclasses it nests) to ``defs`` under its class name."""
    if cls.__name__ in defs:
        return
    defs[cls.__name__] = {}  # placeholder: guards against recursion
    hints = typing.get_type_hints(cls)
    comments = field_comments(cls)
    props: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        prop = type_schema(hints[f.name], defs)
        if f.name in comments:
            prop = {**prop, "description": comments[f.name]}
        if f.default is not dataclasses.MISSING and isinstance(f.default, (str, int, float, bool, type(None))):
            prop = {**prop, "default": f.default}
        props[f.name] = prop
    doc = (inspect.getdoc(cls) or "").split("\n\n")[0].strip()
    schema: dict[str, Any] = {"type": "object", "title": cls.__name__}
    if doc and not doc.startswith(cls.__name__ + "("):
        schema["description"] = doc
    schema["required"] = [f.name for f in dataclasses.fields(cls) if not _has_default(f)]
    schema["properties"] = props
    defs[cls.__name__] = schema


def _spec_id_pattern() -> str:
    from ariadne.pipeline import _SPEC_ID

    return _SPEC_ID.pattern


def _prop(defs: dict[str, Any], cls: str, name: str, **kw: Any) -> None:
    if cls in defs:
        defs[cls]["properties"][name].update(kw)


_RULE = {
    "type": "object", "title": "Rule",
    "description": "A mechanical rewrite hint; 'keep' rules only name files, the others need match/replace.",
    "properties": {
        "scope": {"type": "string", "enum": ["line", "import", "file", "keep"], "default": "line"},
        "match": {"type": "string", "description": "regular expression"},
        "replace": {"type": "string", "description": "re.sub template"},
        "file_match": {"type": "string", "description": "regex on the repo-relative path"},
        "note": {"type": "string"},
    },
}


def _tune(defs: dict[str, Any]) -> None:
    """Constraints the dataclasses cannot express (all enforced or assumed by the pipeline)."""
    nonempty = {"type": "string", "minLength": 1}
    if "MigrationSpec" in defs:
        _prop(defs, "MigrationSpec", "id", pattern=_spec_id_pattern())
        _prop(defs, "MigrationSpec", "title", minLength=1)
        _prop(defs, "MigrationSpec", "description", minLength=1)
        _prop(defs, "MigrationSpec", "source_api", minItems=1, items=nonempty)
        _prop(defs, "MigrationSpec", "target_api", minItems=1, items=nonempty)
        _prop(defs, "MigrationSpec", "rules", items={"$ref": "#/$defs/Rule"})
        defs["Rule"] = copy.deepcopy(_RULE)
    for cls, names in (("Site", ("line",)), ("Edit", ("start_line", "end_line"))):
        for name in names:
            _prop(defs, cls, name, minimum=1)
    _prop(defs, "Site", "path", minLength=1)
    _prop(defs, "Site", "risk_score", minimum=0, maximum=1)
    _prop(defs, "Site", "id", pattern=r"#\d+$")
    _prop(defs, "Edit", "path", minLength=1)
    _prop(defs, "Batch", "id", pattern=r"^b\d+$")
    _prop(defs, "Batch", "site_ids", items=nonempty)
    _prop(defs, "Plan", "planner", minLength=1)


def _defs(*classes: type) -> dict[str, Any]:
    defs: dict[str, Any] = {}
    for cls in classes:
        add_dataclass(cls, defs)
    _tune(defs)
    return defs


def _wrap(kind: str, title: str, body: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    return {"$schema": DRAFT, "$id": f"urn:ariadne:schema:{kind}", "title": title, **body, "$defs": defs}


def _report_body() -> dict[str, Any]:
    counts = {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}}
    risk_row = {"type": "object", "required": ["sites"],
                "properties": {"sites": {"type": "integer", "minimum": 0},
                               "tags": counts}}
    return {
        "type": "object",
        "description": "report.json written by the report stage (ariadne/report/report.py).",
        "required": ["spec", "planner", "summary", "batches", "sites"],
        "properties": {
            "generated_at": {"type": "string"},
            "spec": {"$ref": "#/$defs/MigrationSpec"},
            "planner": {"type": "string", "minLength": 1},
            "plan_notes": {"type": "string"},
            "summary": {
                "type": "object", "required": ["n_sites", "site_status", "n_batches"],
                "properties": {"n_sites": {"type": "integer", "minimum": 0},
                               "n_files": {"type": "integer", "minimum": 0},
                               "n_batches": {"type": "integer", "minimum": 0},
                               "site_status": counts, "batch_status": counts,
                               "sie_mode": {"type": "string", "enum": ["live", "offline", "mixed", "unused"]}},
            },
            "capabilities": {"type": "array", "items": {"type": "object", "required": ["capability", "mode"]}},
            "risk_table": {"type": "object", "properties": {lv: risk_row for lv in ("low", "medium", "high")}},
            "batches": {"type": "array", "items": {"$ref": "#/$defs/Batch"}},
            "site_batch": {"type": "object", "additionalProperties": {"type": "string", "pattern": r"^b\d+$"}},
            "sites": {"type": "array", "items": {"$ref": "#/$defs/Site"}},
            "guard_blocks": {"type": "array", "items": {"type": "object", "required": ["kind"]}},
            "limitations": {"type": "array", "items": {"type": "string"}},
        },
    }


def build_schema(kind: str) -> dict[str, Any]:
    """The JSON Schema for one file kind."""
    from ariadne.core.types import Batch, MigrationSpec, Plan, Site

    if kind == "spec":
        defs = _defs(MigrationSpec)
        body = copy.deepcopy(defs.pop("MigrationSpec"))
        body["required"] = ["id", "title", "description", "source_api", "target_api"]  # pipeline.load_spec
        return _wrap(kind, "Ariadne MigrationSpec", body, defs)
    if kind == "plan":
        return _wrap(kind, "Ariadne plan.json", {"$ref": "#/$defs/Plan"}, _defs(Plan))
    if kind == "sites":
        return _wrap(kind, "Ariadne sites.json", {"type": "array", "items": {"$ref": "#/$defs/Site"}}, _defs(Site))
    if kind == "report":
        return _wrap(kind, "Ariadne report.json", _report_body(), _defs(MigrationSpec, Batch, Site))
    raise ValueError(f"unknown schema kind {kind!r}; choose from {', '.join(KINDS)}")


def guess_kind(doc: Any) -> str:
    """The most likely kind of a parsed file (raises ValueError if none fits)."""
    if isinstance(doc, list):
        return "sites"
    if isinstance(doc, dict):
        if "batches" in doc and "sites" in doc and "summary" in doc:
            return "report"
        if "batches" in doc:
            return "plan"
        if "source_api" in doc:
            return "spec"
    raise ValueError("cannot guess the kind of this file; pass --kind")


def _load(path: Path) -> Any:
    if not path.is_file():
        raise OSError(f"file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e


def validate_file(path: Path, kind: str | None, max_errors: int = 200) -> dict[str, Any]:
    """Validation result for one file: kind, valid, error count and pointer-located errors."""
    from ariadne.features._json_schemas_validate import Validator
    from ariadne.guard.policy import redact

    doc = _load(path)
    kind = kind or guess_kind(doc)
    errors = Validator(build_schema(kind), max_errors=max_errors).errors(doc)
    return {"file": str(path), "kind": kind, "valid": not errors, "n_errors": len(errors),
            "errors": [{"pointer": e.pointer or "/", "message": redact(e.message)} for e in errors]}


def cmd_schema(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    if args.validate:
        if args.out is not None:
            raise ValueError("--out writes a schema; it cannot be combined with --validate")
        results = [validate_file(p, args.kind, args.max_errors) for p in args.validate]
        ok = all(r["valid"] for r in results)
        _emit({"valid": ok, "n_files": len(results), "n_invalid": sum(not r["valid"] for r in results),
               "files": results})
        return 0 if ok else 1
    doc = build_schema(args.kind) if args.kind else {k: build_schema(k) for k in KINDS}
    text = json.dumps(doc, indent=2) + "\n"
    if args.out is None:
        print(text, end="")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    _emit({"out": str(args.out.resolve()), "kinds": [args.kind] if args.kind else list(KINDS)})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("schema", help="emit JSON Schema for spec/plan/sites/report files, or --validate files "
                                      "against them (exit 1 on invalid)")
    p.add_argument("--kind", choices=KINDS, default=None,
                   help="which schema (default: all when emitting; guessed per file when validating)")
    p.add_argument("--validate", nargs="+", type=Path, metavar="FILE", help="validate these JSON files")
    p.add_argument("--max-errors", type=int, default=200, help="errors reported per file (default 200)")
    p.add_argument("--out", type=Path, default=None, help="write the schema here (default: stdout)")
    p.set_defaults(func=cmd_schema)
