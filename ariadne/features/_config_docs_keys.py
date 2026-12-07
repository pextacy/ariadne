"""Discover every config key Ariadne knows (private helper of ``config-docs`` and ``feature-info``).

Core keys come from the ``config validate`` schema (:data:`_config_tools_schema.SCHEMA`) plus
whatever config/ariadne.json sets; feature keys come from each feature module's ``DEFAULTS``.

A feature's config section is the name it passes to ``feature_config(cfg, <name>, DEFAULTS)``.
That is usually ``FEATURE["name"]``, but a few modules use another literal (``run_cost``,
``residue``), so the section is read from the module source with ``ast``: every
``feature_config`` call whose defaults argument is the module's own ``DEFAULTS`` contributes its
name. Modules with ``DEFAULTS`` but no such call fall back to ``FEATURE["name"]``.
"""
from __future__ import annotations

import ast
import inspect
import math
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

MISSING = object()


@dataclass
class FeatureKeys:
    """The DEFAULTS of one feature module and the config section(s) it reads them from."""

    module: str
    feature: str
    sections: list[str]
    defaults: dict[str, Any]
    section_source: str = "feature-name"   # "feature_config" when read from the source
    notes: list[str] = field(default_factory=list)


def type_name(value: Any) -> str:
    """JSON-ish type of a default: ``bool``, ``int``, ``number``, ``str``, ``list[str]``, ``object`` ..."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "str"
    if isinstance(value, (list, tuple, set, frozenset)):
        inner = sorted({type_name(v) for v in value})
        return f"list[{'|'.join(inner)}]" if inner else "list"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def jsonable(value: Any) -> Any:
    """``value`` with tuples/sets turned into lists (sets sorted) and unknown objects, NaN and
    infinities into their repr, so the result is strict JSON (``math.inf`` -> ``"inf"``)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((jsonable(v) for v in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _is_defaults_arg(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "DEFAULTS"


def _section_arg(node: ast.AST, feature_name: str) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    # FEATURE["name"]
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "FEATURE"
            and isinstance(node.slice, ast.Constant) and node.slice.value == "name"):
        return feature_name
    return None


def sections_from_source(source: str, feature_name: str) -> list[str]:
    """Config section names used with the module's own DEFAULTS in ``feature_config`` calls."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    own: list[str] = []
    loose: list[str] = []   # calls with no / inline defaults that merge DEFAULTS by hand (run_cost)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
        if name != "feature_config" or len(node.args) < 2:
            continue
        defaults = node.args[2] if len(node.args) >= 3 else next(
            (k.value for k in node.keywords if k.arg == "defaults"), None)
        sec = _section_arg(node.args[1], feature_name)
        if not sec:
            continue
        if defaults is not None and _is_defaults_arg(defaults):
            bucket = own
        elif defaults is None or isinstance(defaults, ast.Dict):
            bucket = loose
        else:
            continue
        if sec not in bucket:
            bucket.append(sec)
    return own or loose


def module_source(mod: ModuleType) -> str:
    try:
        return inspect.getsource(mod)
    except (OSError, TypeError):
        return ""


def feature_keys(module_name: str, mod: ModuleType) -> FeatureKeys | None:
    """The :class:`FeatureKeys` of a loaded feature module, or None when it has no dict DEFAULTS."""
    defaults = getattr(mod, "DEFAULTS", None)
    if not isinstance(defaults, dict):
        return None
    fname = str(mod.FEATURE.get("name") or module_name)
    sections = sections_from_source(module_source(mod), fname)
    fk = FeatureKeys(module=module_name, feature=fname, sections=sections or [fname], defaults=dict(defaults),
                     section_source="feature_config" if sections else "feature-name")
    if sections and fname not in sections:
        fk.notes.append(f"reads features.{sections[0]} (not features.{fname})")
    return fk


def all_feature_keys(mods: dict[str, ModuleType] | None = None) -> list[FeatureKeys]:
    """FeatureKeys of every loaded feature with DEFAULTS, sorted by section name."""
    if mods is None:
        from ariadne.features import discover

        mods, _ = discover()
    out = [fk for name, mod in mods.items() if (fk := feature_keys(name, mod)) is not None]
    return sorted(out, key=lambda f: (f.sections[0], f.module))


def core_fields() -> dict[str, dict[str, Any]]:
    """``{section: {key: Field}}`` from the ``config validate`` schema."""
    from ariadne.features._config_tools_schema import SCHEMA

    return SCHEMA


def describe_field(f: Any) -> dict[str, Any]:
    """Type/choices/range of a schema Field as plain data."""
    out: dict[str, Any] = {"type": f.kind}
    if f.choices:
        out["choices"] = list(f.choices)
    rng = []
    if f.lo is not None:
        rng.append(f"{'>' if f.lo_open else '>='} {f.lo:g}")
    if f.hi is not None:
        rng.append(f"<= {f.hi:g}")
    if rng:
        out["range"] = ", ".join(rng)
    if f.nullable:
        out["nullable"] = True
    return out
