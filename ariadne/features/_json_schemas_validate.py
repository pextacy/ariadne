"""A small JSON Schema (draft 2020-12 subset) validator with JSON-pointer error locations.

Supported keywords: ``$ref`` (local ``#/$defs/...`` and ``#``), ``type`` (string or list),
``enum``, ``const``, ``required``, ``properties``, ``additionalProperties`` (bool or schema),
``items``, ``minItems``, ``pattern``, ``minLength``, ``minimum``, ``maximum`` and ``anyOf``. Any other
keyword is ignored, as the spec says unknown keywords must be. Stdlib only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and v.is_integer()),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


@dataclass
class SchemaError:
    pointer: str   # RFC 6901 JSON pointer into the instance ("" is the root)
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"pointer": self.pointer or "/", "message": self.message}


def pointer_token(key: str | int) -> str:
    """One escaped JSON-pointer reference token."""
    return str(key).replace("~", "~0").replace("/", "~1")


def _resolve(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        raise ValueError(f"only local $ref is supported, got {ref!r}")
    node: Any = root
    for tok in ref[2:].split("/"):
        tok = tok.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or tok not in node:
            raise ValueError(f"unresolvable $ref {ref!r}")
        node = node[tok]
    return node


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


class Validator:
    """Validate instances against one root schema."""

    def __init__(self, schema: dict[str, Any], max_errors: int = 200) -> None:
        self.root = schema
        self.max_errors = max(1, max_errors)  # 0 would stop at once and report every instance as valid

    def errors(self, instance: Any) -> list[SchemaError]:
        out: list[SchemaError] = []
        self._check(instance, self.root, "", out)
        return out[: self.max_errors]

    def is_valid(self, instance: Any) -> bool:
        return not self.errors(instance)

    def _check(self, value: Any, schema: dict[str, Any] | bool, ptr: str, out: list[SchemaError]) -> None:
        if len(out) >= self.max_errors or schema is True:
            return
        if schema is False:
            out.append(SchemaError(ptr, "no value is allowed here"))
            return
        if "$ref" in schema:
            self._check(value, _resolve(schema["$ref"], self.root), ptr, out)
        if "anyOf" in schema and not any(not self._sub_errors(value, s, ptr) for s in schema["anyOf"]):
            out.append(SchemaError(ptr, f"{_short(value)} matches none of the allowed alternatives"))
            return
        if not self._type_ok(value, schema, ptr, out):
            return
        if "enum" in schema and value not in schema["enum"]:
            out.append(SchemaError(ptr, f"{_short(value)} is not one of {schema['enum']}"))
        if "const" in schema and value != schema["const"]:
            out.append(SchemaError(ptr, f"{_short(value)} must equal {schema['const']!r}"))
        if isinstance(value, str):
            self._string(value, schema, ptr, out)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            self._number(value, schema, ptr, out)
        elif isinstance(value, dict):
            self._object(value, schema, ptr, out)
        elif isinstance(value, list):
            self._array(value, schema, ptr, out)

    def _sub_errors(self, value: Any, schema: dict[str, Any], ptr: str) -> list[SchemaError]:
        sub: list[SchemaError] = []
        self._check(value, schema, ptr, sub)
        return sub

    def _type_ok(self, value: Any, schema: dict[str, Any], ptr: str, out: list[SchemaError]) -> bool:
        want = schema.get("type")
        if want is None:
            return True
        names = [want] if isinstance(want, str) else list(want)
        if any(_TYPES[n](value) for n in names):
            return True
        out.append(SchemaError(ptr, f"expected {' or '.join(names)}, got {type(value).__name__} {_short(value)}"))
        return False

    def _string(self, value: str, schema: dict[str, Any], ptr: str, out: list[SchemaError]) -> None:
        if len(value) < schema.get("minLength", 0):
            out.append(SchemaError(ptr, f"string shorter than {schema['minLength']}"))
        if "pattern" in schema and not re.search(schema["pattern"], value):
            out.append(SchemaError(ptr, f"{_short(value)} does not match pattern {schema['pattern']!r}"))

    def _number(self, value: float, schema: dict[str, Any], ptr: str, out: list[SchemaError]) -> None:
        if "minimum" in schema and value < schema["minimum"]:
            out.append(SchemaError(ptr, f"{value} is less than the minimum {schema['minimum']}"))
        if "maximum" in schema and value > schema["maximum"]:
            out.append(SchemaError(ptr, f"{value} is greater than the maximum {schema['maximum']}"))

    def _object(self, value: dict[str, Any], schema: dict[str, Any], ptr: str, out: list[SchemaError]) -> None:
        for key in schema.get("required", []):
            if key not in value:
                out.append(SchemaError(ptr, f"missing required property {key!r}"))
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            child = f"{ptr}/{pointer_token(key)}"
            if key in props:
                self._check(item, props[key], child, out)
            elif extra is False:
                out.append(SchemaError(child, f"property {key!r} is not allowed"))
            elif isinstance(extra, dict):
                self._check(item, extra, child, out)

    def _array(self, value: list[Any], schema: dict[str, Any], ptr: str, out: list[SchemaError]) -> None:
        if len(value) < schema.get("minItems", 0):
            out.append(SchemaError(ptr, f"array has {len(value)} item(s); at least {schema['minItems']} required"))
        items = schema.get("items")
        if items is not None:
            for i, item in enumerate(value):
                self._check(item, items, f"{ptr}/{i}", out)
