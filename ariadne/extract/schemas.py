"""Extraction schemas and CODEOWNERS parsing.

``USAGE_SCHEMA`` and ``CONFIG_SCHEMA`` are the JSON schemas handed to SIE ``extract``
(``output_schema=``). ``normalize_usage`` / ``normalize_config`` coerce whatever the
model (or the offline fallback) returned into the exact typed shape, so downstream
stages never see a string ``"true"`` or a missing key.

CODEOWNERS parsing is pure Python and follows GitHub semantics: the file is looked up
in ``.github/``, the repo root, then ``docs/``; patterns use gitignore-style globs; the
last matching rule wins; a rule with no owners clears ownership.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

USAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "uses_deprecated": {
            "type": "boolean",
            "description": "True if the code uses one of the APIs being migrated away from.",
        },
        "api": {"type": "string", "description": "Fully qualified deprecated API used, e.g. requests.get."},
        "call": {"type": "string", "description": "The exact call or reference expression as written in the code."},
        "args": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Argument names or keyword arguments passed to the call.",
        },
        "line_hint": {"type": "integer", "description": "1-based line number of the usage within the snippet."},
        "context": {"type": "string", "description": "One sentence on what the code does with the API."},
    },
    "required": ["uses_deprecated", "api", "call", "args", "line_hint", "context"],
}

CONFIG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "mentions_deprecated": {
            "type": "boolean",
            "description": "True if the config declares, pins or configures a package being migrated away from.",
        },
        "package": {"type": "string", "description": "Package or module name referenced."},
        "version_spec": {"type": "string", "description": "Version constraint, e.g. '>=2.31,<3'; empty if none."},
        "setting": {"type": "string", "description": "Config key or section that references it."},
        "value": {"type": "string", "description": "Value assigned to that key."},
        "line_hint": {"type": "integer", "description": "1-based line number within the snippet."},
    },
    "required": ["mentions_deprecated", "package", "version_spec", "setting", "value", "line_hint"],
}

_TRUE = {"true", "yes", "y", "1", "t"}


def _as_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, str):
        return v.strip().lower() in _TRUE
    return False


def _as_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v)
    return str(v).strip()


def _as_int(v: Any) -> int:
    if isinstance(v, bool):
        return 0
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    if isinstance(v, str):
        m = re.search(r"-?\d+", v)
        return int(m.group()) if m else 0
    return 0


def _as_str_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [s.strip() for s in v.split(",") if s.strip()]
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return [str(v)]


def normalize_usage(data: dict[str, Any] | None) -> dict[str, Any]:
    """Coerce an extract result into the exact USAGE_SCHEMA shape (all keys present, typed)."""
    d = data or {}
    return {
        "uses_deprecated": _as_bool(d.get("uses_deprecated")),
        "api": _as_str(d.get("api")),
        "call": _as_str(d.get("call")),
        "args": _as_str_list(d.get("args")),
        "line_hint": _as_int(d.get("line_hint")),
        "context": _as_str(d.get("context")),
    }


def normalize_config(data: dict[str, Any] | None) -> dict[str, Any]:
    """Coerce an extract result into the exact CONFIG_SCHEMA shape (all keys present, typed)."""
    d = data or {}
    return {
        "mentions_deprecated": _as_bool(d.get("mentions_deprecated")),
        "package": _as_str(d.get("package")),
        "version_spec": _as_str(d.get("version_spec")),
        "setting": _as_str(d.get("setting")),
        "value": _as_str(d.get("value")),
        "line_hint": _as_int(d.get("line_hint")),
    }


CODEOWNERS_LOCATIONS: tuple[str, ...] = (".github/CODEOWNERS", "CODEOWNERS", "docs/CODEOWNERS")


@dataclass(frozen=True)
class OwnerRule:
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str]
    line: int

    def matches(self, path: str) -> bool:
        return self.regex.match(path) is not None


def _glob_to_regex(body: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(body):
        c = body[i]
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "\\" and i + 1 < len(body):
            out.append(re.escape(body[i + 1]))
            i += 2
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def compile_owner_pattern(pattern: str) -> re.Pattern[str]:
    """Translate one CODEOWNERS pattern to a regex over repo-relative posix paths.

    - a leading ``/`` or a ``/`` in the middle anchors the pattern to the repo root,
      otherwise it matches at any depth;
    - a trailing ``/`` matches only directory contents;
    - a pattern also matches everything below a directory it names, except when its
      last segment is a lone ``*`` (``docs/*`` covers ``docs/a.md`` but not ``docs/x/b.md``).
    """
    dir_only = pattern.endswith("/")
    stripped = pattern.strip("/")
    if not stripped:
        raise ValueError(f"empty CODEOWNERS pattern: {pattern!r}")
    anchored = pattern.startswith("/") or "/" in stripped
    prefix = "^" if anchored else "^(?:.*/)?"
    if dir_only:
        suffix = "/.*$"
    elif stripped.rsplit("/", 1)[-1] == "*":
        suffix = "$"
    else:
        suffix = "(?:/.*)?$"
    return re.compile(prefix + _glob_to_regex(stripped) + suffix)


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse CODEOWNERS text into ordered rules (file order; last match wins at lookup)."""
    rules: list[OwnerRule] = []
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # Inline comments: an unescaped " #" ends the rule.
        line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
        parts = line.split()
        pattern, owners = parts[0], tuple(parts[1:])
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        try:
            regex = compile_owner_pattern(pattern)
        except ValueError:  # GitHub ignores invalid lines (e.g. a bare "/")
            continue
        rules.append(OwnerRule(pattern=pattern, owners=owners, regex=regex, line=n))
    return rules


def owners_for(path: str, rules: list[OwnerRule]) -> list[str]:
    """Owners of a repo-relative posix path: the last matching rule wins (may be empty)."""
    p = path.lstrip("/")
    for rule in reversed(rules):
        if rule.matches(p):
            return list(rule.owners)
    return []


def find_codeowners_file(repo: Path) -> Path | None:
    """First CODEOWNERS file in GitHub's lookup order, or None."""
    for rel in CODEOWNERS_LOCATIONS:
        p = repo / rel
        if p.is_file():
            return p
    return None
