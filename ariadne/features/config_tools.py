"""Config utilities: inspect, query, validate and compare Ariadne configs. Never writes config files.

Usage::

    ariadne config show [--config PATH] [--set KEY=VALUE ...] [--section NAME] [--flat]
    ariadne config get sie.mode [--set ...] [--raw]
    ariadne config validate [--config PATH] [--set ...] [--strict]
    ariadne config diff OTHER.json [--base PATH] [--set ...] [--exit-code]

* ``show`` prints the effective config (``--config`` or config/ariadne.json, then ``--set``
  overrides) with secret-like values masked: keys named like key/token/secret/password/credential
  holding a string, URL user:password parts, and anything :func:`ariadne.guard.policy.redact` finds.
* ``get`` prints one dotted key (list items by index: ``guard.allow.0``); ``--raw`` prints the
  bare value for shell use. An unknown key is bad input (exit 2) and suggests close matches.
* ``validate`` checks types and allowed values of every known key (``sie.mode`` in
  auto/live/offline, numeric ranges for search/act/planner, guard regexes compile, allow entries are
  lists of strings, ``act.test_command`` is a non-empty argv the guard would allow, ...). Exit 1
  when it finds errors (with ``--strict`` also on warnings).
* ``diff`` compares OTHER (plus ``--set`` overrides) against the base config (default
  config/ariadne.json): added, removed and changed dotted keys, list items added/removed.
  ``--exit-code`` makes differences exit 1, like ``git diff --exit-code``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "config-tools",
    "summary": "config show/get/validate/diff: effective config with secrets masked, schema checks, diffs",
    "commands": ["config"],
}

MASK = "[MASKED]"
_SECRET_KEY_RE = re.compile(
    r"(^|[_\-.])(api[_-]?key|key|keys|token|tokens|secret|secrets|password|passwd|pwd|credentials?|"
    r"auth|authorization|private[_-]?key|access[_-]?key|session)($|[_\-.])", re.I)
_URL_USERINFO_RE = re.compile(r"^([a-z][a-z0-9+.-]*://)([^/@\s]+)@", re.I)
_MISSING = object()


def is_secret_key(key: str) -> bool:
    """True for config keys whose string value should never be printed."""
    return bool(_SECRET_KEY_RE.search(key))


def _mask_str(text: str) -> str:
    from ariadne.guard.policy import redact

    return redact(_URL_USERINFO_RE.sub(lambda m: f"{m.group(1)}{MASK}@", text))


def mask(value: Any, key: str = "", *, secret: bool = False) -> Any:
    """Deep copy of ``value`` with secret-like strings replaced (numbers/bools are kept: ``max_tokens``).

    Every string below a secret-like key is hidden, however deep: ``{"credentials": {"prod": "..."}}``.
    """
    secret = secret or is_secret_key(key)
    if isinstance(value, dict):
        return {k: mask(v, str(k), secret=secret) for k, v in value.items()}
    if isinstance(value, list):
        return [mask(v, key, secret=secret) for v in value]
    if isinstance(value, str):
        return MASK if value and secret else _mask_str(value)
    return value


def masked_keys(value: Any, prefix: str = "") -> list[str]:
    """Dotted keys whose value ``mask`` hides entirely because of the key name."""
    out: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            dotted = f"{prefix}.{k}" if prefix else str(k)
            if is_secret_key(str(k)) and isinstance(v, (str, list, dict)) and v:
                out.append(dotted)
            else:
                out += masked_keys(v, dotted)
    return out


def load_effective(path: Path | None, overrides: list[str] | None) -> dict[str, Any]:
    """Config file (default config/ariadne.json) with ``--set`` overrides applied; must be an object."""
    from ariadne.cli import apply_overrides
    from ariadne.core.config import load_config

    try:
        cfg = load_config(path)
    except json.JSONDecodeError as e:
        raise ValueError(f"config {path or 'config/ariadne.json'} is not valid JSON: {e}") from e
    if not isinstance(cfg, dict):
        raise ValueError(f"config {path or 'config/ariadne.json'} must be a JSON object, got {type(cfg).__name__}")
    return apply_overrides(cfg, overrides)


def source_name(path: Path | None) -> str:
    from ariadne.core.config import DEFAULT_CONFIG

    return str((path or DEFAULT_CONFIG).resolve())


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """``{"a": {"b": 1}}`` -> ``{"a.b": 1}``; lists and empty objects are leaves."""
    if isinstance(value, dict) and (value or not prefix):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: value}


def _child(node: Any, part: str) -> Any:
    if isinstance(node, dict):
        return node.get(part, _MISSING)
    if isinstance(node, list) and re.fullmatch(r"-?\d+", part):
        i = int(part)
        return node[i] if -len(node) <= i < len(node) else _MISSING
    return _MISSING


def get_key(cfg: dict[str, Any], dotted: str) -> Any:
    """Value at ``dotted`` (``a.b.0``); ValueError naming close matches when it does not exist."""
    parts = [p for p in dotted.strip().split(".") if p]
    if not parts:
        raise ValueError("config get expects a dotted key, e.g. sie.mode")
    node: Any = cfg
    for i, part in enumerate(parts):
        node = _child(node, part)
        if node is _MISSING:
            known = list(flatten(cfg)) + _section_keys(cfg)
            close = difflib.get_close_matches(dotted, known, n=3, cutoff=0.6)
            hint = f"; did you mean {', '.join(close)}?" if close else ""
            raise ValueError(f"no config key {'.'.join(parts[: i + 1])!r}{hint}")
    return node


def _section_keys(cfg: dict[str, Any], prefix: str = "") -> list[str]:
    out: list[str] = []
    for k, v in cfg.items():
        if isinstance(v, dict):
            dotted = f"{prefix}.{k}" if prefix else str(k)
            out += [dotted, *_section_keys(v, dotted)]
    return out


def masked_value(dotted: str, value: Any) -> Any:
    """``value`` as safe to print for key ``dotted``: anything textual under a secret-like key is hidden."""
    secret_path = any(is_secret_key(p) for p in dotted.split("."))
    if secret_path and isinstance(value, (str, list, dict)) and value:
        return MASK
    return mask(value, dotted.rsplit(".", 1)[-1])


def _list_delta(old: list[Any], new: list[Any]) -> dict[str, list[Any]]:
    dump = lambda x: json.dumps(x, sort_keys=True, default=str)  # noqa: E731 - hashable form of any item
    old_d, new_d = {dump(x) for x in old}, {dump(x) for x in new}
    return {"items_added": [x for x in new if dump(x) not in old_d],
            "items_removed": [x for x in old if dump(x) not in new_d]}


def diff_configs(base: dict[str, Any], other: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Added / removed / changed dotted keys of ``other`` relative to ``base`` (values masked)."""
    fb, fo = flatten(base), flatten(other)
    added = [{"key": k, "value": masked_value(k, fo[k])} for k in fo if k not in fb]
    removed = [{"key": k, "value": masked_value(k, fb[k])} for k in fb if k not in fo]
    changed: list[dict[str, Any]] = []
    for k in fb:
        if k not in fo or fb[k] == fo[k]:
            continue
        entry: dict[str, Any] = {"key": k, "base": masked_value(k, fb[k]), "other": masked_value(k, fo[k])}
        if isinstance(fb[k], list) and isinstance(fo[k], list):
            entry.update({name: masked_value(k, items) if items else []
                          for name, items in _list_delta(fb[k], fo[k]).items()})
        changed.append(entry)
    return {"added": added, "removed": removed, "changed": changed}


def _feature_names() -> list[str] | None:
    from ariadne.features import discover

    mods, _ = discover()
    names = sorted({str(m.FEATURE.get("name")) for m in mods.values()} | set(mods))
    return names or None


def cmd_show(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    cfg = load_effective(args.config, args.set)
    if args.section:
        if args.section not in cfg:
            raise ValueError(f"no config section {args.section!r}; sections: {sorted(cfg)}")
        cfg = {args.section: cfg[args.section]}
    body = mask(cfg)
    _emit({
        "source": source_name(args.config),
        "overrides": [item.partition("=")[0].strip() for item in args.set or []],
        "masked": masked_keys(cfg),
        "config": flatten(body) if args.flat else body,
    })
    return 0


def cmd_get(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    cfg = load_effective(args.config, args.set)
    value = get_key(cfg, args.key)
    shown = masked_value(args.key, value)
    if args.raw:
        print(shown if isinstance(shown, str) else json.dumps(shown, default=str))
    else:
        _emit({"key": args.key, "value": shown, "type": type(value).__name__})
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    from ariadne.features._config_tools_schema import ERROR, validate

    cfg = load_effective(args.config, args.set)
    issues = validate(cfg, _feature_names())
    errors = [i.to_dict() for i in issues if i.level == ERROR]
    warnings = [i.to_dict() for i in issues if i.level != ERROR]
    ok = not errors and not (args.strict and warnings)
    _emit({"source": source_name(args.config), "ok": ok, "strict": args.strict,
           "n_errors": len(errors), "n_warnings": len(warnings), "errors": errors, "warnings": warnings})
    return 0 if ok else 1


def cmd_diff(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    if not args.other.is_file():
        raise ValueError(f"config diff: {args.other} is not a file")
    base = load_effective(args.base, None)
    other = load_effective(args.other, args.set)
    delta = diff_configs(base, other)
    n = sum(len(v) for v in delta.values())
    _emit({"base": source_name(args.base), "other": str(args.other.resolve()),
           "identical": n == 0, "n_changes": n, **delta})
    return 1 if args.exit_code and n else 0


def _config_args(p: argparse.ArgumentParser, *, config: bool = True) -> None:
    if config:
        p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. --set act.batch_size=3 (VALUE parsed as JSON; repeatable)")


def register(sub: Any) -> None:
    """Add ``config`` with its ``show|get|validate|diff`` subcommands."""
    p = sub.add_parser("config", help="inspect, query, validate and diff the config (read-only)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    csub = p.add_subparsers(dest="config_command", required=True)

    s = csub.add_parser("show", help="effective config after --set overrides, secrets masked")
    _config_args(s)
    s.add_argument("--section", default=None, help="only this top-level section, e.g. guard")
    s.add_argument("--flat", action="store_true", help="dotted key -> value map instead of nested JSON")
    s.set_defaults(func=cmd_show)

    s = csub.add_parser("get", help="one value by dotted key, e.g. sie.mode or guard.allow.0")
    _config_args(s)
    s.add_argument("key", help="dotted key; list items by index")
    s.add_argument("--raw", action="store_true", help="print the bare value (strings unquoted) instead of JSON")
    s.set_defaults(func=cmd_get)

    s = csub.add_parser("validate", help="check types and allowed values of known keys (exit 1 on errors)")
    _config_args(s)
    s.add_argument("--strict", action="store_true", help="warnings also make the check fail")
    s.set_defaults(func=cmd_validate)

    s = csub.add_parser("diff", help="compare OTHER.json (+ --set) against the default config")
    s.add_argument("other", type=Path, help="config JSON to compare")
    s.add_argument("--base", type=Path, default=None, help="base config (default: config/ariadne.json)")
    _config_args(s, config=False)
    s.add_argument("--exit-code", action="store_true", help="exit 1 when the configs differ")
    s.set_defaults(func=cmd_diff)
