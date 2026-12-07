"""Config reference: every config key Ariadne understands, with type and default.

Usage::

    ariadne config-docs                                   # JSON reference of core + feature keys
    ariadne config-docs --format md --out CONFIG.md       # markdown reference, JSON summary on stdout
    ariadne config-docs --feature doctor --feature runs   # only these feature sections
    ariadne config-docs --core-only                       # only the core sections (sie, act, guard ...)
    ariadne config-docs --example                         # just a ready-to-paste "features" config snippet
    ariadne config-docs --check                           # keys in config/ariadne.json no feature knows; exit 1

**Core keys** are the ``section.key`` entries of the ``config validate`` schema plus any extra key
config/ariadne.json sets; each has a type (``str``, ``int``, ``number``, ``str_list``, ``str_map``,
``argv_lists`` ...), allowed choices / numeric range where the schema has them, and its current value
in the config file as the default (``null`` when the file leaves it unset and the code default applies).

**Feature keys** are ``features.<section>.<key>``, one per entry of a feature module's ``DEFAULTS``.
The section is the name the module passes to ``feature_config`` (usually the feature name; read
from the source, see :mod:`ariadne.features._config_docs_keys`). Each key has a type inferred from
the default value, the default, and the configured value when config/ariadne.json overrides it.

The **example** is a ``{"features": {...}}`` JSON snippet with every selected feature's defaults:
paste the sections you want to change into config/ariadne.json.

``--check`` compares the effective config (``--config``, ``--set``) with the reference and lists
unknown keys: core sections/keys missing from the schema, ``features.<x>`` sections no feature reads,
and ``features.<x>.<key>`` keys absent from that feature's DEFAULTS (with "did you mean" hints).
Exit 1 when there are any. Secret-like values are masked as in ``config show``.
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from typing import Any

from ariadne.features._shared import did_you_mean as _suggest

FEATURE = {
    "name": "config-docs",
    "summary": "markdown/JSON reference of every config key (core schema + each feature's DEFAULTS) with "
               "type/default, an example features snippet, and --check for unknown keys",
    "commands": ["config-docs"],
}

DEFAULTS: dict[str, Any] = {"max_value_chars": 80}
FORMATS = ("json", "md")


def _mask(value: Any, key: str) -> Any:
    from ariadne.features._config_docs_keys import jsonable
    from ariadne.features.config_tools import mask

    return mask(jsonable(value), key)


def core_reference(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per core ``section.key`` (schema first, then extra keys found in the config)."""
    from ariadne.features._config_docs_keys import core_fields, describe_field, type_name

    schema = core_fields()
    rows: list[dict[str, Any]] = []
    sections = list(schema) + [s for s in cfg if s not in schema and s != "features"]
    for sec in sections:
        fields = schema.get(sec, {})
        present = cfg.get(sec) if isinstance(cfg.get(sec), dict) else {}
        for key in list(fields) + [k for k in present if k not in fields]:
            in_cfg = key in present
            row: dict[str, Any] = {"key": f"{sec}.{key}", "section": sec}
            if key in fields:
                row.update(describe_field(fields[key]))
            else:
                row["type"] = type_name(present[key])
            row["default"] = _mask(present[key], key) if in_cfg else None
            row["in_config"] = in_cfg
            row["in_schema"] = key in fields
            rows.append(row)
    return rows


def feature_reference(cfg: dict[str, Any], only: list[str] | None = None) -> list[dict[str, Any]]:
    """One entry per feature section with its keys (type, default, configured value)."""
    from ariadne.features import discover
    from ariadne.features._config_docs_keys import all_feature_keys, type_name

    mods, _ = discover()
    configured = cfg.get("features") if isinstance(cfg.get("features"), dict) else {}
    out: list[dict[str, Any]] = []
    for fk in all_feature_keys(mods):
        if only and not ({fk.feature, fk.module, *fk.sections} & set(only)):
            continue
        sec = fk.sections[0]
        cur = configured.get(sec) if isinstance(configured.get(sec), dict) else {}
        keys = []
        for k, v in fk.defaults.items():
            row = {"key": f"features.{sec}.{k}", "name": k, "type": type_name(v), "default": _mask(v, k)}
            if k in cur:
                row["configured"] = _mask(cur[k], k)
            keys.append(row)
        out.append({"section": sec, "feature": fk.feature, "module": fk.module,
                    "summary": str(mods[fk.module].FEATURE.get("summary") or ""),
                    "also_reads": fk.sections[1:], "notes": fk.notes, "keys": keys})
    return out


def example_snippet(features: list[dict[str, Any]]) -> dict[str, Any]:
    return {"features": {f["section"]: {k["name"]: k["default"] for k in f["keys"]} for f in features}}


def build_reference(cfg: dict[str, Any], *, source: str, only: list[str] | None = None,
                    core: bool = True, feats: bool = True) -> dict[str, Any]:
    from ariadne.features import discover

    if only:
        _check_only(only)
    core_rows = core_reference(cfg) if core and not only else []
    feature_rows = feature_reference(cfg, only) if feats else []
    mods, _ = discover()
    return {"config": source, "n_core_keys": len(core_rows),
            "n_feature_sections": len(feature_rows), "n_feature_keys": sum(len(f["keys"]) for f in feature_rows),
            "features_without_config": sorted(
                str(m.FEATURE.get("name")) for m in mods.values()
                if not isinstance(getattr(m, "DEFAULTS", None), dict)) if feats and not only else [],
            "core": core_rows, "features": feature_rows, "example": example_snippet(feature_rows)}


def _check_only(only: list[str]) -> None:
    from ariadne.features import discover
    from ariadne.features._config_docs_keys import all_feature_keys

    mods, _ = discover()
    names = {n for fk in all_feature_keys(mods) for n in (fk.feature, fk.module, *fk.sections)}
    all_names = names | set(mods) | {str(m.FEATURE.get("name")) for m in mods.values()}
    for name in only:
        if name in names:
            continue
        if name in all_names:
            raise ValueError(f"feature {name!r} has no DEFAULTS (it takes no config)")
        close = difflib.get_close_matches(name, sorted(all_names), n=3)
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        raise ValueError(f"unknown feature {name!r}{hint}")


def check_unknown(cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Keys in ``cfg`` no core schema entry or feature DEFAULTS describes."""
    from ariadne.features._config_docs_keys import all_feature_keys, core_fields

    schema = core_fields()
    out: list[dict[str, str]] = []
    for sec, val in cfg.items():
        if sec == "features":
            continue
        if sec not in schema:
            out.append({"key": sec, "message": f"unknown core section{_suggest(sec, [*schema, 'features'])}"})
            continue
        if isinstance(val, dict):
            for k in val:
                if k not in schema[sec]:
                    out.append({"key": f"{sec}.{k}", "message": f"unknown key{_suggest(k, list(schema[sec]))}"})
    feats = cfg.get("features")
    if feats is None:
        return out
    if not isinstance(feats, dict):
        return out + [{"key": "features", "message": f"must be an object, got {type(feats).__name__}"}]
    known: dict[str, set[str]] = {}
    for fk in all_feature_keys():
        for sec in fk.sections:
            known.setdefault(sec, set()).update(fk.defaults)
    for sec, val in feats.items():
        if sec not in known:
            out.append({"key": f"features.{sec}",
                        "message": f"no feature reads this section{_suggest(sec, sorted(known))}"})
        elif isinstance(val, dict):
            for k in val:
                if k not in known[sec]:
                    out.append({"key": f"features.{sec}.{k}",
                                "message": f"not in the feature's DEFAULTS{_suggest(k, sorted(known[sec]))}"})
        else:
            out.append({"key": f"features.{sec}", "message": f"must be an object, got {type(val).__name__}"})
    return out


def _val(value: Any, limit: int) -> str:
    from ariadne.features._plan_ops_io import md_cell

    if value is None:
        return ""
    text = json.dumps(value, default=str)
    if len(text) > limit:
        text = text[: max(limit - 3, 1)] + "..."
    return md_cell(text)


def render_md(ref: dict[str, Any], limit: int = 80) -> str:
    from ariadne.features._plan_ops_io import md_cell

    out = ["# Ariadne configuration reference", "",
           f"Generated by `ariadne config-docs` from `{ref['config']}`: {ref['n_core_keys']} core key(s), "
           f"{ref['n_feature_keys']} feature key(s) in {ref['n_feature_sections']} feature section(s).", ""]
    if ref["core"]:
        out += ["## Core keys", ""]
        sec = None
        for r in ref["core"]:
            if r["section"] != sec:
                sec = r["section"]
                out += ["", f"### `{sec}`", "", "| Key | Type | Default | Allowed |", "|---|---|---|---|"]
            allowed = ", ".join(r.get("choices", [])) or r.get("range", "")
            if not r["in_schema"]:
                allowed = (allowed + " " if allowed else "") + "(not in schema)"
            out.append(f"| `{r['key']}` | {r['type']}{' or null' if r.get('nullable') else ''} | "
                       f"{_val(r['default'], limit)} | {md_cell(allowed)} |")
        out.append("")
    if ref["features"]:
        out += ["## Feature keys", "",
                "Set under `features.<section>` in config/ariadne.json; every key is optional.", ""]
        for f in ref["features"]:
            out += [f"### `features.{f['section']}`", "",
                    f"{md_cell(f['summary'])} (feature `{f['feature']}`, module `ariadne/features/{f['module']}.py`)", ""]
            for note in f["notes"]:
                out += [f"> {note}", ""]
            out += ["| Key | Type | Default | Configured |", "|---|---|---|---|"]
            for k in f["keys"]:
                out.append(f"| `{k['name']}` | {k['type']} | {_val(k['default'], limit)} | "
                           f"{_val(k['configured'], limit) if 'configured' in k else ''} |")
            out.append("")
    if ref["features_without_config"]:
        out += ["## Features without config", "", ", ".join(f"`{n}`" for n in ref["features_without_config"]), ""]
    if ref["example"]["features"]:
        out += ["## Example", "", "```json", json.dumps(ref["example"], indent=2, sort_keys=True), "```", ""]
    return "\n".join(out).rstrip() + "\n"


def cmd_config_docs(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit
    from ariadne.features import feature_config
    from ariadne.features.config_tools import load_effective
    from ariadne.guard.policy import redact

    cfg = load_effective(args.config, args.set)
    fc = feature_config(cfg, FEATURE["name"], DEFAULTS)
    source = "config/ariadne.json" if args.config is None else redact(str(args.config))
    if args.check:
        unknown = check_unknown(cfg)
        report = {"config": source, "ok": not unknown, "n_unknown": len(unknown), "unknown": unknown}
        if args.format == "md":
            lines = [f"# config-docs --check: {source}", ""]
            lines += [f"- `{u['key']}`: {u['message']}" for u in unknown] or ["No unknown keys."]
            _write_or_print("\n".join(lines) + "\n", args.out, {"ok": report["ok"], "n_unknown": len(unknown)})
        elif args.out is not None:
            _write_or_print(json.dumps(report, indent=2) + "\n", args.out,
                            {"ok": report["ok"], "n_unknown": len(unknown)})
        else:
            _emit(report)
        return 0 if not unknown else 1
    if args.core_only and args.feature:
        raise ValueError("--core-only and --feature are mutually exclusive")
    ref = build_reference(cfg, source=source, only=args.feature, core=not args.feature, feats=not args.core_only)
    if args.example:
        text = json.dumps(ref["example"], indent=2, sort_keys=True) + "\n"
    elif args.format == "md":
        text = render_md(ref, int(fc["max_value_chars"]))
    else:
        text = json.dumps(ref, indent=2, default=str) + "\n"
    _write_or_print(text, args.out, {"format": "example" if args.example else args.format,
                                     "n_core_keys": ref["n_core_keys"], "n_feature_keys": ref["n_feature_keys"]})
    return 0


def _write_or_print(text: str, out: Path | None, summary: dict[str, Any]) -> None:
    if out is None:
        print(text, end="")
        return
    path = out.expanduser()
    if path.is_dir():
        raise ValueError(f"--out must be a file path, not the directory {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(json.dumps({"out": str(path.resolve()), **summary, "bytes": len(text.encode())}, indent=2))


def register(sub: Any) -> None:
    p = sub.add_parser("config-docs", help="reference of every config key (core + feature DEFAULTS) with type and "
                                           "default; --check lists unknown keys in the config",
                       description="Config reference built from the config schema and each feature's DEFAULTS.")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default: %(default)s)")
    p.add_argument("--out", type=Path, default=None, help="write the document here and print a JSON summary")
    p.add_argument("--feature", action="append", metavar="NAME",
                   help="only this feature's section (feature, module or section name; repeatable)")
    p.add_argument("--core-only", action="store_true", help="only the core sections, no feature keys")
    p.add_argument("--example", action="store_true", help="print only the example features config snippet (JSON)")
    p.add_argument("--check", action="store_true",
                   help="list config keys unknown to the core schema and every feature; exit 1 if any")
    p.set_defaults(func=cmd_config_docs)
