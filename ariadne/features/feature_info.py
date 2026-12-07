"""Everything about one feature plug-in in one place: docs, commands, config, helpers and tests.

Usage::

    ariadne feature-info doctor                      # JSON: docstring, commands, config keys, helpers, tests
    ariadne feature-info residue --format text       # by command name; readable summary
    ariadne feature-info run_cost --format md        # by module name; markdown
    ariadne feature-info --list-missing-tests        # features without a test/test_feat_*.py
    ariadne feature-info --list-missing-tests --strict   # ... and exit 1 when there are any

A feature is found by its feature name (``run-cost``), module name (``run_cost``) or any command it
registers (``residue`` -> ``residue_scan``); an unknown name is bad input with close matches.

The report holds:

* ``docstring``: the module docstring (secret-redacted) and ``summary`` from ``FEATURE``;
* ``commands``: each command's help, usage and arguments (flags, required, default, choices, help)
  taken from the live argparse parser, nested subcommands included;
* ``config``: the section(s) under ``features.`` the module reads, and for every ``DEFAULTS`` key its
  type, default and current effective value (config/ariadne.json / ``--config`` plus ``--set``),
  with ``configured`` true when the config overrides it; secret-like values are masked;
* ``helpers``: private ``_*.py`` helper modules it imports or that carry its name prefix, and the
  other feature modules it imports;
* ``tests``: ``test/test_feat_<module>.py`` (with its number of ``test_`` functions) and any other
  ``test/test_feat_*.py`` that imports the module.

``--list-missing-tests`` checks every loaded feature: it counts as tested when its own
``test/test_feat_<module>.py`` exists or another ``test_feat_*.py`` imports it. Read-only.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

FEATURE = {
    "name": "feature-info",
    "summary": "details of one feature plug-in: docstring, commands + arguments, DEFAULTS with effective values, "
               "helper modules, tests; --list-missing-tests",
    "commands": ["feature-info"],
}

FORMATS = ("json", "text", "md")
_TEST_FN_RE = re.compile(r"^\s*(?:async\s+)?def\s+test_\w*\s*\(", re.M)


def _features_dir() -> Path:
    return Path(__file__).resolve().parent


def default_tests_dir() -> Path:
    from ariadne.core.config import ROOT

    return ROOT / "test"


def resolve(name: str, mods: dict[str, ModuleType]) -> str:
    """Module name of the feature called ``name`` (feature name, module name or command)."""
    key = name.strip()
    if key in mods:
        return key
    for mod_name, mod in mods.items():
        if mod.FEATURE.get("name") == key or key in (mod.FEATURE.get("commands") or []):
            return mod_name
    if key.replace("-", "_") in mods:
        return key.replace("-", "_")
    known = sorted(set(mods) | {str(m.FEATURE.get("name")) for m in mods.values()}
                   | {c for m in mods.values() for c in (m.FEATURE.get("commands") or [])})
    close = difflib.get_close_matches(key, known, n=3)
    hint = f"; did you mean {', '.join(close)}?" if close else "; see `ariadne features`"
    raise ValueError(f"unknown feature {name!r}{hint}")


def imported_feature_modules(source: str) -> list[str]:
    """Modules of ``ariadne.features`` imported by ``source`` (``_helpers`` and other features)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    found: list[str] = []

    def add(name: str) -> None:
        if name and name not in found:
            found.append(name)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 1 and not mod or mod == "ariadne.features":
                for alias in node.names:
                    add(alias.name)
            elif mod.startswith("ariadne.features."):
                add(mod.split(".")[2])
            elif node.level == 1 and mod:
                add(mod.split(".")[0])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("ariadne.features."):
                    add(alias.name.split(".")[2])
    return found


def helpers_of(module: str, source: str, all_modules: set[str]) -> dict[str, list[str]]:
    """``{"helpers": [...], "features": [...]}`` this module depends on."""
    imported = [m for m in imported_feature_modules(source) if m != module]
    files = {p.stem for p in _features_dir().glob("_*.py") if p.stem != "__init__"}
    helpers = [m for m in imported if m in files]
    helpers += sorted(f for f in files if f.startswith(f"_{module}_") and f not in helpers)
    return {"helpers": helpers, "features": [m for m in imported if m in all_modules]}


def _imports_module(text: str, module: str) -> bool:
    return bool(re.search(rf"\bariadne\.features\.{re.escape(module)}\b", text) or re.search(
        rf"^\s*from\s+ariadne\.features\s+import\s+[^\n]*\b{re.escape(module)}\b", text, re.M)
        or re.search(rf"^\s*from\s+ariadne\.features\s+import\s*\([^)]*\b{re.escape(module)}\b", text, re.M))


def test_index(tests_dir: Path) -> dict[str, str]:
    """``{file name: text}`` of every ``test_feat_*.py`` under ``tests_dir``."""
    if not tests_dir.is_dir():
        return {}
    out = {}
    for p in sorted(tests_dir.glob("test_feat_*.py")):
        try:
            out[p.name] = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return out


def tests_of(module: str, index: dict[str, str]) -> dict[str, Any]:
    own = f"test_feat_{module}.py"
    others = sorted(n for n, t in index.items() if n != own and _imports_module(t, module))
    n_tests = len(_TEST_FN_RE.findall(index[own])) if own in index else 0
    return {"test_file": f"test/{own}" if own in index else None, "n_tests": n_tests,
            "also_tested_in": [f"test/{n}" for n in others], "has_tests": own in index or bool(others)}


def _config_info(mod_name: str, mod: ModuleType, cfg: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features import feature_config
    from ariadne.features._config_docs_keys import feature_keys, jsonable, type_name
    from ariadne.features.config_tools import mask

    fk = feature_keys(mod_name, mod)
    if fk is None:
        return {"sections": [], "keys": []}
    sec = fk.sections[0]
    configured = ((cfg.get("features") or {}).get(sec) or {}) if isinstance(cfg.get("features"), dict) else {}
    if not isinstance(configured, dict):
        configured = {}
    effective = feature_config(cfg, sec, fk.defaults)
    keys = [{"key": f"features.{sec}.{k}", "name": k, "type": type_name(v), "default": mask(jsonable(v), k),
             "effective": mask(jsonable(effective.get(k)), k), "configured": k in configured}
            for k, v in fk.defaults.items()]
    unknown = sorted(k for k in configured if k not in fk.defaults)
    return {"sections": fk.sections, "keys": keys, "unknown_configured": unknown, "notes": fk.notes}


def _loc(path: Path) -> int:
    try:
        return len(path.read_text(encoding="utf-8").splitlines())
    except OSError:
        return 0


def feature_details(name: str, cfg: dict[str, Any], tests_dir: Path | None = None) -> dict[str, Any]:
    """The full report for the feature called ``name``."""
    from ariadne.features import discover
    from ariadne.features._config_docs_keys import module_source
    from ariadne.features._shell_completion_model import ariadne_model
    from ariadne.features.cli_docs import _command_doc
    from ariadne.guard.policy import redact

    mods, _ = discover()
    mod_name = resolve(name, mods)
    mod = mods[mod_name]
    src = module_source(mod)
    by_cmd = {c.path[-1]: c for c in ariadne_model().children}
    commands = []
    for c in mod.FEATURE.get("commands") or []:
        if c in by_cmd:
            commands.append(_command_doc(by_cmd[c]))
        else:
            commands.append({"name": c, "missing": True})
    deps = helpers_of(mod_name, src, set(mods))
    fdir = _features_dir()
    loc = _loc(fdir / f"{mod_name}.py")
    helper_loc = sum(_loc(fdir / f"{h}.py") for h in deps["helpers"])
    return {
        "module": mod_name, "file": f"ariadne/features/{mod_name}.py", "name": mod.FEATURE.get("name"),
        "summary": redact(str(mod.FEATURE.get("summary") or "")),
        "docstring": redact((mod.__doc__ or "").strip()),
        "commands": commands, "config": _config_info(mod_name, mod, cfg),
        "helpers": deps["helpers"], "uses_features": deps["features"],
        "loc": {"module": loc, "helpers": helper_loc},
        "tests": tests_of(mod_name, test_index(tests_dir or default_tests_dir())),
    }


def missing_tests(tests_dir: Path | None = None) -> dict[str, Any]:
    from ariadne.features import discover

    mods, _ = discover()
    index = test_index(tests_dir or default_tests_dir())
    missing = []
    for mod_name, mod in sorted(mods.items()):
        if not tests_of(mod_name, index)["has_tests"]:
            missing.append({"module": mod_name, "name": mod.FEATURE.get("name"),
                            "commands": list(mod.FEATURE.get("commands") or []),
                            "expected": f"test/test_feat_{mod_name}.py"})
    return {"n_features": len(mods), "n_missing": len(missing), "missing": missing}


def _value(v: Any) -> str:
    text = json.dumps(v, default=str)
    return text if len(text) <= 70 else text[:67] + "..."


def render_text(info: dict[str, Any]) -> str:
    out = [f"{info['name']}  ({info['file']}, {info['loc']['module']} lines"
           + (f" + {info['loc']['helpers']} in helpers" if info["helpers"] else "") + ")", f"  {info['summary']}", ""]
    for c in info["commands"]:
        if c.get("missing"):
            out.append(f"command {c['name']}: NOT REGISTERED")
            continue
        out.append(f"command: ariadne {c['name']}  -  {c['help']}")
        for a in c["arguments"]:
            extra = "; ".join(x for x in (
                "required" if a["required"] else "", f"default {a['default']}" if a["default"] else "",
                f"choices {a['choices']}" if a["choices"] else "") if x)
            out.append(f"    {a['argument']:<28} {a['help']}" + (f" [{extra}]" if extra else ""))
        for s in c["subcommands"]:
            out.append(f"    subcommand: {s['name']}  -  {s['help']}")
    cfg = info["config"]
    out.append("")
    if cfg["keys"]:
        out.append(f"config: features.{cfg['sections'][0]}")
        for k in cfg["keys"]:
            mark = " (configured)" if k["configured"] else ""
            out.append(f"    {k['name']:<24} {k['type']:<12} default {_value(k['default'])}"
                       + (f" -> {_value(k['effective'])}{mark}" if k["configured"] else ""))
        for u in cfg.get("unknown_configured", []):
            out.append(f"    {u:<24} UNKNOWN key in config (not in DEFAULTS)")
    else:
        out.append("config: none (no DEFAULTS)")
    out.append(f"helpers: {', '.join(info['helpers']) or 'none'}")
    if info["uses_features"]:
        out.append(f"uses features: {', '.join(info['uses_features'])}")
    t = info["tests"]
    out.append(f"tests: {t['test_file'] or 'MISSING'}" + (f" ({t['n_tests']} tests)" if t["test_file"] else "")
               + (f"; also in {', '.join(t['also_tested_in'])}" if t["also_tested_in"] else ""))
    return "\n".join(out) + "\n"


def render_md(info: dict[str, Any]) -> str:
    from ariadne.features._plan_ops_io import md_cell

    out = [f"# Feature `{info['name']}`", "", info["summary"], "",
           f"Module `{info['file']}` ({info['loc']['module']} lines; helpers {info['loc']['helpers']} lines)", ""]
    if info["docstring"]:
        fence = "`" * max(3, 1 + max((len(m) for m in re.findall(r"`+", info["docstring"])), default=0))
        out += ["## Docstring", "", f"{fence}text", info["docstring"], fence, ""]
    out += ["## Commands", ""]
    for c in info["commands"]:
        if c.get("missing"):
            out += [f"- `{c['name']}`: **not registered**", ""]
            continue
        out += [f"### `ariadne {c['name']}`", "", c["help"], "", "```text", f"usage: {c['usage']}", "```", ""]
        if c["arguments"]:
            out += ["| Argument | Required | Default | Choices | Description |", "|---|---|---|---|---|"]
            out += [f"| `{a['argument']}` | {a['required']} | {md_cell(a['default'])} | {md_cell(a['choices'])} "
                    f"| {md_cell(a['help'])} |" for a in c["arguments"]]
            out.append("")
    cfg = info["config"]
    out += ["## Config", ""]
    if cfg["keys"]:
        out += [f"Section `features.{cfg['sections'][0]}`.", "", "| Key | Type | Default | Effective | Configured |",
                "|---|---|---|---|---|"]
        out += [f"| `{k['name']}` | {k['type']} | {md_cell(_value(k['default']))} | {md_cell(_value(k['effective']))} "
                f"| {'yes' if k['configured'] else ''} |" for k in cfg["keys"]]
    else:
        out.append("No DEFAULTS: the feature takes no config.")
    out += ["", "## Helpers", ""]
    out += [f"- `ariadne/features/{h}.py`" for h in info["helpers"]] or ["None."]
    t = info["tests"]
    out += ["", "## Tests", "", f"- own test file: `{t['test_file']}` ({t['n_tests']} tests)" if t["test_file"]
            else "- own test file: **missing**"]
    out += [f"- also tested in `{f}`" for f in t["also_tested_in"]]
    return "\n".join(out) + "\n"


def render_missing(rep: dict[str, Any], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(rep, indent=2) + "\n"
    if fmt == "md":
        lines = [f"# Features without tests: {rep['n_missing']} of {rep['n_features']}", ""]
        lines += [f"- `{m['name']}` (`{m['module']}`): expected `{m['expected']}`" for m in rep["missing"]]
        return "\n".join(lines) + "\n"
    lines = [f"{m['module']:<28} {m['name']}" for m in rep["missing"]]
    return "\n".join(lines + [f"{rep['n_missing']} of {rep['n_features']} feature(s) without tests"]) + "\n"


def cmd_feature_info(args: argparse.Namespace) -> int:
    from ariadne.features.config_tools import load_effective

    tests_dir = args.tests_dir.expanduser() if args.tests_dir else None
    if tests_dir is not None and not tests_dir.is_dir():
        raise ValueError(f"--tests-dir is not a directory: {tests_dir}")
    if args.list_missing_tests:
        if args.name:
            raise ValueError("give a feature name or --list-missing-tests, not both")
        rep = missing_tests(tests_dir)
        print(render_missing(rep, args.format), end="")
        return 1 if args.strict and rep["n_missing"] else 0
    if not args.name:
        raise ValueError("name a feature (feature name, module or command), or use --list-missing-tests")
    info = feature_details(args.name, load_effective(args.config, args.set), tests_dir)
    if args.format == "json":
        print(json.dumps(info, indent=2, default=str))
    elif args.format == "md":
        print(render_md(info), end="")
    else:
        print(render_text(info), end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("feature-info", help="show one feature plug-in: docstring, commands, config keys with "
                                            "effective values, helpers, tests; --list-missing-tests",
                       description="Details of one feature plug-in, or the features that have no tests.")
    p.add_argument("name", nargs="?", default=None, help="feature name, module name or command name")
    p.add_argument("--list-missing-tests", action="store_true",
                   help="list loaded features without a test/test_feat_*.py")
    p.add_argument("--strict", action="store_true", help="with --list-missing-tests: exit 1 if any are missing")
    p.add_argument("--tests-dir", type=Path, default=None, help="test directory to inspect (default: test/)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default: %(default)s)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_feature_info)
