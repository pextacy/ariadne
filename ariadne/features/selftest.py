"""Selftest: smoke-test the whole CLI in-process: plug-ins import, register, and every --help renders.

Usage::

    ariadne selftest                          # JSON report, exit 1 on any failure
    ariadne selftest --format text            # one line per check, failures first
    ariadne selftest --no-import-time         # skip the per-module import timing
    ariadne selftest --only diffstat --only doctor   # just these feature modules (+ global checks)

Checks (nothing is spawned; everything runs in this process):

* **import**       every module in ``ariadne/features`` (``_private`` helpers excluded) imports;
* **feature**      ``FEATURE`` is a dict with a kebab-case ``name``, a non-empty ``summary`` and a
                   ``commands`` list of strings, ``register`` is callable, the module has a
                   docstring (warning if not); feature names are unique;
* **register**     ``register`` run alone on a fresh parser registers exactly the commands
                   ``FEATURE["commands"]`` declares (no more, no fewer) without raising;
* **commands**     command names are unique across plug-ins and core commands;
* **parser**       ``ariadne.cli.build_parser()`` builds, no plug-in failed to register in it;
* **help**         ``ariadne <cmd> [<sub>] --help`` renders (exit 0, non-empty) for every top-level
                   and nested subcommand (a stray ``%`` in a help string fails here);
* **import time**  per feature module: a module that was not imported yet is timed with
                   ``importlib.import_module`` (``cold``, dependencies included); an already
                   imported one is reported as ``cached`` and its own body is re-executed once
                   under a throw-away module name to time it (``reexec_ms``); modules slower than
                   ``--slow-ms`` are warnings, not failures.

Exit codes: 0 every check passed (warnings allowed; with ``--strict`` warnings fail too), 1 any
failure, 2 bad input. Config (``features.selftest``, optional): ``slow_ms``.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import io
import pkgutil
import re
import sys
import time
from pathlib import Path
from typing import Any

from ariadne.features._shared import subparser_map as _subparsers

FEATURE = {
    "name": "selftest",
    "summary": "smoke-test the CLI in-process: every plug-in imports and registers its declared commands, "
               "unique names, --help renders for every subcommand, import time per module; exit 1 on failure",
    "commands": ["selftest"],
}

DEFAULTS: dict[str, Any] = {"slow_ms": 500.0}
FORMATS = ("json", "text")
_NAME_RE = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")
_PROBE_PREFIX = "ariadne.features._selftest_probe_"


def _check(group: str, target: str, status: str, detail: str = "", **extra: Any) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    return {"group": group, "target": target, "status": status, "detail": redact(detail)[:500], **extra}


def feature_modules() -> list[str]:
    """Names of every public module in ``ariadne/features``."""
    import ariadne.features as pkg

    return sorted(i.name for i in pkgutil.iter_modules(pkg.__path__) if not i.name.startswith("_"))


def walk_commands(parser: argparse.ArgumentParser, path: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Every (nested) subcommand path of ``parser``; aliases count once per distinct parser."""
    out: list[tuple[str, ...]] = []
    seen: set[int] = set()
    for name, child in _subparsers(parser).items():
        if id(child) in seen:
            continue
        seen.add(id(child))
        out.append((*path, name))
        out += walk_commands(child, (*path, name))
    return out


def validate_feature(mod: Any) -> list[str]:
    """Problems with a module's FEATURE dict / register (empty when valid)."""
    feat = getattr(mod, "FEATURE", None)
    if not isinstance(feat, dict):
        return ["FEATURE is missing or not a dict"]
    problems = []
    name = feat.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        problems.append(f"FEATURE['name'] must be kebab-case, got {name!r}")
    if not isinstance(feat.get("summary"), str) or not feat["summary"].strip():
        problems.append("FEATURE['summary'] must be a non-empty string")
    cmds = feat.get("commands")
    if not isinstance(cmds, list) or not all(isinstance(c, str) and c for c in cmds):
        problems.append("FEATURE['commands'] must be a list of non-empty strings")
    elif len(set(cmds)) != len(cmds):
        problems.append("FEATURE['commands'] lists a command twice")
    if not callable(getattr(mod, "register", None)):
        problems.append("register() is missing")
    return problems


def registered_commands(mod: Any) -> list[str]:
    """Top-level commands ``mod.register`` adds to a fresh parser (raises what register raises)."""
    parser = argparse.ArgumentParser(prog="ariadne")
    sub = parser.add_subparsers(dest="command")
    mod.register(sub)
    return list(dict.fromkeys(_subparsers(parser)))


def core_commands() -> list[str]:
    """Commands ``ariadne/cli.py`` defines itself (the parser without plug-ins)."""
    import ariadne.features as pkg
    from ariadne import cli

    original = pkg.register_all
    try:
        pkg.register_all = lambda sub: None  # type: ignore[assignment]
        return list(_subparsers(cli.build_parser()))
    finally:
        pkg.register_all = original  # type: ignore[assignment]


def time_import(name: str) -> dict[str, Any]:
    """Cold import time when ``ariadne.features.<name>`` is not imported yet, else a re-exec timing."""
    full = f"ariadne.features.{name}"
    if full not in sys.modules:
        t0 = time.perf_counter()
        importlib.import_module(full)
        return {"cached": False, "cold_ms": round((time.perf_counter() - t0) * 1000, 3), "reexec_ms": None}
    origin = getattr(sys.modules[full], "__file__", None)
    if not origin:
        return {"cached": True, "cold_ms": None, "reexec_ms": None}
    probe = _PROBE_PREFIX + name
    spec = importlib.util.spec_from_file_location(probe, origin)
    if spec is None or spec.loader is None:
        return {"cached": True, "cold_ms": None, "reexec_ms": None}
    module = importlib.util.module_from_spec(spec)
    sys.modules[probe] = module  # dataclasses look their module up while the body runs
    try:
        t0 = time.perf_counter()
        spec.loader.exec_module(module)
        return {"cached": True, "cold_ms": None, "reexec_ms": round((time.perf_counter() - t0) * 1000, 3)}
    finally:
        sys.modules.pop(probe, None)


def render_help(parser: argparse.ArgumentParser, path: tuple[str, ...]) -> tuple[bool, str, int]:
    """(ok, problem, characters) for ``ariadne <path> --help``, rendered in-process."""
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            parser.parse_args([*path, "--help"])
    except SystemExit as e:
        code = e.code
    except Exception as e:  # a broken help string (e.g. a bare %) raises here
        return False, f"{type(e).__name__}: {e}", 0
    else:
        return False, "--help did not exit", len(out.getvalue())
    text = out.getvalue()
    if code not in (0, None):
        return False, f"--help exited {code}: {err.getvalue().strip()[:200]}", len(text)
    if "usage:" not in text:
        return False, "--help printed no usage line", len(text)
    return True, "", len(text)


def run_selftest(*, only: list[str] | None = None, import_time: bool = True,
                 slow_ms: float = DEFAULTS["slow_ms"]) -> dict[str, Any]:
    """Every check; ``only`` limits the per-module checks to these feature module names."""
    checks: list[dict[str, Any]] = []
    names = feature_modules()
    if only:
        unknown = sorted(set(only) - set(names))
        if unknown:
            raise ValueError(f"unknown feature module(s): {', '.join(unknown)}")
    selected = [n for n in names if not only or n in only]

    timings: dict[str, dict[str, Any]] = {}
    modules: dict[str, Any] = {}
    for name in selected:
        try:
            timings[name] = time_import(name) if import_time else {}
            modules[name] = importlib.import_module(f"ariadne.features.{name}")
        except Exception as e:  # report, never fix
            checks.append(_check("import", name, "fail", f"{type(e).__name__}: {e}"))
            continue
        checks.append(_check("import", name, "ok", "imported"))

    owners: dict[str, list[str]] = {}
    feature_names: dict[str, list[str]] = {}
    for name, mod in modules.items():
        problems = validate_feature(mod)
        if problems:
            checks.append(_check("feature", name, "fail", "; ".join(problems)))
            continue
        checks.append(_check("feature", name, "ok", f"FEATURE {mod.FEATURE['name']!r}"))
        if not (mod.__doc__ or "").strip():
            checks.append(_check("feature", name, "warn", "module has no docstring (no Usage for --help)"))
        feature_names.setdefault(mod.FEATURE["name"], []).append(name)
        try:
            got = registered_commands(mod)
        except Exception as e:
            checks.append(_check("register", name, "fail", f"register raised {type(e).__name__}: {e}"))
            continue
        declared = list(mod.FEATURE["commands"])
        missing, extra = sorted(set(declared) - set(got)), sorted(set(got) - set(declared))
        if missing or extra:
            checks.append(_check("register", name, "fail",
                                 f"declared but not registered: {missing or '-'}; registered but not declared: "
                                 f"{extra or '-'}"))
        else:
            checks.append(_check("register", name, "ok", f"{len(got)} command(s): {', '.join(got) or '-'}"))
        for c in got:
            owners.setdefault(c, []).append(name)

    for fname, mods in sorted(feature_names.items()):
        if len(mods) > 1:
            checks.append(_check("feature", fname, "fail", f"feature name used by {', '.join(mods)}"))
    core = core_commands()
    for c in core:
        owners.setdefault(c, []).insert(0, "<core>")
    dupes = {c: o for c, o in owners.items() if len(o) > 1}
    for c, o in sorted(dupes.items()):
        checks.append(_check("commands", c, "fail", f"command registered by {', '.join(o)}"))
    checks.append(_check("commands", "unique", "ok" if not dupes else "fail",
                         f"{len(owners)} command name(s), {len(dupes)} duplicate(s)"))

    from ariadne import cli
    from ariadne.features import discover

    try:
        parser = cli.build_parser()
    except Exception as e:
        checks.append(_check("parser", "build_parser", "fail", f"{type(e).__name__}: {e}"))
        parser = None
    if parser is not None:
        _, errors = discover()
        bad = {m: e for m, e in errors.items() if not only or m in only}
        for m, e in sorted(bad.items()):
            checks.append(_check("parser", m, "fail", e))
        checks.append(_check("parser", "build_parser", "ok", f"{len(_subparsers(parser))} top-level command(s)"))
        wanted = None if not only else {c for n in only for c in owners if n in owners[c]}
        for path in walk_commands(parser):
            if wanted is not None and path[0] not in wanted:
                continue
            ok, problem, size = render_help(parser, path)
            checks.append(_check("help", " ".join(path), "ok" if ok else "fail", problem or f"{size} chars",
                                 chars=size))

    imports = []
    for name, t in timings.items():
        if not t:
            continue
        ms = t["cold_ms"] if t["cold_ms"] is not None else t["reexec_ms"]
        imports.append({"module": name, **t})
        if ms is not None and ms > slow_ms:
            checks.append(_check("import-time", name, "warn", f"{ms:.1f} ms > {slow_ms:g} ms"))
    imports.sort(key=lambda r: -((r["cold_ms"] if r["cold_ms"] is not None else r["reexec_ms"]) or 0))
    return summarise(checks, imports, n_modules=len(selected))


def summarise(checks: list[dict[str, Any]], imports: list[dict[str, Any]], *, n_modules: int) -> dict[str, Any]:
    counts = {s: sum(1 for c in checks if c["status"] == s) for s in ("ok", "warn", "fail")}
    by_group: dict[str, dict[str, int]] = {}
    for c in checks:
        g = by_group.setdefault(c["group"], {"ok": 0, "warn": 0, "fail": 0})
        g[c["status"]] += 1
    return {"ok": counts["fail"] == 0, "n_modules": n_modules, "counts": counts, "by_group": by_group,
            "failures": [c for c in checks if c["status"] == "fail"],
            "warnings": [c for c in checks if c["status"] == "warn"],
            "import_times": imports, "checks": checks}


def render_text(rep: dict[str, Any], *, verbose: bool = False) -> str:
    lines = []
    for c in rep["failures"] + rep["warnings"]:
        lines.append(f"[{c['status'].upper():<4}] {c['group']:<11} {c['target']}: {c['detail']}")
    if verbose:
        lines += [f"[OK  ] {c['group']:<11} {c['target']}: {c['detail']}" for c in rep["checks"] if c["status"] == "ok"]
    lines.append("")
    lines += [f"  {g:<11} {v['ok']:>4} ok {v['warn']:>3} warn {v['fail']:>3} fail" for g, v in rep["by_group"].items()]
    slow = rep["import_times"][:5]
    if slow:
        lines.append("slowest imports: " + ", ".join(
            f"{i['module']} {(i['cold_ms'] if i['cold_ms'] is not None else i['reexec_ms']) or 0:.1f}ms"
            f"{' (re-exec)' if i['cached'] else ''}" for i in slow))
    n = rep["counts"]
    lines.append(f"selftest {'PASSED' if rep['ok'] else 'FAILED'}: {rep['n_modules']} feature module(s), "
                 f"{n['ok']} ok, {n['warn']} warn, {n['fail']} fail")
    return "\n".join(lines) + "\n"


def cmd_selftest(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "selftest", DEFAULTS)
    slow = float(args.slow_ms if args.slow_ms is not None else conf["slow_ms"])
    if slow <= 0:
        raise ValueError("--slow-ms must be > 0")
    rep = run_selftest(only=args.only, import_time=not args.no_import_time, slow_ms=slow)
    if args.strict and rep["warnings"]:
        rep["ok"] = False
    if args.format == "text":
        print(render_text(rep, verbose=args.verbose), end="")
    else:
        if not args.verbose:
            rep = {**rep, "checks": len(rep["checks"])}
        _emit(rep)
    return 0 if rep["ok"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("selftest", help="smoke-test the CLI in-process (plug-ins import/register, unique names, "
                                        "--help for every subcommand, import times); exit 1 on failure",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", action="append", metavar="MODULE", help="limit per-module checks to this feature module")
    p.add_argument("--no-import-time", action="store_true", help="skip the import timing")
    p.add_argument("--slow-ms", type=float, default=None, help="import time warning threshold (default: config, 500)")
    p.add_argument("--strict", action="store_true", help="warnings fail too")
    p.add_argument("--verbose", action="store_true", help="list passing checks too")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_selftest)
