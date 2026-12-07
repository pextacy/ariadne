"""Dead-code finder: unused top-level functions, classes and module imports, by cross-module AST analysis.

Usage::

    python -m ariadne dead-code --repo path/to/repo
    python -m ariadne dead-code --repo R --format text --min-confidence medium --fail
    python -m ariadne dead-code --run runs/<run> --only-wrappers     # wrappers orphaned by the migration

Every ``.py`` file is parsed and indexed (see ``_dead_code_index``). A definition is **used** when its name
is loaded in its own module outside its own body, imported by another module (``from m import name``,
relative and ``*`` imports included), reached as ``mod.name`` through an imported module, or listed in
``__all__``. Entry points are never reported: dunder names, ``entry_names`` patterns (``main``, ``setup``,
``pytest_*``...), definitions with an entry-point decorator (``@app.route``, ``@pytest.fixture``,
``@click.command``, ``@celery.task``... see ``entry_decorators``), test functions/classes and conftest
files, and console scripts / entry points declared in ``pyproject.toml``, ``setup.py`` or ``setup.cfg``.

Each unused definition gets a **confidence**:

* ``high`` -- no reference at all and a private (``_name``) function/class, or an import in a plain module;
* ``medium`` -- no reference, but a public name (external callers may exist) or an optional import
  (inside ``try``/``if``, e.g. feature detection or ``TYPE_CHECKING``);
* ``low`` -- only weak evidence of use: the name appears as an attribute (``obj.name``) or inside a string
  (``getattr``, string annotations, registries), or it is an import in a package ``__init__`` (re-export).

With ``--spec``/``--run`` each finding also says whether it wraps the migration's API: the ``source_api`` or
``target_api`` entries its body uses, the run sites it contains, and ``wrap_share`` (the share of its calls
that go to those APIs). Such **wrappers** are listed separately; ``--only-wrappers`` keeps only them. That
finds helpers that only existed to wrap the old library and were left orphaned after a migration, and
imports of the old module that nothing uses any more.

Output: JSON (default) or ``--format text``. Exit codes: 0, or 1 with ``--fail`` when findings remain
(at or above ``--min-confidence``); 2 bad input. Read-only; ``--out`` is the only write. Config
(``features.dead-code``): ``entry_decorators`` (regexes), ``entry_names`` (fnmatch patterns),
``include_tests`` (false), ``exclude_dirs``, ``max_items`` (500).
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import as_dict as _table

FEATURE = {
    "name": "dead-code",
    "summary": "unused top-level functions/classes/imports via cross-module AST references (entry points, "
               "__all__, decorators respected), confidence levels; --spec/--run spots orphaned API wrappers",
    "commands": ["dead-code"],
}

CONFIDENCES = ("low", "medium", "high")

DEFAULTS: dict[str, Any] = {
    "entry_decorators": [
        r"(^|\.)(route|get|post|put|patch|delete|head|options|websocket|api_route|on_event|middleware|"
        r"exception_handler|errorhandler|before_request|after_request|teardown_request|context_processor)$",
        r"(^|\.)(fixture|hookimpl|hookspec|command|group|task|shared_task|periodic_task|receiver|register|"
        r"listener|subscriber|handler|callback|validator|field_validator|model_validator|root_validator|"
        r"cli|entrypoint|setter|getter|deleter|overload)$",
        r"^(pytest|click|typer|celery|atexit|app|router|bp|blueprint|api|cli)\.",
    ],
    "entry_names": ["main", "setup", "pytest_*", "setup_module", "teardown_module", "setUpModule", "tearDownModule",
                    "load_tests", "__getattr__", "__dir__"],
    "include_tests": False,
    "exclude_dirs": [],
    "max_items": 500,
}

_ENTRY_RE = re.compile(r"=\s*([A-Za-z_][\w.]*)\s*:\s*([A-Za-z_]\w*)")
_TEST_DEF = re.compile(r"^(test_|Test)")


def declared_entry_points(repo: Path) -> set[tuple[str, str]]:
    """(module, name) of console scripts / entry points in pyproject.toml, setup.py and setup.cfg."""
    import tomllib

    found: set[tuple[str, str]] = set()
    pyproject = repo / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
            raise ValueError(f"{pyproject} is not valid TOML: {e}") from e
        project = _table(data.get("project"))
        tables = [project.get("scripts"), project.get("gui-scripts"),
                  *_table(project.get("entry-points")).values(),
                  _table(_table(data.get("tool")).get("poetry")).get("scripts")]
        for table in tables:
            for value in _table(table).values():
                if isinstance(value, str) and ":" in value:
                    mod, _, attr = value.partition(":")
                    name = attr.strip().split(".")[0].split()
                    if mod.strip() and name:   # "pkg.mod:" has no object to keep alive
                        found.add((mod.strip(), name[0]))
    for name in ("setup.py", "setup.cfg"):
        path = repo / name
        if path.is_file():
            found |= set(_ENTRY_RE.findall(path.read_text(errors="replace")))
    return found


def _is_entry(d: Any, mod: Any, opts: dict[str, Any], declared: set[tuple[str, str]]) -> str:
    """Why ``d`` is an entry point ('' when it is not)."""
    if d.name.startswith("__") and d.name.endswith("__"):
        return "dunder"
    if (d.module, d.name) in declared:
        return "declared entry point"
    if d.kind == "import":
        return ""
    if mod.is_test and (_TEST_DEF.match(d.name) or mod.path.endswith("conftest.py")):
        return "test"
    if any(fnmatch.fnmatchcase(d.name, p) for p in opts["entry_names"]):
        return "entry name"
    for dec in d.decorators:
        if any(re.search(p, dec) for p in opts["entry_decorators"]):
            return f"decorator @{dec}"
    return ""


def _precise_use(d: Any, mod: Any, index: Any) -> str:
    """How ``d`` is used for sure ('' when it is not)."""
    owners = mod.loads.get(d.name, set())
    if owners - {d.name} if d.kind != "import" else owners:
        return "used in its module"
    if d.name in mod.exports:
        return "listed in __all__"
    if (mod.name, d.name) in index.precise:
        return "imported or referenced by another module"
    if mod.name in index.star_from and not d.name.startswith("_") and d.kind != "import":
        return "star-imported by another module"
    return ""


def _weak_use(d: Any, mod: Any, index: Any) -> str:
    if d.kind == "import":
        return "named in a string in this module" if d.name in mod.strings else ""
    if d.name in index.attrs:
        return "an attribute of the same name is accessed somewhere (obj.name)"
    if d.name in index.strings:
        return "named in a string literal (getattr / registry / annotation?)"
    return ""


def _confidence(d: Any, mod: Any, weak: str) -> tuple[str, str]:
    if weak:
        return "low", weak
    if d.kind == "import":
        if mod.is_init:
            return "low", "import in a package __init__ (likely a re-export)"
        if d.guarded:
            return "medium", "optional import (inside try/if) that nothing uses"
        return "high", "import that nothing in the module uses"
    if d.name.startswith("_"):
        return "high", f"private {d.kind} with no reference"
    return "medium", f"public {d.kind} with no internal reference (external callers may exist)"


def _wrapper_info(d: Any, tree_bind: dict[str, str], entries: list[str], lines: set[int]) -> dict[str, Any]:
    """Source/target API use, site lines and call share of one unused definition."""
    from ariadne.features._typing_audit_common import lines_in, matched_entry, resolve_chain

    if d.kind == "import":
        hit = matched_entry(d.target, entries) or next(
            (e for e in entries if e.startswith(d.target + ".")), None)
        return {"apis": [hit] if hit else [], "site_lines": sorted(ln for ln in lines if d.line <= ln <= d.end_line),
                "wrap_share": 1.0 if hit else 0.0}
    apis: set[str] = set()
    calls = api_calls = 0
    for n in ast.walk(d.node):
        if isinstance(n, (ast.Name, ast.Attribute)) and (e := matched_entry(resolve_chain(n, tree_bind), entries)):
            apis.add(e)
        if isinstance(n, ast.Call):
            calls += 1
            api_calls += bool(matched_entry(resolve_chain(n.func, tree_bind), entries))
    return {"apis": sorted(apis), "site_lines": lines_in(d.node, lines),
            "wrap_share": round(api_calls / calls, 2) if calls else 0.0}


def find_dead(ctx: Any, opts: dict[str, Any], min_conf: str, only_wrappers: bool) -> dict[str, Any]:
    from ariadne.features._dead_code_index import build_index
    from ariadne.features._typing_audit_common import bindings, parse_repo, redact_text, site_lines, source_line

    files, errors = parse_repo(ctx.repo, list(opts["exclude_dirs"]))
    index = build_index(files)
    declared = declared_entry_points(ctx.repo)
    api = sorted({*ctx.entries, *(str(t).strip() for t in getattr(ctx.spec, "target_api", []) or [] if str(t).strip())})
    sites = site_lines(ctx.sites)
    by_rel = {pf.rel: pf for pf in files}
    findings: list[dict[str, Any]] = []
    n_defs = n_entry = 0
    for mod in sorted({id(m): m for m in index.modules.values()}.values(), key=lambda m: m.path):
        if mod.is_test and not opts["include_tests"]:
            continue
        pf = by_rel[mod.path]
        bind = bindings(pf.tree, api) if api else {}
        text_lines = pf.text.splitlines()
        for d in mod.defs:
            n_defs += 1
            if _is_entry(d, mod, opts, declared):
                n_entry += 1
                continue
            if _precise_use(d, mod, index):
                continue
            conf, reason = _confidence(d, mod, _weak_use(d, mod, index))
            row: dict[str, Any] = {"path": mod.path, "line": d.line, "end_line": d.end_line, "module": mod.name,
                                   "name": d.name, "kind": d.kind, "confidence": conf, "reason": reason,
                                   "text": redact_text(source_line(text_lines, d.line))}
            if api:
                info = _wrapper_info(d, bind, api, sites.get(mod.path, set()))
                row.update(info, wrapper=bool(info["apis"] or info["site_lines"]))
            findings.append(row)
    floor = CONFIDENCES.index(min_conf)
    findings = [f for f in findings if CONFIDENCES.index(f["confidence"]) >= floor]
    if only_wrappers:
        findings = [f for f in findings if f.get("wrapper")]
    findings.sort(key=lambda f: (-CONFIDENCES.index(f["confidence"]), f["path"], f["line"]))
    wrappers = sorted((f for f in findings if f.get("wrapper")),
                      key=lambda f: (-f["wrap_share"], -len(f["site_lines"]), f["path"], f["line"]))
    limit = int(opts["max_items"])
    return {
        "repo": str(ctx.repo),
        "spec": getattr(ctx.spec, "id", None),
        "run": str(ctx.run_dir) if ctx.run_dir else None,
        "files_scanned": len(files),
        "parse_errors": errors,
        "definitions": n_defs,
        "entry_points": n_entry,
        "declared_entry_points": sorted(f"{m}:{n}" for m, n in declared),
        "min_confidence": min_conf,
        "counts": {
            "findings": len(findings),
            "by_confidence": {c: sum(f["confidence"] == c for f in findings) for c in CONFIDENCES},
            "by_kind": dict(sorted(Counter(f["kind"] for f in findings).items())),
            "wrappers": len(wrappers),
        },
        "findings": findings[:limit],
        "wrappers": [{k: f[k] for k in ("path", "line", "name", "kind", "confidence", "apis", "site_lines",
                                        "wrap_share")} for f in wrappers[:limit]] if api else None,
        "truncated": len(findings) > limit,
    }


def render_text(report: dict[str, Any]) -> str:
    c = report["counts"]
    out = [f"dead-code: {c['findings']} finding(s) in {report['files_scanned']} file(s) "
           f"(high {c['by_confidence']['high']}, medium {c['by_confidence']['medium']}, "
           f"low {c['by_confidence']['low']}); {report['entry_points']} entry point(s) skipped"]
    for f in report["findings"]:
        tag = f"  [wraps {', '.join(f['apis']) or 'run sites'}]" if f.get("wrapper") else ""
        out.append(f"{f['path']}:{f['line']}  {f['confidence']:<6} {f['kind']:<8} {f['name']}  -- {f['reason']}{tag}")
    if report["truncated"]:
        out.append("... (truncated; raise --max-items)")
    return "\n".join(out)


def cmd_dead_code(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._typing_audit_common import load_context

    opts = feature_config(_config(args), "dead-code", DEFAULTS)
    if args.include_tests:
        opts["include_tests"] = True
    if args.exclude_dir:
        opts["exclude_dirs"] = [*opts["exclude_dirs"], *args.exclude_dir]
    if args.max_items is not None:
        if args.max_items < 1:
            raise ValueError("--max-items must be >= 1")
        opts["max_items"] = args.max_items
    for pattern in opts["entry_decorators"]:
        try:
            re.compile(pattern)
        except re.error as e:
            raise ValueError(f"bad entry_decorators regex {pattern!r}: {e}") from e
    ctx = load_context(args.repo, args.spec, args.run)
    if args.only_wrappers and ctx.spec is None:
        raise ValueError("--only-wrappers needs --spec or --run")
    report = find_dead(ctx, opts, args.min_confidence, args.only_wrappers)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    if args.format == "text":
        print(render_text(report))
    else:
        _emit(report)
    return 1 if args.fail and report["counts"]["findings"] else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("dead-code", help="unused top-level functions/classes/imports (cross-module AST, entry "
                                         "points respected); --spec/--run flags orphaned source_api wrappers")
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="repo to scan (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None,
                   help="MigrationSpec JSON: mark findings that wrap its source/target API (default: --run's spec)")
    p.add_argument("--run", type=Path, default=None, help="run dir: its sites mark wrappers too")
    p.add_argument("--only-wrappers", action="store_true", help="keep only findings that wrap the migration's API")
    p.add_argument("--min-confidence", choices=CONFIDENCES, default="low", help="lowest confidence listed (default low)")
    p.add_argument("--format", choices=("json", "text"), default="json", help="output format (default json)")
    p.add_argument("--fail", action="store_true", help="exit 1 when findings remain")
    p.add_argument("--include-tests", action="store_true", help="also report definitions in test files")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--max-items", type=int, default=None, help="cap the findings listed (default 500)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.set_defaults(func=cmd_dead_code)
