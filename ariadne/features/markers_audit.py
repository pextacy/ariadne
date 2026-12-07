"""Pytest markers: used vs registered, typos, unused registrations, ``--strict-markers`` readiness.

Usage::

    ariadne markers --repo path/to/clone                      # JSON on stdout
    ariadne markers --repo . --format md --out /tmp/markers.md
    ariadne markers --repo . --fail-on-unknown                # CI gate: exit 1 on unknown markers

Registrations are read from every place pytest takes them (first config file found is pytest's
choice; all are reported with their source): ``pytest.ini`` ``[pytest]``, ``pyproject.toml``
``[tool.pytest.ini_options]``, ``setup.cfg`` ``[tool:pytest]``, ``tox.ini`` ``[pytest]`` and
``config.addinivalue_line("markers", "name(args): help")`` calls in conftest.py files (usually in
``pytest_configure``).

Uses are found with :mod:`ast` in test files and conftests: ``@pytest.mark.X`` / ``@mark.X`` on
functions and classes, module ``pytestmark``, ``pytest.param(..., marks=...)``,
``request.node.add_marker(...)`` / ``applymarker(...)`` and any other ``pytest.mark.X`` expression.

Reported:

* **used**          every marker with its use count and first locations, and its status:
                    ``builtin`` (skip, xfail, parametrize...), ``plugin`` (asyncio, django_db...),
                    ``registered`` or ``unknown``;
* **unknown**       used markers that are neither builtin, plugin nor registered, each with close-match
                    suggestions (``difflib``) from the registered/builtin/plugin names, so typos like
                    ``parametrise`` or ``slwo`` stand out (``likely_typo``);
* **unused**        registered markers nothing uses;
* **duplicates**    markers registered more than once (in different sources or twice in one);
* **strict**        whether ``--strict-markers`` (in ``addopts``) or ``strict_markers``/``strict`` is
                    already on, and ``ready``: true when turning it on would not break collection.

Exit codes: 0 ok; 1 with ``--fail-on-unknown`` when an unknown marker is used; 2 bad input. Config
(``features.markers``): ``test_patterns``, ``extra_markers`` (treated as registered), ``cutoff``
(difflib similarity, default 0.75).
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from ariadne.features import _test_inventory_common as tc

FEATURE = {
    "name": "markers",
    "summary": "pytest markers used vs registered (ini/pyproject/setup.cfg/tox.ini/conftest addinivalue_line): "
               "unknown markers with typo suggestions, unused registrations, --strict-markers readiness",
    "commands": ["markers"],
}

DEFAULTS: dict[str, Any] = {"test_patterns": list(tc.TEST_PATTERNS), "extra_markers": [], "cutoff": 0.75}
FORMATS: tuple[str, ...] = ("json", "md")
BUILTIN_MARKERS = {"skip", "skipif", "xfail", "parametrize", "usefixtures", "filterwarnings", "tryfirst", "trylast"}
PLUGIN_MARKERS = {"asyncio", "anyio", "django_db", "timeout", "flaky", "order", "dependency", "benchmark",
                  "freeze_time", "vcr", "httpx_mock", "trio", "repeat", "forked", "xdist_group", "no_cover",
                  "respx", "default_cassette", "block_network", "enable_socket", "allow_hosts", "datafiles",
                  "first", "last", "run", "incremental", "urls", "ignore_template_errors"}
INI_SOURCES = (("pytest.ini", "pytest"), ("pyproject.toml", None), ("tox.ini", "pytest"), ("setup.cfg", "tool:pytest"))
_NAME_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)")
_MARKER_ATTRS = {"mark"}


def marker_names(text: str) -> list[str]:
    """Names from a ``markers`` ini value (one ``name(args): help`` per line)."""
    out = []
    for line in text.splitlines():
        m = _NAME_RE.match(line)
        if m:
            out.append(m.group(1))
    return out


def _toml_ini_options(path: Path) -> dict[str, Any] | None:
    """``[tool.pytest.ini_options]`` of a pyproject.toml, None when absent or not a table."""
    from ariadne.features._init_project_detect import read_toml

    node: Any = read_toml(path)
    for key in ("tool", "pytest", "ini_options"):
        node = node.get(key) if isinstance(node, dict) else None
    return node if isinstance(node, dict) else None


def _ini_value(repo: Path, fname: str, section: str | None, key: str) -> str | None:
    from ariadne.features._init_project_detect import read_ini

    path = repo / fname
    if not path.is_file():
        return None
    if section is None:
        opts = _toml_ini_options(path)
        if opts is None or key not in opts:
            return None
        v = opts[key]
        return "\n".join(map(str, v)) if isinstance(v, list) else str(v)
    cp = read_ini(path)
    if cp is None or not cp.has_option(section, key):
        return None
    return cp.get(section, key)


def config_file(repo: Path) -> str | None:
    """The file pytest would take its ini options from (pytest.ini > pyproject > tox.ini > setup.cfg)."""
    from ariadne.features._init_project_detect import read_ini

    for fname, section in INI_SOURCES:
        path = repo / fname
        if not path.is_file():
            continue
        if section is None:
            if _toml_ini_options(path) is not None:
                return fname
        elif fname == "pytest.ini":
            return fname
        else:
            cp = read_ini(path)
            if cp is not None and cp.has_section(section):
                return fname
    return None


def ini_registrations(repo: Path) -> list[dict[str, Any]]:
    out = []
    for fname, section in INI_SOURCES:
        text = _ini_value(repo, fname, section, "markers")
        if text is None:
            continue
        where = f"{fname} [{section or 'tool.pytest.ini_options'}]"
        for name in marker_names(text):
            out.append({"name": name, "source": where})
    return out


def conftest_registrations(suite: tc.Suite) -> list[dict[str, Any]]:
    """``config.addinivalue_line("markers", "...")`` calls in conftest.py files."""
    out = []
    for path in suite.conftests:
        tree = suite.tree(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "addinivalue_line" and len(node.args) >= 2):
                continue
            if tc.str_const(node.args[0]) != "markers":
                continue
            text = tc.str_const(node.args[1])
            if text is None:
                continue
            for name in marker_names(text)[:1]:
                out.append({"name": name, "source": f"{suite.rel(path)}:{node.lineno}"})
    return out


def strict_status(repo: Path) -> dict[str, Any]:
    src = config_file(repo)
    addopts = strict_opt = strict_all = None
    if src:
        section = dict(INI_SOURCES)[src]
        addopts = _ini_value(repo, src, section, "addopts")
        strict_opt = _ini_value(repo, src, section, "strict_markers")
        strict_all = _ini_value(repo, src, section, "strict")
    tokens = (addopts or "").replace(",", " ").split()
    via = []
    if "--strict-markers" in tokens or "--strict" in tokens:
        via.append("addopts")
    if str(strict_opt).strip().lower() in ("true", "1", "yes"):
        via.append("strict_markers")
    if str(strict_all).strip().lower() in ("true", "1", "yes"):
        via.append("strict")
    return {"config_file": src, "enabled": bool(via), "via": via}


def _mark_from(node: ast.AST) -> str | None:
    """``X`` for ``pytest.mark.X`` / ``mark.X`` / ``pytest.mark.X(...)`` expressions."""
    name = tc.dotted(node.func if isinstance(node, ast.Call) else node)
    if not name:
        return None
    parts = name.split(".")
    if len(parts) >= 2 and parts[-2] in _MARKER_ATTRS and parts[0] in ("pytest", "mark", "_pytest"):
        return parts[-1]
    return None


def collect_uses(suite: tc.Suite) -> dict[str, list[str]]:
    """Marker name -> locations (``file:line (context)``) of every ``pytest.mark.X`` expression."""
    uses: dict[str, list[str]] = defaultdict(list)
    for path in suite.test_files + suite.conftests:
        tree = suite.tree(path)
        if tree is None:
            continue
        rel = suite.rel(path)
        seen: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Attribute, ast.Call)) and id(node) not in seen:
                name = _mark_from(node)
                if name is None:
                    continue
                if isinstance(node, ast.Call):
                    seen.add(id(node.func))
                uses[name].append(f"{rel}:{node.lineno}")
    return uses


def audit(suite: tc.Suite, conf: dict[str, Any]) -> dict[str, Any]:
    regs = ini_registrations(suite.repo) + conftest_registrations(suite)
    extra = [str(m) for m in conf.get("extra_markers") or []]
    regs += [{"name": m, "source": "config features.markers.extra_markers"} for m in extra]
    reg_sources: dict[str, list[str]] = defaultdict(list)
    for r in regs:
        reg_sources[r["name"]].append(r["source"])
    uses = collect_uses(suite)
    known = sorted(set(reg_sources) | BUILTIN_MARKERS | PLUGIN_MARKERS)
    cutoff = float(conf["cutoff"])

    def status(name: str) -> str:
        if name in BUILTIN_MARKERS:
            return "builtin"
        if name in reg_sources:
            return "registered"
        if name in PLUGIN_MARKERS:
            return "plugin"
        return "unknown"

    used = []
    unknown = []
    for name in sorted(uses, key=lambda n: (-len(uses[n]), n)):
        st = status(name)
        row = {"name": name, "count": len(uses[name]), "status": st, "locations": sorted(uses[name])[:5]}
        used.append(row)
        if st == "unknown":
            suggestions = difflib.get_close_matches(name, [k for k in known if k != name], n=3, cutoff=cutoff)
            unknown.append({"name": name, "count": len(uses[name]), "locations": sorted(uses[name])[:10],
                            "suggestions": suggestions, "likely_typo": bool(suggestions)})
    unused = [{"name": n, "sources": reg_sources[n]} for n in sorted(reg_sources)
              if n not in uses and n not in BUILTIN_MARKERS]
    duplicates = [{"name": n, "sources": s} for n, s in sorted(reg_sources.items()) if len(s) > 1]
    builtin_registered = sorted(n for n in reg_sources if n in BUILTIN_MARKERS)
    strict = strict_status(suite.repo)
    strict["ready"] = not unknown
    strict["blocking"] = [u["name"] for u in unknown]
    totals = {"markers_used": len(used), "uses": sum(r["count"] for r in used), "registered": len(reg_sources),
              "unknown": len(unknown), "likely_typos": sum(u["likely_typo"] for u in unknown),
              "unused_registered": len(unused), "duplicates": len(duplicates)}
    return {**tc.suite_header(suite), "totals": totals, "strict_markers": strict,
            "registered": [{"name": n, "sources": s} for n, s in sorted(reg_sources.items())],
            "used": used, "unknown": unknown, "unused": unused, "duplicates": duplicates,
            "builtin_registered": builtin_registered, "parse_errors": dict(suite.parse_errors)}


def render_md(rep: dict[str, Any]) -> str:
    t, s = rep["totals"], rep["strict_markers"]
    cell = tc.md_cell
    state = "on" if s["enabled"] else "off"
    out = ["# Pytest markers", "",
           f"{t['markers_used']} markers used {t['uses']} times; {t['registered']} registered; "
           f"**{t['unknown']} unknown** ({t['likely_typos']} likely typos); {t['unused_registered']} registered "
           f"but unused.", "",
           f"`--strict-markers`: {state}" + (f" (via {', '.join(s['via'])})" if s["via"] else "") +
           f"; ready: **{'yes' if s['ready'] else 'no'}**" + (f" (config: `{cell(s['config_file'])}`)" if s['config_file'] else ""),
           "", "| marker | uses | status |", "|---|---:|---|"]
    out += [f"| `{cell(r['name'])}` | {r['count']} | {r['status']} |" for r in rep["used"]]
    if rep["unknown"]:
        out += ["", "## Unknown markers", "", "| marker | uses | did you mean | first use |", "|---|---:|---|---|"]
        out += [f"| `{cell(u['name'])}` | {u['count']} | {', '.join(f'`{x}`' for x in u['suggestions']) or '-'} | "
                f"`{cell(u['locations'][0])}` |" for u in rep["unknown"]]
    if rep["unused"]:
        out += ["", "## Registered but unused", ""] + [f"- `{cell(u['name'])}` ({cell(', '.join(u['sources']))})"
                                                       for u in rep["unused"]]
    if rep["duplicates"]:
        out += ["", "## Registered more than once", ""] + [f"- `{cell(d['name'])}`: {cell(', '.join(d['sources']))}"
                                                           for d in rep["duplicates"]]
    return "\n".join(out) + "\n"


def cmd_markers(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    if not 0 < float(conf["cutoff"]) <= 1:
        raise ValueError("features.markers.cutoff must be in (0, 1]")
    suite = tc.discover(args.repo, args.tests, conf["test_patterns"])
    rep = audit(suite, conf)
    failing = bool(args.fail_on_unknown and rep["unknown"])
    rep["check"] = {"fail_on_unknown": args.fail_on_unknown, "passed": not failing}
    rendered = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2) + "\n"
    tc.emit(args, rendered, {"totals": rep["totals"], "strict_markers": rep["strict_markers"], "check": rep["check"]})
    return 1 if failing else 0


def register(sub: Any) -> None:
    p = sub.add_parser("markers", help="pytest markers used vs registered: unknown/typo markers, unused "
                                       "registrations, --strict-markers readiness",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_args(p, FORMATS)
    p.add_argument("--fail-on-unknown", action="store_true", help="exit 1 when an unknown marker is used")
    p.set_defaults(func=cmd_markers)
