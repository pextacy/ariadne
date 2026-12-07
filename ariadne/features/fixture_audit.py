"""Pytest fixture audit: every fixture, how it is built and used, and where definitions clash.

Usage::

    ariadne fixture-audit --repo path/to/clone                        # JSON on stdout
    ariadne fixture-audit --repo . --format md --out /tmp/fixtures.md
    ariadne fixture-audit --repo . --tests tests/unit --fail-on unused,shadowed,scope

Found statically with :mod:`ast` (nothing is imported or run) over the test files and every
``conftest.py`` that applies to them (see ``_test_inventory_common``). ``test-inventory`` lists
fixtures in passing; this command audits them:

* **fixtures**    name (``name=`` aliases honoured), file/line/class, ``scope``, ``autouse``, ``kind``
                  (``yield`` / ``return`` / ``none``), teardown (yield or ``request.addfinalizer``),
                  ``params`` count/ids, the fixtures it requests and how often it is used. Usage is
                  resolved like pytest does: closest definition wins (class > module > nearest
                  conftest.py up the directory tree); a fixture requesting its own name gets the next
                  outer definition (the override-and-extend idiom);
* **unused**      non-autouse fixtures nothing resolves to (tests, other fixtures, ``usefixtures``,
                  ``request.getfixturevalue("name")`` with a literal name);
* **shadowed**    an outer definition (conftest higher up) overridden by a nearer one for some or
                  all requesters; ``extends`` marks overrides that request the outer fixture;
* **collisions**  the same name defined twice in one scope (the later silently wins), and fixtures
                  named like pytest builtins (``tmp_path``...);
* **scope_errors** a fixture requesting a fixture of a narrower scope (pytest's ``ScopeMismatch``).

Fixtures provided via ``pytest_plugins`` modules or installed plugins are not seen; requests that
resolve to no definition and are no known builtin/plugin fixture are listed as ``unresolved``.

Exit codes: 0 ok; 1 with ``--fail-on`` when a listed category (unused, shadowed, collisions,
scope, unresolved) is non-empty; 2 bad input. Config (``features.fixture-audit``):
``test_patterns``, ``extra_fixtures`` (treated as known plugin fixtures).
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features import _test_inventory_common as tc
from ariadne.features._shared import fixture_scope_key as _scope_key

FEATURE = {
    "name": "fixture-audit",
    "summary": "pytest fixture audit via ast (conftest hierarchy aware): scope, autouse, yield/return, params, "
               "usage counts, unused, shadowed by nearer conftest, name collisions, scope mismatches",
    "commands": ["fixture-audit"],
}

DEFAULTS: dict[str, Any] = {"test_patterns": list(tc.TEST_PATTERNS), "extra_fixtures": []}
FORMATS: tuple[str, ...] = ("json", "md")
SCOPES = ("function", "class", "module", "package", "session")
FAIL_CATEGORIES = ("unused", "shadowed", "collisions", "scope", "unresolved")


@dataclass
class Fixture:
    name: str
    func: str
    path: Path
    file: str
    line: int
    cls: str | None
    scope: str
    autouse: bool
    kind: str                        # yield | return | none
    teardown: bool
    params: int | None               # None: not parametrized; -1: dynamic
    ids: list[str]
    requests: list[str]
    key: tuple[str, ...]
    uses: int = 0
    used_by: list[str] = field(default_factory=list)

    def ref(self) -> str:
        return f"{self.file}:{self.line}"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "function": self.func, "file": self.file, "line": self.line, "class": self.cls,
                "scope": self.scope, "autouse": self.autouse, "kind": self.kind, "teardown": self.teardown,
                "params": self.params, "ids": self.ids, "requests": self.requests, "uses": self.uses,
                "used_by": self.used_by[:10]}


def _decorator(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST | None:
    return next((d for d in fn.decorator_list if tc.is_fixture_decorator(d)), None)


def _kind(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, bool]:
    """(``yield``/``return``/``none``, has teardown) of a fixture body (nested defs ignored)."""
    has_yield = has_return = finalizer = False
    for node in tc.walk_no_nested(fn):
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            has_yield = True
        elif isinstance(node, ast.Return) and node.value is not None:
            has_return = True
        elif isinstance(node, ast.Call) and (tc.call_name(node) or "").endswith(".addfinalizer"):
            finalizer = True
    kind = "yield" if has_yield else "return" if has_return else "none"
    return kind, has_yield or finalizer


def _params(dec: ast.AST | None) -> tuple[int | None, list[str]]:
    if not isinstance(dec, ast.Call):
        return None, []
    node = tc.kwarg(dec, "params")
    if node is None:
        return None, []
    ids_node = tc.kwarg(dec, "ids")
    ids = [s for s in (tc.str_const(e) for e in getattr(ids_node, "elts", [])) if s] if ids_node is not None else []
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and not any(isinstance(e, ast.Starred) for e in node.elts):
        return len(node.elts), ids
    return -1, ids


def arg_names(fn: ast.FunctionDef | ast.AsyncFunctionDef, skip: set[str] | None = None) -> list[str]:
    """Parameters pytest fills with fixtures: those without defaults, minus self/cls and ``skip``."""
    a = fn.args
    positional = a.posonlyargs + a.args
    names = [p.arg for p in positional[:len(positional) - len(a.defaults)] if p.arg not in ("self", "cls")]
    names += [k.arg for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
    return [n for n in names if n not in (skip or set())]


def patch_args(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """How many leading arguments ``@mock.patch``-style decorators inject (pytest skips them too)."""
    n = 0
    for dec in fn.decorator_list:
        name = tc.call_name(dec) or ""
        if not isinstance(dec, ast.Call) or tc.kwarg(dec, "new") is not None:
            continue
        if name.endswith("patch.object") and len(dec.args) < 3:
            n += 1
        elif (name == "patch" or name.endswith(".patch")) and len(dec.args) < 2:
            n += 1
    return n


def _requests(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    names = arg_names(fn)
    return [n for n in names if n != "request"] + (["request"] if "request" in names else [])


def _dynamic_requests(fn: ast.AST) -> list[str]:
    """Literal names passed to ``request.getfixturevalue(...)``."""
    out = []
    for node in tc.walk_no_nested(fn):
        if isinstance(node, ast.Call) and (tc.call_name(node) or "").endswith(".getfixturevalue") and node.args:
            s = tc.str_const(node.args[0])
            if s:
                out.append(s)
    return out


def collect(suite: tc.Suite) -> list[Fixture]:
    out: list[Fixture] = []
    for path in suite.conftests + suite.test_files:
        tree = suite.tree(path)
        if tree is None:
            continue

        def scan(body: list[ast.stmt], cls: str | None) -> None:
            for stmt in body:
                if isinstance(stmt, tc.FuncDef):
                    name = tc.fixture_name(stmt)
                    if not name:
                        continue
                    dec = _decorator(stmt)
                    scope = (tc.str_const(tc.kwarg(dec, "scope")) if isinstance(dec, ast.Call) else None) or "function"
                    kind, teardown = _kind(stmt)
                    n_params, ids = _params(dec)
                    out.append(Fixture(name, stmt.name, path, suite.rel(path), stmt.lineno, cls, scope,
                                       tc.fixture_autouse(stmt), kind, teardown, n_params, ids, _requests(stmt),
                                       _scope_key(path, cls)))
                elif isinstance(stmt, ast.ClassDef):
                    scan(stmt.body, f"{cls}.{stmt.name}" if cls else stmt.name)

        scan(tree.body, None)
    return out


def _rank(f: Fixture, path: Path, cls: str | None) -> int | None:
    """How close definition ``f`` is to a requester in ``path``/``cls`` (None: not visible)."""
    rp = path.resolve()
    key = f.key
    if key[0] == "class":
        if key[1] == rp.as_posix() and cls and (cls == key[2] or cls.startswith(key[2] + ".")):
            return 10_000 + key[2].count(".")
        return None
    if key[0] == "file":
        return 9_000 if key[1] == rp.as_posix() else None
    d = Path(key[1])
    return len(d.parts) if d == rp.parent or d in rp.parents else None


def candidates(by_name: dict[str, list[Fixture]], name: str, path: Path, cls: str | None) -> list[Fixture]:
    """Visible definitions of ``name`` for a requester, closest first."""
    ranked = [(r, f) for f in by_name.get(name, []) if (r := _rank(f, path, cls)) is not None]
    # within one scope the later definition wins
    return [f for _, f in sorted(ranked, key=lambda rf: (-rf[0], -rf[1].line))]


def resolve(by_name: dict[str, list[Fixture]], name: str, path: Path, cls: str | None,
            requester: Fixture | None = None) -> Fixture | None:
    cands = candidates(by_name, name, path, cls)
    if requester is not None and requester.name == name:
        # a fixture requesting its own name gets the next outer definition
        idx = next((i for i, f in enumerate(cands) if f is requester), None)
        cands = cands[idx + 1:] if idx is not None else [f for f in cands if f is not requester]
    return cands[0] if cands else None


def audit(suite: tc.Suite, conf: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features.test_inventory import BUILTIN_FIXTURES, PLUGIN_FIXTURES, parametrize_info

    fixtures = collect(suite)
    by_name: dict[str, list[Fixture]] = defaultdict(list)
    for f in fixtures:
        by_name[f.name].append(f)
    known = BUILTIN_FIXTURES | PLUGIN_FIXTURES | set(conf.get("extra_fixtures") or [])
    unresolved: dict[str, list[str]] = defaultdict(list)
    shadow_hits: dict[tuple[int, int], list[str]] = defaultdict(list)
    scope_errors: list[dict[str, Any]] = []
    builtin_used: dict[str, int] = defaultdict(int)

    def request(name: str, path: Path, cls: str | None, where: str, requester: Fixture | None = None) -> None:
        target = resolve(by_name, name, path, cls, requester)
        if target is None:
            if name in known:
                builtin_used[name] += 1
            else:
                unresolved[name].append(where)
            return
        target.uses += 1
        target.used_by.append(where)
        visible = candidates(by_name, name, path, cls)
        for outer in visible:
            if outer is not target and outer.key != target.key and outer is not requester:
                shadow_hits[(id(target), id(outer))].append(where)
        if requester is not None and SCOPES.index(_scope(requester)) > SCOPES.index(_scope(target)):
            scope_errors.append({"fixture": requester.name, "scope": requester.scope, "at": requester.ref(),
                                 "requests": target.name, "requested_scope": target.scope,
                                 "defined_at": target.ref()})

    for f in fixtures:
        for name in f.requests + _dynamic_requests_of(suite, f):
            if name == "request":
                continue
            request(name, f.path, f.cls, f"{f.ref()} (fixture {f.name})", f)

    n_tests = 0
    for path in suite.test_files:
        tree = suite.tree(path)
        if tree is None:
            continue
        rel = suite.rel(path)
        for item in tc.iter_tests(path, tree):
            n_tests += 1
            where = f"{rel}:{item.lineno} ({item.qualname})"
            direct: set[str] = set()
            names: list[str] = []
            for dec in item.decorators():
                m = tc.mark_name(dec)
                if m == "parametrize" and isinstance(dec, ast.Call):
                    info = parametrize_info(dec)
                    direct |= {n for n in info["argnames"] if n not in info["indirect"]}
                elif m == "usefixtures" and isinstance(dec, ast.Call):
                    names += [s for s in (tc.str_const(a) for a in dec.args) if s]
            if not item.unittest:
                names += arg_names(item.node, direct)[patch_args(item.node):]
            names += _dynamic_requests(item.node)
            for name in names:
                request(name, path, item.cls, where)
        for node in tree.body:  # module-level pytestmark usefixtures
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets):
                for dec in (node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]):
                    if tc.mark_name(dec) == "usefixtures" and isinstance(dec, ast.Call):
                        for s in (tc.str_const(a) for a in dec.args):
                            if s:
                                request(s, path, None, f"{rel}:{node.lineno} (pytestmark)")

    by_id = {id(f): f for f in fixtures}
    shadowed = []
    for (tid, oid), where in sorted(shadow_hits.items(), key=lambda kv: (by_id[kv[0][1]].ref(), by_id[kv[0][0]].ref())):
        inner, outer = by_id[tid], by_id[oid]
        shadowed.append({"name": inner.name, "outer": outer.ref(), "outer_scope": outer.scope,
                         "inner": inner.ref(), "inner_scope": inner.scope,
                         "extends": inner.name in inner.requests, "requesters": len(where), "examples": where[:3]})
    collisions = _collisions(by_name, BUILTIN_FIXTURES)
    unused = [{"name": f.name, "at": f.ref(), "scope": f.scope}
              for f in fixtures if not f.uses and not f.autouse]
    rows = [f.to_dict() for f in sorted(fixtures, key=lambda f: (f.file, f.line))]
    totals = {"fixtures": len(fixtures), "tests": n_tests, "conftests": len(suite.conftests),
              "autouse": sum(f.autouse for f in fixtures), "yield": sum(f.kind == "yield" for f in fixtures),
              "return": sum(f.kind == "return" for f in fixtures), "none": sum(f.kind == "none" for f in fixtures),
              "parametrized": sum(f.params is not None for f in fixtures),
              "by_scope": {s: sum(_scope(f) == s for f in fixtures) for s in SCOPES},
              "unused": len(unused), "shadowed": len(shadowed), "collisions": len(collisions),
              "scope_errors": len(scope_errors), "unresolved": len(unresolved)}
    return {**tc.suite_header(suite), "totals": totals, "fixtures": rows, "unused": unused,
            "shadowed": shadowed, "collisions": collisions, "scope_errors": scope_errors,
            "unresolved": [{"name": n, "count": len(w), "requested_at": w[:5]} for n, w in sorted(unresolved.items())],
            "builtin_or_plugin_used": dict(sorted(builtin_used.items())),
            "conftests": [suite.rel(c) for c in suite.conftests], "parse_errors": dict(suite.parse_errors)}


def _scope(f: Fixture) -> str:
    return f.scope if f.scope in SCOPES else "function"


def _dynamic_requests_of(suite: tc.Suite, f: Fixture) -> list[str]:
    tree = suite.tree(f.path)
    if tree is None:
        return []
    for node in ast.walk(tree):
        if isinstance(node, tc.FuncDef) and node.lineno == f.line and node.name == f.func:
            return _dynamic_requests(node)
    return []


def _collisions(by_name: dict[str, list[Fixture]], builtins: set[str]) -> list[dict[str, Any]]:
    out = []
    for name, defs in sorted(by_name.items()):
        same: dict[tuple[str, ...], list[Fixture]] = defaultdict(list)
        for f in defs:
            same[f.key].append(f)
        for group in same.values():
            if len(group) > 1:
                group = sorted(group, key=lambda f: f.line)
                out.append({"name": name, "kind": "duplicate_in_scope", "at": [f.ref() for f in group],
                            "winner": group[-1].ref(),
                            "detail": "defined more than once in the same scope; only the last one is used"})
        if name in builtins:
            out.append({"name": name, "kind": "shadows_builtin", "at": sorted(f.ref() for f in defs), "winner": None,
                        "detail": f"overrides pytest's builtin fixture '{name}'"})
    return out


def render_md(rep: dict[str, Any]) -> str:
    _cell = tc.md_cell
    t = rep["totals"]
    out = ["# Fixture audit", "",
           f"{t['fixtures']} fixtures ({t['autouse']} autouse, {t['yield']} yield, {t['parametrized']} parametrized) "
           f"across {t['conftests']} conftest(s) and {rep['n_test_files']} test files; {t['tests']} tests.", "",
           "| scope | " + " | ".join(SCOPES) + " |", "|---|" + "---:|" * len(SCOPES),
           "| fixtures | " + " | ".join(str(t["by_scope"][s]) for s in SCOPES) + " |", "",
           "## Fixtures", "", "| fixture | where | scope | kind | autouse | params | uses |",
           "|---|---|---|---|---|---:|---:|"]
    for f in rep["fixtures"]:
        params = "" if f["params"] is None else ("dynamic" if f["params"] < 0 else f["params"])
        out.append(f"| `{_cell(f['name'])}` | `{_cell(f['file'])}:{f['line']}` | {_cell(f['scope'])} | {f['kind']} | "
                   f"{'yes' if f['autouse'] else ''} | {params} | {f['uses']} |")
    if rep["unused"]:
        out += ["", "## Unused", ""] + [f"- `{_cell(u['name'])}` at `{_cell(u['at'])}`" for u in rep["unused"]]
    if rep["shadowed"]:
        out += ["", "## Shadowed", "", "| fixture | outer | inner | extends | requesters |", "|---|---|---|---|---:|"]
        out += [f"| `{_cell(s['name'])}` | `{_cell(s['outer'])}` | `{_cell(s['inner'])}` | "
                f"{'yes' if s['extends'] else 'no'} | {s['requesters']} |" for s in rep["shadowed"]]
    if rep["collisions"]:
        out += ["", "## Collisions", ""] + [f"- `{_cell(c['name'])}` ({c['kind']}): {_cell(', '.join(c['at']))}"
                                             for c in rep["collisions"]]
    if rep["scope_errors"]:
        out += ["", "## Scope mismatches", ""] + [
            f"- `{_cell(e['fixture'])}` ({_cell(e['scope'])}, `{_cell(e['at'])}`) requests `{_cell(e['requests'])}` "
            f"({_cell(e['requested_scope'])})" for e in rep["scope_errors"]]
    if rep["unresolved"]:
        out += ["", "## Unresolved", ""] + [f"- `{_cell(u['name'])}` ({u['count']}x)" for u in rep["unresolved"]]
    return "\n".join(out) + "\n"


def _fail_on(text: str | None) -> list[str]:
    if not text:
        return []
    cats = [c.strip() for c in text.split(",") if c.strip()]
    bad = [c for c in cats if c not in FAIL_CATEGORIES]
    if bad:
        raise ValueError(f"--fail-on: unknown categor{'y' if len(bad) == 1 else 'ies'} {', '.join(bad)} "
                         f"(choose from {', '.join(FAIL_CATEGORIES)})")
    return cats


def cmd_fixture_audit(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    fail_on = _fail_on(args.fail_on)
    suite = tc.discover(args.repo, args.tests, conf["test_patterns"])
    rep = audit(suite, conf)
    key = {"unused": "unused", "shadowed": "shadowed", "collisions": "collisions", "scope": "scope_errors",
           "unresolved": "unresolved"}
    failing = [c for c in fail_on if rep[key[c]]]
    rep["check"] = {"fail_on": fail_on, "failing": failing, "passed": not failing}
    rendered = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2) + "\n"
    tc.emit(args, rendered, {"totals": rep["totals"], "check": rep["check"]})
    return 1 if failing else 0


def register(sub: Any) -> None:
    p = sub.add_parser("fixture-audit", help="pytest fixture audit: scope, autouse, yield/return, params, usage, "
                                             "unused, shadowed, collisions, scope mismatches",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_args(p, FORMATS)
    p.add_argument("--fail-on", default=None, metavar="CATS",
                   help="comma list of " + ", ".join(FAIL_CATEGORIES) + ": exit 1 when any is non-empty")
    p.set_defaults(func=cmd_fixture_audit)
