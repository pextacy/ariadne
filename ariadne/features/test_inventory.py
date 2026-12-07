"""Test inventory: what pytest would collect from a repo's test suite, found statically (``ast``).

Usage::

    ariadne test-inventory --repo path/to/clone                       # JSON on stdout
    ariadne test-inventory --repo . --format tree                     # file > class > test outline
    ariadne test-inventory --repo . --format md --out /tmp/inv.md     # markdown tables
    ariadne test-inventory --repo . --tests tests/unit tests/test_x.py --strict

Discovery follows pytest's defaults (see ``_test_inventory_common``): ``test_*.py``/``*_test.py``
files under the configured ``testpaths`` or the auto-detected ``tests``/``test`` dirs, module
level ``test*`` functions, ``Test*`` classes without ``__init__`` and ``unittest.TestCase``
subclasses. Nothing is imported or executed.

Reported:

* **totals / files / classes**  test functions per file and class, and their parametrized case count;
* **tests**     every test with its line, markers, fixtures and ``cases``: the product of the lengths of
                its literal ``@pytest.mark.parametrize`` argvalue lists (class marks included). A
                non-literal argvalues list makes the count ``null`` (``dynamic``); it counts as 1 in totals;
* **markers**   how many tests carry each marker (function, class and module ``pytestmark``) and the
                custom ones not registered in the pytest ``markers`` ini option;
* **fixtures**  every ``@pytest.fixture`` defined in test modules and conftest.py files, how often each
                is requested (test arguments, other fixtures, ``usefixtures``), the unused ones, and the
                requested names that resolve to no visible definition. Resolution is conftest-aware: a
                conftest.py applies to its directory and below, a module/class fixture to its module/class.
                Builtin pytest fixtures and well-known plugin fixtures (``mocker``...) are told apart.

Exit codes: 0 ok; 1 with ``--strict`` when a file does not parse, a custom marker is unregistered or a
fixture resolves nowhere (and is no known plugin fixture); 2 bad input.

Config (``features.test-inventory``, optional): ``test_patterns``, ``function_prefix``,
``class_prefix``, ``extra_markers`` (treated as registered), ``extra_fixtures`` (treated as known).
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ariadne.features import _test_inventory_common as tc
from ariadne.features._shared import fixture_scope_key as _scope_key

FEATURE = {
    "name": "test-inventory",
    "summary": "static pytest-style test discovery: tests per file/class, parametrize case counts, markers, "
               "conftest-aware fixture definitions/usage (json, md or tree)",
    "commands": ["test-inventory"],
}

DEFAULTS: dict[str, Any] = {"test_patterns": list(tc.TEST_PATTERNS), "function_prefix": "test",
                            "class_prefix": "Test", "extra_markers": [], "extra_fixtures": []}
FORMATS: tuple[str, ...] = ("json", "md", "tree")
BUILTIN_MARKERS = {"skip", "skipif", "xfail", "parametrize", "usefixtures", "filterwarnings", "tryfirst", "trylast"}
PLUGIN_MARKERS = {"asyncio", "anyio", "django_db", "timeout", "flaky", "order", "dependency", "benchmark",
                  "freeze_time", "vcr", "httpx_mock", "trio", "repeat", "forked", "xdist_group", "no_cover"}
BUILTIN_FIXTURES = {"request", "tmp_path", "tmp_path_factory", "tmpdir", "tmpdir_factory", "monkeypatch", "capsys",
                    "capsysbinary", "capfd", "capfdbinary", "caplog", "recwarn", "pytestconfig", "record_property",
                    "record_xml_attribute", "record_testsuite_property", "cache", "doctest_namespace", "testdir",
                    "pytester", "subtests"}
PLUGIN_FIXTURES = {"mocker", "class_mocker", "module_mocker", "package_mocker", "session_mocker", "event_loop",
                   "event_loop_policy", "unused_tcp_port", "requests_mock", "httpx_mock", "respx_mock", "responses",
                   "aioresponses", "benchmark", "freezer", "time_machine", "httpserver", "settings", "client",
                   "async_client", "rf", "db", "transactional_db", "django_db_setup", "admin_client", "live_server",
                   "anyio_backend", "loop", "aiohttp_client", "faker", "snapshot", "datadir", "shared_datadir",
                   "vcr", "vcr_config", "worker_id", "testrun_uid", "celery_app", "celery_worker"}


def _argnames(node: ast.AST | None) -> list[str]:
    s = tc.str_const(node)
    if s is not None:
        return [a.strip() for a in s.split(",") if a.strip()]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [v for v in (tc.str_const(e) for e in node.elts) if v]
    return []


def parametrize_info(dec: ast.Call) -> dict[str, Any]:
    """argnames, literal case count (``None`` when dynamic) and indirect names of one parametrize mark."""
    args = list(dec.args)
    names = _argnames(args[0] if args else tc.kwarg(dec, "argnames"))
    values = args[1] if len(args) > 1 else tc.kwarg(dec, "argvalues")
    count: int | None = None
    if isinstance(values, (ast.List, ast.Tuple, ast.Set)) and not any(isinstance(e, ast.Starred) for e in values.elts):
        count = len(values.elts)
    elif isinstance(values, ast.Dict):
        count = len(values.keys)
    indirect_node = tc.kwarg(dec, "indirect")
    indirect: list[str] = []
    if isinstance(indirect_node, ast.Constant) and indirect_node.value is True:
        indirect = list(names)
    elif isinstance(indirect_node, (ast.List, ast.Tuple)):
        indirect = [v for v in (tc.str_const(e) for e in indirect_node.elts) if v]
    return {"argnames": names, "count": count, "indirect": indirect}


def module_marks(tree: ast.Module) -> list[ast.AST]:
    """The marks of a module-level ``pytestmark = mark`` / ``[mark, ...]``."""
    for stmt in tree.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets) and stmt.value is not None:
                v = stmt.value
                return list(v.elts) if isinstance(v, (ast.List, ast.Tuple)) else [v]
    return []


def collect_fixture_defs(suite: tc.Suite) -> list[dict[str, Any]]:
    defs: list[dict[str, Any]] = []
    for path in suite.conftests + suite.test_files:
        tree = suite.tree(path)
        if tree is None:
            continue

        def scan(path: Path, body: list[ast.stmt], cls: str | None) -> None:
            for stmt in body:
                if isinstance(stmt, tc.FuncDef):
                    name = tc.fixture_name(stmt)
                    if name:
                        scope = "function"
                        for dec in stmt.decorator_list:
                            if isinstance(dec, ast.Call) and tc.is_fixture_decorator(dec):
                                scope = tc.str_const(tc.kwarg(dec, "scope")) or scope
                        defs.append({"name": name, "file": suite.rel(path), "line": stmt.lineno, "class": cls,
                                     "scope": scope, "autouse": tc.fixture_autouse(stmt),
                                     "requests": _fixture_params(stmt), "_key": _scope_key(path, cls),
                                     "_path": path})
                elif isinstance(stmt, ast.ClassDef) and cls is None:
                    scan(path, stmt.body, stmt.name)

        scan(path, tree.body, None)
    return defs


def _fixture_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    a = fn.args
    positional = a.posonlyargs + a.args
    n_default = len(a.defaults)
    names = [p.arg for p in positional[:len(positional) - n_default] if p.arg not in ("self", "cls")]
    names += [k.arg for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
    return names


def _visible(defs_by_name: dict[str, list[dict[str, Any]]], name: str, path: Path, cls: str | None) -> dict | None:
    """The definition pytest would pick for ``name`` requested from ``path``/``cls`` (closest wins)."""
    rp = path.resolve()
    best: tuple[int, dict[str, Any]] | None = None
    for d in defs_by_name.get(name, []):
        key = d["_key"]
        rank = None
        if key[0] == "class" and key[1] == rp.as_posix() and cls and (cls == key[2] or cls.startswith(key[2] + ".")):
            rank = 10_000
        elif key[0] == "file" and key[1] == rp.as_posix():
            rank = 9_000
        elif key[0] == "dir":
            d_path = Path(key[1])
            if d_path == rp.parent or d_path in rp.parents:
                rank = len(d_path.parts)
        if rank is not None and (best is None or rank > best[0]):
            best = (rank, d)
    return best[1] if best else None


def build_inventory(suite: tc.Suite, conf: dict[str, Any]) -> dict[str, Any]:
    fprefix, cprefix = str(conf["function_prefix"]), str(conf["class_prefix"])
    defs = collect_fixture_defs(suite)
    defs_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in defs:
        defs_by_name[d["name"]].append(d)
    known_fixtures = BUILTIN_FIXTURES | PLUGIN_FIXTURES | set(conf.get("extra_fixtures") or [])
    use_count: Counter[int] = Counter()
    unresolved: dict[str, list[str]] = defaultdict(list)
    builtin_used: Counter[str] = Counter()

    def request(name: str, path: Path, cls: str | None, where: str) -> None:
        d = _visible(defs_by_name, name, path, cls)
        if d is not None:
            use_count[id(d)] += 1
        elif name in known_fixtures:
            builtin_used[name] += 1
        else:
            unresolved[name].append(where)

    for d in defs:  # fixtures requesting fixtures
        for name in d["requests"]:
            if name != d["name"]:
                request(name, d["_path"], d["class"], f"{d['file']}:{d['line']} (fixture {d['name']})")

    tests: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    marker_counts: Counter[str] = Counter()
    for path in suite.test_files:
        tree = suite.tree(path)
        if tree is None:
            continue
        mod_marks = module_marks(tree)
        rel = suite.rel(path)
        file_row: dict[str, Any] = {"path": rel, "tests": 0, "cases": 0, "module_functions": 0, "classes": []}
        classes: dict[str, dict[str, Any]] = {}
        for item in tc.iter_tests(path, tree, function_prefix=fprefix, class_prefix=cprefix):
            decs = mod_marks + item.decorators()
            markers: list[str] = []
            params: list[dict[str, Any]] = []
            usefixtures: list[str] = []
            for dec in decs:
                m = tc.mark_name(dec)
                if not m:
                    continue
                markers.append(m)
                if m == "parametrize" and isinstance(dec, ast.Call):
                    params.append(parametrize_info(dec))
                elif m == "usefixtures" and isinstance(dec, ast.Call):
                    usefixtures += [s for s in (tc.str_const(a) for a in dec.args) if s]
            if item.unittest:
                markers += _unittest_marks(item)
            counts = [p["count"] for p in params]
            cases: int | None = 1
            for c in counts:
                cases = None if cases is None or c is None else cases * max(c, 1)
            direct_params = {n for p in params for n in p["argnames"] if n not in p["indirect"]}
            fixtures = [] if item.unittest else [n for n in _fixture_params(item.node)[_mock_patch_args(item):]
                                                 if n not in direct_params]
            where = f"{rel}:{item.lineno} ({item.qualname})"
            for name in fixtures + usefixtures:
                request(name, path, item.cls, where)
            uniq_markers = sorted(set(markers))
            marker_counts.update(uniq_markers)
            n_cases = cases if cases is not None else 1
            tests.append({"file": rel, "name": item.qualname, "line": item.lineno, "class": item.cls,
                          "unittest": item.unittest, "async": isinstance(item.node, ast.AsyncFunctionDef),
                          "cases": cases, "dynamic": cases is None,
                          "parametrize": [{"argnames": p["argnames"], "count": p["count"]} for p in params],
                          "markers": uniq_markers, "fixtures": fixtures + usefixtures})
            file_row["tests"] += 1
            file_row["cases"] += n_cases
            if item.cls:
                c = classes.setdefault(item.cls, {"name": item.cls, "line": item.classes[-1].lineno, "tests": 0,
                                                  "cases": 0, "unittest": item.unittest})
                c["tests"] += 1
                c["cases"] += n_cases
            else:
                file_row["module_functions"] += 1
        file_row["classes"] = sorted(classes.values(), key=lambda c: c["line"])
        files.append(file_row)

    registered = _registered_markers(suite.repo) | set(conf.get("extra_markers") or [])
    unregistered = sorted(m for m in marker_counts
                          if m not in BUILTIN_MARKERS and m not in PLUGIN_MARKERS and m not in registered
                          and not m.startswith("unittest_"))
    defined = [{k: v for k, v in d.items() if not k.startswith("_")} | {"uses": use_count[id(d)]} for d in defs]
    unused = [{"name": d["name"], "file": d["file"], "line": d["line"]} for d in defined
              if not d["uses"] and not d["autouse"]]
    totals = {"files": len(files), "tests": len(tests), "cases": sum(f["cases"] for f in files),
              "classes": sum(len(f["classes"]) for f in files),
              "unittest_tests": sum(t["unittest"] for t in tests),
              "parametrized_tests": sum(bool(t["parametrize"]) for t in tests),
              "dynamic_parametrize": sum(t["dynamic"] for t in tests),
              "async_tests": sum(t["async"] for t in tests), "fixtures_defined": len(defs),
              "conftests": len(suite.conftests)}
    return {**tc.suite_header(suite), "totals": totals,
            "files": sorted(files, key=lambda f: f["path"]), "tests": tests,
            "markers": dict(sorted(marker_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "unregistered_markers": unregistered,
            "fixtures": {"defined": defined, "unused": unused,
                         "unresolved": [{"name": n, "kind": "unknown", "requested_at": w[:10], "count": len(w)}
                                        for n, w in sorted(unresolved.items())],
                         "builtin_or_plugin_used": dict(sorted(builtin_used.items()))},
            "conftests": [suite.rel(c) for c in suite.conftests],
            "parse_errors": dict(suite.parse_errors)}


def _mock_patch_args(item: tc.TestItem) -> int:
    """How many leading arguments ``@mock.patch`` decorators inject (pytest skips them, too)."""
    n = 0
    for dec in item.node.decorator_list:
        name = tc.call_name(dec) or ""
        if not isinstance(dec, ast.Call) or tc.kwarg(dec, "new") is not None:
            continue
        if name.endswith("patch.object") and len(dec.args) < 3:
            n += 1
        elif (name == "patch" or name.endswith(".patch")) and len(dec.args) < 2:
            n += 1
    return n


def _unittest_marks(item: tc.TestItem) -> list[str]:
    """``unittest.skip*``/``expectedFailure`` decorators reported as ``unittest_skip``-style markers."""
    out = []
    for dec in item.decorators():
        name = (tc.call_name(dec) or "").split(".")[-1]
        if name in ("skip", "skipIf", "skipUnless", "expectedFailure"):
            out.append("unittest_" + name)
    return out


def _registered_markers(repo: Path) -> set[str]:
    text = tc.pytest_ini_option(repo, "markers") or ""
    out = set()
    for line in text.splitlines():
        name = line.strip().split(":")[0].split("(")[0].strip()
        if name:
            out.add(name)
    return out


def render_tree(inv: dict[str, Any]) -> str:
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in inv["tests"]:
        by_file[t["file"]].append(t)
    out: list[str] = []
    for f in inv["files"]:
        out.append(f"{f['path']} ({f['tests']} tests, {f['cases']} cases)")
        tests = sorted(by_file[f["path"]], key=lambda t: t["line"])
        current_cls: str | None = None
        for t in tests:
            if t["class"] != current_cls:
                current_cls = t["class"]
                if current_cls:
                    c = next(c for c in f["classes"] if c["name"] == current_cls)
                    out.append(f"  {current_cls}{' [unittest]' if c['unittest'] else ''} ({c['tests']})")
            indent = "    " if t["class"] else "  "
            mult = "" if t["cases"] == 1 else (" [x?]" if t["cases"] is None else f" [x{t['cases']}]")
            marks = [m for m in t["markers"] if m != "parametrize"]
            out.append(f"{indent}{t['name'].split('::')[-1]}{mult}{'  @' + ' @'.join(marks) if marks else ''}")
    tot = inv["totals"]
    out.append("")
    out.append(f"{tot['tests']} tests ({tot['cases']} cases) in {tot['files']} files, {tot['classes']} classes, "
               f"{tot['fixtures_defined']} fixtures")
    return "\n".join(out) + "\n"


def render_md(inv: dict[str, Any]) -> str:
    tot = inv["totals"]
    out = ["## Test inventory", "",
           f"**{tot['tests']} tests** ({tot['cases']} collected cases) in {tot['files']} files, "
           f"{tot['classes']} classes; {tot['parametrized_tests']} parametrized "
           f"({tot['dynamic_parametrize']} dynamic), {tot['unittest_tests']} unittest, {tot['async_tests']} async.", "",
           "| File | Tests | Cases | Classes |", "|---|--:|--:|--:|"]
    out += [f"| `{tc.md_cell(f['path'])}` | {f['tests']} | {f['cases']} | {len(f['classes'])} |" for f in inv["files"]]
    if inv["markers"]:
        out += ["", "### Markers", "", "| Marker | Tests |", "|---|--:|"]
        out += [f"| `{tc.md_cell(m)}` | {n} |" for m, n in inv["markers"].items()]
    if inv["unregistered_markers"]:
        out += ["", "Unregistered custom markers: " + ", ".join(f"`{tc.md_cell(m)}`" for m in inv["unregistered_markers"])]
    fx = inv["fixtures"]
    if fx["defined"]:
        out += ["", "### Fixtures", "", "| Fixture | Defined at | Scope | Autouse | Uses |", "|---|---|---|---|--:|"]
        out += [f"| `{tc.md_cell(d['name'])}` | `{tc.md_cell(d['file'])}:{d['line']}` | {d['scope']} | "
                f"{'yes' if d['autouse'] else ''} | {d['uses']} |" for d in fx["defined"]]
    if fx["unused"]:
        out += ["", "Unused fixtures: " + ", ".join(f"`{tc.md_cell(u['name'])}`" for u in fx["unused"])]
    if fx["unresolved"]:
        out += ["", "Unresolved fixtures: " + ", ".join(f"`{tc.md_cell(u['name'])}` ({u['count']})"
                                                        for u in fx["unresolved"])]
    if inv["parse_errors"]:
        out += ["", "### Parse errors", ""] + [f"- `{tc.md_cell(p)}`: {tc.md_cell(e)}"
                                               for p, e in inv["parse_errors"].items()]
    return "\n".join(out) + "\n"


def cmd_test_inventory(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "test-inventory", DEFAULTS)
    suite = tc.discover(args.repo, args.tests, conf["test_patterns"])
    inv = build_inventory(suite, conf)
    if args.format == "tree":
        rendered = render_tree(inv)
    elif args.format == "md":
        rendered = render_md(inv)
    else:
        rendered = json.dumps(inv, indent=2, default=str) + "\n"
    tc.emit(args, rendered, {"totals": inv["totals"]})
    problems = inv["parse_errors"] or inv["unregistered_markers"] or inv["fixtures"]["unresolved"]
    return 1 if args.strict and problems else 0


def register(sub: Any) -> None:
    p = sub.add_parser("test-inventory", help="static pytest-style test inventory (tests, cases, markers, fixtures)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_args(p, FORMATS)
    p.add_argument("--strict", action="store_true",
                   help="exit 1 on parse errors, unregistered markers or unresolved fixtures")
    p.set_defaults(func=cmd_test_inventory)
