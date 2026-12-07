"""Assert audit: how much each test actually checks, found statically (``ast``).

Usage::

    ariadne assert-audit --repo path/to/clone                         # JSON on stdout
    ariadne assert-audit --repo . --format md --out /tmp/asserts.md
    ariadne assert-audit --repo . --min-density 1.5                   # CI gate on assertions per test
    ariadne assert-audit --repo . --fail-on-empty --fail-on-trivial

Per test function (pytest-style discovery, see ``test-inventory``) the assertions are counted by kind:

* ``assert``     ``assert`` statements;
* ``unittest``   ``self.assert*()`` / ``self.fail*()`` (``assertRaises`` included);
* ``raises``     ``pytest.raises`` / ``pytest.warns`` / ``pytest.deprecated_call`` (``with`` or call);
* ``mock``       ``m.assert_called*()``, ``assert_any_call``, ``assert_has_calls``, ``assert_not_called``,
                 ``assert_awaited*``;
* ``library``    other ``assert*`` functions (``np.testing.assert_allclose``, ``assert_frame_equal``,
                 ``assert_that``...) and ``pytest.fail``;
* ``indirect``   calls to helpers in the same module or a visible conftest.py that assert themselves
                 (followed transitively), and ``assert_*``/``check_*``/``verify_*`` helpers.

Reported: per-test counts, **tests with zero assertions**, **trivial assertions** that can never fail
(``assert True``, ``assert "text"``, ``assert (x, "msg")`` (a non-empty tuple), ``assert x == x``,
``assert 1 == 1``, ``self.assertTrue(True)``, ``self.assertEqual(a, a)``) and mock mistakes that never
fail either (``assert m.called_once_with(...)`` on a Mock, ``m.assert_called_once`` without the call
parentheses), assertions inside non-test helpers and fixtures, and the **density** (assertions per test)
per file and overall.

Exit codes: 0 ok; 1 when the overall density is below ``--min-density``, or with ``--fail-on-empty``
/ ``--fail-on-trivial`` when such tests exist; 2 bad input.

Config (``features.assert-audit``, optional): ``test_patterns``, ``helper_prefixes``
(default assert_/check_/verify_/expect_), ``min_density`` (default 0 = no gate).
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features import _test_inventory_common as tc

FEATURE = {
    "name": "assert-audit",
    "summary": "count assertions per test (assert, self.assert*, pytest.raises, mock asserts), find assertion-free "
               "tests, trivially true asserts, asserts in helpers, density per file (--min-density gate)",
    "commands": ["assert-audit"],
}

DEFAULTS: dict[str, Any] = {"test_patterns": list(tc.TEST_PATTERNS),
                            "helper_prefixes": ["assert_", "check_", "verify_", "expect_"], "min_density": 0}
FORMATS = tc.FORMATS_BASIC
KINDS = ("assert", "unittest", "raises", "mock", "library", "indirect")
MOCK_ASSERTS = {"assert_called", "assert_called_once", "assert_called_with", "assert_called_once_with",
                "assert_any_call", "assert_has_calls", "assert_not_called", "assert_awaited", "assert_awaited_once",
                "assert_awaited_with", "assert_awaited_once_with", "assert_any_await", "assert_has_awaits",
                "assert_not_awaited"}
MOCK_TYPOS = {"called_once_with", "called_with", "called_once", "has_calls", "any_call", "not_called",
              "assert_called_onec_with", "assert_has_call", "assret_called_with", "awaited_once_with"}
RAISES = {"pytest.raises", "pytest.warns", "pytest.deprecated_call", "raises", "warns", "deprecated_call"}
UNITTEST_EQ = {"assertEqual", "assertEquals", "assertIs", "assertCountEqual", "assertListEqual", "assertDictEqual",
               "assertSetEqual", "assertTupleEqual", "assertSequenceEqual", "assertAlmostEqual", "assertGreaterEqual",
               "assertLessEqual"}


def classify_call(call: ast.Call, helper_prefixes: tuple[str, ...]) -> str | None:
    name = tc.call_name(call) or ""
    parts = name.split(".")
    last = parts[-1] if parts else ""
    if name in RAISES:
        return "raises"
    if parts[0] in ("self", "cls") and len(parts) == 2 and (last.startswith("assert") or last.startswith("fail")):
        return "unittest"
    if last in MOCK_ASSERTS and len(parts) > 1:
        return "mock"
    if name in ("pytest.fail", "fail") or (last.startswith("assert") and last not in MOCK_ASSERTS):
        return "library" if not (len(parts) == 1 and last.startswith(helper_prefixes)) else "indirect"
    if len(parts) == 1 and last.startswith(helper_prefixes):
        return "indirect"
    return None


def _const_truthy(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
        return bool(node.elts if not isinstance(node, ast.Dict) else node.keys)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        v = _const_truthy(node.operand)
        return None if v is None else not v
    return None


def trivial_reason(node: ast.AST) -> str | None:
    """Why an ``assert`` statement / assertion call can never fail, or ``None``."""
    if isinstance(node, ast.Assert):
        test = node.test
        if isinstance(test, ast.Tuple) and test.elts:
            return "asserts a non-empty tuple (always true)"
        if _const_truthy(test) is True:
            return f"asserts a truthy constant ({ast.unparse(test)[:40]})"
        if isinstance(test, ast.Compare) and len(test.ops) == 1:
            left, right = test.left, test.comparators[0]
            if isinstance(test.ops[0], (ast.Eq, ast.Is, ast.LtE, ast.GtE)) and ast.dump(left) == ast.dump(right) \
                    and not any(isinstance(n, ast.Call) for n in ast.walk(left)):
                return "compares an expression with itself"
            if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                try:
                    if eval(compile(ast.Expression(test), "<assert>", "eval"), {"__builtins__": {}}, {}):  # noqa: S307
                        return "compares two constants"
                except Exception:
                    return None
        if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute) and test.func.attr in MOCK_TYPOS:
            return f"asserts mock.{test.func.attr}(...), an auto-created Mock attribute (always truthy)"
        return None
    if isinstance(node, ast.Call):
        name = tc.call_name(node) or ""
        last = name.split(".")[-1]
        if not name.startswith(("self.", "cls.")):
            return None
        if last in ("assertTrue", "assert_") and node.args and _const_truthy(node.args[0]) is True:
            return "assertTrue on a truthy constant"
        if last == "assertFalse" and node.args and _const_truthy(node.args[0]) is False:
            return "assertFalse on a falsy constant"
        if last in UNITTEST_EQ and len(node.args) >= 2 and ast.dump(node.args[0]) == ast.dump(node.args[1]) \
                and not any(isinstance(n, ast.Call) for n in ast.walk(node.args[0])):
            return f"{last} of an expression with itself"
    return None


def scan_body(fn: ast.AST, helper_prefixes: tuple[str, ...], helpers: set[str]) -> dict[str, Any]:
    """Assertion counts by kind plus trivial ones for one function (nested defs included)."""
    counts: Counter[str] = Counter()
    trivial: list[dict[str, Any]] = []
    for node in ast.walk(fn):
        if node is fn:
            continue
        if isinstance(node, ast.Assert):
            counts["assert"] += 1
            if why := trivial_reason(node):
                trivial.append({"line": node.lineno, "why": why, "code": ast.unparse(node)[:120]})
        elif isinstance(node, ast.Call):
            kind = classify_call(node, helper_prefixes)
            name = tc.call_name(node) or ""
            if kind is None and (name in helpers or (name.startswith("self.") and name[5:] in helpers)):
                kind = "indirect"
            if kind:
                counts[kind] += 1
                if kind == "unittest" and (why := trivial_reason(node)):
                    trivial.append({"line": node.lineno, "why": why, "code": ast.unparse(node)[:120]})
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Attribute) \
                and node.value.attr in MOCK_ASSERTS:
            trivial.append({"line": node.lineno, "why": f"{node.value.attr} referenced but never called (no-op)",
                            "code": ast.unparse(node)[:120]})
    return {"counts": counts, "trivial": trivial}


def _helper_functions(tree: ast.Module) -> list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str | None]]:
    out = [(s, None) for s in tree.body if isinstance(s, tc.FuncDef)]
    for cls in (s for s in tree.body if isinstance(s, ast.ClassDef)):
        out += [(s, cls.name) for s in cls.body if isinstance(s, tc.FuncDef)]
    return out


def _asserting_helpers(funcs: list[tuple[Any, str | None]], test_ids: set[int], prefixes: tuple[str, ...],
                       inherited: set[str]) -> set[str]:
    """Names of non-test functions that assert, directly or through other such helpers (fixpoint)."""
    helpers = set(inherited)
    candidates = [(f, c) for f, c in funcs if id(f) not in test_ids]
    changed = True
    while changed:
        changed = False
        for f, _ in candidates:
            if f.name in helpers:
                continue
            res = scan_body(f, prefixes, helpers)
            if sum(res["counts"].values()):
                helpers.add(f.name)
                changed = True
    return helpers


def audit(suite: tc.Suite, conf: dict[str, Any]) -> dict[str, Any]:
    prefixes = tuple(conf.get("helper_prefixes") or ())
    conftest_helpers: dict[Path, set[str]] = {}
    helper_rows: list[dict[str, Any]] = []
    for c in suite.conftests:
        tree = suite.tree(c)
        if tree is not None:
            conftest_helpers[c.parent.resolve()] = _asserting_helpers(_helper_functions(tree), set(), prefixes, set())
    tests_out: list[dict[str, Any]] = []
    files_out: list[dict[str, Any]] = []
    for path in suite.conftests + suite.test_files:
        tree = suite.tree(path)
        if tree is None:
            continue
        rel = suite.rel(path)
        items = tc.iter_tests(path, tree) if path.name != "conftest.py" else []
        test_ids = {id(i.node) for i in items}
        visible = set()
        for d, names in conftest_helpers.items():
            if d == path.parent.resolve() or d in path.resolve().parents:
                visible |= names
        funcs = _helper_functions(tree)
        helpers = _asserting_helpers(funcs, test_ids, prefixes, visible)
        for f, cls in funcs:
            if id(f) in test_ids:
                continue
            res = scan_body(f, prefixes, set())
            n = res["counts"]["assert"] + res["counts"]["unittest"]
            if n:
                helper_rows.append({"file": rel, "line": f.lineno, "name": f"{cls}::{f.name}" if cls else f.name,
                                    "kind": "fixture" if tc.fixture_name(f) else "helper", "asserts": n})
        file_counts: Counter[str] = Counter()
        n_empty = 0
        for item in items:
            res = scan_body(item.node, prefixes, helpers)
            total = sum(res["counts"].values())
            file_counts.update(res["counts"])
            n_empty += total == 0
            tests_out.append({"file": rel, "name": item.qualname, "line": item.lineno, "assertions": total,
                              "by_kind": {k: res["counts"][k] for k in KINDS if res["counts"][k]},
                              "trivial": res["trivial"]})
        if items:
            total = sum(file_counts.values())
            files_out.append({"file": rel, "tests": len(items), "assertions": total, "empty_tests": n_empty,
                              "density": round(total / len(items), 2),
                              "by_kind": {k: file_counts[k] for k in KINDS if file_counts[k]}})
    n_tests = len(tests_out)
    n_assert = sum(t["assertions"] for t in tests_out)
    empty = [{"file": t["file"], "name": t["name"], "line": t["line"]} for t in tests_out if not t["assertions"]]
    trivial = [{"file": t["file"], "test": t["name"], **tr} for t in tests_out for tr in t["trivial"]]
    kinds: Counter[str] = Counter()
    for t in tests_out:
        kinds.update(t["by_kind"])
    return {**tc.suite_header(suite),
            "totals": {"tests": n_tests, "assertions": n_assert,
                       "density": round(n_assert / n_tests, 2) if n_tests else None,
                       "empty_tests": len(empty), "trivial_asserts": len(trivial),
                       "helper_asserts": sum(h["asserts"] for h in helper_rows),
                       "by_kind": {k: kinds[k] for k in KINDS if kinds[k]}},
            "files": sorted(files_out, key=lambda f: (f["density"], f["file"])),
            "empty_tests": empty, "trivial": trivial, "helpers": helper_rows, "tests": tests_out,
            "parse_errors": dict(suite.parse_errors)}


def render_md(rep: dict[str, Any], min_density: float) -> str:
    t = rep["totals"]
    out = ["## Assert audit", "",
           f"**{t['assertions']} assertions** in {t['tests']} tests (density {t['density']}); "
           f"{t['empty_tests']} tests without assertions, {t['trivial_asserts']} trivial asserts, "
           f"{t['helper_asserts']} asserts in helpers/fixtures." +
           (f" Gate: density >= {min_density}." if min_density else ""), "",
           "| Kind | Count |", "|---|--:|"] + [f"| {k} | {n} |" for k, n in t["by_kind"].items()]
    out += ["", "### Files (lowest density first)", "", "| File | Tests | Assertions | Density | Empty |",
            "|---|--:|--:|--:|--:|"]
    out += [f"| `{tc.md_cell(f['file'])}` | {f['tests']} | {f['assertions']} | {f['density']}"
            f"{' (below)' if min_density and f['density'] < min_density else ''} | {f['empty_tests']} |"
            for f in rep["files"]]
    if rep["empty_tests"]:
        out += ["", "### Tests without assertions", ""]
        out += [f"- `{tc.md_cell(e['file'])}:{e['line']}` `{tc.md_cell(e['name'])}`" for e in rep["empty_tests"]]
    if rep["trivial"]:
        out += ["", "### Trivial assertions", ""]
        out += [f"- `{tc.md_cell(x['file'])}:{x['line']}` `{tc.md_cell(x['code'])}`: {tc.md_cell(x['why'])}"
                for x in rep["trivial"]]
    if rep["helpers"]:
        out += ["", "### Assertions outside tests", "", "| Location | Name | Kind | Asserts |", "|---|---|---|--:|"]
        out += [f"| `{tc.md_cell(h['file'])}:{h['line']}` | `{tc.md_cell(h['name'])}` | {h['kind']} | {h['asserts']} |"
                for h in rep["helpers"]]
    return "\n".join(out) + "\n"


def cmd_assert_audit(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "assert-audit", DEFAULTS)
    min_density = float(args.min_density if args.min_density is not None else conf["min_density"] or 0)
    if min_density < 0:
        raise ValueError("--min-density must be >= 0")
    suite = tc.discover(args.repo, args.tests, conf["test_patterns"])
    rep = audit(suite, conf)
    density = rep["totals"]["density"]
    rep["gate"] = {"min_density": min_density or None,
                   "passed": not min_density or (density is not None and density >= min_density),
                   "files_below": [f["file"] for f in rep["files"] if min_density and f["density"] < min_density]}
    rendered = render_md(rep, min_density) if args.format == "md" else json.dumps(rep, indent=2) + "\n"
    tc.emit(args, rendered, {"totals": rep["totals"], "gate": rep["gate"]})
    failed = (not rep["gate"]["passed"]) or (args.fail_on_empty and rep["totals"]["empty_tests"]) \
        or (args.fail_on_trivial and rep["totals"]["trivial_asserts"])
    return 1 if failed else 0


def register(sub: Any) -> None:
    p = sub.add_parser("assert-audit", help="assertions per test, assertion-free tests, trivial asserts, density gate",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_args(p, FORMATS)
    p.add_argument("--min-density", type=float, default=None,
                   help="exit 1 when assertions per test (overall) fall below this (default: config, 0 = off)")
    p.add_argument("--fail-on-empty", action="store_true", help="exit 1 when a test has no assertions")
    p.add_argument("--fail-on-trivial", action="store_true", help="exit 1 when a trivially true assertion exists")
    p.set_defaults(func=cmd_assert_audit)
