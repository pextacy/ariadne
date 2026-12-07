"""Skip audit: every skip, skipif, xfail and importorskip in a test suite, with reasons and conditions.

Usage::

    ariadne skip-audit --repo path/to/clone                          # JSON on stdout
    ariadne skip-audit --repo . --format md --out /tmp/skips.md
    ariadne skip-audit --repo . --fail-on-unreasoned                 # CI gate: exit 1 on reason-less skips
    ariadne skip-audit --repo . --min-python 3.10 --fail-on-stale

Found statically (``ast``), nothing is imported or run:

* marks: ``@pytest.mark.skip/skipif/xfail`` on functions and classes, module/class ``pytestmark``,
  ``pytest.param(..., marks=...)``; ``from pytest import mark`` aliases are followed;
* unittest: ``@unittest.skip/skipIf/skipUnless/expectedFailure`` (and the bare ``from unittest import
  skip`` spelling), ``self.skipTest(...)``, ``raise unittest.SkipTest(...)``;
* imperative calls: ``pytest.skip()``, ``pytest.xfail()``, ``pytest.importorskip()``.

For each one: file, line, kind, scope (module/class/function/inline/param), the test or helper it is in,
the reason (``null`` when missing), the condition source, and for xfail ``strict``/``raises``/``run``.

Flags:

* ``no_reason``         no reason, or an empty/whitespace one;
* ``always_false``      the condition can never hold for the supported Pythons, e.g.
                        ``sys.version_info < (3, 8)`` when the project needs >= 3.9: a dead skip to delete;
* ``always_true``       the condition always holds: the test never runs;
* ``non_strict_xfail``  an xfail that silently passes when the bug is fixed (``strict`` unset and no
                        ``xfail_strict = true`` in the pytest config);
* ``xfail_not_run``     ``run=False``; ``stdlib_importorskip`` an importorskip of a stdlib module;
* ``bare_unittest_skip`` ``@unittest.skip`` without parentheses (the test function becomes the reason).

Conditions are evaluated over ``sys.version_info``/``.major``/``.minor``/``[:2]``, ``six.PY2``/``PY3``
and ``and``/``or``/``not``; the supported range is ``requires-python`` (pyproject.toml) or
``python_requires`` (setup.py/setup.cfg), else ``--min-python``/config, up to ``max_python``.
Anything else (``sys.platform``, env vars) is reported as ``unknown``.

Exit codes: 0 ok; 1 with ``--fail-on-unreasoned`` when a skip/xfail has no reason, or with
``--fail-on-stale`` when a condition is always true/false; 2 bad input.

Config (``features.skip-audit``, optional): ``test_patterns``, ``min_python`` (default "3.9"),
``max_python`` (default "3.14").
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features import _test_inventory_common as tc
from ariadne.features._init_project_detect import read_ini, read_toml

FEATURE = {
    "name": "skip-audit",
    "summary": "audit pytest/unittest skips, skipifs, xfails and importorskips: reasons, conditions, strictness, "
               "stale version checks (json|md, --fail-on-unreasoned gate)",
    "commands": ["skip-audit"],
}

DEFAULTS: dict[str, Any] = {"test_patterns": list(tc.TEST_PATTERNS), "min_python": "3.9", "max_python": "3.14"}
FORMATS = tc.FORMATS_BASIC
_VERSION_RE = re.compile(r">=?\s*(\d+)\.(\d+)")


class Unknown(Exception):
    """A condition that cannot be evaluated statically."""


def parse_version(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", str(text))
    if not m:
        raise ValueError(f"python version must look like 3.9, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def declared_min_python(repo: Path) -> tuple[tuple[int, int] | None, str | None]:
    """(major, minor) from requires-python / python_requires, plus where it came from."""
    req = (read_toml(repo / "pyproject.toml").get("project") or {}).get("requires-python")
    if isinstance(req, str) and (m := _VERSION_RE.search(req)):
        return (int(m.group(1)), int(m.group(2))), "pyproject.toml requires-python"
    cp = read_ini(repo / "setup.cfg")
    if cp is not None and cp.has_option("options", "python_requires"):
        if m := _VERSION_RE.search(cp.get("options", "python_requires")):
            return (int(m.group(1)), int(m.group(2))), "setup.cfg python_requires"
    setup = repo / "setup.py"
    if setup.is_file():
        text = setup.read_text(encoding="utf-8", errors="replace")
        if (m := re.search(r"python_requires\s*=\s*['\"]([^'\"]+)['\"]", text)) and (v := _VERSION_RE.search(m.group(1))):
            return (int(v.group(1)), int(v.group(2))), "setup.py python_requires"
    return None, None


def _versions(lo: tuple[int, int], hi: tuple[int, int]) -> list[tuple[int, int, int]]:
    out = []
    for major in range(lo[0], hi[0] + 1):
        first = lo[1] if major == lo[0] else 0
        last = hi[1] if major == hi[0] else 20
        for minor in range(first, last + 1):
            out += [(major, minor, 0), (major, minor, 99)]
    return out


_OPS = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
        ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def _value(node: ast.AST, ver: tuple[int, int, int]) -> Any:
    name = tc.dotted(node)
    if name in ("sys.version_info", "version_info"):
        return ver
    if name in ("sys.version_info.major", "version_info.major"):
        return ver[0]
    if name in ("sys.version_info.minor", "version_info.minor"):
        return ver[1]
    if name in ("six.PY2", "PY2", "compat.PY2", "sys.PY2"):
        return ver[0] == 2
    if name in ("six.PY3", "PY3", "compat.PY3"):
        return ver[0] >= 3
    if isinstance(node, ast.Subscript) and tc.dotted(node.value) in ("sys.version_info", "version_info"):
        sl = node.slice
        if isinstance(sl, ast.Constant) and isinstance(sl.value, int):
            return ver[sl.value] if sl.value < 3 else 0
        if isinstance(sl, ast.Slice) and sl.lower is None and sl.step is None and isinstance(sl.upper, ast.Constant) \
                and type(sl.upper.value) is int:
            return ver[:sl.upper.value]
        raise Unknown
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool, float)):
        return node.value
    if isinstance(node, ast.Tuple) and all(isinstance(e, ast.Constant) for e in node.elts):
        return tuple(e.value for e in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _value(node.operand, ver)
    if isinstance(node, ast.BoolOp):
        vals = [_value(v, ver) for v in node.values]
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.Compare):
        left = _value(node.left, ver)
        for op, comp in zip(node.ops, node.comparators):
            fn = _OPS.get(type(op))
            if fn is None:
                raise Unknown
            right = _value(comp, ver)
            try:
                if not fn(left, right):
                    return False
            except TypeError as e:
                raise Unknown from e
            left = right
        return True
    raise Unknown


def evaluate(cond: ast.AST, lo: tuple[int, int], hi: tuple[int, int]) -> str:
    """``always_true``, ``always_false`` or ``unknown`` over the supported Python versions."""
    if (s := tc.str_const(cond)) is not None:
        try:
            cond = ast.parse(s.strip(), mode="eval").body
        except SyntaxError:
            return "unknown"
    try:
        results = {bool(_value(cond, v)) for v in _versions(lo, hi)}
    except Unknown:
        return "unknown"
    if results == {True}:
        return "always_true"
    if results == {False}:
        return "always_false"
    return "depends"


MARK_KINDS = {"pytest.mark.skip": "skip", "pytest.mark.skipif": "skipif", "pytest.mark.xfail": "xfail",
              "unittest.skip": "unittest.skip", "unittest.skipIf": "unittest.skipIf",
              "unittest.skipUnless": "unittest.skipUnless", "unittest.expectedFailure": "unittest.expectedFailure",
              "unittest.case.skip": "unittest.skip", "unittest.case.skipIf": "unittest.skipIf",
              "unittest.case.skipUnless": "unittest.skipUnless",
              "unittest.case.expectedFailure": "unittest.expectedFailure"}
CALL_KINDS = {"pytest.skip": "pytest.skip()", "pytest.xfail": "pytest.xfail()",
              "pytest.importorskip": "importorskip", "unittest.SkipTest": "SkipTest",
              "unittest.case.SkipTest": "SkipTest", "pytest.skip.Exception": "SkipTest"}


class Collector:
    def __init__(self, suite: tc.Suite, lo: tuple[int, int], hi: tuple[int, int], xfail_strict: bool) -> None:
        self.suite, self.lo, self.hi, self.xfail_strict = suite, lo, hi, xfail_strict
        self.entries: list[dict[str, Any]] = []

    def _kind(self, node: ast.AST, bindings: dict[str, str], table: dict[str, str]) -> str | None:
        return table.get(tc.resolve_name(tc.call_name(node), bindings) or "")

    def add(self, path: Path, src: str, node: ast.AST, kind: str, scope: str, target: str,
            reason_node: ast.AST | None, conditions: list[ast.AST], call: ast.Call | None) -> None:
        reason = tc.str_const(reason_node) if reason_node is not None else None
        if reason is None and reason_node is not None:
            reason = "<" + tc.segment(src, reason_node, 80) + ">"  # a non-literal reason still is one
        flags: list[str] = []
        if kind not in ("unittest.expectedFailure", "importorskip") and (reason is None or not reason.strip()):
            flags.append("no_reason")
        verdicts = [evaluate(c, self.lo, self.hi) for c in conditions]
        if kind == "unittest.skipUnless":
            verdicts = [{"always_true": "always_false", "always_false": "always_true"}.get(v, v) for v in verdicts]
        if verdicts:
            if all(v == "always_false" for v in verdicts):
                flags.append("always_false")
            elif any(v == "always_true" for v in verdicts):
                flags.append("always_true")
        row: dict[str, Any] = {"file": self.suite.rel(path), "line": node.lineno, "kind": kind, "scope": scope,
                               "target": target, "reason": _clip(reason), "has_reason": "no_reason" not in flags,
                               "condition": " | ".join(tc.segment(src, c) for c in conditions) or None,
                               "condition_verdict": (verdicts[0] if len(set(verdicts)) == 1 else "mixed")
                               if verdicts else None}
        if kind in ("xfail", "pytest.xfail()"):
            strict_node = tc.kwarg(call, "strict") if call else None
            strict = strict_node.value if isinstance(strict_node, ast.Constant) else (None if strict_node else
                                                                                      self.xfail_strict)
            row["strict"] = strict
            if call is not None and (r := tc.kwarg(call, "raises")) is not None:
                row["raises"] = tc.segment(src, r)
            run = tc.kwarg(call, "run") if call else None
            if isinstance(run, ast.Constant) and run.value is False:
                flags.append("xfail_not_run")
            if kind == "xfail" and strict is not True:
                flags.append("non_strict_xfail")
        if kind == "importorskip" and call is not None and call.args:
            mod = tc.str_const(call.args[0])
            row["module"] = mod
            if mod and mod.split(".")[0] in sys.stdlib_module_names:
                flags.append("stdlib_importorskip")
        row["flags"] = flags
        self.entries.append(row)

    def mark(self, path: Path, src: str, dec: ast.AST, scope: str, target: str, bindings: dict[str, str]) -> None:
        kind = self._kind(dec, bindings, MARK_KINDS)
        if kind is None:
            return
        call = dec if isinstance(dec, ast.Call) else None
        if call is None:
            self.add(path, src, dec, kind, scope, target, None, [], None)
            if kind.startswith("unittest.") and kind != "unittest.expectedFailure":
                self.entries[-1]["flags"].append("bare_unittest_skip")
            return
        args = list(call.args)
        reason_kw = tc.kwarg(call, "reason")
        if kind == "skip":
            self.add(path, src, dec, kind, scope, target, reason_kw or (args[0] if args else None), [], call)
        elif kind in ("skipif", "xfail"):
            self.add(path, src, dec, kind, scope, target, reason_kw, args + ([c] if (c := tc.kwarg(call, "condition"))
                                                                            else []), call)
        elif kind == "unittest.skip":
            self.add(path, src, dec, kind, scope, target, args[0] if args else reason_kw, [], call)
        elif kind in ("unittest.skipIf", "unittest.skipUnless"):
            self.add(path, src, dec, kind, scope, target, args[1] if len(args) > 1 else reason_kw, args[:1], call)
        else:
            self.add(path, src, dec, kind, scope, target, None, [], call)

    def scan_file(self, path: Path) -> None:
        tree = self.suite.tree(path)
        if tree is None:
            return
        src = self.suite.source(path)
        bindings = tc.import_bindings(tree)
        for stmt in tree.body:  # module pytestmark
            self._pytestmark(path, src, stmt, "module", "<module>", bindings)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    self.mark(path, src, dec, "class", node.name, bindings)
                for stmt in node.body:
                    self._pytestmark(path, src, stmt, "class", node.name, bindings)
            elif isinstance(node, tc.FuncDef):
                for dec in node.decorator_list:
                    self.mark(path, src, dec, "function", node.name, bindings)
                self._inline(path, src, node, node.name, bindings)
        self._inline(path, src, tree, "<module>", bindings)

    def _pytestmark(self, path: Path, src: str, stmt: ast.stmt, scope: str, target: str,
                    bindings: dict[str, str]) -> None:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets):
            vals = stmt.value.elts if isinstance(stmt.value, (ast.List, ast.Tuple)) else [stmt.value]
            for v in vals:
                self.mark(path, src, v, scope, target, bindings)

    def _inline(self, path: Path, src: str, root: ast.AST, target: str, bindings: dict[str, str]) -> None:
        for node in tc.walk_no_nested(root):
            if isinstance(node, ast.Raise) and node.exc is not None:
                if self._kind(node.exc, bindings, CALL_KINDS) == "SkipTest":
                    exc = node.exc if isinstance(node.exc, ast.Call) else None
                    self.add(path, src, node, "SkipTest", "inline", target,
                             exc.args[0] if exc and exc.args else None, [], exc)
                continue
            if not isinstance(node, ast.Call):
                continue
            name = tc.resolve_name(tc.call_name(node), bindings) or ""
            kind = CALL_KINDS.get(name)
            if kind in ("pytest.skip()", "pytest.xfail()"):
                self.add(path, src, node, kind, "inline", target,
                         tc.kwarg(node, "reason") or tc.kwarg(node, "msg") or (node.args[0] if node.args else None),
                         [], node)
            elif kind == "importorskip":
                self.add(path, src, node, kind, "inline", target, tc.kwarg(node, "reason"), [], node)
            elif name.endswith(".skipTest") and name.split(".")[0] in ("self", "cls"):
                self.add(path, src, node, "skipTest", "inline", target, node.args[0] if node.args else None, [], node)
            elif name == "pytest.param":
                marks = tc.kwarg(node, "marks")
                if marks is not None:
                    for m in (marks.elts if isinstance(marks, (ast.List, ast.Tuple)) else [marks]):
                        self.mark(path, src, m, "param", target, bindings)


def _clip(text: str | None, limit: int = 200) -> str | None:
    from ariadne.guard.policy import redact

    if text is None:
        return None
    text = redact(" ".join(text.split()))
    return text if len(text) <= limit else text[:limit - 3] + "..."


def audit(suite: tc.Suite, lo: tuple[int, int], hi: tuple[int, int], python_source: str) -> dict[str, Any]:
    xfail_strict = (tc.pytest_ini_option(suite.repo, "xfail_strict") or "").strip().lower() in ("true", "1", "yes")
    col = Collector(suite, lo, hi, xfail_strict)
    for path in suite.conftests + suite.test_files:
        col.scan_file(path)
    entries = sorted(col.entries, key=lambda e: (e["file"], e["line"]))
    flags: Counter[str] = Counter(f for e in entries for f in e["flags"])
    by_file: dict[str, dict[str, Any]] = {}
    for e in entries:
        row = by_file.setdefault(e["file"], {"file": e["file"], "total": 0, "no_reason": 0, "kinds": Counter()})
        row["total"] += 1
        row["no_reason"] += "no_reason" in e["flags"]
        row["kinds"][e["kind"]] += 1
    return {**tc.suite_header(suite),
            "python_range": {"min": "%d.%d" % lo, "max": "%d.%d" % hi, "source": python_source},
            "xfail_strict_default": xfail_strict,
            "totals": {"entries": len(entries), "no_reason": flags["no_reason"],
                       "stale": flags["always_false"] + flags["always_true"],
                       "by_kind": dict(Counter(e["kind"] for e in entries).most_common()),
                       "by_scope": dict(Counter(e["scope"] for e in entries).most_common()),
                       "flags": dict(flags.most_common())},
            "by_file": [{**r, "kinds": dict(r["kinds"])} for r in sorted(by_file.values(), key=lambda r: r["file"])],
            "entries": entries, "parse_errors": dict(suite.parse_errors)}


def render_md(rep: dict[str, Any]) -> str:
    t = rep["totals"]
    pr = rep["python_range"]
    out = ["## Skip audit", "",
           f"**{t['entries']} skips/xfails**, {t['no_reason']} without a reason, {t['stale']} with a stale condition "
           f"(Python {pr['min']}-{pr['max']}, from {pr['source']}).", ""]
    if t["by_kind"]:
        out += ["| Kind | Count |", "|---|--:|"] + [f"| {tc.md_cell(k)} | {n} |" for k, n in t["by_kind"].items()]
    if rep["by_file"]:
        out += ["", "### By file", "", "| File | Total | No reason |", "|---|--:|--:|"]
        out += [f"| `{tc.md_cell(r['file'])}` | {r['total']} | {r['no_reason']} |" for r in rep["by_file"]]
    if rep["entries"]:
        out += ["", "### Entries", "", "| Location | Kind | Scope | Target | Reason | Condition | Flags |",
                "|---|---|---|---|---|---|---|"]
        out += [f"| `{tc.md_cell(e['file'])}:{e['line']}` | {tc.md_cell(e['kind'])} | {e['scope']} | "
                f"`{tc.md_cell(e['target'])}` | {tc.md_cell(e['reason'] or '-')} | "
                f"{('`' + tc.md_cell(e['condition']) + '`') if e['condition'] else '-'} | "
                f"{', '.join(e['flags']) or '-'} |" for e in rep["entries"]]
    return "\n".join(out) + "\n"


def cmd_skip_audit(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "skip-audit", DEFAULTS)
    suite = tc.discover(args.repo, args.tests, conf["test_patterns"])
    hi = parse_version(conf["max_python"])
    if args.min_python:
        lo, source = parse_version(args.min_python), "--min-python"
    else:
        lo, source = declared_min_python(suite.repo)
        if lo is None:
            lo, source = parse_version(conf["min_python"]), "config min_python"
    if lo > hi:
        raise ValueError(f"min python {lo} is above max python {hi}")
    rep = audit(suite, lo, hi, source or "")
    rendered = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2) + "\n"
    tc.emit(args, rendered, {"totals": rep["totals"]})
    failed = (args.fail_on_unreasoned and rep["totals"]["no_reason"]) or (args.fail_on_stale and rep["totals"]["stale"])
    return 1 if failed else 0


def register(sub: Any) -> None:
    p = sub.add_parser("skip-audit", help="audit skips/skipifs/xfails/importorskips (reasons, conditions, strictness)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_args(p, FORMATS)
    p.add_argument("--min-python", default=None,
                   help="lowest supported Python, e.g. 3.9 (default: requires-python, else config)")
    p.add_argument("--fail-on-unreasoned", action="store_true", help="exit 1 when any skip/xfail has no reason")
    p.add_argument("--fail-on-stale", action="store_true", help="exit 1 when a condition is always true or false")
    p.set_defaults(func=cmd_skip_audit)
