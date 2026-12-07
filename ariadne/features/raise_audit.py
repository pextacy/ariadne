"""Raise / except hygiene audit (``ariadne raise-audit``): exception chaining, bad raises and
swallowed errors anywhere in a repo.

Usage::

    python -m ariadne raise-audit --repo path/to/repo                       # JSON report on stdout
    python -m ariadne raise-audit --repo R --format text --skip-tests
    python -m ariadne raise-audit --repo R --format md --out raises.md --fail-on high

This is a general code-quality pass. The ``exceptions`` command is different: it maps the
migration spec's ``source_api`` exceptions to their targets and only flags broad handlers around
migration sites. Rules (rule id, default severity):

* ``raise-without-from``       ``raise NewError(...)`` inside ``except`` without ``from``: the
                               original becomes an implicit "during handling" context instead of
                               an explicit cause (``raise X from err`` or ``from None``)        medium
* ``bare-raise-outside-except`` ``raise`` with no exception outside any ``except`` block (a
                               ``RuntimeError: No active exception`` unless every caller is an
                               except block); info inside ``__exit__``                           medium
* ``raise-non-exception``      raising a string, number, f-string, tuple, list/dict or
                               ``NotImplemented`` (TypeError at runtime)                         high
* ``raise-generic``            ``raise Exception(...)`` / ``BaseException``: callers can only
                               catch everything (info in tests)                                  low
* ``swallowed-exception``      ``except:`` / ``except BaseException`` / ``except Exception``
                               whose body is only ``pass``/``...``/``continue``: high for bare
                               and BaseException (also eats KeyboardInterrupt/SystemExit),
                               medium for Exception                                             high/medium
* ``suppress-idiom``           ``except SomeError: pass`` for specific types:
                               ``contextlib.suppress(SomeError)`` says it explicitly              info
* ``finally-swallow``          ``return``/``break``/``continue`` inside ``finally`` silently
                               discards an in-flight exception (SyntaxWarning in 3.14, PEP 765)  medium

Findings in tests are downgraded one level (``raise-non-exception`` stays high). A line with
``# raise-audit: ignore`` or ``# noqa`` is suppressed. Exit 1 only with ``--fail-on SEV`` (or
configured) and a finding at or above it; 2 on bad input. Formats: json (default), text, md.
Code goes through ``guard.policy.redact``. Read-only; ``--out`` is the sole write. Config
(``features.raise-audit``): fail_on, min_severity, skip_tests, disabled_rules, max_findings,
include, exclude, exclude_dirs.
"""
from __future__ import annotations

from functools import partial
import argparse
import ast
from typing import Any

from ariadne.features._logging_audit_common import (
    AuditSpec, AuditVisitor, downgrade, register_audit, run_audit, scan_text,
)

FEATURE = {
    "name": "raise-audit",
    "summary": "raise/except hygiene: raise in except without `from`, bare raise outside except, raising "
               "non-exceptions, generic Exception, swallowing except-pass, return/break in finally",
    "commands": ["raise-audit"],
}

RULES = ("raise-without-from", "bare-raise-outside-except", "raise-non-exception", "raise-generic",
         "swallowed-exception", "suppress-idiom", "finally-swallow")
DEFAULTS: dict[str, Any] = {}
MARKERS = ("raise-audit: ignore", "# noqa")
_GENERIC = {"Exception", "BaseException", "builtins.Exception", "builtins.BaseException"}
_EXIT_FUNCS = {"__exit__", "__aexit__", "_reraise", "reraise"}


def _is_noop(body: list[ast.stmt]) -> bool:
    for stmt in body:
        if isinstance(stmt, (ast.Pass, ast.Continue)):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):  # ``...`` or a comment string
            continue
        return False
    return True


class _Visitor(AuditVisitor):
    def run(self, tree: ast.AST) -> None:
        self.finally_depth: list[int] = []   # loop depth at entry of each enclosing finally
        self.loops = 0
        super().run(tree)

    def _sev(self, sev: str) -> str:
        return downgrade(sev) if self.in_test else sev

    def _exc_name(self, node: ast.AST | None) -> str:
        if node is None:
            return ""
        if isinstance(node, ast.Call):
            node = node.func
        return self.name(node, unresolved=True) or ""

    def _enter(self, node: ast.AST, name: str, is_func: bool) -> None:
        if not is_func:
            return super()._enter(node, name, is_func)
        saved = self.finally_depth, self.loops
        self.finally_depth, self.loops = [], 0
        try:
            super()._enter(node, name, is_func)
        finally:
            self.finally_depth, self.loops = saved

    def _loop(self, node: ast.AST) -> None:
        self.loops += 1
        try:
            for field in ("target", "iter", "test", "body"):
                value = getattr(node, field, None)
                if isinstance(value, list):
                    for s in value:
                        self.visit(s)
                elif isinstance(value, ast.AST):
                    self.visit(value)
        finally:
            self.loops -= 1
        for s in getattr(node, "orelse", []):
            self.visit(s)

    visit_For = visit_AsyncFor = visit_While = _loop  # type: ignore[assignment]

    def _try(self, node: ast.Try | ast.TryStar) -> None:
        for s in node.body:
            self.visit(s)
        for h in node.handlers:
            self.visit(h)
        for s in node.orelse:
            self.visit(s)
        self.finally_depth.append(self.loops)
        try:
            for s in node.finalbody:
                self.visit(s)
        finally:
            self.finally_depth.pop()

    visit_Try = visit_TryStar = _try  # type: ignore[assignment]

    def _finally_exit(self, node: ast.stmt, what: str) -> None:
        if not self.finally_depth:
            return
        if what in ("break", "continue") and self.loops > self.finally_depth[-1]:
            return  # the loop is inside the finally block: normal control flow
        self.stats["finally_exits"] += 1
        self.add(node, "finally-swallow", self._sev("medium"), f"`{what}` inside finally discards any exception "
                 "being propagated (and overrides an earlier return); SyntaxWarning since Python 3.14 (PEP 765)",
                 f"move the `{what}` after the try statement, or handle the exception in an except block")

    def visit_Return(self, node: ast.Return) -> None:
        self._finally_exit(node, "return")
        self.generic_visit(node)

    def visit_Break(self, node: ast.Break) -> None:
        self._finally_exit(node, "break")

    def visit_Continue(self, node: ast.Continue) -> None:
        self._finally_exit(node, "continue")

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.stats["handlers"] += 1
        if _is_noop(node.body):
            self.stats["swallowing_handlers"] += 1
            self._swallow(node)
        super().visit_ExceptHandler(node)

    def _swallow(self, node: ast.ExceptHandler) -> None:
        names = [self._exc_name(e) for e in (node.type.elts if isinstance(node.type, ast.Tuple) else [node.type])] \
            if node.type is not None else []
        if node.type is None or any(n in ("BaseException", "builtins.BaseException") for n in names):
            what = "bare `except:`" if node.type is None else "`except BaseException`"
            self.add(node, "swallowed-exception", self._sev("high"), f"{what} with an empty body swallows every "
                     "error, including KeyboardInterrupt and SystemExit",
                     "catch the specific exceptions you expect; at minimum `except Exception:` and log it "
                     "(logger.exception(...))")
        elif any(n in _GENERIC for n in names):
            self.add(node, "swallowed-exception", self._sev("medium"), "`except Exception` with an empty body hides "
                     "every bug in the try block", "catch the expected exception types, or log it: "
                     "logger.debug('ignored', exc_info=True)")
        else:
            types = ", ".join(ast.unparse(e) for e in (node.type.elts if isinstance(node.type, ast.Tuple)
                                                        else [node.type]))
            if any(isinstance(s, ast.Continue) for s in node.body):
                return  # ``except X: continue`` in a loop has no suppress() equivalent
            self.add(node, "suppress-idiom", "info", f"`except {types}: pass` is an intentional ignore",
                     f"with contextlib.suppress({types}): ...")

    def visit_Raise(self, node: ast.Raise) -> None:
        self.stats["raises"] += 1
        exc = node.exc
        if exc is None:
            self.stats["bare_raises"] += 1
            if not self.handlers:
                func = self.stack[-1] if self.stack else ""
                sev = "info" if func in _EXIT_FUNCS else self._sev("medium")
                self.add(node, "bare-raise-outside-except", sev, "bare `raise` outside an except block: raises "
                         "RuntimeError('No active exception to reraise') unless every caller is an except block",
                         "raise a specific exception, or pass the exception in and `raise exc`")
            return
        if self._non_exception(exc):
            self.add(node, "raise-non-exception", "high", f"raising {self._what(exc)} is a TypeError in Python 3 "
                     "(exceptions must derive from BaseException)",
                     "raise NotImplementedError(...)" if self._is_notimpl(exc) else
                     f"raise ValueError({ast.unparse(exc)})" if not isinstance(exc, (ast.Tuple, ast.List, ast.Dict, ast.Set))
                     else "raise an exception instance, e.g. ValueError(...)")
            self.generic_visit(node)
            return
        name = self._exc_name(exc)
        if name in _GENERIC:
            self.stats["generic_raises"] += 1
            self.add(node, "raise-generic", "info" if self.in_test else "low", f"raising bare {name.split('.')[-1]}: "
                     "callers cannot catch it without catching everything",
                     "raise a specific built-in (ValueError, RuntimeError, ...) or a module-level custom exception "
                     "class")
        if self.handlers and node.cause is None:
            self._chain(node, exc)
        if node.cause is not None:
            self.stats["chained_raises"] += 1
        self.generic_visit(node)

    def _chain(self, node: ast.Raise, exc: ast.AST) -> None:
        bound = [h.name for h in self.handlers if h.name]
        if isinstance(exc, ast.Name) and exc.id in bound:
            return  # ``raise err``: re-raising the caught exception
        if isinstance(exc, ast.Name) and not exc.id[:1].isupper():
            return  # ``raise error`` of a pre-built instance: can't tell
        if isinstance(exc, ast.Call) and any(isinstance(a, ast.Name) and a.id in bound for a in exc.args) and \
                self._exc_name(exc).rsplit(".", 1)[-1] in ("type", "__class__"):
            return
        h = self.handlers[-1]
        var = h.name or "err"
        tip = f"{ast.unparse(node)} from {var}"
        if not h.name:
            tip = f"except {ast.unparse(h.type) if h.type else 'Exception'} as err: ... {ast.unparse(node)} from err"
        self.stats["unchained_raises"] += 1
        self.add(node, "raise-without-from", self._sev("medium"), "new exception raised inside except without "
                 "`from`: the original is only attached as implicit context (\"During handling of the above "
                 "exception, another exception occurred\")", tip + " (or `from None` to hide it deliberately)")

    def _is_notimpl(self, node: ast.AST) -> bool:
        target = node.func if isinstance(node, ast.Call) else node
        return isinstance(target, ast.Name) and target.id == "NotImplemented"

    def _non_exception(self, node: ast.AST) -> bool:
        if isinstance(node, (ast.Constant, ast.JoinedStr, ast.Tuple, ast.List, ast.Dict, ast.Set)):
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.Add)) and \
                isinstance(node.left, (ast.Constant, ast.JoinedStr)):
            return True
        return self._is_notimpl(node)

    def _what(self, node: ast.AST) -> str:
        if self._is_notimpl(node):
            return "NotImplemented (a constant, not NotImplementedError)"
        if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)):
            v = node.value if isinstance(node, ast.Constant) else ""
            return "a string" if isinstance(v, str) or not isinstance(node, ast.Constant) else f"a {type(v).__name__}"
        return f"a {type(node).__name__.lower()}"


def _post(report: dict[str, Any]) -> None:
    s = report["stats"]
    in_except = s.get("unchained_raises", 0) + s.get("chained_raises", 0)
    s["chaining_ratio"] = round(s.get("chained_raises", 0) / in_except, 3) if in_except else 1.0


def _file_stats(v: AuditVisitor) -> dict[str, Any] | None:
    s = v.stats
    if not (s["raises"] or s["handlers"]):
        return None
    return {k: s[k] for k in ("raises", "handlers", "chained_raises", "unchained_raises", "swallowing_handlers")}


def _md_extra(report: dict[str, Any]) -> list[str]:
    s = report["stats"]
    return ["## Exception flow", "", f"- raise statements: {s.get('raises', 0)} (bare {s.get('bare_raises', 0)}, "
            f"generic {s.get('generic_raises', 0)})", f"- raises inside except: chained with `from` "
            f"{s.get('chained_raises', 0)}, unchained {s.get('unchained_raises', 0)} (ratio {s.get('chaining_ratio', 1.0)})",
            f"- except handlers: {s.get('handlers', 0)}, empty/swallowing {s.get('swallowing_handlers', 0)}", ""]


def _text_extra(report: dict[str, Any]) -> list[str]:
    s = report["stats"]
    return [f"flow: raises {s.get('raises', 0)}, in-except chained {s.get('chained_raises', 0)} / unchained "
            f"{s.get('unchained_raises', 0)}, handlers {s.get('handlers', 0)} (swallowing "
            f"{s.get('swallowing_handlers', 0)})"]


SPEC = AuditSpec(command="raise-audit", title="Raise / except audit", visitor=_Visitor, rules=RULES, markers=MARKERS,
                 defaults=DEFAULTS, file_stats=_file_stats, md_extra=_md_extra, text_extra=_text_extra, post=_post)


scan_source = partial(scan_text, SPEC)
cmd_raise_audit = partial(run_audit, spec=SPEC)


def register(sub: Any) -> None:
    register_audit(sub, SPEC, "audit raise/except hygiene: missing `from`, bare raise outside except, raising "
                   "non-exceptions, generic Exception, except-pass swallowing, return in finally", __doc__)
