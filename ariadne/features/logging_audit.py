"""Logging hygiene audit (``ariadne logging-audit``): an AST pass over a repo's Python files.

Usage::

    python -m ariadne logging-audit --repo path/to/repo                  # JSON report on stdout
    python -m ariadne logging-audit --repo R --format text --skip-tests
    python -m ariadne logging-audit --repo R --format md --out logging.md --fail-on medium
    python -m ariadne logging-audit src/pkg --disable print-call

Loggers are recognised as ``logging.getLogger(...)`` results (``log = logging.getLogger(__name__)``,
``self.log = ...``) and as receivers named ``log``/``logger``/``_log``/``LOGGER``/``self.logger``...
Rules (rule id, default severity):

* ``print-call``                 ``print()`` in library code (not tests, ``__main__.py``, ``cli.py``,
                                 ``scripts/``/``examples/``/``bin/``, ``main()``/``cmd_*``/``*_cli``
                                 command handlers, or an ``if __name__ == "__main__"`` block)        low
* ``eager-format``               f-string / ``%`` / ``.format()`` / ``+`` message passed to a logger
                                 call: formatted even when the level is off and breaks message
                                 grouping; a lazy ``logger.info("x=%s", x)`` rewrite is suggested        low
* ``error-without-traceback``    ``logger.error/critical(...)`` inside ``except`` without ``exc_info``
                                 (the traceback is lost; low when the handler re-raises)               medium
* ``exception-outside-except``   ``logger.exception(...)`` outside an ``except`` block (logs
                                 ``NoneType: None``)                                                    low
* ``root-logger``                ``logging.info(...)``/``logging.error(...)``... on the root logger
                                 (info in entry-point code)                                             low
* ``deprecated-warn``            ``logging.warn`` / ``logger.warn`` (deprecated alias of ``warning``)   medium
* ``getlogger-name``             ``getLogger()`` (root) or ``getLogger("literal")`` in a library module
                                 instead of ``getLogger(__name__)``                                     low

``stats`` counts logger calls, lazy (%-args) calls, print calls and files using logging.
A line with ``# logging-audit: ignore`` or ``# noqa`` is suppressed. Exit 1 only when
``--fail-on SEV`` is given (or configured) and a finding at or above it exists; 2 on bad input.
Formats: json (default), text, md. Code is passed through ``guard.policy.redact``. Read-only;
``--out`` is the sole write. Config (``features.logging-audit``): fail_on, min_severity, skip_tests,
disabled_rules, max_findings, print_ok_globs, logger_names, include, exclude, exclude_dirs.
"""
from __future__ import annotations

from functools import partial
import argparse
import ast
import fnmatch
import re
from typing import Any

from ariadne.features._logging_audit_common import (
    AuditSpec, AuditVisitor, holes, in_main_guard, register_audit, run_audit, scan_text, string_build,
)

FEATURE = {
    "name": "logging-audit",
    "summary": "logging hygiene: print() in library code, eager f-string/%/.format() log messages (lazy rewrite "
               "suggested), logger.error in except without exc_info, root-logger calls, warn(), getLogger names",
    "commands": ["logging-audit"],
}

RULES = ("print-call", "eager-format", "error-without-traceback", "exception-outside-except", "root-logger",
         "deprecated-warn", "getlogger-name")
DEFAULTS: dict[str, Any] = {
    "print_ok_globs": ["scripts/*", "*/scripts/*", "examples/*", "*/examples/*", "bin/*", "tools/*", "docs/*",
                       "__main__.py", "*/__main__.py", "cli.py", "*/cli.py", "setup.py", "noxfile.py",
                       "conftest.py", "*/conftest.py", "manage.py"],
    "logger_names": [],   # extra receiver names treated as loggers
}
MARKERS = ("logging-audit: ignore", "# noqa")
LEVELS = ("debug", "info", "warning", "warn", "error", "exception", "critical", "fatal", "log")
_LOGGER_NAME = re.compile(r"(^|\.)_*(log|logger|logs|LOG|LOGGER|Log|Logger)$", re.I)
_ENTRY_FUNCS = {"main", "cli", "run_cli", "_main"}
_ENTRY_PREFIXES = ("cmd_", "_cmd_", "command_", "cli_")       # argparse/click command handlers
_ENTRY_SUFFIXES = ("_main", "_cli", "_command")


def lazy_rewrite(msg: ast.AST) -> tuple[str, list[str]] | None:
    """``(format, args)`` turning an eager message into a lazy %-style call, or None."""
    kind = string_build(msg)
    if isinstance(msg, ast.JoinedStr):  # also an f-string without placeholders inside a concatenation
        fmt, args = [], []
        for v in msg.values:  # type: ignore[attr-defined]
            if isinstance(v, ast.Constant):
                fmt.append(str(v.value).replace("%", "%%"))
            elif isinstance(v, ast.FormattedValue):
                spec = ""
                if isinstance(v.format_spec, ast.JoinedStr) and \
                        all(isinstance(x, ast.Constant) for x in v.format_spec.values):
                    spec = "".join(str(x.value) for x in v.format_spec.values)  # type: ignore[attr-defined]
                if spec and v.conversion != -1:
                    return None  # f"{x!r:>10}": %-style cannot apply a conversion and a spec
                if spec and re.fullmatch(r"[-+ 0#]*\d*(\.\d+)?[dfeEgGxXos]", spec):
                    fmt.append("%" + spec)
                elif spec or v.format_spec is not None:
                    return None  # a format spec %-style cannot express (or a computed one)
                else:
                    fmt.append({ord("r"): "%r", ord("a"): "%a"}.get(v.conversion, "%s"))
                args.append(ast.unparse(v.value))
        return "".join(fmt), args
    if kind == "percent":
        left = msg.left  # type: ignore[attr-defined]
        if not (isinstance(left, ast.Constant) and isinstance(left.value, str)):
            return None
        right = msg.right  # type: ignore[attr-defined]
        if isinstance(right, ast.Dict):
            return None
        return left.value, [ast.unparse(a) for a in holes(msg)]
    if kind == "format":
        recv = msg.func.value  # type: ignore[attr-defined]
        if not (isinstance(recv, ast.Constant) and isinstance(recv.value, str)) or msg.keywords:  # type: ignore[attr-defined]
            return None
        text = recv.value
        if re.search(r"\{[^}]+\}", text) or "{{" in text or "}}" in text:  # named/indexed fields or escapes: no safe rewrite
            return None
        n = text.count("{}")
        if n != len(msg.args):  # type: ignore[attr-defined]
            return None
        return text.replace("%", "%%").replace("{}", "%s"), [ast.unparse(a) for a in msg.args]  # type: ignore[attr-defined]
    if kind == "concat":
        from ariadne.features._logging_audit_common import flatten_add

        fmt, args = [], []
        for p in flatten_add(msg):
            if isinstance(p, ast.Constant) and isinstance(p.value, str):
                fmt.append(p.value.replace("%", "%%"))
            elif isinstance(p, ast.JoinedStr):
                sub = lazy_rewrite(p)
                if sub is None:
                    return None
                fmt.append(sub[0])
                args += sub[1]
            else:
                fmt.append("%s")
                args.append(ast.unparse(p.args[0]) if isinstance(p, ast.Call) and isinstance(p.func, ast.Name)
                            and p.func.id == "str" and len(p.args) == 1 else ast.unparse(p))
        return "".join(fmt), args
    return None


class _Visitor(AuditVisitor):
    def run(self, tree: ast.AST) -> None:
        self.loggers: set[str] = set()
        self.main_nodes = in_main_guard(tree)
        rel = self.rel
        self.entry_file = any(fnmatch.fnmatchcase(rel, g) or fnmatch.fnmatchcase(rel.rsplit("/", 1)[-1], g)
                              for g in self.opts.get("print_ok_globs") or [])
        self.extra_names = set(self.opts.get("logger_names") or [])
        from ariadne.features._unsafe_calls_common import collect_aliases, target_text

        aliases = collect_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
                fname = self._getlogger_name(node.value, aliases)
                if fname:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    self.loggers.update(t for t in (target_text(x) for x in targets) if t)
        super().run(tree)

    @staticmethod
    def _getlogger_name(call: ast.Call, aliases: dict[str, str]) -> str | None:
        from ariadne.features._unsafe_calls_common import dotted

        name = dotted(call.func, aliases) or ""
        if name in ("logging.getLogger", "structlog.get_logger", "loguru.logger.bind") or \
                (isinstance(call.func, ast.Attribute) and call.func.attr == "getChild"):
            return name or "getChild"
        return None

    def _is_logger(self, recv: ast.AST) -> bool:
        from ariadne.features._unsafe_calls_common import target_text

        if isinstance(recv, ast.Call):  # logging.getLogger(__name__).info(...)
            return self._getlogger_name(recv, self.aliases) is not None
        text = target_text(recv)
        if not text:
            return False
        if self.aliases.get(text.split(".")[0], "") == "logging":
            return False  # the logging module itself: root logger, handled separately
        if self.aliases.get(text, "").endswith("loguru.logger"):
            return True
        return text in self.loggers or text in self.extra_names or bool(_LOGGER_NAME.search(text))

    def _entry_context(self, node: ast.AST) -> bool:
        return self.entry_file or id(node) in self.main_nodes or any(
            s in _ENTRY_FUNCS or s.startswith(_ENTRY_PREFIXES) or s.endswith(_ENTRY_SUFFIXES) for s in self.stack)

    def _handler_reraises(self) -> bool:
        h = self.handlers[-1]
        return any(isinstance(n, ast.Raise) for stmt in h.body for n in ast.walk(stmt))

    def visit_Call(self, node: ast.Call) -> None:
        name = self.call_name(node)
        func = node.func
        if name in ("print", "builtins.print"):
            self.stats["print_calls"] += 1
            if not self.in_test and not self._entry_context(node):
                self.add(node, "print-call", "low", "print() in library code: output can't be filtered, levelled "
                         "or routed by the application",
                         "logger = logging.getLogger(__name__); logger.info(...) (or write to an explicit stream "
                         "passed in by the caller)")
        elif name.startswith("logging.") and name.split(".", 1)[1] in LEVELS:
            self._log_call(node, name.split(".", 1)[1], root=True)
        elif name == "logging.getLogger":
            self._getlogger(node)
        elif isinstance(func, ast.Attribute) and func.attr in LEVELS and self._is_logger(func.value):
            self._log_call(node, func.attr, root=False)
        self.generic_visit(node)

    def _getlogger(self, node: ast.Call) -> None:
        if self.in_test:
            return
        arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "name"), None)
        if arg is None:
            if not self._entry_context(node):
                self.add(node, "getlogger-name", "low", "getLogger() without a name returns the root logger; "
                         "library modules should log under their own name", "logging.getLogger(__name__)")
        elif isinstance(arg, ast.Constant) and isinstance(arg.value, str) and not self._entry_context(node):
            self.add(node, "getlogger-name", "low", f"hard-coded logger name {arg.value!r}: it does not follow the "
                     "module hierarchy, so per-package level/handler config misses it",
                     "logging.getLogger(__name__)")

    def _log_call(self, node: ast.Call, level: str, *, root: bool) -> None:
        self.stats["logger_calls"] += 1
        recv = "logging" if root else ast.unparse(node.func.value)  # type: ignore[attr-defined]
        if root:
            sev = "info" if (self._entry_context(node) or self.in_test) else "low"
            self.add(node, "root-logger", sev, f"logging.{level}() logs on the root logger: callers cannot tune "
                     "this module's level/handlers", f"logger = logging.getLogger(__name__); logger.{level}(...)")
        if level == "warn":
            self.add(node, "deprecated-warn", "medium", f"{recv}.warn() is a deprecated alias (DeprecationWarning "
                     "since 3.3)", f"{recv}.warning(...)")
        msg_index = 1 if level == "log" else 0
        msg = node.args[msg_index] if len(node.args) > msg_index else next(
            (k.value for k in node.keywords if k.arg == "msg"), None)
        if msg is not None:
            if len(node.args) > msg_index + 1:
                self.stats["lazy_calls"] += 1
            kind = string_build(msg)
            if kind:
                self.stats["eager_calls"] += 1
                rewrite = lazy_rewrite(msg)
                prefix = node.args[0] if level == "log" else None
                if rewrite:
                    parts = ([ast.unparse(prefix)] if prefix is not None else []) + [repr(rewrite[0]), *rewrite[1]]
                    extra = [ast.unparse(a) for a in node.args[msg_index + 1:]] + \
                            [f"{k.arg}={ast.unparse(k.value)}" if k.arg else f"**{ast.unparse(k.value)}"
                             for k in node.keywords if k.arg != "msg"]
                    tip = f"{recv}.{level}({', '.join(parts + extra)})"
                else:
                    tip = f"{recv}.{level}(\"... %s ...\", value): pass values as arguments, not pre-formatted"
                label = {"fstring": "f-string", "percent": "%-formatted", "format": ".format()",
                         "concat": "concatenated"}[kind]
                self.add(node, "eager-format", "low", f"{label} log message is built even when {level} is "
                         "disabled and every distinct value becomes a distinct message (no grouping)", tip)
        has_exc_info = any(k.arg == "exc_info" for k in node.keywords) or any(k.arg is None for k in node.keywords)
        if level in ("error", "critical", "fatal") and self.handlers and not has_exc_info:
            reraises = self._handler_reraises()
            sev = "low" if reraises else "medium"
            h = self.handlers[-1]
            exc = f"{recv}.exception(...)" if level == "error" else f"{recv}.{level}(..., exc_info=True)"
            why = "inside except without exc_info: the traceback is dropped" + \
                  (" (the handler re-raises, so it may be logged upstream)" if reraises else "")
            if h.name and not reraises:
                why += f"; only str({h.name}) survives if it is interpolated"
            self.add(node, "error-without-traceback", sev, f"{recv}.{level}() {why}", exc)
        if level == "exception" and not self.handlers:
            self.add(node, "exception-outside-except", "low", f"{recv}.exception() outside an except block logs "
                     "'NoneType: None' as the traceback", f"{recv}.error(...) (or move it into the except block)")


def _file_stats(v: AuditVisitor) -> dict[str, Any] | None:
    s = v.stats
    if not (s["logger_calls"] or s["print_calls"]):
        return None
    return {"logger_calls": s["logger_calls"], "print_calls": s["print_calls"], "eager_calls": s["eager_calls"],
            "lazy_calls": s["lazy_calls"]}


def _post(report: dict[str, Any]) -> None:
    st = report["stats"]
    st["files_logging"] = sum(1 for f in report["files"] if f["logger_calls"])
    st["files_printing"] = sum(1 for f in report["files"] if f["print_calls"])
    total = st.get("logger_calls", 0)
    st["eager_ratio"] = round(st.get("eager_calls", 0) / total, 3) if total else 0.0


def _md_extra(report: dict[str, Any]) -> list[str]:
    s = report["stats"]
    return ["## Usage", "", f"- Logger calls: {s.get('logger_calls', 0)} (eager {s.get('eager_calls', 0)}, "
            f"lazy %-args {s.get('lazy_calls', 0)}; eager ratio {s.get('eager_ratio', 0)})",
            f"- print() calls: {s.get('print_calls', 0)}", f"- Files logging: {s.get('files_logging', 0)}, "
            f"printing: {s.get('files_printing', 0)}", ""]


def _text_extra(report: dict[str, Any]) -> list[str]:
    s = report["stats"]
    return [f"usage: logger calls {s.get('logger_calls', 0)} (eager {s.get('eager_calls', 0)}), "
            f"print calls {s.get('print_calls', 0)}"]


def _prepare(opts: dict[str, Any], args: argparse.Namespace) -> None:
    from ariadne.features._unsafe_calls_common import config_list

    opts["print_ok_globs"] = config_list(opts, "print_ok_globs") + list(getattr(args, "print_ok", None) or [])
    opts["logger_names"] = config_list(opts, "logger_names") + list(getattr(args, "logger_name", None) or [])


SPEC = AuditSpec(command="logging-audit", title="Logging audit", visitor=_Visitor, rules=RULES, markers=MARKERS,
                 defaults=DEFAULTS, file_stats=_file_stats, prepare=_prepare, md_extra=_md_extra,
                 text_extra=_text_extra, post=_post)


scan_source = partial(scan_text, SPEC)
cmd_logging_audit = partial(run_audit, spec=SPEC)


def register(sub: Any) -> None:
    def extra(p: argparse.ArgumentParser) -> None:
        p.add_argument("--print-ok", action="append", metavar="GLOB", help="files where print() is fine (repeatable)")
        p.add_argument("--logger-name", action="append", metavar="NAME", help="extra receiver treated as a logger")

    register_audit(sub, SPEC, "audit logging hygiene: print() in libraries, eager log formatting, error() without "
                   "traceback, root logger, warn(), getLogger names", __doc__, extra)
