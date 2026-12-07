"""SQL injection audit (``ariadne sql-audit``): dynamically built SQL reaching an execute call.

Usage::

    python -m ariadne sql-audit --repo path/to/repo                       # JSON report on stdout
    python -m ariadne sql-audit --repo R --format text --fail-on high
    python -m ariadne sql-audit --repo R --format md --out sql.md --skip-tests

Sinks: ``.execute`` / ``.executemany`` / ``.executescript`` / ``.mogrify`` / ``.exec_driver_sql``
(DB-API cursors and connections, SQLAlchemy), Django ``.raw(...)`` / ``.extra(where=...)`` /
``RawSQL(...)``, ``sqlalchemy.text(...)`` and ``pandas.read_sql*``. The SQL argument (first
positional or ``sql=``/``query=``/``statement=``/``operation=``) is classified as:

* ``parameterized`` -- a literal with a separate parameters argument (ok, counted in ``stats``);
* ``literal``       -- a constant string (ok);
* ``dynamic``       -- an f-string, ``%`` / ``.format()`` formatting or ``+`` concatenation whose
                       literal text contains SQL keywords: a finding. A plain name is followed to
                       its assignments in the same function (``sql = f"..."; cur.execute(sql)``,
                       ``sql += ...``) and reported as ``indirect``;
* ``unknown``       -- anything else (counted only).

Rules (rule id, default severity): ``sql-fstring``, ``sql-percent-format``, ``sql-format``,
``sql-concat`` (high: values reach the SQL text), ``sql-indirect`` (the same through a variable,
high), downgraded to low when every interpolated value is benign (constants, ``UPPER_CASE``
names, ``int()``/``len()``/``float()`` results, joined placeholder lists such as
``", ".join("?" * n)``), and one level in test files. Each finding suggests the parameterized form
with the placeholder style of the module's driver (``?`` sqlite3, ``%s`` psycopg/pymysql/MySQLdb,
``:name`` SQLAlchemy ``text()``); identifiers (table/column names after FROM/INTO/UPDATE/JOIN/
ORDER BY...) cannot be bound and get an allow-list hint instead.

A line with ``# sql-audit: ignore``, ``# nosec`` or ``# noqa: S608`` is suppressed. Exit 1 only
with ``--fail-on SEV`` (or configured) when a finding at or above it exists; 2 on bad input.
Formats: json (default), text, md. Code goes through ``guard.policy.redact``. Read-only; ``--out``
is the sole write. Config (``features.sql-audit``): fail_on, min_severity, skip_tests,
disabled_rules, max_findings, extra_sinks, include, exclude, exclude_dirs.
"""
from __future__ import annotations

from functools import partial
import argparse
import ast
import re
from typing import Any

from ariadne.features._logging_audit_common import (
    AuditSpec, AuditVisitor, downgrade, holes, literal_text, register_audit, run_audit, scan_text, string_build,
)

FEATURE = {
    "name": "sql-audit",
    "summary": "SQL injection risk: execute/executemany/raw/text()/read_sql given f-strings, %-format, .format() "
               "or concatenation with SQL keywords (also via variables); parameterized calls counted as ok",
    "commands": ["sql-audit"],
}

RULES = ("sql-fstring", "sql-percent-format", "sql-format", "sql-concat", "sql-indirect")
DEFAULTS: dict[str, Any] = {"extra_sinks": []}
MARKERS = ("sql-audit: ignore", "# nosec", "noqa: S608")
SINK_METHODS = {"execute", "executemany", "executescript", "mogrify", "exec_driver_sql", "raw", "read_sql",
                "read_sql_query", "execute_sql"}
SINK_FUNCS = {"sqlalchemy.text", "sqlalchemy.sql.text", "sqlalchemy.sql.expression.text", "pandas.read_sql",
              "pandas.read_sql_query", "django.db.models.expressions.RawSQL", "django.db.models.RawSQL"}
SQL_KWARGS = ("sql", "query", "statement", "operation", "stmt", "raw_query", "sql_query")
PARAM_KWARGS = ("params", "parameters", "args", "vars", "multiparams", "bind_params")
_SQL_RE = re.compile(r"\b(insert\s+into|update\s+\S+\s+set|delete\s+from|drop\s+(table|index|view|"
                     r"database|schema)|create\s+(table|index|view|unique|temp|database|schema)|alter\s+table|"
                     r"truncate\s|pragma\s|where\s|values\s*\(|order\s+by|group\s+by|union\s+select|replace\s+into|"
                     r"merge\s+into|grant\s|exec(ute)?\s)", re.I | re.S)
_SQL_START = re.compile(r"^\s*(select|insert|update|delete|drop|create|alter|truncate|pragma|with|replace|merge|"
                        r"grant|revoke|vacuum|explain|show|describe|set|begin|commit|attach)\b", re.I)
_IDENT_BEFORE = re.compile(r"(from|into|update|join|table|order\s+by|group\s+by|index|exists|on|as|\.)\s*[\"`\[]?$",
                           re.I)
_BENIGN_FUNCS = {"int", "len", "float", "bool", "round", "abs", "min", "max", "range"}


_SELECT = re.compile(r"\bselect\s", re.I)
_FROM = re.compile(r"\sfrom", re.I)


def looks_like_sql(text: str) -> bool:
    # "select ... from" is two linear searches: one regex with ``select\s.+\sfrom`` is quadratic on long text
    sel = _SELECT.search(text)
    return bool(sel and _FROM.search(text, sel.end() + 1) or _SQL_RE.search(text) or _SQL_START.search(text))


def _is_placeholder_join(node: ast.AST) -> bool:
    """``", ".join("?" * n)`` / ``",".join(["%s"] * len(x))`` / ``",".join("?" for _ in x)``."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join"
            and node.args):
        return False
    consts = [n.value for n in ast.walk(node.args[0]) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return bool(consts) and all(re.fullmatch(r"\s*(\?|%s|:\w+|\$\d+|%\(\w+\)s)\s*(?:,\s*)?", c) for c in consts)


def _unpack(value: ast.AST, index: int, size: int) -> list[ast.AST]:
    """Element ``index`` of a tuple-valued expression (through ``a if c else b``), else []."""
    if isinstance(value, ast.IfExp):
        return _unpack(value.body, index, size) + _unpack(value.orelse, index, size)
    if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == size:
        return [value.elts[index]]
    return []


def benign(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return node.id.isupper() and len(node.id) > 1
    if isinstance(node, ast.Attribute):
        return node.attr.isupper() and len(node.attr) > 1
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _BENIGN_FUNCS:
            return True
        return _is_placeholder_join(node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return benign(node.left) and benign(node.right) or any(
            isinstance(x, ast.Constant) and isinstance(x.value, str) for x in (node.left, node.right))
    return False


class _Visitor(AuditVisitor):
    def run(self, tree: ast.AST) -> None:
        mods = {n.split(".")[0] for n in self._imports(tree)}
        if "sqlite3" in mods or "aiosqlite" in mods:
            self.style = "?"
        elif mods & {"psycopg2", "psycopg", "pymysql", "MySQLdb", "mysql", "asyncpg", "pg8000"}:
            self.style = "$n" if "asyncpg" in mods else "%s"
        elif "sqlalchemy" in mods:
            self.style = ":name"
        elif "django" in mods:
            self.style = "%s"
        else:
            self.style = "?"
        self.funcs: list[ast.AST] = []
        self._before = 10 ** 9
        self.extra_sinks = set(self.opts.get("extra_sinks") or [])
        super().run(tree)

    @staticmethod
    def _imports(tree: ast.AST) -> list[str]:
        out: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                out += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                out.append(node.module)
        return out

    def _enter(self, node: ast.AST, name: str, is_func: bool) -> None:
        if is_func:
            self.funcs.append(node)
        try:
            super()._enter(node, name, is_func)
        finally:
            if is_func:
                self.funcs.pop()

    def _sink(self, call: ast.Call) -> str | None:
        name = self.call_name(call)
        if name in SINK_FUNCS or name in self.extra_sinks or name.rsplit(".", 1)[-1] == "RawSQL":
            return name.rsplit(".", 1)[-1]
        if isinstance(call.func, ast.Attribute):
            if call.func.attr in SINK_METHODS or call.func.attr in self.extra_sinks:
                return call.func.attr
            if call.func.attr == "extra" and any(k.arg == "where" for k in call.keywords):
                return "extra"
        return None

    def _sql_arg(self, call: ast.Call, sink: str) -> ast.AST | None:
        if sink == "extra":
            where = next(k.value for k in call.keywords if k.arg == "where")
            return where.elts[0] if isinstance(where, (ast.List, ast.Tuple)) and where.elts else where
        if call.args:
            return call.args[0]
        return next((k.value for k in call.keywords if k.arg in SQL_KWARGS), None)

    def _has_params(self, call: ast.Call, sink: str) -> bool:
        if sink in ("text", "RawSQL"):
            return sink == "RawSQL" and len(call.args) > 1
        return len(call.args) > 1 or any(k.arg in PARAM_KWARGS for k in call.keywords) or \
            (sink == "extra" and any(k.arg == "params" for k in call.keywords))

    def _assignments(self, name: str, before: int) -> list[ast.AST]:
        """Values assigned (or += appended) to ``name`` in the enclosing function before line ``before``."""
        scope = self.funcs[-1] if self.funcs else self.tree
        out: list[ast.AST] = []
        for node in ast.walk(scope):  # type: ignore[arg-type]
            if getattr(node, "lineno", 10 ** 9) >= before:
                continue
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                out.append(node.value)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple):
                names = [t.id if isinstance(t, ast.Name) else None for t in node.targets[0].elts]
                if name in names:
                    out += _unpack(node.value, names.index(name), len(names))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name \
                    and node.value is not None:
                out.append(node.value)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == name \
                    and isinstance(node.op, ast.Add):
                out.append(ast.BinOp(left=ast.Name(id=name), op=ast.Add(), right=node.value))
        return out

    def benign(self, node: ast.AST) -> bool:
        """:func:`benign`, plus local names whose every assignment is a constant or placeholder list."""
        if benign(node):
            return True
        if not isinstance(node, ast.Name):
            return False
        scope = self.funcs[-1] if self.funcs else self.tree
        for n in ast.walk(scope):  # type: ignore[arg-type]
            if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)) and isinstance(n.target, ast.Name) and \
                    n.target.id == node.id and (benign(n.iter) or isinstance(n.iter, (ast.Tuple, ast.List, ast.Set))
                                                and all(isinstance(e, ast.Constant) for e in n.iter.elts)):
                return True
        values = self._assignments(node.id, self._before)
        def const_like(v: ast.AST) -> bool:
            if isinstance(v, ast.IfExp):
                return const_like(v.body) and const_like(v.orelse)
            if isinstance(v, ast.JoinedStr):
                return all(isinstance(x, ast.Constant) or benign(x.value) for x in v.values)  # type: ignore[attr-defined]
            return benign(v)
        return bool(values) and all(const_like(v) for v in values)

    def visit_Call(self, node: ast.Call) -> None:
        sink = self._sink(node)
        if sink:
            self._check(node, sink)
        self.generic_visit(node)

    def _check(self, call: ast.Call, sink: str) -> None:
        sql = self._sql_arg(call, sink)
        if sql is None:
            return
        if isinstance(sql, ast.Call) and self._sink(sql) == "text":
            return  # execute(text(...)): the text() call is checked on its own
        self.stats["sql_calls"] += 1
        kind, built, via = string_build(sql), sql, None
        if kind is None and isinstance(sql, ast.Name):
            for value in reversed(self._assignments(sql.id, call.lineno)):
                k = string_build(value)
                if k and looks_like_sql(self._all_text(sql.id, call.lineno) or literal_text(value)):
                    kind, built, via = k, value, sql.id
                    break
        if kind is None:
            if isinstance(sql, ast.Constant) and isinstance(sql.value, str):
                self.stats["parameterized" if self._has_params(call, sink) else "literal"] += 1
            else:
                self.stats["unknown"] += 1
            return
        text = literal_text(built) if via is None else (self._all_text(via, call.lineno) or literal_text(built))
        if sink == "extra":
            text = "WHERE " + text  # extra(where=[...]) entries are WHERE clauses by definition
        if not looks_like_sql(text):
            self.stats["unknown"] += 1
            return
        self.stats["dynamic"] += 1
        values = holes(built)
        if via is not None:
            values = [h for v in self._assignments(via, call.lineno) for h in holes(v)
                      if not (isinstance(h, ast.Name) and h.id == via)]
        self._before = call.lineno
        all_benign = bool(values) and all(self.benign(v) for v in values)
        sev = "low" if all_benign else "high"
        if self.in_test:
            sev = downgrade(sev)
        rule = "sql-indirect" if via else {"fstring": "sql-fstring", "percent": "sql-percent-format",
                                           "format": "sql-format", "concat": "sql-concat"}[kind]
        label = {"fstring": "an f-string", "percent": "%-formatting", "format": ".format()",
                 "concat": "string concatenation"}[kind]
        names = ", ".join(sorted({ast.unparse(v) for v in values if not self.benign(v)})[:4]) or "constants only"
        where = f" (through variable {via!r})" if via else ""
        msg = f"SQL for {sink}() built with {label}{where}: values reach the SQL text [{names}]"
        if all_benign:
            msg = f"SQL for {sink}() built with {label}{where} from constants/placeholders only; keep it that way"
        self.add(call, rule, sev, msg, self._suggest(call, built, sink, kind, via))

    def _all_text(self, name: str, before: int) -> str:
        return " ".join(literal_text(v) for v in self._assignments(name, before))

    def _suggest(self, call: ast.Call, built: ast.AST, sink: str, kind: str, via: str | None) -> str:
        style = ":name" if sink == "text" else self.style
        self_ref = via is not None and any(isinstance(n, ast.Name) and n.id == via for n in ast.walk(built))
        segs = None if self_ref else segments(built, kind)
        ph = {"?": "?", "%s": "%s", "$n": "$1", ":name": ":value"}[style]
        generic = (f"put {ph} placeholders in one constant SQL string and pass the values separately, e.g. "
                   f"{sink}('... WHERE id = {ph}', {{'value': v}})" if style == ":name" else
                   f"put {ph} placeholders in one constant SQL string and pass the values separately, e.g. "
                   f"{sink}('... WHERE id = {ph}', (value,))") + "; table/column names need an allow-list"
        if segs is None:
            return generic
        sql: list[str] = []
        params: list[tuple[str, ast.AST]] = []
        idents: list[str] = []
        for seg in segs:
            if isinstance(seg, str):
                sql.append(seg)
                continue
            if _IDENT_BEFORE.search("".join(sql)) or self.benign(seg):
                idents.append(ast.unparse(seg))
                sql.append("{" + ast.unparse(seg) + "}")
                continue
            p = self._placeholder(len(params) + 1, seg, style)
            sql.append(p)
            params.append((p, seg))
        text = re.sub(r"""(['"])(\?|%s|\$\d+|:\w+)\1""", r"\2", "".join(sql))
        text = " ".join(text.split())
        keep = ""
        if idents:
            keep = f"; kept inline ({', '.join(idents)}): identifiers/constants cannot be bound, validate them " \
                   "against an allow-list (psycopg.sql.Identifier / SQLAlchemy quoted_name)"
        if not params:
            return "interpolated parts are constants, placeholders or identifiers" + keep
        if style == ":name":
            binds = ", ".join(f"{p[1:]!r}: {ast.unparse(e)}" for p, e in params)
            return f"execute(text({text!r}), {{{binds}}})" + keep
        vals = ", ".join(ast.unparse(e) for _, e in params)
        return f"{sink}({text!r}, ({vals}{',' if len(params) == 1 else ''}))" + keep

    def _placeholder(self, i: int, expr: ast.AST, style: str) -> str:
        if style == ":name":
            base = re.sub(r"\W+", "_", ast.unparse(expr)).strip("_").lower()[:24] or f"p{i}"
            return f":{base}"
        if style == "$n":
            return f"${i}"
        return style


_PCT_SPEC = re.compile(r"%(?:\([^)]*\))?[-#0 +]*\d*(?:\.\d+)?[sdirfgeExXoc]|%%")


def segments(node: ast.AST, kind: str) -> list[str | ast.AST] | None:
    """The SQL as alternating literal text and interpolated expressions, or None when unclear."""
    if kind == "fstring":
        return [str(v.value) if isinstance(v, ast.Constant) else v.value  # type: ignore[attr-defined]
                for v in node.values]  # type: ignore[attr-defined]
    if kind == "percent":
        left, values = node.left, holes(node)  # type: ignore[attr-defined]
        if not (isinstance(left, ast.Constant) and isinstance(left.value, str)) or isinstance(node.right, ast.Dict):  # type: ignore[attr-defined]
            return None
        out: list[str | ast.AST] = []
        pos, it = 0, iter(values)
        for m in _PCT_SPEC.finditer(left.value):
            out.append(left.value[pos:m.start()])
            pos = m.end()
            if m.group(0) == "%%":
                out.append("%")
                continue
            if "(" in m.group(0):
                return None
            nxt = next(it, None)
            if nxt is None:
                return None
            out.append(nxt)
        out.append(left.value[pos:])
        return out if next(it, None) is None else None
    if kind == "format":
        recv = node.func.value  # type: ignore[attr-defined]
        if not (isinstance(recv, ast.Constant) and isinstance(recv.value, str)) or node.keywords:  # type: ignore[attr-defined]
            return None
        parts = re.split(r"\{(\d*)\}", recv.value)
        if "{" in "".join(parts[::2]) or "}" in "".join(parts[::2]):
            return None
        args = node.args  # type: ignore[attr-defined]
        out, auto = [], 0
        for i, part in enumerate(parts):
            if i % 2 == 0:
                out.append(part)
                continue
            idx = int(part) if part else auto
            auto += 1
            if idx >= len(args):
                return None
            out.append(args[idx])
        return out
    if kind == "concat":
        from ariadne.features._logging_audit_common import flatten_add

        out = []
        for p in flatten_add(node):
            if isinstance(p, ast.Constant) and isinstance(p.value, str):
                out.append(p.value)
            elif isinstance(p, ast.JoinedStr):
                out += segments(p, "fstring") or []
            else:
                out.append(p.args[0] if isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id == "str"
                           and len(p.args) == 1 else p)
        return out
    return None


def _md_extra(report: dict[str, Any]) -> list[str]:
    s = report["stats"]
    return ["## SQL calls", "", "| Kind | Calls |", "|---|--:|"] + [
        f"| {k} | {s.get(k, 0)} |" for k in ("parameterized", "literal", "dynamic", "unknown")] + [
        f"| **total** | {s.get('sql_calls', 0)} |", ""]


def _text_extra(report: dict[str, Any]) -> list[str]:
    s = report["stats"]
    return ["sql calls: " + ", ".join(f"{k} {s.get(k, 0)}" for k in ("sql_calls", "parameterized", "literal",
                                                                      "dynamic", "unknown"))]


def _file_stats(v: AuditVisitor) -> dict[str, Any] | None:
    s = v.stats
    if not s["sql_calls"]:
        return None
    return {k: s[k] for k in ("sql_calls", "parameterized", "literal", "dynamic", "unknown")}


def _prepare(opts: dict[str, Any], args: argparse.Namespace) -> None:
    from ariadne.features._unsafe_calls_common import config_list

    opts["extra_sinks"] = config_list(opts, "extra_sinks") + list(getattr(args, "sink", None) or [])


SPEC = AuditSpec(command="sql-audit", title="SQL injection audit", visitor=_Visitor, rules=RULES, markers=MARKERS,
                 defaults=DEFAULTS, file_stats=_file_stats, prepare=_prepare, md_extra=_md_extra,
                 text_extra=_text_extra)


scan_source = partial(scan_text, SPEC)
cmd_sql_audit = partial(run_audit, spec=SPEC)


def register(sub: Any) -> None:
    def extra(p: argparse.ArgumentParser) -> None:
        p.add_argument("--sink", action="append", metavar="NAME",
                       help="extra sink: a method name (run_query) or dotted function (db.q) (repeatable)")

    register_audit(sub, SPEC, "audit SQL injection risk: dynamic SQL (f-string, %, .format, +) passed to "
                   "execute/raw/text/read_sql; parameterized calls counted", __doc__, extra)
