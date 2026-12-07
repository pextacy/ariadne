"""Resource-leak audit (``ariadne resource-audit``): closeable objects created outside ``with``
and never closed in the same scope.

Usage::

    python -m ariadne resource-audit --repo path/to/repo                    # JSON report on stdout
    python -m ariadne resource-audit --repo R --format text --skip-tests
    python -m ariadne resource-audit --repo R --format md --out leaks.md --fail-on medium

Tracked constructors (import-alias aware): ``open``/``io.open``/``codecs.open``/``gzip``/``bz2``/
``lzma.open``, ``tarfile.open``, ``zipfile.ZipFile``, ``requests.Session``, ``httpx.Client``/
``AsyncClient``, ``aiohttp.ClientSession``, ``urllib3.PoolManager``, ``urllib.request.urlopen``,
``sqlite3.connect`` (and psycopg/pymysql ``connect``), ``socket.socket``/``create_connection``,
``tempfile.NamedTemporaryFile``/``TemporaryFile``/``SpooledTemporaryFile``/``TemporaryDirectory``,
``subprocess.Popen``, ``multiprocessing.Pool``, ``concurrent.futures`` executors.

A creation is fine when it is a ``with``/``async with`` item (also through ``contextlib.closing``
or ``ExitStack.enter_context``), when it is returned/yielded or handed over (stored on another
object, appended to a container, passed to a constructor or ``register``/``callback``), or when
the scope calls (or registers) the matching closer (``close``/``aclose``/``cleanup``/``wait``/
``communicate``/``shutdown``...). Rules (rule id, default severity):

* ``never-closed``          a local never closed in its function: medium for HTTP clients,
                            sockets, DB connections, subprocesses and files opened for writing;
                            low for read-only files, temp files, archives and pools
* ``close-not-in-finally``  closed, but not in ``finally`` and not right after creation: an
                            exception in between leaks it                                    low
* ``inline-unclosed``       used and dropped in one expression (``open(p).read()``,
                            ``json.load(open(p))``, ``requests.Session().get(u)``)            low/medium
* ``discarded``             created as a bare statement (``subprocess.Popen(cmd)``)            medium
* ``attr-never-closed``     ``self.x = <resource>`` while the class never closes ``self.x``: medium
                            when the class has no close/__exit__/__del__, low when it has one
* ``module-global``         a module-level resource never closed (shared clients: register
                            ``atexit`` / close on shutdown)                                   info/low
* ``wrong-close``           ``httpx.AsyncClient`` closed with ``.close()`` (it only has
                            ``await client.aclose()``)                                       medium

HTTP-client findings carry requests -> httpx migration notes: an ``httpx.Client`` owns a
connection pool exactly like a ``requests.Session`` and should be a ``with`` block or closed
explicitly; ``AsyncClient`` needs ``async with`` / ``await aclose()``. Findings in tests are
downgraded one level. A line with ``# resource-audit: ignore`` or ``# noqa`` is suppressed. Exit
1 only with ``--fail-on SEV`` (or configured) and a finding at or above it; 2 on bad input.
Formats: json (default), text, md. Read-only; ``--out`` is the sole write. Config
(``features.resource-audit``): fail_on, min_severity, skip_tests, disabled_rules, max_findings,
include, exclude, exclude_dirs.
"""
from __future__ import annotations

from functools import partial
import argparse
import ast
from dataclasses import dataclass
from typing import Any

from ariadne.features._logging_audit_common import (
    AuditSpec, AuditVisitor, downgrade, register_audit, run_audit, scan_text,
)

FEATURE = {
    "name": "resource-audit",
    "summary": "resource leaks: open()/requests.Session/httpx.Client/AsyncClient/sqlite3/socket/tempfile/Popen "
               "created outside `with` and never closed in scope; httpx migration notes for HTTP clients",
    "commands": ["resource-audit"],
}

RULES = ("never-closed", "close-not-in-finally", "inline-unclosed", "discarded", "attr-never-closed",
         "module-global", "wrong-close")
DEFAULTS: dict[str, Any] = {}
MARKERS = ("resource-audit: ignore", "# noqa")


@dataclass(frozen=True)
class Kind:
    label: str
    category: str               # file | http | db | socket | temp | process | archive | pool
    closers: tuple[str, ...]
    severity: str               # never-closed severity


_FILE = Kind("file", "file", ("close",), "low")
_HTTP_SYNC = Kind("HTTP client", "http", ("close",), "medium")
_HTTP_ASYNC = Kind("async HTTP client", "http", ("aclose",), "medium")
_AIOHTTP = Kind("aiohttp session", "http", ("close",), "medium")
_DB = Kind("DB connection", "db", ("close",), "medium")
_SOCK = Kind("socket", "socket", ("close", "detach", "shutdown"), "medium")
_TEMPF = Kind("temporary file", "temp", ("close",), "low")
_TEMPD = Kind("temporary directory", "temp", ("cleanup",), "low")
_PROC = Kind("subprocess", "process", ("wait", "communicate", "__exit__"), "medium")
_ARCH = Kind("archive", "archive", ("close",), "low")
_POOL = Kind("worker pool", "pool", ("close", "terminate", "shutdown", "join"), "low")

CTORS: dict[str, Kind] = {
    "open": _FILE, "builtins.open": _FILE, "io.open": _FILE, "codecs.open": _FILE, "gzip.open": _FILE,
    "bz2.open": _FILE, "lzma.open": _FILE, "gzip.GzipFile": _FILE, "io.FileIO": _FILE,
    "tarfile.open": _ARCH, "zipfile.ZipFile": _ARCH, "tarfile.TarFile": _ARCH,
    "requests.Session": _HTTP_SYNC, "requests.session": _HTTP_SYNC, "requests.sessions.Session": _HTTP_SYNC,
    "httpx.Client": _HTTP_SYNC, "httpx.AsyncClient": _HTTP_ASYNC, "aiohttp.ClientSession": _AIOHTTP,
    "urllib3.PoolManager": _HTTP_SYNC, "urllib.request.urlopen": _HTTP_SYNC,
    "sqlite3.connect": _DB, "psycopg2.connect": _DB, "psycopg.connect": _DB, "pymysql.connect": _DB,
    "MySQLdb.connect": _DB, "mysql.connector.connect": _DB,
    "socket.socket": _SOCK, "socket.create_connection": _SOCK, "socket.create_server": _SOCK,
    "tempfile.NamedTemporaryFile": _TEMPF, "tempfile.TemporaryFile": _TEMPF,
    "tempfile.SpooledTemporaryFile": _TEMPF, "tempfile.TemporaryDirectory": _TEMPD,
    "subprocess.Popen": _PROC,
    "multiprocessing.Pool": _POOL, "concurrent.futures.ThreadPoolExecutor": _POOL,
    "concurrent.futures.ProcessPoolExecutor": _POOL, "multiprocessing.pool.ThreadPool": _POOL,
}
_WRAPPERS = {"contextlib.closing", "contextlib.aclosing", "closing", "aclosing"}
_HANDOVER_METHODS = {"append", "add", "put", "put_nowait", "register", "enter_context", "enter_async_context",
                     "callback", "push", "push_async_callback", "extend", "insert", "setdefault", "update",
                     "appendleft", "finalize", "addCleanup", "addAsyncCleanup"}
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.Module)
_CLASS_CLOSERS = {"close", "aclose", "__exit__", "__aexit__", "__del__", "shutdown", "cleanup", "dispose",
                  "terminate", "stop", "teardown", "disconnect"}
_HTTPX_NOTE = ("requests->httpx: an httpx.Client owns a connection pool just like requests.Session; create it in "
               "`with httpx.Client() as client:` or close() it (AsyncClient: `async with` / `await client.aclose()`)")


def _writes(call: ast.Call) -> bool:
    mode = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "mode"), None)
    return isinstance(mode, ast.Constant) and isinstance(mode.value, str) and any(c in mode.value for c in "wax+")


class _Visitor(AuditVisitor):
    def run(self, tree: ast.AST) -> None:
        self.parents: dict[int, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parents[id(child)] = node
        super().run(tree)

    def parent(self, node: ast.AST) -> ast.AST | None:
        return self.parents.get(id(node))

    def scope_of(self, node: ast.AST) -> ast.AST:
        p = self.parent(node)
        while p is not None and not isinstance(p, _SCOPES):
            p = self.parent(p)
        return p or self.tree  # type: ignore[return-value]

    def class_of(self, node: ast.AST) -> ast.ClassDef | None:
        p = self.parent(node)
        while p is not None and not isinstance(p, ast.ClassDef):
            p = self.parent(p)
        return p

    def in_finally(self, node: ast.AST, stop: ast.AST) -> bool:
        child, p = node, self.parent(node)
        while p is not None and p is not stop:
            if isinstance(p, ast.Try) and any(child is s for s in p.finalbody):
                return True
            child, p = p, self.parent(p)
        return False

    def stmt_of(self, node: ast.AST) -> ast.stmt | None:
        p: ast.AST | None = node
        while p is not None and not isinstance(p, ast.stmt):
            p = self.parent(p)
        return p  # type: ignore[return-value]

    def kind_of(self, call: ast.Call) -> Kind | None:
        return CTORS.get(self.call_name(call))

    def _sev(self, sev: str) -> str:
        return downgrade(sev) if self.in_test else sev

    def _note(self, kind: Kind, base: str) -> str:
        return f"{base}; {_HTTPX_NOTE}" if kind.category == "http" else base

    def visit_Call(self, node: ast.Call) -> None:
        kind = self.kind_of(node)
        if kind is not None:
            self.stats["resources"] += 1
            self.stats[f"created_{kind.category}"] += 1
            self._classify(node, kind)
        self.generic_visit(node)

    def _classify(self, call: ast.Call, kind: Kind) -> None:
        node: ast.AST = call
        p = self.parent(node)
        while isinstance(p, (ast.BoolOp, ast.IfExp, ast.Await)):
            node, p = p, self.parent(p)
        name = self.call_name(call)
        if isinstance(p, ast.withitem):
            self.stats["with_managed"] += 1
            return
        outer = p if isinstance(p, ast.Call) and any(a is node for a in p.args) else \
            self.parent(p) if isinstance(p, ast.keyword) else None
        if isinstance(outer, ast.Call):
            oname = self.call_name(outer)
            last = oname.rsplit(".", 1)[-1]
            if oname in _WRAPPERS or last in _HANDOVER_METHODS or isinstance(self.parent(outer), ast.withitem):
                self.stats["with_managed" if isinstance(self.parent(outer), ast.withitem) or oname in _WRAPPERS
                           else "handed_over"] += 1
                return
            if kind.category == "file" and not last[:1].isupper():  # Wrapper(open(p)) hands the file over
                self.stats["leaked"] += 1
                self.add(call, "inline-unclosed", self._sev("low"), f"{kind.label} from {name}() passed straight to "
                         f"{oname or 'a call'}() is never closed (relies on garbage collection; ResourceWarning)",
                         f"with {name}(...) as f: {oname or 'use'}(f)")
            else:
                self.stats["handed_over"] += 1
            return
        if isinstance(p, ast.Attribute):
            if p.attr in kind.closers or p.attr in ("__enter__", "__aenter__"):
                self.stats["closed"] += 1
                return
            self.stats["leaked"] += 1
            sev = "medium" if kind.category in ("http", "db", "socket", "process") or _writes(call) else "low"
            self.add(call, "inline-unclosed", self._sev(sev), self._note(kind, f"{kind.label} from {name}() is used "
                     f"for .{p.attr} and dropped without being closed"),
                     "pathlib.Path(p).read_text() / .read_bytes() (opens and closes the file)"
                     if kind is _FILE and p.attr in ("read", "readlines") else f"with {name}(...) as obj: obj.{p.attr}(...)")
            return
        if isinstance(p, (ast.Return, ast.Yield, ast.YieldFrom, ast.Tuple, ast.List, ast.Dict, ast.Set, ast.Starred,
                          ast.Subscript, ast.Lambda)):
            self.stats["handed_over"] += 1
            return
        if isinstance(p, ast.Expr):
            self.stats["leaked"] += 1
            self.add(call, "discarded", self._sev("medium"), self._note(kind, f"{kind.label} from {name}() is created "
                     "and discarded: nobody can close" + (" or wait for it (zombie process)" if kind.category ==
                                                          "process" else " it")),
                     "subprocess.run(...) (waits for the process)" if kind.category == "process"
                     else f"with {name}(...) as obj: ...")
            return
        targets: list[ast.AST] = []
        if isinstance(p, ast.Assign):
            targets = list(p.targets)
        elif isinstance(p, (ast.AnnAssign, ast.NamedExpr)) and p.value is node:
            targets = [p.target]
        if len(targets) != 1:
            self.stats["handed_over" if targets else "unknown"] += 1
            return
        t = targets[0]
        if isinstance(t, ast.Name):
            self._local(call, kind, t.id, p)  # type: ignore[arg-type]
        elif isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id in ("self", "cls"):
            self._attribute(call, kind, t.attr, t.value.id)
        else:
            self.stats["handed_over"] += 1

    def _local(self, call: ast.Call, kind: Kind, var: str, assign: ast.stmt) -> None:
        scope = self.scope_of(call)
        name = self.call_name(call)
        closes: list[ast.AST] = []
        deferred = escaped = wrong = False
        for n in ast.walk(scope):
            if isinstance(n, (ast.Global, ast.Nonlocal)) and var in n.names:
                escaped = True
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == var:
                par = self.parent(n)
                called = isinstance(par, ast.Call) and par.func is n
                if n.attr in kind.closers:
                    if called:
                        closes.append(par)  # type: ignore[arg-type]
                    deferred = deferred or not called
                elif n.attr == "close" and kind is _HTTP_ASYNC and called:
                    wrong = True
                    closes.append(par)  # type: ignore[arg-type]
                elif n.attr in ("__exit__", "__aexit__") and called:
                    closes.append(par)  # type: ignore[arg-type]
            elif isinstance(n, ast.Name) and n.id == var and isinstance(n.ctx, ast.Load):
                if self._escapes(n):
                    escaped = True
            elif isinstance(n, ast.withitem):
                ce = n.context_expr
                if isinstance(ce, ast.Name) and ce.id == var or isinstance(ce, ast.Call) and any(
                        isinstance(a, ast.Name) and a.id == var for a in ce.args):
                    deferred = True
        if wrong:
            self.add(call, "wrong-close", self._sev("medium"), f"{var} = httpx.AsyncClient() is closed with "
                     f"{var}.close(): AsyncClient has no close(), only the coroutine aclose()",
                     f"async with httpx.AsyncClient() as {var}: ... (or await {var}.aclose())")
            self.stats["closed"] += 1
            return
        if deferred or escaped:
            self.stats["closed" if deferred else "handed_over"] += 1
            return
        if isinstance(scope, ast.Module):
            if closes:
                self.stats["closed"] += 1
                return
            self.stats["module_global"] += 1
            sev = "info" if kind.category in ("http", "db", "pool") else "low"
            self.add(call, "module-global", self._sev(sev), self._note(kind, f"module-level {kind.label} {var} = "
                     f"{name}() is never closed"), f"atexit.register({var}.{kind.closers[0]}) or create it lazily and "
                     "close it on shutdown")
            return
        if not closes:
            self.stats["leaked"] += 1
            sev = "medium" if kind.category == "file" and _writes(call) else kind.severity
            why = f"{kind.label} {var} = {name}() is never closed in {self.scope}"
            if kind.category == "file" and _writes(call):
                why += " (buffered writes may be lost)"
            if kind.category == "process":
                why = f"{var} = {name}() is never waited for in {self.scope} (zombie process, open pipes)"
            tip = f"with {name}(...) as {var}: ..." if kind.category != "process" else \
                f"with {name}(...) as {var}: ... (or {var}.communicate() / {var}.wait())"
            if kind is _HTTP_ASYNC or kind is _AIOHTTP:
                tip = f"async with {name}(...) as {var}: ..."
            self.add(call, "never-closed", self._sev(sev), self._note(kind, why), tip)
            return
        self.stats["closed"] += 1
        if any(self.in_finally(c, scope) for c in closes):
            return
        first = min(closes, key=lambda c: getattr(c, "lineno", 0))
        cstmt = self.stmt_of(first)
        body = self._block_of(assign)
        if body is not None and cstmt is not None and cstmt in body and body.index(cstmt) == body.index(assign) + 1:
            return
        self.add(call, "close-not-in-finally", self._sev("low"), f"{var}.{kind.closers[0]}() at line "
                 f"{getattr(first, 'lineno', '?')} is skipped when an exception is raised first",
                 f"with {name}(...) as {var}: ... (or try/finally: {var}.{kind.closers[0]}())")

    def _block_of(self, stmt: ast.stmt) -> list[ast.stmt] | None:
        p = self.parent(stmt)
        for field in ("body", "orelse", "finalbody", "handlers"):
            block = getattr(p, field, None)
            if isinstance(block, list) and any(s is stmt for s in block):
                return block
        return None

    def _escapes(self, name: ast.Name) -> bool:
        node: ast.AST = name
        p = self.parent(node)
        while isinstance(p, (ast.Tuple, ast.List, ast.Set, ast.Starred, ast.BoolOp, ast.IfExp, ast.Await)):
            node, p = p, self.parent(p)
        if isinstance(p, ast.Dict):
            return True
        if isinstance(p, (ast.Return, ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(p, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and getattr(p, "value", None) is node:
            return True
        if isinstance(p, ast.keyword):
            p = self.parent(p)
        if isinstance(p, ast.Call) and p.func is not node:
            callee = self.call_name(p)
            last = callee.rsplit(".", 1)[-1]
            if last in _HANDOVER_METHODS or last[:1].isupper() or callee in _WRAPPERS or last == "partial":
                return True
        return False

    def _attribute(self, call: ast.Call, kind: Kind, attr: str, owner: str) -> None:
        cls = self.class_of(call)
        name = self.call_name(call)
        if cls is None:
            self.stats["handed_over"] += 1
            return
        closed = has_closer = False
        for n in ast.walk(cls):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in _CLASS_CLOSERS:
                has_closer = True
            if isinstance(n, ast.Attribute) and n.attr in (*kind.closers, "__exit__", "__aexit__") and \
                    isinstance(n.value, ast.Attribute) and n.value.attr == attr and \
                    isinstance(n.value.value, ast.Name) and n.value.value.id in ("self", "cls"):
                closed = True
            elif isinstance(n, ast.Call) and any(isinstance(a, ast.Attribute) and a.attr == attr and
                                                 isinstance(a.value, ast.Name) and a.value.id in ("self", "cls")
                                                 for a in n.args) and \
                    self.call_name(n).rsplit(".", 1)[-1] in _HANDOVER_METHODS | {"closing"}:
                closed = True
        if closed:
            self.stats["closed"] += 1
            return
        self.stats["attr_unclosed"] += 1
        sev = "low" if has_closer else ("medium" if kind.category in ("http", "db", "socket", "process") else "low")
        why = f"{owner}.{attr} = {name}() is never closed by {cls.name}" + \
              (" (it has a close-like method that does not close it)" if has_closer else
               " (no close()/__exit__/__del__)")
        closer = kind.closers[0]
        tip = (f"add `def close(self): self.{attr}.{closer}()` plus __enter__/__exit__ so callers can use "
               f"`with {cls.name}(...)`") if not has_closer else f"call self.{attr}.{closer}() from the close method"
        if kind is _HTTP_ASYNC:
            tip = f"add `async def aclose(self): await self.{attr}.aclose()` plus __aenter__/__aexit__"
        self.add(call, "attr-never-closed", self._sev(sev), self._note(kind, why), tip)


def _post(report: dict[str, Any]) -> None:
    s = report["stats"]
    s["leak_rate"] = round(s.get("leaked", 0) / s["resources"], 3) if s.get("resources") else 0.0


def _file_stats(v: AuditVisitor) -> dict[str, Any] | None:
    s = v.stats
    if not s["resources"]:
        return None
    return {k: s[k] for k in ("resources", "with_managed", "closed", "handed_over", "leaked", "attr_unclosed",
                              "module_global")}


def _md_extra(report: dict[str, Any]) -> list[str]:
    s = report["stats"]
    rows = [("resources created", "resources"), ("with-managed", "with_managed"), ("explicitly closed", "closed"),
            ("handed over / returned", "handed_over"), ("leaked", "leaked"), ("unclosed attributes", "attr_unclosed"),
            ("module globals", "module_global")]
    out = ["## Resources", "", "| | Count |", "|---|--:|"] + [f"| {a} | {s.get(b, 0)} |" for a, b in rows]
    cats = {k[8:]: v for k, v in s.items() if k.startswith("created_")}
    if cats:
        out += ["", "By category: " + ", ".join(f"{k} {v}" for k, v in sorted(cats.items()))]
    return out + [""]


def _text_extra(report: dict[str, Any]) -> list[str]:
    s = report["stats"]
    return [f"resources: {s.get('resources', 0)} created, {s.get('with_managed', 0)} with-managed, "
            f"{s.get('closed', 0)} closed, {s.get('handed_over', 0)} handed over, {s.get('leaked', 0)} leaked"]


SPEC = AuditSpec(command="resource-audit", title="Resource leak audit", visitor=_Visitor, rules=RULES,
                 markers=MARKERS, defaults=DEFAULTS, file_stats=_file_stats, md_extra=_md_extra,
                 text_extra=_text_extra, post=_post)


scan_source = partial(scan_text, SPEC)
cmd_resource_audit = partial(run_audit, spec=SPEC)


def register(sub: Any) -> None:
    register_audit(sub, SPEC, "audit resource leaks: files, HTTP clients (requests/httpx), sqlite3, sockets, "
                   "tempfiles, Popen created outside `with` and never closed", __doc__)
