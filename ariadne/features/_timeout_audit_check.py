"""Timeout and redirect rules for ``ariadne timeout-audit`` (see ``timeout_audit`` for the CLI).

``scan_source(source, path, opts)`` returns ``(findings, n_suppressed)`` for one Python file.
Each finding carries a severity, a message, a ``fix`` sentence and, where the rewrite is
mechanical, a ``suggestion``: the call re-rendered with the fix applied (``ast.unparse``).
"""
from __future__ import annotations

import ast
import copy
from typing import Any

from ariadne.features._timeout_audit_scan import (
    _ALLOW,
    _FOLLOW,
    METHOD_SPECS,
    SEVERITIES,
    CallSpec,
    Finding,
    Instance,
    collect_aliases,
    dotted,
    has_star_kwargs,
    http_verb,
    instance_from_ctor,
    is_none,
    is_test_path,
    kwarg,
    module_spec,
    timeout_arg,
)

_HTTPX_CHANGE = ("requests waits forever without a timeout; httpx applies a 5 s default and raises "
                 "httpx.ConnectTimeout/ReadTimeout, so slow endpoints start failing after migration")
_REDIRECT_CHANGE = ("requests follows redirects for every verb except HEAD; httpx does not follow them by "
                    "default and returns the 3xx response instead")
_CTOR_SEVERITY = {"requests": "low", "httpx": "info", "urllib3": "medium", "aiohttp": "low", "http.client": "medium"}
_CTOR_MESSAGE = {
    "requests": "requests.Session cannot carry a timeout: every request made through it needs timeout=",
    "httpx": "client relies on httpx's implicit 5 s timeout",
    "urllib3": "pool has no timeout: requests through it block until the OS gives up",
    "aiohttp": "session relies on aiohttp's default ClientTimeout(total=300)",
    "http.client": "connection has no timeout: socket operations block indefinitely",
}


class _Ctx:
    """Per-file state shared by the checks."""

    def __init__(self, path: str, source: str, opts: dict[str, Any]) -> None:
        self.path = path
        self.lines = source.splitlines()
        self.opts = opts
        self.in_test = is_test_path(path)
        self.timeout = opts["suggested_timeout"]

    def code(self, node: ast.AST) -> str:
        from ariadne.guard.policy import redact

        line = self.lines[node.lineno - 1].strip() if 0 < node.lineno <= len(self.lines) else ""
        return redact(line)[: int(self.opts["text_chars"])]

    def suppressed(self, node: ast.AST) -> bool:
        markers = [m.lower() for m in self.opts["allow_markers"]]
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        span = self.lines[max(node.lineno - 1, 0): end]
        return any(m in ln.lower() for ln in span for m in markers)


def _downgrade(severity: str) -> str:
    return SEVERITIES[min(SEVERITIES.index(severity) + 1, len(SEVERITIES) - 1)]


def _suggest(call: ast.Call, *, set_kw: dict[str, str] | None = None, drop: str | None = None,
             rename: tuple[str, str] | None = None, drop_pos: int | None = None) -> str:
    """The call re-rendered with keywords set / renamed / removed (a suggestion, not an edit)."""
    from ariadne.guard.policy import redact

    new = copy.deepcopy(call)
    if drop_pos is not None and len(new.args) > drop_pos:
        new.args = new.args[:drop_pos] + new.args[drop_pos + 1:]
    new.keywords = [k for k in new.keywords if drop is None or k.arg != drop]
    for k in new.keywords:
        if rename and k.arg == rename[0]:
            k.arg = rename[1]
    for name, expr in (set_kw or {}).items():
        value = ast.parse(expr, mode="eval").body
        existing = next((k for k in new.keywords if k.arg == name), None)
        if existing is not None:
            existing.value = value
        else:
            star = next((i for i, k in enumerate(new.keywords) if k.arg is None), len(new.keywords))
            new.keywords.insert(star, ast.keyword(arg=name, value=value))
    return redact(ast.unparse(new))[:400]


def _timeout_expr(library: str, seconds: float) -> str:
    if library == "aiohttp":
        return f"aiohttp.ClientTimeout(total={seconds})"
    return str(seconds)


def _finding(ctx: _Ctx, call: ast.Call, name: str, spec: CallSpec, rule: str, severity: str, message: str,
             fix: str, *, change: str | None = None, suggestion: str | None = None) -> Finding:
    via = has_star_kwargs(call)
    if via and rule in ("missing-timeout", "constructor-without-timeout", "redirect-default-change",
                        "implicit-default-timeout"):
        severity = _downgrade(severity)
        message += " (a value may still arrive through *args/**kwargs)"
    extra = {"suggestion": suggestion} if suggestion else {}
    return Finding(path=ctx.path, line=call.lineno, col=call.col_offset + 1, rule=rule, severity=severity,
                   library=spec.library, call=name, code=ctx.code(call), message=message, fix=fix,
                   behaviour_change=change, in_test=ctx.in_test, via_kwargs=via, extra=extra)


def _missing(ctx: _Ctx, call: ast.Call, name: str, spec: CallSpec, inst: Instance | None) -> Finding | None:
    t = ctx.timeout
    lib = spec.library
    add = _suggest(call, set_kw={"timeout": _timeout_expr(lib, t)})
    if lib == "requests":
        return _finding(ctx, call, name, spec, "missing-timeout", "high",
                        "no timeout: requests waits forever on a stalled server",
                        f"pass timeout={t} (or a (connect, read) tuple such as (3.05, {t})); after migrating to "
                        f"httpx keep it explicit, e.g. timeout=httpx.Timeout({t})",
                        change=_HTTPX_CHANGE, suggestion=add)
    if lib in ("urllib3", "urllib"):
        if inst is not None and (not inst.known or inst.has_timeout or inst.timeout_none):
            return None  # the pool's own timeout (or its own finding) governs this call
        return _finding(ctx, call, name, spec, "missing-timeout", "high",
                        "no timeout: the call blocks until the OS-level socket timeout (usually never)",
                        f"pass timeout={t}" + (" (or urllib3.Timeout(connect=..., read=...))" if lib == "urllib3"
                                               else ""), suggestion=add)
    if inst is not None:
        return None  # httpx / aiohttp clients carry their own timeout
    if lib == "httpx":
        return _finding(ctx, call, name, spec, "implicit-default-timeout", "info",
                        "relies on httpx's implicit 5 s timeout",
                        f"make the budget explicit: timeout={t} or timeout=httpx.Timeout({t}, connect=...)",
                        suggestion=add)
    return _finding(ctx, call, name, spec, "implicit-default-timeout", "info",
                    "relies on aiohttp's default ClientTimeout(total=300)",
                    f"pass timeout=aiohttp.ClientTimeout(total={t})", suggestion=add)


def _ctor_missing(ctx: _Ctx, call: ast.Call, name: str, spec: CallSpec) -> Finding:
    lib, t = spec.library, ctx.timeout
    if lib == "requests":
        return _finding(ctx, call, name, spec, "constructor-without-timeout", _CTOR_SEVERITY[lib],
                        _CTOR_MESSAGE[lib],
                        f"pass timeout= on each call (or wrap the session); when migrating, construct "
                        f"httpx.Client(timeout={t}) so the 5 s default is not inherited by accident",
                        change="httpx.Client applies a 5 s default timeout to every request; the requests "
                               "session had none")
    return _finding(ctx, call, name, spec, "constructor-without-timeout", _CTOR_SEVERITY[lib], _CTOR_MESSAGE[lib],
                    f"pass timeout={_timeout_expr(lib, t)} to the constructor",
                    suggestion=_suggest(call, set_kw={"timeout": _timeout_expr(lib, t)}))


def _timeout_value(ctx: _Ctx, call: ast.Call, name: str, spec: CallSpec, value: ast.AST) -> Finding | None:
    lib, t = spec.library, ctx.timeout
    if is_none(value):
        change = ("an explicit None keeps the no-timeout behaviour under httpx too: still unbounded"
                  if lib == "requests" else None)
        drop_pos = spec.timeout_pos if kwarg(call, "timeout") is None else None
        return _finding(ctx, call, name, spec, "timeout-none", "medium",
                        "timeout=None disables the timeout entirely" +
                        (" (overrides httpx's 5 s default)" if lib == "httpx" else ""),
                        f"use a finite timeout, e.g. timeout={_timeout_expr(lib, t)}", change=change,
                        suggestion=_suggest(call, drop="timeout", drop_pos=drop_pos,
                                            set_kw={"timeout": _timeout_expr(lib, t)}))
    if lib == "httpx" and isinstance(value, ast.Tuple) and len(value.elts) != 4:
        hint = ""
        if len(value.elts) == 2:
            c, r = (ast.unparse(e) for e in value.elts)
            hint = f"httpx.Timeout({r}, connect={c})"
        return _finding(ctx, call, name, spec, "invalid-timeout-shape", "high",
                        f"httpx does not accept a {len(value.elts)}-tuple timeout (requests-style (connect, read))",
                        f"use {hint or 'httpx.Timeout(read, connect=...)'}",
                        suggestion=_suggest(call, set_kw={"timeout": hint}) if hint else None)
    if lib == "aiohttp" and isinstance(value, ast.Constant) and isinstance(value.value, (int, float)):
        return _finding(ctx, call, name, spec, "invalid-timeout-shape", "low",
                        "aiohttp expects an aiohttp.ClientTimeout, not a bare number",
                        f"use timeout=aiohttp.ClientTimeout(total={value.value})",
                        suggestion=_suggest(call, set_kw={"timeout": f"aiohttp.ClientTimeout(total={value.value})"}))
    return None


def check_timeout(ctx: _Ctx, call: ast.Call, name: str, spec: CallSpec, inst: Instance | None) -> list[Finding]:
    value = timeout_arg(call, spec)
    if spec.kind == "ctor" and spec.library == "requests":
        return [_ctor_missing(ctx, call, name, spec)]
    if value is not None:
        found = _timeout_value(ctx, call, name, spec, value)
        return [found] if found else []
    if spec.kind == "ctor":
        return [_ctor_missing(ctx, call, name, spec)]
    found = _missing(ctx, call, name, spec, inst)
    return [found] if found else []


def check_redirects(ctx: _Ctx, call: ast.Call, name: str, spec: CallSpec, inst: Instance | None) -> list[Finding]:
    allow, follow = kwarg(call, _ALLOW), kwarg(call, _FOLLOW)
    if spec.library == "httpx" and allow is not None:
        return [_finding(ctx, call, name, spec, "wrong-redirect-kwarg", "high",
                         "httpx does not accept allow_redirects= (TypeError at runtime)",
                         "rename allow_redirects= to follow_redirects=",
                         suggestion=_suggest(call, rename=(_ALLOW, _FOLLOW)))]
    if spec.library == "requests" and follow is not None:
        return [_finding(ctx, call, name, spec, "wrong-redirect-kwarg", "high",
                         "requests does not accept follow_redirects= (TypeError at runtime)",
                         "rename follow_redirects= to allow_redirects= (or finish the httpx migration)",
                         suggestion=_suggest(call, rename=(_FOLLOW, _ALLOW)))]
    if spec.kind == "ctor" or spec.redirects is None:
        return []
    verb = http_verb(call, spec)
    if spec.library == "requests":
        if allow is not None:
            return [_finding(ctx, call, name, spec, "rename-redirect-kwarg", "info",
                             "allow_redirects= is requests-only",
                             "rename it to follow_redirects= when migrating to httpx")]
        if verb == "head":
            return []
        return [_finding(ctx, call, name, spec, "redirect-default-change", "medium",
                         "relies on requests following redirects by default" +
                         ("" if verb else " (HTTP method not known statically)"),
                         "when migrating to httpx pass follow_redirects=True (or handle 3xx explicitly)",
                         change=_REDIRECT_CHANGE)]
    if follow is not None or verb == "head" or (inst is not None and inst.follow_redirects) \
            or has_star_kwargs(call) or not ctx.opts["report_httpx_redirects"]:
        return []
    return [_finding(ctx, call, name, spec, "implicit-no-follow-redirects", "low",
                     "httpx will not follow redirects here (follow_redirects defaults to False)",
                     "pass follow_redirects=True if the endpoint may redirect (requests did so implicitly)",
                     suggestion=_suggest(call, set_kw={_FOLLOW: "True"}))]


def _ctor_calls(value: ast.AST | None, aliases: dict[str, str]) -> list[tuple[ast.Call, str, CallSpec]]:
    """Known constructor calls inside an assigned value (``x or Ctor()``, ``A() if c else B()``...)."""
    if isinstance(value, ast.Await):
        value = value.value
    if isinstance(value, ast.Call):
        found = module_spec(value.func, aliases)
        return [(value, *found)] if found and found[1].kind == "ctor" else []
    if isinstance(value, ast.BoolOp):
        return [c for v in value.values for c in _ctor_calls(v, aliases)]
    if isinstance(value, ast.IfExp):
        return _ctor_calls(value.body, aliases) + _ctor_calls(value.orelse, aliases)
    return []


def _annotated_ctor(ann: ast.AST | None, aliases: dict[str, str]) -> tuple[str, CallSpec] | None:
    """A known client class named in an annotation (``Optional[requests.Session]``, ``"httpx.Client"``...)."""
    if ann is None:
        return None
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try:
            ann = ast.parse(ann.value, mode="eval").body
        except SyntaxError:
            return None
    for node in ast.walk(ann):
        found = module_spec(node, aliases) if isinstance(node, (ast.Name, ast.Attribute)) else None
        if found and found[1].kind == "ctor" and found[1].library in METHOD_SPECS:
            return found
    return None


def track_instances(tree: ast.AST, aliases: dict[str, str]) -> dict[str, Instance]:
    """Receiver text (``s``, ``self.session``) -> the client object it holds."""
    known: dict[str, Instance] = {}
    declared: dict[str, Instance] = {}

    def bind(target: ast.AST, value: ast.AST | None) -> None:
        if not isinstance(target, (ast.Name, ast.Attribute)):
            return
        for call, name, spec in _ctor_calls(value, aliases):
            if spec.library in METHOD_SPECS:
                known[ast.unparse(target)] = instance_from_ctor(call, spec, name)

    def declare(key: str, ann: ast.AST | None) -> None:
        found = _annotated_ctor(ann, aliases)
        if found:
            declared[key] = Instance(library=found[1].library, cls=found[0], known=False)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        elif isinstance(node, ast.AnnAssign):
            bind(node.target, node.value)
            if isinstance(node.target, (ast.Name, ast.Attribute)):
                declare(ast.unparse(node.target), node.annotation)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    bind(item.optional_vars, item.context_expr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs]:
                declare(arg.arg, arg.annotation)
    return {**declared, **known}


def _alternatives(node: ast.AST) -> list[ast.AST]:
    """The objects a receiver may evaluate to: ``(session or requests)`` -> [session, requests]."""
    if isinstance(node, ast.BoolOp):
        return [x for v in node.values for x in _alternatives(v)]
    if isinstance(node, ast.IfExp):
        return _alternatives(node.body) + _alternatives(node.orelse)
    return [node]


def _receiver_target(receiver: ast.AST, attr: str, aliases: dict[str, str], instances: dict[str, Instance]
                     ) -> tuple[str, CallSpec, Instance | None] | None:
    """Resolve ``<receiver>.<attr>(...)`` for one receiver alternative."""
    inst: Instance | None = None
    if isinstance(receiver, ast.Call):
        ctors = _ctor_calls(receiver, aliases)
        if ctors and ctors[0][2].library in METHOD_SPECS:
            inst = instance_from_ctor(*ctors[0])
    elif isinstance(receiver, (ast.Name, ast.Attribute)):
        found = module_spec(ast.Attribute(value=receiver, attr=attr, ctx=ast.Load()), aliases)
        if found:
            return found[0], found[1], None
        if dotted(receiver, aliases) is None:
            inst = instances.get(ast.unparse(receiver))
    if inst is None:
        return None
    spec = METHOD_SPECS[inst.library].get(attr)
    return (f"{inst.cls}.{attr}", spec, inst) if spec else None


def _resolve(call: ast.Call, aliases: dict[str, str], instances: dict[str, Instance]
             ) -> tuple[str, CallSpec, Instance | None] | None:
    found = module_spec(call.func, aliases)
    if found:
        return found[0], found[1], None
    if not isinstance(call.func, ast.Attribute):
        return None
    for receiver in _alternatives(call.func.value):
        target = _receiver_target(receiver, call.func.attr, aliases, instances)
        if target:
            return target
    return None


def scan_source(source: str, path: str, opts: dict[str, Any]) -> tuple[list[Finding], int]:
    """(findings, suppressed count) for one file; raises SyntaxError on unparsable source."""
    tree = ast.parse(source, filename=path)
    aliases = collect_aliases(tree)
    if not aliases:
        return [], 0
    instances = track_instances(tree, aliases)
    ctx = _Ctx(path, source, opts)
    disabled = set(opts["disabled_rules"])
    findings: list[Finding] = []
    suppressed = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        resolved = _resolve(node, aliases, instances)
        if resolved is None:
            continue
        name, spec, inst = resolved
        found = [f for f in check_timeout(ctx, node, name, spec, inst) + check_redirects(ctx, node, name, spec, inst)
                 if f.rule not in disabled]
        if found and ctx.suppressed(node):
            suppressed += len(found)
            continue
        findings.extend(found)
    findings.sort(key=lambda f: (f.line, f.col, f.rule))
    return findings, suppressed

