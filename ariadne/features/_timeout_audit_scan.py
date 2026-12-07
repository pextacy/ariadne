"""AST analysis behind ``ariadne timeout-audit``: HTTP calls, their timeout and redirect arguments.

The rules and ``scan_source`` live in ``_timeout_audit_check``; this module holds the call specs,
:class:`Finding` and name resolution. Names are resolved through the file's imports (``import requests as r``, ``from httpx import
Client``...), and objects built by a known constructor (``s = requests.Session()``,
``self.http = session or httpx.Client(timeout=5)``, ``with aiohttp.ClientSession() as s``, or a
parameter annotated ``requests.Session``) are tracked per file so that ``s.get(url)`` is audited
too. The tracking is flow-insensitive: the last constructor seen for a receiver text wins.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
from typing import Any

SEVERITIES = ("high", "medium", "low", "info")
RULES = (
    "missing-timeout",           # call can block forever (requests, urllib3, urllib, http.client)
    "implicit-default-timeout",  # relies on a library default (httpx 5 s, aiohttp 300 s)
    "timeout-none",              # timeout=None explicitly disables the timeout
    "constructor-without-timeout",
    "invalid-timeout-shape",     # requests-style (connect, read) tuple to httpx, bare number to aiohttp
    "redirect-default-change",   # requests follows redirects by default, httpx does not
    "implicit-no-follow-redirects",
    "wrong-redirect-kwarg",      # allow_redirects to httpx / follow_redirects to requests: TypeError
    "rename-redirect-kwarg",     # allow_redirects= must become follow_redirects= under httpx
)
VERBS = ("get", "post", "put", "patch", "delete", "head", "options")
_ALLOW = "allow_redirects"
_FOLLOW = "follow_redirects"
_TEST_DIRS = {"test", "tests", "testing"}


@dataclass(frozen=True)
class CallSpec:
    """How one function, constructor or method treats timeouts and redirects."""
    library: str
    kind: str                         # "func" | "ctor" | "method"
    timeout_pos: int | None = None    # 0-based positional index of ``timeout`` (receiver excluded)
    method_pos: int | None = None     # positional index of the HTTP method for ``request(...)``
    redirects: str | None = None      # "requests" | "httpx": whose redirect semantics apply
    verb: str | None = None           # fixed HTTP verb (``get`` ...) or None for ``request``


@dataclass(frozen=True)
class Instance:
    """An object created by a known constructor (or declared by annotation)."""
    library: str
    cls: str
    known: bool                       # False when only an annotation told us the type
    has_timeout: bool = False
    timeout_none: bool = False
    follow_redirects: bool = False


@dataclass
class Finding:
    path: str
    line: int
    col: int
    rule: str
    severity: str
    library: str
    call: str
    code: str
    message: str
    fix: str
    behaviour_change: str | None = None
    in_test: bool = False
    via_kwargs: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if not out["extra"]:
            out.pop("extra")
        return out


def _module_specs() -> dict[str, CallSpec]:
    specs: dict[str, CallSpec] = {}
    for verb in VERBS:
        specs[f"requests.{verb}"] = CallSpec("requests", "func", redirects="requests", verb=verb)
        specs[f"requests.api.{verb}"] = specs[f"requests.{verb}"]
        specs[f"httpx.{verb}"] = CallSpec("httpx", "func", redirects="httpx", verb=verb)
    for mod in ("requests", "requests.api"):
        specs[f"{mod}.request"] = CallSpec("requests", "func", method_pos=0, redirects="requests")
    for name in ("request", "stream"):
        specs[f"httpx.{name}"] = CallSpec("httpx", "func", method_pos=0, redirects="httpx")
    specs["urllib3.request"] = CallSpec("urllib3", "func", method_pos=0)
    specs["aiohttp.request"] = CallSpec("aiohttp", "func", method_pos=0)
    specs["urllib.request.urlopen"] = CallSpec("urllib", "func", timeout_pos=2)
    for ctor in ("requests.Session", "requests.session", "requests.sessions.Session"):
        specs[ctor] = CallSpec("requests", "ctor")
    for ctor in ("httpx.Client", "httpx.AsyncClient"):
        specs[ctor] = CallSpec("httpx", "ctor")
    for ctor in ("urllib3.PoolManager", "urllib3.ProxyManager", "urllib3.poolmanager.PoolManager"):
        specs[ctor] = CallSpec("urllib3", "ctor")
    for ctor in ("urllib3.HTTPConnectionPool", "urllib3.HTTPSConnectionPool"):
        specs[ctor] = CallSpec("urllib3", "ctor", timeout_pos=2)
    specs["urllib3.connection_from_url"] = CallSpec("urllib3", "ctor")
    specs["aiohttp.ClientSession"] = CallSpec("aiohttp", "ctor")
    for ctor in ("http.client.HTTPConnection", "http.client.HTTPSConnection"):
        specs[ctor] = CallSpec("http.client", "ctor", timeout_pos=2)
    return specs


def _method_specs() -> dict[str, dict[str, CallSpec]]:
    requests = {v: CallSpec("requests", "method", redirects="requests", verb=v) for v in VERBS}
    requests["request"] = CallSpec("requests", "method", timeout_pos=8, method_pos=0, redirects="requests")
    httpx = {v: CallSpec("httpx", "method", redirects="httpx", verb=v) for v in VERBS}
    httpx.update({n: CallSpec("httpx", "method", method_pos=0, redirects="httpx") for n in ("request", "stream")})
    urllib3 = {n: CallSpec("urllib3", "method", method_pos=0)
               for n in ("request", "urlopen", "request_encode_url", "request_encode_body")}
    aiohttp = {v: CallSpec("aiohttp", "method", verb=v) for v in VERBS}
    aiohttp.update(request=CallSpec("aiohttp", "method", method_pos=0), ws_connect=CallSpec("aiohttp", "method"))
    return {"requests": requests, "httpx": httpx, "urllib3": urllib3, "aiohttp": aiohttp}


MODULE_SPECS = _module_specs()
METHOD_SPECS = _method_specs()
_ROOTS = {"requests", "httpx", "urllib3", "aiohttp", "urllib", "http"}


def collect_aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> dotted origin for every import of an HTTP library in the module."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in _ROOTS:
                    continue
                if a.asname:
                    aliases[a.asname] = a.name
                else:
                    root = a.name.split(".")[0]
                    aliases[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            if node.module.split(".")[0] not in _ROOTS:
                continue
            for a in node.names:
                if a.name != "*":
                    aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    return aliases


def dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """Resolve ``Name``/``Attribute`` chains through the import aliases, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in aliases:
        return None
    return ".".join([aliases[node.id], *reversed(parts)])


def _normalise(name: str) -> str:
    """``requests.sessions.Session`` style aliases to the public spelling used in MODULE_SPECS."""
    for prefix, repl in (("aiohttp.client.", "aiohttp."), ("httpx._client.", "httpx."), ("httpx._api.", "httpx.")):
        if name.startswith(prefix):
            return repl + name[len(prefix):]
    return name


def module_spec(func: ast.AST, aliases: dict[str, str]) -> tuple[str, CallSpec] | None:
    name = dotted(func, aliases)
    if name is None:
        return None
    name = _normalise(name)
    spec = MODULE_SPECS.get(name)
    return (name, spec) if spec else None


def kwarg(call: ast.Call, name: str) -> ast.keyword | None:
    return next((k for k in call.keywords if k.arg == name), None)


def has_star_kwargs(call: ast.Call) -> bool:
    return any(k.arg is None for k in call.keywords) or any(isinstance(a, ast.Starred) for a in call.args)


def timeout_arg(call: ast.Call, spec: CallSpec) -> ast.AST | None:
    """The expression passed as timeout (keyword or positional), else None."""
    kw = kwarg(call, "timeout")
    if kw is not None:
        return kw.value
    pos = spec.timeout_pos
    if pos is not None and len(call.args) > pos and not any(isinstance(a, ast.Starred) for a in call.args[:pos + 1]):
        return call.args[pos]
    return None


def is_none(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def literal_true(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def http_verb(call: ast.Call, spec: CallSpec) -> str | None:
    """Lower-case HTTP verb when known statically (``get`` or a literal ``request("HEAD", ...)``)."""
    if spec.verb:
        return spec.verb
    kw = kwarg(call, "method")
    node = kw.value if kw is not None else (
        call.args[spec.method_pos] if spec.method_pos is not None and len(call.args) > spec.method_pos else None)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.lower()
    return None


def instance_from_ctor(call: ast.Call, spec: CallSpec, cls: str) -> Instance:
    t = timeout_arg(call, spec)
    return Instance(library=spec.library, cls=cls, known=True, has_timeout=t is not None and not is_none(t),
                    timeout_none=is_none(t), follow_redirects=literal_true(getattr(kwarg(call, _FOLLOW), "value", None)))


def is_test_path(path: str) -> bool:
    parts = path.replace("\\", "/").split("/")
    name = parts[-1]
    return (any(p in _TEST_DIRS for p in parts[:-1]) or name.startswith("test_") or name.endswith("_test.py")
            or name == "conftest.py")
