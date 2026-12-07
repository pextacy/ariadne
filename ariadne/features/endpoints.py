"""HTTP endpoint inventory (``ariadne endpoints``): every outgoing HTTP call site, its method, URL
pattern, host and path template, grouped by host.

Usage::

    python -m ariadne endpoints --repo path/to/repo                       # JSON on stdout
    python -m ariadne endpoints --repo R --format md                      # tables grouped by host
    python -m ariadne endpoints --repo R --format csv --out endpoints.csv
    python -m ariadne endpoints pkg/ --exclude 'tests/*' --host 'api.*'

Call sites: ``requests``/``httpx`` module functions (``get``... ``request``, ``httpx.stream``),
``urllib.request.urlopen`` (with a URL or a ``Request(url, method=...)``), ``urllib.request.Request``,
``urllib3.request``, ``aiohttp.request`` and the methods of client objects tracked by a simple
per-module dataflow: ``s = requests.Session()``, ``self.http = httpx.Client(base_url=...)``,
``with httpx.Client() as c``, ``async with aiohttp.ClientSession() as s``, ``urllib3.PoolManager()``.
``base_url=`` of an httpx client is joined with relative paths.

URLs: string literals; f-strings and ``"...".format(...)`` / ``%`` / ``+`` concatenations become
patterns with ``{placeholders}``; a name bound to a string constant in the module (or assigned once
in the enclosing function) is resolved. The host is taken from the pattern (``(dynamic)`` when it
comes from a placeholder) and the path template replaces placeholders with ``{name}``.

Hard-coded credentials (``https://user:pass@host``, ``?api_key=...&token=...`` with literal values)
are flagged and always redacted in the output (``***``); everything echoed also goes through
``guard.policy.redact``. Exit 1 when credentials are found, else 0; 2 on bad input.
Formats: json (default), md, csv. Config (``features.endpoints``): include, exclude, exclude_dirs.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

FEATURE = {
    "name": "endpoints",
    "summary": "inventory of outgoing HTTP call sites (requests/httpx/urllib/aiohttp + tracked sessions): method, "
               "URL pattern, host, path template, grouped by host; flags credentials in URLs; json/md/csv",
    "commands": ["endpoints"],
}

DEFAULTS: dict[str, Any] = {"include": [], "exclude": [], "exclude_dirs": []}
FORMATS = ("json", "md", "csv")
VERBS = ("get", "post", "put", "patch", "delete", "head", "options")
DYNAMIC = "(dynamic)"
_CRED_PARAMS = re.compile(r"^(api_?key|apikey|key|token|access_token|auth|password|passwd|pwd|secret|"
                          r"client_secret|signature|sig)$", re.I)
_PLACEHOLDER = re.compile(r"\{[^{}]*\}")


@dataclass
class Endpoint:
    path: str
    line: int
    library: str
    call: str
    method: str
    url: str
    host: str
    path_template: str
    url_kind: str                  # literal | pattern | dynamic
    via: str = "module"            # module | session
    credentials: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Urls:
    """Turns URL expressions into patterns, resolving simple string constants."""

    def __init__(self, source: str, consts: dict[str, str]) -> None:
        self.source, self.consts = source, consts

    def placeholder(self, node: ast.AST) -> str:
        from ariadne.features._unsafe_calls_common import src

        return "{" + src(self.source, node, 40).replace("{", "(").replace("}", ")") + "}"

    def pattern(self, node: ast.AST | None, local: dict[str, str] | None = None) -> tuple[str, str]:
        """(pattern, kind): kind is literal | pattern | dynamic."""
        if node is None:
            return "", "dynamic"
        text = self._pat(node, local or {}, 0)
        if text is None:
            return self.placeholder(node), "dynamic"
        return text, "pattern" if _PLACEHOLDER.search(text) else "literal"

    def _pat(self, node: ast.AST, local: dict[str, str], depth: int) -> str | None:
        if depth > 8:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in local:
                return local[node.id]
            if node.id in self.consts:
                return self.consts[node.id]
            return None
        if isinstance(node, ast.JoinedStr):
            parts = []
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                elif isinstance(v, ast.FormattedValue):
                    inner = self._pat(v.value, local, depth + 1) if isinstance(v.value, ast.Name) else None
                    parts.append(inner if inner is not None else self.placeholder(v.value))
            return "".join(parts)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self._pat(node.left, local, depth + 1)
            right = self._pat(node.right, local, depth + 1)
            if left is None and right is None:
                return None
            return (left if left is not None else self.placeholder(node.left)) + \
                (right if right is not None else self.placeholder(node.right))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            base = self._pat(node.left, local, depth + 1)
            if base is not None:
                return re.sub(r"%(\([^)]*\))?[-#0 +]*\d*(\.\d+)?[sdifrxa]", "{}", base)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            return self._pat(node.func.value, local, depth + 1)
        return None


def split_url(url: str) -> tuple[str, str]:
    """(host, path template) of a URL pattern; placeholders become ``{name}``."""
    if not url:
        return DYNAMIC, ""
    if url.startswith("{"):
        end = url.find("}")
        rest = url[end + 1:] if end != -1 else ""
        return DYNAMIC, _template(rest.split("?", 1)[0] or "/")
    if "://" not in url:
        return "(relative)", _template(url.split("?", 1)[0])
    safe = _PLACEHOLDER.sub("PLACEHOLDER", url)
    try:
        parts = urlsplit(safe)
        host = parts.hostname or DYNAMIC
    except ValueError:
        return DYNAMIC, ""
    if "PLACEHOLDER" in (host or "").upper():
        host = DYNAMIC
    scheme_end = url.find("://") + 3
    slash = url.find("/", scheme_end)
    path = url[slash:].split("?", 1)[0].split("#", 1)[0] if slash != -1 else "/"
    return host.lower() if host != DYNAMIC else host, _template(path)


def _template(path: str) -> str:
    def name(m: re.Match[str]) -> str:
        inner = m.group(0)[1:-1].strip()
        tail = re.split(r"[.\[(]", inner)[-1] if inner else ""
        ident = re.sub(r"\W+", "_", tail.strip(")]'\" ")) or "param"
        return "{" + ident + "}"

    return _PLACEHOLDER.sub(name, path) or "/"


def find_credentials(url: str) -> tuple[str, list[str]]:
    """(redacted url, kinds) for userinfo passwords and credential-like query parameters with literal values."""
    kinds: list[str] = []
    out = url
    m = re.match(r"^([a-z][a-z0-9+.-]*://)([^/@\s]+)@", url, re.I)
    if m and not _PLACEHOLDER.fullmatch(m.group(2)):
        user, _, pw = m.group(2).partition(":")
        if pw and not _PLACEHOLDER.fullmatch(pw):
            kinds.append("userinfo-password")
            out = f"{m.group(1)}{user}:***@{url[m.end():]}"
        elif not pw and user and not _PLACEHOLDER.search(user):
            kinds.append("userinfo-token")
            out = f"{m.group(1)}***@{url[m.end():]}"
    if "?" in out:
        head, _, query = out.partition("?")
        pairs = parse_qsl(query.split("#", 1)[0], keep_blank_values=True)
        new_query = []
        for k, v in pairs:
            if _CRED_PARAMS.match(k) and v and not _PLACEHOLDER.fullmatch(v):
                kinds.append(f"query-{k.lower()}")
                v = "***"
            new_query.append(f"{k}={v}")
        if pairs:
            out = head + "?" + "&".join(new_query)
    return out, kinds


class _Visitor(ast.NodeVisitor):
    def __init__(self, source: str, rel: str) -> None:
        self.source, self.rel = source, rel
        self.found: list[Endpoint] = []
        self.aliases: dict[str, str] = {}
        self.instances: dict[str, tuple[str, ast.Call]] = {}
        self.urls: _Urls
        self.local_stack: list[dict[str, str]] = [{}]

    def run(self, tree: ast.Module) -> list[Endpoint]:
        from ariadne.features._unsafe_calls_common import collect_aliases, http_instances

        self.aliases = collect_aliases(tree)
        self.instances = http_instances(tree, self.aliases)
        consts = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        consts[t.id] = stmt.value.value
        self.urls = _Urls(self.source, consts)
        self.visit(tree)
        return self.found

    def _function(self, node: ast.AST) -> None:
        local: dict[str, str] = {}
        counts = Counter()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                counts[sub.targets[0].id] += 1
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name) \
                    and counts[sub.targets[0].id] == 1:
                pat, kind = self.urls.pattern(sub.value, local)
                if kind != "dynamic" and ("/" in pat or "://" in pat):
                    local[sub.targets[0].id] = pat
        self.local_stack.append(local)
        self.generic_visit(node)
        self.local_stack.pop()

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def visit_Call(self, node: ast.Call) -> None:
        hit = self._classify(node)
        if hit:
            self._record(node, *hit)
        self.generic_visit(node)

    def _classify(self, node: ast.Call) -> tuple[str, str, str, ast.AST | None, str, str] | None:
        """(library, call, method, url node, via, base_url) or None."""
        from ariadne.features._unsafe_calls_common import dotted, kwarg, target_text

        name = dotted(node.func, self.aliases) or ""
        args = node.args
        lib = name.split(".")[0]
        if lib in ("requests", "httpx") and name.count(".") == 1 or name.startswith("requests.api."):
            verb = name.rsplit(".", 1)[1]
            if verb in VERBS:
                return lib, name, verb.upper(), args[0] if args else kwarg(node, "url"), "module", ""
            if verb in ("request", "stream"):
                return lib, name, self._method(args[0] if args else kwarg(node, "method")), \
                    args[1] if len(args) > 1 else kwarg(node, "url"), "module", ""
        if name in ("urllib3.request", "aiohttp.request"):
            return lib, name, self._method(args[0] if args else kwarg(node, "method")), \
                args[1] if len(args) > 1 else kwarg(node, "url"), "module", ""
        if name in ("urllib.request.urlopen", "urllib.request.Request", "urllib2.urlopen", "urllib2.Request"):
            target = args[0] if args else kwarg(node, "url")
            method = "GET"
            if isinstance(target, ast.Call) and (dotted(target.func, self.aliases) or "").endswith(".Request"):
                return None  # the inner Request(...) is recorded itself
            m = kwarg(node, "method")
            data = kwarg(node, "data") or (args[1] if len(args) > 1 else None)
            if m is not None:
                method = self._method(m)
            elif data is not None and not (isinstance(data, ast.Constant) and data.value is None):
                method = "POST"
            return "urllib", name, method, target, "module", ""
        if isinstance(node.func, ast.Attribute):
            recv = target_text(node.func.value)
            if recv in self.instances:
                lib, ctor = self.instances[recv]
                base = kwarg(ctor, "base_url")
                base_pat = self.urls.pattern(base)[0] if base is not None else ""
                attr = node.func.attr
                if attr in VERBS:
                    return lib, f"{recv}.{attr}", attr.upper(), args[0] if args else kwarg(node, "url"), "session", base_pat
                if attr in ("request", "stream", "urlopen"):
                    return lib, f"{recv}.{attr}", self._method(args[0] if args else kwarg(node, "method")), \
                        args[1] if len(args) > 1 else kwarg(node, "url"), "session", base_pat
        return None

    def _method(self, node: ast.AST | None) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value.upper()
        return "?"

    def _record(self, node: ast.Call, lib: str, call: str, method: str, url_node: ast.AST | None, via: str,
                base_url: str) -> None:
        from ariadne.features._unsafe_calls_common import clean

        url, kind = self.urls.pattern(url_node, self.local_stack[-1])
        if base_url and "://" not in url and not url.startswith("{"):
            url = base_url.rstrip("/") + "/" + url.lstrip("/")
            kind = "pattern" if _PLACEHOLDER.search(url) else kind
        redacted, creds = find_credentials(url)
        host, path = split_url(redacted)
        if kind == "dynamic" and host == DYNAMIC:
            path = ""
        self.found.append(Endpoint(self.rel, node.lineno, lib, call, method, clean(redacted), host, clean(path),
                                   kind, via, creds))


def scan_source(source: str, rel: str) -> list[Endpoint]:
    tree = ast.parse(source, filename=rel)
    return _Visitor(source, rel).run(tree)


def build_inventory(base: Path, roots: list[Path], opts: dict[str, Any], host_globs: list[str] | None = None) -> dict[str, Any]:
    import fnmatch

    from ariadne.features._unsafe_calls_common import iter_files, read_source, skip_dirs

    found: list[Endpoint] = []
    errors: list[dict[str, str]] = []
    n_files = 0
    for path, rel in iter_files(base, roots, include=opts["include"], exclude=opts["exclude"], skip_dirs=skip_dirs(opts)):
        n_files += 1
        try:
            found += scan_source(read_source(path), rel)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
    if host_globs:
        found = [e for e in found if any(fnmatch.fnmatchcase(e.host, g) for g in host_globs)]
    found.sort(key=lambda e: (e.host, e.path_template, e.method, e.path, e.line))
    groups: dict[str, list[Endpoint]] = defaultdict(list)
    for e in found:
        groups[e.host].append(e)
    hosts = []
    for host, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        routes: dict[tuple[str, str], int] = Counter((e.method, e.path_template) for e in items)
        hosts.append({"host": host, "calls": len(items),
                      "routes": [{"method": m, "path": p, "calls": n} for (m, p), n in sorted(routes.items(),
                                                                                         key=lambda kv: (kv[0][1], kv[0][0]))],
                      "libraries": sorted({e.library for e in items})})
    creds = [e for e in found if e.credentials]
    return {
        "root": str(base), "files_scanned": n_files, "parse_errors": errors,
        "counts": {"calls": len(found), "hosts": len(groups), "by_library": dict(Counter(e.library for e in found)),
                   "by_method": dict(Counter(e.method for e in found)), "by_url_kind": dict(Counter(e.url_kind for e in found)),
                   "credentials": len(creds)},
        "hosts": hosts, "endpoints": [e.to_dict() for e in found],
        "credentials": [{"path": e.path, "line": e.line, "url": e.url, "kinds": e.credentials} for e in creds],
        "ok": not creds,
    }


CSV_FIELDS = ("host", "method", "path_template", "url", "url_kind", "library", "call", "via", "path", "line", "credentials")


def render_csv(inv: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    for e in inv["endpoints"]:
        w.writerow({k: (";".join(e[k]) if k == "credentials" else e[k]) for k in CSV_FIELDS})
    return buf.getvalue()


def render_md(inv: dict[str, Any]) -> str:
    from ariadne.features._unsafe_calls_common import md_cell

    c = inv["counts"]
    out = ["# HTTP endpoints", "", f"- Call sites: {c['calls']} across {c['hosts']} host(s) in {inv['files_scanned']} files",
           f"- Libraries: {', '.join(f'{k} {v}' for k, v in c['by_library'].items()) or '-'}",
           f"- Hard-coded credentials: **{c['credentials']}**", ""]
    by_host: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in inv["endpoints"]:
        by_host[e["host"]].append(e)
    for h in inv["hosts"]:
        out += [f"## `{md_cell(h['host'])}` ({h['calls']} call(s))", "", "| Method | Path | URL | Library | Location |",
                "|---|---|---|---|---|"]
        out += [f"| {e['method']} | `{md_cell(e['path_template'])}` | `{md_cell(e['url'])}` | {e['library']}"
                f"{' (session)' if e['via'] == 'session' else ''} | `{md_cell(e['path'])}:{e['line']}` |"
                for e in by_host[h["host"]]]
        out.append("")
    if inv["credentials"]:
        out += ["## Credentials in URLs (redacted)", ""]
        out += [f"- `{md_cell(c['path'])}:{c['line']}` {', '.join(c['kinds'])}: `{md_cell(c['url'])}`" for c in inv["credentials"]]
        out.append("")
    return "\n".join(out) + "\n"


def cmd_endpoints(args: argparse.Namespace) -> int:
    from ariadne.features._unsafe_calls_common import emit_output, resolve_roots, scan_options

    opts = scan_options(args, "endpoints", DEFAULTS)
    base, roots = resolve_roots(args)
    inv = build_inventory(base, roots, opts, args.host)
    if args.format == "md":
        rendered = render_md(inv)
    elif args.format == "csv":
        rendered = render_csv(inv)
    else:
        rendered = json.dumps(inv, indent=2) + "\n"
    emit_output(args, rendered, {"calls": inv["counts"]["calls"], "hosts": inv["counts"]["hosts"],
                                 "credentials": inv["counts"]["credentials"]})
    return 0 if inv["ok"] else 1


def register(sub: Any) -> None:
    from ariadne.features._unsafe_calls_common import add_scan_args

    p = sub.add_parser("endpoints", help="inventory of outgoing HTTP calls (method, URL pattern, host, path) grouped "
                                         "by host; flags credentials in URLs (exit 1)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--host", action="append", metavar="GLOB", help="only list endpoints whose host matches (repeatable)")
    p.set_defaults(func=cmd_endpoints)
