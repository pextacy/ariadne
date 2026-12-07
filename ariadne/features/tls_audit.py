"""TLS / HTTP transport audit (``ariadne tls-audit``): disabled certificate checks, plain-HTTP URLs
and requests -> httpx differences in how ``verify``/``cert`` are passed.

Usage::

    python -m ariadne tls-audit --repo path/to/repo                       # JSON report on stdout
    python -m ariadne tls-audit --repo R --format md --fail-on medium
    python -m ariadne tls-audit pkg/ --exclude 'tests/*' --no-hints

Findings (rule, default severity):

* ``verify-disabled``      ``verify=False`` to requests/httpx (module function, ``Session``/``Client``
                           or a tracked session's method), ``ssl=False`` to aiohttp,
                           ``session.verify = False``                                       high
* ``verify-variable``      ``verify=<expression>``: whether TLS is checked depends on runtime data low
* ``cert-none``            ``ssl.CERT_NONE`` anywhere (``ctx.verify_mode = CERT_NONE``,
                           ``cert_reqs="CERT_NONE"``)                                       high
* ``check-hostname-off``   ``ctx.check_hostname = False`` or ``check_hostname=False``         high
* ``unverified-context``   ``ssl._create_unverified_context`` (called or installed as the
                           default HTTPS context)                                           high
* ``plain-http-url``       ``http://`` URL literals; localhost, loopback, private ``.local``/
                           ``.test``/``example.*`` hosts and XML namespace hosts are ignored,
                           docstrings too (low in test files)                               medium
* ``warnings-silenced``    ``urllib3.disable_warnings``, ``requests.packages.urllib3...`` or a
                           ``warnings`` filter for ``InsecureRequestWarning``                 medium

Migration hints (``hints``; not findings, never affect the exit code): httpx does not accept
``verify``/``cert`` on per-request methods (``client.get(url, verify=...)`` is a TypeError: set them
on ``httpx.Client``); ``session.verify = ...`` / ``session.cert = ...`` must become constructor
arguments; string CA-bundle paths and ``cert=`` are deprecated in httpx >= 0.28 in favour of an
``ssl.SSLContext``; ``REQUESTS_CA_BUNDLE``/``CURL_CA_BUNDLE`` are not read by httpx (it uses
``SSL_CERT_FILE``/``SSL_CERT_DIR``).

A line with ``# tls-audit: ignore`` or ``# nosec`` is suppressed. Exit 1 when a finding at or above
``--fail-on`` (default high) exists, 0 otherwise, 2 on bad input. Formats: json (default), md.
URLs and code are passed through ``guard.policy.redact``. Read-only; ``--out`` is the sole write.
Config (``features.tls-audit``): fail_on, min_severity, safe_hosts, hints, include, exclude, exclude_dirs.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

FEATURE = {
    "name": "tls-audit",
    "summary": "TLS/HTTP transport audit: verify=False, CERT_NONE, check_hostname=False, unverified contexts, "
               "plain http:// URLs, silenced warnings, plus requests->httpx verify/cert migration hints",
    "commands": ["tls-audit"],
}

DEFAULTS: dict[str, Any] = {
    "fail_on": "high",
    "min_severity": "info",
    "hints": True,
    "safe_hosts": [],          # extra hosts (fnmatch) whose http:// URLs are fine
    "include": [], "exclude": [], "exclude_dirs": [],
}
FORMATS = ("json", "md")
ALLOW_MARKERS = ("tls-audit: ignore", "# nosec")
RULES = ("verify-disabled", "verify-variable", "cert-none", "check-hostname-off", "unverified-context",
         "plain-http-url", "warnings-silenced")
_SAFE_HOSTS = ("localhost", "*.localhost", "127.*", "0.0.0.0", "::1", "[::1]", "example.com", "example.org",
               "example.net", "*.example.com", "*.example.org", "*.example.net", "*.example", "*.test", "*.local",
               "*.invalid", "www.w3.org", "w3.org", "schemas.xmlsoap.org", "schemas.microsoft.com",
               "purl.org", "xmlns.com", "ns.adobe.com", "json-schema.org", "www.apache.org", "apache.org",
               "testserver")
_HTTP_RE = re.compile(r"\bhttp://[^\s'\"<>`)]+", re.I)
_NS_NAME = re.compile(r"(^|[._])(ns|nsmap|xmlns|namespaces?|_?xml_namespaces?)$", re.I)
_XMLNS_BEFORE = re.compile(r"xmlns(:[\w.-]+)?\s*=\s*[\"']?$|targetNamespace\s*=\s*[\"']?$")
_VERBS = ("get", "post", "put", "patch", "delete", "head", "options", "request", "stream", "send")


@dataclass
class Item:
    path: str
    line: int
    col: int
    rule: str
    severity: str
    library: str
    code: str
    message: str
    in_test: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_safe_host(host: str, extra: list[str]) -> bool:
    import fnmatch

    host = host.lower().strip("[]")
    if host.startswith("{") or not host:
        return True  # templated host: nothing to judge
    if host.startswith("10.") or host.startswith("192.168.") or re.match(r"172\.(1[6-9]|2\d|3[01])\.", host):
        return True
    return any(fnmatch.fnmatchcase(host, p) for p in (*_SAFE_HOSTS, *extra))


class _Visitor(ast.NodeVisitor):
    def __init__(self, source: str, rel: str, in_test: bool, opts: dict[str, Any]) -> None:
        self.source, self.rel, self.in_test, self.opts = source, rel, in_test, opts
        self.findings: list[Item] = []
        self.hints: list[Item] = []
        self.aliases: dict[str, str] = {}
        self.instances: dict[str, tuple[str, ast.Call]] = {}
        self.docstrings: set[int] = set()
        self.namespace_ids: set[int] = set()
        self.namespace_urls = 0

    def run(self, tree: ast.AST) -> None:
        from ariadne.features._unsafe_calls_common import collect_aliases, docstring_nodes, http_instances

        self.aliases = collect_aliases(tree)
        self.instances = http_instances(tree, self.aliases)
        self.docstrings = docstring_nodes(tree)
        self.visit(tree)

    def _item(self, node: ast.AST, rule: str, sev: str, lib: str, msg: str) -> Item:
        from ariadne.features._unsafe_calls_common import clean, src

        return Item(self.rel, getattr(node, "lineno", 0), getattr(node, "col_offset", 0) + 1, rule, sev, lib,
                    clean(src(self.source, node)), msg, self.in_test)

    def add(self, node: ast.AST, rule: str, sev: str, lib: str, msg: str) -> None:
        self.findings.append(self._item(node, rule, sev, lib, msg))

    def hint(self, node: ast.AST, rule: str, lib: str, msg: str) -> None:
        self.hints.append(self._item(node, rule, "info", lib, msg))

    def name(self, node: ast.AST) -> str | None:
        from ariadne.features._unsafe_calls_common import dotted

        return dotted(node, self.aliases)

    # -- library of a call: (library, kind) where kind is "func" | "ctor" | "method"
    def call_library(self, call: ast.Call) -> tuple[str | None, str]:
        from ariadne.features._unsafe_calls_common import HTTP_CTORS, target_text

        name = self.name(call.func)
        if name in HTTP_CTORS:
            return HTTP_CTORS[name], "ctor"
        if name and name.split(".")[0] in ("requests", "httpx", "aiohttp", "urllib3"):
            return name.split(".")[0], "func"
        if isinstance(call.func, ast.Attribute) and call.func.attr in _VERBS:
            recv = target_text(call.func.value)
            if recv in self.instances:
                return self.instances[recv][0], "method"
        return None, ""

    # -- visitors
    def visit_Call(self, node: ast.Call) -> None:
        from ariadne.features._unsafe_calls_common import const, kwarg

        lib, kind = self.call_library(node)
        name = self.name(node.func) or ""
        verify = kwarg(node, "verify")
        if lib in ("requests", "httpx") and verify is not None:
            value = const(verify)
            if value is False:
                self.add(node, "verify-disabled", "high", lib, f"{lib} call with verify=False: any certificate is "
                         "accepted; pass a CA bundle / SSLContext instead")
            elif value is ... and not isinstance(verify, ast.Constant):
                self.add(node, "verify-variable", "low", lib, "verify is set from an expression; make sure it can "
                         "never be False in production")
            if self.opts["hints"]:
                self._verify_hints(node, lib, kind, verify)
        elif lib is None and const(verify) is False and isinstance(node.func, ast.Attribute):
            self.add(node, "verify-disabled", "medium", "unknown", "verify=False on an unresolved client")
        if lib in ("requests", "httpx") and kwarg(node, "cert") is not None and self.opts["hints"]:
            self._cert_hint(node, lib, kind)
        if lib == "aiohttp" and (const(kwarg(node, "ssl")) is False or const(kwarg(node, "verify_ssl")) is False):
            self.add(node, "verify-disabled", "high", "aiohttp", "aiohttp ssl=False disables certificate checks")
        if const(kwarg(node, "check_hostname")) is False:
            self.add(node, "check-hostname-off", "high", name.split(".")[0] or "ssl",
                     "check_hostname=False accepts certificates issued for other hosts")
        if const(kwarg(node, "cert_reqs")) in ("CERT_NONE", "NONE"):
            self.add(node, "cert-none", "high", name.split(".")[0] or "urllib3", "cert_reqs=CERT_NONE disables "
                     "certificate verification")
        if name.endswith("_create_unverified_context"):
            self.add(node, "unverified-context", "high", "ssl", "unverified SSL context: no certificate or "
                     "hostname checks; use ssl.create_default_context()")
        if name.endswith("disable_warnings") and ("urllib3" in name or name.startswith("requests")):
            self.add(node, "warnings-silenced", "medium", "urllib3", "InsecureRequestWarning silenced: unverified "
                     "requests go unnoticed")
        if name in ("warnings.filterwarnings", "warnings.simplefilter"):
            text = ast.get_source_segment(self.source, node) or ""
            if "InsecureRequestWarning" in text and "ignore" in text:
                self.add(node, "warnings-silenced", "medium", "warnings", "InsecureRequestWarning ignored")
        self.generic_visit(node)

    def _verify_hints(self, node: ast.Call, lib: str, kind: str, verify: ast.AST) -> None:
        if lib == "httpx" and kind == "method":
            self.hint(node, "httpx-verify-per-request", lib, "httpx Client methods take no verify=; this call "
                      "raises TypeError. Set verify on httpx.Client(...) (one client per trust setting)")
        elif lib == "requests" and kind == "method":
            self.hint(node, "verify-per-request", lib, "per-request verify= works in requests but not in httpx; "
                      "when migrating move it to httpx.Client(verify=...)")
        if isinstance(verify, ast.Constant) and isinstance(verify.value, str) or isinstance(verify, ast.JoinedStr):
            self.hint(node, "verify-path", lib, "a CA-bundle path for verify= is deprecated in httpx >= 0.28; "
                      "use verify=ssl.create_default_context(cafile=...)")

    def _cert_hint(self, node: ast.Call, lib: str, kind: str) -> None:
        if lib == "httpx" and kind == "method":
            self.hint(node, "httpx-cert-per-request", lib, "httpx Client methods take no cert=; set it on the Client")
        else:
            self.hint(node, "cert-arg", lib, "client certificates: requests takes cert=path or (cert, key); httpx "
                      ">= 0.28 deprecates cert= in favour of ctx.load_cert_chain(...) passed as verify=ctx")

    def _mark_namespaces(self, value: ast.AST) -> None:
        self.namespace_ids.update(id(n) for n in ast.walk(value) if isinstance(n, ast.Constant))

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg and _NS_NAME.search(node.arg):
            self._mark_namespaces(node.value)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        from ariadne.features._unsafe_calls_common import const, target_text

        if any(_NS_NAME.search(target_text(t) or "") for t in node.targets):
            self._mark_namespaces(node.value)
        for t in node.targets:
            if not isinstance(t, ast.Attribute):
                continue
            recv = target_text(t.value) or ""
            lib = self.instances.get(recv, ("",))[0] or "unknown"
            if t.attr == "verify" and const(node.value) is False:
                self.add(node, "verify-disabled", "high" if lib != "unknown" else "medium", lib,
                         "session-wide verify = False disables certificate checks")
            if t.attr in ("verify", "cert") and lib == "requests" and self.opts["hints"]:
                self.hint(node, f"session-{t.attr}-attribute", lib, f"requests Session.{t.attr} attribute has no "
                          f"httpx equivalent; pass {t.attr}=... to httpx.Client(...)")
            if t.attr == "check_hostname" and const(node.value) is False:
                self.add(node, "check-hostname-off", "high", "ssl", "check_hostname = False accepts certificates "
                         "issued for other hosts")
            if t.attr == "_create_default_https_context":
                self.add(node, "unverified-context", "high", "ssl", "process-wide default HTTPS context replaced "
                         "(usually with an unverified one)")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "CERT_NONE":
            self.add(node, "cert-none", "high", "ssl", "ssl.CERT_NONE disables certificate verification")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if self.aliases.get(node.id, "").endswith(".CERT_NONE"):
            self.add(node, "cert-none", "high", "ssl", "CERT_NONE disables certificate verification")

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and id(node) not in self.docstrings and "http://" in node.value.lower():
            self._http_urls(node, node.value)
        elif isinstance(node.value, str) and node.value in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE") \
                and self.opts["hints"]:
            self.hint(node, "ca-bundle-env", "requests", f"{node.value} is read by requests only; httpx uses "
                      "SSL_CERT_FILE / SSL_CERT_DIR (with trust_env=True)")

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        head = node.values[0] if node.values else None
        if isinstance(head, ast.Constant) and isinstance(head.value, str) and head.value.lower().startswith("http://"):
            self._http_urls(node, head.value)
        else:
            self.generic_visit(node)

    def _http_urls(self, node: ast.AST, text: str) -> None:
        from ariadne.features._unsafe_calls_common import clean

        for m in _HTTP_RE.finditer(text):
            url = m.group(0)
            before = text[max(0, m.start() - 24):m.start()]
            if id(node) in self.namespace_ids or before.endswith("{") or _XMLNS_BEFORE.search(before):
                self.namespace_urls += 1  # an XML namespace name, never fetched
                continue
            try:
                host = urlsplit(url).hostname or ""
            except ValueError:
                host = ""
            if not host or is_safe_host(host, self.opts["safe_hosts"]):
                continue
            item = self._item(node, "plain-http-url", "low" if self.in_test else "medium", "-",
                              f"plain-HTTP URL to {host}: traffic is unencrypted; use https://")
            item.code = clean(url)
            self.findings.append(item)


def scan_source(source: str, rel: str, opts: dict[str, Any], *,
                in_test: bool = False) -> tuple[list[Item], list[Item], int, int]:
    """(findings, hints, suppressed count, XML-namespace URLs skipped) for one file."""
    tree = ast.parse(source, filename=rel)
    v = _Visitor(source, rel, in_test, opts)
    v.run(tree)
    lines = source.splitlines()

    def allowed(i: Item) -> bool:
        text = lines[i.line - 1] if 0 < i.line <= len(lines) else ""
        return any(m in text for m in ALLOW_MARKERS)

    seen: set[tuple[Any, ...]] = set()
    kept: list[Item] = []
    hidden = 0
    for f in v.findings:
        key = (f.line, f.col, f.rule, f.code)
        if key in seen:
            continue
        seen.add(key)
        if allowed(f):
            hidden += 1
        else:
            kept.append(f)
    return kept, [h for h in v.hints if not allowed(h)], hidden, v.namespace_urls


def scan_paths(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._unsafe_calls_common import SEVERITIES, at_least, is_test_path, iter_files, read_source, skip_dirs

    findings: list[Item] = []
    hints: list[Item] = []
    errors: list[dict[str, str]] = []
    n_files = suppressed = namespaces = 0
    for path, rel in iter_files(base, roots, include=opts["include"], exclude=opts["exclude"], skip_dirs=skip_dirs(opts)):
        n_files += 1
        try:
            f, h, hidden, ns = scan_source(read_source(path), rel, opts, in_test=is_test_path(rel))
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        suppressed += hidden
        namespaces += ns
        findings += [x for x in f if at_least(x.severity, opts["min_severity"])]
        hints += h
    order = {s: i for i, s in enumerate(SEVERITIES)}
    findings.sort(key=lambda f: (order[f.severity], f.path, f.line, f.col))
    hints.sort(key=lambda h: (h.path, h.line, h.col))
    failing = sum(at_least(f.severity, opts["fail_on"]) for f in findings)
    hosts = Counter(re.sub(r"^http://([^/:?#]+).*$", r"\1", f.code, flags=re.I)
                    for f in findings if f.rule == "plain-http-url")
    return {
        "root": str(base), "files_scanned": n_files, "parse_errors": errors, "suppressed": suppressed,
        "xml_namespace_urls_skipped": namespaces, "fail_on": opts["fail_on"],
        "counts": {"total": len(findings), "by_severity": {s: sum(f.severity == s for f in findings) for s in SEVERITIES},
                   "by_rule": dict(Counter(f.rule for f in findings).most_common()),
                   "by_library": dict(Counter(f.library for f in findings).most_common()),
                   "plain_http_hosts": dict(hosts.most_common()), "hints": len(hints),
                   "hints_by_kind": dict(Counter(h.rule for h in hints).most_common())},
        "failing": failing, "ok": failing == 0,
        "findings": [f.to_dict() for f in findings], "hints": [h.to_dict() for h in hints],
    }


def render_md(report: dict[str, Any]) -> str:
    from ariadne.features._unsafe_calls_common import md_cell

    c = report["counts"]
    out = ["# TLS / transport audit", "", f"- Files scanned: {report['files_scanned']}",
           f"- Findings: {c['total']} ({', '.join(f'{k} {v}' for k, v in c['by_severity'].items())}); "
           f"suppressed {report['suppressed']}",
           f"- Gate (fail on `{report['fail_on']}`): **{'PASS' if report['ok'] else 'FAIL'}**",
           f"- Migration hints: {c['hints']}", ""]
    if report["findings"]:
        out += ["## Findings", "", "| Severity | Location | Rule | Library | Code | Why |", "|---|---|---|---|---|---|"]
        out += [f"| {f['severity']} | `{md_cell(f['path'])}:{f['line']}` | `{f['rule']}` | {f['library']} | "
                f"`{md_cell(f['code'])}` | {md_cell(f['message'])} |" for f in report["findings"]]
        out.append("")
    if c["plain_http_hosts"]:
        out += ["## Plain-HTTP hosts", "", "| Host | URLs |", "|---|--:|"]
        out += [f"| `{md_cell(h)}` | {n} |" for h, n in c["plain_http_hosts"].items()]
        out.append("")
    if report["hints"]:
        out += ["## requests -> httpx migration hints", "", "| Location | Kind | Code | Hint |", "|---|---|---|---|"]
        out += [f"| `{md_cell(h['path'])}:{h['line']}` | `{h['rule']}` | `{md_cell(h['code'])}` | {md_cell(h['message'])} |"
                for h in report["hints"]]
        out.append("")
    return "\n".join(out) + "\n"


def cmd_tls_audit(args: argparse.Namespace) -> int:
    from ariadne.features._unsafe_calls_common import check_severity, config_list, emit_output, resolve_roots, scan_options

    opts = scan_options(args, "tls-audit", DEFAULTS)
    for key in ("fail_on", "min_severity"):
        if getattr(args, key, None) is not None:
            opts[key] = getattr(args, key)
        opts[key] = check_severity(opts[key], key)
    if args.no_hints:
        opts["hints"] = False
    opts["safe_hosts"] = config_list(opts, "safe_hosts") + list(args.safe_host or [])
    base, roots = resolve_roots(args)
    report = scan_paths(base, roots, opts)
    rendered = render_md(report) if args.format == "md" else json.dumps(report, indent=2) + "\n"
    emit_output(args, rendered, {"total": report["counts"]["total"], "failing": report["failing"], "ok": report["ok"]})
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    from ariadne.features._unsafe_calls_common import SEVERITIES, add_scan_args

    p = sub.add_parser("tls-audit", help="audit TLS/HTTP transport security (verify=False, CERT_NONE, http:// URLs) "
                                         "with requests->httpx verify/cert hints; exit 1 on findings",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--fail-on", choices=SEVERITIES, default=None, help="lowest severity giving exit 1 (default high)")
    p.add_argument("--min-severity", choices=SEVERITIES, default=None, help="drop findings below this (default info)")
    p.add_argument("--safe-host", action="append", metavar="GLOB", help="extra host allowed over http:// (repeatable)")
    p.add_argument("--no-hints", action="store_true", help="omit requests->httpx migration hints")
    p.set_defaults(func=cmd_tls_audit)
