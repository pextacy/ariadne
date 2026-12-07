"""AST core of ``async-audit``: blocking calls made directly inside ``async def`` bodies.

``scan_source(source, rel_path, rules)`` parses one Python file and returns ``Finding`` records.
Only code that runs on the event loop is inspected: the body of every ``async def`` (nested
``async def`` bodies are their own scope), skipping nested sync ``def`` and ``lambda`` bodies,
which run wherever they are called (often in an executor). Names are resolved through the
file's imports, so ``import requests as r; r.get()`` and ``from time import sleep; sleep(1)``
are both found, while a local ``get()`` is not.

Three kinds of findings:

* ``blocking-call``: a call matching a catalog pattern (``time.sleep``, ``requests.*``...);
* ``sync-client``: construction of a synchronous client (``requests.Session()``, ``httpx.Client()``);
* ``sync-client-call``: a method call on a variable bound to such a client in the same async body.
"""
from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

from ariadne.features._shared import import_aliases

SEVERITIES = ("low", "medium", "high")
SUPPRESS_RE = re.compile(r"#\s*(?:noqa:\s*async-audit|async-audit:\s*ignore)\b")
# spec entries that name exception / response types are referenced, not called to do I/O
_NON_IO_NAME_RE = re.compile(r"(Error|Exception|Warning|Timeout|Redirects|Response)$")


@dataclass(frozen=True)
class Rule:
    """One catalog entry: a dotted pattern (``pkg.*`` matches the whole package) and its advice."""
    pattern: str
    category: str
    severity: str
    suggestion: str
    client: bool = False      # constructs a synchronous client whose methods block too
    source: str = "catalog"   # "catalog" | "spec" | "config"

    def matches(self, dotted: str) -> bool:
        return pattern_matches(self.pattern, dotted)


def pattern_matches(pattern: str, dotted: str) -> bool:
    """``pkg.*`` matches everything under ``pkg``; any other pattern matches exactly."""
    return dotted.startswith(pattern[:-1]) if pattern.endswith(".*") else dotted == pattern


@dataclass
class Finding:
    path: str
    line: int
    col: int
    function: str
    call: str
    kind: str          # "blocking-call" | "sync-client" | "sync-client-call"
    category: str
    severity: str
    source: str
    suggestion: str
    text: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not d["extra"]:
            d.pop("extra")
        return d


def dotted_name(node: ast.AST) -> str | None:
    """``a.b.c`` for a Name/Attribute chain, else None (calls, subscripts...)."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def resolve(dotted: str, aliases: dict[str, str]) -> str:
    """Rewrite the root of ``dotted`` through the import aliases (unimported roots stay as-is)."""
    root, _, rest = dotted.partition(".")
    full = aliases.get(root)
    if full is None:
        return dotted
    return f"{full}.{rest}" if rest else full


def match_rule(dotted: str, root_imported: bool, rules: list[Rule]) -> Rule | None:
    """First rule matching ``dotted``. Dotted patterns need an imported root; bare ones (``open``)
    match only an unimported (builtin) name."""
    for rule in rules:
        dotted_pattern = "." in rule.pattern
        if dotted_pattern != root_imported:
            continue
        if rule.matches(dotted):
            return rule
    return None


def is_io_call_name(dotted: str) -> bool:
    """False for exception/response classes (``requests.HTTPError(...)`` does no I/O)."""
    return not _NON_IO_NAME_RE.search(dotted.rsplit(".", 1)[-1])


def _is_type_name(dotted: str) -> bool:
    """A class reached through a ``pkg.*`` pattern (``subprocess.CompletedProcess``, ``requests.HTTPError``):
    constructing it does no I/O; blocking classes are listed by exact pattern instead."""
    last = dotted.rsplit(".", 1)[-1]
    return not is_io_call_name(dotted) or last[:1].isupper()


class _AsyncBodyScanner:
    """Walks one ``async def`` body; collects findings and nested async defs for later scans."""

    def __init__(self, func: ast.AsyncFunctionDef, qualname: str, aliases: dict[str, str],
                 rules: list[Rule], path: str, lines: list[str]):
        self.func, self.qualname, self.aliases = func, qualname, aliases
        self.rules, self.path, self.lines = rules, path, lines
        self.clients: dict[str, str] = {}   # variable dotted name -> constructor called
        self.findings: list[Finding] = []
        self.nested: list[tuple[ast.AsyncFunctionDef, str]] = []

    def run(self) -> None:
        for stmt in self.func.body:
            self._visit(stmt)

    def _visit(self, node: ast.AST) -> None:
        if isinstance(node, ast.AsyncFunctionDef):
            self.nested.append((node, f"{self.qualname}.<locals>.{node.name}"))
            return
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            return  # sync bodies do not run on the event loop when the coroutine runs
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                self._visit(stmt)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            self._bind_with(node)
        for child in ast.iter_child_nodes(node):
            self._visit(child)
        if isinstance(node, ast.Call):
            self._check_call(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            self._bind_assign(node)

    def _client_ctor(self, value: ast.AST | None) -> str | None:
        if not isinstance(value, ast.Call):
            return None
        raw = dotted_name(value.func)
        if raw is None:
            return None
        full = resolve(raw, self.aliases)
        rule = match_rule(full, raw.split(".")[0] in self.aliases, self.rules)
        return full if rule is not None and rule.client else None

    def _bind_assign(self, node: ast.Assign | ast.AnnAssign) -> None:
        ctor = self._client_ctor(node.value)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for t in targets:
            name = dotted_name(t)
            if name is None:
                continue
            if ctor:
                self.clients[name] = ctor
            else:
                self.clients.pop(name, None)

    def _bind_with(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            ctor = self._client_ctor(item.context_expr)
            name = dotted_name(item.optional_vars) if item.optional_vars is not None else None
            if ctor and name:
                self.clients[name] = ctor

    def _check_call(self, call: ast.Call) -> None:
        raw = dotted_name(call.func)
        if raw is None:
            return
        receiver, _, method = raw.rpartition(".")
        if receiver in self.clients:
            ctor = self.clients[receiver]
            rule = self._rule_for(ctor)
            self._add(call, raw, "sync-client-call", rule.category if rule else "http",
                      "high", rule.source if rule else "catalog",
                      f"`{receiver}` is a blocking {ctor} created in this coroutine; switch it to "
                      f"{rule.suggestion if rule else 'an async client'} and `await {receiver}.{method}(...)`",
                      {"client": ctor})
            return
        full = resolve(raw, self.aliases)
        rule = match_rule(full, raw.split(".")[0] in self.aliases, self.rules)
        if rule is None or (rule.pattern.endswith(".*") and _is_type_name(full)):
            return
        kind = "sync-client" if rule.client else "blocking-call"
        self._add(call, full, kind, rule.category, rule.severity, rule.source, rule.suggestion)

    def _rule_for(self, dotted: str) -> Rule | None:
        return match_rule(dotted, "." in dotted, self.rules)

    def _add(self, node: ast.Call, call: str, kind: str, category: str, severity: str,
             source: str, suggestion: str, extra: dict[str, Any] | None = None) -> None:
        text = self.lines[node.lineno - 1] if 0 < node.lineno <= len(self.lines) else ""
        if SUPPRESS_RE.search(text):
            return
        self.findings.append(Finding(
            path=self.path, line=node.lineno, col=node.col_offset, function=self.qualname,
            call=call, kind=kind, category=category, severity=severity, source=source,
            suggestion=suggestion, text=text.strip(), extra=dict(extra or {}),
        ))


def _async_defs(tree: ast.Module) -> Iterator[tuple[ast.AsyncFunctionDef, str]]:
    """Every outermost ``async def`` with its qualified name (classes and sync defs recurse)."""
    def walk(node: ast.AST, prefix: str) -> Iterator[tuple[ast.AsyncFunctionDef, str]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.AsyncFunctionDef):
                yield child, f"{prefix}{child.name}"
            elif isinstance(child, ast.ClassDef):
                yield from walk(child, f"{prefix}{child.name}.")
            elif isinstance(child, ast.FunctionDef):
                yield from walk(child, f"{prefix}{child.name}.<locals>.")
            else:
                yield from walk(child, prefix)
    yield from walk(tree, "")


def scan_source(source: str, path: str, rules: list[Rule]) -> tuple[list[Finding], int]:
    """(findings, number of async defs) for one file. Raises SyntaxError on unparsable code."""
    tree = ast.parse(source, filename=path)
    aliases = import_aliases(tree)
    # ast numbers lines at \n, \r\n and \r only; str.splitlines() also breaks at \f, U+2028...
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    findings: list[Finding] = []
    queue = list(_async_defs(tree))
    n_async = 0
    while queue:
        func, qualname = queue.pop(0)
        n_async += 1
        scanner = _AsyncBodyScanner(func, qualname, aliases, rules, path, lines)
        scanner.run()
        findings.extend(scanner.findings)
        queue.extend(scanner.nested)
    findings.sort(key=lambda f: (f.line, f.col))
    return findings, n_async
