"""Shared plumbing for the AST code audits ``logging-audit``, ``sql-audit``, ``path-audit``,
``resource-audit`` and ``raise-audit``.

* :class:`Finding` (file:line:col, rule, severity, code excerpt, message, suggestion);
* :class:`AuditVisitor`, an ``ast.NodeVisitor`` base that tracks the enclosing scope
  (``Class.method``), ``except`` handler nesting and import aliases;
* the repo walk / per-file scan / report assembly (counts, gate, ``--fail-on``), text and
  markdown rendering, and the CLI runner with its shared arguments.

Repo walking, alias resolution, severity order, redaction and the guarded ``--out`` write come
from :mod:`ariadne.features._unsafe_calls_common`. Nothing here writes to the scanned repository.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from ariadne.features._unsafe_calls_common import (
    SEVERITIES, add_scan_args, at_least, check_severity, clean, collect_aliases, docstring_nodes, dotted,
    emit_output, is_test_path, iter_files, md_cell, read_source, resolve_roots, scan_options, skip_dirs, src,
)
from ariadne.features.complexity import split_lines

GATES: tuple[str, ...] = (*SEVERITIES, "none")
FORMATS: tuple[str, ...] = ("json", "text", "md")
COMMON_DEFAULTS: dict[str, Any] = {
    "fail_on": "none",          # exit 1 only when asked (--fail-on SEV)
    "min_severity": "info",
    "skip_tests": False,
    "disabled_rules": [],
    "max_findings": 2000,
    "include": [], "exclude": [], "exclude_dirs": [],
}
_HOME_RE = re.compile(r"(?i)(/(?:Users|home)/|[A-Z]:\\\\?Users\\\\?)([^/\\\s'\"]+)")


def mask_home(text: str) -> str:
    """``/Users/alice/x`` -> ``/Users/<user>/x`` (also ``/home/...`` and ``C:\\Users\\...``)."""
    return _HOME_RE.sub(lambda m: m.group(1) + "<user>", text)


def safe(text: Any) -> str:
    """Secret redaction plus home-directory masking for anything we print."""
    return mask_home(clean(text))


@dataclass
class Finding:
    path: str
    line: int
    col: int
    rule: str
    severity: str
    code: str
    message: str
    suggestion: str = ""
    scope: str = "<module>"
    in_test: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def downgrade(severity: str, steps: int = 1) -> str:
    """One (or ``steps``) severity levels lower, floored at info."""
    return SEVERITIES[min(len(SEVERITIES) - 1, SEVERITIES.index(severity) + steps)]


class AuditVisitor(ast.NodeVisitor):
    """Base visitor: scope stack, except-handler depth, alias-aware names, finding helper."""

    def __init__(self, source: str, rel: str, in_test: bool, opts: dict[str, Any]) -> None:
        self.source, self.rel, self.in_test, self.opts = source, rel, in_test, opts
        self.findings: list[Finding] = []
        self.stats: Counter[str] = Counter()
        self.stack: list[str] = []
        self.func_depth = 0
        self.handlers: list[ast.ExceptHandler] = []   # except handlers enclosing the current node (same function)
        self.aliases: dict[str, str] = {}
        self.docstrings: set[int] = set()
        self.tree: ast.AST | None = None

    def run(self, tree: ast.AST) -> None:
        self.tree = tree
        self.aliases = collect_aliases(tree)
        self.docstrings = docstring_nodes(tree)
        self.visit(tree)

    @property
    def scope(self) -> str:
        return ".".join(self.stack) or "<module>"

    def name(self, node: ast.AST, *, unresolved: bool = False) -> str | None:
        return dotted(node, self.aliases, unresolved=unresolved)

    def call_name(self, call: ast.Call) -> str:
        """Dotted callee resolved through imports; bare builtins pass through (``open``, ``print``)."""
        return self.name(call.func, unresolved=True) or ""

    def code(self, node: ast.AST, limit: int = 160) -> str:
        return safe(src(self.source, node, limit))

    def add(self, node: ast.AST, rule: str, severity: str, message: str, suggestion: str = "") -> Finding:
        f = Finding(self.rel, getattr(node, "lineno", 0), getattr(node, "col_offset", 0) + 1, rule, severity,
                    self.code(node), safe(message), safe(suggestion), self.scope, self.in_test)
        self.findings.append(f)
        return f

    # scope tracking -----------------------------------------------------------------
    def _enter(self, node: ast.AST, name: str, is_func: bool) -> None:
        saved = self.handlers
        self.stack.append(name)
        if is_func:
            self.func_depth += 1
            self.handlers = []  # an except around a def does not make its body "in except"
        try:
            self.generic_visit(node)
        finally:
            self.stack.pop()
            if is_func:
                self.func_depth -= 1
                self.handlers = saved

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._enter(node, node.name, True)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._enter(node, node.name, True)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._enter(node, "<lambda>", True)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._enter(node, node.name, False)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.handlers.append(node)
        try:
            self.generic_visit(node)
        finally:
            self.handlers.pop()


def in_main_guard(tree: ast.AST) -> set[int]:
    """ids of every node inside ``if __name__ == "__main__":`` blocks."""
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            t = node.test
            names = [t.left, *t.comparators]
            if any(isinstance(n, ast.Name) and n.id == "__name__" for n in names) and \
                    any(isinstance(n, ast.Constant) and n.value == "__main__" for n in names):
                for stmt in node.body:
                    out.update(id(n) for n in ast.walk(stmt))
    return out


def str_value(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def literal_text(node: ast.AST | None) -> str:
    """The constant text of a str / f-string / concat / %-format / .format expression (holes dropped)."""
    if node is None:
        return ""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else ""
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return literal_text(node.left) + " " + (literal_text(node.right) if isinstance(node.op, ast.Add) else "")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        return literal_text(node.func.value)
    return ""


def string_build(node: ast.AST | None) -> str | None:
    """How a string is built dynamically: ``fstring`` | ``percent`` | ``format`` | ``concat`` | None.

    Only expressions that combine literal text with runtime values count; plain literals and
    f-strings without placeholders return None.
    """
    if isinstance(node, ast.JoinedStr):
        return "fstring" if any(isinstance(v, ast.FormattedValue) for v in node.values) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and literal_text(node.left):
        return "percent"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format" \
            and literal_text(node.func.value) and (node.args or node.keywords):
        return "format"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = flatten_add(node)
        has_lit = any(str_value(p) is not None or isinstance(p, ast.JoinedStr) for p in parts)
        has_dyn = any(not (isinstance(p, ast.Constant)) for p in parts)
        if has_lit and has_dyn:
            return "concat"
    return None


def flatten_add(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return flatten_add(node.left) + flatten_add(node.right)
    return [node]


def holes(node: ast.AST) -> list[ast.AST]:
    """The runtime values interpolated into a dynamically built string."""
    kind = string_build(node)
    if kind == "fstring":
        return [v.value for v in node.values if isinstance(v, ast.FormattedValue)]  # type: ignore[attr-defined]
    if kind == "percent":
        right = node.right  # type: ignore[attr-defined]
        return list(right.elts) if isinstance(right, ast.Tuple) else [right]
    if kind == "format":
        return [*node.args, *(k.value for k in node.keywords)]  # type: ignore[attr-defined]
    if kind == "concat":
        out: list[ast.AST] = []
        for p in flatten_add(node):
            if isinstance(p, ast.JoinedStr):
                out += [v.value for v in p.values if isinstance(v, ast.FormattedValue)]
            elif not isinstance(p, ast.Constant):
                out.append(p)
        return out
    return []


ScanFile = Callable[[str, str, bool, dict[str, Any]], tuple[list[Finding], dict[str, Any]]]


def allowed_lines(source: str, markers: Iterable[str]) -> set[int]:
    markers = tuple(markers)
    return {i for i, line in enumerate(split_lines(source), 1) if any(m in line for m in markers)}


def scan_one(visitor_cls: type[AuditVisitor], source: str, rel: str, in_test: bool, opts: dict[str, Any],
             markers: Iterable[str]) -> tuple[list[Finding], int, AuditVisitor]:
    """(kept findings, suppressed count, visitor) for one source text."""
    tree = ast.parse(source, filename=rel)
    v = visitor_cls(source, rel, in_test, opts)
    v.run(tree)
    allow = allowed_lines(source, markers)
    disabled = set(opts.get("disabled_rules") or [])
    seen: set[tuple[Any, ...]] = set()
    kept: list[Finding] = []
    hidden = 0
    for f in v.findings:
        key = (f.line, f.col, f.rule)
        if key in seen or f.rule in disabled:
            continue
        seen.add(key)
        if f.line in allow:
            hidden += 1
        else:
            kept.append(f)
    kept.sort(key=lambda f: (f.line, f.col, f.rule))
    return kept, hidden, v


def scan_repo(base: Path, roots: list[Path], opts: dict[str, Any], visitor_cls: type[AuditVisitor],
              markers: Iterable[str], file_stats: Callable[[AuditVisitor], dict[str, Any] | None] | None = None
              ) -> dict[str, Any]:
    markers = tuple(markers)
    findings: list[Finding] = []
    errors: list[dict[str, str]] = []
    stats: Counter[str] = Counter()
    per_file: list[dict[str, Any]] = []
    n_files = suppressed = 0
    for path, rel in iter_files(base, roots, include=opts["include"], exclude=opts["exclude"],
                                skip_dirs=skip_dirs(opts)):
        in_test = is_test_path(rel)
        if in_test and opts.get("skip_tests"):
            continue
        n_files += 1
        try:
            kept, hidden, v = scan_one(visitor_cls, read_source(path), rel, in_test, opts, markers)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": safe(f"{type(e).__name__}: {e}")})
            continue
        suppressed += hidden
        stats.update(v.stats)
        if file_stats is not None:
            row = file_stats(v)
            if row:
                per_file.append({"path": rel, **row})
        findings += [f for f in kept if at_least(f.severity, opts["min_severity"])]
    return build_report(base, n_files, findings, errors, suppressed, stats, per_file, opts)


def build_report(base: Path, n_files: int, findings: list[Finding], errors: list[dict[str, str]], suppressed: int,
                 stats: Counter[str], per_file: list[dict[str, Any]], opts: dict[str, Any]) -> dict[str, Any]:
    order = {s: i for i, s in enumerate(SEVERITIES)}
    findings.sort(key=lambda f: (order[f.severity], f.path, f.line, f.col, f.rule))
    gate = opts["fail_on"]
    failing = 0 if gate == "none" else sum(at_least(f.severity, gate) for f in findings)
    by_file = Counter(f.path for f in findings)
    cap = int(opts.get("max_findings") or 0)
    shown = findings[:cap] if cap > 0 else findings
    return {
        "root": safe(str(base)), "files_scanned": n_files, "parse_errors": errors, "suppressed": suppressed,
        "fail_on": gate, "min_severity": opts["min_severity"],
        "counts": {
            "total": len(findings),
            "by_severity": {s: sum(f.severity == s for f in findings) for s in SEVERITIES},
            "by_rule": dict(sorted(Counter(f.rule for f in findings).items(), key=lambda kv: (-kv[1], kv[0]))),
            "files_with_findings": len(by_file),
            "top_files": dict(sorted(by_file.items(), key=lambda kv: (-kv[1], kv[0]))[:10]),
        },
        "stats": dict(sorted(stats.items())),
        "files": per_file,
        "failing": failing, "ok": failing == 0,
        "truncated": len(findings) - len(shown),
        "findings": [f.to_dict() for f in shown],
    }


def _gate_line(report: dict[str, Any]) -> str:
    if report["fail_on"] == "none":
        return "gate: off (use --fail-on SEV)"
    return f"gate fail-on {report['fail_on']}: {'PASS' if report['ok'] else 'FAIL'} ({report['failing']} failing)"


def render_text(report: dict[str, Any], command: str, extra: list[str] | None = None) -> str:
    c = report["counts"]
    sev = ", ".join(f"{k} {v}" for k, v in c["by_severity"].items())
    out = [f"{command}: {c['total']} finding(s) in {c['files_with_findings']} file(s) ({sev}); "
           f"{report['files_scanned']} file(s) scanned; suppressed {report['suppressed']}; {_gate_line(report)}"]
    if c["by_rule"]:
        out.append("rules: " + ", ".join(f"{k}={v}" for k, v in c["by_rule"].items()))
    out += extra or []
    for f in report["findings"]:
        out.append(f"{f['path']}:{f['line']}:{f['col']}: {f['severity']} [{f['rule']}] {f['message']}")
        if f["code"]:
            out.append(f"    code: {f['code']}")
        if f["suggestion"]:
            out.append(f"    fix:  {f['suggestion']}")
    if report["truncated"]:
        out.append(f"... {report['truncated']} more finding(s) not shown (max_findings)")
    for e in report["parse_errors"]:
        out.append(f"parse error: {e['path']}: {e['error']}")
    return "\n".join(out) + "\n"


def render_md(report: dict[str, Any], title: str, extra: list[str] | None = None) -> str:
    c = report["counts"]
    out = [f"# {title}", "", f"- Files scanned: {report['files_scanned']}",
           f"- Findings: {c['total']} in {c['files_with_findings']} file(s) "
           f"({', '.join(f'{k} {v}' for k, v in c['by_severity'].items())}); suppressed {report['suppressed']}",
           f"- Gate: {_gate_line(report).replace('PASS', '**PASS**').replace('FAIL', '**FAIL**')}", ""]
    if c["by_rule"]:
        out += ["## Rules", "", "| Rule | Findings |", "|---|--:|"]
        out += [f"| `{r}` | {n} |" for r, n in c["by_rule"].items()]
        out.append("")
    out += extra or []
    if report["findings"]:
        out += ["## Findings", "", "| Severity | Location | Rule | Code | Why | Suggestion |", "|---|---|---|---|---|---|"]
        out += [f"| {f['severity']} | `{md_cell(f['path'])}:{f['line']}` | `{f['rule']}` | `{md_cell(f['code'])}` | "
                f"{md_cell(f['message'])} | {md_cell(f['suggestion'])} |" for f in report["findings"]]
        out.append("")
        if report["truncated"]:
            out += [f"_{report['truncated']} more finding(s) not shown (max_findings)._", ""]
    if report["parse_errors"]:
        out += ["## Parse errors", ""] + [f"- `{md_cell(e['path'])}`: {md_cell(e['error'])}" for e in report["parse_errors"]]
        out.append("")
    return "\n".join(out) + "\n"


def add_audit_args(p: argparse.ArgumentParser) -> None:
    add_scan_args(p, FORMATS)
    p.add_argument("--fail-on", choices=GATES, default=None,
                   help="exit 1 when a finding at or above this severity exists (default: none = never)")
    p.add_argument("--min-severity", choices=SEVERITIES, default=None, help="drop findings below this (default info)")
    p.add_argument("--skip-tests", action="store_true", default=None, help="do not scan test files")
    p.add_argument("--disable", action="append", metavar="RULE", help="drop a rule (repeatable)")
    p.add_argument("--max-findings", type=int, default=None, help="cap the findings listed (counts stay complete)")


def audit_options(args: argparse.Namespace, name: str, defaults: dict[str, Any], rules: Iterable[str]) -> dict[str, Any]:
    opts = scan_options(args, name, {**COMMON_DEFAULTS, **defaults})
    for key in ("fail_on", "min_severity", "skip_tests", "max_findings"):
        if getattr(args, key, None) is not None:
            opts[key] = getattr(args, key)
    gate = str(opts["fail_on"]).strip().lower()
    opts["fail_on"] = gate if gate == "none" else check_severity(gate, "fail_on")
    opts["min_severity"] = check_severity(opts["min_severity"], "min_severity")
    disabled = list(opts.get("disabled_rules") or []) + list(getattr(args, "disable", None) or [])
    unknown = sorted(set(disabled) - set(rules))
    if unknown:
        raise ValueError(f"unknown rule(s) {', '.join(unknown)}; known: {', '.join(rules)}")
    opts["disabled_rules"] = disabled
    if not isinstance(opts["max_findings"], int) or opts["max_findings"] < 0:
        raise ValueError("max_findings must be a non-negative integer")
    return opts


def finish(args: argparse.Namespace, report: dict[str, Any], *, command: str, title: str,
           md_extra: list[str] | None = None, text_extra: list[str] | None = None) -> int:
    if args.format == "md":
        rendered = render_md(report, title, md_extra)
    elif args.format == "text":
        rendered = render_text(report, command, text_extra)
    else:
        rendered = json.dumps(report, indent=2) + "\n"
    emit_output(args, rendered, {"total": report["counts"]["total"], "failing": report["failing"], "ok": report["ok"]})
    return 0 if report["ok"] else 1


@dataclass
class AuditSpec:
    """What a feature module plugs into :func:`run_audit`."""
    command: str
    title: str
    visitor: type[AuditVisitor]
    rules: tuple[str, ...]
    markers: tuple[str, ...]
    defaults: dict[str, Any] = field(default_factory=dict)
    file_stats: Callable[[AuditVisitor], dict[str, Any] | None] | None = None
    prepare: Callable[[dict[str, Any], argparse.Namespace], None] | None = None
    md_extra: Callable[[dict[str, Any]], list[str]] | None = None
    text_extra: Callable[[dict[str, Any]], list[str]] | None = None
    post: Callable[[dict[str, Any]], None] | None = None


def run_audit(args: argparse.Namespace, spec: AuditSpec) -> int:
    opts = audit_options(args, spec.command, spec.defaults, spec.rules)
    if spec.prepare:
        spec.prepare(opts, args)
    base, roots = resolve_roots(args)
    report = scan_repo(base, roots, opts, spec.visitor, spec.markers, spec.file_stats)
    if spec.post:
        spec.post(report)
    return finish(args, report, command=spec.command, title=spec.title,
                  md_extra=spec.md_extra(report) if spec.md_extra else None,
                  text_extra=spec.text_extra(report) if spec.text_extra else None)


def scan_text(spec: AuditSpec, source: str, rel: str = "m.py", opts: dict[str, Any] | None = None, *,
              in_test: bool = False) -> list[Finding]:
    """Findings for one source text with default options (tests and library use)."""
    o = {**COMMON_DEFAULTS, **spec.defaults, **(opts or {})}
    return scan_one(spec.visitor, source, rel, in_test, o, spec.markers)[0]


def register_audit(sub: Any, spec: AuditSpec, help_text: str, doc: str | None,
                   extra_args: Callable[[argparse.ArgumentParser], None] | None = None) -> argparse.ArgumentParser:
    p = sub.add_parser(spec.command, help=help_text, description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_audit_args(p)
    if extra_args:
        extra_args(p)
    p.set_defaults(func=lambda a: run_audit(a, spec))
    return p
