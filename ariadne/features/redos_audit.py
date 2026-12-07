"""ReDoS audit of literal regexes in Python code and spec rules (``ariadne redos``).

Usage::

    python -m ariadne redos --repo path/to/repo                           # JSON report on stdout
    python -m ariadne redos --repo R --format text --fail-on high
    python -m ariadne redos --specs specs/                                # spec rule regexes only
    python -m ariadne redos --repo R --specs specs/requests-to-httpx.json --probe --probe-timeout 2

Python files are parsed with ``ast`` (never imported). Every call of ``re`` / ``regex``
``compile``, ``match``, ``search``, ``fullmatch``, ``sub``, ``subn``, ``split``, ``findall`` or
``finditer`` (aliases resolved through imports) whose pattern is a string/bytes literal, a
concatenation of literals or a module-level constant is analysed together with its literal
``flags`` (``re.I | re.X`` ...). ``--specs`` adds the ``match`` / ``file_match`` regexes of migration
spec rules (compiled with ``re.MULTILINE``, as the pipeline does). The regex is parsed with the
stdlib's own parser (``re._parser`` / ``sre_parse``) by ``_redos_analyze``; rules:

* ``nested-quantifier``       ``(a+)+``, ``(\\w+\\s?)*``: exponential backtracking            high
* ``overlapping-alternation`` ``(a|aa)*``, ``(x|x)*``, ``(\\w|\\d\\d)*``: exponential
                              (high when alternatives are identical)                       medium
* ``polynomial``              ``\\s*.*\\s*``, ``\\d+\\d+``: quadratic or worse on failure       low
* ``invalid-regex``           the literal does not compile                                  info

``--probe`` additionally times each finding on growing attack strings (minimal prefix + pumped
ambiguous character + a failing character) in an isolated ``python -I`` subprocess with a hard
``--probe-timeout``; a confirmed blow-up raises the finding to ``high`` and the timings are
attached. Without ``--probe`` nothing is executed. ``# redos: ignore`` (or ``# nosec``) on the
call's line silences it. Exit 1 when a finding at or above ``--fail-on`` (default medium) remains,
0 otherwise, 2 on bad input.
Config (``features.redos``): min_severity, fail_on, disabled_rules, include, exclude, exclude_dirs,
max_findings, probe_timeout_s, max_probes, skip_tests.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

from ariadne.features._hash_audit_common import Finding, make

FEATURE = {
    "name": "redos",
    "summary": "find ReDoS-prone regexes (nested quantifiers, overlapping alternations, polynomial repeats) in "
               "re.* literal patterns and spec rules via the stdlib regex parser; optional bounded timing --probe",
    "commands": ["redos"],
}

DEFAULTS: dict[str, Any] = {"probe_timeout_s": 3.0, "max_probes": 50, "skip_tests": False}

RULES: dict[str, tuple[str, str, str]] = {
    "nested-quantifier": ("high", "CWE-1333", "nested unbounded quantifiers (exponential backtracking)"),
    "overlapping-alternation": ("medium", "CWE-1333", "ambiguous alternation under a quantifier"),
    "polynomial": ("low", "CWE-1333", "adjacent overlapping quantifiers (polynomial backtracking)"),
    "invalid-regex": ("info", "", "literal regex that does not compile"),
}

FUNCS = ("compile", "match", "search", "fullmatch", "sub", "subn", "split", "findall", "finditer")
_FLAG_POS = {"compile": 1, "match": 2, "search": 2, "fullmatch": 2, "findall": 2, "finditer": 2, "split": 3,
             "sub": 4, "subn": 4}
_MAX_PATTERN = 10_000


def _literal(node: ast.AST | None, consts: dict[str, str | bytes]) -> str | bytes | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return node.value
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal(node.left, consts), _literal(node.right, consts)
        if isinstance(left, str) and isinstance(right, str) or isinstance(left, bytes) and isinstance(right, bytes):
            return left + right  # type: ignore[operator]
    return None


def module_constants(tree: ast.Module) -> dict[str, str | bytes]:
    """Module-level names assigned exactly once to a string/bytes literal."""
    seen: dict[str, int] = {}
    values: dict[str, str | bytes] = {}
    for node in tree.body:
        targets: list[ast.AST] = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        for t in targets:
            if isinstance(t, ast.Name):
                seen[t.id] = seen.get(t.id, 0) + 1
                lit = _literal(value, values)
                if lit is not None:
                    values[t.id] = lit
    return {k: v for k, v in values.items() if seen.get(k) == 1}


def _flags(node: ast.AST | None, aliases: dict[str, str]) -> int | None:
    from ariadne.features._unsafe_calls_common import dotted

    if node is None:
        return 0
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitOr, ast.Add)):
        a, b = _flags(node.left, aliases), _flags(node.right, aliases)
        return None if a is None or b is None else a | b
    name = dotted(node, aliases)
    if name and name.split(".")[0] in ("re", "regex"):
        value = getattr(re, name.split(".")[-1], None)
        if isinstance(value, int):
            return int(value)
    return None


def python_patterns(source: str, rel: str) -> list[dict[str, Any]]:
    """Every literal regex passed to re/regex functions in one module."""
    from ariadne.features._unsafe_calls_common import collect_aliases, dotted

    tree = ast.parse(source, filename=rel)
    aliases = collect_aliases(tree)
    consts = module_constants(tree)
    out: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = dotted(node.func, aliases)
        if not name or name.count(".") != 1:
            continue
        mod, func = name.split(".")
        if mod not in ("re", "regex") or func not in FUNCS:
            continue
        pat_node = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "pattern"), None)
        pattern = _literal(pat_node, consts)
        if pattern is None:
            continue
        flag_node = next((k.value for k in node.keywords if k.arg == "flags"), None)
        pos = _FLAG_POS[func]
        if flag_node is None and len(node.args) > pos:
            flag_node = node.args[pos]
        flags = _flags(flag_node, aliases)
        out.append({"line": node.lineno, "call": name, "pattern": pattern, "flags": flags or 0,
                    "flags_known": flags is not None})
    return out


def spec_patterns(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    rules = data.get("rules") if isinstance(data, dict) else None
    out: list[dict[str, Any]] = []
    for i, rule in enumerate(rules if isinstance(rules, list) else []):
        if not isinstance(rule, dict):
            continue
        for key in ("match", "file_match"):
            value = rule.get(key)
            if isinstance(value, str) and value:
                idx = text.find(json.dumps(value, ensure_ascii=False)[1:-1])
                if idx < 0:
                    idx = text.find(json.dumps(value)[1:-1])
                line = text.count("\n", 0, idx) + 1 if idx >= 0 else 1
                out.append({"line": line, "call": f"rules[{i}].{key}", "pattern": value, "flags": re.MULTILINE,
                            "flags_known": True})
    return out


def _shown(pattern: str | bytes) -> str:
    text = pattern.decode("latin-1") if isinstance(pattern, bytes) else pattern
    return text if len(text) <= 160 else text[:157] + "..."


def analyse_pattern(rel: str, item: dict[str, Any], source: str) -> list[Finding]:
    """Findings for one literal regex; each keeps a private ``_ctx`` for a later ``--probe``."""
    from ariadne.features._redos_analyze import analyze

    pattern, flags = item["pattern"], item["flags"] & ~re.DEBUG  # DEBUG would print the parse tree to stdout
    code = _shown(pattern)
    extra = {"call": item["call"], "source": source, "pattern": code}
    if len(pattern) > _MAX_PATTERN:
        return []
    try:
        re.compile(pattern, flags)
        issues = analyze(pattern, flags)
    except (re.error, OverflowError, RecursionError, ValueError, TypeError) as e:
        return [make(RULES, rel, item["line"], "invalid-regex", f"regex does not compile: {e}", code, **extra)]
    out: list[Finding] = []
    for issue in issues:
        sev = "high" if issue.extra.get("duplicate") else None
        f = make(RULES, rel, item["line"], issue.kind, f"{issue.detail} (pumped character {issue.pump!r})", code,
                 severity=sev, complexity=issue.complexity, pump=issue.pump, **extra)
        f.extra["_ctx"] = (pattern, flags, issue)
        out.append(f)
    return out


def run_probes(findings: list[Finding], max_probes: int, timeout: float) -> int:
    """Probe the most severe findings first (at most ``max_probes``); returns how many ran."""
    from ariadne.features._hash_audit_common import SEVERITIES
    from ariadne.features._redos_analyze import probe

    ranked = sorted((f for f in findings if "_ctx" in f.extra),
                    key=lambda f: (SEVERITIES.index(f.severity), f.path, f.line))
    n = 0
    for f in ranked[:max_probes]:
        pattern, flags, issue = f.extra["_ctx"]
        result = probe(pattern, flags, issue, timeout_s=timeout)
        f.extra["probe"] = result
        n += 1
        if result["confirmed"]:
            f.severity = "high"
            f.message += (f"; confirmed by --probe (timed out after {timeout:g}s)" if result["status"] == "timeout"
                          else f"; confirmed by --probe (slowest {result['slowest_s']:.3f}s)")
        else:
            f.message += "; not reproduced by --probe (the generated attack string may not reach it)"
    return n


def scan(base: Path | None, roots: list[Path], spec_files: list[Path], opts: dict[str, Any]) -> tuple[list[Finding], list[dict[str, str]], int, int, int]:
    from ariadne.features._hash_audit_common import ignored
    from ariadne.features.complexity import split_lines
    from ariadne.features._unsafe_calls_common import is_test_path, iter_files, read_source, skip_dirs

    findings: list[Finding] = []
    errors: list[dict[str, str]] = []
    n_files = n_patterns = suppressed = 0
    if base is not None:
        for path, rel in iter_files(base, roots, include=opts["include"], exclude=opts["exclude"],
                                    skip_dirs=skip_dirs(opts)):
            if opts.get("skip_tests") and is_test_path(rel):
                continue
            n_files += 1
            try:
                source = read_source(path)
                items = python_patterns(source, rel)
            except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
                errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
                continue
            lines = split_lines(source)
            n_patterns += len(items)
            for item in items:
                line_text = lines[item["line"] - 1] if 0 < item["line"] <= len(lines) else ""
                for f in analyse_pattern(rel, item, "python"):
                    if ignored(line_text, "redos", f.rule):
                        suppressed += 1
                    else:
                        findings.append(f)
    for spec in spec_files:
        try:
            rel = spec.relative_to(base).as_posix() if base is not None and spec.is_relative_to(base) else \
                Path(spec).relative_to(Path.cwd()).as_posix() if spec.is_relative_to(Path.cwd()) else spec.name
        except ValueError:
            rel = spec.name
        n_files += 1
        try:
            items = spec_patterns(spec)
        except (OSError, ValueError, UnicodeDecodeError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        n_patterns += len(items)
        for item in items:
            findings += analyse_pattern(rel, item, "spec")
    return findings, errors, n_files, n_patterns, suppressed


def cmd_redos(args: argparse.Namespace) -> int:
    from ariadne.features._hash_audit_common import build_report, emit, resolve_options, resolve_roots
    from ariadne.features.spec_lint import expand_inputs

    opts = resolve_options(args, "redos", DEFAULTS, RULES)
    if args.skip_tests:
        opts["skip_tests"] = True
    if args.max_probes is not None:
        opts["max_probes"] = args.max_probes
    if int(opts["max_probes"]) < 0:
        raise ValueError("--max-probes must be >= 0")
    timeout = float(args.probe_timeout if args.probe_timeout is not None else opts["probe_timeout_s"])
    if not 0 < timeout <= 60:
        raise ValueError("--probe-timeout must be in (0, 60] seconds")
    specs = expand_inputs(list(args.specs)) if args.specs else []
    base: Path | None = None
    roots: list[Path] = []
    if args.repo is not None or args.paths or not specs:
        base, roots = resolve_roots(args)
    findings, errors, n_files, n_patterns, suppressed = scan(base, roots, specs, opts)
    probed = run_probes(findings, int(opts["max_probes"]), timeout) if args.probe else 0
    for f in findings:
        f.extra.pop("_ctx", None)
    report = build_report("redos", base or Path.cwd(), findings, opts, files_scanned=n_files, errors=errors,
                          suppressed=suppressed, patterns_checked=n_patterns, probed=probed)
    if base is None:
        report["root"] = None
    return emit(args, report, title="ReDoS audit", tool="redos", rules=RULES,
                text_lines=[f"patterns checked: {n_patterns}"],
                md_sections=[f"- Patterns checked: {n_patterns}{' (timing probe on)' if args.probe else ''}", ""])


def register(sub: Any) -> None:
    from ariadne.features._hash_audit_common import add_args

    p = sub.add_parser("redos", help="find ReDoS-prone literal regexes in re.* calls (and spec rules with --specs); "
                                     "optional bounded timing --probe",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p, RULES)
    p.add_argument("--specs", action="append", metavar="SPEC", help="spec file, directory of *.json or glob whose "
                                                                    "rule regexes are also checked (repeatable)")
    p.add_argument("--probe", action="store_true", help="time each finding on attack strings in a sandboxed "
                                                        "subprocess (bounded by --probe-timeout)")
    p.add_argument("--max-probes", type=int, default=None, help="probe at most this many findings, most severe "
                                                                 "first (default 50)")
    p.add_argument("--probe-timeout", type=float, default=None, help="seconds per probed regex (default 3)")
    p.add_argument("--skip-tests", action="store_true", help="ignore test files")
    p.set_defaults(func=cmd_redos)
