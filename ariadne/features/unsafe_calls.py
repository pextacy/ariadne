"""Dangerous-call scanner (``ariadne unsafe-calls``): an AST pass over a repo's Python files.

Usage::

    python -m ariadne unsafe-calls --repo path/to/repo                    # JSON report on stdout
    python -m ariadne unsafe-calls --repo R --format md --min-severity medium
    python -m ariadne unsafe-calls --repo R --format sarif --out unsafe.sarif
    python -m ariadne unsafe-calls src/ tools/x.py --exclude 'tests/*' --skip-tests

Names are resolved through the module's imports (``import pickle as pk``, ``from yaml import load``,
``from subprocess import run as sh``), so aliases are caught and look-alikes are not. Rules (rule id,
default severity, CWE):

* ``eval-exec``          eval/exec on a non-literal argument                       high    CWE-95
* ``dynamic-compile``    compile() on a non-literal source                         medium  CWE-95
* ``unsafe-deserialize`` pickle/cPickle/dill/marshal load(s), Unpickler, shelve.open,
                         pandas.read_pickle, jsonpickle.decode                     high    CWE-502
* ``yaml-load``          yaml.load/load_all without a safe Loader, unsafe_load,
                         full_load                                                 high    CWE-502
* ``shell-injection``    subprocess.* with ``shell=True``, os.system/os.popen,
                         commands.getoutput (high when the command is not a literal) CWE-78
* ``insecure-tempfile``  tempfile.mktemp, os.tempnam/tmpnam                        medium  CWE-377
* ``weak-hash``          hashlib md5/sha1 (also ``hashlib.new("md5")``): medium in a security
                         context (password/token/signature names), low otherwise;
                         ``usedforsecurity=False`` silences it                     CWE-327
* ``insecure-random``    ``random.*`` producing a token/password/key/nonce/salt    medium  CWE-338
* ``assert-validation``  ``assert`` outside tests (stripped by ``python -O``); medium when it
                         guards auth/permission names                              low     CWE-617
* ``tls-verify-disabled`` requests/httpx call or client with ``verify=False``, or
                         ``session.verify = False``                                high    CWE-295

A line carrying ``# nosec`` or ``# unsafe-calls: ignore`` is suppressed. Findings below
``--min-severity`` are dropped; the exit code is 1 when a finding at or above ``--fail-on``
(default: the min severity) remains, 0 otherwise, 2 on bad input. Formats: ``json`` (default),
``md``, ``sarif`` (a SARIF 2.1.0 "lite" log: rules, results, locations). Code excerpts go through
``guard.policy.redact``. The repo is only read; ``--out`` is the sole write.
Config (``features.unsafe-calls``): min_severity, fail_on, skip_tests, disabled_rules, include,
exclude, exclude_dirs, max_findings.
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
from urllib.parse import quote

FEATURE = {
    "name": "unsafe-calls",
    "summary": "AST scan for dangerous calls (eval/exec, pickle, yaml.load, shell=True, mktemp, md5/sha1, "
               "random tokens, assert checks, verify=False) with severity + CWE; json/md/sarif; exit 1 on findings",
    "commands": ["unsafe-calls"],
}

DEFAULTS: dict[str, Any] = {
    "min_severity": "low",
    "fail_on": None,          # None: same as min_severity
    "skip_tests": False,
    "disabled_rules": [],
    "include": [],
    "exclude": [],
    "exclude_dirs": [],
    "max_findings": 2000,
}
FORMATS = ("json", "md", "sarif")
ALLOW_MARKERS = ("# nosec", "unsafe-calls: ignore")

# rule id -> (default severity, CWE, short description)
RULES: dict[str, tuple[str, str, str]] = {
    "eval-exec": ("high", "CWE-95", "eval/exec of a non-literal value"),
    "dynamic-compile": ("medium", "CWE-95", "compile() of a non-literal source"),
    "unsafe-deserialize": ("high", "CWE-502", "deserialisation of untrusted data (pickle, marshal, shelve)"),
    "yaml-load": ("high", "CWE-502", "yaml load without SafeLoader"),
    "shell-injection": ("high", "CWE-78", "command run through a shell"),
    "insecure-tempfile": ("medium", "CWE-377", "race-prone temporary file name"),
    "weak-hash": ("medium", "CWE-327", "MD5/SHA-1 used where a strong hash is expected"),
    "insecure-random": ("medium", "CWE-338", "non-cryptographic random used for a secret"),
    "assert-validation": ("low", "CWE-617", "assert used for runtime validation"),
    "tls-verify-disabled": ("high", "CWE-295", "TLS certificate verification disabled"),
}

_DESERIALIZE = {f"{m}.{f}" for m in ("pickle", "cPickle", "_pickle", "dill", "cloudpickle")
                for f in ("load", "loads", "Unpickler")}
_DESERIALIZE |= {"marshal.load", "marshal.loads", "shelve.open", "pandas.read_pickle", "jsonpickle.decode",
                 "joblib.load"}
_SAFE_LOADERS = {"SafeLoader", "CSafeLoader", "BaseLoader", "CBaseLoader"}
_SHELL_FUNCS = {"os.system", "os.popen", "os.popen2", "os.popen3", "os.popen4", "commands.getoutput",
                "commands.getstatusoutput", "subprocess.getoutput", "subprocess.getstatusoutput"}
_SUBPROCESS = {f"subprocess.{f}" for f in ("run", "call", "check_call", "check_output", "Popen")}
_TEMP = {"tempfile.mktemp", "os.tempnam", "os.tmpnam"}
_WEAK = {"md5", "sha1"}
_RANDOM_FUNCS = {"random", "randint", "randrange", "choice", "choices", "sample", "getrandbits", "uniform",
                 "shuffle", "randbytes"}
_SECRETY = re.compile(r"(passw|pwd|token|secret|nonce|salt|otp|api_?key|private|session_?id|csrf|signature|"
                      r"sign|hmac|auth|credential|reset_code|verification)", re.I)
_AUTHY = re.compile(r"(auth|permission|is_admin|admin|role|allowed|authori[sz]|logged_in|is_staff|"
                    r"is_superuser|has_perm|owner|csrf|token)", re.I)


@dataclass
class Finding:
    path: str
    line: int
    col: int
    rule: str
    severity: str
    cwe: str
    call: str
    code: str
    message: str
    in_test: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _context_names(stack: list[ast.AST]) -> str:
    """Names that say what a value is for: enclosing function names and assignment targets."""
    names: list[str] = []
    for anc in stack:
        if isinstance(anc, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append(anc.name)
        elif isinstance(anc, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = anc.targets if isinstance(anc, ast.Assign) else [anc.target]
            for t in targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Name):
                        names.append(sub.id)
                    elif isinstance(sub, ast.Attribute):
                        names.append(sub.attr)
                    elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        names.append(sub.value)
        elif isinstance(anc, ast.keyword) and anc.arg:
            names.append(anc.arg)
    return " ".join(names)


class _Scanner(ast.NodeVisitor):
    def __init__(self, source: str, rel: str, in_test: bool, aliases: dict[str, str]) -> None:
        self.source, self.rel, self.in_test, self.aliases = source, rel, in_test, aliases
        self.findings: list[Finding] = []
        self.stack: list[ast.AST] = []
        self.instances: dict[str, tuple[str, ast.Call]] = {}

    # -- plumbing
    def generic_visit(self, node: ast.AST) -> None:
        self.stack.append(node)
        super().generic_visit(node)
        self.stack.pop()

    def scan(self, tree: ast.AST) -> list[Finding]:
        from ariadne.features._unsafe_calls_common import http_instances

        self.instances = http_instances(tree, self.aliases)
        self.visit(tree)
        return self.findings

    def add(self, node: ast.AST, rule: str, call: str, message: str, severity: str | None = None) -> None:
        from ariadne.features._unsafe_calls_common import clean, src

        sev, cwe, _ = RULES[rule]
        self.findings.append(Finding(self.rel, getattr(node, "lineno", 0), getattr(node, "col_offset", 0) + 1, rule,
                                     severity or sev, cwe, call, clean(src(self.source, node)), message, self.in_test))

    def name(self, func: ast.AST) -> str | None:
        from ariadne.features._unsafe_calls_common import dotted

        resolved = dotted(func, self.aliases)
        if resolved is None and isinstance(func, ast.Name):
            return func.id  # builtins (eval, exec, compile) are never imported
        return resolved

    # -- visitors
    def visit_Assert(self, node: ast.Assert) -> None:
        if not self.in_test:
            text = ast.get_source_segment(self.source, node.test) or ""
            sev = "medium" if _AUTHY.search(text) else None
            self.add(node, "assert-validation", "assert",
                     "assert is removed under `python -O`; raise an explicit exception for runtime checks", sev)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        from ariadne.features._unsafe_calls_common import target_text

        if isinstance(node.value, ast.Constant) and node.value.value is False:
            for t in node.targets:
                if isinstance(t, ast.Attribute) and t.attr == "verify":
                    recv = target_text(t.value)
                    lib = self.instances.get(recv or "", ("",))[0]
                    if lib in ("requests", "httpx") or recv and re.search(r"sess|client", recv, re.I):
                        self.add(node, "tls-verify-disabled", f"{recv}.verify",
                                 "certificate verification disabled for every request of this session")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = self.name(node.func)
        if name:
            self._check_call(node, name)
        self._check_verify(node, name)
        self.generic_visit(node)

    def _check_call(self, node: ast.Call, name: str) -> None:
        from ariadne.features._unsafe_calls_common import const, is_literal, kwarg

        first = node.args[0] if node.args else None
        if name in ("eval", "exec", "builtins.eval", "builtins.exec") and node.args:
            if not is_literal(first):
                self.add(node, "eval-exec", name, f"{name.split('.')[-1]}() of a computed value can run arbitrary code; "
                         "use ast.literal_eval or explicit parsing")
        elif name in ("compile", "builtins.compile") and node.args and not is_literal(first):
            self.add(node, "dynamic-compile", name, "compile() of a computed source; make sure it is never user input")
        elif name in _DESERIALIZE:
            self.add(node, "unsafe-deserialize", name,
                     f"{name} executes code embedded in the data; never use it on untrusted input (use json)")
        elif name in ("yaml.load", "yaml.load_all"):
            loader = kwarg(node, "Loader") or (node.args[1] if len(node.args) > 1 else None)
            loader_name = (loader.attr if isinstance(loader, ast.Attribute) else
                           loader.id if isinstance(loader, ast.Name) else None) if loader is not None else None
            if loader_name not in _SAFE_LOADERS:
                self.add(node, "yaml-load", name, "yaml.load without SafeLoader can construct arbitrary objects; "
                         "use yaml.safe_load or Loader=yaml.SafeLoader")
        elif name in ("yaml.unsafe_load", "yaml.unsafe_load_all", "yaml.full_load", "yaml.full_load_all"):
            self.add(node, "yaml-load", name, f"{name} is not safe for untrusted input; use yaml.safe_load",
                     "high" if "unsafe" in name else "medium")
        elif name in _SUBPROCESS or name.startswith("asyncio.create_subprocess_shell"):
            shell = kwarg(node, "shell")
            if const(shell) is True or (shell is not None and not isinstance(shell, ast.Constant)) \
                    or name.startswith("asyncio.create_subprocess_shell"):
                sev = "medium" if is_literal(first) else "high"
                self.add(node, "shell-injection", name,
                         "shell=True passes the command through /bin/sh; pass an argument list without shell=True",
                         sev)
        elif name in _SHELL_FUNCS:
            sev = "medium" if is_literal(first) else "high"
            self.add(node, "shell-injection", name,
                     f"{name} runs its argument through a shell; use subprocess.run([...]) without shell=True", sev)
        elif name in _TEMP:
            self.add(node, "insecure-tempfile", name, f"{name} returns a name another process can claim first; "
                     "use tempfile.mkstemp/NamedTemporaryFile")
        elif name.startswith("hashlib."):
            self._check_hash(node, name)
        elif name.startswith("random.") and name.split(".", 1)[1] in _RANDOM_FUNCS:
            ctx = _context_names(self.stack)
            if _SECRETY.search(ctx):
                self.add(node, "insecure-random", name,
                         "the random module is predictable; use secrets.token_hex/token_urlsafe/choice")

    def _check_hash(self, node: ast.Call, name: str) -> None:
        from ariadne.features._unsafe_calls_common import const, kwarg

        algo = name.split(".", 1)[1].lower()
        if algo == "new" and node.args:
            algo = str(const(node.args[0])).lower().replace("-", "")
        if algo not in _WEAK:
            return
        if const(kwarg(node, "usedforsecurity")) is False:
            return
        secure_ctx = bool(_SECRETY.search(_context_names(self.stack)))
        self.add(node, "weak-hash", name, f"{algo.upper()} is broken for security use; use hashlib.sha256 (or "
                 "pass usedforsecurity=False for checksums)", "medium" if secure_ctx else "low")

    def _check_verify(self, node: ast.Call, name: str | None) -> None:
        from ariadne.features._unsafe_calls_common import const, kwarg, target_text

        if const(kwarg(node, "verify")) is not False:
            return
        lib = None
        if name and name.split(".")[0] in ("requests", "httpx"):
            lib = name.split(".")[0]
        elif isinstance(node.func, ast.Attribute):
            recv = target_text(node.func.value)
            if recv in self.instances:
                lib = self.instances[recv][0]
        if lib in ("requests", "httpx"):
            self.add(node, "tls-verify-disabled", name or "?", f"{lib} call with verify=False accepts any "
                     "certificate (man-in-the-middle); pass a CA bundle path instead")
        elif lib is None and isinstance(node.func, ast.Attribute):
            self.add(node, "tls-verify-disabled", name or node.func.attr,
                     "verify=False on an unresolved HTTP client; certificate checks are likely disabled", "medium")


def scan_source(source: str, rel: str, *, in_test: bool = False) -> tuple[list[Finding], int]:
    """Findings for one file and how many were suppressed by an allow marker."""
    from ariadne.features._unsafe_calls_common import collect_aliases

    tree = ast.parse(source, filename=rel)
    found = _Scanner(source, rel, in_test, collect_aliases(tree)).scan(tree)
    lines = source.splitlines()
    kept, hidden = [], 0
    for f in found:
        text = lines[f.line - 1] if 0 < f.line <= len(lines) else ""
        if any(m in text for m in ALLOW_MARKERS):
            hidden += 1
        else:
            kept.append(f)
    return kept, hidden


def scan_paths(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._unsafe_calls_common import (SEVERITIES, at_least, is_test_path, iter_files, read_source,
                                                       skip_dirs)

    findings: list[Finding] = []
    errors: list[dict[str, str]] = []
    n_files = suppressed = 0
    disabled = set(opts["disabled_rules"])
    for path, rel in iter_files(base, roots, include=opts["include"], exclude=opts["exclude"],
                                skip_dirs=skip_dirs(opts)):
        test = is_test_path(rel)
        if opts["skip_tests"] and test:
            continue
        n_files += 1
        try:
            found, hidden = scan_source(read_source(path), rel, in_test=test)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        suppressed += hidden
        findings += [f for f in found if f.rule not in disabled and at_least(f.severity, opts["min_severity"])]
    order = {s: i for i, s in enumerate(SEVERITIES)}
    findings.sort(key=lambda f: (order[f.severity], f.path, f.line, f.col, f.rule))
    failing = sum(at_least(f.severity, opts["fail_on"]) for f in findings)
    limit = int(opts["max_findings"])
    return {
        "root": str(base), "files_scanned": n_files, "parse_errors": errors, "suppressed": suppressed,
        "min_severity": opts["min_severity"], "fail_on": opts["fail_on"],
        "counts": {"total": len(findings), "by_severity": {s: sum(f.severity == s for f in findings) for s in SEVERITIES},
                   "by_rule": dict(Counter(f.rule for f in findings).most_common()),
                   "by_cwe": dict(Counter(f.cwe for f in findings).most_common())},
        "failing": failing, "ok": failing == 0,
        "findings": [f.to_dict() for f in findings[:limit]], "truncated": len(findings) > limit,
    }


_SARIF_LEVEL = {"high": "error", "medium": "warning", "low": "note", "info": "note"}


def render_sarif(report: dict[str, Any]) -> dict[str, Any]:
    used = sorted({f["rule"] for f in report["findings"]})
    rules = [{"id": r, "shortDescription": {"text": RULES[r][2]},
              "properties": {"cwe": RULES[r][1], "severity": RULES[r][0], "tags": ["security", RULES[r][1]]}}
             for r in used]
    results = [{"ruleId": f["rule"], "ruleIndex": used.index(f["rule"]), "level": _SARIF_LEVEL[f["severity"]],
                "message": {"text": f"{f['message']} ({f['cwe']})"},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": quote(f["path"])},
                                                    "region": {"startLine": f["line"], "startColumn": f["col"]}}}],
                "properties": {"severity": f["severity"], "cwe": f["cwe"]}} for f in report["findings"]]
    return {"version": "2.1.0", "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "runs": [{"tool": {"driver": {"name": "ariadne-unsafe-calls", "rules": rules}}, "results": results}]}


def render_md(report: dict[str, Any]) -> str:
    from ariadne.features._unsafe_calls_common import md_cell

    c = report["counts"]
    sev = c["by_severity"]
    out = ["# Unsafe calls", "", f"- Files scanned: {report['files_scanned']} ({len(report['parse_errors'])} unparsable)",
           f"- Findings: {c['total']} (high {sev['high']}, medium {sev['medium']}, low {sev['low']}, "
           f"info {sev['info']}); suppressed: {report['suppressed']}",
           f"- Gate (fail on `{report['fail_on']}`): **{'PASS' if report['ok'] else 'FAIL'}**", ""]
    if c["by_rule"]:
        out += ["| Rule | CWE | Count |", "|---|---|--:|"]
        out += [f"| `{r}` | {RULES[r][1]} | {n} |" for r, n in c["by_rule"].items()]
        out.append("")
    if report["findings"]:
        out += ["## Findings", "", "| Severity | Location | Rule | Code | Why |", "|---|---|---|---|---|"]
        out += [f"| {f['severity']} | `{md_cell(f['path'])}:{f['line']}` | `{f['rule']}` ({f['cwe']}) | "
                f"`{md_cell(f['code'])}` | {md_cell(f['message'])} |" for f in report["findings"]]
        out.append("")
    for e in report["parse_errors"]:
        out.append(f"- unparsable `{md_cell(e['path'])}`: {md_cell(e['error'])}")
    return "\n".join(out) + "\n"


def resolve_options(args: argparse.Namespace) -> dict[str, Any]:
    from ariadne.features._unsafe_calls_common import check_severity, scan_options

    opts = scan_options(args, "unsafe-calls", DEFAULTS)
    for key in ("min_severity", "fail_on"):
        if getattr(args, key, None) is not None:
            opts[key] = getattr(args, key)
    if getattr(args, "skip_tests", False):
        opts["skip_tests"] = True
    opts["disabled_rules"] = list(opts.get("disabled_rules") or []) + list(getattr(args, "disable_rule", None) or [])
    unknown = sorted(set(opts["disabled_rules"]) - set(RULES))
    if unknown:
        raise ValueError(f"unknown rule(s) {unknown}; known: {', '.join(RULES)}")
    opts["min_severity"] = check_severity(opts["min_severity"], "min_severity")
    opts["fail_on"] = check_severity(opts["fail_on"] or opts["min_severity"], "fail_on")
    if int(opts["max_findings"]) < 1:
        raise ValueError("max_findings must be >= 1")
    return opts


def cmd_unsafe_calls(args: argparse.Namespace) -> int:
    from ariadne.features._unsafe_calls_common import emit_output, resolve_roots

    opts = resolve_options(args)
    base, roots = resolve_roots(args)
    report = scan_paths(base, roots, opts)
    if args.format == "md":
        rendered = render_md(report)
    elif args.format == "sarif":
        rendered = json.dumps(render_sarif(report), indent=2) + "\n"
    else:
        rendered = json.dumps(report, indent=2) + "\n"
    emit_output(args, rendered, {"total": report["counts"]["total"], "failing": report["failing"], "ok": report["ok"]})
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    from ariadne.features._unsafe_calls_common import SEVERITIES, add_scan_args

    p = sub.add_parser("unsafe-calls", help="AST scan for dangerous calls (eval, pickle, yaml.load, shell=True, "
                                            "md5, verify=False, ...) with severity and CWE; exit 1 on findings",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--min-severity", choices=SEVERITIES, default=None, help="drop findings below this (default low)")
    p.add_argument("--fail-on", choices=SEVERITIES, default=None,
                   help="lowest severity that makes the exit code 1 (default: --min-severity)")
    p.add_argument("--skip-tests", action="store_true", help="ignore test files (tests/, test_*.py, conftest.py)")
    p.add_argument("--disable-rule", action="append", metavar="RULE", help=f"drop a rule (repeatable): {', '.join(RULES)}")
    p.set_defaults(func=cmd_unsafe_calls)
