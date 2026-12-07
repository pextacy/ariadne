"""Spec linter: static checks for MigrationSpec JSON files before a run.

``pipeline.load_spec`` only rejects a spec that cannot load at all; the planner then
fails mid-run on a bad rule regex, and many mistakes (a typo'd symbol, a target equal
to its source, a rule nobody can apply) never fail loudly. ``spec-lint`` finds them
up front:

* **structure**   valid JSON object, required fields (id, title, description,
                  source_api, target_api) present with the right types, unknown keys;
* **id**          matches the run-directory pattern used by the pipeline, no ``..``;
                  a warning when it differs from the file name;
* **APIs**        every symbol is a dotted Python identifier; source_api/target_api
                  have aligned lengths (they are paired by index); duplicate source
                  symbols (conflicting or redundant); a target equal to its source;
* **rules**       each rule is an object with a known scope (line/import/file/keep),
                  the keys that scope needs (match/replace, file_match), compilable
                  regexes, a replace template whose group references exist, no
                  duplicates, no unknown keys; info when a source symbol is not
                  matched by any line/import rule;
* **queries**     present, non-empty strings, no duplicates;
* **description** long enough to brief the planner (``min_description_chars``);
* **--python**    optionally, the top-level modules of source_api/target_api are
                  locatable (``importlib.util.find_spec``, no package code runs) in
                  that interpreter, run as a subprocess with a timeout.

Usage::

    ariadne spec-lint specs/requests-to-httpx.json
    ariadne spec-lint 'specs/*.json' other/dir --format text
    ariadne spec-lint specs/ --python .venv/bin/python --strict

Arguments are files, directories (their ``*.json``) or glob patterns. Output is JSON
(``--format text`` for a compact listing). Exit 0 clean, 1 when any error is found
(or any warning with ``--strict``), 2 on bad input (no files matched, broken
interpreter).

Config (``features.spec-lint``, all optional): ``min_description_chars`` (40),
``min_queries`` (1), ``python_timeout_s`` (20).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "spec-lint",
    "summary": "lint MigrationSpec JSON files (fields, ids, symbols, rule regexes, queries, importability)",
    "commands": ["spec-lint"],
}

DEFAULTS: dict[str, Any] = {"min_description_chars": 40, "min_queries": 1, "python_timeout_s": 20}

REQUIRED_KEYS: tuple[str, ...] = ("id", "title", "description", "source_api", "target_api")
KNOWN_KEYS: frozenset[str] = frozenset(REQUIRED_KEYS + ("rules", "queries"))
RULE_KEYS: frozenset[str] = frozenset({"scope", "match", "replace", "note", "file_match"})
# Keys each rule scope needs (scope defaults to "line", as in the planner).
SCOPE_NEEDS: dict[str, tuple[str, ...]] = {
    "line": ("match", "replace"),
    "import": ("match", "replace"),
    "file": ("file_match", "match", "replace"),
    "keep": ("file_match",),
}
SEVERITIES: tuple[str, ...] = ("error", "warning", "info")
_DOTTED = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")


@dataclass
class Finding:
    """One lint result; ``where`` is a JSON path inside the spec (``rules[3].match``)."""
    severity: str
    code: str
    where: str
    message: str


class _Collector:
    """Accumulates findings for one file."""

    def __init__(self) -> None:
        self.items: list[Finding] = []

    def add(self, severity: str, code: str, where: str, message: str) -> None:
        self.items.append(Finding(severity, code, where, message))


def expand_inputs(patterns: list[str]) -> list[Path]:
    """Files named by ``patterns`` (file, directory -> its ``*.json``, or glob), deduplicated."""
    out: dict[Path, None] = {}
    for pat in patterns:
        p = Path(pat).expanduser()
        if p.is_dir():
            matches = sorted(p.glob("*.json"))
        elif p.is_file():
            matches = [p]
        else:
            matches = sorted(Path(m) for m in glob.glob(str(p), recursive=True) if Path(m).is_file())
        if not matches:
            raise ValueError(f"no spec files match {pat!r}")
        for m in matches:
            out.setdefault(m.resolve(), None)
    return list(out)


def _check_structure(data: dict[str, Any], c: _Collector) -> None:
    for key in REQUIRED_KEYS:
        if key not in data:
            c.add("error", "missing-field", key, f"required field {key!r} is missing")
        elif data[key] in ("", [], None):
            c.add("error", "empty-field", key, f"required field {key!r} is empty")
    for key in ("id", "title", "description"):
        if key in data and data[key] is not None and not isinstance(data[key], str):
            c.add("error", "wrong-type", key, f"{key!r} must be a string, got {type(data[key]).__name__}")
    for key in ("source_api", "target_api", "rules", "queries"):
        if key in data and not isinstance(data[key], list):
            c.add("error", "wrong-type", key, f"{key!r} must be a list, got {type(data[key]).__name__}")
    for key in sorted(set(data) - KNOWN_KEYS):
        c.add("warning", "unknown-key", key, f"unknown top-level key {key!r} (ignored by the pipeline)")


def _check_id(data: dict[str, Any], path: Path, c: _Collector) -> None:
    from ariadne.pipeline import _SPEC_ID

    spec_id = data.get("id")
    if not isinstance(spec_id, str) or not spec_id:
        return
    if not _SPEC_ID.match(spec_id) or ".." in spec_id:
        c.add("error", "bad-id", "id", f"id {spec_id!r} must match {_SPEC_ID.pattern} and contain no '..' "
                                       "(it names the run directory and the git work branch)")
    elif spec_id != path.stem:
        c.add("info", "id-filename", "id", f"id {spec_id!r} differs from the file name {path.name!r}")


def _check_text(data: dict[str, Any], settings: dict[str, Any], c: _Collector) -> None:
    desc = data.get("description")
    minimum = int(settings["min_description_chars"])
    if isinstance(desc, str) and desc and len(desc.strip()) < minimum:
        c.add("warning", "short-description", "description",
              f"description has {len(desc.strip())} chars (< {minimum}); the planner relies on it")
    title = data.get("title")
    if isinstance(title, str) and title and title.strip() != title:
        c.add("info", "whitespace", "title", "title has leading or trailing whitespace")


def _symbols(data: dict[str, Any], key: str, c: _Collector) -> list[str | None]:
    """The list under ``key`` with non-symbol entries reported and mapped to None."""
    raw = data.get(key)
    if not isinstance(raw, list):
        return []
    out: list[str | None] = []
    for i, sym in enumerate(raw):
        where = f"{key}[{i}]"
        if not isinstance(sym, str):
            c.add("error", "wrong-type", where, f"symbol must be a string, got {type(sym).__name__}")
            out.append(None)
        elif not _DOTTED.match(sym):
            c.add("error", "bad-symbol", where, f"{sym!r} is not a dotted Python identifier (e.g. pkg.mod.name)")
            out.append(None)
        else:
            out.append(sym)
    return out


def _check_apis(data: dict[str, Any], c: _Collector) -> None:
    sources = _symbols(data, "source_api", c)
    targets = _symbols(data, "target_api", c)
    if sources and targets and len(sources) != len(targets):
        c.add("warning", "length-mismatch", "target_api",
              f"source_api has {len(sources)} entries but target_api has {len(targets)}; they are paired by "
              f"index, so entries past {min(len(sources), len(targets))} have no counterpart")
    first: dict[str, int] = {}
    for i, src in enumerate(sources):
        if src is None:
            continue
        dst = targets[i] if i < len(targets) else None
        if src in first:
            j = first[src]
            prev = targets[j] if j < len(targets) else None
            if prev != dst:
                c.add("error", "conflicting-source", f"source_api[{i}]",
                      f"{src!r} is listed at [{j}] -> {prev!r} and again at [{i}] -> {dst!r}")
            else:
                c.add("warning", "duplicate-source", f"source_api[{i}]", f"{src!r} is already listed at [{j}]")
        else:
            first[src] = i
        if dst is not None and dst == src:
            c.add("warning", "target-equals-source", f"target_api[{i}]", f"target {dst!r} is the same as its source")


def _template_error(rx: re.Pattern[str], template: str) -> str | None:
    """Why ``template`` is not a valid replacement for ``rx`` (bad escape, unknown group), else None."""
    compile_template = getattr(re, "_compile_template", None)
    if compile_template is None:  # private API; skip the check if a future Python drops it
        return None
    try:
        compile_template(rx, template)
    except (re.error, IndexError) as exc:
        return str(exc)
    return None


def _compile(rule: dict[str, Any], key: str, where: str, flags: int, c: _Collector) -> re.Pattern[str] | None:
    value = rule.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        c.add("error", "wrong-type", f"{where}.{key}", f"{key!r} must be a string")
        return None
    if not value:
        c.add("error", "empty-regex", f"{where}.{key}", f"{key!r} is empty and would match everywhere")
        return None
    try:
        return re.compile(value, flags)
    except re.error as exc:
        c.add("error", "bad-regex", f"{where}.{key}", f"invalid regex {value!r}: {exc}")
        return None


def _check_rule(i: int, rule: Any, c: _Collector) -> tuple[str, re.Pattern[str]] | None:
    """Validate one rule; returns (scope, compiled match) for line/import rules that compile."""
    where = f"rules[{i}]"
    if not isinstance(rule, dict):
        c.add("error", "wrong-type", where, f"rule must be an object, got {type(rule).__name__}")
        return None
    scope = rule.get("scope", "line")
    if not isinstance(scope, str) or scope not in SCOPE_NEEDS:
        c.add("error", "bad-scope", f"{where}.scope",
              f"scope {scope!r} is not one of {', '.join(sorted(SCOPE_NEEDS))}")
        return None
    for key in SCOPE_NEEDS[scope]:
        if key not in rule:
            c.add("error", "rule-missing-key", where, f"{scope} rule needs {key!r}")
    for key in sorted(set(rule) - RULE_KEYS):
        c.add("warning", "unknown-key", f"{where}.{key}", f"unknown rule key {key!r}")
    if scope == "keep" and ("match" in rule or "replace" in rule):
        c.add("warning", "ignored-key", where, "keep rules ignore 'match' and 'replace'")
    if not rule.get("note"):
        c.add("info", "no-note", where, "rule has no 'note'; notes explain edits in the plan and report")
    _compile(rule, "file_match", where, re.MULTILINE, c)
    rx = _compile(rule, "match", where, re.MULTILINE, c) if scope != "keep" else None
    replace = rule.get("replace")
    if rx is not None and "replace" in rule:
        if not isinstance(replace, str):
            c.add("error", "wrong-type", f"{where}.replace", "'replace' must be a string")
        elif (why := _template_error(rx, replace)) is not None:
            c.add("error", "bad-replace", f"{where}.replace", f"replace template is invalid for its match: {why}")
    return (scope, rx) if rx is not None and scope in ("line", "import") else None


def _check_rules(data: dict[str, Any], c: _Collector) -> None:
    rules = data.get("rules")
    if not isinstance(rules, list):
        return
    seen: dict[str, int] = {}
    compiled: list[re.Pattern[str]] = []
    for i, rule in enumerate(rules):
        key = json.dumps(rule, sort_keys=True, default=str)
        if key in seen:
            c.add("warning", "duplicate-rule", f"rules[{i}]", f"identical to rules[{seen[key]}]")
            continue
        seen[key] = i
        checked = _check_rule(i, rule, c)
        if checked is not None:
            compiled.append(checked[1])
    if not compiled:
        return
    sources = data.get("source_api") if isinstance(data.get("source_api"), list) else []
    for i, sym in enumerate(sources):
        if not (isinstance(sym, str) and _DOTTED.match(sym)):
            continue
        probes = (f"{sym}(", f"x = {sym}", f"import {sym}", f"from {sym.rpartition('.')[0] or sym} import x")
        if not any(rx.search(p) for rx in compiled for p in probes):
            c.add("info", "uncovered-source", f"source_api[{i}]",
                  f"no line/import rule matches {sym!r}; offline-rules plans will skip its sites")


def _check_queries(data: dict[str, Any], settings: dict[str, Any], c: _Collector) -> None:
    queries = data.get("queries")
    if queries is None:
        queries = []
    if not isinstance(queries, list):
        return
    minimum = int(settings["min_queries"])
    if len(queries) < minimum:
        c.add("warning", "few-queries", "queries",
              f"{len(queries)} retrieval queries (< {minimum}); retrieval falls back to planner-expanded ones")
    seen: dict[str, int] = {}
    for i, q in enumerate(queries):
        where = f"queries[{i}]"
        if not isinstance(q, str):
            c.add("error", "wrong-type", where, f"query must be a string, got {type(q).__name__}")
        elif not q.strip():
            c.add("error", "empty-query", where, "query is empty")
        elif q.strip().lower() in seen:
            c.add("warning", "duplicate-query", where, f"duplicate of queries[{seen[q.strip().lower()]}]")
        else:
            seen[q.strip().lower()] = i


def lint_data(data: Any, path: Path, settings: dict[str, Any]) -> list[Finding]:
    """All findings for an already-parsed spec document."""
    c = _Collector()
    if not isinstance(data, dict):
        c.add("error", "not-object", "$", f"spec must be a JSON object, got {type(data).__name__}")
        return c.items
    _check_structure(data, c)
    _check_id(data, path, c)
    _check_text(data, settings, c)
    _check_apis(data, c)
    _check_rules(data, c)
    _check_queries(data, settings, c)
    return c.items


def load_document(path: Path) -> tuple[Any, Finding | None]:
    """(parsed JSON, None) or (None, the finding explaining why it cannot be read)."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, Finding("error", "unreadable", "$", f"cannot read file: {exc}")
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, Finding("error", "bad-json", f"line {exc.lineno}", f"invalid JSON: {exc.msg}")


_PROBE = (
    "import importlib.util, json, sys\n"
    "out = {}\n"
    "for m in json.loads(sys.argv[1]):\n"
    "    try:\n"
    "        out[m] = importlib.util.find_spec(m) is not None\n"
    "    except (ImportError, ValueError):\n"
    "        out[m] = False\n"
    "print(json.dumps(out))\n"
)


def top_modules(data: Any, key: str) -> list[str]:
    """Distinct top-level modules of the valid symbols under ``key``."""
    if not isinstance(data, dict) or not isinstance(data.get(key), list):
        return []
    return list(dict.fromkeys(s.split(".")[0] for s in data[key] if isinstance(s, str) and _DOTTED.match(s)))


def probe_modules(python: Path, modules: list[str], timeout: float) -> dict[str, bool]:
    """Which ``modules`` ``python`` can locate; runs it isolated (-I), without a shell."""
    if not modules:
        return {}
    exe = python.expanduser()
    if not exe.is_file():
        raise ValueError(f"--python {python}: no such interpreter")
    try:
        proc = subprocess.run([str(exe), "-I", "-c", _PROBE, json.dumps(modules)], capture_output=True,
                              text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"--python {python}: module probe timed out after {timeout}s") from exc
    except OSError as exc:
        raise ValueError(f"--python {python}: cannot run interpreter: {exc}") from exc
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"--python {python}: probe failed (exit {proc.returncode})") from exc
    if not isinstance(result, dict):
        raise RuntimeError(f"--python {python}: probe printed no module map (exit {proc.returncode})")
    return {m: bool(result.get(m)) for m in modules}


def _import_findings(data: Any, found: dict[str, bool], python: Path) -> list[Finding]:
    out: list[Finding] = []
    for key, severity in (("target_api", "error"), ("source_api", "warning")):
        for mod in top_modules(data, key):
            if not found.get(mod, True):
                out.append(Finding(severity, "not-importable", key,
                                   f"module {mod!r} is not importable with {python}"))
    return out


def lint_paths(paths: list[Path], settings: dict[str, Any], python: Path | None = None) -> dict[str, Any]:
    """Lint every file; returns the JSON report (``ok`` is False when any error was found)."""
    docs = [(p, *load_document(p)) for p in paths]
    found: dict[str, bool] = {}
    if python is not None:
        modules = list(dict.fromkeys(m for _, d, err in docs if err is None
                                     for key in ("source_api", "target_api") for m in top_modules(d, key)))
        found = probe_modules(python, modules, float(settings["python_timeout_s"]))
    files = []
    for path, data, err in docs:
        findings = [err] if err else lint_data(data, path, settings)
        if python is not None and err is None:
            findings += _import_findings(data, found, python)
        files.append(_file_report(path, data, findings))
    totals = {s: sum(f[f"n_{s}s"] for f in files) for s in SEVERITIES}
    return {"n_files": len(files), "n_errors": totals["error"], "n_warnings": totals["warning"],
            "n_infos": totals["info"], "ok": totals["error"] == 0,
            **({"modules": found} if python is not None else {}), "files": files}


def _file_report(path: Path, data: Any, findings: list[Finding]) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    order = {s: i for i, s in enumerate(SEVERITIES)}
    findings = sorted(findings, key=lambda f: order[f.severity])
    spec_id = data.get("id") if isinstance(data, dict) and isinstance(data.get("id"), str) else None
    return {"path": str(path), "spec_id": spec_id,
            **{f"n_{s}s": sum(f.severity == s for f in findings) for s in SEVERITIES},
            "findings": [{**asdict(f), "message": redact(f.message)} for f in findings]}


def render_text(report: dict[str, Any]) -> str:
    """Compiler-style listing: ``path: severity code at where: message``, then a summary line."""
    lines = [f"{f['path']}: {x['severity']} {x['code']} at {x['where']}: {x['message']}"
             for f in report["files"] for x in f["findings"]]
    lines.append(f"{report['n_files']} file(s): {report['n_errors']} error(s), "
                 f"{report['n_warnings']} warning(s), {report['n_infos']} info")
    return "\n".join(lines)


def cmd_spec_lint(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    settings = feature_config(_config(args), "spec-lint", DEFAULTS)
    if args.min_description is not None:
        settings["min_description_chars"] = args.min_description
    if args.timeout is not None:
        settings["python_timeout_s"] = args.timeout
    report = lint_paths(expand_inputs(args.specs), settings, args.python)
    if not args.info:
        for f in report["files"]:
            f["findings"] = [x for x in f["findings"] if x["severity"] != "info"]
    if args.format == "text":
        print(render_text(report))
    else:
        _emit(report)
    failed = report["n_errors"] > 0 or (args.strict and report["n_warnings"] > 0)
    return 1 if failed else 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-lint", help="lint MigrationSpec JSON files (exit 1 on errors)",
                       description="Static checks for MigrationSpec JSON files: required fields, id, symbols, "
                                   "source/target alignment, rule regexes and templates, queries.")
    p.add_argument("specs", nargs="+", metavar="SPEC", help="spec file, directory of *.json, or glob pattern")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--python", type=Path, default=None, metavar="PATH",
                   help="interpreter in which the source/target top-level modules must be importable")
    p.add_argument("--timeout", type=float, default=None, help="seconds for the --python probe (default 20)")
    p.add_argument("--min-description", type=int, default=None, help="minimum description length (default 40)")
    p.add_argument("--strict", action="store_true", help="exit 1 on warnings too")
    p.add_argument("--no-info", dest="info", action="store_false", help="hide info-level findings in the output")
    p.add_argument("--format", choices=("json", "text"), default="json", help="output format (default json)")
    p.set_defaults(func=cmd_spec_lint)
