"""Unit-test a spec's offline rewrite rules against before/after example cases.

A spec's ``rules`` are regexes; the only way to know they do what their notes claim is to run
them. ``spec-test`` runs each case's ``before`` text through the same rule engine the offline
planner uses (``ariadne.plan.planner``) and compares the result with the case's ``after``:

* ``--engine planner`` (default) writes the case to a scratch repo, makes every non-blank line
  a site and asks ``Planner(mode="offline-rules").edits_for_batch`` for the batch's edits: line
  rules, import rewrites (``scope="import"`` rules or the module rename derived from the
  pairs), added target imports, ``scope="file"`` rules, ``scope="keep"`` pins and the
  "no edit that breaks parsing" check, exactly as a real run would plan them;
* ``--engine rules`` applies the rules alone, in spec order: keep rules (a match leaves the
  case unchanged), import rules to import statements, line rules to every other line, then
  file rules whose ``file_match`` matches the case path. Useful for testing one regex.

A case whose ``after`` equals its ``before`` is a negative test: no rule may change it.

Cases file: a JSON list of ``{"before", "after", "name"?, "path"?}`` objects (or
``{"cases": [...]}``), or a Markdown file with fenced pairs; the info string must contain
``before`` / ``after`` and may name the case path (the latest heading names the case)::

    ## requests.get becomes httpx.get
    ```python before path=app/client.py
    r = requests.get(url)
    ```
    ```python after
    r = httpx.get(url)
    ```

``--self`` also checks rule coverage: every rule must fire on (keep rules: match) at least one
case's ``before`` text (coverage is always reported, ``--self`` makes a gap a failure).

Usage::

    ariadne spec-test specs/requests-to-httpx.json cases.md
    ariadne spec-test specs/six-removal.json cases.json --engine rules --self --format text

Exit 0 all cases pass, 1 a case failed (or, with ``--self``, a rule matched no case), 2 bad
input. Nothing outside a private temporary directory is written. Output text is redacted.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ariadne.core.types import MigrationSpec

FEATURE = {
    "name": "spec-test",
    "summary": "unit-test a spec's offline rewrite rules against before/after cases (JSON or Markdown), rule coverage",
    "commands": ["spec-test"],
}

ENGINES = ("planner", "rules")
DEFAULT_PATH = "case.py"
_FENCE = re.compile(r"^```[ \t]*([^\n`]*)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)


@dataclass
class Case:
    """One example: ``before`` must become ``after`` (both dedented)."""
    name: str
    before: str
    after: str
    path: str = DEFAULT_PATH


@dataclass
class IndexedRule:
    """A spec rule compiled for the planner's engine, with its index in ``spec.rules``."""
    index: int
    scope: str
    rx: re.Pattern[str] | None
    template: str
    note: str
    path_rx: re.Pattern[str] | None = None


@dataclass
class Outcome:
    text: str
    fired: set[int] = field(default_factory=set)
    kept: bool = False


def _case(name: str, before: Any, after: Any, path: Any) -> Case:
    if not isinstance(before, str) or not isinstance(after, str):
        raise ValueError(f"case {name!r}: 'before' and 'after' must be strings")
    if not before.strip():
        raise ValueError(f"case {name!r}: 'before' is empty")
    rel = str(path or DEFAULT_PATH)
    if rel.startswith("/") or ".." in Path(rel).parts:
        raise ValueError(f"case {name!r}: path {rel!r} must be relative and stay inside the scratch repo")
    return Case(name, textwrap.dedent(before).strip("\n"), textwrap.dedent(after).strip("\n"), rel)


def parse_json_cases(data: Any) -> list[Case]:
    items = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("a JSON cases file must be a list of {before, after} objects or {\"cases\": [...]}")
    out = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"case #{i} is not an object")
        out.append(_case(str(item.get("name") or f"case-{i + 1}"), item.get("before"), item.get("after"),
                         item.get("path")))
    return out


def parse_markdown_cases(text: str) -> list[Case]:
    """Fenced ``before``/``after`` pairs; the latest heading (else ``case-N``) names each case."""
    headings = [(m.start(), m.group(1)) for m in _HEADING.finditer(text)]
    out: list[Case] = []
    pending: tuple[str, str, str | None, int] | None = None
    for m in _FENCE.finditer(text):
        words = m.group(1).split()
        line = text.count("\n", 0, m.start()) + 1
        path = next((w.split("=", 1)[1] for w in words if w.startswith("path=")), None)
        if "before" in words:
            if pending:
                raise ValueError(f"line {pending[3]}: 'before' block has no 'after' block")
            title = next((h for pos, h in reversed(headings) if pos < m.start()), None)
            pending = (title or f"case-{len(out) + 1}", m.group(2), path, line)
        elif "after" in words:
            if not pending:
                raise ValueError(f"line {line}: 'after' block without a preceding 'before' block")
            name, before, before_path, _ = pending
            out.append(_case(name, before, m.group(2), before_path or path))
            pending = None
    if pending:
        raise ValueError(f"line {pending[3]}: 'before' block has no 'after' block")
    return out


def load_cases(path: Path) -> list[Case]:
    p = path.expanduser()
    if not p.is_file():
        raise ValueError(f"cases file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        try:
            cases = parse_json_cases(json.loads(text))
        except json.JSONDecodeError as e:
            raise ValueError(f"{p} is not valid JSON: {e}") from e
    else:
        cases = parse_markdown_cases(text)
    if not cases:
        raise ValueError(f"{p} holds no cases")
    return cases


def compile_indexed(spec: MigrationSpec) -> list[IndexedRule]:
    """Every rule of ``spec`` compiled as the planner compiles it (same validation errors)."""
    from ariadne.plan.planner import _compile_rules, _file_rules, _keep_rules

    _compile_rules(spec)  # each raises exactly what a run would raise on a broken rule
    _file_rules(spec)
    _keep_rules(spec)
    out: list[IndexedRule] = []
    for i, r in enumerate(spec.rules):
        scope = r.get("scope", "line")
        note = str(r.get("note", ""))
        if scope == "keep":
            out.append(IndexedRule(i, scope, None, "", note, re.compile(r["file_match"], re.MULTILINE)))
        elif scope == "file":
            out.append(IndexedRule(i, scope, re.compile(r["match"], re.MULTILINE), str(r["replace"]), note,
                                   re.compile(r["file_match"])))
        else:
            out.append(IndexedRule(i, scope, re.compile(r["match"], re.MULTILINE), str(r["replace"]), note))
    return out


def _fire(rules: list[IndexedRule], text: str, fired: set[int]) -> str:
    """Apply ``rules`` in order with the planner's ``_apply_rules``, recording which fired."""
    from ariadne.plan.planner import _apply_rules

    for r in rules:
        if r.rx is None:
            continue
        text, notes = _apply_rules([(r.rx, r.template, r.note)], text)
        if notes:
            fired.add(r.index)
    return text


def run_rules(rules: list[IndexedRule], case: Case) -> Outcome:
    """The rules-only engine (see the module docstring)."""
    from ariadne.plan.planner import _import_spans

    keep = [r.index for r in rules if r.scope == "keep" and r.path_rx and r.path_rx.search(case.before)]
    if keep:
        return Outcome(case.before, set(keep), kept=True)
    fired: set[int] = set()
    lines = case.before.split("\n")
    spans = _import_spans(lines) if case.path.endswith(".py") else []
    starts = {a: b for a, b in spans}
    line_rules = [r for r in rules if r.scope == "line"]
    import_rules = [r for r in rules if r.scope == "import"]
    out: list[str] = []
    i = 0
    while i < len(lines):
        if i in starts:
            end = starts[i]
            out.append(_fire(import_rules, "\n".join(lines[i : end + 1]), fired))
            i = end + 1
        else:
            out.append(_fire(line_rules, lines[i], fired))
            i += 1
    file_rules = [r for r in rules if r.scope == "file" and r.path_rx and r.path_rx.search(case.path)]
    return Outcome(_fire(file_rules, "\n".join(out), fired), fired)


def run_planner(spec: MigrationSpec, case: Case) -> Outcome:
    """Plan the case as a one-file repo with the offline planner and apply its edits."""
    from ariadne.core.types import Batch, Site
    from ariadne.plan.planner import MODE_OFFLINE, Planner, _apply_edits_in_memory

    with tempfile.TemporaryDirectory(prefix="ariadne-spec-test-") as tmp:
        repo = Path(tmp)
        target = repo / case.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(case.before + "\n", encoding="utf-8")
        lines = (case.before + "\n").split("\n")
        sites = {}
        for n, text in enumerate(lines, start=1):
            if text.strip():
                sid = f"{case.path}::<case>::1#{n}"
                sites[sid] = Site(id=sid, chunk_id=f"{case.path}::<case>::1", path=case.path, line=n, snippet=text)
        batch = Batch(id="b01", risk="low", site_ids=list(sites))
        edits = Planner({}, mode=MODE_OFFLINE).edits_for_batch(batch, sites, repo, spec)
        kept = bool(sites) and all(s.skip_reason.startswith("kept on the source API") for s in sites.values())
    return Outcome("\n".join(_apply_edits_in_memory(lines, edits)).rstrip("\n"), kept=kept)


def _norm(text: str) -> list[str]:
    return [ln.rstrip() for ln in text.strip("\n").split("\n")]


def check_case(spec: MigrationSpec, rules: list[IndexedRule], case: Case, engine: str) -> dict[str, Any]:
    """One case's verdict: pass/fail, the rules that fired (rules engine) and a diff on failure."""
    by_rules = run_rules(rules, case)
    outcome = by_rules if engine == "rules" else run_planner(spec, case)
    expected, actual = _norm(case.after), _norm(outcome.text)
    passed = expected == actual
    diff = [] if passed else list(difflib.unified_diff(expected, actual, "expected", "actual", lineterm=""))
    return {"name": case.name, "path": case.path, "passed": passed, "kept": outcome.kept,
            "negative": _norm(case.before) == expected, "rules_fired": sorted(by_rules.fired), "diff": diff}


def coverage(rules: list[IndexedRule], results: list[dict[str, Any]]) -> dict[str, Any]:
    fired = {i for r in results for i in r["rules_fired"]}
    unmatched = [{"index": r.index, "scope": r.scope, "note": r.note,
                  "match": r.rx.pattern if r.rx else (r.path_rx.pattern if r.path_rx else "")}
                 for r in rules if r.index not in fired]
    return {"n_rules": len(rules), "n_matched": len(rules) - len(unmatched), "unmatched": unmatched}


def run_cases(spec: MigrationSpec, cases: list[Case], engine: str = "planner") -> dict[str, Any]:
    """Run every case; the report ``spec-test`` prints."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(ENGINES)}")
    rules = compile_indexed(spec)
    results = [check_case(spec, rules, c, engine) for c in cases]
    n_failed = sum(not r["passed"] for r in results)
    return {"spec": spec.id, "engine": engine, "n_cases": len(results), "n_passed": len(results) - n_failed,
            "n_failed": n_failed, "results": results, "coverage": coverage(rules, results)}


def render_text(report: dict[str, Any]) -> str:
    out = []
    for r in report["results"]:
        out.append(f"{'PASS' if r['passed'] else 'FAIL'}  {r['name']}  ({r['path']}"
                   f"{', kept on source' if r['kept'] else ''})")
        out.extend(f"    {ln}" for ln in r["diff"])
    cov = report["coverage"]
    out.append(f"{report['n_passed']}/{report['n_cases']} case(s) passed ({report['engine']} engine); "
               f"rule coverage {cov['n_matched']}/{cov['n_rules']}")
    out.extend(f"  rule #{u['index']} [{u['scope']}] matched no case: {u['note'] or u['match']}"
               for u in cov["unmatched"])
    return "\n".join(out) + "\n"


def cmd_spec_test(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit
    from ariadne.features.spec_diff import redact_obj
    from ariadne.pipeline import load_spec

    spec = load_spec(args.spec)
    report = run_cases(spec, load_cases(args.cases), args.engine)
    gaps = bool(report["coverage"]["unmatched"]) and args.self_check
    report = redact_obj({**report, "cases": str(args.cases), "self_check": args.self_check,
                         "ok": report["n_failed"] == 0 and not gaps})
    if args.format == "text":
        print(render_text(report), end="")
    else:
        _emit(report)
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("spec-test", help="unit-test a spec's offline rules against before/after cases",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", type=Path, help="MigrationSpec JSON")
    p.add_argument("cases", type=Path, help="cases: JSON list of {before, after} or Markdown with before/after fences")
    p.add_argument("--engine", choices=ENGINES, default="planner",
                   help="planner: full offline planner on a scratch repo (default); rules: the rules alone")
    p.add_argument("--self", dest="self_check", action="store_true",
                   help="also fail when a rule matches no case (rule coverage)")
    p.add_argument("--format", choices=("json", "text"), default="json", help="output format (default json)")
    p.set_defaults(func=cmd_spec_test)
