"""Generate a human migration guide from one or more MigrationSpec files.

A spec is written for the planner; the people who review the PR and the teams who own the
code need a guide. ``spec-docs`` renders one, in Markdown (default) or self-contained HTML:

* **overview**        the opening sentences of the description, the spec id and its counts;
* **reviewer notes**  the description's caveats (semantic differences, things to check by hand),
                      one bullet each (numbered ``(1) ... (2) ...`` items are split);
* **symbol mapping**  the index-aligned ``source_api -> target_api`` table with the kind of change
                      (rename, module move, ...);
* **rewrite rules**   every rule with its pattern, replacement and note, plus a worked example:
                      a real changed line from ``--run`` when one fires the rule, else a line
                      synthesised from the spec's own symbols and run through the rule;
                      files pinned by ``scope="keep"`` rules are listed separately;
* **retrieval queries** what the index is searched with;
* **from the run**    with ``--run <run dir>``: the run's outcome counts, real before/after hunks
                      from its ``diff.patch`` and planned edits of batches that were not kept
                      (from ``plan.json``), attached to the spec the run used.

Usage::

    ariadne spec-docs specs/requests-to-httpx.json
    ariadne spec-docs specs/requests-to-httpx.json --run runs/offline-migrate-final --format html --out guide.html
    ariadne spec-docs specs/six-removal.json specs/mock-to-unittest-mock.json --out py3-guide.md

The guide goes to stdout, or to ``--out`` (then a JSON receipt is printed). Repo and spec text
passes through ``guard.policy.redact``. The command only reads the specs and the run.

Config (``features.spec-docs``, all optional): ``max_examples`` (6), ``max_hunk_lines`` (40),
``overview_sentences`` (3).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import redact_str as _red

FEATURE = {
    "name": "spec-docs",
    "summary": "human migration guide (Markdown/HTML) from specs: overview, symbol table, rule examples, "
               "queries, reviewer notes, real before/after hunks from a run",
    "commands": ["spec-docs"],
}

DEFAULTS: dict[str, Any] = {"max_examples": 6, "max_hunk_lines": 40, "overview_sentences": 3}
_NOTE_WORDS = re.compile(
    r"\b(review|must|may|might|should|careful|beware|semantic|differen\w*|no longer|instead|breaking|caveat|"
    r"warning|by hand|manual\w*|check|risk|unlike|not|never|only|except|deprecated|raise[sd]?)\b", re.I)
_NUMBERED = re.compile(r"\s*\((\d+)\)\s+")
_HUNK = re.compile(r"^@@[^\n]*@@[^\n]*$", re.MULTILINE)
_FILE_HEADER = re.compile(r"^diff --git a/(\S+) b/", re.MULTILINE)


@dataclass
class RunInfo:
    """What a run directory contributes to a guide."""
    name: str
    spec_id: str | None
    counts: dict[str, Any] = field(default_factory=dict)
    hunks: list[tuple[str, str]] = field(default_factory=list)        # (path, hunk text)
    unkept: list[dict[str, Any]] = field(default_factory=list)       # plan edits of batches not kept
    changed_lines: list[tuple[str, str]] = field(default_factory=list)  # (old line, new line) pairs


def _code(text: Any) -> str:
    return "`" + str(text).replace("`", "'") + "`"


def split_description(text: str, n_overview: int) -> tuple[list[str], list[str]]:
    """(overview sentences, reviewer notes) from a spec description."""
    from ariadne.features.spec_diff import sentences

    sents = sentences(text)
    overview = sents[:n_overview]
    notes: list[str] = []
    for s in sents[n_overview:]:
        pieces = [p.strip() for p in _NUMBERED.split(s)]
        if len(pieces) > 1:  # "Intro: (1) a. (2) b." -> intro, then one note per numbered item
            head, items = pieces[0], pieces[2::2]
            notes.extend([head] if head else [])
            notes.extend(f"({n}) {item}" for n, item in zip(pieces[1::2], items))
        elif _NOTE_WORDS.search(s):
            notes.append(s)
    return overview, notes


def change_kind(src: str, dst: str) -> str:
    """How a source symbol relates to its target: module change, rename or move."""
    s, d = src.split("."), dst.split(".")
    if s[0] != d[0]:
        return "module change" if s[-1] == d[-1] else "replaced"
    if s[-1] != d[-1]:
        return "renamed" if s[:-1] == d[:-1] else "renamed and moved"
    return "moved" if s != d else "same"


def mapping_rows(spec: dict[str, Any]) -> list[list[str]]:
    rows = [[_code(s), _code(t), change_kind(str(s), str(t))]
            for s, t in zip(spec["source_api"], spec["target_api"])]
    n = min(len(spec["source_api"]), len(spec["target_api"]))
    rows += [[_code(s), "(unpaired)", "review"] for s in spec["source_api"][n:]]
    rows += [["(unpaired)", _code(t), "review"] for t in spec["target_api"][n:]]
    return rows


def sample_lines(spec: dict[str, Any]) -> list[str]:
    """Code lines built from the spec's source symbols, for synthesised rule examples."""
    out: list[str] = []
    for sym in map(str, spec["source_api"]):
        parts = sym.split(".")
        parent, leaf = ".".join(parts[:-1]), parts[-1]
        out += [f"result = {sym}(value)", f"result = {sym}()", f"except {sym}:", f"handler = {sym}",
                f"class Thing({sym}):"]
        if parent:
            out += [f"from {parent} import {leaf}", f"from {parent} import {leaf} as alias",
                    f"result = {leaf}(value)", f"except {leaf}:"]
        out += [f"import {'.'.join(parts[:i])}" for i in range(1, len(parts))] or [f"import {sym}"]
    return list(dict.fromkeys(out))


def rule_example(rule: dict[str, Any], samples: list[tuple[str, str]], synthetic: list[str]) -> tuple[str, str, str] | None:
    """(before, after, origin) for a line/import rule: a real run line first, else a synthesised one."""
    from ariadne.plan.planner import _apply_rules

    try:
        rx = re.compile(str(rule["match"]), re.MULTILINE)
    except (re.error, KeyError):
        return None
    for origin, candidates in (("from the run", [old for old, _ in samples]), ("synthesised", synthetic)):
        for before in candidates:
            try:
                after, notes = _apply_rules([(rx, str(rule.get("replace", "")), "x")], before)
            except ValueError:
                return None
            if notes and after != before:
                return before, after, origin
    return None


def rule_blocks(spec: dict[str, Any], run: RunInfo | None, max_examples: int) -> list[tuple[Any, ...]]:
    rules = [r for r in spec.get("rules") or [] if isinstance(r, dict)]
    keep = [r for r in rules if r.get("scope") == "keep"]
    active = [r for r in rules if r.get("scope") != "keep"]
    blocks: list[tuple[Any, ...]] = [("h", 3, f"Rewrite rules ({len(active)})")]
    if not active:
        blocks.append(("p", "No mechanical rules: every site is planned by the LLM planner or skipped offline."))
    rows = [[str(i + 1), r.get("scope", "line"), _code(r.get("match", "")), _code(r.get("replace", "")),
             _code(r["file_match"]) if r.get("file_match") else "", str(r.get("note", ""))]
            for i, r in enumerate(active)]
    if rows:
        blocks.append(("table", ["#", "scope", "match", "replace", "files", "note"], rows))
    synthetic = sample_lines(spec)
    samples = run.changed_lines if run else []
    shown = 0
    for i, r in enumerate(active):
        if shown >= max_examples:
            break
        if r.get("scope", "line") not in ("line", "import"):
            continue
        ex = rule_example(r, samples, synthetic)
        if ex:
            shown += 1
            blocks += [("p", f"Rule {i + 1} example ({ex[2]}): {r.get('note') or ''}".rstrip(": ")),
                       ("code", "diff", f"- {ex[0]}\n+ {ex[1]}")]
    if keep:
        blocks += [("h", 3, "Files that stay on the source API"),
                   ("ul", [f"files matching {_code(r.get('file_match', ''))}: {r.get('note', '')}" for r in keep])]
    return blocks


def _hunks(diff: str, max_lines: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    heads = list(_FILE_HEADER.finditer(diff))
    for k, head in enumerate(heads):
        section = diff[head.start(): heads[k + 1].start() if k + 1 < len(heads) else len(diff)]
        marks = list(_HUNK.finditer(section))
        for j, m in enumerate(marks):
            body = section[m.start(): marks[j + 1].start() if j + 1 < len(marks) else len(section)].rstrip("\n")
            lines = body.split("\n")
            extra = len(lines) - max_lines
            shown = lines[:max_lines] + ([f"... ({extra} more lines)"] if extra > 0 else [])
            out.append((head.group(1), "\n".join(shown)))
    return out


def _changed_pairs(hunk: str) -> list[tuple[str, str]]:
    """(removed line, added line) pairs at the same offset within each -/+ run of a hunk."""
    pairs: list[tuple[str, str]] = []
    minus: list[str] = []
    plus: list[str] = []
    for line in hunk.split("\n") + [" "]:
        if line.startswith("-"):
            if plus:
                pairs += list(zip(minus, plus))
                minus, plus = [], []
            minus.append(line[1:])
        elif line.startswith("+"):
            plus.append(line[1:])
        else:
            pairs += list(zip(minus, plus))
            minus, plus = [], []
    return [(a.strip(), b.strip()) for a, b in pairs if a.strip() and a.strip() != b.strip()]


def load_run(run_dir: Path, max_lines: int) -> RunInfo:
    """Outcome counts, diff hunks and not-kept planned edits of a run directory."""
    d = run_dir.expanduser()
    if not d.is_dir():
        raise ValueError(f"run directory not found: {d}")
    plan_p, diff_p, summary_p = d / "plan.json", d / "diff.patch", d / "summary.json"
    if not (plan_p.is_file() or diff_p.is_file()):
        raise ValueError(f"{d} has neither plan.json nor diff.patch; is it an ariadne run directory?")
    try:
        plan = json.loads(plan_p.read_text(encoding="utf-8")) if plan_p.is_file() else {}
        summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}
    except json.JSONDecodeError as e:
        raise ValueError(f"{d}: unreadable run artifact: {e}") from e
    plan = plan if isinstance(plan, dict) else {}
    summary = summary if isinstance(summary, dict) else {}
    spec = plan.get("spec") if isinstance(plan.get("spec"), dict) else {}
    spec_id = spec.get("id") or summary.get("spec")
    info = RunInfo(name=d.name, spec_id=str(spec_id) if spec_id else None)
    batches = [b for b in plan.get("batches") or [] if isinstance(b, dict)]
    statuses: dict[str, int] = {}
    for b in batches:
        status = str(b.get("status", "?"))
        statuses[status] = statuses.get(status, 0) + 1
        if b.get("status") != "kept":
            info.unkept += [{"batch": b.get("id"), "status": b.get("status"), **e}
                            for e in b.get("edits") or [] if isinstance(e, dict)]
    info.counts = {"planner": plan.get("planner") or summary.get("planner"), "n_sites": summary.get("n_sites"),
                   "n_batches": len(batches) or summary.get("n_batches"), "batches_by_status": statuses}
    diff = diff_p.read_text(encoding="utf-8", errors="replace") if diff_p.is_file() else ""
    info.hunks = _hunks(diff, max_lines)
    full = _hunks(diff, 10**9)
    edits_pairs = [(o.strip(), n.strip()) for e in info.unkept
                   for o, n in zip(str(e.get("old_text", "")).split("\n"), str(e.get("new_text", "")).split("\n"))
                   if o.strip() and o.strip() != n.strip()]
    info.changed_lines = [p for _, h in full for p in _changed_pairs(h)] + edits_pairs
    return info


def run_blocks(run: RunInfo, settings: dict[str, Any]) -> list[tuple[Any, ...]]:
    c = run.counts
    by_status = ", ".join(f"{n} {s}" for s, n in sorted(c.get("batches_by_status", {}).items())) or "none"
    blocks: list[tuple[Any, ...]] = [
        ("h", 3, f"From run {_code(run.name)}"),
        ("p", f"Planner {_code(c.get('planner') or '?')}; {c.get('n_sites') or 0} site(s); "
              f"{c.get('n_batches') or 0} batch(es): {by_status}."),
    ]
    limit = int(settings["max_examples"])
    if run.hunks:
        blocks.append(("p", f"Applied changes ({len(run.hunks)} hunk(s) in diff.patch"
                            + (f", first {limit} shown" if len(run.hunks) > limit else "") + "):"))
        for path, hunk in run.hunks[:limit]:
            blocks += [("p", _code(path)), ("code", "diff", hunk)]
    else:
        blocks.append(("p", "The run's diff.patch holds no applied change."))
    if run.unkept:
        blocks.append(("p", f"Planned but not kept ({len(run.unkept)} edit(s) of rolled-back or skipped batches"
                            + (f", first {limit} shown" if len(run.unkept) > limit else "") + "):"))
        for e in run.unkept[:limit]:
            blocks += [("p", f"{_code(e.get('path'))} lines {e.get('start_line')}-{e.get('end_line')}, "
                             f"batch {e.get('batch')} ({e.get('status')}): {e.get('rationale', '')}"),
                       ("code", "diff", "\n".join([f"-{ln}" for ln in str(e.get("old_text", "")).split("\n")]
                                                  + [f"+{ln}" for ln in str(e.get("new_text", "")).split("\n")]))]
    return blocks


def spec_blocks(spec: dict[str, Any], run: RunInfo | None, settings: dict[str, Any], level: int) -> list[tuple[Any, ...]]:
    overview, notes = split_description(str(spec["description"]), int(settings["overview_sentences"]))
    rules = [r for r in spec.get("rules") or [] if isinstance(r, dict)]
    blocks: list[tuple[Any, ...]] = [
        ("h", level, str(spec["title"])),
        ("p", f"Spec {_code(spec['id'])}: {len(spec['source_api'])} symbol(s), {len(rules)} rule(s), "
              f"{len(spec.get('queries') or [])} retrieval query(ies)."),
        ("h", level + 1, "Overview"),
        *[("p", s) for s in overview],
        ("h", level + 1, "Reviewer notes"),
        ("ul", notes) if notes else ("p", "The description lists no caveats; review every changed site."),
        ("h", level + 1, "Symbol mapping"),
        ("table", ["source", "target", "change"], mapping_rows(spec)),
        ("h", level + 1, "How the offline planner rewrites code"),
        *rule_blocks(spec, run, int(settings["max_examples"])),
        ("h", level + 1, "Retrieval queries"),
        ("ul", [_code(q) for q in spec.get("queries") or []]) if spec.get("queries")
        else ("p", "None: the planner derives queries from the symbols."),
    ]
    if run is not None:
        blocks += run_blocks(run, settings)
    return blocks


def build_guide(specs: list[dict[str, Any]], run: RunInfo | None, settings: dict[str, Any]) -> tuple[str, list[tuple[Any, ...]], list[str]]:
    """(title, blocks, warnings) of the whole guide."""
    warnings: list[str] = []
    owner = next((s["id"] for s in specs if run and s["id"] == run.spec_id), None)
    if run and owner is None:
        warnings.append(f"run {run.name} used spec {run.spec_id!r}, which is not among the inputs; "
                        "its examples are shown in a section of their own")
    if len(specs) == 1:
        title = f"Migration guide: {specs[0]['title']}"
        blocks = spec_blocks(specs[0], run if owner else None, settings, 1)
        blocks[0] = ("h", 1, title)
    else:
        title = "Migration guide: " + ", ".join(s["id"] for s in specs)
        blocks = [("h", 1, title), ("p", "This guide covers several migrations:"),
                  ("ul", [f"{_code(s['id'])}: {s['title']}" for s in specs])]
        for s in specs:
            blocks += spec_blocks(s, run if owner == s["id"] else None, settings, 2)
    if run and owner is None:
        blocks += run_blocks(run, settings)
    return title, blocks, warnings


def load_specs(paths: list[Path]) -> list[dict[str, Any]]:
    from ariadne.features.spec_diff import load_raw, redact_obj

    return [redact_obj(load_raw(p)) for p in paths]


def cmd_spec_docs(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._spec_docs_render import render_html, render_markdown

    settings = feature_config(_config(args), "spec-docs", DEFAULTS)
    if args.max_examples is not None:
        settings["max_examples"] = args.max_examples
    specs = load_specs(args.specs)
    run = load_run(args.run, int(settings["max_hunk_lines"])) if args.run else None
    if run:
        run.hunks = [(p, _red(h)) for p, h in run.hunks]
        run.changed_lines = [(_red(a), _red(b)) for a, b in run.changed_lines]
        run.unkept = [{k: _red(v) if isinstance(v, str) else v for k, v in e.items()} for e in run.unkept]
    title, blocks, warnings = build_guide(specs, run, settings)
    text = render_html(blocks, title) if args.format == "html" else render_markdown(blocks)
    if args.out is None:
        print(text, end="")
        for w in warnings:
            print(f"ariadne spec-docs: warning: {w}", file=sys.stderr)
        return 0
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    _emit({"written": str(out), "format": args.format, "title": title, "n_specs": len(specs),
           "run": run.name if run else None, "bytes": len(text.encode()), "warnings": warnings})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-docs", help="generate a human migration guide (Markdown or HTML) from specs",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("specs", nargs="+", type=Path, metavar="SPEC", help="spec JSON file(s)")
    p.add_argument("--run", type=Path, default=None, help="run directory: add real before/after hunks from it")
    p.add_argument("--format", choices=("md", "html"), default="md", help="guide format (default md)")
    p.add_argument("--out", type=Path, default=None, help="write the guide here (default: stdout)")
    p.add_argument("--max-examples", type=int, default=None, help="examples per section (default 6)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_spec_docs)
