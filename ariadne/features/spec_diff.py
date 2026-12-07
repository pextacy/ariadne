"""Semantic diff of two MigrationSpec files.

A plain ``diff`` of two spec JSON files is noisy: reordering ``source_api``/``target_api``
entries, re-wrapping the description or moving a rule shows up as a wall of changes, while a
single retargeted symbol hides inside an index-aligned list. ``spec-diff`` compares what the
specs *mean*:

* **metadata**     ``id``, ``title`` and any extra top-level keys that changed;
* **description**  changed or not, sizes, and a sentence-level unified diff;
* **pairs**        index-aligned ``source_api -> target_api`` pairs keyed by source symbol:
                   added, removed and changed (same source, different target), plus entries
                   left without a partner when a spec's two lists differ in length;
* **rules**        keyed by ``(scope, match, file_match)``: added, removed, changed
                   (``replace``/``note``/other fields) and whether the common rules were
                   reordered (rules apply in order, so order is behaviour);
* **queries**      added and removed retrieval queries.

Usage::

    ariadne spec-diff specs/old.json specs/new.json
    ariadne spec-diff a.json b.json --format md
    ariadne spec-diff a.json b.json --exit-code      # exit 1 when the specs differ

Both files must load with ``pipeline.load_spec`` (exit 2 otherwise). Output is JSON by default
(``--format md`` for a review-ready Markdown summary). Exit 0, or 1 with ``--exit-code`` when
any difference is found. Spec text in the output passes through ``guard.policy.redact``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "spec-diff",
    "summary": "semantic diff of two MigrationSpec files: symbol pairs, rules, queries, description, metadata",
    "commands": ["spec-diff"],
}

CORE_KEYS: frozenset[str] = frozenset({"id", "title", "description", "source_api", "target_api", "rules", "queries"})
_SENTENCE_END = re.compile(r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\betc\.)(?<!\bvs\.)(?<=[.!?])\s+(?=[A-Z(\"'])")


def load_raw(path: Path) -> dict[str, Any]:
    """The spec's JSON object, after ``load_spec`` has validated it (raises on a broken spec)."""
    from ariadne.pipeline import load_spec

    load_spec(path)
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))


def redact_obj(obj: Any) -> Any:
    """``obj`` with every string passed through the secret redactor."""
    from ariadne.guard.policy import redact

    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, list):
        return [redact_obj(v) for v in obj]
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    return obj


def pair_map(spec: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(source -> targets in order, unpaired entries) from index-aligned source_api/target_api."""
    sources, targets = list(spec.get("source_api") or []), list(spec.get("target_api") or [])
    out: dict[str, list[str]] = {}
    for src, dst in zip(sources, targets):
        out.setdefault(str(src), []).append(str(dst))
    n = min(len(sources), len(targets))
    return out, {"source_api": [str(s) for s in sources[n:]], "target_api": [str(t) for t in targets[n:]]}


def diff_pairs(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Added / removed / changed symbol pairs, keyed by source symbol."""
    a, a_extra = pair_map(old)
    b, b_extra = pair_map(new)
    added = [{"source": s, "target": t} for s in b if s not in a for t in b[s]]
    removed = [{"source": s, "target": t} for s in a if s not in b for t in a[s]]
    changed = [{"source": s, "old": a[s], "new": b[s]} for s in a if s in b and a[s] != b[s]]
    unpaired = {"old": a_extra, "new": b_extra} if a_extra != b_extra else {}
    return {"added": added, "removed": removed, "changed": changed, "unpaired": unpaired,
            "n_old": sum(map(len, a.values())), "n_new": sum(map(len, b.values()))}


def rule_key(rule: Any) -> tuple[str, str, str]:
    """Identity of a rule: (scope, match, file_match); a non-object rule is keyed by its JSON."""
    if not isinstance(rule, dict):
        return ("invalid", json.dumps(rule, sort_keys=True), "")
    return (str(rule.get("scope", "line")), str(rule.get("match", "")), str(rule.get("file_match", "")))


def _field_changes(old: Any, new: Any) -> dict[str, dict[str, Any]]:
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return {}
    keys = sorted((set(old) | set(new)) - {"scope", "match", "file_match"})
    return {k: {"old": old.get(k), "new": new.get(k)} for k in keys if old.get(k) != new.get(k)}


def _key_view(key: tuple[str, str, str]) -> dict[str, str]:
    return {"scope": key[0], "match": key[1], **({"file_match": key[2]} if key[2] else {})}


def diff_rules(old_rules: list[Any], new_rules: list[Any]) -> dict[str, Any]:
    """Rules matched by key (duplicates paired in order); field changes, additions, removals, reordering."""
    old_by: dict[tuple[str, str, str], list[tuple[int, Any]]] = {}
    for i, r in enumerate(old_rules):
        old_by.setdefault(rule_key(r), []).append((i, r))
    added, changed, common_new = [], [], []
    seen: Counter[tuple[str, str, str]] = Counter()
    for j, r in enumerate(new_rules):
        key = rule_key(r)
        olds = old_by.get(key, [])
        if seen[key] >= len(olds):
            added.append({"index": j, "rule": r})
            continue
        i, prev = olds[seen[key]]
        seen[key] += 1
        common_new.append(i)
        fields = _field_changes(prev, r)
        if fields:
            changed.append({"old_index": i, "new_index": j, **_key_view(key), "fields": fields})
    removed = [{"index": i, "rule": r} for key, olds in old_by.items() for i, r in olds[seen[key]:]]
    removed.sort(key=lambda d: d["index"])
    return {"added": added, "removed": removed, "changed": changed,
            "reordered": common_new != sorted(common_new), "n_old": len(old_rules), "n_new": len(new_rules)}


def sentences(text: str) -> list[str]:
    """``text`` split into sentences (one per diff line), whitespace normalised."""
    flat = " ".join(str(text).split())
    return [s for s in _SENTENCE_END.split(flat) if s] if flat else []


def diff_text(old: str, new: str) -> dict[str, Any]:
    """Whether the text changed (ignoring re-wrapping) and a sentence-level unified diff."""
    a, b = sentences(old), sentences(new)
    lines = [ln for ln in difflib.unified_diff(a, b, "old", "new", lineterm="", n=1)][2:]
    return {"changed": a != b, "old_chars": len(old or ""), "new_chars": len(new or ""), "diff": lines}


def diff_list(old: list[Any], new: list[Any]) -> dict[str, Any]:
    """Order-preserving added/removed items (duplicates counted)."""
    a, b = Counter(map(str, old)), Counter(map(str, new))
    added = [q for q in dict.fromkeys(map(str, new)) for _ in range(b[q] - a[q])]
    removed = [q for q in dict.fromkeys(map(str, old)) for _ in range(a[q] - b[q])]
    return {"added": added, "removed": removed, "n_old": len(old), "n_new": len(new)}


def diff_metadata(old: dict[str, Any], new: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Changed ``id``/``title`` and extra top-level keys (compared as JSON)."""
    keys = ["id", "title"] + sorted((set(old) | set(new)) - CORE_KEYS)
    return {k: {"old": old.get(k), "new": new.get(k)} for k in keys
            if json.dumps(old.get(k), sort_keys=True) != json.dumps(new.get(k), sort_keys=True)}


def n_changes(d: dict[str, Any]) -> int:
    """How many individual differences a ``diff_specs`` result holds."""
    p, r, q = d["pairs"], d["rules"], d["queries"]
    return (len(d["metadata"]) + int(d["description"]["changed"]) + len(p["added"]) + len(p["removed"])
            + len(p["changed"]) + int(bool(p["unpaired"])) + len(r["added"]) + len(r["removed"])
            + len(r["changed"]) + int(r["reordered"]) + len(q["added"]) + len(q["removed"]))


def diff_specs(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """The full semantic diff of two spec objects."""
    out: dict[str, Any] = {
        "old_id": old.get("id"), "new_id": new.get("id"),
        "metadata": diff_metadata(old, new),
        "description": diff_text(str(old.get("description", "")), str(new.get("description", ""))),
        "pairs": diff_pairs(old, new),
        "rules": diff_rules(list(old.get("rules") or []), list(new.get("rules") or [])),
        "queries": diff_list(list(old.get("queries") or []), list(new.get("queries") or [])),
    }
    out["n_changes"] = n_changes(out)
    out["identical"] = out["n_changes"] == 0
    return out


def _code(text: Any) -> str:
    s = str(text).replace("`", "'").replace("|", "\\|")
    return f"`{s}`"


def _rule_line(rule: Any) -> str:
    if not isinstance(rule, dict):
        return _code(json.dumps(rule))
    scope = rule.get("scope", "line")
    where = f" in files {_code(rule['file_match'])}" if rule.get("file_match") else ""
    body = f"{_code(rule.get('match', ''))} -> {_code(rule.get('replace', ''))}" if "match" in rule else "(keep file)"
    note = f" ({rule['note']})" if rule.get("note") else ""
    return f"[{scope}]{where} {body}{note}"


def _md_pairs(p: dict[str, Any]) -> list[str]:
    out = [f"## Symbol pairs ({p['n_old']} -> {p['n_new']})", ""]
    rows = ([f"| added | {_code(x['source'])} | | {_code(x['target'])} |" for x in p["added"]]
            + [f"| removed | {_code(x['source'])} | {_code(x['target'])} | |" for x in p["removed"]]
            + [f"| changed | {_code(x['source'])} | {', '.join(map(_code, x['old']))} | "
               f"{', '.join(map(_code, x['new']))} |" for x in p["changed"]])
    if rows:
        out += ["| change | source | old target | new target |", "|---|---|---|---|", *rows]
    else:
        out.append("No change.")
    if p["unpaired"]:
        out += ["", f"Unpaired entries (lists differ in length): old {p['unpaired']['old']}, "
                    f"new {p['unpaired']['new']}"]
    return out + [""]


def _md_rules(r: dict[str, Any]) -> list[str]:
    out = [f"## Rules ({r['n_old']} -> {r['n_new']})", ""]
    out += [f"- added #{x['index']}: {_rule_line(x['rule'])}" for x in r["added"]]
    out += [f"- removed #{x['index']}: {_rule_line(x['rule'])}" for x in r["removed"]]
    for x in r["changed"]:
        fields = "; ".join(f"{k}: {_code(v['old'])} -> {_code(v['new'])}" for k, v in x["fields"].items())
        out.append(f"- changed #{x['old_index']} -> #{x['new_index']} [{x['scope']}] {_code(x['match'])}: {fields}")
    if r["reordered"]:
        out.append("- the rules both specs share are applied in a different order")
    if len(out) == 2:
        out.append("No change.")
    return out + [""]


def render_markdown(d: dict[str, Any]) -> str:
    """A review-ready Markdown summary of a ``diff_specs`` result."""
    head = f"# Spec diff: {d['old_id']} -> {d['new_id']}"
    if d["identical"]:
        return f"{head}\n\nThe specs are semantically identical.\n"
    out = [head, "", f"{d['n_changes']} change(s).", ""]
    if d["metadata"]:
        out += ["## Metadata", ""] + [f"- {k}: {_code(v['old'])} -> {_code(v['new'])}"
                                      for k, v in d["metadata"].items()] + [""]
    desc = d["description"]
    if desc["changed"]:
        out += ["## Description", "", f"{desc['old_chars']} -> {desc['new_chars']} characters.", "",
                "```diff", *desc["diff"], "```", ""]
    out += _md_pairs(d["pairs"]) + _md_rules(d["rules"])
    q = d["queries"]
    out += [f"## Queries ({q['n_old']} -> {q['n_new']})", ""]
    out += [f"- added: {_code(x)}" for x in q["added"]] + [f"- removed: {_code(x)}" for x in q["removed"]]
    if not (q["added"] or q["removed"]):
        out.append("No change.")
    return "\n".join(out).rstrip() + "\n"


def cmd_spec_diff(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    result = redact_obj(diff_specs(load_raw(args.old), load_raw(args.new)))
    result = {"old": str(args.old), "new": str(args.new), **result}
    if args.format == "md":
        print(render_markdown(result), end="")
    else:
        _emit(result)
    return 1 if args.exit_code and not result["identical"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-diff", help="semantic diff of two MigrationSpec files (pairs, rules, queries, text)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", type=Path, help="the old (base) spec JSON")
    p.add_argument("new", type=Path, help="the new spec JSON")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.add_argument("--exit-code", action="store_true", help="exit 1 when the specs differ (like git diff)")
    p.set_defaults(func=cmd_spec_diff)
