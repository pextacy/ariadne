"""Merge several MigrationSpec files into one composite spec.

A repo often needs more than one migration at once (``six`` removal plus ``mock`` ->
``unittest.mock`` plus deprecated asserts). Running them one after another means three
indexes, three plans and three rounds of tests; ``spec-merge`` folds them into a single spec
with a new id that ``plan``/``migrate`` run in one pass:

* **pairs**    the index-aligned ``source_api -> target_api`` pairs of every input, in input
               order; an identical pair seen again is deduplicated. The same source mapped to
               different targets is a **conflict**: an error (exit 1, nothing written) unless
               ``--prefer first|last`` picks the winner;
* **rules**    concatenated in input order (rules apply in order); exact duplicates are
               dropped. Two rules with the same ``(scope, match, file_match)`` but a different
               ``replace`` conflict like pairs do. Each rule's ``note`` is prefixed with the id
               of the spec it came from;
* **queries**  union, first occurrence wins;
* **provenance** the description lists every input (id, title, file) and keeps each input's
               own description under a ``[<id>]`` heading, so the planner and the reviewer
               still see every caveat. The stdout report maps each pair and rule to its specs.

Usage::

    ariadne spec-merge specs/six-removal.json specs/mock-to-unittest-mock.json --out specs/py3-cleanup.json
    ariadne spec-merge a.json b.json --id ab-combined --title "A and B" --out ab.json --prefer last --force

The merged file is checked with ``pipeline.load_spec`` after it is written. ``--out`` is the
only write; an existing file is refused without ``--force``. Exit 0 merged, 1 unresolved
conflicts (nothing written), 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "spec-merge",
    "summary": "merge several specs into one composite spec (dedupe pairs/rules/queries, detect conflicts, provenance)",
    "commands": ["spec-merge"],
}

PREFER = ("first", "last")


@dataclass
class Input:
    """One input spec: its JSON object and where it came from."""
    path: Path
    data: dict[str, Any]

    @property
    def id(self) -> str:
        return str(self.data["id"])


@dataclass
class Merge:
    """Accumulated merge state; ``conflicts`` lists every disagreement, resolved or not."""
    prefer: str | None
    pairs: list[list[str]] = field(default_factory=list)          # [source, target]
    pair_from: dict[str, list[str]] = field(default_factory=dict)  # source -> spec ids
    rules: list[dict[str, Any]] = field(default_factory=list)
    rule_from: list[list[str]] = field(default_factory=list)       # parallel to rules
    queries: list[str] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    deduped: dict[str, int] = field(default_factory=lambda: {"pairs": 0, "rules": 0, "queries": 0})


def load_inputs(paths: list[Path]) -> list[Input]:
    """Load every spec with ``load_spec``; reject misaligned pair lists and repeated ids."""
    from ariadne.pipeline import load_spec

    if len(paths) < 2:
        raise ValueError("spec-merge needs at least two specs")
    out: list[Input] = []
    for p in paths:
        load_spec(p)
        data = json.loads(Path(p).expanduser().read_text(encoding="utf-8"))
        if len(data["source_api"]) != len(data["target_api"]):
            raise ValueError(f"{p}: source_api has {len(data['source_api'])} entries but target_api has "
                             f"{len(data['target_api'])}; pairs are index-aligned, fix the spec first")
        out.append(Input(Path(p), data))
    ids = [i.id for i in out]
    dupes = sorted({x for x in ids if ids.count(x) > 1})
    if dupes:
        raise ValueError(f"the same spec id is given more than once: {', '.join(dupes)}")
    return out


def _resolve(m: Merge, kind: str, key: Any, kept_from: list[str], kept: Any, spec_id: str, other: Any) -> bool:
    """Record a conflict; True when the incoming value (from ``spec_id``) replaces the kept one."""
    winner = None if m.prefer is None else (kept_from[0] if m.prefer == "first" else spec_id)
    m.conflicts.append({"kind": kind, "key": key, "kept": {"spec": kept_from[0], "value": kept},
                        "incoming": {"spec": spec_id, "value": other}, "winner": winner})
    return m.prefer == "last"


def add_pairs(m: Merge, inp: Input) -> None:
    index = {src: i for i, (src, _) in enumerate(m.pairs)}
    for src, dst in zip(inp.data["source_api"], inp.data["target_api"]):
        src, dst = str(src), str(dst)
        if src not in index:
            index[src] = len(m.pairs)
            m.pairs.append([src, dst])
            m.pair_from[src] = [inp.id]
            continue
        i = index[src]
        if inp.id not in m.pair_from[src]:
            m.pair_from[src].append(inp.id)
        if m.pairs[i][1] == dst:
            m.deduped["pairs"] += 1
        elif _resolve(m, "pair", src, m.pair_from[src], m.pairs[i][1], inp.id, dst):
            m.pairs[i][1] = dst


def _rule_key(rule: dict[str, Any]) -> tuple[str, str, str]:
    return str(rule.get("scope", "line")), str(rule.get("match", "")), str(rule.get("file_match", ""))


def _behaviour(rule: dict[str, Any]) -> str:
    """A rule without its note: what decides whether two rules are duplicates."""
    return json.dumps({k: v for k, v in rule.items() if k != "note"}, sort_keys=True)


def add_rules(m: Merge, inp: Input) -> None:
    for rule in inp.data.get("rules") or []:
        if not isinstance(rule, dict):
            raise ValueError(f"spec {inp.id}: rule {rule!r} is not an object")
        same = next((i for i, r in enumerate(m.rules) if _behaviour(r) == _behaviour(rule)), None)
        if same is not None:
            m.deduped["rules"] += 1
            if inp.id not in m.rule_from[same]:
                m.rule_from[same].append(inp.id)
            continue
        clash = next((i for i, r in enumerate(m.rules) if _rule_key(r) == _rule_key(rule)), None)
        tagged = {**rule, "note": f"[{inp.id}] {rule.get('note') or 'rule'}"}
        if clash is None:
            m.rules.append(tagged)
            m.rule_from.append([inp.id])
        elif _resolve(m, "rule", dict(zip(("scope", "match", "file_match"), _rule_key(rule))),
                      m.rule_from[clash], m.rules[clash].get("replace"), inp.id, rule.get("replace")):
            m.rules[clash], m.rule_from[clash] = tagged, [inp.id]


def add_queries(m: Merge, inp: Input) -> None:
    for q in inp.data.get("queries") or []:
        if q in m.queries:
            m.deduped["queries"] += 1
        else:
            m.queries.append(str(q))


def default_id(inputs: list[Input]) -> str:
    """``merged-<id1>-<id2>...`` cut to the 64-character id limit."""
    base = "merged-" + "-".join(i.id for i in inputs)
    return base[:64].rstrip("-.")


def description(inputs: list[Input]) -> str:
    """Provenance header followed by each input's own description."""
    head = "Composite migration merged by `ariadne spec-merge` from " + "; ".join(
        f"{i.id} ({i.data['title']}, {i.path.name})" for i in inputs) + "."
    caveat = ("Rules of every input apply to every file with a site, in input order, and scope=keep rules pin a "
              "file for all merged migrations; review the per-spec notes below.")
    return "\n\n".join([head, caveat] + [f"[{i.id}] {i.data['description']}" for i in inputs])


def merge(inputs: list[Input], *, new_id: str, title: str | None, prefer: str | None) -> tuple[dict[str, Any], Merge]:
    """The composite spec and the merge state (conflicts, dedupe counts, provenance)."""
    from ariadne.pipeline import _SPEC_ID

    if not _SPEC_ID.match(new_id) or ".." in new_id:
        raise ValueError(f"merged id {new_id!r} must match {_SPEC_ID.pattern} and contain no '..'")
    if new_id in {i.id for i in inputs}:
        raise ValueError(f"merged id {new_id!r} equals an input id; pick a new one with --id")
    m = Merge(prefer=prefer)
    for inp in inputs:
        add_pairs(m, inp)
        add_rules(m, inp)
        add_queries(m, inp)
    spec = {
        "id": new_id,
        "title": title or "Composite: " + " + ".join(str(i.data["title"]) for i in inputs),
        "description": description(inputs),
        "source_api": [s for s, _ in m.pairs],
        "target_api": [t for _, t in m.pairs],
        "rules": m.rules,
        "queries": m.queries,
    }
    return spec, m


def write_spec(spec: dict[str, Any], out: Path, *, force: bool) -> Path:
    """Write ``spec`` to ``out`` (refusing to overwrite without ``force``) once it loads with ``load_spec``.

    The spec is written to a temporary file next to ``out`` and checked there, so a spec that does not
    load never replaces (or creates) ``out``.
    """
    from ariadne.pipeline import load_spec

    out = out.expanduser()
    if out.is_dir():
        raise ValueError(f"{out} is a directory")
    if out.exists() and not force:
        raise ValueError(f"{out} already exists; pass --force to overwrite it")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
        load_spec(tmp)
        os.chmod(tmp, out.stat().st_mode & 0o7777 if out.exists() else 0o644)  # mkstemp makes 0600
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return out


def report(spec: dict[str, Any], m: Merge, inputs: list[Input], out: Path | None) -> dict[str, Any]:
    from ariadne.features.spec_diff import redact_obj

    unresolved = [c for c in m.conflicts if c["winner"] is None]
    return redact_obj({
        "ok": not unresolved, "written": str(out) if out else None, "id": spec["id"], "title": spec["title"],
        "inputs": [{"id": i.id, "file": str(i.path)} for i in inputs],
        "n_pairs": len(spec["source_api"]), "n_rules": len(spec["rules"]), "n_queries": len(spec["queries"]),
        "deduped": m.deduped, "prefer": m.prefer, "n_conflicts": len(m.conflicts),
        "n_unresolved": len(unresolved), "conflicts": m.conflicts,
        "provenance": {"pairs": m.pair_from,
                       "rules": [{"index": i, "scope": r.get("scope", "line"), "specs": f}
                                 for i, (r, f) in enumerate(zip(m.rules, m.rule_from))]},
    })


def cmd_spec_merge(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    inputs = load_inputs(args.specs)
    spec, m = merge(inputs, new_id=args.id or default_id(inputs), title=args.title, prefer=args.prefer)
    unresolved = any(c["winner"] is None for c in m.conflicts)
    out = None if unresolved else write_spec(spec, args.out, force=args.force)
    _emit(report(spec, m, inputs, out))
    return 1 if unresolved else 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-merge", help="merge several specs into one composite spec with a new id",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("specs", nargs="+", type=Path, metavar="SPEC", help="input spec JSON files (two or more)")
    p.add_argument("--out", type=Path, required=True, help="where to write the merged spec JSON")
    p.add_argument("--id", default=None, help="id of the merged spec (default merged-<id1>-<id2>...)")
    p.add_argument("--title", default=None, help="title of the merged spec (default 'Composite: A + B')")
    p.add_argument("--prefer", choices=PREFER, default=None,
                   help="resolve conflicts (same source, different target) by keeping the first or last spec's value")
    p.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    p.set_defaults(func=cmd_spec_merge)
