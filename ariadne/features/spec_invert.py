"""Generate the reverse spec (target -> source) of a MigrationSpec, for rollback testing.

Usage::

    ariadne spec-invert specs/requests-to-httpx.json                       # inverse spec JSON on stdout
    ariadne spec-invert specs/requests-to-httpx.json --format report       # what was / was not inverted
    ariadne spec-invert specs/six-removal.json --format md                 # the same report as markdown
    ariadne spec-invert specs/requests-to-httpx.json --out /tmp/httpx-to-requests.json
    ariadne spec-invert S --out specs/requests-to-httpx-inverse.json --strict   # into specs/ only if asked

The inverse spec gets the id ``<id>-inverse`` and:

* **pairs**    every ``source_api[i] -> target_api[i]`` pair swapped. A target several sources map to
               (many-to-one, e.g. ``requests.Session`` and ``requests.session`` -> ``httpx.Client``) maps
               back to the *first* of them; each such case is reported. Unpaired entries are dropped
               and reported;
* **rules**    each line/import/file rule is inverted when that is unambiguous: every character the
               match consumes is literal text or a capture group the replacement copies once, and
               the inverse neither matches the original text again nor collapses onto a pre-existing
               name (see ``_spec_invert_regex``). Inverted rules run in *reverse* order (undoing the
               last rewrite first); ``scope="file"`` rules keep their ``file_match``; ``keep`` rules
               are copied as they are (files pinned to the source API were never migrated). Rules that
               are not invertible (optional text dropped, character classes such as ``[Ss]ession``,
               one line becoming several, two rules producing the same text, ...) are left out and
               listed with the reason;
* **queries**  the forward queries with source module names replaced by target ones, plus
               ``import <target module>`` queries;
* **description** says it is generated, what was left out, and keeps the forward description.

The inverse is validated with ``pipeline.load_spec``. It is printed, or written only to ``--out``
(an existing file needs ``--force``; the input spec is never overwritten). Spec text in the output
is redacted. Exit 0, 1 with ``--strict`` when a pair or rule could not be inverted, 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from ariadne.features._shared import redact_str as _red

FEATURE = {
    "name": "spec-invert",
    "summary": "generate the reverse spec (target -> source, id <id>-inverse) for rollback testing; inverts "
               "unambiguous rewrite rules and reports many-to-one pairs and non-invertible rules",
    "commands": ["spec-invert"],
}

FORMATS = ("spec", "report", "md")
SUFFIX = "-inverse"


def invert_pairs(spec: Any) -> tuple[list[str], list[str], dict[str, Any]]:
    """(new source_api, new target_api, report) with targets mapped back to their first source."""
    from ariadne.features._spec_stats_cover import pairs

    back: dict[str, list[str]] = {}
    unpaired: list[dict[str, Any]] = []
    for i, (s, t) in enumerate(pairs(spec)):
        if not s or not t:
            unpaired.append({"index": i, "source": s, "target": t})
            continue
        sources = back.setdefault(t, [])
        if s not in sources:
            sources.append(s)
    many = [{"target": t, "sources": srcs, "chosen": srcs[0]} for t, srcs in back.items() if len(srcs) > 1]
    new_src = list(back)
    new_dst = [srcs[0] for srcs in back.values()]
    return new_src, new_dst, {"total": len(pairs(spec)), "inverted": len(new_src), "many_to_one": many,
                              "unpaired": unpaired}


def invert_rules(spec: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(inverse rules in application order, report)."""
    from ariadne.features._spec_invert_regex import Ambiguous, invert

    keeps: list[dict[str, Any]] = []
    inverted: list[tuple[int, dict[str, Any], Any]] = []
    failed: list[dict[str, Any]] = []
    for i, rule in enumerate(spec.rules):
        if not isinstance(rule, dict):
            failed.append({"rule": i, "scope": "?", "note": "", "reason": "rule is not an object"})
            continue
        scope = str(rule.get("scope", "line"))
        note = str(rule.get("note", ""))
        if scope == "keep":
            keeps.append({**rule, "note": f"kept from {spec.id}: {note}".rstrip(": ")})
            continue
        if not isinstance(rule.get("match"), str) or not isinstance(rule.get("replace"), str):
            failed.append({"rule": i, "scope": scope, "note": note, "reason": "needs string 'match' and 'replace'"})
            continue
        try:
            inv = invert(rule["match"], rule["replace"])
        except Ambiguous as e:
            failed.append({"rule": i, "scope": scope, "note": note, "reason": str(e)})
            continue
        new: dict[str, Any] = {"scope": scope}
        if scope == "file":
            new["file_match"] = rule.get("file_match")
        new.update({"match": inv.match, "replace": inv.replace,
                    "note": f"inverse of {spec.id} rules[{i}]" + (f": {note}" if note else "")})
        inverted.append((i, new, inv))
    # many-to-one: two forward rules whose inverses match the same text
    by_key: dict[tuple[str, str, str], list[int]] = {}
    for k, (_i, new, _inv) in enumerate(inverted):
        by_key.setdefault((new["scope"], new["match"], str(new.get("file_match"))), []).append(k)
    drop: set[int] = set()
    for ks in by_key.values():
        if len(ks) < 2:
            continue
        replaces = {inverted[k][1]["replace"] for k in ks}
        origin = [inverted[k][0] for k in ks]
        if len(replaces) == 1:
            drop.update(ks[1:])  # the same inverse twice: keep one
            continue
        drop.update(ks)
        for k in ks:
            i, new, _inv = inverted[k]
            failed.append({"rule": i, "scope": new["scope"], "note": str(spec.rules[i].get("note", "")),
                           "reason": f"many-to-one: rules {origin} all produce text matching {new['match']!r}"})
    kept = [(i, new, inv) for k, (i, new, inv) in enumerate(inverted) if k not in drop]
    rules = keeps + [new for _i, new, _inv in reversed(kept)]
    report = {
        "total": len(spec.rules), "inverted": len(kept), "kept": len(keeps),
        "not_invertible": sorted(failed, key=lambda f: f["rule"]),
        "unverified": [i for i, _new, inv in kept if inv.verified is None],
        "notes": [{"rule": i, "notes": inv.notes} for i, _new, inv in kept if inv.notes],
    }
    return rules, report


def _modules(apis: list[str]) -> list[str]:
    return list(dict.fromkeys(a.split(".")[0] for a in apis if a and a.split(".")[0].isidentifier()))


def invert_queries(spec: Any) -> list[str]:
    from ariadne.plan.planner import _module_renames

    renames = {a: b for a, b in _module_renames(spec).items() if b != "builtins"}
    out: list[str] = []
    for q in spec.queries:
        text = q
        for a, b in renames.items():
            text = re.sub(rf"(?<![\w.]){re.escape(a)}(?!\w)", b, text)
        out.append(text)
    out += [f"import {m}" for m in _modules(list(spec.target_api)) if m != "builtins"]
    return list(dict.fromkeys(out))


def inverse_id(spec_id: str) -> str:
    from ariadne.pipeline import _SPEC_ID

    new = spec_id + SUFFIX
    if not _SPEC_ID.match(new):
        raise ValueError(f"inverse id {new!r} is not a valid spec id (max 64 chars, {_SPEC_ID.pattern})")
    return new


def build_inverse(spec: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """(inverse spec dict, report)."""
    new_id = inverse_id(spec.id)
    src, dst, pair_rep = invert_pairs(spec)
    if not src:
        raise ValueError(f"spec {spec.id} has no complete source/target pair to invert")
    rules, rule_rep = invert_rules(spec)
    left_out = rule_rep["not_invertible"]
    parts = [f"Inverse of spec {spec.id} (generated by `ariadne spec-invert` for rollback testing): migrates "
             f"{', '.join(_modules(dst)) or '?'} usages back from {', '.join(_modules(src)) or '?'}.",
             f"{rule_rep['inverted']} of {rule_rep['total'] - rule_rep['kept']} rewrite rules were inverted; "
             f"{len(left_out)} could not be inverted unambiguously and are left out "
             f"(rules {[f['rule'] for f in left_out]}), so their sites need review.",
             "The inverse rules also fire on target-API code that existed before the forward migration."]
    if pair_rep["many_to_one"]:
        parts.append("Many-to-one pairs map back to their first source: " + "; ".join(
            f"{m['target']} -> {m['chosen']} (also {', '.join(m['sources'][1:])})" for m in pair_rep["many_to_one"]) + ".")
    parts.append(f"Forward description: {spec.description}")
    inverse = {"id": new_id, "title": f"Rollback: {spec.title} (inverse)", "description": " ".join(parts),
               "source_api": src, "target_api": dst, "rules": rules, "queries": invert_queries(spec)}
    report = {"id": spec.id, "inverse_id": new_id, "pairs": pair_rep, "rules": rule_rep,
              "complete": not left_out and not pair_rep["many_to_one"] and not pair_rep["unpaired"]}
    return inverse, report


def validate(inverse: dict[str, Any]) -> None:
    """Load the inverse through ``pipeline.load_spec`` (ValueError when it would not load)."""
    from ariadne.pipeline import PipelineError, load_spec

    with tempfile.TemporaryDirectory(prefix="ariadne-spec-invert-") as tmp:
        p = Path(tmp) / f"{inverse['id']}.json"
        p.write_text(json.dumps(inverse), encoding="utf-8")
        try:
            load_spec(p)
        except PipelineError as e:
            raise ValueError(f"the generated inverse does not load: {e}") from e


def render_md(report: dict[str, Any]) -> str:
    p, r = report["pairs"], report["rules"]
    out = [f"## Inverse of `{report['id']}` -> `{report['inverse_id']}`", "",
           f"- pairs: {p['inverted']} inverted of {p['total']}, {len(p['many_to_one'])} many-to-one, "
           f"{len(p['unpaired'])} unpaired",
           f"- rules: {r['inverted']} inverted, {r['kept']} keep rules copied, {len(r['not_invertible'])} not invertible, "
           f"{len(r['unverified'])} inverted but not verifiable on a sample"]
    if p["many_to_one"]:
        out += ["", "### Many-to-one pairs", "", "| Target | Sources | Maps back to |", "|---|---|---|"]
        out += [f"| `{m['target']}` | {', '.join(f'`{s}`' for s in m['sources'])} | `{m['chosen']}` |"
                for m in p["many_to_one"]]
    if r["not_invertible"]:
        out += ["", "### Rules not inverted", "", "| Rule | Scope | Note | Reason |", "|--:|---|---|---|"]
        out += [f"| {f['rule']} | {f['scope']} | {_red(f['note']).replace('|', '/')} | "
                f"{_red(f['reason']).replace('|', '/')} |" for f in r["not_invertible"]]
    return "\n".join(out) + "\n"


def cmd_spec_invert(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features._spec_stats_cover import load_spec_file

    _config(args)  # validates --config/--set like every command
    spec_path = args.spec.expanduser()
    spec, _raw = load_spec_file(spec_path)
    inverse, report = build_inverse(spec)
    validate(inverse)
    text = json.dumps(inverse, indent=2, ensure_ascii=False) + "\n"
    incomplete = not report["complete"]
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir():
            raise ValueError(f"--out is a directory: {out}")
        if out == spec_path.resolve():
            raise ValueError("--out must not be the input spec")
        if out.exists() and not args.force:
            raise ValueError(f"{out} exists; pass --force to overwrite")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        report["out"] = _red(out)
        if args.format == "md":
            print(render_md(report), end="")
        else:
            _emit(report)
    elif args.format == "report":
        _emit(report)
    elif args.format == "md":
        print(render_md(report), end="")
    else:
        print(_red(text), end="")
    return 1 if args.strict and incomplete else 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-invert", help="generate the reverse spec (target -> source) for rollback testing",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", type=Path, help="MigrationSpec JSON file to invert (read-only)")
    p.add_argument("--format", choices=FORMATS, default="spec",
                   help="spec (default: the inverse spec JSON), report (JSON) or md")
    p.add_argument("--out", type=Path, default=None,
                   help="write the inverse spec here (prints the report); never written anywhere else")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    p.add_argument("--strict", action="store_true", help="exit 1 when any pair or rule could not be inverted")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_spec_invert)
