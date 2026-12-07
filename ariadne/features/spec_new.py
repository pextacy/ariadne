"""spec-new: scaffold a MigrationSpec by introspecting the source and target libraries.

Usage::

    ariadne spec-new --from requests --to httpx                          # spec JSON on stdout
    ariadne spec-new --from requests --to httpx --id requests-to-httpx \\
        --python /path/to/repo/.venv/bin/python --out specs/new.json     # write it, summary on stdout
    ariadne spec-new --from oldlib --to newlib --path vendor/ --map Session=Client --force --out s.json

Both modules are imported in a child process of ``--python`` (default: the interpreter
running Ariadne) with a timeout, so the scaffold reflects the versions installed in the
target environment. The public callables, classes and exceptions of each module (and of
its public submodules, ``--depth`` levels deep, e.g. ``requests.exceptions``) are listed
and paired by name: ``--map`` pairs first, then exact, case-insensitive and known-suffix
matches (``Timeout`` -> ``TimeoutException``; suffixes are configurable).

The spec gets index-aligned ``source_api``/``target_api`` (every access path of a source
symbol maps to its target), generated ``line`` and ``import`` rename rules, retrieval
``queries`` and a ``description`` template with TODO markers. Symbols with no counterpart
(or several) are appended to ``source_api`` so their call sites are still found, and are
listed under ``notes`` for hand review together with per-pair parameter differences.

``--out`` refuses to overwrite an existing file unless ``--force``. ``--fail-on-unmatched``
exits 1 when any source symbol is left unpaired. Config: ``features["spec-new"]`` with
the keys in ``DEFAULTS``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "spec-new",
    "summary": "scaffold a MigrationSpec by introspecting both libraries and pairing their symbols by name",
    "commands": ["spec-new"],
}

DEFAULTS: dict[str, Any] = {
    "timeout_s": 60,                      # introspection subprocess timeout
    "depth": 1,                           # public submodule levels scanned (requests.exceptions)
    "suffixes": ["Exception", "Error", "Exc", "Err", "Warning"],
    "max_queries": 16,
    "max_listed": 12,                     # renamed pairs spelled out in the description
    "max_unmatched_target": 50,           # unmatched target symbols listed in notes
    "include_unmatched_sources": True,    # append unpaired source symbols to source_api
}


def _parse_maps(items: list[str] | None) -> list[tuple[str, str]]:
    out = []
    for item in items or []:
        old, sep, new = item.partition("=")
        if not sep or not old.strip() or not new.strip():
            raise ValueError(f"--map expects OLD=NEW, got {item!r}")
        out.append((old.strip(), new.strip()))
    return out


def _spec_id(args: argparse.Namespace) -> str:
    from ariadne.pipeline import _SPEC_ID

    sid = args.id or f"{args.source}-to-{args.target}".replace("_", "-")
    if not _SPEC_ID.match(sid):
        raise ValueError(f"spec id {sid!r} must match {_SPEC_ID.pattern} (pass --id)")
    return sid


def _check_out(out: Path | None, force: bool) -> None:
    if out is None:
        return
    if out.exists() and out.is_dir():
        raise ValueError(f"--out {out} is a directory")
    if out.exists() and not force:
        raise ValueError(f"--out {out} already exists (pass --force to overwrite)")


def build_spec(args: argparse.Namespace, opts: dict[str, Any]) -> dict[str, Any]:
    """Introspect both modules and return the spec dict (with its ``notes``)."""
    from ariadne.features import _spec_new_build as b
    from ariadne.features._spec_new_introspect import check_module_name, introspect

    src, dst = check_module_name(args.source), check_module_name(args.target)
    if src == dst:
        raise ValueError("--from and --to name the same module")
    manual = _parse_maps(args.map)
    sid = _spec_id(args)
    depth = opts["depth"] if args.depth is None else args.depth
    timeout = float(opts["timeout_s"] if args.timeout is None else args.timeout)
    if timeout <= 0:
        raise ValueError("--timeout must be positive")
    info = introspect([src, dst], python=args.python, paths=args.path, depth=depth, timeout=timeout)
    source, target = info.modules[src], info.modules[dst]
    pairing = b.pair_symbols(source, target, manual=manual, suffixes=list(opts["suffixes"]))
    source_api, target_api = b.api_lists(pairing, include_unmatched=bool(opts["include_unmatched_sources"]))
    if not source_api:
        raise RuntimeError(f"{src} exposes no public callables, classes or exceptions to migrate from")
    cap = int(opts["max_unmatched_target"])
    spec = {
        "id": sid,
        "title": args.title or f"Migrate {src} to {dst}",
        "description": b.description(pairing, src, dst, int(opts["max_listed"])),
        "source_api": source_api,
        "target_api": target_api,
        "rules": b.line_rules(pairing.pairs) + (b.import_rules(pairing.pairs, src, dst) if pairing.pairs else []),
        "queries": b.queries(pairing, src, dst, int(opts["max_queries"])),
        "notes": {
            "generated_by": "ariadne spec-new",
            "python": {"executable": args.python, "version": info.python},
            "source": {"module": src, "version": source.version, "n_symbols": len(source.symbols)},
            "target": {"module": dst, "version": target.version, "n_symbols": len(target.symbols)},
            "pairs": b.pair_notes(pairing.pairs),
            "unmatched_source": [{"path": s.path, "kind": s.kind, "aliases": list(s.aliases)}
                                 for s in pairing.unmatched_source],
            "ambiguous": [{"source": s.path, "kind": s.kind, "candidates": [c.path for c in cands]}
                          for s, cands in pairing.ambiguous],
            "unmatched_target": [t.path for t in pairing.unmatched_target[:cap]],
            "n_unmatched_target": len(pairing.unmatched_target),
            "review": _review_checklist(src, dst),
        },
    }
    _self_check(spec)
    return spec


def _review_checklist(src: str, dst: str) -> list[str]:
    return [
        "Fill in the TODO in description: behavioural differences the planner must know about.",
        "Pair or drop every entry in notes.unmatched_source and notes.ambiguous (use --map to pair them).",
        "Check params_removed/params_added in notes.pairs: renamed keywords need their own line rule.",
        f"A from-import of an unpaired {src} name is still rewritten to {dst}; add a scope=keep rule "
        "or a manual pair where that would break.",
        "Add dependency-pin rules (requirements.txt / pyproject.toml) and test-mock rules if needed.",
    ]


def _self_check(spec: dict[str, Any]) -> None:
    """Every generated rule must compile, and the dict must load as a MigrationSpec."""
    from ariadne.core.types import MigrationSpec

    for i, rule in enumerate(spec["rules"]):
        try:
            re.compile(rule["match"], re.MULTILINE)
        except re.error as e:  # a bug in the generator, never user input
            raise RuntimeError(f"generated rule #{i} does not compile: {e}") from e
    MigrationSpec.from_dict(spec)


def _summary(spec: dict[str, Any], out: Path | None) -> dict[str, Any]:
    notes = spec["notes"]
    return {"out": str(out) if out else None, "id": spec["id"], "title": spec["title"],
            "source": notes["source"], "target": notes["target"],
            "n_pairs": len(notes["pairs"]), "n_source_api": len(spec["source_api"]),
            "n_rules": len(spec["rules"]), "n_queries": len(spec["queries"]),
            "n_unmatched_source": len(notes["unmatched_source"]), "n_ambiguous": len(notes["ambiguous"]),
            "n_unmatched_target": notes["n_unmatched_target"],
            "matches": _match_counts(notes["pairs"])}


def _match_counts(pairs: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for p in pairs:
        counts[p["match"]] = counts.get(p["match"], 0) + 1
    return counts


def cmd_spec_new(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    opts = feature_config(_config(args), "spec-new", DEFAULTS)
    out: Path | None = args.out.expanduser() if args.out else None
    _check_out(out, args.force)
    spec = build_spec(args, opts)
    if out is None:
        _emit(spec)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(spec, indent=2) + "\n")
        _emit(_summary(spec, out))
    left = spec["notes"]["unmatched_source"] or spec["notes"]["ambiguous"]
    return 1 if args.fail_on_unmatched and left else 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-new", help="scaffold a MigrationSpec by introspecting two libraries",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="source", required=True, metavar="MODULE", help="module migrated away from")
    p.add_argument("--to", dest="target", required=True, metavar="MODULE", help="module migrated to")
    p.add_argument("--id", default=None, help="spec id (default: <from>-to-<to>)")
    p.add_argument("--title", default=None, help="spec title (default: 'Migrate <from> to <to>')")
    p.add_argument("--python", default=sys.executable,
                   help="interpreter whose installed packages are introspected (default: this one)")
    p.add_argument("--path", type=Path, action="append", default=None, metavar="DIR",
                   help="extra directory put first on sys.path in the child (repeatable)")
    p.add_argument("--map", action="append", metavar="OLD=NEW",
                   help="pair two symbols by hand, by name or dotted path (repeatable), e.g. Session=Client")
    p.add_argument("--depth", type=int, default=None, help=f"public submodule levels (default {DEFAULTS['depth']})")
    p.add_argument("--timeout", type=float, default=None,
                   help=f"introspection timeout in seconds (default {DEFAULTS['timeout_s']})")
    p.add_argument("--out", type=Path, default=None, help="write the spec here; a JSON summary goes to stdout")
    p.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    p.add_argument("--fail-on-unmatched", action="store_true",
                   help="exit 1 when a source symbol has no (or several) target counterparts")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. --set features.spec-new.depth=2")
    p.set_defaults(func=cmd_spec_new)
