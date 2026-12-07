"""Canonical formatting of MigrationSpec JSON files (a ``black`` for specs).

Usage::

    ariadne spec-fmt                               # every spec in specs/: dry run, unified diff on stdout
    ariadne spec-fmt specs/six-removal.json --check    # exit 1 (and the diff) when not canonical
    ariadne spec-fmt 'my-specs/*.json' --write     # rewrite the files in place
    ariadne spec-fmt specs/ --format json          # per-file report instead of a diff

The canonical form:

* top-level keys in a fixed order: ``id``, ``title``, ``description``, ``source_api``,
  ``target_api``, ``rules``, ``queries``, then any other key in alphabetical order;
* every rule's keys in the order ``scope``, ``file_match``, ``match``, ``replace``, ``note``, then
  the rest alphabetically; rules themselves keep their order (rules apply in order);
* ``source_api``/``target_api`` keep their index alignment: a pair (same source, same target)
  repeated later is removed from *both* lists at once, never from one only;
* exact duplicate rules are removed (the first is kept) unless the rule is not idempotent (its
  replacement text matches its own pattern again, so applying it twice differs from once);
* duplicate queries (same text after trimming) are removed, the first is kept;
* 2-space indent, non-ASCII kept as is, one trailing newline.

Nothing semantic changes: each file is loaded with ``pipeline.load_spec`` before and after
formatting and the two specs are compared (id, title, description, the de-duplicated pair list,
the rule list and the queries); a mismatch is an error and the file is left alone.

Default is a dry run: the diff is printed and nothing is written. ``--write`` rewrites files in
place (atomically, through a temporary file). ``--check`` exits 1 when any file is not canonical.
Exit codes: 0 canonical (or written), 1 ``--check`` found files to reformat, 2 bad input (a file
that is not JSON or does not load as a spec). Paths and text in the output are redacted.

Config (``features.spec-fmt``, optional): ``dir`` ("specs"), ``indent`` (2).
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "spec-fmt",
    "summary": "canonical formatting of spec JSON (key order, indent, dedupe pairs/rules/queries); "
               "--check / --write, semantics verified by loading before and after",
    "commands": ["spec-fmt"],
}

DEFAULTS: dict[str, Any] = {"dir": "specs", "indent": 2}
FORMATS = ("diff", "json")
TOP_ORDER: tuple[str, ...] = ("id", "title", "description", "source_api", "target_api", "rules", "queries")
RULE_ORDER: tuple[str, ...] = ("scope", "file_match", "match", "replace", "note")
_GROUP_REF = re.compile(r"\\(?:g<[^>]*>|\d+)")


@dataclass
class FmtResult:
    path: Path
    original: str
    formatted: str = ""
    changes: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def canonical(self) -> bool:
        return self.error is None and self.original == self.formatted


def _ordered(d: dict[str, Any], order: tuple[str, ...]) -> dict[str, Any]:
    out = {k: d[k] for k in order if k in d}
    out.update({k: d[k] for k in sorted(d) if k not in out})
    return out


def _idempotent(rule: dict[str, Any]) -> bool:
    """False when applying the rule to its own replacement could fire again (so a duplicate matters)."""
    match, replace = rule.get("match"), rule.get("replace")
    if not isinstance(match, str) or not isinstance(replace, str):
        return True  # keep rules and malformed rules: pure predicates / not applied
    try:
        return re.compile(match, re.MULTILINE).search(_GROUP_REF.sub("", replace)) is None
    except re.error:
        return False


def dedupe_pairs(src: list[Any], dst: list[Any], changes: list[str]) -> tuple[list[Any], list[Any]]:
    """Drop later repeats of an identical (source, target) pair from both lists, keeping alignment."""
    if len(src) != len(dst):
        changes.append(f"source_api ({len(src)}) and target_api ({len(dst)}) differ in length; pairs left as is")
        return list(src), list(dst)
    seen: set[str] = set()
    out_s: list[Any] = []
    out_d: list[Any] = []
    for i, (s, d) in enumerate(zip(src, dst)):
        key = json.dumps([s, d])
        if key in seen:
            changes.append(f"removed duplicate pair [{i}] {s} -> {d}")
            continue
        seen.add(key)
        out_s.append(s)
        out_d.append(d)
    return out_s, out_d


def dedupe_rules(rules: list[Any], changes: list[str]) -> list[Any]:
    seen: dict[str, int] = {}
    out: list[Any] = []
    for i, rule in enumerate(rules):
        norm = _ordered(rule, RULE_ORDER) if isinstance(rule, dict) else rule
        key = json.dumps(norm, sort_keys=True, ensure_ascii=False)
        if key in seen:
            if isinstance(rule, dict) and not _idempotent(rule):
                changes.append(f"kept duplicate rule [{i}] of [{seen[key]}]: it is not idempotent")
            else:
                changes.append(f"removed duplicate rule [{i}] (same as [{seen[key]}])")
                continue
        seen.setdefault(key, i)
        out.append(norm)
    return out


def dedupe_queries(queries: list[Any], changes: list[str]) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for i, q in enumerate(queries):
        key = q.strip() if isinstance(q, str) else json.dumps(q)
        if key in seen:
            changes.append(f"removed duplicate query [{i}]")
            continue
        seen.add(key)
        out.append(q)
    return out


def canonical_data(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """(canonical spec dict, list of the structural changes made)."""
    changes: list[str] = []
    d = dict(data)
    if isinstance(d.get("source_api"), list) and isinstance(d.get("target_api"), list):
        d["source_api"], d["target_api"] = dedupe_pairs(d["source_api"], d["target_api"], changes)
    if isinstance(d.get("rules"), list):
        d["rules"] = dedupe_rules(d["rules"], changes)
    if isinstance(d.get("queries"), list):
        d["queries"] = dedupe_queries(d["queries"], changes)
    ordered = _ordered(d, TOP_ORDER)
    if list(ordered) != list(data):
        changes.append("reordered top-level keys")
    if isinstance(data.get("rules"), list) and any(
            isinstance(r, dict) and list(r) != list(_ordered(r, RULE_ORDER)) for r in data["rules"]):
        changes.append("reordered rule keys")
    return ordered, changes


def render(data: dict[str, Any], indent: int = 2) -> str:
    return json.dumps(data, indent=indent, ensure_ascii=False) + "\n"


def semantic_view(spec: Any) -> dict[str, Any]:
    """What a run sees of a spec, with duplicates that cannot change behaviour folded away."""
    prs = list(dict.fromkeys(zip(spec.source_api, spec.target_api)))
    if len(spec.source_api) != len(spec.target_api):
        prs = [tuple(spec.source_api), tuple(spec.target_api)]  # type: ignore[list-item]
    rules: list[str] = []
    for r in spec.rules:
        key = json.dumps(r, sort_keys=True, ensure_ascii=False)
        if key in rules and (not isinstance(r, dict) or _idempotent(r)):
            continue
        rules.append(key)
    return {"id": spec.id, "title": spec.title, "description": spec.description, "pairs": prs, "rules": rules,
            "queries": list(dict.fromkeys(q.strip() if isinstance(q, str) else json.dumps(q) for q in spec.queries))}


def _load_text(text: str, name: str) -> Any:
    from ariadne.pipeline import PipelineError, load_spec

    with tempfile.TemporaryDirectory(prefix="ariadne-spec-fmt-") as tmp:
        p = Path(tmp) / name
        p.write_text(text, encoding="utf-8")
        try:
            return load_spec(p)
        except PipelineError as e:
            raise ValueError(str(e).replace(str(p), name)) from e


def format_file(path: Path, indent: int = 2) -> FmtResult:
    """Canonical text of one spec, verified to load to the same semantics."""
    from ariadne.guard.policy import redact

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return FmtResult(path, "", error=redact(f"cannot read: {e}"))
    res = FmtResult(path, text)
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("a spec must be a JSON object")
        before = _load_text(text, path.name)
        canon, res.changes = canonical_data(data)
        res.formatted = render(canon, indent)
        after = _load_text(res.formatted, path.name)
    except json.JSONDecodeError as e:
        res.error = f"not valid JSON: {e}"
        return res
    except ValueError as e:
        res.error = redact(str(e))
        return res
    if semantic_view(before) != semantic_view(after):
        res.error = "formatting would change the spec's meaning; left alone"
        res.formatted = ""
    elif text != res.formatted and not res.changes:
        res.changes.append("whitespace/indentation/escaping")
    return res


def diff(res: FmtResult) -> str:
    from ariadne.guard.policy import redact

    if res.canonical or res.error:
        return ""
    name = redact(str(res.path))
    return "".join(difflib.unified_diff(res.original.splitlines(keepends=True), res.formatted.splitlines(keepends=True),
                                        f"{name} (original)", f"{name} (formatted)"))


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` atomically, keeping its permission bits (mkstemp creates 0600) and, for a
    symlink, rewriting the file it points to instead of replacing the link with a regular file."""
    target = path.resolve()
    mode = target.stat().st_mode & 0o7777
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _paths(inputs: list[str], cfg: dict[str, Any] | None) -> list[Path]:
    from ariadne.features import feature_config
    from ariadne.features.spec_lint import expand_inputs
    from ariadne.pipeline import resolve_path

    if inputs:
        return expand_inputs(inputs)
    d = resolve_path(feature_config(cfg, "spec-fmt", DEFAULTS)["dir"])
    files = sorted(p for p in d.glob("*.json") if p.is_file() and not p.name.startswith(".")) if d.is_dir() else []
    if not files:
        raise ValueError(f"no *.json specs in {d}")
    return files


def cmd_spec_fmt(args: argparse.Namespace) -> int:
    import sys

    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact

    cfg = _config(args)
    indent = int(feature_config(cfg, "spec-fmt", DEFAULTS)["indent"])
    if not 0 <= indent <= 8:
        raise ValueError("features.spec-fmt.indent must be between 0 and 8")
    if args.check and args.write:
        raise ValueError("--check and --write are mutually exclusive")
    results = [format_file(p, indent) for p in _paths(list(args.specs or []), cfg)]
    written: list[str] = []
    if args.write:
        for r in results:
            if not r.error and not r.canonical:
                write_atomic(r.path, r.formatted)
                written.append(redact(str(r.path)))
    reformat = [r for r in results if not r.error and not r.canonical]
    errors = [r for r in results if r.error]
    if args.format == "json":
        print(json.dumps({
            "mode": "write" if args.write else "check" if args.check else "dry-run",
            "files": [{"path": redact(str(r.path)), "canonical": r.canonical, "error": r.error,
                       "changes": [redact(c) for c in r.changes], "diff": diff(r)} for r in results],
            "n_files": len(results), "n_reformat": len(reformat), "n_errors": len(errors), "written": written,
        }, indent=2))
    else:
        for r in results:
            print(diff(r), end="")
        for r in errors:
            print(f"spec-fmt: {redact(str(r.path))}: {r.error}", file=sys.stderr)
        verb = "reformatted" if args.write else "would be reformatted"
        print(f"spec-fmt: {len(reformat)} of {len(results)} file(s) {verb}, {len(errors)} error(s)", file=sys.stderr)
    if errors:
        return 2
    return 1 if args.check and reformat else 0


def register(sub: Any) -> None:
    p = sub.add_parser("spec-fmt", help="canonical formatting of spec JSON files (--check / --write)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("specs", nargs="*", help="spec files, directories or globs (default: the specs/ directory)")
    p.add_argument("--check", action="store_true", help="exit 1 when any file is not canonical (prints the diff)")
    p.add_argument("--write", action="store_true", help="rewrite non-canonical files in place")
    p.add_argument("--format", choices=FORMATS, default="diff", help="diff (default) or a JSON report")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_spec_fmt)
