"""Changelog: a Keep-a-Changelog style entry generated from a finished Ariadne run.

Usage::

    ariadne changelog --run runs/<run>                         # markdown entry on stdout
    ariadne changelog --run runs/<run> --format json           # sections + stats as JSON
    ariadne changelog --run runs/<run> --version 2.1.0 --date 2026-12-05
    ariadne changelog --run runs/<run> --prepend CHANGELOG.md  # dry run: JSON + unified diff preview
    ariadne changelog --run runs/<run> --prepend CHANGELOG.md --write   # really insert it

The entry has these sections (empty ones are left out):

* **Added**       dependency lines the kept edits added to manifests (pyproject, requirements...).
* **Changed**     the migration headline, every source -> target API pair with applied sites
                  (from the spec's ``source_api``/``target_api`` and the sites' ``facts.api``),
                  and the files touched with +/- line counts (``diff.patch``, else the kept edits).
* **Deprecated**  source APIs that still have un-migrated call sites, with their replacement.
* **Removed**     source APIs whose every confirmed site was migrated, and dependency lines
                  removed from manifests.
* **Notes**       breaking-change sentences from the spec description, ``keep`` rules, high-risk
                  sites, rolled-back batches and sites deliberately skipped, grouped by reason.

``--prepend FILE`` inserts the entry below the file's first heading (before the first older
release heading when there is one, so an intro paragraph stays on top); a missing file is
created with a ``# Changelog`` heading. It is a dry run unless ``--write`` is given. Each entry
carries an ``<!-- ariadne-changelog run=... -->`` marker so the same run is never inserted twice.

The run directory is only read: ``plan.json`` (required), ``sites.json``, ``summary.json``,
``diff.patch``. Every piece of run or repo text goes through the guard's secret redaction.
Config: ``features["changelog"]`` with the keys in ``DEFAULTS``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ariadne.features._shared import line_count as _loc, read_json_named as _read_json

FEATURE = {
    "name": "changelog",
    "summary": "Keep-a-Changelog entry from a run (APIs migrated, files, deprecations, skips, breaking notes); "
               "--prepend FILE --write inserts it",
    "commands": ["changelog"],
}

DEFAULTS: dict[str, Any] = {
    "version": "Unreleased",       # release name in the heading
    "max_items": 25,               # bullets per list before "... and N more"
    "max_examples": 3,             # example locations per skip reason / API
    "max_reason_chars": 220,
    "max_snippet_chars": 100,
    "breaking_keywords": [         # a description sentence with one of these becomes a breaking note
        "breaking", "does not", "doesn't", "no longer", "not supported", "must", "by default", "by hand",
        "manual", "may need", "review", "incompatible", "behaviour", "behavior", "no one-line", "removed",
        "instead of", "differs", "deprecated",
    ],
}

_SECTION_ORDER = ("Added", "Changed", "Deprecated", "Removed", "Notes")
_UNMIGRATED = ("skipped", "rolled_back", "failed", "pending")
_MARKER_RE = re.compile(r"<!--\s*ariadne-changelog\s+run=(\S+)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+\S")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_MANIFEST_RE = re.compile(r"(^|/)(pyproject\.toml|setup\.py|setup\.cfg|requirements[^/]*\.txt|Pipfile|"
                          r"environment\.ya?ml|package\.json|go\.mod|Cargo\.toml)$")
_DEP_LINE_RE = re.compile(r"^\s*[\"']?([A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?\s*(?:[<>=!~^]=?|===)?[^\"',#]*)"
                          r"[\"']?\s*,?\s*(?:#.*)?$")
_KEY_VALUE_RE = re.compile(r"^[\w.-]+\s*=(?!=)")  # TOML/cfg `key = value`, not a pin
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(`\"'])")
_IMPORT_APIS = frozenset({"import", "from-import"})


@dataclass
class RunData:
    """What the entry is built from (one run directory, read-only)."""
    run_dir: Path
    plan: Any                                     # ariadne.core.types.Plan
    sites: list[Any]                              # ariadne.core.types.Site
    summary: dict[str, Any] = field(default_factory=dict)
    diff: str | None = None


def load_run(run_dir: Path) -> RunData:
    """Load a run directory; ValueError when it has no usable ``plan.json`` / ``sites.json``."""
    from ariadne.core.types import Plan, Site

    run_dir = Path(run_dir).expanduser()
    if not run_dir.is_dir():
        raise ValueError(f"run directory not found: {run_dir}")
    plan_path = run_dir / "plan.json"
    if not plan_path.is_file():
        raise ValueError(f"{run_dir} has no plan.json; is it an Ariadne run directory?")
    try:
        plan = Plan.from_dict(_read_json(plan_path, "plan.json"))
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"plan.json does not match the Plan schema: {type(e).__name__}: {e}") from e
    sites: list[Any] = []
    sites_path = run_dir / "sites.json"
    if sites_path.is_file():
        raw = _read_json(sites_path, "sites.json")
        if not isinstance(raw, list):
            raise ValueError("sites.json must hold a list of sites")
        try:
            sites = [Site.from_dict(s) for s in raw if isinstance(s, dict)]
        except TypeError as e:
            raise ValueError(f"sites.json does not match the Site schema: {e}") from e
    summary_path = run_dir / "summary.json"
    summary = _read_json(summary_path, "summary.json") if summary_path.is_file() else {}
    diff_path = run_dir / "diff.patch"
    diff = diff_path.read_text(encoding="utf-8", errors="replace") if diff_path.is_file() else None
    return RunData(run_dir=run_dir, plan=plan, sites=sorted(sites, key=lambda s: (s.path, s.line, s.id)),
                   summary=summary if isinstance(summary, dict) else {}, diff=diff)


def _clean(text: Any, limit: int | None = None) -> str:
    """Redacted, single-line text, truncated to ``limit`` characters."""
    from ariadne.guard.policy import redact

    s = " ".join(redact(str(text)).split())
    return s if limit is None or len(s) <= limit else s[: max(limit - 3, 0)].rstrip() + "..."


def _code(text: Any, limit: int | None = None) -> str:
    """Inline markdown code span that survives backticks in the text."""
    s = _clean(text, limit)
    return f"`` {s} ``" if "`" in s else f"`{s}`"


def api_pairs(spec: Any) -> dict[str, str]:
    """``source_api[i] -> target_api[i]`` when the lists line up; unmatched sources map to ''."""
    src, tgt = list(spec.source_api), list(spec.target_api)
    if len(src) == len(tgt):
        return dict(zip(src, tgt))
    return {s: "" for s in src}


def _module_pairs(pairs: dict[str, str]) -> dict[str, str]:
    """Top-level module renames implied by the pairs, e.g. ``{"requests": "httpx"}``."""
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for s, t in pairs.items():
        if t:
            votes[s.split(".")[0]][t.split(".")[0]] += 1
    return {m: c.most_common(1)[0][0] for m, c in votes.items() if c.most_common(1)[0][0] != m}


def site_api(site: Any, pairs: dict[str, str]) -> str:
    """The source API a site uses: ``facts.api`` when it names one, else the longest spec API in the snippet.

    Import sites map to ``"import <module>"``; sites with no recognisable API (config pins) return ''.
    """
    api = str((site.facts or {}).get("api") or "").strip()
    modules = {s.split(".")[0] for s in pairs}
    if api in pairs:
        return api
    if api in _IMPORT_APIS or re.match(r"^\s*(import|from)\s", site.snippet or ""):
        mod = next((m for m in sorted(modules) if re.search(rf"\b{re.escape(m)}\b", site.snippet or "")), "")
        if mod:
            return f"import {mod}"
    for name in sorted(pairs, key=len, reverse=True):
        if re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", site.snippet or ""):
            return name
    return ""


def _target_of(api: str, pairs: dict[str, str], modules: dict[str, str]) -> str:
    if api.startswith("import "):
        mod = api.split(" ", 1)[1]
        return f"import {modules[mod]}" if mod in modules else ""
    return pairs.get(api, "")


def diff_files(diff: str) -> list[dict[str, Any]]:
    """Per-file ``{"path", "added", "removed", "added_lines", "removed_lines"}`` of a git diff."""
    files: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    in_hunk = False
    for line in diff.splitlines():
        m = _DIFF_GIT_RE.match(line)
        if m:
            cur = {"path": m.group(2), "added": 0, "removed": 0, "added_lines": [], "removed_lines": []}
            files.append(cur)
            in_hunk = False
            continue
        if cur is None:
            continue
        if line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            cur["added"] += 1
            cur["added_lines"].append(line[1:])
        elif in_hunk and line.startswith("-"):
            cur["removed"] += 1
            cur["removed_lines"].append(line[1:])
    return files


def _edit_files(run: RunData) -> list[dict[str, Any]]:
    """Fallback for ``diff_files`` when there is no diff.patch: line counts of the kept batches' edits."""
    by_path: dict[str, dict[str, Any]] = {}
    for batch in run.plan.batches:
        if batch.status != "kept":
            continue
        for e in batch.edits:
            old, new = e.old_text.splitlines(), e.new_text.splitlines()
            entry = by_path.setdefault(e.path, {"path": e.path, "added": 0, "removed": 0,
                                                 "added_lines": [], "removed_lines": []})
            for op, a1, a2, b1, b2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
                if op != "equal":
                    entry["removed_lines"] += old[a1:a2]
                    entry["added_lines"] += new[b1:b2]
            entry["added"], entry["removed"] = len(entry["added_lines"]), len(entry["removed_lines"])
    return sorted(by_path.values(), key=lambda f: f["path"])


def _dependency(line: str) -> str:
    """A requirement string from a manifest line (``    "httpx>=0.27",`` -> ``httpx>=0.27``), else ''."""
    s = line.strip()
    if not s or s.startswith(("#", "[", "{", "}", "]")) or _KEY_VALUE_RE.match(s):
        return ""
    m = _DEP_LINE_RE.match(s)
    return m.group(1).strip() if m else ""


def dependency_changes(files: list[dict[str, Any]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(added, removed)`` lists of ``(requirement, manifest path)``; a line both removed and re-added is ignored."""
    added: list[tuple[str, str]] = []
    removed: list[tuple[str, str]] = []
    for f in files:
        if not _MANIFEST_RE.search(f["path"]):
            continue
        plus = [d for d in map(_dependency, f["added_lines"]) if d]
        minus = [d for d in map(_dependency, f["removed_lines"]) if d]
        added += [(d, f["path"]) for d in plus if d not in minus]
        removed += [(d, f["path"]) for d in minus if d not in plus]
    return added, removed


def breaking_notes(description: str, keywords: list[str]) -> list[str]:
    """Sentences of the spec description that warn about behaviour changes or manual work."""
    kws = [k.lower() for k in keywords]
    sentences = [s.strip() for s in _SENTENCE_RE.split(" ".join(description.split())) if s.strip()]
    return [s for s in sentences if any(k in s.lower() for k in kws)]


def _more(items: list[str], limit: int, noun: str = "more") -> list[str]:
    return items if len(items) <= limit else items[:limit] + [f"... and {len(items) - limit} {noun}"]


def _files_phrase(paths: list[str], limit: int) -> str:
    uniq = sorted(set(paths))
    shown = ", ".join(_code(p) for p in uniq[:limit])
    return shown + (f" and {len(uniq) - limit} more" if len(uniq) > limit else "")


def _group_sites_by_api(sites: list[Any], pairs: dict[str, str]) -> dict[str, list[Any]]:
    groups: dict[str, list[Any]] = defaultdict(list)
    for s in sites:
        api = site_api(s, pairs)
        if api:
            groups[api].append(s)
    return groups


def _changed(run: RunData, groups: dict[str, list[Any]], pairs: dict[str, str], modules: dict[str, str],
             files: list[dict[str, Any]], opts: dict[str, Any]) -> list[str]:
    spec, n = run.plan.spec, int(opts["max_items"])
    applied = [s for s in run.sites if s.status == "applied"]
    if not applied:
        return []
    out = [f"{_clean(spec.title)} (spec {_code(spec.id)}): {len(applied)} of {len(run.sites)} call site(s) "
           f"migrated in {len({s.path for s in applied})} file(s); every kept batch passed the test gate."]
    api_lines = []
    for api, sites in sorted(groups.items()):
        done = [s for s in sites if s.status == "applied"]
        if not done:
            continue
        target = _target_of(api, pairs, modules)
        arrow = f"{_code(api)} -> {_code(target)}" if target else f"{_code(api)} replaced"
        api_lines.append(f"{arrow} ({len(done)} site(s) in {_files_phrase([s.path for s in done], 4)})")
    out += _more(api_lines, n)
    other = [s for s in applied if not site_api(s, pairs)]
    if other:
        out.append(f"Updated {len(other)} related non-call site(s) (config, dependency pins) in "
                   f"{_files_phrase([s.path for s in other], 4)}.")
    if files:
        rows = [f"  - {_code(f['path'])} (+{f['added']}/-{f['removed']})" for f in files]
        out.append(f"Files touched ({len(files)}):\n" + "\n".join(_more(rows, n)))
    return out


def _deprecated(groups: dict[str, list[Any]], pairs: dict[str, str], modules: dict[str, str],
                opts: dict[str, Any]) -> list[str]:
    out = []
    for api, sites in sorted(groups.items()):
        left = [s for s in sites if s.status in _UNMIGRATED]
        if not left:
            continue
        target = _target_of(api, pairs, modules)
        use = f"; use {_code(target)} instead" if target else ""
        out.append(f"{_code(api)}{use}: {len(left)} site(s) still use it in "
                   f"{_files_phrase([s.path for s in left], int(opts['max_examples']))}.")
    return _more(out, int(opts["max_items"]))


def _removed(groups: dict[str, list[Any]], pairs: dict[str, str], modules: dict[str, str],
             dep_removed: list[tuple[str, str]], opts: dict[str, Any]) -> list[str]:
    out = []
    for api, sites in sorted(groups.items()):
        if sites and all(s.status == "applied" for s in sites):
            target = _target_of(api, pairs, modules)
            out.append(f"Last use of {_code(api)}" + (f" (replaced by {_code(target)})." if target else "."))
    out += [f"Dependency {_code(d)} from {_code(p)}." for d, p in dep_removed]
    return _more(out, int(opts["max_items"]))


def _skip_notes(run: RunData, opts: dict[str, Any]) -> list[str]:
    reasons: dict[str, list[Any]] = defaultdict(list)
    for s in run.sites:
        if s.status == "skipped":
            reasons[_clean(s.skip_reason or "no reason recorded", int(opts["max_reason_chars"]))].append(s)
    out = []
    for reason, sites in sorted(reasons.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ex = ", ".join(_code(_loc(s)) for s in sites[: int(opts["max_examples"])])
        more = f" and {len(sites) - int(opts['max_examples'])} more" if len(sites) > int(opts["max_examples"]) else ""
        out.append(f"Skipped {len(sites)} site(s) deliberately: {reason} (e.g. {ex}{more})")
    return _more(out, int(opts["max_items"]), "more skip reasons")


def _rollback_notes(run: RunData, opts: dict[str, Any]) -> list[str]:
    out = []
    for b in run.plan.batches:
        if b.status != "rolled_back":
            continue
        result = b.test_result or {}
        why = "; ".join(x for x in (b.notes, result.get("summary")) if x) or "tests failed after the batch"
        out.append(f"Batch {_code(b.id)} ({b.risk} risk, {len(b.site_ids)} site(s)) was rolled back: "
                   f"{_clean(why, int(opts['max_reason_chars']))}")
    rolled = [s for s in run.sites if s.status in ("rolled_back", "failed")]
    if rolled and not out:
        out.append(f"{len(rolled)} site(s) were rolled back or failed and keep the old API.")
    return _more(out, int(opts["max_items"]))


def _high_risk_notes(run: RunData, opts: dict[str, Any]) -> list[str]:
    rows = []
    for s in run.sites:
        if s.risk != "high":
            continue
        tags = f", {', '.join(s.tags)}" if s.tags else ""
        rows.append(f"High-risk site {_code(_loc(s))} ({s.status}{tags}): "
                    f"{_code(s.snippet.strip(), int(opts['max_snippet_chars']))}")
    return _more(rows, int(opts["max_items"]))


def _notes(run: RunData, opts: dict[str, Any]) -> list[str]:
    spec = run.plan.spec
    out = [f"Breaking: {_clean(s)}" for s in breaking_notes(spec.description, list(opts["breaking_keywords"]))]
    out += [f"Kept on the old API by design: {_clean(r.get('note', ''))}" for r in spec.rules
            if isinstance(r, dict) and r.get("scope") == "keep" and r.get("note")]
    out += _high_risk_notes(run, opts)
    out += _rollback_notes(run, opts)
    out += _skip_notes(run, opts)
    if run.summary.get("dry_run"):
        out.insert(0, "This run was a dry run: nothing was applied, the sections describe the plan only.")
    return out


def _marker_token(text: str) -> str:
    """``text`` without whitespace or ``-->`` so the marker parses back whole and stays one comment."""
    return quote(str(text), safe="")


def build_entry(run: RunData, opts: dict[str, Any], *, version: str, day: str) -> dict[str, Any]:
    """The changelog entry as data: heading, marker, sections (name -> bullets) and stats."""
    spec = run.plan.spec
    pairs = api_pairs(spec)
    modules = _module_pairs(pairs)
    groups = _group_sites_by_api(run.sites, pairs)
    files = diff_files(run.diff) if run.diff and run.diff.strip() else _edit_files(run)
    dep_added, dep_removed = dependency_changes(files)
    sections = {
        "Added": _more([f"Dependency {_code(d)} in {_code(p)}." for d, p in dep_added], int(opts["max_items"])),
        "Changed": _changed(run, groups, pairs, modules, files, opts),
        "Deprecated": _deprecated(groups, pairs, modules, opts),
        "Removed": _removed(groups, pairs, modules, dep_removed, opts),
        "Notes": _notes(run, opts),
    }
    status = Counter(s.status for s in run.sites)
    heading = "## [Unreleased]" if version.lower() == "unreleased" else f"## [{_clean(version)}] - {day}"
    return {
        "heading": heading,
        "marker": f"<!-- ariadne-changelog run={_marker_token(run.run_dir.name)} spec={_marker_token(spec.id)} -->",
        "sections": {k: v for k, v in sections.items() if v},
        "stats": {
            "spec": spec.id, "run": run.run_dir.name, "n_sites": len(run.sites),
            "site_status": {k: status.get(k, 0) for k in ("applied", *_UNMIGRATED)},
            "n_files_touched": len(files), "apis_migrated": sorted(
                a for a, ss in groups.items() if any(s.status == "applied" for s in ss)),
            "apis_remaining": sorted(a for a, ss in groups.items() if any(s.status in _UNMIGRATED for s in ss)),
            "dependencies_added": [d for d, _ in dep_added], "dependencies_removed": [d for d, _ in dep_removed],
            "high_risk_sites": sum(1 for s in run.sites if s.risk == "high"),
        },
    }


def render_markdown(entry: dict[str, Any]) -> str:
    """Keep-a-Changelog markdown for ``build_entry``'s result (ends with one newline)."""
    lines = [entry["heading"], entry["marker"], ""]
    for name in _SECTION_ORDER:
        items = entry["sections"].get(name)
        if not items:
            continue
        lines += [f"### {name}", ""] + [f"- {item}" for item in items] + [""]
    if len(lines) == 3:
        lines += ["_No changes recorded for this run._", ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def insertion_index(lines: list[str]) -> int:
    """Line index for a new entry: the first heading after the file's first heading (outside code
    fences), else the end of the file; 0 when the file has no heading at all."""
    in_fence, seen_first = False, False
    for i, line in enumerate(lines):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence and _HEADING_RE.match(line):
            if seen_first:
                return i
            seen_first = True
    return len(lines) if seen_first else 0


def prepend_entry(existing: str | None, entry_md: str, marker: str) -> tuple[str, int, bool]:
    """``(new text, 1-based insert line, already present)``; a ``None`` file gets a ``# Changelog`` heading."""
    run_id = _MARKER_RE.search(marker)
    if existing is not None and run_id and any(m.group(1) == run_id.group(1) for m in _MARKER_RE.finditer(existing)):
        return existing, 0, True
    text = existing if existing is not None else "# Changelog\n\nAll notable changes to this project are " \
                                                 "documented in this file.\n"
    lines = text.splitlines()
    idx = insertion_index(lines)
    head = lines[:idx]
    while head and not head[-1].strip():
        head.pop()
    tail = lines[idx:]
    while tail and not tail[0].strip():
        tail.pop(0)
    block = entry_md.rstrip("\n").splitlines()
    new_lines = head + ([""] if head else []) + block + ([""] + tail if tail else [])
    return "\n".join(new_lines) + "\n", len(head) + (2 if head else 1), False


def _check_target(target: Path, run_dir: Path) -> Path:
    target = target.expanduser().resolve()
    if target.is_relative_to(run_dir.resolve()):
        raise ValueError(f"refusing to write inside the run directory {run_dir}; run artifacts are read-only")
    if target.exists() and not target.is_file():
        raise ValueError(f"--prepend target {target} is not a regular file")
    if not target.parent.is_dir():
        raise ValueError(f"--prepend target directory does not exist: {target.parent}")
    return target


def _prepend(args: argparse.Namespace, run: RunData, entry: dict[str, Any], md: str) -> int:
    from ariadne.cli import _emit

    target = _check_target(args.prepend, run.run_dir)
    existing = target.read_text(encoding="utf-8") if target.exists() else None
    new_text, line, present = prepend_entry(existing, md, entry["marker"])
    preview = "".join(difflib.unified_diff((existing or "").splitlines(keepends=True),
                                           new_text.splitlines(keepends=True),
                                           fromfile=f"a/{target.name}", tofile=f"b/{target.name}"))
    written = bool(args.write and not present)
    if written:
        target.write_text(new_text, encoding="utf-8")
    _emit({"target": str(target), "dry_run": not args.write, "written": written, "created": written and existing is None,
           "already_present": present, "insert_line": line or None, "stats": entry["stats"],
           "preview": "" if present else preview})
    return 0


def _options(args: argparse.Namespace) -> dict[str, Any]:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), "changelog", DEFAULTS)
    for key in ("max_items", "max_examples", "max_reason_chars", "max_snippet_chars"):
        try:
            opts[key] = int(opts[key])
        except (TypeError, ValueError) as e:
            raise ValueError(f"features.changelog.{key} must be an integer, got {opts[key]!r}") from e
        if opts[key] < 1:
            raise ValueError(f"features.changelog.{key} must be >= 1")
    if not isinstance(opts["breaking_keywords"], list):
        raise ValueError("features.changelog.breaking_keywords must be a list of strings")
    return opts


def _day(raw: str | None) -> str:
    if raw is None:
        return _date.today().isoformat()
    try:
        return _date.fromisoformat(raw).isoformat()
    except ValueError as e:
        raise ValueError(f"--date must be YYYY-MM-DD, got {raw!r}") from e


def cmd_changelog(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    if args.write and not args.prepend:
        raise ValueError("--write only applies together with --prepend FILE")
    opts = _options(args)
    version = (args.version or str(opts["version"])).strip()
    if not version or "\n" in version or "]" in version:
        raise ValueError(f"--version {version!r} is not a valid release name")
    run = load_run(args.run)
    entry = build_entry(run, opts, version=version, day=_day(args.date))
    md = render_markdown(entry)
    if args.prepend:
        return _prepend(args, run, entry, md)
    if args.format == "json":
        _emit({**entry, "markdown": md})
    else:
        print(md, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("changelog", help="Keep-a-Changelog entry (Added/Changed/Deprecated/Removed/Notes) "
                                         "from a run; --prepend FILE [--write] inserts it")
    p.add_argument("--run", type=Path, required=True, help="run directory (with plan.json, sites.json, diff.patch)")
    p.add_argument("--format", choices=("md", "json"), default="md",
                   help="stdout format when not prepending (default md: the entry itself)")
    p.add_argument("--version", default=None, help="release name for the heading (default: config, 'Unreleased')")
    p.add_argument("--date", default=None, help="release date YYYY-MM-DD for a versioned heading (default: today)")
    p.add_argument("--prepend", type=Path, default=None,
                   help="CHANGELOG file to insert the entry into, below its first heading (dry run unless --write)")
    p.add_argument("--write", action="store_true", help="really write --prepend FILE (default: dry run preview)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_changelog)
