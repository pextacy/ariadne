"""Release notes: one markdown document aggregated over several Ariadne runs, grouped by spec.

Usage::

    ariadne release-notes --runs runs/a runs/b runs/c                     # markdown on stdout
    ariadne release-notes --since 2026-12-01                              # every run under report.out_dir
    ariadne release-notes --since 2026-12-01 --runs-dir runs --title "v2.0.0"
    ariadne release-notes --runs A B --format json                        # the aggregate as JSON
    ariadne release-notes --runs A B --out /tmp/RELEASE_NOTES.md          # write it; JSON summary on stdout

Per spec (runs of the same spec id are merged, oldest first):

* **Migrated APIs**    ``source -> target`` with site and file counts, from the applied sites of
                       every run (a site is counted once even if several runs applied it);
* **Files touched**    deduplicated across runs, with +/- counts of the newest run that changed it
                       (``diff.patch``, else the kept batches' edits) and which runs touched it;
* **Not migrated**     sites no run applied, grouped by status and reason with example locations;
* **Breaking notes**   sentences of the spec description that warn about behaviour changes or
                       manual work, and the spec's ``keep`` rules;
* **Contributors**     a placeholder to fill in by hand (Ariadne does not guess people).

Dry runs are left out unless ``--include-dry-runs``; run directories that cannot be read are
listed under ``skipped_runs`` (with ``--since``) or rejected (explicit ``--runs``). Every piece of
run text passes through the guard's secret redaction. Runs are only read; ``--out`` is the sole write.

Config (``features.release-notes``, optional): ``max_items``, ``max_examples``,
``max_reason_chars``, ``breaking_keywords``, ``contributors_placeholder``.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "release-notes",
    "summary": "aggregate several runs (--runs or --since) into release-notes markdown grouped by spec: "
               "migrated APIs, files, skips, breaking notes",
    "commands": ["release-notes"],
}

DEFAULTS: dict[str, Any] = {
    "max_items": 30,
    "max_examples": 3,
    "max_reason_chars": 200,
    "breaking_keywords": None,          # None: the changelog feature's keyword list
    "contributors_placeholder": "_TODO: list the people who reviewed and landed these changes._",
}
FORMATS: tuple[str, ...] = ("md", "json")


@dataclass
class _Run:
    data: Any                              # changelog_gen.RunData
    ts: float | None
    dry_run: bool

    @property
    def name(self) -> str:
        return self.data.run_dir.name


@dataclass
class SpecNotes:
    """Everything the notes say about one spec."""
    spec: Any
    runs: list[_Run] = field(default_factory=list)


def _run_ts(run_dir: Path) -> float | None:
    from ariadne.features.runs_list import read_run

    return read_run(run_dir).ts


def _load(run_dir: Path) -> _Run:
    from ariadne.features.changelog_gen import load_run

    data = load_run(run_dir)
    return _Run(data=data, ts=_run_ts(run_dir), dry_run=bool(data.summary.get("dry_run")))


def select_runs(runs: list[Path] | None, runs_dir: Path | None, since: float | None,
                include_dry: bool) -> tuple[list[_Run], list[dict[str, str]]]:
    """Loaded runs (oldest first) and the ones left out with why."""
    from ariadne.features.runs_list import is_run_dir

    skipped: list[dict[str, str]] = []
    loaded: list[_Run] = []
    if runs:
        loaded = [_load(r) for r in dict.fromkeys(Path(r).expanduser() for r in runs)]
    else:
        if runs_dir is None or not runs_dir.is_dir():
            raise ValueError(f"runs directory not found: {runs_dir}")
        for d in sorted(runs_dir.iterdir()):
            if not is_run_dir(d):
                continue
            ts = _run_ts(d)
            if since is not None and (ts is None or ts < since):
                continue
            try:
                loaded.append(_load(d))
            except ValueError as e:
                skipped.append({"run": d.name, "reason": str(e)[:200]})
    kept = []
    for r in loaded:
        if r.dry_run and not include_dry:
            skipped.append({"run": r.name, "reason": "dry run (use --include-dry-runs)"})
        else:
            kept.append(r)
    kept.sort(key=lambda r: (r.ts is None, r.ts or 0.0, r.name))
    return kept, skipped


def group_by_spec(runs: list[_Run]) -> dict[str, SpecNotes]:
    """Runs merged per spec id; the newest run's spec text wins."""
    out: dict[str, SpecNotes] = {}
    for r in runs:
        spec = r.data.plan.spec
        notes = out.setdefault(spec.id, SpecNotes(spec=spec))
        notes.spec = spec
        notes.runs.append(r)
    return dict(sorted(out.items()))


def _clean(text: Any, limit: int = 300) -> str:
    from ariadne.features.changelog_gen import _clean as cl

    return cl(text, limit)


def merged_sites(notes: SpecNotes) -> dict[str, tuple[Any, str]]:
    """``site id -> (site, run name)``: an applied site wins, else the newest run's view."""
    out: dict[str, tuple[Any, str]] = {}
    for r in notes.runs:
        for s in r.data.sites:
            prev = out.get(s.id)
            if prev is None or prev[0].status != "applied":
                out[s.id] = (s, r.name)
    return out


def migrated_apis(notes: SpecNotes, sites: dict[str, tuple[Any, str]]) -> list[dict[str, Any]]:
    from ariadne.features.changelog_gen import _module_pairs, _target_of, api_pairs, site_api

    pairs = api_pairs(notes.spec)
    modules = _module_pairs(pairs)
    groups: dict[str, list[Any]] = defaultdict(list)
    for s, _ in sites.values():
        if s.status == "applied":
            groups[site_api(s, pairs) or "(other)"].append(s)
    return [{"api": api, "target": _target_of(api, pairs, modules) if api != "(other)" else "",
             "sites": len(ss), "files": sorted({s.path for s in ss})}
            for api, ss in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))]


def files_touched(notes: SpecNotes) -> list[dict[str, Any]]:
    from ariadne.features.changelog_gen import _edit_files, diff_files

    out: dict[str, dict[str, Any]] = {}
    for r in notes.runs:
        files = diff_files(r.data.diff) if r.data.diff else _edit_files(r.data)
        for f in files:
            row = out.setdefault(f["path"], {"path": f["path"], "runs": []})
            row.update(added=f["added"], removed=f["removed"], latest_run=r.name)
            row["runs"].append(r.name)
    return [out[p] for p in sorted(out)]


def not_migrated(sites: dict[str, tuple[Any, str]], opts: dict[str, Any]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for s, _ in sites.values():
        if s.status != "applied":
            reason = _clean(s.skip_reason or "no reason recorded", int(opts["max_reason_chars"]))
            groups[(s.status, reason)].append(s)
    n = int(opts["max_examples"])
    return [{"status": st, "reason": reason, "sites": len(ss),
             "examples": [f"{s.path}:{s.line}" for s in sorted(ss, key=lambda s: (s.path, s.line))[:n]]}
            for (st, reason), ss in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))]


def breaking(notes: SpecNotes, keywords: list[str]) -> list[str]:
    from ariadne.features.changelog_gen import breaking_notes

    spec = notes.spec
    out = [_clean(s) for s in breaking_notes(spec.description or "", keywords)]
    out += [f"Kept on the old API by design: {_clean(r['note'])}" for r in spec.rules
            if isinstance(r, dict) and r.get("scope") == "keep" and r.get("note")]
    return list(dict.fromkeys(out))


def _run_row(r: _Run) -> dict[str, Any]:
    applied = sum(s.status == "applied" for s in r.data.sites)
    return {"run": r.name, "date": datetime.fromtimestamp(r.ts).date().isoformat() if r.ts else None,
            "dry_run": r.dry_run, "sites": len(r.data.sites), "applied": applied,
            "planner": _clean(r.data.plan.planner, 60)}


def aggregate(runs: list[_Run], opts: dict[str, Any]) -> list[dict[str, Any]]:
    """One JSON-ready section per spec."""
    from ariadne.features.changelog_gen import DEFAULTS as CL_DEFAULTS

    keywords = list(opts.get("breaking_keywords") or CL_DEFAULTS["breaking_keywords"])
    out = []
    for spec_id, notes in group_by_spec(runs).items():
        sites = merged_sites(notes)
        out.append({
            "spec": _clean(spec_id, 120), "title": _clean(notes.spec.title, 200),
            "runs": [_run_row(r) for r in notes.runs],
            "sites": {"total": len(sites), "migrated": sum(s.status == "applied" for s, _ in sites.values())},
            "migrated_apis": migrated_apis(notes, sites),
            "files_touched": files_touched(notes),
            "not_migrated": not_migrated(sites, opts),
            "breaking_notes": breaking(notes, keywords),
        })
    return out


def _code(text: Any) -> str:
    from ariadne.features.changelog_gen import _code as cd

    return cd(text, 200)


def _capped(lines: list[str], limit: int, noun: str) -> list[str]:
    return lines if len(lines) <= limit else lines[:limit] + [f"- ... and {len(lines) - limit} more {noun}"]


def _spec_md(sec: dict[str, Any], opts: dict[str, Any]) -> list[str]:
    limit = int(opts["max_items"])
    runs = ", ".join(f"{_code(r['run'])} ({r['date'] or 'undated'}, {r['applied']}/{r['sites']} applied)"
                     for r in sec["runs"])
    out = [f"## {sec['title'] or sec['spec']} ({_code(sec['spec'])})", "",
           f"{sec['sites']['migrated']} of {sec['sites']['total']} call site(s) migrated across "
           f"{len(sec['runs'])} run(s): {runs}.", "", "### Migrated APIs", ""]
    apis = [f"- {_code(a['api'])}" + (f" -> {_code(a['target'])}" if a["target"] else "")
            + f": {a['sites']} site(s) in {len(a['files'])} file(s)" for a in sec["migrated_apis"]]
    out += _capped(apis, limit, "APIs") or ["- _None: no site was applied._"]
    out += ["", f"### Files touched ({len(sec['files_touched'])})", ""]
    files = [f"- {_code(f['path'])} (+{f['added']} / -{f['removed']})"
             + (f", touched by {len(f['runs'])} runs" if len(f["runs"]) > 1 else "") for f in sec["files_touched"]]
    out += _capped(files, limit, "files") or ["- _None._"]
    skipped = sum(g["sites"] for g in sec["not_migrated"])
    out += ["", f"### Not migrated ({skipped})", ""]
    rows = [f"- {g['status'].replace('_', ' ')} ({g['sites']}): {g['reason']}, e.g. "
            + ", ".join(_code(e) for e in g["examples"]) for g in sec["not_migrated"]]
    out += _capped(rows, limit, "reasons") or ["- _None: every site was migrated._"]
    out += ["", "### Breaking notes", ""]
    out += _capped([f"- {b}" for b in sec["breaking_notes"]], limit, "notes") or ["- _None recorded._"]
    return out + [""]


def render_markdown(sections: list[dict[str, Any]], opts: dict[str, Any], *, title: str) -> str:
    n_runs = sum(len(s["runs"]) for s in sections)
    out = [f"# {_clean(title, 120)}", "",
           f"_Generated by Ariadne from {n_runs} run(s) covering {len(sections)} migration spec(s)._", ""]
    if not sections:
        out += ["_No runs matched._", ""]
    for sec in sections:
        out += _spec_md(sec, opts)
    out += ["## Contributors", "", str(opts["contributors_placeholder"]), ""]
    return "\n".join(out)


def cmd_release_notes(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features.runs_list import parse_since
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    opts = feature_config(cfg, "release-notes", DEFAULTS)
    for key in ("max_items", "max_examples", "max_reason_chars"):
        if not isinstance(opts[key], int) or opts[key] < 1:
            raise ValueError(f"features.release-notes.{key} must be a positive integer, got {opts[key]!r}")
    if not args.runs and not args.since:
        raise ValueError("give --runs RUN [RUN ...] or --since DATE")
    since = parse_since(args.since)
    runs_dir = (args.runs_dir or out_dir(cfg)).expanduser()
    runs, skipped = select_runs(args.runs, runs_dir, since, args.include_dry_runs)
    if args.runs and since is not None:
        runs = [r for r in runs if r.ts is not None and r.ts >= since]
    sections = aggregate(runs, opts)
    title = args.title or "Release notes"
    if args.format == "json":
        text = json.dumps({"title": title, "specs": sections, "skipped_runs": skipped}, indent=2) + "\n"
    else:
        text = render_markdown(sections, opts, title=title)
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir():
            raise ValueError(f"--out is a directory: {out}")
        if any(out.parent == r.data.run_dir.resolve() for r in runs):
            raise ValueError("--out must not point inside a run directory")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        _emit({"out": str(out), "format": args.format, "specs": [s["spec"] for s in sections],
               "runs": [r.name for r in runs], "skipped_runs": skipped})
    else:
        print(text, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("release-notes", help="release-notes markdown aggregated over several runs, grouped by spec",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", type=Path, default=None, help="run directories to include (read-only)")
    p.add_argument("--since", default=None,
                   help="include runs started at/after this date (YYYY-MM-DD[THH:MM]); alone it scans --runs-dir")
    p.add_argument("--runs-dir", type=Path, default=None, help="run root for --since (default: config report.out_dir)")
    p.add_argument("--include-dry-runs", action="store_true", help="also include dry (plan-only) runs")
    p.add_argument("--title", default=None, help='document heading (default "Release notes")')
    p.add_argument("--format", choices=FORMATS, default="md", help="output format (default md)")
    p.add_argument("--out", type=Path, default=None, help="write the notes here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_release_notes)
