"""Code owners of a migration: map every site to its CODEOWNERS owners and group work for review.

Usage::

    python -m ariadne owners --run runs/<run>                         # CODEOWNERS of the run's repo
    python -m ariadne owners --repo path/to/clone --spec specs/requests-to-httpx.json   # fresh AST scan
    python -m ariadne owners --run RUN --codeowners path/to/CODEOWNERS --format md
    python -m ariadne owners --run RUN --fail-unowned-high            # exit 1 if a high-risk site has no owner

The CODEOWNERS file is looked up like GitHub does (``.github/CODEOWNERS``, ``CODEOWNERS``,
``docs/CODEOWNERS``; first found) unless ``--codeowners`` names one. Patterns are gitignore-style,
the last matching rule wins, and a matching rule without owners clears ownership (parsing is
``ariadne.extract.schemas``). For each site the owners and the deciding rule (pattern and line)
are reported. Sites and batches are then grouped by owner for review assignment: per owner the
sites by risk, files, and batches that touch their files (a batch whose sites span several owners
is listed under each and marked ``shared``). Unowned sites at a risk level in
``unowned_risk_levels`` (default high) are listed as needing an owner.

Output is JSON on stdout or Markdown with ``--format md``; ``--out`` writes a copy (the only write).
Owner handles and paths pass through ``guard.policy.redact``. Exit codes: 0 ok, 1 ``--fail-unowned-high``
and unowned high-risk sites exist, 2 bad input.

Config (``features.owners``, all optional): ``unowned_risk_levels`` (["high"]), ``max_sites_per_owner`` (200).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ariadne.features._shared import md_cell_str as _cell

if TYPE_CHECKING:
    from ariadne.extract.schemas import OwnerRule

FEATURE = {
    "name": "owners",
    "summary": "map a run's sites to CODEOWNERS owners (last match wins); group sites/batches by owner "
               "for review; flag unowned high-risk sites; json|md",
    "commands": ["owners"],
}

DEFAULTS: dict[str, Any] = {
    "unowned_risk_levels": ["high"],
    "max_sites_per_owner": 200,
}

UNOWNED = "(unowned)"
_RISK_ORDER = {"high": 0, "medium": 1, "low": 2}


def load_rules(repo: Path | None, codeowners: Path | None) -> tuple[list[OwnerRule], str | None]:
    """(rules, file used); no file at all gives ([], None)."""
    from ariadne.extract.schemas import find_codeowners_file, parse_codeowners

    if codeowners is not None:
        path: Path | None = codeowners.expanduser()
        if not path.is_file():
            raise ValueError(f"CODEOWNERS file not found: {path}")
    else:
        path = find_codeowners_file(repo) if repo is not None else None
    if path is None:
        return [], None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        raise ValueError(f"cannot read {path}: {e}") from e
    return parse_codeowners(text), str(path)


def deciding_rule(path: str, rules: list[OwnerRule]) -> OwnerRule | None:
    """The last rule matching ``path`` (GitHub semantics), or None."""
    p = path.lstrip("/")
    return next((r for r in reversed(rules) if r.matches(p)), None)


def map_sites(sites: list[dict[str, Any]], rules: list[OwnerRule]) -> list[dict[str, Any]]:
    """One row per site with its owners and the deciding CODEOWNERS rule."""
    from ariadne.features._churn_hotspots_sites import site_id, site_risk
    from ariadne.guard.policy import redact

    rows = []
    for s in sites:
        rule = deciding_rule(str(s["path"]), rules)
        rows.append({
            "id": site_id(s), "path": str(s["path"]), "line": int(s["line"]), "risk": site_risk(s),
            "tags": [str(t) for t in s.get("tags") or []], "status": str(s.get("status") or ""),
            "snippet": redact(str(s.get("snippet") or "").strip())[:160],
            "owners": [redact(o) for o in rule.owners] if rule else [],
            "rule": {"pattern": rule.pattern, "line": rule.line} if rule else None,
        })
    return rows


def _batch_index(batches: list[dict[str, Any]]) -> dict[str, str]:
    return {sid: b["id"] for b in batches for sid in b["site_ids"]}


def group_by_owner(rows: list[dict[str, Any]], batches: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Per-owner workload: sites by risk, files, batches (``shared`` when other owners are in it)."""
    batch_of = _batch_index(batches)
    batch_owners: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["id"] in batch_of:
            batch_owners[batch_of[r["id"]]].update(r["owners"] or [UNOWNED])
    by_owner: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        for o in r["owners"] or [UNOWNED]:
            by_owner[o].append(r)
    meta = {b["id"]: b for b in batches}
    groups = []
    for owner, mine in by_owner.items():
        risks = Counter(r["risk"] for r in mine)
        bids = sorted({batch_of[r["id"]] for r in mine if r["id"] in batch_of})
        mine_sorted = sorted(mine, key=lambda r: (_RISK_ORDER.get(r["risk"], 3), r["path"], r["line"]))
        groups.append({
            "owner": owner,
            "n_sites": len(mine),
            "by_risk": {lvl: risks.get(lvl, 0) for lvl in ("high", "medium", "low")},
            "files": sorted({r["path"] for r in mine}),
            "batches": [{"id": b, "risk": meta[b]["risk"], "status": meta[b]["status"],
                         "n_sites": len(meta[b]["site_ids"]), "shared": len(batch_owners[b]) > 1,
                         "co_owners": sorted(batch_owners[b] - {owner})} for b in bids],
            "sites": [{k: r[k] for k in ("id", "path", "line", "risk", "status")} for r in mine_sorted[:cap]],
            "truncated": len(mine) > cap,
        })
    groups.sort(key=lambda g: (g["owner"] == UNOWNED, -g["by_risk"]["high"], -g["n_sites"], g["owner"]))
    return groups


def build_report(cfg: dict[str, Any], run: Path | None, repo: Path | None, spec: Path | None,
                 codeowners: Path | None, opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._churn_hotspots_sites import load_site_set

    ss = load_site_set(cfg, run, repo, spec, need_repo=codeowners is None)
    rules, used = load_rules(ss.repo, codeowners)
    rows = map_sites(ss.sites, rules)
    levels = set(opts["unowned_risk_levels"])
    unowned = [r for r in rows if not r["owners"]]
    flagged = [r for r in unowned if r["risk"] in levels]
    notes = list(ss.notes)
    if used is None:
        notes.append("no CODEOWNERS file found (looked in .github/, the repo root and docs/); every site is unowned")
    files = {r["path"]: r for r in rows}
    return {
        "repo": str(ss.repo) if ss.repo else None, "run": str(ss.run_dir) if ss.run_dir else None,
        "source": ss.source, "spec": ss.spec_id, "codeowners": used, "n_rules": len(rules),
        "n_sites": len(rows), "n_owned": len(rows) - len(unowned), "n_unowned": len(unowned),
        "n_owners": len({o for r in rows for o in r["owners"]}),
        "unowned_risk_levels": sorted(levels), "notes": notes,
        "owners": group_by_owner(rows, ss.batches, int(opts["max_sites_per_owner"])),
        "unowned_high_risk": flagged,
        "unowned_files": sorted(p for p, r in files.items() if not r["owners"]),
        "files": {p: {"owners": r["owners"], "rule": r["rule"]} for p, r in sorted(files.items())},
        "ok": not flagged,
    }


def to_markdown(report: dict[str, Any]) -> str:
    out = [f"# Review owners: {report['spec'] or 'sites'}", "",
           f"- CODEOWNERS: `{report['codeowners']}` ({report['n_rules']} rules)" if report["codeowners"]
           else "- CODEOWNERS: none found",
           f"- {report['n_sites']} sites: {report['n_owned']} owned, {report['n_unowned']} unowned; "
           f"{report['n_owners']} owner(s)", "",
           "| owner | sites | high | medium | low | files | batches |", "|---|---|---|---|---|---|---|"]
    for g in report["owners"]:
        r = g["by_risk"]
        batches = ", ".join(b["id"] + ("*" if b["shared"] else "") for b in g["batches"]) or "-"
        out.append(f"| {_cell(g['owner'])} | {g['n_sites']} | {r['high']} | {r['medium']} | {r['low']} "
                   f"| {len(g['files'])} | {batches} |")
    out += ["", "_`*` = batch shared with other owners._", ""]
    flagged = report["unowned_high_risk"]
    out.append(f"## Unowned sites at risk {', '.join(report['unowned_risk_levels'])} ({len(flagged)})")
    out.append("")
    out += [f"- `{r['path']}:{r['line']}` ({r['risk']}) `{_cell(r['snippet'])}`" for r in flagged] or ["_none_"]
    return "\n".join(out)


def cmd_owners(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    opts = feature_config(cfg, "owners", DEFAULTS)
    if args.risk_level:
        opts["unowned_risk_levels"] = args.risk_level
    bad = sorted(set(opts["unowned_risk_levels"]) - set(_RISK_ORDER))
    if bad:
        raise ValueError(f"unknown risk level(s) {bad}; use low, medium, high")
    if int(opts["max_sites_per_owner"]) < 1:
        raise ValueError("features.owners.max_sites_per_owner must be >= 1")
    report = build_report(cfg, args.run, args.repo, args.spec, args.codeowners, opts)
    text = to_markdown(report) if args.format == "md" else json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.format == "md":
        print(text)
    else:
        _emit(report)
    return 1 if args.fail_unowned_high and not report["ok"] else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("owners", help="map sites to CODEOWNERS owners, group sites/batches per owner for review")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, default=None, help="run dir whose sites.json/plan.json are mapped")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON: scan --repo for sites instead of a run")
    p.add_argument("--codeowners", type=Path, default=None, help="CODEOWNERS file to use instead of the repo's")
    p.add_argument("--risk-level", action="append", choices=tuple(_RISK_ORDER), metavar="LEVEL",
                   help="risk level whose unowned sites are flagged (repeatable; default high)")
    p.add_argument("--fail-unowned-high", action="store_true", help="exit 1 when a flagged unowned site exists")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.set_defaults(func=cmd_owners)
