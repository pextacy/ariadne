"""Migration hotspots: rank files by git churn x site density x complexity.

A file that changes often, holds many (risky) migration sites and wraps them in complex
functions is where a migration is most likely to conflict with ongoing work and to break.

Usage::

    python -m ariadne hotspots --run runs/<run>                       # sites.json; repo from summary.json
    python -m ariadne hotspots --repo path/to/clone --spec specs/requests-to-httpx.json
    python -m ariadne hotspots --run RUN --since "6 months ago" --top 10 --format md

Per file (only files with sites are ranked)::

    churn term       1 + ln(1 + commits)            commits touching the file since --since
                     (churn_metric "lines": 1 + log10(1 + lines added + deleted))
    site term        sqrt(weighted sites x (1 + weighted sites per 100 non-blank lines))
                     weights per risk level (low 1, medium 2, high 3 by default)
    complexity term  1 + ln(max cyclomatic complexity of the functions enclosing a site)
    score            churn term x site term x complexity term

Churn comes from ``git log --numstat --relative --no-renames --since=...`` run read-only through
:class:`ariadne.guard.policy.Guard` in the repo. When the repo is not a git work tree (or git is
missing or blocked) the churn term is 1 for every file and the report says why. Each row carries a
human-readable ``why``. Output is JSON on stdout, or a Markdown table with ``--format md``;
``--out`` also writes it to a file (the only write). Exit codes: 0 ok, 2 bad input.

Config (``features.hotspots`` in config/ariadne.json, all optional): ``since`` (default
"12 months ago"), ``top`` (20), ``churn_metric`` ("commits" | "lines"), ``risk_weights``
({low, medium, high}), ``git_timeout_s`` (60).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "hotspots",
    "summary": "rank files by git churn x site density x complexity (git log via the guard, "
               "sites from a run or an AST scan); explained table, json|md",
    "commands": ["hotspots"],
}

DEFAULTS: dict[str, Any] = {
    "since": "12 months ago",
    "top": 20,
    "churn_metric": "commits",
    "risk_weights": {"low": 1.0, "medium": 2.0, "high": 3.0},
    "git_timeout_s": 60,
}

_COMMIT_MARK = "@@commit\t"   # numstat rows are "added<TAB>deleted<TAB>path"; commit headers start with this


def options(cfg: dict[str, Any] | None) -> dict[str, Any]:
    from ariadne.features import feature_config

    opts = feature_config(cfg, "hotspots", DEFAULTS)
    if opts["churn_metric"] not in ("commits", "lines"):
        raise ValueError(f"features.hotspots.churn_metric must be 'commits' or 'lines', got {opts['churn_metric']!r}")
    weights = {**DEFAULTS["risk_weights"], **(opts.get("risk_weights") or {})}
    if any(not isinstance(v, (int, float)) or v < 0 for v in weights.values()):
        raise ValueError("features.hotspots.risk_weights must map risk levels to numbers >= 0")
    opts["risk_weights"] = weights
    if int(opts["top"]) < 0:
        raise ValueError("top must be >= 0")
    return opts


@dataclass
class FileChurn:
    commits: int = 0
    added: int = 0
    deleted: int = 0
    last_ts: int = 0
    authors: set[str] = field(default_factory=set)

    @property
    def lines(self) -> int:
        return self.added + self.deleted


def parse_numstat(text: str) -> tuple[dict[str, FileChurn], int]:
    """(path -> churn, commits seen) from ``git log --numstat --format=@@commit<TAB>%H<TAB>%at<TAB>%an``."""
    from ariadne.features.affected_tests import unquote_git_path

    files: dict[str, FileChurn] = defaultdict(FileChurn)
    commits = 0
    ts, author = 0, ""
    for raw in text.split("\n"):
        if raw.startswith(_COMMIT_MARK):
            parts = raw[len(_COMMIT_MARK):].split("\t", 2)
            commits += 1
            ts = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            author = parts[2] if len(parts) > 2 else ""
            continue
        cols = raw.split("\t")
        if len(cols) != 3 or not cols[2]:
            continue
        fc = files[unquote_git_path(cols[2])]
        fc.commits += 1
        fc.added += int(cols[0]) if cols[0].isdigit() else 0   # "-" for binary files
        fc.deleted += int(cols[1]) if cols[1].isdigit() else 0
        fc.last_ts = max(fc.last_ts, ts)
        if author:
            fc.authors.add(author)
    return dict(files), commits


def git_churn(cfg: dict[str, Any], repo: Path, since: str, timeout: float) -> tuple[dict[str, FileChurn] | None, dict[str, Any]]:
    """(churn by repo-relative path or None, status) via read-only git commands through the guard."""
    from ariadne.features._doctor_repo import make_guard
    from ariadne.guard.policy import GuardBlocked, redact

    guard = make_guard(cfg, repo)
    status: dict[str, Any] = {"available": False, "since": since}
    try:
        probe = guard.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=repo, timeout=timeout)
        if probe.returncode != 0 or probe.stdout.strip() != "true":
            return None, {**status, "reason": "not a git work tree; churn ignored"}
        proc = guard.run(["git", "log", "--numstat", "--relative", "--no-renames",
                          f"--format={_COMMIT_MARK}%H\t%at\t%an", f"--since={since}"],
                         cwd=repo, timeout=timeout)
    except GuardBlocked as e:
        return None, {**status, "reason": f"guard blocked git: {redact(str(e))[:300]}"}
    except subprocess.TimeoutExpired:
        return None, {**status, "reason": f"git timed out after {timeout}s"}
    except OSError as e:
        return None, {**status, "reason": f"git could not run: {redact(str(e))[:300]}"}
    if proc.returncode != 0:
        err = redact((proc.stderr or proc.stdout or "").strip())[:300]
        return None, {**status, "reason": f"git log failed (rc={proc.returncode}): {err}"}
    files, commits = parse_numstat(proc.stdout)
    return files, {**status, "available": True, "commits": commits, "files_touched": len(files)}


def churn_term(fc: FileChurn | None, metric: str) -> float:
    if fc is None:
        return 1.0
    return 1 + (math.log1p(fc.commits) if metric == "commits" else math.log10(1 + fc.lines))


def site_term(weighted: float, loc: int) -> tuple[float, float]:
    """(term, weighted sites per 100 non-blank lines)."""
    density = 100.0 * weighted / max(loc, 1)
    return math.sqrt(weighted * (1 + density)), density


def complexity_term(cc: int) -> float:
    return 1 + math.log(max(cc, 1))


def _iso(ts: int) -> str | None:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds") if ts else None


def _loc(repo: Path, rel: str) -> int:
    path = (repo / rel).resolve()
    if not path.is_relative_to(repo) or not path.is_file():
        return 0
    try:
        return sum(1 for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
    except OSError:
        return 0


def _why(row: dict[str, Any], churn_available: bool, metric: str) -> list[str]:
    risks = ", ".join(f"{n} {r}" for r, n in row["sites_by_risk"].items() if n)
    out = [f"{row['n_sites']} site(s) ({risks}); {row['density']:.2f} weighted per 100 lines of {row['loc']}"]
    c = row["churn"]
    if not churn_available:
        out.insert(0, "no churn data")
    elif c is None:
        out.insert(0, "not changed in the window")
    else:
        lead = f"{c['commits']} commit(s)" if metric == "commits" else f"{c['lines']} line(s) changed"
        out.insert(0, f"{lead} by {c['authors']} author(s) (+{c['added']}/-{c['deleted']})")
    fn = row["function"]
    out.append(f"max cyclomatic {row['max_cyclomatic']} in {fn}" if fn else "sites at module level or non-Python")
    return out


def rank(repo: Path, sites: list[dict[str, Any]], churn: dict[str, FileChurn] | None,
         opts: dict[str, Any]) -> list[dict[str, Any]]:
    """One scored row per file with sites, highest score first."""
    from ariadne.features._churn_hotspots_sites import enclosing_functions, site_id, site_risk

    funcs = enclosing_functions(repo, sites)
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sites:
        by_file[str(s["path"])].append(s)
    rows = []
    for rel, group in by_file.items():
        counts = {r: 0 for r in ("low", "medium", "high")}
        for s in group:
            counts[site_risk(s)] += 1
        weighted = sum(opts["risk_weights"][r] * n for r, n in counts.items())
        loc = _loc(repo, rel)
        s_term, density = site_term(weighted, loc)
        enclosing = [f for f in (funcs.get(site_id(s)) for s in group) if f]
        top_fn = max(enclosing, key=lambda f: f.cyclomatic, default=None)
        cc = top_fn.cyclomatic if top_fn else 1
        fc = churn.get(rel) if churn is not None else None
        c_term = churn_term(fc, opts["churn_metric"])
        x_term = complexity_term(cc)
        row = {
            "path": rel, "n_sites": len(group), "sites_by_risk": counts, "weighted_sites": round(weighted, 2),
            "loc": loc, "density": round(density, 3), "max_cyclomatic": cc,
            "function": top_fn.qualname if top_fn else None,
            "churn": None if fc is None else {"commits": fc.commits, "added": fc.added, "deleted": fc.deleted,
                                              "lines": fc.lines, "authors": len(fc.authors), "last_change": _iso(fc.last_ts)},
            "terms": {"churn": round(c_term, 3), "sites": round(s_term, 3), "complexity": round(x_term, 3)},
            "score": round(c_term * s_term * x_term, 3),
        }
        row["why"] = _why(row, churn is not None, opts["churn_metric"])
        rows.append(row)
    rows.sort(key=lambda r: (-r["score"], r["path"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def build_report(cfg: dict[str, Any], run: Path | None, repo: Path | None, spec: Path | None,
                 opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._churn_hotspots_sites import load_site_set
    from ariadne.guard.policy import redact

    ss = load_site_set(cfg, run, repo, spec)
    if ss.repo is None:
        raise ValueError("no repo: pass --repo")
    churn, status = git_churn(cfg, ss.repo, str(opts["since"]), float(opts["git_timeout_s"]))
    rows = rank(ss.repo, ss.sites, churn, opts)
    top = int(opts["top"])
    for r in rows:
        r["path"] = redact(r["path"])
        r["why"] = [redact(w) for w in r["why"]]
    return {
        "repo": str(ss.repo), "run": str(ss.run_dir) if ss.run_dir else None, "source": ss.source,
        "spec": ss.spec_id, "churn": status, "churn_metric": opts["churn_metric"],
        "risk_weights": opts["risk_weights"],
        "formula": "score = churn term x site term x complexity term (see `ariadne hotspots --help`)",
        "n_sites": len(ss.sites), "n_files": len(rows), "notes": ss.notes,
        "files": rows[:top] if top else rows, "truncated": bool(top) and len(rows) > top,
    }


def to_markdown(report: dict[str, Any]) -> str:
    ch = report["churn"]
    churn_line = (f"git churn since {ch['since']}: {ch['commits']} commit(s), {ch['files_touched']} file(s) touched"
                  if ch["available"] else f"churn unavailable: {ch.get('reason', '')}")
    out = [f"# Migration hotspots: {report['spec'] or 'sites'}", "",
           f"- repo: `{report['repo']}` ({report['source']}, {report['n_sites']} sites in {report['n_files']} files)",
           f"- {churn_line}", f"- {report['formula']}", "",
           "| # | file | score | churn | sites | complexity | why |", "|---|---|---|---|---|---|---|"]
    for r in report["files"]:
        t = r["terms"]
        why = "; ".join(r["why"]).replace("|", "\\|")
        path = r["path"].replace("|", "\\|")
        out.append(f"| {r['rank']} | `{path}` | {r['score']:.2f} | {t['churn']:.2f} | {t['sites']:.2f} "
                   f"| {t['complexity']:.2f} | {why} |")
    if report["truncated"]:
        out += ["", f"_Showing the top {len(report['files'])} of {report['n_files']} files._"]
    return "\n".join(out)


def cmd_hotspots(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit

    cfg = _config(args)
    opts = options(cfg)
    if args.since is not None:
        if not args.since.strip() or args.since.startswith("-"):
            raise ValueError("--since must be a git date such as '6 months ago' or 2026-01-01")
        opts["since"] = args.since
    if args.top is not None:
        if args.top < 0:
            raise ValueError("--top must be >= 0")
        opts["top"] = args.top
    if args.churn_metric:
        opts["churn_metric"] = args.churn_metric
    report = build_report(cfg, args.run, args.repo, args.spec, opts)
    text = to_markdown(report) if args.format == "md" else json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.format == "md":
        print(text)
    else:
        _emit(report)
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("hotspots", help="rank files by git churn x site density x complexity, with reasons")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, default=None, help="run dir whose sites.json is ranked")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON: scan --repo for sites instead of a run")
    p.add_argument("--since", default=None, help="git churn window, e.g. '6 months ago' (default 12 months ago)")
    p.add_argument("--churn-metric", choices=("commits", "lines"), default=None,
                   help="churn measured in commits (default) or lines added+deleted")
    p.add_argument("--top", type=int, default=None, help="files listed (default 20; 0 = all)")
    p.add_argument("--format", choices=("json", "md"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.set_defaults(func=cmd_hotspots)
