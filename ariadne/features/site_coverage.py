"""Cross a run's migration sites with test coverage: which sites do the tests actually execute?

Usage::

    python -m ariadne site-coverage --run runs/<run> --coverage coverage.json
    python -m ariadne site-coverage --run runs/<run> --coverage coverage.json --min-risk medium \\
        --fail-on-uncovered medium --format markdown --out site-coverage.md
    python -m ariadne site-coverage --run runs/<run> --run-coverage            # dry run: shows commands
    python -m ariadne site-coverage --run runs/<run> --run-coverage --yes --coverage-dir /tmp/cov

Inputs: ``<run>/sites.json`` (falls back to ``report.json['sites']``) and a coverage.py JSON
report (``coverage json``: ``files -> {executed_lines, missing_lines, excluded_lines,
missing_branches?, summary}``). Coverage file keys may be repo-relative or absolute; absolute
keys are made relative to the repo (``--repo``, else the run's ``summary.json``/``report.json``),
and keys that still do not match are matched by unique path suffix.

Each site (its line plus any further lines of a multi-line snippet) is:

* ``covered``   -- some line of the site was executed (``partial`` when a branch from it was missed);
* ``uncovered`` -- the site's lines are executable but none ran;
* ``unknown``   -- the file is not in the report (configs, omitted tests) or the lines are not
  executable statements (comments, continuation lines, excluded code).

The output has per-site results, per-file coverage of site lines (plus the file's own
``percent_covered``), totals, and **risk-escalation suggestions**: uncovered sites whose risk is in
``features.site-coverage.escalate_risks`` (default high, medium) get a suggested risk one level up
(high stays high, flagged for manual review), because no test would catch a broken rewrite there.
``--escalated-sites PATH`` writes a copy of the sites with those suggestions applied (risk raised,
tag ``untested`` added) for re-planning; it never overwrites the run's own ``sites.json``.

``--run-coverage`` runs ``python -m coverage run -m pytest`` and ``coverage json`` in the repo
through the Guard, writing data and report under ``--coverage-dir`` (default ``<run>/coverage``).
pytest itself may still write caches in the repo, so it is a dry run unless ``--yes`` is given;
if coverage.py is not importable it is skipped and reported, and the sites come out ``unknown``.

Exit codes: 0 ok; 1 with ``--fail-on-uncovered RISK`` when an uncovered site has risk >= RISK;
2 bad input. All snippet text passes through ``guard.policy.redact``.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from ariadne.features._shared import pct as _pct, read_required_json as _read_json

FEATURE = {
    "name": "site-coverage",
    "summary": "cross a run's sites with a coverage.py JSON report: covered/uncovered/unknown, per-file "
               "site coverage, risk-escalation suggestions for untested sites",
    "commands": ["site-coverage"],
}

DEFAULTS: dict[str, Any] = {
    "escalate_risks": ["high", "medium"],
    "escalate_unknown_high": False,
    "escalation_tag": "untested",
    "snippet_chars": 160,
    "pytest_args": [],
}

RISKS = ("low", "medium", "high")
RISK_ORDER = {r: i for i, r in enumerate(RISKS)}
STATES = ("covered", "uncovered", "unknown")


def load_sites(run_dir: Path) -> list[dict[str, Any]]:
    """Sites from ``sites.json``, else ``report.json['sites']``; each must have ``path`` and ``line``."""
    if (run_dir / "sites.json").is_file():
        data = _read_json(run_dir / "sites.json", "sites file")
    elif (run_dir / "report.json").is_file():
        report = _read_json(run_dir / "report.json", "report")
        data = report.get("sites") if isinstance(report, dict) else None
    else:
        raise ValueError(f"run dir {run_dir} has no sites.json (or report.json with sites)")
    if not isinstance(data, list):
        raise ValueError(f"sites in {run_dir} must be a JSON list")
    for i, s in enumerate(data):
        if not isinstance(s, dict) or not isinstance(s.get("path"), str) or not isinstance(s.get("line"), int):
            raise ValueError(f"site #{i} in {run_dir} needs a string 'path' and an integer 'line'")
    return data


def run_repo(run_dir: Path) -> Path | None:
    """The target repo recorded by the run (``summary.json`` then ``report.json``), if any."""
    for name in ("summary.json", "report.json"):
        p = run_dir / name
        if p.is_file():
            try:
                repo = json.loads(p.read_text(encoding="utf-8")).get("repo")
            except (json.JSONDecodeError, AttributeError, UnicodeDecodeError):
                continue
            if isinstance(repo, str) and repo:
                return Path(repo)
    return None


def load_coverage(path: Path) -> dict[str, Any]:
    """A coverage.py JSON report; validates the ``files`` mapping."""
    data = _read_json(path, "coverage report")
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise ValueError(f"{path} is not a coverage.py JSON report (no 'files' object); create one with "
                         "`coverage json`")
    for name, entry in data["files"].items():
        if not isinstance(entry, dict) or not isinstance(entry.get("executed_lines", []), list):
            raise ValueError(f"coverage entry for {name!r} has no executed_lines list")
    return data


class FileCoverage:
    """Line sets of one measured file."""

    def __init__(self, key: str, entry: dict[str, Any]):
        self.key = key
        self.executed = set(_ints(entry.get("executed_lines")))
        self.missing = set(_ints(entry.get("missing_lines")))
        self.excluded = set(_ints(entry.get("excluded_lines")))
        self.partial_from = {b[0] for b in entry.get("missing_branches") or []
                             if isinstance(b, list) and b and isinstance(b[0], int)}
        summary = entry.get("summary") or {}
        pct = summary.get("percent_covered")
        self.percent = round(float(pct), 2) if isinstance(pct, (int, float)) else _pct(
            len(self.executed), len(self.executed) + len(self.missing))


def _ints(values: Any) -> list[int]:
    return [v for v in values or [] if isinstance(v, int)]


def _normalise_key(key: str, repo: Path | None) -> str:
    p = PurePosixPath(key.replace("\\", "/"))
    if p.is_absolute() and repo is not None:
        for root in {repo, repo.resolve()} if repo.exists() else {repo}:
            try:
                return p.relative_to(PurePosixPath(root.as_posix())).as_posix()
            except ValueError:
                continue
    return p.as_posix().removeprefix("./")


class CoverageIndex:
    """Look up a site's file in a coverage report by exact repo-relative path, then unique suffix."""

    def __init__(self, report: dict[str, Any], repo: Path | None):
        self.files: dict[str, FileCoverage] = {
            _normalise_key(k, repo): FileCoverage(k, v) for k, v in report["files"].items()}

    def find(self, site_path: str) -> FileCoverage | None:
        rel = site_path.replace("\\", "/").removeprefix("./")
        if rel in self.files:
            return self.files[rel]
        matches = [fc for key, fc in self.files.items()
                   if key.endswith("/" + rel) or rel.endswith("/" + key)]
        return matches[0] if len(matches) == 1 else None


def site_lines(site: dict[str, Any]) -> list[int]:
    """The site's line plus the extra lines of a multi-line snippet."""
    n = max(1, len(str(site.get("snippet") or "").splitlines()))
    return list(range(site["line"], site["line"] + n))


def classify_site(site: dict[str, Any], fc: FileCoverage | None) -> dict[str, Any]:
    """``{"coverage": covered|uncovered|unknown, "reason", "partial"}`` for one site."""
    if fc is None:
        return {"coverage": "unknown", "reason": "file not in coverage report", "partial": False}
    lines = site_lines(site)
    executed = [ln for ln in lines if ln in fc.executed]
    if executed:
        partial = any(ln in fc.partial_from for ln in executed)
        return {"coverage": "covered", "reason": f"line {executed[0]} executed" + (
            " (a branch from it was never taken)" if partial else ""), "partial": partial}
    if any(ln in fc.missing for ln in lines):
        return {"coverage": "uncovered", "reason": "executable line(s) never run by the tests", "partial": False}
    if any(ln in fc.excluded for ln in lines):
        return {"coverage": "unknown", "reason": "excluded from coverage", "partial": False}
    return {"coverage": "unknown", "reason": "not an executable statement line", "partial": False}


def escalation(site: dict[str, Any], state: str, opts: dict[str, Any]) -> dict[str, Any] | None:
    """A risk-escalation suggestion for an untested site, or None."""
    risk = site.get("risk", "medium")
    if state == "uncovered" and risk in opts["escalate_risks"]:
        reason = "no test executes this site; a broken rewrite would pass the test gate"
    elif state == "unknown" and risk == "high" and opts["escalate_unknown_high"]:
        reason = "high-risk site whose test coverage cannot be measured"
    else:
        return None
    up = RISKS[min(RISK_ORDER.get(risk, 1) + 1, len(RISKS) - 1)]
    action = ("manual review or a new test before migrating" if up == risk == "high"
              else f"raise risk {risk} -> {up}; add a test or review by hand")
    return {"site_id": site.get("id", f"{site['path']}#{site['line']}"), "path": site["path"],
            "line": site["line"], "risk": risk, "suggested_risk": up, "reason": reason, "action": action}


def _site_row(site: dict[str, Any], verdict: dict[str, Any], snippet_chars: int) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    snippet = redact(str(site.get("snippet") or "").strip())
    if len(snippet) > snippet_chars:
        snippet = snippet[: snippet_chars - 3] + "..."
    return {"id": site.get("id", ""), "path": site["path"], "line": site["line"], "risk": site.get("risk", "medium"),
            "status": site.get("status", ""), "tags": site.get("tags", []), "snippet": snippet, **verdict}


def _per_file(rows: list[dict[str, Any]], index: CoverageIndex) -> list[dict[str, Any]]:
    by_path: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_path.setdefault(r["path"], []).append(r)
    out = []
    for path, items in sorted(by_path.items()):
        counts = Counter(r["coverage"] for r in items)
        fc = index.find(path)
        out.append({
            "path": path, "in_report": fc is not None, "n_sites": len(items),
            **{s: counts.get(s, 0) for s in STATES},
            "site_coverage_pct": _pct(counts["covered"], counts["covered"] + counts["uncovered"]),
            "file_coverage_pct": fc.percent if fc else None,
            "uncovered_lines": sorted(r["line"] for r in items if r["coverage"] == "uncovered"),
        })
    return out


def _totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(r["coverage"] for r in rows)
    by_risk = {risk: {s: sum(1 for r in rows if r["risk"] == risk and r["coverage"] == s) for s in STATES}
               for risk in RISKS}
    return {"n_sites": len(rows), **{s: counts.get(s, 0) for s in STATES},
            "partial": sum(1 for r in rows if r.get("partial")),
            "site_coverage_pct": _pct(counts["covered"], counts["covered"] + counts["uncovered"]),
            "by_risk": by_risk}


def _filter(sites: list[dict[str, Any]], min_risk: str | None, statuses: list[str] | None) -> list[dict[str, Any]]:
    floor = RISK_ORDER[min_risk] if min_risk else 0
    return [s for s in sites if RISK_ORDER.get(s.get("risk", "medium"), 1) >= floor
            and (not statuses or s.get("status") in statuses)]


def cross(sites: list[dict[str, Any]], report: dict[str, Any] | None, repo: Path | None,
          opts: dict[str, Any]) -> dict[str, Any]:
    """The full site-coverage result for ``sites`` against a coverage report (None: all unknown)."""
    index = CoverageIndex(report or {"files": {}}, repo)
    rows, escalations = [], []
    for site in sites:
        fc = index.find(site["path"]) if report is not None else None
        verdict = classify_site(site, fc) if report is not None else {
            "coverage": "unknown", "reason": "no coverage data", "partial": False}
        rows.append(_site_row(site, verdict, int(opts["snippet_chars"])))
        suggestion = escalation(site, verdict["coverage"], opts)
        if suggestion:
            escalations.append(suggestion)
    meta = (report or {}).get("meta") or {}
    totals_cov = ((report or {}).get("totals") or {}).get("percent_covered")
    return {
        "coverage_meta": {"version": meta.get("version"), "timestamp": meta.get("timestamp"),
                          "branch_coverage": meta.get("branch_coverage"),
                          "n_files": len(index.files),
                          "percent_covered": round(totals_cov, 2) if isinstance(totals_cov, (int, float)) else None},
        "totals": _totals(rows),
        "files": _per_file(rows, index),
        "escalations": escalations,
        "sites": rows,
    }


def escalated_sites(sites: list[dict[str, Any]], escalations: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
    """A copy of ``sites`` with suggested risks applied and ``tag`` added to escalated sites."""
    by_id = {(e["path"], e["line"], e["site_id"]): e for e in escalations}
    out = []
    for s in sites:
        e = by_id.get((s["path"], s["line"], s.get("id", f"{s['path']}#{s['line']}")))
        if e is None:
            out.append(s)
            continue
        tags = list(s.get("tags", []))
        if tag and tag not in tags:
            tags.append(tag)
        out.append({**s, "risk": e["suggested_risk"], "tags": tags,
                    "risk_source": f"{s.get('risk_source', '')}+site-coverage".lstrip("+")})
    return out


def to_markdown(result: dict[str, Any]) -> str:
    """A compact markdown summary (totals, per-file table, escalations) for PRs or reports."""
    t = result["totals"]
    lines = [
        "# Site coverage", "",
        f"{t['n_sites']} sites: **{t['covered']} covered**, **{t['uncovered']} uncovered**, "
        f"{t['unknown']} unknown (site coverage {_fmt_pct(t['site_coverage_pct'])}).", "",
        "| file | sites | covered | uncovered | unknown | site cov | file cov |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in result["files"]:
        lines.append(f"| `{f['path']}` | {f['n_sites']} | {f['covered']} | {f['uncovered']} | {f['unknown']} | "
                     f"{_fmt_pct(f['site_coverage_pct'])} | {_fmt_pct(f['file_coverage_pct'])} |")
    if result["escalations"]:
        lines += ["", "## Risk escalations", "", "| site | risk | suggested | action |", "|---|---|---|---|"]
        for e in result["escalations"]:
            lines.append(f"| `{e['path']}:{e['line']}` | {e['risk']} | {e['suggested_risk']} | {e['action']} |")
    return "\n".join(lines) + "\n"


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1f}%"


def _python_for(cfg: dict[str, Any], explicit: str | None) -> str:
    if explicit:
        return explicit
    act = cfg.get("act", {})
    cmd = act.get("test_command") or []
    return str(act.get("python") or (cmd[0] if cmd and "python" in Path(str(cmd[0])).name else "python"))


def _maybe_run_coverage(args: argparse.Namespace, cfg: dict[str, Any], opts: dict[str, Any], run_dir: Path,
                        repo: Path | None) -> tuple[dict[str, Any], Path | None]:
    """Handle ``--run-coverage``: (info for the output, coverage.json path to use or None)."""
    from ariadne.features._site_coverage_run import planned_commands, run_coverage

    if repo is None or not repo.is_dir():
        raise ValueError("--run-coverage needs the target repo: pass --repo (the run did not record a usable one)")
    out_dir = (args.coverage_dir or run_dir / "coverage").resolve()
    python = _python_for(cfg, args.python)
    pytest_args = list(args.pytest_arg or opts["pytest_args"])
    if not args.yes:
        return {"status": "dry-run", "reason": "pass --yes to run the tests under coverage in the repo",
                "commands": planned_commands(python, out_dir, pytest_args)}, None
    timeout = float(cfg.get("act", {}).get("test_timeout_s", 900))
    info = run_coverage(repo.resolve(), cfg, out_dir, python=python, pytest_args=pytest_args, timeout=timeout)
    return info, Path(info["coverage_json"]) if info["status"] == "ok" else None


def _write_escalated(path: Path, run_dir: Path, sites: list[dict[str, Any]], result: dict[str, Any],
                     tag: str) -> str:
    target = path.resolve()
    if target == (run_dir / "sites.json").resolve():
        raise ValueError("--escalated-sites must not overwrite the run's own sites.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(escalated_sites(sites, result["escalations"], tag), indent=2) + "\n",
                      encoding="utf-8")
    return str(target)


def cmd_site_coverage(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    opts = feature_config(cfg, FEATURE["name"], DEFAULTS)
    run_dir = args.run.expanduser().resolve()
    if not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    if not args.coverage and not args.run_coverage:
        raise ValueError("pass --coverage coverage.json, or --run-coverage to produce one")
    sites = load_sites(run_dir)
    repo = args.repo.expanduser() if args.repo else run_repo(run_dir)

    run_info: dict[str, Any] | None = None
    cov_path = args.coverage.expanduser() if args.coverage else None
    if args.run_coverage:
        run_info, produced = _maybe_run_coverage(args, cfg, opts, run_dir, repo)
        cov_path = produced or cov_path
    report = load_coverage(cov_path) if cov_path else None

    selected = _filter(sites, args.min_risk, args.status)
    result = cross(selected, report, repo, opts)
    out: dict[str, Any] = {"run": str(run_dir), "repo": str(repo) if repo else None,
                           "coverage": str(cov_path) if cov_path else None,
                           "filters": {"min_risk": args.min_risk, "status": args.status or []}}
    if run_info is not None:
        out["run_coverage"] = run_info
    out.update(result)
    if args.escalated_sites:
        out["escalated_sites"] = _write_escalated(args.escalated_sites, run_dir, sites, result,
                                                  str(opts["escalation_tag"]))
    failing = _failing(result["sites"], args.fail_on_uncovered)
    # A requested coverage run that failed (tests timed out, `coverage json` broke) leaves every
    # site "unknown"; reporting that as a pass would hide the failure.
    coverage_failed = run_info is not None and run_info.get("status") == "failed"
    out["check"] = {"fail_on_uncovered": args.fail_on_uncovered, "n_failing": len(failing),
                    "coverage_failed": coverage_failed, "passed": not failing and not coverage_failed}

    text = to_markdown(out) if args.format == "markdown" else json.dumps(out, indent=2, default=str) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        _emit({"out": str(args.out.resolve()), "format": args.format, "totals": out["totals"],
               "n_escalations": len(out["escalations"]), "check": out["check"]})
    elif args.format == "markdown":
        print(text, end="")
    else:
        _emit(out)
    return 0 if out["check"]["passed"] else 1


def _failing(rows: list[dict[str, Any]], floor: str | None) -> list[dict[str, Any]]:
    if not floor:
        return []
    return [r for r in rows if r["coverage"] == "uncovered" and RISK_ORDER.get(r["risk"], 1) >= RISK_ORDER[floor]]


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("site-coverage", help="cross a run's sites with coverage.py JSON: covered/uncovered/unknown "
                                             "per site and file, plus risk escalations for untested sites")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, required=True, help="run directory with sites.json (or report.json)")
    p.add_argument("--coverage", type=Path, default=None, help="coverage.py JSON report (`coverage json`)")
    p.add_argument("--repo", type=Path, default=None,
                   help="target repo (default: the run's summary.json repo); used for absolute coverage paths")
    p.add_argument("--min-risk", choices=RISKS, default=None, help="only sites at or above this risk")
    p.add_argument("--status", action="append", default=None,
                   choices=("pending", "applied", "rolled_back", "skipped", "failed"),
                   help="only sites with this status (repeatable)")
    p.add_argument("--fail-on-uncovered", choices=RISKS, default=None,
                   help="exit 1 if an uncovered site has at least this risk")
    p.add_argument("--format", choices=("json", "markdown"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; a JSON summary goes to stdout")
    p.add_argument("--escalated-sites", type=Path, default=None,
                   help="write a copy of the sites with suggested escalations applied (never the run's sites.json)")
    p.add_argument("--run-coverage", action="store_true",
                   help="run `python -m coverage run -m pytest` + `coverage json` in the repo via the Guard")
    p.add_argument("--coverage-dir", type=Path, default=None,
                   help="where --run-coverage writes .coverage and coverage.json (default <run>/coverage)")
    p.add_argument("--python", default=None, help="interpreter for --run-coverage (default act.python / test_command)")
    p.add_argument("--pytest-arg", action="append", default=None, help="extra pytest argument (repeatable)")
    p.add_argument("--yes", action="store_true", help="really run --run-coverage (default: dry run)")
    p.set_defaults(func=cmd_site_coverage)
