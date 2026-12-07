"""Export a run's sites (or a residue scan) as a GitLab Code Quality report.

Usage::

    python -m ariadne codequality --run runs/<run>                          # report JSON on stdout
    python -m ariadne codequality --run runs/<run> --out gl-code-quality-report.json
    python -m ariadne codequality --repo . --spec specs/requests-to-httpx.json --check   # residue scan
    python -m ariadne codequality --run R --source residue --include-expected --min-risk medium

GitLab reads the report from a job artifact (``artifacts: reports: codequality: <file>``) and shows
each issue in merge-request widgets and diffs. Every finding becomes one issue::

    {"type": "issue", "description": ..., "check_name": "ariadne/requests.get",
     "fingerprint": "<sha256>", "severity": "critical",
     "categories": ["Compatibility"], "location": {"path": "pkg/api.py", "lines": {"begin": 10}}}

* ``--source sites`` (default with ``--run`` alone): every confirmed site, ``check_name`` is the
  ``source_api`` symbol it uses;
* ``--source residue`` (default when ``--repo``/``--spec`` is given): what still references the
  spec's ``source_api``; with ``--run`` residue the run skipped on purpose is dropped unless
  ``--include-expected``; ``check_name`` is ``ariadne/residue/<kind>``.

``severity`` comes from the finding's risk (high=critical, medium=major, low=minor; configurable via
``features.codequality.severity_map``). ``fingerprint`` is a sha256 of path, symbol and the
whitespace-normalised line text (plus an occurrence counter for exact duplicates), so it survives
edits that only shift lines. All repo text passes through ``guard.policy.redact``.

Exit codes: 0 ok; 1 with ``--check`` when at least one issue was exported; 2 bad input. The command
only reads the run/repo; ``--out`` is its only write.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "codequality",
    "summary": "export a run's sites or a residue scan as a GitLab Code Quality report (severity from risk, "
               "line-independent fingerprints)",
    "commands": ["codequality"],
}

SEVERITIES = ("info", "minor", "major", "critical", "blocker")
DEFAULTS: dict[str, Any] = {
    "severity_map": {"high": "critical", "medium": "major", "low": "minor"},
    "categories": ["Compatibility"],
    "description_chars": 1000,
}


def severity(risk: str, severity_map: dict[str, str]) -> str:
    """The Code Quality severity for a risk level."""
    sev = severity_map.get(risk) or "major"
    if sev not in SEVERITIES:
        raise ValueError(f"codequality: severity {sev!r} for risk {risk!r} is not one of {SEVERITIES}")
    return sev


def _description(f: Any, limit: int) -> str:
    text = f.message
    if f.text:
        text += f" Code: {f.text}"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def build_issues(findings: list[Any], opts: dict[str, Any]) -> list[dict[str, Any]]:
    """Code Quality issues for findings, in the order given."""
    from ariadne.features._codequality_export_findings import fingerprints

    limit = int(opts["description_chars"])
    if limit < 20:
        raise ValueError("codequality: description_chars must be >= 20")
    issues = []
    for f, fp in zip(findings, fingerprints(findings)):
        issues.append({
            "type": "issue",
            "description": _description(f, limit),
            "check_name": f.check_name,
            "fingerprint": fp,
            "severity": severity(f.risk, opts["severity_map"]),
            "categories": list(opts["categories"]),
            "location": {"path": f.path, "lines": {"begin": f.line}},
        })
    return issues


def validate_issues(issues: Any) -> list[str]:
    """Problems against the fields GitLab requires (empty list means valid)."""
    if not isinstance(issues, list):
        return ["report: must be a JSON array"]
    errs: list[str] = []
    seen: set[str] = set()
    for i, issue in enumerate(issues):
        where = f"[{i}]"
        if not isinstance(issue, dict):
            errs.append(f"{where}: not an object")
            continue
        for key in ("description", "check_name", "fingerprint"):
            if not isinstance(issue.get(key), str) or not issue[key]:
                errs.append(f"{where}: {key} must be a non-empty string")
        if issue.get("severity") not in SEVERITIES:
            errs.append(f"{where}: severity {issue.get('severity')!r} is not one of {SEVERITIES}")
        loc = issue.get("location") or {}
        if not isinstance(loc.get("path"), str) or not loc["path"] or loc["path"].startswith("/"):
            errs.append(f"{where}: location.path must be a repo-relative path")
        begin = (loc.get("lines") or {}).get("begin")
        if not isinstance(begin, int) or begin < 1:
            errs.append(f"{where}: location.lines.begin must be an integer >= 1")
        fp = issue.get("fingerprint")
        if fp in seen:
            errs.append(f"{where}: duplicate fingerprint {fp}")
        seen.add(fp)
    return errs


def cmd_codequality(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._codequality_export_findings import collect

    cfg = _config(args)
    opts = feature_config(cfg, FEATURE["name"], DEFAULTS)
    findings, ctx = collect(args, cfg)
    issues = build_issues(findings, opts)
    problems = validate_issues(issues)
    if problems:
        raise RuntimeError(f"generated Code Quality report is invalid: {problems[:5]}")
    text = json.dumps(issues, indent=2) + "\n"
    if args.out is None:
        print(text, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        _emit({**ctx, "out": str(args.out.resolve()), "n_issues": len(issues),
               "severities": dict(Counter(i["severity"] for i in issues)),
               "files": len({i["location"]["path"] for i in issues})})
    return 1 if args.check and issues else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common
    from ariadne.features._codequality_export_findings import add_source_args

    p = sub.add_parser("codequality", help="export a run's sites or a residue scan as a GitLab Code Quality report")
    _common(p, repo=False, spec=False)
    add_source_args(p)
    p.add_argument("--out", type=Path, default=None, help="write the report here (default: stdout)")
    p.add_argument("--check", action="store_true", help="exit 1 when at least one issue is exported")
    p.set_defaults(func=cmd_codequality)
