"""HTTP timeout and redirect audit for HTTP-client migrations (``ariadne timeout-audit``).

Usage::

    python -m ariadne timeout-audit --repo path/to/repo                  # JSON report on stdout
    python -m ariadne timeout-audit --repo R --format md --out audit.md  # markdown report to a file
    python -m ariadne timeout-audit --repo R --min-severity medium --skip-tests --fail-on medium

Every ``.py`` file of the repo is parsed (``ast``); calls are resolved through the file's imports
and through objects built by a known constructor (``s = requests.Session()``,
``self.client = client or httpx.Client(...)``, ``with aiohttp.ClientSession() as s``, parameters
annotated ``requests.Session``). Audited APIs: requests (module helpers, ``Session``), httpx
(module helpers, ``Client``/``AsyncClient``), urllib3 (``request``, ``PoolManager``, connection
pools), aiohttp (``request``, ``ClientSession``), ``urllib.request.urlopen`` and
``http.client.HTTP(S)Connection``. Positional timeouts (``urlopen(url, data, 10)``,
``Session.request(m, u, ..., 8th arg)``, ``HTTPConnection(host, port, 10)``) count as explicit.

Rules (each finding has a severity high/medium/low/info, a message, a ``fix`` and often a
``suggestion``: the call re-rendered with the fix applied):

* ``missing-timeout``: requests/urllib3/urllib call that can block forever. For requests it also
  records the httpx behaviour change (5 s default instead of no timeout).
* ``implicit-default-timeout``: relies on httpx's 5 s or aiohttp's 300 s default.
* ``timeout-none``: ``timeout=None`` disables the timeout.
* ``constructor-without-timeout``: Session/Client/pool built without a timeout.
* ``invalid-timeout-shape``: a requests-style ``(connect, read)`` tuple passed to httpx, or a bare
  number passed to aiohttp.
* ``redirect-default-change``: a requests call relying on redirects being followed (httpx does not).
* ``implicit-no-follow-redirects``: an httpx call without ``follow_redirects`` (silences with config
  ``report_httpx_redirects: false``).
* ``wrong-redirect-kwarg``: ``allow_redirects=`` to httpx or ``follow_redirects=`` to requests.
* ``rename-redirect-kwarg``: ``allow_redirects=`` that must become ``follow_redirects=``.

A call whose lines contain an allow marker (``timeout-audit: ignore``) is suppressed. A missing
timeout on a call that also passes ``*args``/``**kwargs`` is downgraded one severity level.
Source text in the report goes through ``guard.policy.redact``. The command only reads the repo;
``--out`` is its sole write.

Exit codes: 0 no finding at or above ``--fail-on`` (default high), 1 such findings exist, 2 bad
input. Config: ``features["timeout-audit"]`` (see ``DEFAULTS``).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "timeout-audit",
    "summary": "HTTP timeout/redirect audit (requests, httpx, urllib3, aiohttp, urllib): missing or None "
               "timeouts, requests->httpx default changes, per-finding severity and fix; exit 1 on findings",
    "commands": ["timeout-audit"],
}

DEFAULTS: dict[str, Any] = {
    "suggested_timeout": 10.0,        # seconds used in suggested fixes
    "fail_on": "high",                # lowest severity that makes the exit code 1
    "min_severity": "info",           # findings below this are not reported
    "skip_tests": False,              # ignore files under tests/ and test_*.py
    "report_httpx_redirects": True,   # emit implicit-no-follow-redirects for httpx calls
    "disabled_rules": [],
    "exclude_dirs": [],               # added to the standard excludes (.git, .venv, build, ...)
    "allow_markers": ["timeout-audit: ignore"],
    "text_chars": 160,
    "max_findings": 1000,
}

FORMATS = ("json", "md")


def _severity(value: Any, what: str) -> str:
    from ariadne.features._timeout_audit_scan import SEVERITIES

    value = str(value).strip().lower()
    if value not in SEVERITIES:
        raise ValueError(f"{what} must be one of {', '.join(SEVERITIES)}, got {value!r}")
    return value


def resolve_options(cfg: dict[str, Any] | None, args: argparse.Namespace | None = None) -> dict[str, Any]:
    """Defaults <- config ``features.timeout-audit`` <- CLI flags, validated."""
    from ariadne.features import feature_config
    from ariadne.features._timeout_audit_scan import RULES

    opts = feature_config(cfg, "timeout-audit", DEFAULTS)
    if args is not None:
        for key in ("fail_on", "min_severity", "suggested_timeout"):
            if getattr(args, key, None) is not None:
                opts[key] = getattr(args, key)
        if getattr(args, "skip_tests", False):
            opts["skip_tests"] = True
        if getattr(args, "disable_rule", None):
            opts["disabled_rules"] = [*opts["disabled_rules"], *args.disable_rule]
        if getattr(args, "exclude_dir", None):
            opts["exclude_dirs"] = [*opts["exclude_dirs"], *args.exclude_dir]
    opts["fail_on"] = _severity(opts["fail_on"], "fail_on")
    opts["min_severity"] = _severity(opts["min_severity"], "min_severity")
    try:
        opts["suggested_timeout"] = float(opts["suggested_timeout"])
    except (TypeError, ValueError) as e:
        raise ValueError(f"suggested_timeout must be a number, got {opts['suggested_timeout']!r}") from e
    if opts["suggested_timeout"] <= 0:
        raise ValueError("suggested_timeout must be > 0")
    unknown = sorted(set(opts["disabled_rules"]) - set(RULES))
    if unknown:
        raise ValueError(f"unknown rule(s) {unknown}; known: {', '.join(RULES)}")
    if int(opts["max_findings"]) < 1:
        raise ValueError("max_findings must be >= 1")
    return opts


def audit_repo(repo: Path, opts: dict[str, Any]) -> dict[str, Any]:
    """Scan every Python file of ``repo`` and build the JSON report."""
    from ariadne.eval.groundtruth import DEFAULT_EXCLUDE_DIRS, _iter_py_files, _read_source
    from ariadne.features._timeout_audit_check import scan_source
    from ariadne.features._timeout_audit_scan import SEVERITIES, is_test_path

    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    floor = SEVERITIES.index(opts["min_severity"])
    findings: list[Any] = []
    errors: list[dict[str, str]] = []
    n_files = suppressed = 0
    for path in _iter_py_files(repo, set(DEFAULT_EXCLUDE_DIRS) | set(opts["exclude_dirs"])):
        rel = path.relative_to(repo).as_posix()
        if opts["skip_tests"] and is_test_path(rel):
            continue
        n_files += 1
        try:
            found, hidden = scan_source(_read_source(path), rel, opts)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        suppressed += hidden
        findings.extend(f for f in found if SEVERITIES.index(f.severity) <= floor)
    return build_report(repo, findings, n_files, errors, suppressed, opts)


def build_report(repo: Path, findings: list[Any], n_files: int, errors: list[dict[str, str]], suppressed: int,
                 opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._timeout_audit_scan import SEVERITIES

    order = {s: i for i, s in enumerate(SEVERITIES)}
    findings = sorted(findings, key=lambda f: (order[f.severity], f.path, f.line, f.col, f.rule))
    gate = order[opts["fail_on"]]
    failing = sum(order[f.severity] <= gate for f in findings)
    limit = int(opts["max_findings"])
    return {
        "repo": str(repo),
        "files_scanned": n_files,
        "files_with_findings": len({f.path for f in findings}),
        "parse_errors": errors,
        "suppressed": suppressed,
        "counts": {
            "total": len(findings),
            "by_severity": {s: sum(f.severity == s for f in findings) for s in SEVERITIES},
            "by_rule": dict(Counter(f.rule for f in findings).most_common()),
            "by_library": dict(Counter(f.library for f in findings).most_common()),
            "behaviour_changes": sum(f.behaviour_change is not None for f in findings),
            "in_tests": sum(f.in_test for f in findings),
        },
        "fail_on": opts["fail_on"],
        "failing": failing,
        "ok": failing == 0,
        "findings": [f.to_dict() for f in findings[:limit]],
        "truncated": len(findings) > limit,
    }


def _cell(text: Any) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: dict[str, Any]) -> str:
    """A PR-ready markdown version of the report."""
    c = report["counts"]
    sev = c["by_severity"]
    lines = [
        "# HTTP timeout audit",
        "",
        f"- Repo: `{report['repo']}`",
        f"- Files scanned: {report['files_scanned']} ({report['files_with_findings']} with findings, "
        f"{len(report['parse_errors'])} unparsable)",
        f"- Findings: {c['total']} (high {sev['high']}, medium {sev['medium']}, low {sev['low']}, "
        f"info {sev['info']}); suppressed: {report['suppressed']}",
        f"- Behaviour changes under httpx: {c['behaviour_changes']}",
        f"- Gate: fail on `{report['fail_on']}` and above: **{'PASS' if report['ok'] else 'FAIL'}** "
        f"({report['failing']} failing)",
        "",
    ]
    if c["by_rule"]:
        lines += ["## By rule", "", "| Rule | Count |", "|---|---:|"]
        lines += [f"| `{r}` | {n} |" for r, n in c["by_rule"].items()]
        lines.append("")
    if report["findings"]:
        lines += ["## Findings", "", "| Severity | Location | Rule | Code | Problem | Fix |", "|---|---|---|---|---|---|"]
        for f in report["findings"]:
            problem = f["message"] + (f" **Behaviour change:** {f['behaviour_change']}" if f["behaviour_change"] else "")
            fix = f["fix"] + (f" Suggested: `{f['extra']['suggestion']}`" if f.get("extra", {}).get("suggestion") else "")
            lines.append(f"| {f['severity']} | `{_cell(f['path'])}:{f['line']}` | `{f['rule']}` | "
                         f"`{_cell(f['code'])}` | {_cell(problem)} | {_cell(fix)} |")
        lines.append("")
        if report["truncated"]:
            lines += [f"_Only the first {len(report['findings'])} findings are listed._", ""]
    if report["parse_errors"]:
        lines += ["## Unparsable files", ""]
        lines += [f"- `{e['path']}`: {_cell(e['error'])}" for e in report["parse_errors"]]
        lines.append("")
    return "\n".join(lines)


def cmd_timeout_audit(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit

    opts = resolve_options(_config(args), args)
    report = audit_repo(args.repo, opts)
    text = render_markdown(report) if args.format == "md" else json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        _emit({"out": str(args.out), "format": args.format, "total": report["counts"]["total"],
               "failing": report["failing"], "ok": report["ok"]})
    elif args.format == "md":
        print(text)
    else:
        _emit(report)
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    from ariadne.features._timeout_audit_scan import RULES, SEVERITIES

    p = sub.add_parser("timeout-audit",
                       help="audit HTTP calls for missing/None timeouts and requests->httpx timeout and "
                            "redirect default changes; exit 1 on findings at --fail-on or above")
    p.add_argument("--repo", type=Path, required=True, help="repository to scan (read-only)")
    p.add_argument("--format", choices=FORMATS, default="json", help="report format (default json)")
    p.add_argument("--out", type=Path, default=None,
                   help="write the report here; stdout then gets a short JSON summary")
    p.add_argument("--fail-on", choices=SEVERITIES, default=None,
                   help="lowest severity that makes the exit code 1 (default high)")
    p.add_argument("--min-severity", choices=SEVERITIES, default=None,
                   help="do not report findings below this severity (default info)")
    p.add_argument("--suggested-timeout", type=float, default=None,
                   help="seconds used in suggested fixes (default 10)")
    p.add_argument("--skip-tests", action="store_true", help="ignore test files (tests/, test_*.py, conftest.py)")
    p.add_argument("--disable-rule", action="append", choices=RULES, metavar="RULE",
                   help=f"drop a rule (repeatable): {', '.join(RULES)}")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. --set features.timeout-audit.suggested_timeout=30")
    p.set_defaults(func=cmd_timeout_audit)
