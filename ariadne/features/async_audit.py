"""Async audit: find blocking calls made directly inside ``async def`` bodies.

Usage::

    python -m ariadne async-audit --repo path/to/repo
    python -m ariadne async-audit --repo R --spec specs/requests-to-httpx.json --strict
    python -m ariadne async-audit --repo R --min-severity medium --out audit.json

Every ``.py`` file of the repo is parsed (``ast``). Inside each ``async def`` (but not inside
nested sync ``def``/``lambda`` bodies, which typically run in an executor) calls are resolved
through the file's imports and matched against:

* the spec's ``source_api`` (with ``--spec``): e.g. ``requests.get`` in a coroutine; exception and
  response types are skipped because referencing them does no I/O. The suggestion is derived from
  the matching ``target_api`` entry, made async (``httpx.Client`` -> ``httpx.AsyncClient``);
* a catalog of known blocking calls: ``requests.*``, sync ``httpx`` helpers, ``time.sleep``,
  ``urllib.request.urlopen``, ``subprocess.*``, ``os.system``, blocking sockets and DB drivers,
  ``shutil`` and builtin ``open()`` file I/O (low severity; ``check_open: false`` drops it);
* synchronous HTTP clients built in async code (``requests.Session()``, ``httpx.Client()``,
  ``urllib3.PoolManager()``...), plus method calls on variables bound to them in the same body
  (``s = requests.Session(); s.get(url)``).

Each finding carries a ``suggestion`` (``await asyncio.sleep``, ``httpx.AsyncClient``,
``asyncio.create_subprocess_exec``...). A line ending in ``# noqa: async-audit`` or
``# async-audit: ignore`` is suppressed. Source text in the output passes through
``guard.policy.redact``. The command only reads the repo; ``--out`` is its sole write.

Exit codes: 0 ok (or findings without ``--strict``); 1 findings at or above ``--min-severity``
with ``--strict``; 2 bad input.

Config (``features.async-audit``, all optional): ``blocking_calls`` (extra ``{pattern: {category,
severity, suggestion, client}}`` entries, checked first), ``ignore_calls`` (patterns never
reported), ``check_open``, ``include_tests``, ``exclude_dirs``, ``min_severity``, ``max_findings``.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "async-audit",
    "summary": "find blocking calls (spec source_api, requests, time.sleep, urlopen, subprocess, open...) "
               "and sync HTTP clients inside async def bodies, with async replacements",
    "commands": ["async-audit"],
}

DEFAULTS: dict[str, Any] = {
    "blocking_calls": {},
    "ignore_calls": [],
    "check_open": True,
    "include_tests": True,
    "exclude_dirs": [],
    "min_severity": "low",
    "max_findings": 1000,
}

_HTTPX_ASYNC = "httpx.AsyncClient (async with httpx.AsyncClient() as client: await client.get(...))"
_TO_THREAD = "await asyncio.to_thread(...)"

# (pattern, category, severity, suggestion, client); order matters: first match wins
CATALOG: tuple[tuple[str, str, str, str, bool], ...] = (
    ("requests.Session", "http", "medium", _HTTPX_ASYNC, True),
    ("requests.session", "http", "medium", _HTTPX_ASYNC, True),
    ("httpx.Client", "http", "medium", "httpx.AsyncClient", True),
    ("urllib3.PoolManager", "http", "medium", _HTTPX_ASYNC + " or aiohttp.ClientSession", True),
    ("http.client.HTTPConnection", "http", "medium", "asyncio.open_connection or httpx.AsyncClient", True),
    ("http.client.HTTPSConnection", "http", "medium", "asyncio.open_connection or httpx.AsyncClient", True),
    ("requests.*", "http", "high", _HTTPX_ASYNC + " or aiohttp", False),
    ("httpx.get", "http", "high", "await client.get(...) on an httpx.AsyncClient", False),
    ("httpx.post", "http", "high", "await client.post(...) on an httpx.AsyncClient", False),
    ("httpx.put", "http", "high", "await client.put(...) on an httpx.AsyncClient", False),
    ("httpx.patch", "http", "high", "await client.patch(...) on an httpx.AsyncClient", False),
    ("httpx.delete", "http", "high", "await client.delete(...) on an httpx.AsyncClient", False),
    ("httpx.head", "http", "high", "await client.head(...) on an httpx.AsyncClient", False),
    ("httpx.options", "http", "high", "await client.options(...) on an httpx.AsyncClient", False),
    ("httpx.request", "http", "high", "await client.request(...) on an httpx.AsyncClient", False),
    ("httpx.stream", "http", "high", "async with client.stream(...) on an httpx.AsyncClient", False),
    ("urllib.request.urlopen", "http", "high", _HTTPX_ASYNC + " or aiohttp", False),
    ("urllib.request.urlretrieve", "http", "high", _HTTPX_ASYNC + " streaming to a file", False),
    ("urllib3.request", "http", "high", _HTTPX_ASYNC, False),
    ("time.sleep", "sleep", "high", "await asyncio.sleep(...)", False),
    ("subprocess.Popen", "subprocess", "medium", "await asyncio.create_subprocess_exec(...)", False),
    ("subprocess.*", "subprocess", "high", "await asyncio.create_subprocess_exec(...) then await proc.communicate()", False),
    ("os.system", "subprocess", "high", "await asyncio.create_subprocess_shell(...)", False),
    ("os.popen", "subprocess", "high", "await asyncio.create_subprocess_shell(..., stdout=PIPE)", False),
    ("os.wait", "subprocess", "high", "await proc.wait() on an asyncio subprocess", False),
    ("socket.create_connection", "network", "high", "await asyncio.open_connection(...)", False),
    ("socket.getaddrinfo", "network", "medium", "await loop.getaddrinfo(...)", False),
    ("socket.gethostbyname", "network", "medium", "await loop.getaddrinfo(...)", False),
    ("smtplib.SMTP", "network", "medium", "aiosmtplib or " + _TO_THREAD, False),
    ("smtplib.SMTP_SSL", "network", "medium", "aiosmtplib or " + _TO_THREAD, False),
    ("ftplib.FTP", "network", "medium", "aioftp or " + _TO_THREAD, False),
    ("sqlite3.connect", "database", "medium", "aiosqlite or " + _TO_THREAD, False),
    ("psycopg2.connect", "database", "medium", "psycopg AsyncConnection or asyncpg", False),
    ("pymysql.connect", "database", "medium", "aiomysql or asyncmy", False),
    ("shutil.*", "file-io", "low", _TO_THREAD, False),
    ("input", "stdin", "medium", "read stdin via asyncio streams or " + _TO_THREAD, False),
    ("open", "file-io", "low", "aiofiles.open(...) or move the file I/O into " + _TO_THREAD, False),
)


def async_suggestion(target: str) -> str:
    """Async counterpart of a spec ``target_api`` entry."""
    if target.startswith("httpx."):
        last = target.rsplit(".", 1)[-1]
        if last in ("Client", "AsyncClient"):
            return "httpx.AsyncClient"
        if last.islower():
            return f"await client.{last}(...) on an httpx.AsyncClient"
        return "httpx.AsyncClient"
    if target:
        return f"an async variant of {target}, or {_TO_THREAD}"
    return f"an async library, or {_TO_THREAD}"


def spec_rules(spec: Any, catalog: list[Any]) -> list[Any]:
    """One rule per callable ``source_api`` entry; client-ness comes from the catalog."""
    from ariadne.features._async_audit_scan import Rule, is_io_call_name

    rules: list[Any] = []
    targets = list(spec.target_api or [])
    for i, src in enumerate(spec.source_api or []):
        src = (src or "").strip()
        if not src or not is_io_call_name(src):
            continue
        known = next((r for r in catalog if r.matches(src)), None)
        client = bool(known and known.client) or src.rsplit(".", 1)[-1] in ("Session", "session", "Client")
        target = targets[i].strip() if i < len(targets) and isinstance(targets[i], str) else ""
        rules.append(Rule(pattern=src, category=f"spec:{spec.id}", severity="medium" if client else "high",
                          suggestion=async_suggestion(target), client=client, source="spec"))
    return rules


def _config_rules(extra: Any) -> list[Any]:
    from ariadne.features._async_audit_scan import SEVERITIES, Rule

    if not isinstance(extra, dict):
        raise ValueError("features.async-audit.blocking_calls must be an object {pattern: {...}}")
    rules = []
    for pattern, info in extra.items():
        info = info if isinstance(info, dict) else {}
        severity = info.get("severity", "high")
        if severity not in SEVERITIES:
            raise ValueError(f"blocking_calls[{pattern!r}].severity must be one of {SEVERITIES}")
        rules.append(Rule(pattern=str(pattern), category=str(info.get("category", "custom")), severity=severity,
                          suggestion=str(info.get("suggestion", _TO_THREAD)), client=bool(info.get("client")),
                          source="config"))
    return rules


def build_rules(fcfg: dict[str, Any], spec: Any | None) -> list[Any]:
    """Config rules, then spec rules, then the catalog, minus ``ignore_calls`` (and ``open``)."""
    from ariadne.features._async_audit_scan import Rule

    catalog = [Rule(p, c, s, sug, cl) for p, c, s, sug, cl in CATALOG]
    if not fcfg.get("check_open", True):
        catalog = [r for r in catalog if r.pattern != "open"]
    rules = _config_rules(fcfg.get("blocking_calls") or {})
    if spec is not None:
        rules += spec_rules(spec, catalog)
    rules += catalog
    ignored = {str(p) for p in fcfg.get("ignore_calls") or []}
    return [r for r in rules if r.pattern not in ignored]


def _is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    name = parts[-1]
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py" \
        or any(p in ("test", "tests") for p in parts[:-1])


def scan_repo(repo: Path, rules: list[Any], fcfg: dict[str, Any]) -> dict[str, Any]:
    """Findings (as dicts, redacted, ignored calls removed) and counters for every ``.py`` file."""
    from ariadne.eval.groundtruth import DEFAULT_EXCLUDE_DIRS, _iter_py_files, _read_source
    from ariadne.features._async_audit_scan import pattern_matches, scan_source
    from ariadne.guard.policy import redact

    ignored = [str(p) for p in fcfg.get("ignore_calls") or []]
    findings: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    n_files = n_async = 0
    for path in _iter_py_files(repo, set(DEFAULT_EXCLUDE_DIRS) | set(fcfg.get("exclude_dirs") or [])):
        rel = path.relative_to(repo).as_posix()
        if not fcfg.get("include_tests", True) and _is_test_path(rel):
            continue
        n_files += 1
        try:
            found, n = scan_source(_read_source(path), rel, rules)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": redact(f"{type(e).__name__}: {e}")})
            continue
        n_async += n
        for f in found:
            if any(pattern_matches(p, f.call) for p in ignored):
                continue
            d = f.to_dict()
            d["text"] = redact(d["text"])
            findings.append(d)
    return {"files_scanned": n_files, "async_functions": n_async, "findings": findings, "parse_errors": errors}


def filter_severity(findings: list[dict[str, Any]], minimum: str) -> list[dict[str, Any]]:
    from ariadne.features._async_audit_scan import SEVERITIES

    if minimum not in SEVERITIES:
        raise ValueError(f"min severity must be one of {SEVERITIES}, got {minimum!r}")
    floor = SEVERITIES.index(minimum)
    return [f for f in findings if SEVERITIES.index(f["severity"]) >= floor]


def audit(repo: Path, spec: Any | None, fcfg: dict[str, Any], min_severity: str) -> dict[str, Any]:
    """The full report for ``repo``."""
    scan = scan_repo(repo, build_rules(fcfg, spec), fcfg)
    findings = filter_severity(scan["findings"], min_severity)
    max_n = int(fcfg.get("max_findings") or 0)
    shown = findings[:max_n] if max_n > 0 else findings
    return {
        "repo": str(repo),
        "spec": getattr(spec, "id", None),
        "min_severity": min_severity,
        "files_scanned": scan["files_scanned"],
        "async_functions": scan["async_functions"],
        "n_findings": len(findings),
        "by_severity": dict(Counter(f["severity"] for f in findings)),
        "by_kind": dict(Counter(f["kind"] for f in findings)),
        "by_category": dict(Counter(f["category"] for f in findings)),
        "by_file": dict(Counter(f["path"] for f in findings).most_common()),
        "truncated": len(shown) < len(findings),
        "findings": shown,
        "parse_errors": scan["parse_errors"],
    }


def cmd_async_audit(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.pipeline import load_spec

    fcfg = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    if args.exclude_dir:
        fcfg["exclude_dirs"] = list(fcfg.get("exclude_dirs") or []) + args.exclude_dir
    if args.no_open:
        fcfg["check_open"] = False
    if args.skip_tests:
        fcfg["include_tests"] = False
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    spec = load_spec(args.spec) if args.spec is not None else None
    report = audit(repo, spec, fcfg, args.min_severity or str(fcfg.get("min_severity") or "low"))
    report["strict"] = bool(args.strict)
    failed = bool(args.strict and report["n_findings"])
    report["status"] = "fail" if failed else ("findings" if report["n_findings"] else "clean")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    _emit(report)
    return 1 if failed else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("async-audit", help=FEATURE["summary"],
                       description="Find blocking calls inside async def bodies and suggest async replacements.")
    _common(p, repo=True, spec=False)
    p.add_argument("--spec", type=Path, default=None,
                   help="MigrationSpec JSON whose source_api calls also count as blocking (optional)")
    p.add_argument("--strict", action="store_true", help="exit 1 when any finding is reported")
    p.add_argument("--min-severity", choices=("low", "medium", "high"), default=None,
                   help="report only findings at or above this severity (default: config, else low)")
    p.add_argument("--no-open", action="store_true", help="do not report builtin open() file I/O")
    p.add_argument("--skip-tests", action="store_true", help="ignore test files and test/ directories")
    p.add_argument("--exclude-dir", action="append", default=[], metavar="NAME",
                   help="directory name to skip (repeatable, added to the standard excludes)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report to this file")
    p.set_defaults(func=cmd_async_audit)
