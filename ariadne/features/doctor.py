"""Environment health check: is this machine ready to run an Ariadne migration?

Checks, each reported as ``ok`` / ``warn`` / ``fail`` / ``skip`` with a hint:

* ``python``           interpreter version (>= 3.12 by default)
* ``package:<name>``   numpy, tree_sitter, tree_sitter_python, httpx (required) and
                       sie_sdk, anthropic (optional: offline fallbacks exist), with versions
* ``config``           the config loads, has the required sections, valid modes/regexes
* ``sie``/``sie:models`` SIE ``/readyz`` with a short timeout, then the state of every
                       configured model (skipped with ``--offline`` or ``sie.mode=offline``)
* ``anthropic``        credential PRESENCE only (env var or SDK credential chain); the
                       value is never read into the output
* ``runs-dir``         ``report.out_dir`` is (or can be created) writable; nothing is written
* ``git``              git is installed
* ``repo``, ``repo:git``, ``repo:tests`` (with ``--repo``) the target is a writable dir,
                       a clean git checkout, and its test command resolves and passes the guard

Nothing is modified: no files are written, the only command run inside the target is
``git status`` through the guard, and the test command is resolved but never executed.

Usage::

    ariadne doctor                              # JSON report; exit 1 if any check fails
    ariadne doctor --repo workspace/targets/simple-salesforce
    ariadne doctor --offline --format text      # skip SIE + Anthropic, readable table
    ariadne doctor --strict                     # warnings also give exit 1
    ariadne doctor --only sie --only anthropic  # run a subset (check groups, exact names)

Config (``features.doctor``, all optional): ``probe_timeout_s`` (2.0), ``git_timeout_s``
(10), ``min_python`` ([3, 12]).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "doctor",
    "summary": "environment health check: python, packages, config, SIE, Anthropic credential, runs dir, git, target repo",
    "commands": ["doctor"],
}

DEFAULTS: dict[str, Any] = {"probe_timeout_s": 2.0, "git_timeout_s": 10, "min_python": [3, 12]}

GROUPS = ("python", "package", "config", "sie", "anthropic", "runs-dir", "git", "repo")
_MARK = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL", "skip": "SKIP"}


def _load_cfg(args: argparse.Namespace) -> tuple[dict[str, Any] | None, str | None, str]:
    """(config or None, error, path shown). A broken config is a check result, not a crash."""
    from ariadne.cli import apply_overrides
    from ariadne.core.config import DEFAULT_CONFIG, load_config

    path = str(args.config or DEFAULT_CONFIG)
    try:
        return apply_overrides(load_config(args.config), args.set), None, path
    except ValueError as e:  # bad JSON (JSONDecodeError) or a bad --set
        return None, f"{type(e).__name__}: {e}", path
    except OSError as e:
        return None, f"{type(e).__name__}: {e.strerror or e}", path


def _wanted(group: str, only: list[str] | None) -> bool:
    return not only or group in only


def run_checks(args: argparse.Namespace) -> list[Any]:
    """Run every selected check; a check that crashes is reported as a failure."""
    from ariadne.features import feature_config
    from ariadne.features import _doctor_checks as dc
    from ariadne.features._doctor_repo import check_repo

    cfg, cfg_error, cfg_path = _load_cfg(args)
    usable = cfg if cfg is not None else {}
    fc = feature_config(usable, "doctor", DEFAULTS)
    probe_timeout = float(args.timeout if args.timeout is not None else fc["probe_timeout_s"])
    git_timeout = float(fc["git_timeout_s"])
    min_py = tuple(int(x) for x in fc["min_python"])[:2]
    mode = "offline" if args.offline else args.mode
    git_state: dict[str, bool] = {}

    def git_check() -> list[Any]:
        c = dc.check_git(git_timeout)
        git_state["ok"] = c.status == dc.OK
        return [c]

    def repo_check() -> list[Any]:
        git_ok = git_state["ok"] if "ok" in git_state else dc.git_version(git_timeout) is not None
        return check_repo(usable, args.repo, git_ok, git_timeout)

    steps: list[tuple[str, Any]] = [
        ("python", lambda: [dc.check_python(min_py)]),
        ("package", dc.check_packages),
        ("config", lambda: [dc.check_config(cfg, cfg_error, cfg_path)]),
        ("sie", lambda: dc.check_sie(usable, mode, probe_timeout)),
        ("anthropic", lambda: [dc.check_anthropic(usable, args.offline)]),
        ("runs-dir", lambda: [dc.check_runs_dir(usable)]),
        ("git", git_check),
        ("repo", repo_check),
    ]
    results: list[Any] = []
    for group, fn in steps:
        if not _wanted(group, args.only):
            continue
        try:
            results.extend(fn())
        except Exception as e:  # one broken check must not hide the others
            from ariadne.guard.policy import redact

            results.append(dc.Check(group, dc.FAIL, f"check crashed: {type(e).__name__}: {redact(str(e))[:300]}",
                                    "this is a bug in the check or a badly broken environment"))
    return results


def summarize(checks: list[Any], strict: bool) -> dict[str, Any]:
    counts = {s: sum(1 for c in checks if c.status == s) for s in ("ok", "warn", "fail", "skip")}
    healthy = counts["fail"] == 0 and (not strict or counts["warn"] == 0)
    return {"ok": healthy, "counts": counts, "strict": strict, "checks": [c.to_dict() for c in checks]}


def render_text(report: dict[str, Any]) -> str:
    width = max((len(c["name"]) for c in report["checks"]), default=4)
    lines = []
    for c in report["checks"]:
        lines.append(f"[{_MARK.get(c['status'], c['status'])}] {c['name']:<{width}}  {c['detail']}")
        if c["hint"] and c["status"] in ("warn", "fail"):
            lines.append(f"       {'':<{width}}  hint: {c['hint']}")
    n = report["counts"]
    verdict = "healthy" if report["ok"] else "problems found"
    lines.append(f"\n{verdict}: {n['ok']} ok, {n['warn']} warn, {n['fail']} fail, {n['skip']} skipped")
    return "\n".join(lines)


def cmd_doctor(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    if args.repo is not None and not str(args.repo).strip():
        raise ValueError("--repo must not be empty")
    if args.timeout is not None and args.timeout <= 0:
        raise ValueError("--timeout must be > 0")
    report = summarize(run_checks(args), args.strict)
    if args.format == "text":
        print(render_text(report))
    else:
        _emit(report)
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("doctor", help="environment health check (python, packages, config, SIE, credentials, "
                                      "runs dir, git, optional target repo); exit 1 if any check fails")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--offline", action="store_true", help="skip the SIE and Anthropic checks (offline run)")
    p.add_argument("--mode", choices=("auto", "live", "offline"), default=None,
                   help="SIE mode to check against (default: config sie.mode); 'live' makes an unreachable SIE a failure")
    p.add_argument("--repo", type=Path, default=None, help="also check this target repository")
    p.add_argument("--timeout", type=float, default=None, help="SIE probe timeout in seconds (default 2.0)")
    p.add_argument("--only", action="append", choices=GROUPS, help="run only this check group (repeatable)")
    p.add_argument("--strict", action="store_true", help="exit 1 on warnings too")
    p.add_argument("--format", choices=("json", "text"), default="json", help="output format (default json)")
    p.set_defaults(func=cmd_doctor)
