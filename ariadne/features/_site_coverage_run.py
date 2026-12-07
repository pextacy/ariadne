"""Run coverage.py in a target repo through the Guard (helper for ``site-coverage --run-coverage``).

Commands executed (all ``shell=False`` via :meth:`ariadne.guard.policy.Guard.run`)::

    <python> -m coverage --version
    <python> -m coverage run --data-file=<out>/.coverage -m pytest -q [pytest args...]
    <python> -m coverage json --data-file=<out>/.coverage -o <out>/coverage.json

The coverage data file and the JSON report are written to ``out_dir``, never into the repo.
Only these three narrow argv prefixes are added (in memory) to the guard allow-list; deny
patterns, the SIE guard and the pytest argument rules still apply.
"""
from __future__ import annotations

import copy
import re
import subprocess
from pathlib import Path
from typing import Any

MIN_COVERAGE_VERSION = (6, 3)  # first release with --data-file on run/json
_VERSION_RE = re.compile(r"version\s+(\d+)\.(\d+)")


# Added to the guard allow-list in memory; Guard maps any trusted interpreter to "python".
COVERAGE_ALLOW_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("python", "-m", "coverage", "--version"),
    ("python", "-m", "coverage", "run"),
    ("python", "-m", "coverage", "json"),
)


def planned_commands(python: str, out_dir: Path, pytest_args: list[str]) -> list[list[str]]:
    """The exact argv lists ``run_coverage`` would execute, in order."""
    data = f"--data-file={out_dir / '.coverage'}"
    return [
        [python, "-m", "coverage", "--version"],
        [python, "-m", "coverage", "run", data, "-m", "pytest", "-q", *pytest_args],
        [python, "-m", "coverage", "json", data, "-o", str(out_dir / "coverage.json")],
    ]


def _guard_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    guard = out.setdefault("guard", {})
    allow = list(guard.get("allow", []))
    for prefix in map(list, COVERAGE_ALLOW_PREFIXES):
        if prefix not in allow:
            allow.append(prefix)
    guard["allow"] = allow
    return out


def _pytest_arg_problems(pytest_args: list[str], repo: Path) -> list[str]:
    from ariadne.guard.policy import argument_problems

    return argument_problems(["python", "-m", "pytest", *pytest_args], repo)


def _tail(text: str, n: int = 15) -> str:
    from ariadne.guard.policy import redact

    return redact("\n".join((text or "").strip().splitlines()[-n:]))


def parse_version(text: str) -> tuple[int, int] | None:
    """``Coverage.py, version 7.4.0 ...`` -> (7, 4)."""
    m = _VERSION_RE.search(text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def run_coverage(repo: Path, cfg: dict[str, Any], out_dir: Path, *, python: str, pytest_args: list[str],
                 timeout: float) -> dict[str, Any]:
    """Run the tests under coverage and write ``out_dir/coverage.json``.

    Returns ``{"status": "ok"|"skipped"|"failed", "reason", "coverage_json", "commands", ...}``.
    ``skipped`` means coverage.py is not importable (or too old) for ``python``; a guard refusal
    raises :class:`ariadne.guard.policy.GuardBlocked`.
    """
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    problems = _pytest_arg_problems(pytest_args, repo)
    if problems:
        raise ValueError("pytest arguments refused: " + "; ".join(problems))
    out_dir.mkdir(parents=True, exist_ok=True)
    gcfg = _guard_cfg(cfg)
    log = EventLog(None)
    sie = SIE(gcfg, log, mode="offline")
    try:
        guard = Guard(gcfg, sie, log, repo=repo)
        version_cmd, run_cmd, json_cmd = planned_commands(python, out_dir, pytest_args)
        result: dict[str, Any] = {"python": python, "out_dir": str(out_dir), "commands": []}
        try:
            proc = guard.run(version_cmd, repo, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            return {**result, "status": "skipped", "reason": f"cannot start {python}: {type(e).__name__}"}
        result["commands"].append({"argv": version_cmd, "returncode": proc.returncode})
        version = parse_version(proc.stdout) if proc.returncode == 0 else None
        if version is None:
            return {**result, "status": "skipped",
                    "reason": f"coverage.py is not importable by {python}: {_tail(proc.stderr or proc.stdout, 3)}"}
        if version < MIN_COVERAGE_VERSION:
            return {**result, "status": "skipped",
                    "reason": f"coverage.py {version[0]}.{version[1]} is older than 6.3 (no --data-file)"}
        result["coverage_version"] = f"{version[0]}.{version[1]}"
        try:
            tests = guard.run(run_cmd, repo, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {**result, "status": "failed", "reason": f"tests timed out after {timeout:g}s"}
        result["commands"].append({"argv": run_cmd, "returncode": tests.returncode,
                                   "output_tail": _tail(tests.stdout)})
        report = guard.run(json_cmd, repo, timeout=120)
        result["commands"].append({"argv": json_cmd, "returncode": report.returncode})
        out_json = out_dir / "coverage.json"
        if report.returncode != 0 or not out_json.is_file():
            return {**result, "status": "failed",
                    "reason": f"coverage json failed: {_tail(report.stderr or report.stdout, 5)}"}
        return {**result, "status": "ok", "tests_returncode": tests.returncode, "coverage_json": str(out_json)}
    finally:
        sie.close()
