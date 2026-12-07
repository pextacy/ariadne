"""Flakiness baseline before a migration (``ariadne flaky``).

Usage::

    python -m ariadne flaky --repo path/to/repo                       # 3 runs, JSON on stdout
    python -m ariadne flaky --repo R --runs 5 --out flaky.json        # also write the report
    python -m ariadne flaky --repo R --timeout 120 --select tests/test_api.py

The repo's configured test command (``act.test_command``) is run ``--runs`` times through
:class:`ariadne.guard.policy.Guard` with the configured timeout (``act.test_timeout_s`` or
``--timeout``). A migration's test gate assumes the suite is deterministic; a test that flips
between runs would make Ariadne keep a broken batch or roll back a good one, so this baseline
should be green and stable before ``ariadne migrate``.

For pytest commands ``-x``/``--maxfail`` are dropped (every test must run every time) and
``-rA --durations=0 --durations-min=0 -p no:cacheprovider --continue-on-collection-errors`` are
added: ``-rA`` lists every test's outcome, ``--durations`` times every test, and disabling the
cache provider keeps ``--lf``/``--sw`` state from leaking between runs. The guard forbids
``--junitxml`` (it writes to a chosen path), so per-test outcomes come from the ``-rA`` summary.
Counts and the summary line come from :func:`ariadne.act.runner.parse_pytest_output`.
Non-pytest commands get suite-level analysis only (pass/fail and duration per run).

The report (stdout, and ``--out``) holds every run (return code, counts, duration, summary),
``flaky_tests`` (outcome sequence, counts and pass rate of each test whose outcome varied; a
test absent from some runs counts as ``missing``), ``consistently_failing``,
``duration_outliers`` (tests whose duration coefficient of variation is at least
``duration_cv_threshold``), suite-level duration statistics and a verdict:

* ``stable``: at least two runs completed and agree on every outcome;
* ``flaky``: a test changed outcome, or the suite's pass/fail or counts changed;
* ``inconclusive``: fewer than two runs completed (guard block, timeout, missing executable)
  or no test ran.

Exit codes: 0 stable, 1 flaky or inconclusive, 2 bad input. The command only runs the tests
(which may write caches such as ``__pycache__`` in the repo, like any test run) and writes
``--out``. Text from test output is passed through ``guard.policy.redact``.
Config: ``features["flaky"]`` (see ``DEFAULTS``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "flaky",
    "summary": "flakiness baseline: run the test command N times via the guard, report tests whose "
               "outcome varies, duration variance and a stable/flaky verdict; exit 1 unless stable",
    "commands": ["flaky"],
}

DEFAULTS: dict[str, Any] = {
    "runs": 3,                     # default --runs
    "max_runs": 50,                # upper bound for --runs
    "duration_cv_threshold": 0.5,  # stdev/mean at or above which a test's duration is an outlier
    "min_duration_s": 0.05,        # tests always faster than this are never duration outliers
    "durations": True,             # add --durations=0 --durations-min=0 to pytest commands
    "output_tail_chars": 1500,     # output tail kept for runs that failed or errored
}

_MIN_RUNS = 2
_PYTEST_USAGE_ERROR = 4
_DURATION_FLAGS = ["--durations=0", "--durations-min=0"]


def build_argv(cfg: dict[str, Any], select: list[str] | None = None, *, durations: bool = True) -> list[str]:
    """The test command for one flakiness run (pytest gets per-test reporting flags)."""
    from ariadne.act.runner import DEFAULT_TEST_COMMAND, _is_pytest, _resolve_interpreter, _strip_exitfirst

    bad = [s for s in select or [] if not s or s.startswith("-")]
    if bad:
        raise ValueError(f"--select entries must be test node ids or paths, not options: {bad}")
    argv = [str(a) for a in (cfg.get("act", {}).get("test_command") or DEFAULT_TEST_COMMAND)]
    argv = _resolve_interpreter(argv, cfg)
    if _is_pytest(argv):
        argv = _strip_exitfirst(argv)
        argv.append("-rA")  # pytest keeps the last -r option
        if not any(argv[j:j + 2] == ["-p", "no:cacheprovider"] for j in range(len(argv))):
            argv += ["-p", "no:cacheprovider"]
        if "--continue-on-collection-errors" not in argv:
            argv.append("--continue-on-collection-errors")
        if durations:
            argv += _DURATION_FLAGS
    return argv + list(select or [])


def run_once(repo: Path, argv: list[str], guard: Any, timeout: float, *, tail_chars: int) -> dict[str, Any]:
    """Run ``argv`` once in ``repo`` through ``guard``; never raises for blocks, timeouts or OS errors."""
    from ariadne.act.runner import _is_pytest, parse_pytest_output
    from ariadne.features._flaky_detect_parse import parse_durations, parse_test_outcomes
    from ariadne.guard.policy import GuardBlocked, redact

    returncode: int | None = None
    output, error = "", ""
    t0 = time.monotonic()
    try:
        proc = guard.run(argv, cwd=repo, timeout=timeout)
        returncode = proc.returncode
        output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    except GuardBlocked as exc:
        error = f"guard-blocked: {exc}"
    except subprocess.TimeoutExpired:
        error = f"timeout after {timeout:g}s"
    except FileNotFoundError as exc:
        error = f"executable not found: {exc.filename or argv[0]}"
    except OSError as exc:
        error = f"could not start tests: {exc}"
    duration = round(time.monotonic() - t0, 3)
    pytest_run = _is_pytest(argv)
    parsed = parse_pytest_output(output) if pytest_run else {}
    passed = returncode == 0 and not error
    return {
        "returncode": -1 if returncode is None else returncode,
        "passed": passed,
        "tests_ran": returncode is not None and returncode != 5,
        "duration_s": duration,
        "summary": redact(parsed.get("summary") or error or _last_line(output)),
        "collected": parsed.get("collected", 0),
        "n_passed": parsed.get("n_passed", 0),
        "n_failed": parsed.get("n_failed", 0),
        "n_errors": parsed.get("n_errors", 0),
        "n_skipped": parsed.get("n_skipped", 0),
        "error": redact(error),
        "outcomes": parse_test_outcomes(output) if pytest_run else {},
        "durations": parse_durations(output) if pytest_run else {},
        "output_tail": "" if passed else redact(output[-tail_chars:]) if tail_chars > 0 else "",
        "_usage_error_durations": returncode == _PYTEST_USAGE_ERROR and "durations-min" in output,
    }


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _options(cfg: dict[str, Any], runs: int | None, timeout: float | None) -> tuple[dict[str, Any], int, float]:
    from ariadne.act.runner import DEFAULT_TIMEOUT_S
    from ariadne.features import feature_config

    fc = feature_config(cfg, "flaky", DEFAULTS)
    n = int(fc["runs"] if runs is None else runs)
    if not _MIN_RUNS <= n <= int(fc["max_runs"]):
        raise ValueError(f"--runs must be between {_MIN_RUNS} and {fc['max_runs']}, got {n}")
    t = float(cfg.get("act", {}).get("test_timeout_s", DEFAULT_TIMEOUT_S) if timeout is None else timeout)
    if t <= 0:
        raise ValueError(f"timeout must be positive, got {t:g}")
    return fc, n, t


def flaky_baseline(repo: Path, cfg: dict[str, Any], guard: Any, *, runs: int | None = None,
                   timeout: float | None = None, select: list[str] | None = None,
                   log: Any = None) -> dict[str, Any]:
    """Run the test command ``runs`` times and return the flakiness report."""
    from ariadne.features._flaky_detect_parse import analyse
    from ariadne.guard.policy import redact

    repo = Path(repo).resolve()
    if not repo.is_dir():
        raise ValueError(f"repo {repo} is not a directory")
    fc, n_runs, t = _options(cfg, runs, timeout)
    durations = bool(fc["durations"])
    argv = build_argv(cfg, select, durations=durations)
    results: list[dict[str, Any]] = []
    for i in range(n_runs):
        res = run_once(repo, argv, guard, t, tail_chars=int(fc["output_tail_chars"]))
        if durations and res["_usage_error_durations"]:
            # Older pytest without --durations-min: drop the duration flags and redo this run.
            durations = False
            argv = build_argv(cfg, select, durations=False)
            res = run_once(repo, argv, guard, t, tail_chars=int(fc["output_tail_chars"]))
        res.pop("_usage_error_durations")
        results.append(res)
        if log is not None:
            log.event("flaky.run", index=i + 1, returncode=res["returncode"], passed=res["passed"],
                      duration_s=res["duration_s"], summary=res["summary"], error=res["error"])
    analysis = analyse(results, cv_threshold=float(fc["duration_cv_threshold"]),
                       min_duration_s=float(fc["min_duration_s"]), min_runs=_MIN_RUNS)
    return {
        "feature": "flaky",
        "repo": str(repo),
        "argv": [redact(a) for a in argv],
        "timeout_s": t,
        "n_runs": n_runs,
        **analysis,
        "runs": [_run_view(i, r) for i, r in enumerate(results, 1)],
    }


def _run_view(index: int, run: dict[str, Any]) -> dict[str, Any]:
    """A run as reported: per-test tables are summarised (they live in ``flaky_tests``)."""
    view = {"run": index, **{k: v for k, v in run.items() if k not in ("outcomes", "durations")}}
    view["n_tests_reported"] = len(run["outcomes"])
    if not view["output_tail"]:
        view.pop("output_tail")
    return view


def cmd_flaky(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    cfg = _config(args)
    log = EventLog(None)
    sie = SIE(cfg, log, mode="offline")
    try:
        guard = Guard(cfg, sie, log, repo=args.repo.resolve())
        report = flaky_baseline(args.repo, cfg, guard, runs=args.runs, timeout=args.timeout,
                                select=args.select, log=log)
    finally:
        sie.close()
    if args.out:
        out = args.out.resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str) + "\n")
        report["out"] = str(out)
    _emit(report)
    return 0 if report["verdict"] == "stable" else 1


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("flaky", help="flakiness baseline: run the tests N times and compare outcomes",
                       description="Run the repo's test command several times through the guard and "
                                   "report tests whose outcome or duration varies. Exit 0 stable, "
                                   "1 flaky/inconclusive, 2 bad input.")
    _common(p, spec=False)
    p.add_argument("--runs", type=int, default=None,
                   help=f"number of test runs (default: config features.flaky.runs = {DEFAULTS['runs']})")
    p.add_argument("--timeout", type=float, default=None,
                   help="seconds per run (default: config act.test_timeout_s)")
    p.add_argument("--select", nargs="+", default=None, metavar="NODE",
                   help="only run these test paths / node ids")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.set_defaults(func=cmd_flaky)
