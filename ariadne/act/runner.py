"""Test gate and batch executor.

``run_tests`` runs the configured test command (``act.test_command``) through the
guard and parses pytest's summary. ``execute_plan`` applies a plan batch by batch:
plan edits, guard-check them, snapshot, apply, test, then keep or roll back.

Gate semantics:
- If the baseline run (before any edit) is green, a batch is kept only if the
  test run after it is green.
- If the baseline is red, a batch is kept only if it introduces no new failing
  test node ids (from pytest ``-rfE`` output) compared with the baseline, so
  pre-existing failures never block the migration. In that mode ``-x`` /
  ``--maxfail`` are dropped and ``--continue-on-collection-errors`` is added so
  every failure is visible and one broken test module does not hide the rest.

A single batch failure never raises; it is recorded on the batch and its sites.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.act.editor import EditConflict, EditSyntaxError, apply_edits
from ariadne.act.workspace import Workspace, WorkspaceError
from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import Batch, Edit, Plan, Site
from ariadne.guard.policy import PYTEST_SHORT_VALUE_CHARS, Guard, GuardBlocked

DEFAULT_TEST_COMMAND = ["python", "-m", "pytest", "-x", "-q"]
DEFAULT_TIMEOUT_S = 900.0
_OUTPUT_TAIL_CHARS = 4000

# "3 passed, 1 failed, 2 errors in 0.12s" (optionally wrapped in "=" rules).
# Kinds may be two words ("63 subtests passed" from pytest-subtests).
_SUMMARY_RE = re.compile(r"^=*\s*(?P<body>(?:\d+ \w+(?: \w+)?(?:, )?)+|no tests ran)\s+in\s+(?P<secs>[\d.]+)s\b.*$")
_COUNT_RE = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?|rerun)")
_FAILED_ID_RE = re.compile(r"^(FAILED|ERROR) (\S+)")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Options that stop the run at the first failure (stepwise too), hiding every later failure.
_EXITFIRST_FLAGS = {"-x", "--exitfirst", "--sw", "--stepwise", "--sw-skip", "--stepwise-skip"}

# pytest exit codes: 0 ok, 1 tests failed, 2 interrupted, 3 internal error, 4 usage error, 5 no tests.
_PYTEST_NO_TESTS = 5
_PYTEST_BROKEN = {3, 4}


def _is_pytest(argv: list[str]) -> bool:
    return any(Path(a).name in ("pytest", "py.test") for a in argv[:3]) or (
        len(argv) >= 3 and argv[1] == "-m" and argv[2] == "pytest"
    )


def _resolve_interpreter(argv: list[str], cfg: dict[str, Any]) -> list[str]:
    """Pick the interpreter for a bare ``python``/``python3`` test command.

    Order: cfg ``act.python``; ``python`` on PATH; finally this interpreter (bare
    ``python`` is often missing on macOS). An interpreter inside the target repo
    (``.venv/bin/python``) is never picked: the target controls that file, and the
    guard refuses it. Point ``act.python`` or ``act.test_command`` at a venv Ariadne
    created (``workspace/venvs/<name>``) to run the target's tests with its dependencies.
    """
    if not argv or argv[0] not in ("python", "python3"):
        return argv
    override = cfg.get("act", {}).get("python")
    if override:
        return [str(override), *argv[1:]]
    if shutil.which(argv[0]) is None:
        return [sys.executable, *argv[1:]]
    return argv


def _has_failure_report(argv: list[str]) -> bool:
    """True if a ``-r`` option already reports failures and errors (``-rfE``, ``-ra``, ``-rA``)."""
    for i, a in enumerate(argv):
        if a.startswith("-r") and not a.startswith("--"):
            chars = a[2:] or (argv[i + 1] if i + 1 < len(argv) else "")
            if "a" in chars or "A" in chars or ("f" in chars and "E" in chars):
                return True
    return False


def _without_short_x(arg: str) -> str | None:
    """A short-option cluster without its ``x`` flag (``-xq`` -> ``-q``, ``-x`` -> None); the
    value of a value-taking option that ends the cluster (``-kx``, ``-rx``) is left alone."""
    kept: list[str] = []
    for j, ch in enumerate(arg[1:], start=1):
        if ch in PYTEST_SHORT_VALUE_CHARS:
            kept.append(arg[j:])
            break
        if ch != "x":
            kept.append(ch)
    return "-" + "".join(kept) if kept else None


def _strip_exitfirst(argv: list[str]) -> list[str]:
    out: list[str] = []
    skip_next = False
    for a in argv:
        if skip_next:
            skip_next = False
            continue
        if a in _EXITFIRST_FLAGS:
            continue
        if a == "--maxfail":
            skip_next = True
            continue
        if a.startswith("--maxfail="):
            continue
        if a.startswith("-") and not a.startswith("--") and len(a) > 2:
            stripped = _without_short_x(a)
            if stripped is None:
                continue
            a = stripped
        out.append(a)
    return out


def _build_argv(cfg: dict[str, Any], select: list[str] | None, full_run: bool) -> list[str]:
    argv = [str(a) for a in (cfg.get("act", {}).get("test_command") or DEFAULT_TEST_COMMAND)]
    argv = _resolve_interpreter(argv, cfg)
    if _is_pytest(argv):
        if full_run:
            argv = _strip_exitfirst(argv)
            if "--continue-on-collection-errors" not in argv:
                argv.append("--continue-on-collection-errors")
        if not _has_failure_report(argv):
            argv.append("-rfE")
    if select:
        argv.extend(select)
    return argv


def parse_pytest_output(text: str) -> dict[str, Any]:
    """Extract counts, the summary line and failing node ids from pytest output."""
    counts = {"n_passed": 0, "n_failed": 0, "n_errors": 0, "n_skipped": 0,
              "n_xfailed": 0, "n_xpassed": 0, "n_deselected": 0}
    summary = ""
    failed_ids: list[str] = []
    for raw in _ANSI_RE.sub("", text).splitlines():
        line = raw.strip()
        m = _FAILED_ID_RE.match(line)
        if m and m.group(2) not in failed_ids:
            failed_ids.append(m.group(2))
        sm = _SUMMARY_RE.match(line)
        if sm:
            summary = line.strip("= ").strip()
            for n, word in _COUNT_RE.findall(sm.group("body")):
                key = {"error": "errors", "warning": "warnings"}.get(word, word)
                if f"n_{key}" in counts:
                    counts[f"n_{key}"] = int(n)
    collected = sum(counts[k] for k in ("n_passed", "n_failed", "n_skipped", "n_xfailed", "n_xpassed"))
    return {**counts, "summary": summary, "failed_ids": failed_ids, "collected": collected}


def _fallback_summary(stderr: str, output: str) -> str:
    """One line describing a run without a pytest summary: the first error line, else the last line."""
    for line in _ANSI_RE.sub("", stderr).splitlines():
        if re.match(r"\s*(ERROR|error|\w*Error)\b", line):
            return line.strip()
    lines = [ln.strip() for ln in _ANSI_RE.sub("", output).splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def run_tests(repo: Path, cfg: dict[str, Any], guard: Guard, log: EventLog = NULL_LOG,
              select: list[str] | None = None, *, full_run: bool = False) -> dict[str, Any]:
    """Run the configured test command in ``repo`` through the guard.

    Returns {"passed", "returncode", "duration_s", "summary", "collected", "n_passed",
    "n_failed", "n_errors", "n_skipped", "failed_ids", "tests_ran", "argv", "output_tail",
    "error"}. ``full_run`` drops pytest's -x/--maxfail so every failure is reported.
    Never raises for guard blocks, timeouts or a missing executable; ``error`` says why.
    Raises ``ValueError`` if a ``select`` entry looks like an option instead of a node id.
    """
    repo = Path(repo)
    bad = [s for s in select or [] if not s or s.startswith("-")]
    if bad:
        raise ValueError(f"select entries must be test node ids, not options: {bad}")
    timeout = float(cfg.get("act", {}).get("test_timeout_s", DEFAULT_TIMEOUT_S))
    argv = _build_argv(cfg, select, full_run)
    t0 = time.monotonic()
    returncode: int | None = None
    output = ""
    stderr = ""
    error = ""
    try:
        proc = guard.run(argv, cwd=repo, timeout=timeout)
        returncode = proc.returncode
        stderr = proc.stderr or ""
        output = (proc.stdout or "") + ("\n" + stderr if stderr else "")
    except GuardBlocked as exc:
        error = f"guard-blocked: {exc}"
    except subprocess.TimeoutExpired as exc:
        error = f"timeout after {timeout:.0f}s"
        out = exc.stdout or b""
        output = out.decode(errors="replace") if isinstance(out, bytes) else out
    except FileNotFoundError as exc:
        error = f"executable not found: {exc.filename or argv[0]}"
    except OSError as exc:
        error = f"could not start tests: {exc}"
    duration = round(time.monotonic() - t0, 3)

    parsed = parse_pytest_output(output) if _is_pytest(argv) else {
        "n_passed": 0, "n_failed": 0, "n_errors": 0, "n_skipped": 0, "n_xfailed": 0,
        "n_xpassed": 0, "n_deselected": 0, "summary": "", "failed_ids": [], "collected": 0,
    }
    tests_ran = returncode is not None and returncode != _PYTEST_NO_TESTS
    # No tests collected is not a failure of the change; callers see tests_ran=False.
    passed = returncode in (0, _PYTEST_NO_TESTS) and not error
    summary = parsed["summary"] or error or _fallback_summary(stderr, output)
    result: dict[str, Any] = {
        "passed": passed,
        "returncode": returncode if returncode is not None else -1,
        "duration_s": duration,
        "summary": summary,
        "collected": parsed["collected"],
        "n_passed": parsed["n_passed"],
        "n_failed": parsed["n_failed"],
        "n_errors": parsed["n_errors"],
        "n_skipped": parsed["n_skipped"],
        "failed_ids": parsed["failed_ids"],
        "tests_ran": tests_ran,
        "argv": argv,
        "output_tail": output[-_OUTPUT_TAIL_CHARS:],
        "error": error,
    }
    log.event("act.tests", argv=argv, passed=passed, returncode=result["returncode"],
              duration_s=duration, summary=summary, n_failed=result["n_failed"],
              n_errors=result["n_errors"], select=select or [], error=error)
    return result


def _gate(after: dict[str, Any], baseline: dict[str, Any]) -> tuple[bool, str, list[str]]:
    """Decide whether a batch's post-edit test run is acceptable. Returns (ok, gate, new_failures)."""
    if after["error"]:
        return False, "error", []
    if baseline["passed"]:
        if baseline.get("tests_ran") and not after.get("tests_ran", True):
            # The batch made the suite collect nothing (pytest exit 5): "passed" proves nothing.
            return False, "green", []
        return after["passed"], "green", list(after["failed_ids"])
    if after["returncode"] in _PYTEST_BROKEN:
        return False, "no-new-failures", []
    new = [i for i in after["failed_ids"] if i not in set(baseline["failed_ids"])]
    if not new and after["returncode"] != 0 and not after["failed_ids"]:
        # Red run with no parseable failing ids: cannot prove nothing new broke.
        return after["returncode"] == baseline["returncode"], "no-new-failures", []
    return not new, "no-new-failures", new


def _sites_covered(edits: list[Edit], batch_sites: list[Site]) -> set[str]:
    covered: set[str] = set()
    for e in edits:
        covered.update(e.site_ids)
        for s in batch_sites:
            if s.path == e.path and e.start_line <= s.line <= e.end_line:
                covered.add(s.id)
    return covered


def _invalidate_bytecode(repo: Path, rels: list[str]) -> None:
    """Delete cached ``.pyc`` files of changed modules.

    CPython validates a .pyc by source mtime (whole seconds) and size, so an edit or a
    restore (which keeps the original mtime) within the same second as the last test
    run, with an unchanged file size, would otherwise run stale bytecode.
    """
    for rel in rels:
        src = repo / rel
        if src.suffix != ".py":
            continue
        for pyc in (src.parent / "__pycache__").glob(f"{src.stem}.*.pyc"):
            pyc.unlink(missing_ok=True)


def _restore(ws: Workspace, token: str, repo: Path) -> None:
    _invalidate_bytecode(repo, ws.restore(token))


def _mark(sites: list[Site], status: str, reason: str = "", *, keep_reason: bool = False) -> None:
    """Set status and reason; ``keep_reason`` keeps a more specific reason already on the site."""
    for s in sites:
        s.status = status  # type: ignore[assignment]
        if not (keep_reason and s.skip_reason):
            s.skip_reason = reason


def _execute_batch(batch: Batch, sites: dict[str, Site], repo: Path, planner: Any, guard: Guard,
                   ws: Workspace, spec: Any, cfg: dict[str, Any], baseline: dict[str, Any],
                   log: EventLog) -> None:
    batch_sites = [sites[i] for i in batch.site_ids if i in sites]
    unknown = [i for i in batch.site_ids if i not in sites]
    log.event("act.batch.start", batch=batch.id, risk=batch.risk, n_sites=len(batch_sites),
              unknown_sites=unknown)

    try:
        edits = planner.edits_for_batch(batch, sites, repo, spec)
    except Exception as exc:  # planner/network failure must not stop the run
        reason = f"planner error: {type(exc).__name__}: {exc}"
        _mark(batch_sites, "skipped", reason)
        batch.status, batch.notes = "skipped", reason
        log.event("act.batch.skipped", batch=batch.id, reason=reason)
        return

    covered = _sites_covered(edits, batch_sites)
    uncovered = [s for s in batch_sites if s.id not in covered]
    _mark(uncovered, "skipped", "planner produced no edit for this site", keep_reason=True)
    active = [s for s in batch_sites if s.id in covered]
    batch.edits = list(edits)
    if not edits or not active:
        reasons = Counter(s.skip_reason for s in batch_sites if s.skip_reason)
        batch.status = "skipped"
        batch.notes = (f"no edits for any site in batch: {reasons.most_common(1)[0][0]}" if reasons
                       else "no edits for any site in batch")
        log.event("act.batch.skipped", batch=batch.id, reason=batch.notes)
        return

    blocked = [(e, d) for e in edits if not (d := guard.check_edit(e)).allowed]
    if blocked:
        reasons = "; ".join(f"{e.path}:{e.start_line}: {', '.join(d.reasons) or d.policy}" for e, d in blocked)
        reason = f"guard blocked edit(s): {reasons}"
        _mark(active, "skipped", reason)
        batch.status, batch.notes = "skipped", reason
        log.event("act.batch.blocked", batch=batch.id, reason=reason, n_blocked=len(blocked))
        return

    try:
        token = ws.snapshot(sorted({e.path for e in edits}))
    except WorkspaceError as exc:
        reason = f"snapshot failed: {exc}"
        _mark(active, "skipped", reason)
        batch.status, batch.notes = "skipped", reason
        log.event("act.batch.skipped", batch=batch.id, reason=reason)
        return
    try:
        _apply_and_test(batch, active, edits, repo, guard, ws, token, cfg, baseline, log)
        if batch.status == "kept" and callable(getattr(planner, "note_kept", None)):
            planner.note_kept(edits)  # later batches map their site lines through these edits
    except Exception as exc:  # never leave a half-verified batch on disk
        _restore(ws, token, repo)
        reason = f"batch crashed after snapshot: {type(exc).__name__}: {exc}"
        _mark(active, "failed", reason)
        batch.status, batch.notes = "rolled_back", reason
        log.event("act.batch.rolled_back", batch=batch.id, stage="error", reason=reason)


def _apply_and_test(batch: Batch, active: list[Site], edits: list[Edit], repo: Path, guard: Guard,
                    ws: Workspace, token: str, cfg: dict[str, Any], baseline: dict[str, Any],
                    log: EventLog) -> None:
    """Apply ``edits`` (already snapshotted under ``token``), run the gate, keep or restore."""
    try:
        changed = apply_edits(repo, edits, guard, log)
    except (EditConflict, EditSyntaxError, GuardBlocked) as exc:
        _restore(ws, token, repo)
        reason = f"{type(exc).__name__}: {exc}"
        _mark(active, "rolled_back", reason)
        batch.status, batch.notes = "rolled_back", reason
        log.event("act.batch.rolled_back", batch=batch.id, stage="apply", reason=reason)
        return
    _invalidate_bytecode(repo, changed)
    log.event("act.batch.applied", batch=batch.id, files=changed, n_edits=len(edits))

    result = run_tests(repo, cfg, guard, log, full_run=not baseline["passed"])
    ok, gate, new_failures = _gate(result, baseline)
    batch.test_result = {k: result[k] for k in
                         ("passed", "returncode", "duration_s", "summary", "collected", "n_passed",
                          "n_failed", "n_errors", "failed_ids", "tests_ran", "error")}
    batch.test_result.update(gate=gate, gate_passed=ok, new_failures=new_failures)

    if ok:
        _mark(active, "applied")
        batch.status = "kept"
        batch.notes = "" if result["tests_ran"] else "kept without verification: no tests collected"
        log.event("act.batch.kept", batch=batch.id, gate=gate, summary=result["summary"],
                  files=changed, tests_ran=result["tests_ran"])
    else:
        _restore(ws, token, repo)
        detail = result["error"] or (f"new failures: {', '.join(new_failures)}" if new_failures
                                     else result["summary"] or f"returncode {result['returncode']}")
        reason = f"tests failed after batch ({gate} gate): {detail}"
        _mark(active, "rolled_back", reason)
        batch.status, batch.notes = "rolled_back", reason
        log.event("act.batch.rolled_back", batch=batch.id, stage="tests", reason=reason,
                  new_failures=new_failures)


def execute_plan(plan: Plan, sites: dict[str, Site], repo: Path, planner: Any, guard: Guard,
                 cfg: dict[str, Any], log: EventLog = NULL_LOG, *, ws: Workspace | None = None) -> Plan:
    """Apply ``plan`` batch by batch with a test gate; mutates and returns ``plan``.

    ``sites`` maps site id -> Site; statuses and skip reasons are updated in place.
    ``ws`` takes the per-batch snapshots (default: a Workspace over the log's run dir).
    """
    repo = Path(repo)
    ws = ws or Workspace(repo, guard, log)

    baseline = run_tests(repo, cfg, guard, log, full_run=True)
    log.event("act.baseline", passed=baseline["passed"], summary=baseline["summary"],
              failed_ids=baseline["failed_ids"], returncode=baseline["returncode"],
              error=baseline["error"])
    unusable = baseline["error"] or (
        f"test command failed to run (returncode {baseline['returncode']}): {baseline['summary']}"
        if baseline["returncode"] in _PYTEST_BROKEN and _is_pytest(baseline["argv"]) else "")
    if unusable:
        reason = f"baseline test run unusable: {unusable}"
        for batch in plan.batches:
            _mark([sites[i] for i in batch.site_ids if i in sites], "skipped", reason)
            batch.status, batch.notes = "skipped", reason
            log.event("act.batch.skipped", batch=batch.id, reason=reason)
        plan.notes = (plan.notes + "\n" if plan.notes else "") + reason
        return plan

    baseline_note = (f"baseline tests: {baseline['summary'] or 'passed'}" if baseline["passed"] else
                     f"baseline tests red ({baseline['summary']}); gate = no new failures vs "
                     f"{len(baseline['failed_ids'])} pre-existing failing test(s)")
    plan.notes = (plan.notes + "\n" if plan.notes else "") + baseline_note

    for batch in plan.batches:
        if batch.status != "pending":
            continue
        try:
            _execute_batch(batch, sites, repo, planner, guard, ws, plan.spec, cfg, baseline, log)
        except Exception as exc:  # last-resort isolation: one batch never aborts the run
            reason = f"batch crashed: {type(exc).__name__}: {exc}"
            _mark([sites[i] for i in batch.site_ids if i in sites and sites[i].status == "pending"],
                  "failed", reason)
            batch.status, batch.notes = "rolled_back", reason
            log.event("act.batch.error", batch=batch.id, reason=reason)

    kept = sum(b.status == "kept" for b in plan.batches)
    log.event("act.done", kept=kept, rolled_back=sum(b.status == "rolled_back" for b in plan.batches),
              skipped=sum(b.status == "skipped" for b in plan.batches), baseline_passed=baseline["passed"])
    return plan
