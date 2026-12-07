"""Mutation check of the test gate: would the tests notice if a migration site broke?

Usage::

    python -m ariadne gate-strength --run runs/<run>                       # sites from a run
    python -m ariadne gate-strength --spec specs/requests-to-httpx.json --repo path/to/repo
    python -m ariadne gate-strength --run runs/<run> --max-sites 5 --timeout 300 \\
        --tests tests/test_api.py --operator none --fail-under 80 --out gate.json
    python -m ariadne gate-strength --run runs/<run> --dry-run             # show the mutants only
    python -m ariadne gate-strength --run runs/<run> --format markdown --out gate.md

Ariadne keeps an edit batch only if the tests stay green, so the gate is only as strong as
the tests that execute each site. This command measures that directly. In a temporary
**copy** of the repo (never the original), it injects one breaking mutation per site,
runs the test command through the Guard, and records whether the gate (the same rule
``act`` uses: green baseline -> any failure; red baseline -> a new failing test) catches it.

Sites come from a run's ``sites.json`` (falls back to ``report.json['sites']``; the repo
comes from ``--repo``, else the run's ``summary.json``/``report.json``), or from the AST
ground truth of ``--spec`` in ``--repo``, risk-labelled with the offline keyword heuristic.

Mutations (see ``_gate_strength_mutate``): ``--operator raise`` (default) replaces the
site's statement with ``raise NotImplementedError`` (or raises at the start of the
enclosing ``def``/``class``/``except`` body for a header line); ``--operator none``
replaces the outermost call on the line with ``None``. Sites that are not Python, sit
in test code (unless ``--include-tests``), drifted from their snippet, or have no
statement on the line are skipped with a reason. Sites with an identical mutant share
one test run. ``--max-sites`` picks sites high risk first.

Per site: ``caught`` | ``survived`` | ``timeout`` (counted as caught, as mutation tools
do) | ``error`` (the test command could not run) | ``skipped``. Gate strength is
caught / (caught + survived) in percent, overall and per risk level. High-risk sites
whose mutant survived are listed in ``weak_high_risk``.

Exit codes: 0 ok; 1 when a high-risk mutant survived or strength is below
``--fail-under``; 2 bad input (missing run/spec/repo, unusable baseline test run).
The test command is ``act.test_command`` (override with ``--set``); ``--timeout`` is the
per-run limit in seconds. Snippets and test summaries pass through ``guard.policy.redact``.
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import resolve_run as _resolve_dir

FEATURE = {
    "name": "gate-strength",
    "summary": "mutation-test the test gate: break each site in a temp copy of the repo, run the tests, "
               "report caught/survived per site, gate strength % and surviving high-risk sites",
    "commands": ["gate-strength"],
}

DEFAULTS: dict[str, Any] = {
    "max_sites": 20,
    "timeout_s": 600,
    "operator": "raise",
    "fail_under": 0.0,
    "copy_ignore": [".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".tox", ".nox",
                    ".mypy_cache", ".pytest_cache", ".ruff_cache", "*.pyc"],
    "test_path_pattern": r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$",
    "snippet_chars": 160,
    "max_failures_listed": 10,
}

RISKS = ("low", "medium", "high")
_RANK = {r: i for i, r in enumerate(RISKS)}
_CAUGHT = ("caught", "timeout")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e


def load_run(run_dir: Path) -> tuple[list[dict[str, Any]], Path | None]:
    """Sites of a run (``sites.json``, else ``report.json['sites']``) and the repo it ran on, if recorded."""
    sites_file, report_file, summary_file = (run_dir / n for n in ("sites.json", "report.json", "summary.json"))
    report = _read_json(report_file) if report_file.is_file() else {}
    if sites_file.is_file():
        sites = _read_json(sites_file)
    elif isinstance(report, dict) and isinstance(report.get("sites"), list):
        sites = report["sites"]
    else:
        raise ValueError(f"{run_dir} has no sites.json (or report.json with sites)")
    if not isinstance(sites, list) or not all(isinstance(s, dict) for s in sites):
        raise ValueError(f"{run_dir}: sites must be a list of objects")
    summary = _read_json(summary_file) if summary_file.is_file() else {}
    repo = (summary.get("repo") if isinstance(summary, dict) else None) or (
        report.get("repo") if isinstance(report, dict) else None)
    return sites, Path(repo) if isinstance(repo, str) and repo else None


def sites_from_spec(repo: Path, spec_path: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Ground-truth usages of the spec's source API, as site dicts with offline risk labels."""
    from ariadne.core.types import Site
    from ariadne.eval.groundtruth import ast_ground_truth
    from ariadne.pipeline import load_spec
    from ariadne.plan.risk import classify_sites

    spec = load_spec(spec_path)
    sites: list[Site] = []
    for rel, line in ast_ground_truth(repo, spec):
        lines = (repo / rel).read_text(errors="replace").splitlines()
        snippet = lines[line - 1] if 0 < line <= len(lines) else ""
        sites.append(Site(id=f"{rel}#{line}", chunk_id="", path=rel, line=line, snippet=snippet,
                          confirmed_by=["ast-groundtruth"]))
    classify_sites(sites, None, cfg)
    return [s.to_dict() for s in sites]


def _risk(site: dict[str, Any]) -> str:
    r = site.get("risk")
    return r if isinstance(r, str) and r in _RANK else "medium"


def _row(site: dict[str, Any], fc: dict[str, Any]) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    snippet = str(site.get("snippet") or "").strip().splitlines()
    return {"id": str(site.get("id") or f"{site.get('path')}#{site.get('line')}"),
            "path": str(site.get("path") or ""), "line": site.get("line"), "risk": _risk(site),
            "tags": list(site.get("tags") or []),
            "snippet": redact(snippet[0] if snippet else "")[: int(fc["snippet_chars"])]}


def _skip_reason(repo: Path, site: dict[str, Any], test_re: re.Pattern[str], include_tests: bool) -> str:
    from ariadne.guard.policy import repo_path_problems

    rel, line = site.get("path"), site.get("line")
    if not isinstance(rel, str) or not rel or not isinstance(line, int) or line < 1:
        return "site has no usable path/line"
    problems = repo_path_problems(repo, rel)
    if problems:
        return problems[0]
    if not rel.endswith(".py"):
        return "not a Python source file"
    if not include_tests and test_re.search(rel):
        return "site is in test code (use --include-tests to mutate it)"
    if not (repo / rel).is_file():
        return "file not found in repo"
    return ""


def _diff(rel: str, old: str, new: str) -> str:
    from ariadne.guard.policy import redact

    lines = difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                 f"a/{rel}", f"b/{rel}", n=1)
    return redact("".join(lines))


def plan_mutants(repo: Path, sites: list[dict[str, Any]], fc: dict[str, Any], *, operator: str,
                 max_sites: int, min_risk: str, include_tests: bool) -> dict[str, Any]:
    """Read-only: build a mutant for each eligible site, highest risk first, capped at ``max_sites``.

    Returns {"planned": [(row, Mutant, original_text)], "skipped": [row], "not_selected": [id]}.
    """
    from ariadne.features._gate_strength_mutate import Skip, build_mutant

    test_re = re.compile(str(fc["test_path_pattern"]))
    ordered = sorted(enumerate(sites), key=lambda p: (-_RANK[_risk(p[1])], p[0]))
    texts: dict[str, str] = {}
    planned: list[tuple[dict[str, Any], Any, str]] = []
    skipped: list[dict[str, Any]] = []
    not_selected: list[str] = []
    for _, site in ordered:
        row = _row(site, fc)
        if _RANK[row["risk"]] < _RANK[min_risk]:
            continue
        reason = _skip_reason(repo, site, test_re, include_tests)
        if not reason:
            rel = row["path"]
            if rel not in texts:
                texts[rel] = (repo / rel).read_text(errors="replace")
            mutant = build_mutant(rel, texts[rel], int(row["line"]), str(site.get("snippet") or ""), operator)
            if isinstance(mutant, Skip):
                reason = mutant.reason
        if reason:
            skipped.append({**row, "status": "skipped", "reason": reason})
        elif len(planned) >= max_sites:
            not_selected.append(row["id"])
        else:
            planned.append((row, mutant, texts[row["path"]]))
    return {"planned": planned, "skipped": skipped, "not_selected": not_selected}


def copy_repo(repo: Path, workdir: Path | None, ignore: list[str]) -> Path:
    """Copy ``repo`` into a fresh temp dir (symlinks kept as links) and return the copy's path."""
    root = repo.resolve()
    if workdir is not None:
        wd = workdir.expanduser().resolve()
        if wd == root or root in wd.parents:
            raise ValueError(f"--workdir {wd} is inside the repo; the copy must live outside it")
        wd.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="ariadne-gate-", dir=str(workdir.expanduser()) if workdir else None))
    dest = tmp / (root.name or "repo")
    shutil.copytree(root, dest, symlinks=True, ignore=shutil.ignore_patterns(*ignore))
    return dest


def _write_into_copy(copy_root: Path, rel: str, data: bytes) -> None:
    """Write ``data`` to ``rel`` in the copy (callers check the path first) and drop its stale bytecode."""
    from ariadne.act.runner import _invalidate_bytecode

    (copy_root / rel).write_bytes(data)
    _invalidate_bytecode(copy_root, [rel])


def _baseline(copy_root: Path, cfg: dict[str, Any], guard: Any, log: Any, select: list[str]) -> dict[str, Any]:
    from ariadne.act.runner import _PYTEST_BROKEN, _is_pytest, run_tests

    base = run_tests(copy_root, cfg, guard, log, select or None, full_run=True)
    unusable = base["error"] or (
        f"test command failed to run (returncode {base['returncode']}): {base['summary']}"
        if base["returncode"] in _PYTEST_BROKEN and _is_pytest(base["argv"]) else "")
    if unusable:
        raise RuntimeError(f"baseline test run unusable: {unusable}")
    if not base["tests_ran"]:
        raise RuntimeError("baseline test run collected no tests; nothing can catch a mutant")
    return base


def _verdict(after: dict[str, Any], baseline: dict[str, Any], fc: dict[str, Any]) -> dict[str, Any]:
    from ariadne.act.runner import _gate
    from ariadne.guard.policy import redact

    ok, gate, new = _gate(after, baseline)
    if after["error"].startswith("timeout"):
        status = "timeout"
    elif after["error"]:
        status = "error"
    else:
        status = "survived" if ok else "caught"
    return {"status": status, "gate": gate,
            "tests": {"summary": redact(after["summary"] or ""), "returncode": after["returncode"],
                      "duration_s": after["duration_s"], "error": redact(after["error"]),
                      "failures": new[: int(fc["max_failures_listed"])]}}


def run_mutants(copy_root: Path, planned: list[tuple[dict[str, Any], Any, str]], cfg: dict[str, Any],
                guard: Any, log: Any, select: list[str], fc: dict[str, Any]) -> tuple[dict[str, Any], list[dict]]:
    """Baseline, then one test run per distinct mutant (restored after each). Returns (baseline, rows)."""
    from ariadne.act.runner import run_tests
    from ariadne.guard.policy import repo_path_problems

    baseline = _baseline(copy_root, cfg, guard, log, select)
    full_run = not baseline["passed"]
    seen: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    for row, mutant, original in planned:
        info = {**row, "mutant": {**mutant.summary(), "diff": _diff(row["path"], original, mutant.source)}}
        key = (row["path"], mutant.source)
        if key in seen:
            first_id, verdict = seen[key]
            rows.append({**info, **verdict, "shared_with": first_id})
            continue
        problems = repo_path_problems(copy_root, row["path"])
        if problems:
            verdict = {"status": "error", "gate": "", "tests": {"error": f"refusing to write: {problems[0]}"}}
        else:
            saved = (copy_root / row["path"]).read_bytes()
            try:
                _write_into_copy(copy_root, row["path"], mutant.source.encode())
                after = run_tests(copy_root, cfg, guard, log, select or None, full_run=full_run)
                verdict = _verdict(after, baseline, fc)
            finally:
                _write_into_copy(copy_root, row["path"], saved)
        seen[key] = (row["id"], verdict)
        rows.append({**info, **verdict})
        log.event("gate_strength.mutant", site=row["id"], status=verdict["status"])
    return baseline, rows


def _pct(caught: int, survived: int) -> float | None:
    total = caught + survived
    return round(100.0 * caught / total, 1) if total else None


def summarize(rows: list[dict[str, Any]], n_total: int, not_selected: list[str]) -> dict[str, Any]:
    """Totals, overall and per-risk gate strength, and the surviving high-risk sites."""
    counts = Counter(r["status"] for r in rows)
    caught = sum(counts[s] for s in _CAUGHT)
    by_risk: dict[str, dict[str, Any]] = {}
    for risk in reversed(RISKS):
        rr = [r for r in rows if r["risk"] == risk]
        c = sum(r["status"] in _CAUGHT for r in rr)
        s = sum(r["status"] == "survived" for r in rr)
        by_risk[risk] = {"caught": c, "survived": s, "strength_pct": _pct(c, s)}
    weak = [{"id": r["id"], "path": r["path"], "line": r["line"], "snippet": r["snippet"]}
            for r in rows if r["risk"] == "high" and r["status"] == "survived"]
    return {
        "totals": {"n_sites": n_total, "n_mutated": sum(r["status"] != "skipped" for r in rows),
                   "n_test_runs": sum(r["status"] not in ("skipped", "planned") and "shared_with" not in r
                                      for r in rows),
                   "caught": counts["caught"], "timeout": counts["timeout"], "survived": counts["survived"],
                   "error": counts["error"], "skipped": counts["skipped"], "not_selected": len(not_selected)},
        "gate_strength_pct": _pct(caught, counts["survived"]),
        "by_risk": by_risk,
        "weak_high_risk": weak,
        "survived": [r["id"] for r in rows if r["status"] == "survived"],
    }


def warnings(report: dict[str, Any]) -> list[str]:
    """Hints that the measurement itself may be off."""
    out: list[str] = []
    t, base = report["totals"], report.get("baseline")
    if base and not base["passed"]:
        out.append(f"baseline is red ({base['summary']}); a mutant counts as caught only if it adds a failing test")
    if t["survived"] and not (t["caught"] or t["timeout"]):
        out.append("no mutant was caught: check that the tests import the code from the repo copy "
                   "(an installed or editable package elsewhere on sys.path would hide every mutant)")
    if t["error"]:
        out.append(f"{t['error']} mutant run(s) failed to execute and are left out of the strength")
    if report["tests_selected"]:
        out.append("tests were limited with --tests; sites outside those tests may be reported as survived")
    return out


def render_markdown(report: dict[str, Any]) -> str:
    """A PR-ready markdown version of the report."""
    strength = report.get("gate_strength_pct")
    t = report["totals"]
    out = [f"# Test gate strength: {'n/a' if strength is None else f'{strength}%'}", "",
           f"Repo `{report['repo']}`, sites from {report['source']}, operator `{report['operator']}`"
           + (" (dry run: no tests were run)" if report["dry_run"] else "") + ".", ""]
    if report.get("baseline"):
        out += [f"Baseline: {report['baseline']['summary'] or 'n/a'}", ""]
    out += [f"> warning: {w}" for w in report.get("warnings", [])]
    out += [""] if report.get("warnings") else []
    out += [f"caught {t['caught']} · timeout {t['timeout']} · survived {t['survived']} · error {t['error']} · "
            f"skipped {t['skipped']} · not selected {t['not_selected']} (of {t['n_sites']} sites)", "",
            "| risk | caught | survived | strength |", "|---|---|---|---|"]
    for risk, b in report["by_risk"].items():
        out.append(f"| {risk} | {b['caught']} | {b['survived']} | "
                   f"{'n/a' if b['strength_pct'] is None else f'{b['strength_pct']}%'} |")
    if report["weak_high_risk"]:
        out += ["", "## High-risk sites the tests do not protect", ""]
        out += [f"- `{w['path']}:{w['line']}` `{w['snippet']}`" for w in report["weak_high_risk"]]
    out += ["", "## Sites", "", "| status | risk | site | mutation | tests |", "|---|---|---|---|---|"]
    for r in report["sites"]:
        mut = (r.get("mutant") or {}).get("description") or r.get("reason", "")
        tests = (r.get("tests") or {}).get("summary") or (r.get("tests") or {}).get("error") or ""
        out.append(f"| {r['status']} | {r['risk']} | `{r['path']}:{r['line']}` | "
                   f"{mut.replace('|', '/')} | {tests.replace('|', '/')} |")
    return "\n".join(out) + "\n"


def _sites_and_repo(args: argparse.Namespace, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], Path, str]:
    if args.run is not None:
        run_dir = _resolve_dir(args.run)
        sites, recorded = load_run(run_dir)
        repo = args.repo or recorded
        if repo is None:
            raise ValueError(f"{run_dir} does not record its repo; pass --repo")
        source = f"run {run_dir}"
    else:
        if args.repo is None:
            raise ValueError("--spec needs --repo")
        repo, sites, source = args.repo, [], f"spec {args.spec}"
    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo not found: {repo}")
    if args.spec is not None:
        sites = sites_from_spec(repo, args.spec, cfg)
    return sites, repo, source


def _options(args: argparse.Namespace, fc: dict[str, Any]) -> dict[str, Any]:
    max_sites = int(args.max_sites if args.max_sites is not None else fc["max_sites"])
    timeout = float(args.timeout if args.timeout is not None else fc["timeout_s"])
    fail_under = float(args.fail_under if args.fail_under is not None else fc["fail_under"])
    if max_sites < 1:
        raise ValueError("--max-sites must be >= 1")
    if timeout <= 0:
        raise ValueError("--timeout must be > 0 seconds")
    if not 0.0 <= fail_under <= 100.0:
        raise ValueError("--fail-under must be a percentage between 0 and 100")
    bad = [t for t in args.tests or [] if not t or t.startswith("-")]
    if bad:
        raise ValueError(f"--tests takes test node ids or paths, not options: {bad}")
    return {"max_sites": max_sites, "timeout": timeout, "fail_under": fail_under,
            "operator": args.operator or str(fc["operator"]), "select": list(args.tests or [])}


def _execute(repo: Path, planned: list, cfg: dict[str, Any], opts: dict[str, Any], fc: dict[str, Any],
             workdir: Path | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    run_cfg = copy.deepcopy(cfg)
    run_cfg.setdefault("act", {})["test_timeout_s"] = opts["timeout"]
    log = EventLog(None)
    copy_root = copy_repo(repo, workdir, list(fc["copy_ignore"]))
    sie = SIE(run_cfg, log, mode="offline")
    try:
        guard = Guard(run_cfg, sie, log, repo=copy_root)
        return run_mutants(copy_root, planned, run_cfg, guard, log, opts["select"], fc)
    finally:
        sie.close()
        shutil.rmtree(copy_root.parent, ignore_errors=True)


def cmd_gate_strength(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    t0 = time.monotonic()
    cfg = _config(args)
    fc = feature_config(cfg, "gate-strength", DEFAULTS)
    opts = _options(args, fc)
    sites, repo, source = _sites_and_repo(args, cfg)
    plan = plan_mutants(repo, sites, fc, operator=opts["operator"], max_sites=opts["max_sites"],
                        min_risk=args.min_risk, include_tests=args.include_tests)
    baseline: dict[str, Any] | None = None
    if args.dry_run:
        rows = [{**row, "status": "planned",
                 "mutant": {**m.summary(), "diff": _diff(row["path"], orig, m.source)}}
                for row, m, orig in plan["planned"]]
    elif plan["planned"]:
        base, rows = _execute(repo, plan["planned"], cfg, opts, fc, args.workdir)
        baseline = {k: base[k] for k in ("passed", "summary", "returncode", "duration_s", "argv")}
        baseline["n_failing"] = len(base["failed_ids"])
    else:
        rows = []
    report = {"repo": str(repo), "source": source, "operator": opts["operator"], "dry_run": bool(args.dry_run),
              "timeout_s": opts["timeout"], "tests_selected": opts["select"], "baseline": baseline,
              **summarize([*rows, *plan["skipped"]], len(sites), plan["not_selected"]),
              "sites": [*rows, *plan["skipped"]], "not_selected": plan["not_selected"],
              "duration_s": round(time.monotonic() - t0, 2)}
    report["warnings"] = warnings(report)
    _output(report, args, _emit)
    weak = bool(report["weak_high_risk"])
    below = report["gate_strength_pct"] is not None and report["gate_strength_pct"] < opts["fail_under"]
    return 1 if not args.dry_run and (weak or below) else 0


def _output(report: dict[str, Any], args: argparse.Namespace, emit: Any) -> None:
    text = render_markdown(report) if args.format == "markdown" else json.dumps(report, indent=2, default=str) + "\n"
    if args.out is None:
        if args.format == "markdown":
            print(text, end="")
        else:
            emit(report)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    emit({"out": str(args.out), "format": args.format, "gate_strength_pct": report["gate_strength_pct"],
          "totals": report["totals"], "weak_high_risk": [w["id"] for w in report["weak_high_risk"]]})


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("gate-strength", help="mutation-test the test gate: break each site in a temp copy, "
                                             "run the tests, report caught/survived and gate strength %%")
    _common(p, repo=False, spec=False)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="run directory whose sites.json lists the sites")
    src.add_argument("--spec", type=Path, help="MigrationSpec JSON: use its AST ground truth in --repo as the sites")
    p.add_argument("--repo", type=Path, default=None,
                   help="target repo (read-only; default for --run: the repo recorded in the run)")
    p.add_argument("--max-sites", type=int, default=None, help="mutate at most N sites, high risk first (default 20)")
    p.add_argument("--timeout", type=float, default=None, help="per test run timeout in seconds (default 600)")
    p.add_argument("--operator", choices=("raise", "none"), default=None,
                   help="raise: statement -> raise NotImplementedError (default); none: call -> None")
    p.add_argument("--min-risk", choices=RISKS, default="low", help="only mutate sites at or above this risk")
    p.add_argument("--tests", action="append", metavar="NODE",
                   help="limit the test command to these node ids / paths (repeatable; speeds up big suites)")
    p.add_argument("--include-tests", action="store_true", help="also mutate sites inside test files")
    p.add_argument("--fail-under", type=float, default=None, help="exit 1 if gate strength %% is below this")
    p.add_argument("--dry-run", action="store_true", help="only build and show the mutants; copy nothing, run nothing")
    p.add_argument("--workdir", type=Path, default=None, help="where the temp copy is made (default: system temp)")
    p.add_argument("--format", choices=("json", "markdown"), default="json", help="report format")
    p.add_argument("--out", type=Path, default=None, help="write the report here; stdout gets a short JSON summary")
    p.set_defaults(func=cmd_gate_strength)
