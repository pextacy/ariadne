"""Coverage of changed lines: which lines a diff adds are executed by the tests?

Usage::

    ariadne diff-coverage --run runs/offline-migrate-final --coverage coverage.json
    ariadne diff-coverage --patch change.diff --coverage coverage.json --fail-under 80
    ariadne diff-coverage --patch change.diff --cobertura coverage.xml --format text
    ariadne diff-coverage --run RUN --coverage cov.json --cobertura cov.xml --format md --out /tmp/dc.md

The unified diff (a run's ``diff.patch`` or ``--patch``) is parsed with ``diffstat``'s parser; only
*added* lines (new-side line numbers) of files that still exist count. They are crossed with a
coverage.py JSON report (``coverage json``) and/or a Cobertura XML report (``coverage xml``,
``pytest --cov-report=xml``, many other tools); with both, a line executed in either counts as
covered. Coverage file names may be absolute (made repo-relative with ``--repo`` or the run's
recorded repo), relative to a Cobertura ``<source>``, or matched by unique path suffix.

Each added line is ``covered`` (executed), ``uncovered`` (an executable statement no test ran) or
not measurable (blank, comment, continuation or excluded line). Files absent from the report are
listed under ``not_in_report`` and do not count (configs, docs, tests the report omits); deleted
and binary files are ignored. Per file: covered/uncovered counts, uncovered line ranges, partial
branches and up to ``--snippets`` uncovered source lines (redacted). Totals give the diff coverage
``percent`` = covered / (covered + uncovered), ``null`` when nothing measurable changed.

Exit codes: 0 ok; 1 with ``--fail-under PCT`` when the diff coverage is below PCT (a diff with no
measurable lines passes); 2 bad input. Config (``features.diff-coverage``): ``fail_under``,
``snippets``, ``include`` / ``exclude`` (fnmatch globs on the diff path).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Any

from ariadne.features._shared import md_cell_plain as _cell, pct as _pct

FEATURE = {
    "name": "diff-coverage",
    "summary": "coverage of changed lines: cross a unified diff (run diff.patch or --patch) with coverage.py JSON "
               "and/or Cobertura XML; per-file covered/uncovered added lines, total %, --fail-under gate",
    "commands": ["diff-coverage"],
}

DEFAULTS: dict[str, Any] = {"fail_under": None, "snippets": 5, "include": [], "exclude": []}
FORMATS: tuple[str, ...] = ("json", "text", "md")


def parse_cobertura(text: str, source: str = "cobertura") -> dict[str, Any]:
    """A Cobertura XML report as a coverage.py-JSON-shaped ``{"files": {...}}`` dict.

    ``hits > 0`` -> executed, ``hits == 0`` -> missing; a branch line whose ``condition-coverage``
    is below 100% is recorded as a partial branch source. File names are joined to the first
    ``<source>`` when relative (kept relative when there is none).
    """
    if "<!ENTITY" in text:
        raise ValueError(f"{source}: entity declarations are not allowed in a coverage report")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise ValueError(f"{source}: not valid XML: {e}") from e
    if root.tag != "coverage":
        raise ValueError(f"{source}: root element is <{root.tag}>, expected a Cobertura <coverage> report")
    sources = [s.text.strip() for s in root.iter("source") if s.text and s.text.strip()]
    files: dict[str, dict[str, Any]] = {}
    for cls in root.iter("class"):
        name = cls.get("filename")
        if not name:
            continue
        entry = files.setdefault(name, {"executed_lines": set(), "missing_lines": set(), "missing_branches": []})
        lines = cls.find("lines")
        for ln in (lines.iter("line") if lines is not None else []):
            try:
                no, hits = int(ln.get("number", "")), int(float(ln.get("hits", "0")))
            except (ValueError, OverflowError):
                continue
            (entry["executed_lines"] if hits > 0 else entry["missing_lines"]).add(no)
            cond = ln.get("condition-coverage", "")
            if ln.get("branch") == "true" and cond and not cond.startswith("100%"):
                entry["missing_branches"].append([no, -1])
    out: dict[str, Any] = {}
    for name, e in files.items():
        missing = e["missing_lines"] - e["executed_lines"]
        out[name] = {"executed_lines": sorted(e["executed_lines"]), "missing_lines": sorted(missing),
                     "excluded_lines": [], "missing_branches": e["missing_branches"]}
    return {"files": out, "meta": {"format": "cobertura", "sources": sources}}


def _rebase(report: dict[str, Any]) -> dict[str, Any]:
    """Prefix relative Cobertura file names with the report's first ``<source>`` (if absolute)."""
    sources = (report.get("meta") or {}).get("sources") or []
    base = next((s for s in sources if s.startswith("/")), None)
    if not base:
        return report
    files = {}
    for name, entry in report["files"].items():
        files[name if name.startswith("/") else str(PurePosixPath(base) / name)] = entry
    return {**report, "files": files}


def merge_reports(reports: list[dict[str, Any]], repo: Path | None) -> dict[str, dict[str, set[int]]]:
    """Repo-relative path -> {executed, missing, excluded, partial} unioned across reports."""
    from ariadne.features.site_coverage import _normalise_key

    merged: dict[str, dict[str, set[int]]] = {}
    for rep in reports:
        for key, entry in rep["files"].items():
            rel = _normalise_key(key, repo)
            m = merged.setdefault(rel, {"executed": set(), "missing": set(), "excluded": set(), "partial": set()})
            m["executed"].update(v for v in entry.get("executed_lines") or [] if isinstance(v, int))
            m["missing"].update(v for v in entry.get("missing_lines") or [] if isinstance(v, int))
            m["excluded"].update(v for v in entry.get("excluded_lines") or [] if isinstance(v, int))
            m["partial"].update(b[0] for b in entry.get("missing_branches") or []
                                if isinstance(b, list) and b and isinstance(b[0], int))
    for m in merged.values():
        m["missing"] -= m["executed"]
    return merged


def find_file(merged: dict[str, dict[str, set[int]]], rel: str) -> dict[str, set[int]] | None:
    """Exact repo-relative match, else the unique key that is a path suffix of ``rel`` (or vice versa)."""
    rel = rel.replace("\\", "/").removeprefix("./")
    if rel in merged:
        return merged[rel]
    hits = [v for k, v in merged.items() if k.endswith("/" + rel) or rel.endswith("/" + k)]
    return hits[0] if len(hits) == 1 else None


def ranges(lines: list[int]) -> str:
    """``[1, 2, 3, 7, 9, 10]`` -> ``"1-3, 7, 9-10"``."""
    out: list[str] = []
    for n in sorted(set(lines)):
        if out and int(out[-1].split("-")[-1]) == n - 1:
            out[-1] = f"{out[-1].split('-')[0]}-{n}"
        else:
            out.append(str(n))
    return ", ".join(out)


def _selected(path: str, include: list[str], exclude: list[str]) -> bool:
    if include and not any(fnmatch.fnmatch(path, g) for g in include):
        return False
    return not any(fnmatch.fnmatch(path, g) for g in exclude)


def analyse(files: list[Any], merged: dict[str, dict[str, set[int]]], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    rows, not_in_report, ignored = [], [], []
    n_snip = int(opts["snippets"])
    if n_snip < 0:
        raise ValueError("snippets must be >= 0")
    for fd in files:
        path = fd.path
        if fd.status == "deleted" or fd.binary:
            ignored.append({"path": redact(path), "reason": "binary file" if fd.binary else "deleted"})
            continue
        if not _selected(path, list(opts["include"] or []), list(opts["exclude"] or [])):
            ignored.append({"path": redact(path), "reason": "filtered by include/exclude"})
            continue
        added = [(no, text) for h in fd.hunks for no, text in h.added]
        if not added:
            continue
        cov = find_file(merged, path)
        if cov is None:
            not_in_report.append({"path": redact(path), "added_lines": len(added)})
            continue
        covered = [no for no, _ in added if no in cov["executed"]]
        uncovered = [(no, t) for no, t in added if no in cov["missing"]]
        partial = [no for no in covered if no in cov["partial"]]
        rows.append({
            "path": redact(path), "status": fd.status, "added_lines": len(added), "covered": len(covered),
            "uncovered": len(uncovered), "not_measurable": len(added) - len(covered) - len(uncovered),
            "percent": _pct(len(covered), len(covered) + len(uncovered)),
            "uncovered_lines": ranges([no for no, _ in uncovered]), "partial_branches": ranges(partial),
            "uncovered_snippets": [{"line": no, "text": redact(t.strip())[:160]} for no, t in uncovered[:n_snip]],
        })
    rows.sort(key=lambda r: (r["percent"] if r["percent"] is not None else 101, r["path"]))
    cov_n, unc_n = sum(r["covered"] for r in rows), sum(r["uncovered"] for r in rows)
    return {"totals": {"files_measured": len(rows), "files_not_in_report": len(not_in_report),
                       "added_lines": sum(r["added_lines"] for r in rows) + sum(f["added_lines"] for f in not_in_report),
                       "measurable_lines": cov_n + unc_n, "covered": cov_n, "uncovered": unc_n,
                       "percent": _pct(cov_n, cov_n + unc_n)},
            "files": rows, "not_in_report": not_in_report, "ignored": ignored}


def _fmt(p: float | None) -> str:
    return "n/a" if p is None else f"{p:.1f}%"


def render_text(rep: dict[str, Any]) -> str:
    t = rep["totals"]
    out = [f"diff coverage: {_fmt(t['percent'])} ({t['covered']}/{t['measurable_lines']} measurable added lines; "
           f"{t['files_measured']} files measured, {t['files_not_in_report']} not in report)"]
    for r in rep["files"]:
        miss = f"  missing: {r['uncovered_lines']}" if r["uncovered_lines"] else ""
        out.append(f"  {_fmt(r['percent']):>7}  {r['covered']:4d}/{r['covered'] + r['uncovered']:<4d} {r['path']}{miss}")
    if rep["not_in_report"]:
        out.append("not in report: " + ", ".join(f["path"] for f in rep["not_in_report"]))
    c = rep["check"]
    if c["fail_under"] is not None:
        out.append(f"fail-under {c['fail_under']:g}%: {'PASS' if c['passed'] else 'FAIL'}")
    return "\n".join(out) + "\n"


def render_md(rep: dict[str, Any]) -> str:
    t, c = rep["totals"], rep["check"]
    gate = "" if c["fail_under"] is None else f" Gate {c['fail_under']:g}%: **{'pass' if c['passed'] else 'FAIL'}**."
    out = ["# Diff coverage", "",
           f"**{_fmt(t['percent'])}** of {t['measurable_lines']} measurable added lines are covered "
           f"({t['covered']} covered, {t['uncovered']} uncovered).{gate}", "",
           "| file | covered | uncovered | % | missing lines |", "|---|---:|---:|---:|---|"]
    out += [f"| `{_cell(r['path'])}` | {r['covered']} | {r['uncovered']} | {_fmt(r['percent'])} | "
            f"{_cell(r['uncovered_lines'])} |" for r in rep["files"]]
    if rep["not_in_report"]:
        out += ["", "Not in the coverage report: " + ", ".join(f"`{_cell(f['path'])}`" for f in rep["not_in_report"])]
    snips = [f"{r['path']}:{s['line']}: {s['text']}" for r in rep["files"] for s in r["uncovered_snippets"]]
    if snips:
        fence = "`" * max(3, 1 + max(len(m) for m in re.findall(r"`+", "\n".join(snips)) or [""]))
        out += ["", "## Uncovered added lines", "", fence, *snips, fence]
    return "\n".join(out) + "\n"


def _load_patch(args: argparse.Namespace) -> tuple[str, str, Path | None]:
    """(patch text, label, run dir) from ``--run`` or ``--patch``."""
    if bool(args.run) == bool(args.patch):
        raise ValueError("give exactly one of --run or --patch")
    if args.run:
        run = args.run.expanduser().resolve()
        if not run.is_dir():
            raise ValueError(f"run directory not found: {run}")
        path = run / "diff.patch"
        if not path.is_file():
            raise ValueError(f"{run} has no diff.patch (a dry run makes none)")
        return path.read_text(encoding="utf-8", errors="replace"), str(path), run
    path = args.patch.expanduser()
    if not path.is_file():
        raise ValueError(f"patch file not found: {path}")
    return path.read_text(encoding="utf-8", errors="replace"), str(path), None


def _repo(args: argparse.Namespace, run_dir: Path | None) -> Path | None:
    if args.repo:
        return args.repo.expanduser()
    if run_dir is not None:
        from ariadne.features.site_coverage import run_repo

        return run_repo(run_dir)
    return None


def cmd_diff_coverage(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features.diffstat import parse_patch
    from ariadne.features.site_coverage import load_coverage
    from ariadne.guard.policy import redact

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    if args.snippets is not None:
        opts["snippets"] = args.snippets
    if args.include:
        opts["include"] = args.include
    if args.exclude:
        opts["exclude"] = list(opts["exclude"] or []) + args.exclude
    fail_under = args.fail_under if args.fail_under is not None else opts["fail_under"]
    if fail_under is not None and not 0 <= float(fail_under) <= 100:
        raise ValueError("--fail-under must be between 0 and 100")
    if not args.coverage and not args.cobertura:
        raise ValueError("pass --coverage coverage.json and/or --cobertura coverage.xml")
    text, label, run_dir = _load_patch(args)
    files = parse_patch(text)
    repo = _repo(args, run_dir)
    reports = []
    if args.coverage:
        reports.append(load_coverage(args.coverage.expanduser()))
    if args.cobertura:
        p = args.cobertura.expanduser()
        if not p.is_file():
            raise ValueError(f"Cobertura report not found: {p}")
        reports.append(_rebase(parse_cobertura(p.read_text(encoding="utf-8", errors="replace"), p.name)))
    rep: dict[str, Any] = {"patch": redact(label), "repo": redact(str(repo)) if repo else None,
                           "reports": [redact(str(x)) for x in (args.coverage, args.cobertura) if x],
                           **analyse(files, merge_reports(reports, repo), opts)}
    pct = rep["totals"]["percent"]
    passed = fail_under is None or pct is None or pct >= float(fail_under)
    rep["check"] = {"fail_under": float(fail_under) if fail_under is not None else None, "passed": passed}
    rendered = (render_text(rep) if args.format == "text" else render_md(rep) if args.format == "md"
                else json.dumps(rep, indent=2) + "\n")
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir() or (run_dir is not None and (out == run_dir or run_dir in out.parents)):
            raise ValueError(f"--out must be a new file path outside the run directory, not {out}")
        if any(out == x.expanduser().resolve() for x in (args.patch, args.coverage, args.cobertura) if x):
            raise ValueError(f"--out {out} would overwrite an input file")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        _emit({"out": str(out), "format": args.format, "totals": rep["totals"], "check": rep["check"]})
    else:
        print(rendered, end="")
    return 0 if passed else 1


def register(sub: Any) -> None:
    p = sub.add_parser("diff-coverage", help="coverage of a diff's added lines from coverage.py JSON / Cobertura "
                                             "XML, per file and total, --fail-under gate",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, default=None, help="run directory with diff.patch (read-only)")
    p.add_argument("--patch", type=Path, default=None, help="any unified diff instead of --run")
    p.add_argument("--coverage", type=Path, default=None, help="coverage.py JSON report (`coverage json`)")
    p.add_argument("--cobertura", type=Path, default=None, help="Cobertura XML report (`coverage xml`)")
    p.add_argument("--repo", type=Path, default=None,
                   help="repo root for absolute coverage paths (default: the run's recorded repo)")
    p.add_argument("--fail-under", type=float, default=None, help="exit 1 if diff coverage %% is below this")
    p.add_argument("--include", action="append", default=None, help="only diff paths matching this glob (repeatable)")
    p.add_argument("--exclude", action="append", default=None, help="skip diff paths matching this glob (repeatable)")
    p.add_argument("--snippets", type=int, default=None, help="uncovered source lines shown per file (default 5)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_diff_coverage)
