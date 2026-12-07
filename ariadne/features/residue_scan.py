"""Post-migration residue check: what still references the spec's ``source_api`` after a run?

Usage::

    python -m ariadne residue --repo path/to/repo --spec specs/requests-to-httpx.json
    python -m ariadne residue --run runs/<run>                    # repo and spec taken from the run
    python -m ariadne residue --repo R --spec S --run runs/<run> --fail-on code,test --out residue.json

The repo's Python files are parsed (``ast``) and tokenized, and every remaining reference to a
``source_api`` entry is reported with a ``kind``:

* imports: ``import``, ``import-alias``, ``from-import``;
* code: ``call``, ``attribute``, ``annotation`` (string annotations too), ``except`` (exception
  clause types) and ``module-ref`` (the bare module used as a value);
* strings: ``mock-patch-target`` (``patch("pkg.mod.requests.get")``, ``patch.object(requests, "get")``),
  ``string-path`` (a literal naming an entry) and ``string-mention`` (prose in a string);
* docs: ``docstring`` and ``comment`` mentions.

Each reference is put in one category: ``code``, ``test`` (code in a test file), ``string`` or
``comment``. With ``--run``, every reference is matched to the run's sites (same file, the site line
inside the reference's statement, else an identical source line elsewhere in the file, since applied
edits can shift lines). A reference whose site has a status in ``expected_statuses`` (default skipped,
rolled_back, failed) is **expected** residue: the run left it in place on purpose and said why.
Everything else is **unexpected**: missed by retrieval, or still present although its site says
``applied``. Run sites with an expected status where no reference is left are listed as
``absent_expected`` (fixed by hand since, or moved).

Exit codes: 0 no failing unexpected residue; 1 unexpected residue in a ``--fail-on`` category (default
code, test, string; kinds in ``ignore_kinds``, default ``string-mention``, never fail); 2 bad input.
Without ``--run`` every reference is unexpected. Source text in the output passes through
``guard.policy.redact``. The command only reads the repo and the run; ``--out`` is its sole write.

Config (``features.residue`` in config/ariadne.json, all optional): ``expected_statuses``, ``fail_on``,
``ignore_kinds``, ``exclude_dirs`` (added to the standard excludes), ``max_items`` and ``text_chars``.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ariadne.features._shared import read_required_json as _read_json

FEATURE = {
    "name": "residue",
    "summary": "post-migration residue check: AST scan for remaining source_api references (imports, calls, "
               "annotations, except clauses, mock.patch targets, comments), expected vs unexpected vs a run",
    "commands": ["residue"],
}

DEFAULTS: dict[str, Any] = {
    "expected_statuses": ["skipped", "rolled_back", "failed"],
    "fail_on": ["code", "test", "string"],
    "ignore_kinds": ["string-mention"],
    "exclude_dirs": [],
    "max_items": 500,
    "text_chars": 160,
}

CATEGORIES = ("code", "test", "string", "comment")


def _obj(data: Any) -> dict[str, Any]:
    return data if isinstance(data, dict) else {}


def load_run_sites(run_dir: Path) -> list[dict[str, Any]]:
    """Sites of a run: ``sites.json``, else ``report.json['sites']``."""
    if not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    if (run_dir / "sites.json").is_file():
        sites = _read_json(run_dir / "sites.json", "sites file")
    elif (run_dir / "report.json").is_file():
        sites = _obj(_read_json(run_dir / "report.json", "report file")).get("sites")
    else:
        raise ValueError(f"run dir {run_dir} has neither sites.json nor report.json")
    if not isinstance(sites, list):
        raise ValueError(f"sites in {run_dir} must be a JSON list")
    good = [s for s in sites if isinstance(s, dict) and isinstance(s.get("path"), str)
            and isinstance(s.get("line"), int)]
    if len(good) != len(sites):
        raise ValueError(f"{len(sites) - len(good)} site(s) in {run_dir} lack a string path and an int line")
    return good


def resolve_spec(spec_path: Path | None, run_dir: Path | None) -> Any:
    """The MigrationSpec from ``--spec``, else from the run's ``plan.json``."""
    from ariadne.core.types import MigrationSpec
    from ariadne.pipeline import load_spec

    if spec_path is not None:
        return load_spec(spec_path)
    if run_dir is not None and (run_dir / "plan.json").is_file():
        data = _obj(_read_json(run_dir / "plan.json", "plan file")).get("spec")
        if isinstance(data, dict) and data.get("source_api"):
            return MigrationSpec.from_dict(data)
    raise ValueError("no spec: pass --spec, or --run with a plan.json that embeds the spec")


def resolve_repo(repo: Path | None, run_dir: Path | None) -> Path:
    """``--repo``, else the ``repo`` recorded in the run's summary.json / report.json."""
    if repo is None and run_dir is not None:
        for name in ("summary.json", "report.json"):
            if (run_dir / name).is_file():
                recorded = _obj(_read_json(run_dir / name, name)).get("repo")
                if isinstance(recorded, str) and recorded:
                    repo = Path(recorded)
                    break
    if repo is None:
        raise ValueError("no repo: pass --repo, or --run whose summary.json records it")
    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    return repo


def scan_repo(repo: Path, entries: list[str], exclude_dirs: list[str]) -> tuple[list[Any], int, list[dict[str, str]]]:
    """(refs, files scanned, parse errors) for every ``.py`` file of ``repo``."""
    from ariadne.eval.groundtruth import DEFAULT_EXCLUDE_DIRS, _iter_py_files, _read_source
    from ariadne.features._residue_scan_ast import scan_source

    refs: list[Any] = []
    errors: list[dict[str, str]] = []
    n = 0
    for path in _iter_py_files(repo, set(DEFAULT_EXCLUDE_DIRS) | set(exclude_dirs)):
        rel = path.relative_to(repo).as_posix()
        n += 1
        try:
            refs.extend(scan_source(_read_source(path), rel, entries))
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
    return refs, n, errors


def _first_line(snippet: str) -> str:
    return next((ln.strip() for ln in str(snippet).splitlines() if ln.strip()), "")


def match_site(ref: Any, by_path: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, Any] | None, str]:
    """The run site a reference belongs to, and how it matched (``line`` / ``snippet`` / ``""``)."""
    sites = by_path.get(ref.path, [])
    lo, hi = min(ref.span[0], ref.line), max(ref.span[1], ref.line)
    in_span = [s for s in sites if lo <= s["line"] <= hi]
    if in_span:
        return min(in_span, key=lambda s: abs(s["line"] - ref.line)), "line"
    same_text = [s for s in sites if ref.text and _first_line(s.get("snippet", "")) == ref.text]
    if same_text:
        return min(same_text, key=lambda s: abs(s["line"] - ref.line)), "snippet"
    return None, ""


def classify(refs: list[Any], sites: list[dict[str, Any]] | None, expected_statuses: set[str]
             ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """(expected, unexpected, absent_expected); each ref dict gains site info and a reason."""
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sites or []:
        by_path[s["path"]].append(s)
    expected: list[dict[str, Any]] = []
    unexpected: list[dict[str, Any]] = []
    matched_ids: set[str] = set()
    for ref in refs:
        row = ref.to_dict()
        site, how = match_site(ref, by_path) if sites is not None else (None, "")
        if site is None:
            row["reason"] = "no run given" if sites is None else "no site in the run covers this reference"
            unexpected.append(row)
            continue
        sid = str(site.get("id") or f"{site['path']}:{site['line']}")
        matched_ids.add(sid)
        status = str(site.get("status", ""))
        row.update(site_id=sid, site_status=status, site_line=site["line"], match=how)
        if status in expected_statuses:
            row["reason"] = str(site.get("skip_reason") or f"site {status}")
            expected.append(row)
        else:
            row["reason"] = f"site is {status or 'unknown'} but the reference remains"
            unexpected.append(row)
    absent = [{"site_id": str(s.get("id") or f"{s['path']}:{s['line']}"), "path": s["path"], "line": s["line"],
               "status": s.get("status", "")}
              for s in sites or []
              if s["path"].endswith(".py") and s.get("status") in expected_statuses
              and str(s.get("id") or f"{s['path']}:{s['line']}") not in matched_ids]
    return expected, unexpected, absent


def _clean(rows: list[dict[str, Any]], text_chars: int) -> list[dict[str, Any]]:
    from ariadne.guard.policy import redact

    out = []
    for r in rows:
        r = dict(r)
        r["text"] = redact(r.get("text", ""))[:text_chars]
        if "reason" in r:
            r["reason"] = redact(r["reason"])[:text_chars]
        out.append(r)
    return out


def _fails(row: dict[str, Any], fail_on: set[str], ignore_kinds: set[str]) -> bool:
    return row["category"] in fail_on and row["kind"] not in ignore_kinds


def build_report(repo: Path, spec: Any, run_dir: Path | None, opts: dict[str, Any]) -> dict[str, Any]:
    """Scan ``repo`` for ``spec.source_api`` residue and compare it with ``run_dir``'s sites."""
    entries = sorted({str(e).strip() for e in spec.source_api if str(e).strip()})
    if not entries:
        raise ValueError(f"spec {spec.id!r} has an empty source_api")
    sites = load_run_sites(run_dir) if run_dir is not None else None
    refs, n_files, errors = scan_repo(repo, entries, list(opts["exclude_dirs"]))
    expected, unexpected, absent = classify(refs, sites, set(opts["expected_statuses"]))
    fail_on, ignore = set(opts["fail_on"]), set(opts["ignore_kinds"])
    for row in unexpected:
        row["fails"] = _fails(row, fail_on, ignore)
    failing = sum(r["fails"] for r in unexpected)
    files: dict[str, Counter[str]] = defaultdict(Counter)
    for label, rows in (("expected", expected), ("unexpected", unexpected)):
        for r in rows:
            files[r["path"]][label] += 1
    limit, chars = int(opts["max_items"]), int(opts["text_chars"])
    all_rows = expected + unexpected
    return {
        "spec": spec.id,
        "repo": str(repo),
        "run": str(run_dir) if run_dir else None,
        "n_source_api": len(entries),
        "files_scanned": n_files,
        "files_with_residue": len(files),
        "parse_errors": errors,
        "counts": {
            "total": len(all_rows),
            "expected": len(expected),
            "unexpected": len(unexpected),
            "unexpected_failing": failing,
            "absent_expected": len(absent),
            "by_category": {c: sum(r["category"] == c for r in all_rows) for c in CATEGORIES},
            "unexpected_by_category": {c: sum(r["category"] == c for r in unexpected) for c in CATEGORIES},
            "by_kind": dict(sorted(Counter(r["kind"] for r in all_rows).items())),
            "by_symbol": dict(Counter(r["symbol"] for r in all_rows).most_common()),
        },
        "fail_on": sorted(fail_on),
        "ignore_kinds": sorted(ignore),
        "ok": failing == 0,
        "files": {p: dict(c) for p, c in sorted(files.items())},
        "unexpected": _clean(unexpected[:limit], chars),
        "expected": _clean(expected[:limit], chars),
        "absent_expected": absent[:limit],
        "truncated": any(len(x) > limit for x in (expected, unexpected, absent)),
    }


def _csv(value: str) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    bad = [v for v in items if v not in CATEGORIES]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown categor{'ies' if len(bad) > 1 else 'y'} {bad}; "
                                         f"choose from {', '.join(CATEGORIES)}")
    return items


def cmd_residue(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    opts = feature_config(_config(args), "residue", DEFAULTS)
    if args.fail_on is not None:
        opts["fail_on"] = args.fail_on
    if args.expect_status:
        opts["expected_statuses"] = args.expect_status
    if args.exclude_dir:
        opts["exclude_dirs"] = [*opts["exclude_dirs"], *args.exclude_dir]
    if args.max_items is not None:
        if args.max_items < 1:
            raise ValueError("--max-items must be >= 1")
        opts["max_items"] = args.max_items
    run_dir = args.run.expanduser().resolve() if args.run else None
    if run_dir is not None and not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    spec = resolve_spec(args.spec, run_dir)
    repo = resolve_repo(args.repo, run_dir)
    report = build_report(repo, spec, run_dir, opts)
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir() or (run_dir is not None and out.is_relative_to(run_dir)):
            raise ValueError(f"--out must be a file outside the run directory, not {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    _emit(report)
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("residue", help="post-migration residue: remaining source_api references, "
                                       "expected (skipped by the run) vs unexpected; exit 1 on unexpected")
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="repo to scan (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the spec in --run/plan.json)")
    p.add_argument("--run", type=Path, default=None, help="run dir whose sites.json separates expected residue")
    p.add_argument("--fail-on", type=_csv, default=None, metavar="CATS",
                   help=f"comma list of categories that fail (default: code,test,string; of {','.join(CATEGORIES)})")
    p.add_argument("--expect-status", action="append", metavar="STATUS",
                   help="site status that makes residue expected (repeatable; default skipped, rolled_back, failed)")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--max-items", type=int, default=None, help="cap each listed section (default 500)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.set_defaults(func=cmd_residue)
