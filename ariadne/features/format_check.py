"""Formatting regression check for the files a migration run touched.

Usage::

    python -m ariadne format-check --run runs/<run>                  # baseline vs baseline + diff.patch
    python -m ariadne format-check --run runs/<run> --against repo   # baseline vs the repo as it is now
    python -m ariadne format-check --run runs/<run> --post DIR       # baseline vs a post-run tree / snapshot
    python -m ariadne format-check --run R --max-line-length 88 --ignore line-length

Touched files are those named in the run's ``diff.patch`` plus every snapshotted path. The
*baseline* of a file is its earliest snapshot (``baseline/snapshots`` first, then the per-batch
``snapshots/sNNN``; the same rule ``ariadne undo`` uses), else the current file with
``diff.patch`` reverse-applied. The *after* text comes from ``--against``:

* ``patch`` (default when the run has a ``diff.patch``): the baseline with the patch applied, i.e.
  exactly what the run produced, even when the repo has moved on or was rolled back;
* ``repo``: the file in the target repo now (``--repo``, default: the run's summary.json);
* ``--post DIR``: the file under DIR (a post-run copy or a ``snapshots/sNNN/files`` tree).

Checks (only lines the run added or changed are judged, so pre-existing style is not blamed):
``line-endings`` (EOL style changed or became mixed), ``trailing-whitespace``, ``mixed-indent``
(tab/space mix in an indent, or tabs added to a space-indented file and vice versa),
``final-newline`` (lost), ``line-length`` (new ``.py`` lines over the limit that were not already
there) and ``encoding`` (BOM added/removed, no longer UTF-8). The limit is ``--max-line-length``,
else ``features["format-check"]["max_line_length"]``, else ``line-length`` from the repo's
``pyproject.toml`` (``[tool.ruff]``, then ``[tool.black]``), else 100.

Exit codes: 0 no regressions, 1 regressions found, 2 bad input. Read-only; ``--out`` is its sole write.
"""
from __future__ import annotations

import argparse
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ariadne.features._shared import read_json_utf8 as _read_json

FEATURE = {
    "name": "format-check",
    "summary": "formatting regressions in the files a run touched (baseline vs patch/repo/post-run): line endings, "
               "trailing whitespace, tab/space mix, final newline, line length, BOM/encoding; exit 1 on regressions",
    "commands": ["format-check"],
}

DEFAULTS: dict[str, Any] = {
    "max_line_length": None,   # None: pyproject [tool.ruff]/[tool.black] line-length, else 100
    "ignore": [],              # check names never reported
}
FALLBACK_LINE_LENGTH = 100


@dataclass
class Pair:
    path: str
    before: bytes | None    # None: the run created the file
    after: bytes | None     # None: deleted / not available
    note: str = ""


def run_repo(run_dir: Path, repo: Path | None) -> Path | None:
    """``--repo``, else the repo recorded in the run's summary.json (None when unknown/missing)."""
    if repo is None and (run_dir / "summary.json").is_file():
        recorded = (_read_json(run_dir / "summary.json") or {}).get("repo")
        repo = Path(recorded) if isinstance(recorded, str) and recorded else None
    if repo is None:
        return None
    repo = repo.expanduser().resolve()
    return repo if repo.is_dir() else None


def line_length_limit(cli: int | None, fcfg: dict[str, Any], repo: Path | None) -> tuple[int, str]:
    """(limit, where it came from)."""
    if cli is not None:
        return cli, "cli"
    if fcfg.get("max_line_length"):
        return int(fcfg["max_line_length"]), "config"
    py = repo / "pyproject.toml" if repo else None
    if py is not None and py.is_file():
        try:
            tool = tomllib.loads(py.read_text(encoding="utf-8")).get("tool", {})
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            tool = {}
        for name in ("ruff", "black"):
            value = (tool.get(name) or {}).get("line-length")
            if isinstance(value, int) and value > 0:
                return value, f"pyproject [tool.{name}]"
    return FALLBACK_LINE_LENGTH, "default"


def _file_bytes(root: Path, rel: str) -> bytes | None:
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        return None
    return path.read_bytes()


def collect_pairs(run_dir: Path, against: str, repo: Path | None, post: Path | None) -> list[Pair]:
    """(before, after) bytes for every file the run touched."""
    from ariadne.features import _undo_run_patch as P
    from ariadne.features.undo_run import load_baselines

    baselines, _ = load_baselines(run_dir)
    patch_path = run_dir / "diff.patch"
    patches = {}
    if patch_path.is_file():
        for fp in P.parse_patch(patch_path.read_text(encoding="utf-8", errors="surrogateescape")):
            if not fp.binary:
                patches[fp.new_path or fp.old_path] = fp
    pairs: list[Pair] = []
    for rel in sorted(set(baselines) | {p for p in patches if p}):
        fp = patches.get(rel)
        base = baselines.get(rel)
        before = base.content if base is not None else None
        current = _file_bytes(post if post else repo, rel) if (post or repo) else None
        pair = Pair(rel, before, None)
        if base is None and fp is not None and fp.old_path is not None and current is not None:
            try:
                pair.before = P.encode(P.apply_hunks(P.decode(current), fp.hunks, reverse=True))
            except P.PatchError as e:
                pair.note = f"no baseline: snapshot missing and diff.patch does not reverse-apply ({e})"
                pairs.append(pair)
                continue
        if against == "patch" and not post:
            if fp is None:
                pair.after, pair.note = pair.before, "not in diff.patch (unchanged by the run)"
            elif fp.new_path is not None:
                try:
                    pair.after = P.encode(P.apply_hunks(P.decode(pair.before or b""), fp.hunks))
                except P.PatchError as e:
                    pair.note = f"diff.patch does not apply to the baseline ({e})"
        else:
            pair.after = current
            if current is None:
                pair.note = "not present in the " + ("post-run tree" if post else "repo") + " (deleted)"
        pairs.append(pair)
    return pairs


def check(pairs: list[Pair], max_len: int, ignore: set[str]) -> list[dict[str, Any]]:
    from ariadne.features._format_check_rules import compare

    rows: list[dict[str, Any]] = []
    for pair in pairs:
        row: dict[str, Any] = {"path": pair.path, "status": "created" if pair.before is None else "modified"}
        if pair.after is None:
            row.update(status="skipped", note=pair.note or "no after-version")
        elif pair.after == pair.before:
            row.update(status="unchanged")
        else:
            findings = [f.to_dict() for f in compare(pair.path, pair.before, pair.after, max_len)
                        if f.check not in ignore]
            row["findings"] = findings
        if pair.note and "note" not in row:
            row["note"] = pair.note
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], *, run_dir: Path, against: str, limit: tuple[int, str]) -> dict[str, Any]:
    from ariadne.features._format_check_rules import CHECKS
    from ariadne.guard.policy import redact

    counts = {c: 0 for c in CHECKS}
    for row in rows:
        for f in row.get("findings", []):
            counts[f["check"]] += 1
    regressions = sum(counts.values())
    for row in rows:
        if "note" in row:
            row["note"] = redact(row["note"])
    return {
        "run": str(run_dir), "against": against,
        "max_line_length": limit[0], "max_line_length_source": limit[1],
        "n_files": len(rows), "n_files_checked": sum(1 for r in rows if "findings" in r),
        "n_files_with_regressions": sum(1 for r in rows if r.get("findings")),
        "n_regressions": regressions, "by_check": {k: v for k, v in counts.items() if v},
        "verdict": "regressions" if regressions else "clean",
        "files": rows,
    }


def cmd_format_check(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._format_check_rules import CHECKS

    fcfg = feature_config(_config(args), "format-check", DEFAULTS)
    run_dir = args.run.expanduser().resolve()
    if not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    ignore = set(fcfg.get("ignore") or []) | set(args.ignore or [])
    unknown = ignore - set(CHECKS)
    if unknown:
        raise ValueError(f"unknown check(s) {', '.join(sorted(unknown))}; choose from {', '.join(CHECKS)}")
    repo = run_repo(run_dir, args.repo)
    post = args.post.expanduser().resolve() if args.post else None
    if post is not None and not post.is_dir():
        raise ValueError(f"--post is not a directory: {post}")
    against = "post" if post else (args.against or ("patch" if (run_dir / "diff.patch").is_file() else "repo"))
    if against == "repo" and repo is None:
        raise ValueError("--against repo needs --repo or a run whose summary.json names an existing repo")
    if args.max_line_length is not None and args.max_line_length < 1:
        raise ValueError("--max-line-length must be >= 1")
    limit = line_length_limit(args.max_line_length, fcfg, repo)
    pairs = collect_pairs(run_dir, against, repo, post)
    if not pairs:
        raise ValueError(f"{run_dir} has no diff.patch and no snapshots: nothing to check")
    out = summarize(check(pairs, limit[0], ignore), run_dir=run_dir, against=against, limit=limit)
    if args.out:
        args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _emit(out)
    return 1 if out["n_regressions"] else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("format-check", help="formatting regressions in the files a run touched (line endings, "
                                            "trailing whitespace, tabs, final newline, length, BOM); exit 1 if any")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, required=True, help="run directory (diff.patch and/or snapshots/)")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: from the run's summary.json)")
    p.add_argument("--against", choices=("patch", "repo"), default=None,
                   help="after-version: baseline + diff.patch (default) or the repo now")
    p.add_argument("--post", type=Path, default=None, help="directory holding the post-run files (overrides --against)")
    p.add_argument("--max-line-length", type=int, default=None,
                   help="line length limit for new .py lines (default: pyproject ruff/black line-length, else 100)")
    p.add_argument("--ignore", action="append", metavar="CHECK", help="check to skip (repeatable)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.set_defaults(func=cmd_format_check)
