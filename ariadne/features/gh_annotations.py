"""Print GitHub Actions workflow commands that annotate a run's sites (or residue) in the PR diff.

Usage (inside a workflow step)::

    python -m ariadne gh-annotations --run runs/<run>
    python -m ariadne gh-annotations --repo . --spec specs/requests-to-httpx.json \\
        --summary "$GITHUB_STEP_SUMMARY" --check
    python -m ariadne gh-annotations --run R --limit 25 --path-prefix services/api/

Each finding becomes one line on stdout::

    ::error file=pkg/api.py,line=10,title=Ariadne%3A requests.get (high risk)::requests.get call ...

* level follows risk: high=error, medium=warning, low=notice (``features.gh-annotations.level_map``);
* message data is escaped (``%`` -> ``%25``, CR -> ``%0D``, LF -> ``%0A``) and property values also
  escape ``:`` -> ``%3A`` and ``,`` -> ``%2C``, so repo text cannot break or inject commands;
* GitHub shows at most 10 annotations of each level per step, so ``--limit`` (default 10, 0 = no
  limit) caps each level; the most severe findings are kept and the rest are counted as omitted;
* ``--summary FILE`` appends a Markdown summary (counts per level, a findings table, omitted counts)
  to FILE, normally ``$GITHUB_STEP_SUMMARY``.

Sources are the same as for ``codequality``: ``--run`` alone exports the run's sites; ``--repo`` /
``--spec`` run a residue scan (``--run`` then marks residue the run skipped on purpose as expected and
drops it unless ``--include-expected``). All repo text passes through ``guard.policy.redact``.

Exit codes: 0 ok; 1 with ``--check`` when any finding is error level (counting omitted ones);
2 bad input. ``--summary`` is the only file written.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "gh-annotations",
    "summary": "print GitHub Actions ::error/::warning/::notice annotations for a run's sites or residue, "
               "escaped, capped per level, with a step-summary Markdown option",
    "commands": ["gh-annotations"],
}

LEVELS = ("error", "warning", "notice")
DEFAULTS: dict[str, Any] = {
    "level_map": {"high": "error", "medium": "warning", "low": "notice"},
    "limit": 10,
    "summary_rows": 50,
    "title_prefix": "Ariadne",
}


def escape_data(text: str) -> str:
    """Escape a workflow-command message (the part after ``::``)."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def escape_property(text: str) -> str:
    """Escape a workflow-command property value (``file=``, ``title=`` ...)."""
    return escape_data(text).replace(":", "%3A").replace(",", "%2C")


def command(level: str, message: str, **props: Any) -> str:
    """One workflow command line, e.g. ``::warning file=a.py,line=3::msg``."""
    if level not in LEVELS:
        raise ValueError(f"unknown annotation level {level!r}")
    parts = ",".join(f"{k}={escape_property(str(v))}" for k, v in props.items() if v not in (None, ""))
    return f"::{level}{' ' + parts if parts else ''}::{escape_data(message)}"


def level_of(risk: str, level_map: dict[str, str]) -> str:
    level = level_map.get(risk) or "warning"
    if level not in LEVELS:
        raise ValueError(f"gh-annotations: level {level!r} for risk {risk!r} is not one of {LEVELS}")
    return level


def build_annotations(findings: list[Any], opts: dict[str, Any], *, limit: int, prefix: str = ""
                      ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """(kept annotations, omitted count per level). Kept order: error, warning, notice; then path, line."""
    if limit < 0:
        raise ValueError("--limit must be >= 0")
    rows = []
    for f in findings:
        level = level_of(f.risk, opts["level_map"])
        title = f"{opts['title_prefix']}: {f.symbol} ({f.risk} risk)" if f.symbol else opts["title_prefix"]
        msg = f.message + (f"\n{f.text}" if f.text else "")
        rows.append({"level": level, "file": prefix + f.path, "line": f.line, "title": title, "message": msg,
                     "symbol": f.symbol, "risk": f.risk, "status": f.status})
    rows.sort(key=lambda r: (LEVELS.index(r["level"]), r["file"], r["line"]))
    kept, omitted, used = [], Counter(), Counter()
    for r in rows:
        if limit and used[r["level"]] >= limit:
            omitted[r["level"]] += 1
            continue
        used[r["level"]] += 1
        kept.append(r)
    return kept, {lvl: omitted[lvl] for lvl in LEVELS if omitted[lvl]}


def render_commands(annotations: list[dict[str, Any]]) -> list[str]:
    return [command(a["level"], a["message"], file=a["file"], line=a["line"], title=a["title"])
            for a in annotations]


def _cell(text: Any) -> str:
    """A Markdown table cell: one line, pipes and backticks neutralised."""
    return " ".join(str(text).split()).replace("|", "\\|").replace("`", "'")


def render_summary(annotations: list[dict[str, Any]], omitted: dict[str, int], ctx: dict[str, Any],
                   rows: int) -> str:
    """Markdown for ``$GITHUB_STEP_SUMMARY``."""
    from ariadne.guard.policy import redact

    counts = Counter(a["level"] for a in annotations)
    what = "residue scan" if ctx.get("source") == "residue" else "migration sites"
    lines = [f"### Ariadne {what}" + (f": `{_cell(ctx['spec'])}`" if ctx.get("spec") else ""), ""]
    total = sum(counts.values()) + sum(omitted.values())
    if not total:
        lines += ["No findings.", ""]
        return "\n".join(lines)
    lines += ["| level | annotated | omitted |", "|---|---:|---:|"]
    lines += [f"| {lvl} | {counts[lvl]} | {omitted.get(lvl, 0)} |" for lvl in LEVELS]
    lines += ["", "| level | location | symbol | finding |", "|---|---|---|---|"]
    for a in annotations[:rows]:
        first = a["message"].splitlines()[0] if a["message"] else ""
        lines.append(f"| {a['level']} | `{_cell(a['file'])}:{a['line']}` | {_cell(a['symbol'])} | "
                     f"{_cell(redact(first))[:300]} |")
    if len(annotations) > rows:
        lines.append(f"\n{len(annotations) - rows} more annotated finding(s) not listed here.")
    if omitted:
        lines.append("\nOmitted by the per-level limit: "
                     + ", ".join(f"{n} {lvl}" for lvl, n in omitted.items()) + ".")
    return "\n".join(lines) + "\n"


def cmd_gh_annotations(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._codequality_export_findings import collect

    cfg = _config(args)
    opts = feature_config(cfg, FEATURE["name"], DEFAULTS)
    limit = int(opts["limit"] if args.limit is None else args.limit)
    findings, ctx = collect(args, cfg)
    prefix = args.path_prefix.strip("/") + "/" if args.path_prefix and args.path_prefix.strip("/") else ""
    annotations, omitted = build_annotations(findings, opts, limit=limit, prefix=prefix)
    for line in render_commands(annotations):
        print(line)
    if omitted:
        print(f"gh-annotations: omitted by --limit {limit}: {omitted}", file=sys.stderr)
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(render_summary(annotations, omitted, ctx, int(opts["summary_rows"])))
    n_errors = sum(a["level"] == "error" for a in annotations) + omitted.get("error", 0)
    return 1 if args.check and n_errors else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common
    from ariadne.features._codequality_export_findings import add_source_args

    p = sub.add_parser("gh-annotations", help="print GitHub Actions ::error/::warning/::notice annotations "
                                              "for a run's sites or a residue scan")
    _common(p, repo=False, spec=False)
    add_source_args(p)
    p.add_argument("--limit", type=int, default=None, help="max annotations per level (default 10; 0 = no limit)")
    p.add_argument("--summary", type=Path, default=None, metavar="FILE",
                   help="append a Markdown summary to FILE (e.g. \"$GITHUB_STEP_SUMMARY\")")
    p.add_argument("--path-prefix", default="", help="prefix for file paths when the repo is checked out "
                                                     "in a subdirectory of the workspace")
    p.add_argument("--check", action="store_true", help="exit 1 when any finding is error level")
    p.set_defaults(func=cmd_gh_annotations)
