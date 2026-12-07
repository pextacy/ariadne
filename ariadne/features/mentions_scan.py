"""Mentions scan: find references to a spec's source API outside Python code.

The migration pipeline edits Python call sites, but a library swap also leaves stale
references in the rest of the repository: README examples, Sphinx docs, requirements
pins, ``pyproject``/``setup.cfg``/``tox.ini`` dependency lists, Dockerfiles that
``pip install`` the old package, shell scripts, Makefiles, CI workflows and the
markdown cells of Jupyter notebooks. ``ariadne mentions`` lists every one of them.

File kinds: ``docs`` (.md .markdown .rst .txt .adoc, README/CHANGES...), ``requirements``
(requirements*.txt/.in, constraints*), ``config`` (.yaml .yml .toml .ini .cfg .json .conf,
Pipfile, .flake8...), ``ci`` (.github/workflows, .gitlab-ci.yml, .travis.yml, .circleci,
Jenkinsfile...), ``dockerfile``, ``shell`` (.sh .bash .zsh, or a shell shebang),
``makefile`` (Makefile, *.mk) and ``notebook`` (markdown/raw cells of .ipynb). Python
files are never scanned (that is the job of ``ariadne search``/``plan``).

Matching is word-boundary based and case-sensitive (pip names in requirements files are
matched case-insensitively). Two kinds of needle come from ``spec.source_api``:

* ``symbol``   a dotted name such as ``requests.Session``; always ``high`` confidence;
                ``suggested_target`` is the paired ``target_api`` entry;
* ``package``  the top-level package (``requests``) not already covered by a symbol;
               ``high`` in an import, dependency pin, install command or code example
               (fenced block or inline backticks), ``medium`` as a bare word in a config/
               CI/shell/... file, ``low`` as a prose word in docs (often English, e.g.
               "HTTP requests"). ``suggested_target`` is the dominant target package.

Each mention carries path, kind, line, column (and ``cell`` for notebooks), the matched
symbol, confidence and reason, the redacted context line and, when the spec's line/import
rules rewrite the line, a ``suggested_line``.

Usage::

    ariadne mentions --repo path/to/repo --spec specs/requests-to-httpx.json
    ariadne mentions --repo R --spec S --kind docs --kind requirements --min-confidence low
    ariadne mentions --repo R --spec S --format text --out mentions.txt --check

Exit codes: 0 ok; 1 with ``--check`` when any mention at or above the confidence floor
remains; 2 bad input (missing repo, unreadable spec).

Config (``features.mentions``, all optional): ``min_confidence`` ("medium"),
``max_file_bytes`` (1000000), ``context_chars`` (240), ``max_mentions`` (5000),
``extra_exclude_dirs`` ([]). ``index.exclude_dirs`` is honoured like the indexer does.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "mentions",
    "summary": "find source-API references outside Python: docs, requirements, config, CI, Docker, shell, notebooks",
    "commands": ["mentions"],
}

DEFAULTS: dict[str, Any] = {
    "min_confidence": "medium",
    "max_file_bytes": 1_000_000,
    "context_chars": 240,
    "max_mentions": 5000,
    "extra_exclude_dirs": [],
}


def _settings(cfg: dict[str, Any], kinds: list[str] | None) -> tuple[Any, dict[str, Any]]:
    """(ScanSettings, feature config) from the Ariadne config and the ``--kind`` filter."""
    from ariadne.features import feature_config
    from ariadne.features._mentions_scan_core import KINDS, ScanSettings
    from ariadne.index.chunker import ALWAYS_EXCLUDED_DIRS, DEFAULT_EXCLUDE_DIRS

    fcfg = feature_config(cfg, FEATURE["name"], DEFAULTS)
    index_cfg = cfg.get("index") or {}
    excluded = [*index_cfg.get("exclude_dirs", DEFAULT_EXCLUDE_DIRS), *(fcfg.get("extra_exclude_dirs") or [])]
    unknown = sorted(set(kinds or []) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown --kind {', '.join(unknown)}; choose from {', '.join(KINDS)}")
    max_bytes, ctx = int(fcfg["max_file_bytes"]), int(fcfg["context_chars"])
    if max_bytes < 1 or ctx < 20:
        raise ValueError("features.mentions: max_file_bytes must be >= 1 and context_chars >= 20")
    settings = ScanSettings(
        exclude_dirs=frozenset(str(d).strip("/") for d in excluded) | ALWAYS_EXCLUDED_DIRS,
        max_file_bytes=max_bytes, context_chars=ctx,
        kinds=frozenset(kinds) if kinds else frozenset(KINDS),
    )
    return settings, fcfg


def _min_confidence(value: str) -> int:
    from ariadne.features._mentions_scan_core import CONFIDENCE_ORDER

    if value not in CONFIDENCE_ORDER:
        raise ValueError(f"min confidence must be one of {', '.join(CONFIDENCE_ORDER)}, got {value!r}")
    return CONFIDENCE_ORDER[value]


def scan_repo(repo: Path, spec: Any, cfg: dict[str, Any], *, kinds: list[str] | None = None,
              min_confidence: str | None = None, skip: Iterable[Path] = ()) -> dict[str, Any]:
    """Scan ``repo`` for mentions of ``spec.source_api``; files in ``skip`` (resolved) are not read."""
    from ariadne.features._mentions_scan_core import (
        CONFIDENCE_ORDER, LineScanner, build_needles, compile_line_rules, iter_files, notebook_cells, read_text,
    )
    from ariadne.guard.policy import redact

    repo = Path(repo).expanduser().resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"repository path is not a directory: {repo}")
    settings, fcfg = _settings(cfg, kinds)
    floor_name = min_confidence or str(fcfg["min_confidence"])
    floor = _min_confidence(floor_name)
    needles = build_needles(list(spec.source_api), list(spec.target_api))
    if not needles:
        raise ValueError(f"spec {spec.id!r} has no usable source_api symbols")
    scanner = LineScanner(needles, compile_line_rules(spec.rules), settings.context_chars)

    mentions: list[Any] = []
    files_by_kind: Counter[str] = Counter()
    skipped: list[str] = []
    skipped_paths = {Path(p).expanduser().resolve() for p in skip}
    for path, rel, kind in iter_files(repo, settings):
        if path.resolve() in skipped_paths:
            continue
        text = read_text(path, settings.max_file_bytes)
        if text is None:
            skipped.append(rel)
            continue
        files_by_kind[kind] += 1
        if kind == "notebook":
            for idx, src in notebook_cells(text):
                mentions.extend(scanner.scan_text(src, rel, kind, cell=idx))
        else:
            mentions.extend(scanner.scan_text(text, rel, kind))

    kept = [m for m in mentions if CONFIDENCE_ORDER[m.confidence] >= floor]
    return _report(repo, spec, kept, len(mentions) - len(kept), files_by_kind, skipped, floor_name,
                   int(fcfg["max_mentions"]), redact)


def _report(repo: Path, spec: Any, kept: list[Any], n_hidden: int, files_by_kind: Counter[str],
            skipped: list[str], floor_name: str, cap: int, redact: Any) -> dict[str, Any]:
    rows = []
    for m in kept[:max(cap, 0)]:
        row = m.to_dict()
        row["context"] = redact(row["context"])
        if row.get("suggested_line") is not None:
            row["suggested_line"] = redact(row["suggested_line"])
        rows.append(row)
    return {
        "spec": spec.id,
        "repo": str(repo),
        "min_confidence": floor_name,
        "n_files_scanned": sum(files_by_kind.values()),
        "files_by_kind": dict(sorted(files_by_kind.items())),
        "n_files_with_mentions": len({m.path for m in kept}),
        "n_mentions": len(kept),
        "n_hidden_below_confidence": n_hidden,
        "truncated": len(kept) > len(rows),
        "by_kind": dict(Counter(m.kind for m in kept).most_common()),
        "by_symbol": dict(Counter(m.symbol for m in kept).most_common()),
        "by_confidence": dict(Counter(m.confidence for m in kept).most_common()),
        "skipped_files": skipped,
        "mentions": rows,
    }


def render_text(report: dict[str, Any]) -> str:
    """Compact ``path:line:col`` listing, grep-style, with a summary footer."""
    lines = []
    for m in report["mentions"]:
        where = f"{m['path']}" + (f"[cell {m['cell']}]" if "cell" in m else "") + f":{m['line']}:{m['column']}"
        target = f" -> {m['suggested_target']}" if m.get("suggested_target") else ""
        lines.append(f"{where}: [{m['kind']}/{m['confidence']}] {m['symbol']}{target}  | {m['context']}")
        if m.get("suggested_line"):
            lines.append(f"    suggest: {m['suggested_line'].strip()}")
    lines.append(f"{report['n_mentions']} mention(s) in {report['n_files_with_mentions']} file(s); "
                 f"{report['n_files_scanned']} file(s) scanned; {report['n_hidden_below_confidence']} below "
                 f"confidence {report['min_confidence']!r} hidden")
    return "\n".join(lines) + "\n"


def cmd_mentions(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.pipeline import load_spec

    spec = load_spec(args.spec)
    cfg = _config(args)
    # neither the spec nor our own previous --out report count as stale mentions
    report = scan_repo(args.repo, spec, cfg, kinds=args.kind, min_confidence=args.min_confidence,
                       skip=[args.spec, *([args.out] if args.out else [])])
    if args.format == "text":
        payload = render_text(report)
    else:
        payload = json.dumps(report, indent=2, default=str) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
        _emit({"out": str(args.out), "format": args.format, "n_mentions": report["n_mentions"],
               "n_files_with_mentions": report["n_files_with_mentions"]})
    elif args.format == "text":
        print(payload, end="")
    else:
        _emit(report)
    return 1 if args.check and report["n_mentions"] else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common
    from ariadne.features._mentions_scan_core import CONFIDENCE_ORDER, KINDS

    p = sub.add_parser("mentions", help="find references to the spec's source API in docs, config, CI, "
                                         "Dockerfiles, shell scripts, Makefiles and notebooks (not Python)")
    _common(p)
    p.add_argument("--kind", action="append", choices=KINDS, default=None,
                   help="only scan this file kind (repeatable; default: all)")
    p.add_argument("--min-confidence", choices=tuple(CONFIDENCE_ORDER), default=None,
                   help="hide weaker mentions (default: features.mentions.min_confidence, 'medium')")
    p.add_argument("--format", choices=("json", "text"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output here instead of stdout")
    p.add_argument("--check", action="store_true", help="exit 1 when any mention remains (CI gate)")
    p.set_defaults(func=cmd_mentions)
