"""Secret scanner for anything about to be shared (``ariadne scan-secrets``).

Usage::

    ariadne scan-secrets --run-dir runs/<run>                 # every text artifact of a run
    ariadne scan-secrets path/to/file.py some/dir             # arbitrary files / directories
    ariadne scan-secrets --run-dir runs/<run> --baseline known.json
    ariadne scan-secrets --run-dir runs/<run> --write-baseline known.json   # accept current findings
    ariadne scan-secrets docs/ --format text                  # one "file:line:col: kind" line each

Detectors: everything ``ariadne.guard.policy.find_secrets`` knows (Anthropic/OpenAI keys, AWS
access key ids, GitHub and Slack tokens, private-key headers, secret-named assignments, bearer
tokens, values of secret-named environment variables) plus AWS secret access keys, more AWS key
id prefixes, Slack config tokens and webhook URLs, whole private-key blocks, JWTs, Google API
keys, Stripe keys, npm tokens, URLs with embedded passwords and quoted (JSON/YAML/dict)
secret-named assignments. Overlapping hits are merged (a specific format beats a generic one).

Each finding reports file, line, column, kind, a masked value (at most the public type prefix
such as ``ghp_`` survives), its length, a redacted line of context and a ``fingerprint``: the
sha256 of the exact value. The value itself is never printed or written. ``--baseline FILE``
ignores known fingerprints; the file is a JSON list, ``{"fingerprints": [...]}``, a previous
scan-secrets JSON report, or plain text with one sha256 per line (``#`` comments allowed).
Lines carrying an allow marker (``ariadne: allow-secret`` or ``pragma: allowlist secret``)
are suppressed. Binary files, symlinks, oversized files and ignored directories are skipped
and listed.

Exit codes: 0 no new findings (or ``--write-baseline`` wrote the baseline), 1 secrets found,
2 bad input. Config: ``features["secret-scan"]`` (see ``DEFAULTS``).
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

FEATURE = {
    "name": "secret-scan",
    "summary": "scan a run dir or paths for secrets (masked report, sha256 baseline); exit 1 on findings",
    "commands": ["scan-secrets"],
}

DEFAULTS: dict[str, Any] = {
    "ignore_dirs": [".git", ".venv", "venv", ".tox", ".nox", "node_modules", "__pycache__", ".mypy_cache",
                    ".pytest_cache", ".ruff_cache", ".ariadne"],
    "max_file_mb": 10,          # larger files are skipped (and listed)
    "disabled_kinds": [],       # e.g. ["environment-secret-value"]
    "allow_markers": ["ariadne: allow-secret", "pragma: allowlist secret"],
    "context_chars": 160,       # max length of the redacted context line
}

_BINARY_SNIFF_BYTES = 8192
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    column: int
    kind: str
    masked: str
    length: int
    fingerprint: str
    context: str


def _fingerprints_from_json(data: Any) -> list[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if isinstance(data.get("fingerprints"), list):
            return data["fingerprints"]
        if isinstance(data.get("findings"), list):
            return [f.get("fingerprint") for f in data["findings"] if isinstance(f, dict)]
    raise ValueError("baseline JSON must be a list, {'fingerprints': [...]} or a scan-secrets report")


def load_baseline(path: Path) -> set[str]:
    """Known fingerprints from a baseline file (JSON forms or one sha256 per text line)."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as e:
        raise ValueError(f"baseline file not found: {path}") from e
    try:
        raw = _fingerprints_from_json(json.loads(text))
    except json.JSONDecodeError:
        raw = [ln.split("#", 1)[0].strip() for ln in text.splitlines()]
        raw = [r for r in raw if r]
    out: set[str] = set()
    for item in raw:
        fp = str(item).strip().lower()
        if not _SHA256_RE.match(fp):
            raise ValueError(f"baseline {path}: not a sha256 fingerprint: {str(item)[:20]!r}")
        out.add(fp)
    return out


def _iter_files(root: Path, ignore: set[str], skipped: list[dict[str, str]]) -> Iterator[Path]:
    """Regular files under ``root`` (a file or directory), sorted; symlinks are skipped.

    Unreadable directories are listed in ``skipped`` instead of silently vanishing from the scan.
    """
    from ariadne.guard.policy import redact

    def skip(path: Path | str, reason: str) -> None:
        skipped.append({"file": redact(str(path)), "reason": reason})

    if root.is_symlink():
        skip(root, "symlink")
        return
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(
            root, onerror=lambda e: skip(e.filename or root, f"unreadable: {type(e).__name__}")):
        kept_dirs = []
        for d in sorted(dirnames):
            if d in ignore:
                continue
            if (Path(dirpath) / d).is_symlink():
                skip(Path(dirpath) / d, "symlink")
            else:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_symlink():
                skip(path, "symlink")
            elif path.is_file():
                yield path


def _read_text(path: Path, max_bytes: int) -> tuple[str | None, str]:
    """``(text, "")`` or ``(None, reason)`` for files that are not scanned."""
    try:
        size = path.stat().st_size
        if size > max_bytes:
            return None, f"larger than {max_bytes} bytes"
        data = path.read_bytes()
    except OSError as e:
        return None, f"unreadable: {type(e).__name__}"
    if b"\0" in data[:_BINARY_SNIFF_BYTES]:
        return None, "binary"
    return data.decode("utf-8", errors="replace"), ""


def scan_text(text: str, file: str, opts: dict[str, Any]) -> tuple[list[Finding], int]:
    """Findings in one text plus the number suppressed by inline allow markers."""
    from ariadne.features._secret_scan_detect import detect, fingerprint, mask, redact_spans
    from ariadne.guard.policy import redact

    spans = detect(text, disabled=frozenset(opts["disabled_kinds"]))
    line_starts = [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]
    lines = text.split("\n")
    markers = [m.lower() for m in opts["allow_markers"]]
    by_line: dict[int, list[tuple[int, int]]] = {}
    located = []
    for span in spans:
        idx = bisect.bisect_right(line_starts, span.start) - 1
        col = span.start - line_starts[idx]
        end_col = min(span.end - line_starts[idx], len(lines[idx]))
        by_line.setdefault(idx, []).append((col, end_col))
        located.append((span, idx, col))
    findings: list[Finding] = []
    allowed = 0
    for span, idx, col in located:
        line = lines[idx]
        if any(m in line.lower() for m in markers):
            allowed += 1
            continue
        value = text[span.start:span.end]
        context = redact(redact_spans(line, by_line[idx])).strip()[: opts["context_chars"]]
        findings.append(Finding(file=file, line=idx + 1, column=col + 1, kind=span.kind, masked=mask(value),
                                length=len(value), fingerprint=fingerprint(value), context=context))
    return findings, allowed


def scan_paths(roots: list[Path], opts: dict[str, Any], baseline: set[str]) -> dict[str, Any]:
    """Scan every root; returns the JSON report (findings minus baselined ones)."""
    from ariadne.guard.policy import redact

    skipped: list[dict[str, str]] = []
    findings: list[Finding] = []
    n_files = n_allowed = 0
    max_bytes = int(float(opts["max_file_mb"]) * 1024 * 1024)
    seen: set[Path] = set()
    for root in roots:
        for path in _iter_files(root, set(opts["ignore_dirs"]), skipped):
            real = path.resolve()
            if real in seen:
                continue
            seen.add(real)
            text, reason = _read_text(path, max_bytes)
            if text is None:
                skipped.append({"file": redact(str(path)), "reason": reason})
                continue
            n_files += 1
            found, allowed = scan_text(text, redact(str(path)), opts)
            findings.extend(found)
            n_allowed += allowed
    new = [f for f in findings if f.fingerprint not in baseline]
    by_kind: dict[str, int] = {}
    for f in new:
        by_kind[f.kind] = by_kind.get(f.kind, 0) + 1
    return {
        "roots": [redact(str(r)) for r in roots],
        "n_files_scanned": n_files,
        "n_findings": len(new),
        "n_baselined": len(findings) - len(new),
        "n_allowed_inline": n_allowed,
        "by_kind": dict(sorted(by_kind.items())),
        "findings": [asdict(f) for f in new],
        "all_fingerprints": sorted({f.fingerprint for f in findings}),
        "skipped": skipped,
    }


def _roots(args: argparse.Namespace) -> list[Path]:
    roots: list[Path] = []
    if args.run_dir is not None:
        if not args.run_dir.is_dir():
            raise ValueError(f"--run-dir {args.run_dir} is not a directory")
        roots.append(args.run_dir)
    for p in args.paths:
        if not p.exists() and not p.is_symlink():
            raise ValueError(f"path does not exist: {p}")
        roots.append(p)
    if not roots:
        raise ValueError("nothing to scan: give --run-dir and/or one or more paths")
    return roots


def _options(args: argparse.Namespace) -> dict[str, Any]:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    for key in ("ignore_dirs", "disabled_kinds", "allow_markers"):
        if not isinstance(opts.get(key), list):
            raise ValueError(f"features.{FEATURE['name']}.{key} must be a list")
    opts["disabled_kinds"] = list(opts["disabled_kinds"]) + list(args.disable or [])
    return opts


def _text_lines(report: dict[str, Any]) -> list[str]:
    lines = [f"{f['file']}:{f['line']}:{f['column']}: {f['kind']} {f['masked']} "
             f"(len {f['length']}, sha256 {f['fingerprint'][:12]})" for f in report["findings"]]
    lines.append(f"{report['n_findings']} finding(s) in {report['n_files_scanned']} file(s); "
                 f"{report['n_baselined']} baselined, {report['n_allowed_inline']} allowed inline, "
                 f"{len(report['skipped'])} skipped")
    return lines


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def cmd_scan_secrets(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    roots = _roots(args)
    opts = _options(args)
    baseline = load_baseline(args.baseline) if args.baseline else set()
    report = scan_paths(roots, opts, baseline)
    fingerprints = report.pop("all_fingerprints")
    if args.write_baseline:
        _write_json(args.write_baseline, {"fingerprints": fingerprints})
        report["baseline_written"] = {"path": str(args.write_baseline), "n_fingerprints": len(fingerprints)}
    if args.out:
        _write_json(args.out, report)
    if args.format == "text":
        print("\n".join(_text_lines(report)))
    else:
        _emit(report)
    return 1 if report["n_findings"] and not args.write_baseline else 0


def register(sub: Any) -> None:
    p = sub.add_parser("scan-secrets", help="scan a run dir or files for secrets before sharing "
                                            "(masked output, sha256 baseline; exit 1 on findings)")
    p.add_argument("paths", nargs="*", type=Path, help="files or directories to scan")
    p.add_argument("--run-dir", type=Path, default=None, help="run directory: scan all its text artifacts")
    p.add_argument("--baseline", type=Path, default=None, help="ignore findings whose sha256 fingerprint is listed here")
    p.add_argument("--write-baseline", type=Path, default=None,
                   help="write every current fingerprint to this file (JSON) and exit 0")
    p.add_argument("--disable", action="append", metavar="KIND", help="skip a detector kind (repeatable)")
    p.add_argument("--format", choices=("json", "text"), default="json", help="stdout format (default: json)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_scan_secrets)
