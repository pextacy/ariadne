"""Inventory of lint / type-checker / coverage / formatter suppressions (``ariadne suppressions``).

Usage::

    python -m ariadne suppressions --repo workspace/targets/simple-salesforce       # JSON report
    python -m ariadne suppressions --repo REPO --format text
    python -m ariadne suppressions --repo REPO --format md --blanket-only --out suppressions.md
    python -m ariadne suppressions --repo REPO --kind noqa --kind type-ignore --fail-on-blanket

Python files are tokenized (so directives inside strings and docstrings never count); each
``#``-separated segment of a comment is checked for a directive at its start:

=================  =====================================================  ============================
kind               forms                                                  blanket when
=================  =====================================================  ============================
``type-ignore``    ``# type: ignore``, ``# type: ignore[attr-defined]``   no ``[codes]``
``pyright-ignore`` ``# pyright: ignore[reportX]``                         no ``[codes]``
``mypy-file``      ``# mypy: ignore-errors`` / ``disable-error-code=..``  ``ignore-errors``
``noqa``           ``# noqa``, ``# noqa: E501,F401``                      no codes
``noqa-file``      ``# flake8: noqa``, ``# ruff: noqa[: F401]``           no codes
``pylint``         ``# pylint: disable=..`` / ``disable-next=..`` /       ``all``, ``skip-file``
                   ``enable=..`` / ``skip-file``
``nosec``          ``# nosec``, ``# nosec B101,B602``                     no codes
``no-cover``       ``# pragma: no cover`` / ``no branch``                 never (block scope noted)
``fmt``            ``# fmt: off`` / ``on`` / ``skip``                     ``off`` never turned back on
``isort``          ``# isort: skip`` / ``skip_file`` / ``off`` / ``on``   ``skip_file``
=================  =====================================================  ============================

Each finding has ``codes``, ``bare`` (a directive that takes codes but has none), ``scope`` (``line``,
``next-line``, ``block`` for a standalone ``pylint: disable`` or a ``no cover`` on a compound
statement, ``region`` for ``fmt: off``..``on``, ``file``) and ``blanket`` with the reason. Counts are
given per kind, per code (``noqa:E501``, ``type-ignore[attr-defined]``) and per file, with a
``density`` (suppressions per 1000 code lines).

Formats: ``json`` (default), ``text``, ``md``. Exit codes: 0 ok, 1 with ``--fail-on-blanket`` when a
blanket suppression is found, 2 bad input. Config (``features.suppressions``): include, exclude,
exclude_dirs, kinds (all), max_findings (5000).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import tokenize
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features.complexity import split_lines
from ariadne.features._shared import md_cell_or_empty as _md

FEATURE = {
    "name": "suppressions",
    "summary": "inventory of lint/type suppressions (type: ignore, noqa, pragma: no cover, pylint: disable, nosec, "
               "fmt: off, isort) via tokenize: bare vs code-specific, counts per file/code, blanket ones flagged",
    "commands": ["suppressions"],
}

FORMATS = ("json", "text", "md")
KINDS = ("type-ignore", "pyright-ignore", "mypy-file", "noqa", "noqa-file", "pylint", "nosec", "no-cover", "fmt", "isort")
DEFAULTS: dict[str, Any] = {"include": [], "exclude": [], "exclude_dirs": [], "kinds": list(KINDS), "max_findings": 5000}

_CODES_SPLIT = re.compile(r"[,\s]+")
_RX: list[tuple[str, re.Pattern[str]]] = [
    ("type-ignore", re.compile(r"type:\s*ignore(?![\w-])(?:\[([^\]]*)\])?")),
    ("pyright-ignore", re.compile(r"pyright:\s*ignore(?![\w-])(?:\[([^\]]*)\])?")),
    ("mypy-file", re.compile(r"mypy:\s*(ignore-errors|disable-error-code\s*=\s*[\"']?([\w\-, ]+)[\"']?)")),
    ("noqa-file", re.compile(r"(?i)(flake8|ruff):\s*noqa(?![\w-])(?::\s*([A-Z]+[0-9]+(?:[,\s]+[A-Z]+[0-9]+)*))?")),
    ("noqa", re.compile(r"(?i)noqa(?![\w-])(?:\s*:\s*([A-Z]+[0-9]+(?:[,\s]+[A-Z]+[0-9]+)*))?")),
    ("pylint", re.compile(r"pylint:\s*(disable-next|disable-msg|disable|enable-msg|enable|skip-file)(?![\w-])(?:\s*=\s*([\w\-, ]+))?")),
    ("nosec", re.compile(r"nosec(?![\w-])(?:[:\s]+((?:B\d{3}|[a-z_]+)(?:[,\s]+(?:B\d{3}|[a-z_]+))*))?")),
    ("no-cover", re.compile(r"pragma:\s*no\s*(cover|branch)\b")),
    ("fmt", re.compile(r"fmt:\s*(off|on|skip)\b")),
    ("isort", re.compile(r"isort:\s*(skip_file|skip|off|on)\b")),
]


@dataclass
class Finding:
    path: str
    line: int
    kind: str
    directive: str
    codes: list[str] = field(default_factory=list)
    bare: bool = False
    scope: str = "line"
    blanket: bool = False
    reason: str | None = None
    code: str = ""
    end_line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _codes(raw: str | None) -> list[str]:
    return [c for c in _CODES_SPLIT.split(raw or "") if c]


def _segments(comment: str) -> list[str]:
    """``# a  # b`` -> ["a", "b"]: the text after each ``#`` with leading space removed."""
    return [s.strip() for s in comment.lstrip("#").split("#") if s.strip()]


def parse_directives(comment: str) -> list[tuple[str, re.Match[str]]]:
    out: list[tuple[str, re.Match[str]]] = []
    for seg in _segments(comment):
        for kind, rx in _RX:
            m = rx.match(seg)
            if m:
                out.append((kind, m))
                break
    return out


def _comments(text: str) -> tuple[list[tuple[int, int, str, str]], bool]:
    """(line, col, comment, code before it) for every ``#`` comment, and whether tokenize succeeded."""
    lines = split_lines(text)
    out: list[tuple[int, int, str, str]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                ln, col = tok.start
                before = lines[ln - 1][:col] if 0 < ln <= len(lines) else ""
                out.append((ln, col, tok.string, before))
        return out, True
    except (tokenize.TokenError, IndentationError, SyntaxError):
        from ariadne.features._fixme_scan_comments import PYTHON, generic_comments

        out = []
        for ln, col, body in generic_comments(text, PYTHON):
            before = lines[ln - 1][: col - 1] if 0 < ln <= len(lines) else ""
            out.append((ln, col - 1, "#" + body, before))
        return out, False


def scan_text(text: str, rel: str, kinds: set[str]) -> tuple[list[Finding], bool]:
    from ariadne.guard.policy import redact

    lines = split_lines(text)
    comments, ok = _comments(text)
    found: list[Finding] = []
    fmt_open: Finding | None = None
    pylint_open: dict[str, Finding] = {}
    for ln, _col, comment, before in comments:
        standalone = not before.strip()
        code_line = redact(lines[ln - 1].strip()[:160]) if 0 < ln <= len(lines) else ""
        for kind, m in parse_directives(comment):
            f = Finding(rel, ln, kind, m.group(0).strip(), code=code_line)
            if kind in ("type-ignore", "pyright-ignore"):
                f.codes = _codes(m.group(1))
                f.bare = not f.codes
                if f.bare:
                    f.blanket, f.reason = True, "silences every type error on the line"
                if standalone:
                    f.scope = "file" if ln < _first_code_line(lines) else "line"
                    if f.scope == "file":
                        f.blanket, f.reason = True, "a type: ignore before any code silences the whole file"
            elif kind == "mypy-file":
                f.scope = "file"
                if m.group(1).startswith("ignore-errors"):
                    f.blanket, f.reason = True, "mypy ignores every error in the file"
                else:
                    f.codes = _codes(m.group(2))
            elif kind == "noqa":
                f.codes = [c.upper() for c in _codes(m.group(1))]
                f.bare = not f.codes
                if f.bare:
                    f.blanket, f.reason = True, "silences every lint rule on the line"
            elif kind == "noqa-file":
                f.scope = "file"
                f.codes = [c.upper() for c in _codes(m.group(2))]
                f.bare = not f.codes
                if f.bare:
                    f.blanket, f.reason = True, f"{m.group(1).lower()}: noqa disables linting for the whole file"
            elif kind == "pylint":
                action = m.group(1).removesuffix("-msg")
                f.codes = _codes(m.group(2))
                f.directive = f"pylint: {action}" + (f"={','.join(f.codes)}" if f.codes else "")
                if action == "skip-file":
                    f.scope, f.blanket, f.reason = "file", True, "pylint skips the whole file"
                elif action == "enable":
                    for c in f.codes:
                        opened = pylint_open.pop(c, None)
                        if opened is not None:
                            opened.end_line = ln
                    continue  # re-enabling is not a suppression
                else:
                    f.bare = not f.codes
                    if action == "disable-next":
                        f.scope = "next-line"
                    elif standalone:
                        f.scope = "block"
                        for c in f.codes:
                            pylint_open[c] = f
                    if f.bare or "all" in f.codes:
                        f.blanket, f.reason = True, "disables every pylint check" + (
                            "" if f.scope == "line" else " for the rest of the scope")
            elif kind == "nosec":
                f.codes = _codes(m.group(1))
                f.bare = not f.codes
                if f.bare:
                    f.blanket, f.reason = True, "silences every bandit check on the line"
            elif kind == "no-cover":
                f.codes = [m.group(1)]
                if before.rstrip().endswith(":"):
                    f.scope = "block"
            elif kind == "fmt":
                state = m.group(1)
                if state == "off":
                    f.scope = "region"
                    fmt_open = f
                elif state == "on":
                    if fmt_open is not None:
                        fmt_open.end_line = ln
                        fmt_open = None
                    continue  # the closing marker is not a suppression of its own
                f.codes = [state]
            elif kind == "isort":
                state = m.group(1)
                f.codes = [state]
                if state == "skip_file":
                    f.scope, f.blanket, f.reason = "file", True, "isort skips the whole file"
                elif state == "off":
                    f.scope = "region"
                elif state == "on":
                    continue
            if kind in kinds:
                found.append(f)
    if fmt_open is not None and "fmt" in kinds:
        fmt_open.blanket, fmt_open.reason = True, "fmt: off is never turned back on (formatter off to end of file)"
        fmt_open.end_line = len(lines)
    return found, ok


def _first_code_line(lines: list[str]) -> int:
    for i, line in enumerate(lines, 1):
        s = line.strip()
        if s and not s.startswith("#"):
            return i
    return len(lines) + 1


def _code_key(f: dict[str, Any]) -> list[str]:
    if f["kind"] in ("type-ignore", "pyright-ignore"):
        return [f"{f['kind']}[{c}]" for c in f["codes"]] or [f"{f['kind']} (bare)"]
    if f["kind"] in ("no-cover", "fmt", "isort"):
        return [f"{f['kind']}:{c}" for c in f["codes"]] or [f["kind"]]
    return [f"{f['kind']}:{c}" for c in f["codes"]] or [f"{f['kind']} (bare)"]


def scan(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._unsafe_calls_common import is_test_path, iter_files, read_source, skip_dirs

    kinds = set(opts["kinds"])
    findings: list[dict[str, Any]] = []
    per_file: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    n_files = 0
    total_loc = 0
    for path, rel in iter_files(base, roots, suffixes=(".py", ".pyi"), include=opts["include"],
                                exclude=opts["exclude"], skip_dirs=skip_dirs(opts)):
        try:
            text = read_source(path)
        except (OSError, UnicodeDecodeError, SyntaxError) as e:
            errors.append({"path": rel, "error": type(e).__name__})
            continue
        n_files += 1
        loc = sum(1 for ln in split_lines(text) if ln.strip() and not ln.strip().startswith("#"))
        total_loc += loc
        found, ok = scan_text(text, rel, kinds)
        if not ok:
            errors.append({"path": rel, "error": "tokenize failed; comments found by a fallback scanner"})
        if found:
            per_file[rel] = {"path": rel, "count": len(found), "blanket": sum(f.blanket for f in found),
                             "loc": loc, "density": round(1000 * len(found) / loc, 1) if loc else None,
                             "is_test": is_test_path(rel),
                             "by_kind": dict(sorted(Counter(f.kind for f in found).items()))}
        findings += [f.to_dict() for f in found]
    findings.sort(key=lambda f: (f["path"], f["line"], f["kind"]))
    by_code: Counter[str] = Counter(k for f in findings for k in _code_key(f))
    limit = int(opts["max_findings"])
    files = sorted(per_file.values(), key=lambda r: (-r["count"], r["path"]))
    blanket = [f for f in findings if f["blanket"]]
    shown = blanket if opts.get("blanket_only") else findings
    return {
        "root": str(base), "files_scanned": n_files, "code_lines": total_loc, "kinds": sorted(kinds),
        "summary": {
            "n_findings": len(findings), "n_blanket": len(blanket),
            "n_bare": sum(f["bare"] for f in findings),
            "n_code_specific": sum(bool(f["codes"]) and f["kind"] not in ("no-cover", "fmt", "isort") for f in findings),
            "n_files": len(per_file),
            "density_per_kloc": round(1000 * len(findings) / total_loc, 2) if total_loc else 0.0,
            "by_kind": {k: c for k, c in Counter(f["kind"] for f in findings).most_common()},
            "by_scope": dict(sorted(Counter(f["scope"] for f in findings).items())),
            "by_code": dict(by_code.most_common(50)),
            "blanket_by_kind": {k: c for k, c in Counter(f["kind"] for f in blanket).most_common()},
            "truncated": len(shown) > limit,
        },
        "files": files, "findings": shown[:limit], "errors": errors,
    }


def render_text(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    out = [f"{s['n_findings']} suppression(s) in {s['n_files']} file(s) of {rep['files_scanned']} "
           f"({s['density_per_kloc']}/kloc); blanket {s['n_blanket']}, bare {s['n_bare']}",
           "by kind: " + (", ".join(f"{k} {c}" for k, c in s["by_kind"].items()) or "none"), ""]
    if s["by_code"]:
        out.append("top codes: " + ", ".join(f"{k} {c}" for k, c in list(s["by_code"].items())[:15]))
        out.append("")
    for f in rep["findings"]:
        flag = " BLANKET" if f["blanket"] else ""
        scope = f" [{f['scope']}{'-' + str(f['end_line']) if f['end_line'] else ''}]" if f["scope"] != "line" else ""
        out.append(f"{f['path']}:{f['line']}: {f['kind']}{flag}{scope} {f['directive']}"
                   + (f" -- {f['reason']}" if f["reason"] else ""))
    for e in rep["errors"]:
        out.append(f"note {e['path']}: {e['error']}")
    return "\n".join(out).rstrip() + "\n"


def render_md(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    out = ["# Suppressions", "",
           f"- Suppressions: **{s['n_findings']}** in {s['n_files']} of {rep['files_scanned']} file(s) "
           f"({s['density_per_kloc']} per 1000 code lines)",
           f"- Blanket: **{s['n_blanket']}**; bare: {s['n_bare']}; code-specific: {s['n_code_specific']}", ""]
    if s["by_kind"]:
        out += ["| Kind | Count | Blanket |", "|---|--:|--:|"]
        out += [f"| `{k}` | {c} | {s['blanket_by_kind'].get(k, 0)} |" for k, c in s["by_kind"].items()]
        out.append("")
    if s["by_code"]:
        out += ["| Code | Count |", "|---|--:|"] + [f"| `{_md(k)}` | {c} |" for k, c in s["by_code"].items()] + [""]
    if rep["files"]:
        out += ["## Files", "", "| File | Count | Blanket | Per kloc |", "|---|--:|--:|--:|"]
        out += [f"| `{_md(r['path'])}`{' (test)' if r['is_test'] else ''} | {r['count']} | {r['blanket']} | "
                f"{r['density'] if r['density'] is not None else '-'} |" for r in rep["files"]]
        out.append("")
    flagged = [f for f in rep["findings"] if f["blanket"]]
    if flagged:
        out += ["## Blanket suppressions", "", "| Location | Kind | Directive | Why |", "|---|---|---|---|"]
        out += [f"| `{_md(f['path'])}:{f['line']}` | {f['kind']} | `{_md(f['directive'])}` | {_md(f['reason'])} |"
                for f in flagged]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def cmd_suppressions(args: argparse.Namespace) -> int:
    from ariadne.features._unsafe_calls_common import config_list, emit_output, resolve_roots, scan_options

    opts = scan_options(args, FEATURE["name"], DEFAULTS)
    kinds = list(args.kind or []) or config_list(opts, "kinds")
    unknown = sorted(set(kinds) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown kind(s) {unknown}; known: {', '.join(KINDS)}")
    opts["kinds"] = kinds
    opts["blanket_only"] = bool(args.blanket_only)
    if int(opts["max_findings"]) < 1:
        raise ValueError("max_findings must be >= 1")
    base, roots = resolve_roots(args)
    rep = scan(base, roots, opts)
    rendered = (render_text(rep) if args.format == "text" else render_md(rep) if args.format == "md"
                else json.dumps(rep, indent=2) + "\n")
    s = rep["summary"]
    emit_output(args, rendered, {"n_findings": s["n_findings"], "n_blanket": s["n_blanket"], "by_kind": s["by_kind"]})
    return 1 if args.fail_on_blanket and s["n_blanket"] else 0


def register(sub: Any) -> None:
    from ariadne.features._unsafe_calls_common import add_scan_args

    p = sub.add_parser("suppressions", help=FEATURE["summary"], description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--kind", action="append", choices=KINDS, help="only these kinds (repeatable)")
    p.add_argument("--blanket-only", action="store_true", help="list only blanket suppressions (counts stay complete)")
    p.add_argument("--fail-on-blanket", action="store_true", help="exit 1 when a blanket suppression is found")
    p.set_defaults(func=cmd_suppressions)
