"""Filesystem permission audit of a repo (``ariadne perm-audit``).

Usage::

    python -m ariadne perm-audit --repo path/to/repo                      # JSON report on stdout
    python -m ariadne perm-audit --repo R --format md --fail-on high
    python -m ariadne perm-audit --repo R --fix-plan                      # chmod suggestions (sh), never run
    python -m ariadne perm-audit scripts/ bin/ --large-mb 1

Every entry is ``lstat``-ed (symlinks are inspected, never followed). Checks (rule, severity):

* ``world-writable``       file or directory writable by everyone (a sticky directory is medium)   high
* ``setuid`` / ``setgid``  set-user/group-ID bit on a file                                         high
* ``symlink-outside-repo`` symlink whose target resolves outside the repo root                     medium
* ``dangling-symlink``     symlink whose target does not exist                                      low
* ``crlf-shell-script``    shell script (``.sh``/``.bash``/``.zsh``/``.ksh`` or an sh-family shebang)
                           with CRLF line endings: ``/bin/sh^M: bad interpreter``                   medium
* ``exec-non-script``      executable bit on a file that has no shebang and is not a native
                           binary (ELF, Mach-O, PE) nor a known executable type                      low
* ``shebang-not-exec``     file starting with ``#!`` without any executable bit (``info`` for a
                           module inside a Python package)                                          low
* ``large-file``           file larger than ``--large-mb`` (default 5 MiB)                          low

``--fix-plan`` prints a POSIX ``sh`` script of suggested fixes (``chmod o-w``, ``chmod a-x``,
``chmod +x``, ``chmod u-s,g-s``, commented hints for CRLF/symlinks/large files) instead of the report.
It is only printed: nothing is ever executed or changed. Paths are shell-quoted and redacted with
``guard.policy.redact``. Exit 1 when a finding at or above ``--fail-on`` (default medium) exists,
0 otherwise, 2 on bad input. Formats: json (default), md.
Config (``features.perm-audit``): fail_on, large_mb, exec_ok_suffixes, include, exclude, exclude_dirs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import stat
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "perm-audit",
    "summary": "filesystem permission audit: world-writable, setuid/setgid, exec bit vs shebang, symlinks out of "
               "the repo, CRLF shell scripts, large files; --fix-plan prints chmod suggestions (never runs them)",
    "commands": ["perm-audit"],
}

DEFAULTS: dict[str, Any] = {
    "fail_on": "medium",
    "large_mb": 5.0,
    "exec_ok_suffixes": [".sh", ".bash", ".zsh", ".ksh", ".exe", ".bat", ".cmd", ".com", ".run", ".bin", ".AppImage"],
    "include": [], "exclude": [], "exclude_dirs": [],
}
FORMATS = ("json", "md")
SHELL_SUFFIXES = (".sh", ".bash", ".zsh", ".ksh")
_BINARY_MAGIC = (b"\x7fELF", b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe",
                 b"\xca\xfe\xba\xbe", b"MZ")
_SHELLS = ("sh", "bash", "zsh", "ksh", "dash", "ash")
_HEAD = 4096


@dataclass
class Finding:
    path: str
    rule: str
    severity: str
    kind: str          # file | dir | symlink
    mode: str          # e.g. 0o755
    message: str
    fix: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _shebang(head: bytes) -> str | None:
    if not head.startswith(b"#!"):
        return None
    return head[2:].split(b"\n", 1)[0].strip().decode("utf-8", "replace")


def _is_shell(rel: str, shebang: str | None) -> bool:
    if rel.endswith(SHELL_SUFFIXES):
        return True
    if not shebang:
        return False
    parts = shebang.replace("\r", "").split()
    if not parts:
        return False
    prog = parts[0].rsplit("/", 1)[-1]
    if prog == "env" and len(parts) > 1:
        prog = next((p for p in parts[1:] if not p.startswith("-")), "").rsplit("/", 1)[-1]
    return prog in _SHELLS


def check_entry(rel: str, kind: str, mode: int, size: int, head: bytes, opts: dict[str, Any], *,
                in_package: bool = False, link_target: str | None = None, link_outside: bool = False,
                link_dangling: bool = False) -> list[Finding]:
    """Findings for one entry; pure (no filesystem access) so it can be unit-tested with any mode."""
    from ariadne.features._unsafe_calls_common import clean

    shown = clean(rel)
    m = f"0o{stat.S_IMODE(mode):o}"
    out: list[Finding] = []
    q = shlex.quote("./" + shown if shown.startswith("-") else shown)  # never parsed as a chmod option
    if kind == "symlink":
        if link_dangling:
            out.append(Finding(shown, "dangling-symlink", "low", kind, m, "symlink target does not exist",
                               f"# rm {q}   # or fix the target", clean(link_target or "")))
        elif link_outside:
            out.append(Finding(shown, "symlink-outside-repo", "medium", kind, m,
                               "symlink points outside the repository (content may differ per machine or leak files)",
                               f"# review: symlink {q} -> {shlex.quote(clean(link_target or ''))}", clean(link_target or "")))
        return out
    if mode & stat.S_IWOTH:
        sticky = kind == "dir" and bool(mode & stat.S_ISVTX)
        out.append(Finding(shown, "world-writable", "medium" if sticky else "high", kind, m,
                           f"{'directory' if kind == 'dir' else 'file'} is writable by every user",
                           f"chmod o-w {q}"))
    if kind != "file":
        return out
    if mode & stat.S_ISUID:
        out.append(Finding(shown, "setuid", "high", kind, m, "set-user-ID bit: runs with the owner's privileges",
                           f"chmod u-s {q}"))
    if mode & stat.S_ISGID:
        out.append(Finding(shown, "setgid", "high", kind, m, "set-group-ID bit: runs with the group's privileges",
                           f"chmod g-s {q}"))
    executable = bool(mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))
    shebang = _shebang(head)
    native = head.startswith(_BINARY_MAGIC)
    suffix_ok = any(rel.endswith(s) for s in opts["exec_ok_suffixes"])
    if executable and shebang is None and not native and not suffix_ok and size > 0:
        out.append(Finding(shown, "exec-non-script", "low", kind, m,
                           "executable bit on a file without a shebang (not a script or binary)", f"chmod a-x {q}"))
    if shebang is not None and not executable:
        sev = "info" if in_package and rel.endswith(".py") else "low"
        out.append(Finding(shown, "shebang-not-exec", sev, kind, m,
                           f"has a shebang ({clean(shebang)[:60]}) but no executable bit", f"chmod +x {q}"))
    if _is_shell(rel, shebang) and b"\r\n" in head:
        out.append(Finding(shown, "crlf-shell-script", "medium", kind, m,
                           "shell script with CRLF line endings fails with 'bad interpreter' on Unix",
                           f"# convert to LF: sed -i.bak 's/\\r$//' {q}"))
    limit = float(opts["large_mb"]) * 1024 * 1024
    if size > limit:
        out.append(Finding(shown, "large-file", "low", kind, m,
                           f"{size / 1024 / 1024:.1f} MiB (limit {opts['large_mb']} MiB); consider Git LFS or removing it",
                           f"# large: {q} ({size} bytes)", str(size)))
    return out


def audit(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._unsafe_calls_common import SEVERITIES, at_least, skip_dirs, walk

    base_real = Path(os.path.realpath(base))
    findings: list[Finding] = []
    errors: list[dict[str, str]] = []
    counts = Counter()
    for path, rel, kind in walk(base, roots, include=opts["include"], exclude=opts["exclude"], skip_dirs=skip_dirs(opts)):
        counts[kind] += 1
        try:
            st = os.lstat(path)
            head = b""
            target = None
            outside = dangling = False
            if kind == "symlink":
                target = os.readlink(path)
                resolved = Path(os.path.realpath(path))
                dangling = not resolved.exists()
                outside = not resolved.is_relative_to(base_real)
            elif kind == "file":
                with open(path, "rb") as fh:
                    head = fh.read(_HEAD)
            elif kind != "dir":
                continue
            in_pkg = (path.parent / "__init__.py").is_file()
            findings += check_entry(rel, kind, st.st_mode, st.st_size, head, opts, in_package=in_pkg,
                                    link_target=target, link_outside=outside, link_dangling=dangling)
        except OSError as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
    order = {s: i for i, s in enumerate(SEVERITIES)}
    findings.sort(key=lambda f: (order[f.severity], f.rule, f.path))
    failing = sum(at_least(f.severity, opts["fail_on"]) for f in findings)
    return {
        "root": str(base), "entries": {"files": counts["file"], "dirs": counts["dir"], "symlinks": counts["symlink"]},
        "errors": errors, "fail_on": opts["fail_on"], "large_mb": opts["large_mb"],
        "counts": {"total": len(findings), "by_severity": {s: sum(f.severity == s for f in findings) for s in SEVERITIES},
                   "by_rule": dict(Counter(f.rule for f in findings).most_common())},
        "failing": failing, "ok": failing == 0, "findings": [f.to_dict() for f in findings],
    }


_BREAKS = re.compile(r"[\r\n]")


def _comment(text: str) -> str:
    return "# " + _BREAKS.sub(lambda m: repr(m.group())[1:-1], text)


def render_fix_plan(report: dict[str, Any]) -> str:
    """A shell script of suggestions; commands are commented out unless they are plain chmods."""
    lines = ["#!/bin/sh", "# perm-audit fix plan (generated; review before running, nothing was executed)",
             _comment(f"root: {report['root']}"), f"cd {shlex.quote(report['root'])} || exit 1", ""]
    seen: set[str] = set()
    for f in report["findings"]:
        if not f["fix"] or f["fix"] in seen:
            continue
        seen.add(f["fix"])
        lines.append(_comment(f"[{f['severity']}] {f['rule']}: {f['path']}"))
        # a line break in a file name would end a comment and turn the rest into a command
        lines.append(f["fix"] if not _BREAKS.search(f["fix"]) else _comment(f"not emitted (line break in path): {f['fix']}"))
    if not seen:
        lines.append("# nothing to fix")
    return "\n".join(lines) + "\n"


def render_md(report: dict[str, Any]) -> str:
    from ariadne.features._unsafe_calls_common import md_cell

    c = report["counts"]
    e = report["entries"]
    out = ["# Permission audit", "", f"- Entries: {e['files']} files, {e['dirs']} dirs, {e['symlinks']} symlinks",
           f"- Findings: {c['total']} ({', '.join(f'{k} {v}' for k, v in c['by_severity'].items())})",
           f"- Gate (fail on `{report['fail_on']}`): **{'PASS' if report['ok'] else 'FAIL'}**", ""]
    if report["findings"]:
        out += ["| Severity | Path | Rule | Mode | Why | Suggested fix |", "|---|---|---|---|---|---|"]
        out += [f"| {f['severity']} | `{md_cell(f['path'])}` | `{f['rule']}` | {f['mode']} | {md_cell(f['message'])} | "
                f"`{md_cell(f['fix'] or '')}` |" for f in report["findings"]]
        out.append("")
    return "\n".join(out) + "\n"


def cmd_perm_audit(args: argparse.Namespace) -> int:
    from ariadne.features._unsafe_calls_common import check_severity, config_list, emit_output, resolve_roots, scan_options

    opts = scan_options(args, "perm-audit", DEFAULTS)
    if args.fail_on is not None:
        opts["fail_on"] = args.fail_on
    opts["fail_on"] = check_severity(opts["fail_on"], "fail_on")
    if args.large_mb is not None:
        opts["large_mb"] = args.large_mb
    try:
        opts["large_mb"] = float(opts["large_mb"])
    except (TypeError, ValueError) as e:
        raise ValueError(f"large_mb must be a number, got {opts['large_mb']!r}") from e
    if opts["large_mb"] <= 0:
        raise ValueError("--large-mb must be > 0")
    opts["exec_ok_suffixes"] = config_list(opts, "exec_ok_suffixes")
    base, roots = resolve_roots(args)
    report = audit(base, roots, opts)
    if args.fix_plan:
        rendered = render_fix_plan(report)
    elif args.format == "md":
        rendered = render_md(report)
    else:
        rendered = json.dumps(report, indent=2) + "\n"
    emit_output(args, rendered, {"total": report["counts"]["total"], "failing": report["failing"], "ok": report["ok"]})
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    from ariadne.features._unsafe_calls_common import SEVERITIES, add_scan_args

    p = sub.add_parser("perm-audit", help="filesystem permission audit (world-writable, setuid, exec bits, symlinks, "
                                          "CRLF scripts, large files); --fix-plan prints chmod suggestions",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--fail-on", choices=SEVERITIES, default=None, help="lowest severity giving exit 1 (default medium)")
    p.add_argument("--large-mb", type=float, default=None, help="size above which a file is reported (default 5)")
    p.add_argument("--fix-plan", action="store_true",
                   help="print a shell script of chmod suggestions instead of the report (never executed)")
    p.set_defaults(func=cmd_perm_audit)
