"""Gitignore check: does ``.gitignore`` cover what a Python repo should never commit?

Usage::

    ariadne gitignore-check --repo workspace/targets/simple-salesforce     # JSON report (dry run)
    ariadne gitignore-check --repo REPO --format md                        # markdown report
    ariadne gitignore-check --repo REPO --write                            # append the missing lines

Two questions are answered:

1. **coverage**: for every expected entry (virtualenvs, ``__pycache__/``, ``*.py[cod]``,
   ``build/``/``dist/``/``*.egg-info/``, ``.pytest_cache/``, ``.ruff_cache/``, ``.mypy_cache/``,
   ``.tox/``, coverage files, Ariadne's ``runs/`` and ``.index/`` caches, ``.env`` and key files)
   a probe path is matched against the repo's ignore rules. Entries marked *always* are suggested
   even when nothing matching exists yet; the others only when such a path is present;
2. **offenders**: files and directories present in the working tree that match an expected
   entry (or are a virtualenv, i.e. hold ``pyvenv.cfg``) but are not ignored. A matching directory
   is reported once and not descended into. File contents are never read.

Ignore rules come from ``.gitignore`` files at every level (patterns relative to their directory)
plus ``.git/info/exclude``, matched by a pure-Python implementation of gitignore semantics:
comments and escapes (``\\#``, ``\\!``, trailing spaces), ``!`` negation (last match wins), dir-only
patterns (``foo/``), anchoring (a ``/`` anywhere but the end), ``*``, ``?``, ``[...]`` classes and
``**`` (leading ``**/``, trailing ``/**``, inner ``/**/``), and the rule that nothing inside an
ignored directory can be re-included. Git itself is not run (tracked-ness is not checked).

``--write`` appends the suggested lines to ``<repo>/.gitignore`` under a marker comment (created
if missing); without it nothing is written. Exit 1 when lines are missing or offenders exist
(``--no-fail`` reports only). Config (``features.gitignore-check``, optional): ``extra``
(additional ``[pattern, ...]`` lines to expect, always), ``max_offenders``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

FEATURE = {
    "name": "gitignore-check",
    "summary": "check .gitignore covers venvs, caches, build output, coverage, Ariadne runs/index and secrets; "
               "find present-but-unignored files (pure-Python gitignore matching); --write appends lines",
    "commands": ["gitignore-check"],
}

DEFAULTS: dict[str, Any] = {"extra": [], "max_offenders": 200}
FORMATS: tuple[str, ...] = ("json", "md")
MARKER = "# added by ariadne gitignore-check"

# (category, suggested line, probe path, probe is dir, always suggest)
EXPECTED: tuple[tuple[str, str, str, bool, bool], ...] = (
    ("virtualenv", ".venv/", ".venv", True, True),
    ("virtualenv", "venv/", "venv", True, True),
    ("bytecode", "__pycache__/", "pkg/__pycache__", True, True),
    ("bytecode", "*.py[cod]", "pkg/mod.pyc", False, True),
    ("build", "build/", "build", True, True),
    ("build", "dist/", "dist", True, True),
    ("build", "*.egg-info/", "pkg.egg-info", True, True),
    ("build", ".eggs/", ".eggs", True, False),
    ("tool-cache", ".pytest_cache/", ".pytest_cache", True, True),
    ("tool-cache", ".ruff_cache/", ".ruff_cache", True, False),
    ("tool-cache", ".mypy_cache/", ".mypy_cache", True, False),
    ("tool-cache", ".tox/", ".tox", True, False),
    ("tool-cache", ".nox/", ".nox", True, False),
    ("coverage", ".coverage", ".coverage", False, True),
    ("coverage", ".coverage.*", ".coverage.host.123", False, False),
    ("coverage", "htmlcov/", "htmlcov", True, False),
    ("coverage", "coverage.xml", "coverage.xml", False, False),
    ("ariadne", "/runs/", "runs", True, False),
    ("ariadne", ".index/", "runs/.index", True, False),
    ("secrets", ".env", ".env", False, True),
    ("secrets", ".env.*", ".env.local", False, True),
    ("secrets", "*.pem", "certs/server.pem", False, True),
    ("secrets", "*.key", "private.key", False, True),
    ("secrets", "id_rsa", "id_rsa", False, False),
    ("secrets", "id_ed25519", "id_ed25519", False, False),
    ("secrets", "*.p12", "cert.p12", False, False),
    ("secrets", "*.pfx", "cert.pfx", False, False),
)
# lines that keep templates in git when `.env.*` is suggested
COMPANIONS: dict[str, tuple[str, ...]] = {".env.*": ("!.env.example", "!.env.sample", "!.env.template")}
_WALK_SKIP = frozenset({".git", ".hg", ".svn"})


@dataclass
class Rule:
    pattern: str        # as written (after unescaping the leading ! / #)
    regex: re.Pattern[str]
    negate: bool
    dir_only: bool
    base: str           # directory of the .gitignore, "" = repo root
    source: str = ""
    line: int = 0


def _translate(pat: str) -> str:
    """Glob body (no leading/trailing slash handling) to a regex fragment."""
    out: list[str] = []
    i, n = 0, len(pat)
    while i < n:
        c = pat[i]
        if pat.startswith("**/", i) and (i == 0 or pat[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pat.startswith("/**", i) and i + 3 == n:
            out.append("/.*")
            i += 3
            continue
        if pat.startswith("**", i) and (i == 0 or pat[i - 1] == "/") and i + 2 == n:
            out.append(".*")
            i += 2
            continue
        if c == "*":
            while i + 1 < n and pat[i + 1] == "*":   # a "**" not between slashes acts like "*"
                i += 1
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "\\" and i + 1 < n:
            i += 1
            out.append(re.escape(pat[i]))
        elif c == "[":
            j = i + 1
            if j < n and pat[j] in "!^":
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append("\\[")
            else:
                body = pat[i + 1:j]
                if body[:1] in "!^":
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


def parse_line(raw: str, base: str = "", source: str = "", line_no: int = 0) -> Rule | None:
    """One gitignore line -> Rule (None for blanks and comments)."""
    line = raw.rstrip("\n").rstrip("\r")
    stripped = re.sub(r"(?<!\\)\s+$", "", line)             # trailing unescaped whitespace
    if stripped.endswith("\\ "):
        stripped = stripped[:-2] + " "
    if not stripped or stripped.startswith("#"):
        return None
    negate = stripped.startswith("!")
    if negate:
        stripped = stripped[1:]
    elif stripped.startswith(("\\!", "\\#")):
        stripped = stripped[1:]
    dir_only = stripped.endswith("/") and len(stripped) > 1
    body = stripped.rstrip("/") if dir_only else stripped
    if not body:
        return None
    anchored = "/" in body
    body = body.lstrip("/")
    regex = _translate(body)
    full = f"^{regex}$" if anchored else f"^(?:.*/)?{regex}$"
    return Rule(stripped if not negate else "!" + stripped, re.compile(full), negate, dir_only, base, source, line_no)


def parse_text(text: str, base: str = "", source: str = "") -> list[Rule]:
    return [r for i, ln in enumerate(text.splitlines(), 1) if (r := parse_line(ln, base, source, i))]


class IgnoreMatcher:
    """Ordered rules (shallow .gitignore first); last matching rule wins, ignored dirs are final."""

    def __init__(self, rules: list[Rule] | None = None) -> None:
        self.rules = list(rules or [])

    def _last(self, path: str, is_dir: bool) -> Rule | None:
        hit = None
        for r in self.rules:
            if r.dir_only and not is_dir:
                continue
            if r.base:
                if not path.startswith(r.base + "/"):
                    continue
                rel = path[len(r.base) + 1:]
            else:
                rel = path
            if r.regex.match(rel):
                hit = r
        return hit

    def explain(self, path: str, is_dir: bool = False) -> Rule | None:
        """The rule deciding ``path`` (a negation means 'not ignored'); parents are checked first."""
        parts = PurePosixPath(path).parts
        for k in range(1, len(parts)):
            r = self._last("/".join(parts[:k]), True)
            if r is not None and not r.negate:
                return r
        return self._last(path, is_dir)

    def ignored(self, path: str, is_dir: bool = False) -> bool:
        r = self.explain(path.strip("/"), is_dir)
        return r is not None and not r.negate


def load_matcher(repo: Path) -> tuple[IgnoreMatcher, list[str]]:
    rules: list[Rule] = []
    sources: list[str] = []
    exclude = repo / ".git" / "info" / "exclude"
    if exclude.is_file():
        rules += parse_text(exclude.read_text(encoding="utf-8", errors="replace"), "", ".git/info/exclude")
        sources.append(".git/info/exclude")
    found: list[Path] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in _WALK_SKIP and not os.path.isfile(os.path.join(root, d, "pyvenv.cfg")))
        if ".gitignore" in files:
            found.append(Path(root) / ".gitignore")
    found.sort(key=lambda p: (len(p.relative_to(repo).parts), str(p)))
    for gi in found:
        base = gi.parent.relative_to(repo).as_posix()
        base = "" if base == "." else base
        rel = gi.relative_to(repo).as_posix()
        rules += parse_text(gi.read_text(encoding="utf-8", errors="replace"), base, rel)
        sources.append(rel)
    return IgnoreMatcher(rules), sources


def _expected(extra: list[str]) -> list[dict[str, Any]]:
    rows = [{"category": c, "line": ln, "probe": p, "dir": d, "always": a} for c, ln, p, d, a in EXPECTED]
    for ln in extra:
        ln = str(ln).strip()
        if ln and not ln.startswith(("#", "!")):
            body = ln.rstrip("/").lstrip("/").replace("**/", "").replace("*", "x").replace("?", "x")
            rows.append({"category": "configured", "line": ln, "probe": body or ln, "dir": ln.endswith("/"),
                         "always": True})
    return rows


def _has_unignored(matcher: IgnoreMatcher, rel: str, abs_dir: str, cap: int = 5000) -> bool:
    """True when some file below ``rel`` is not ignored (git would show the directory); empty dirs: False."""
    seen = 0
    for root, _dirs, files in os.walk(abs_dir):
        sub = Path(root).relative_to(abs_dir).as_posix()
        prefix = rel if sub == "." else f"{rel}/{sub}"
        for f in files:
            seen += 1
            if seen > cap or not matcher.ignored(f"{prefix}/{f}", False):
                return True
    return False


def find_offenders(repo: Path, matcher: IgnoreMatcher, expected: list[dict[str, Any]],
                   limit: int) -> tuple[list[dict[str, Any]], set[str]]:
    """Present paths that should be ignored but are not; also the expected lines seen in the tree."""
    want = [(e, parse_line(e["line"])) for e in expected]
    offenders: list[dict[str, Any]] = []
    present: set[str] = set()

    def category(rel: str, is_dir: bool, abs_path: str) -> dict[str, Any] | None:
        if is_dir and os.path.isfile(os.path.join(abs_path, "pyvenv.cfg")):
            return {"category": "virtualenv", "line": (PurePosixPath(rel).name if "/" not in rel else "/" + rel) + "/"}
        hit = None
        for e, rule in want:
            if rule is not None and (is_dir or not rule.dir_only) and rule.regex.match(rel):
                hit = e
        if hit and hit["line"] == ".env.*" and PurePosixPath(rel).name in {c[1:] for c in COMPANIONS[".env.*"]}:
            return None
        return hit

    for root, dirs, files in os.walk(repo):
        rel_root = Path(root).relative_to(repo).as_posix()
        rel_root = "" if rel_root == "." else rel_root
        keep = []
        for d in sorted(dirs):
            if d in _WALK_SKIP:
                continue
            rel = f"{rel_root}/{d}" if rel_root else d
            hit = category(rel, True, os.path.join(root, d))
            if hit:
                present.add(hit["line"])
                if (not matcher.ignored(rel, True) and len(offenders) < limit
                        and _has_unignored(matcher, rel, os.path.join(root, d))):
                    offenders.append({"path": rel + "/", "category": hit["category"], "suggest": hit["line"]})
                continue                      # never descend into a should-be-ignored dir
            if matcher.ignored(rel, True):
                continue                      # already ignored subtree: nothing in it can be an offender
            keep.append(d)
        dirs[:] = keep
        for f in sorted(files):
            rel = f"{rel_root}/{f}" if rel_root else f
            hit = category(rel, False, os.path.join(root, f))
            if hit:
                present.add(hit["line"])
                if not matcher.ignored(rel, False) and len(offenders) < limit:
                    offenders.append({"path": rel, "category": hit["category"], "suggest": hit["line"]})
    return offenders, present


def check(repo: Path, *, extra: list[str] | None = None, limit: int = 200) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    matcher, sources = load_matcher(repo)
    expected = _expected(list(extra or []))
    offenders, present = find_offenders(repo, matcher, expected, limit)
    coverage = []
    for e in expected:
        rule = matcher.explain(e["probe"], e["dir"])
        covered = rule is not None and not rule.negate
        coverage.append({**e, "covered": covered,
                         "by": f"{rule.source}:{rule.line} {rule.pattern}" if rule is not None else None,
                         "present": e["line"] in present})
    missing = [c["line"] for c in coverage if not c["covered"] and (c["always"] or c["present"])]
    for o in offenders:                                   # e.g. a venv with an unusual name
        if o["suggest"] not in missing:
            missing.append(o["suggest"])
    suggest: list[str] = []
    for ln in missing:
        suggest.append(ln)
        suggest += [c for c in COMPANIONS.get(ln, ()) if c not in suggest]
    return {"repo": redact(str(repo)), "gitignore_files": sources, "rules": len(matcher.rules),
            "coverage": coverage, "offenders": [{**o, "path": redact(o["path"])} for o in offenders],
            "offenders_truncated": len(offenders) >= limit, "suggest": suggest,
            "summary": {"expected": len(coverage), "covered": sum(c["covered"] for c in coverage),
                        "missing_lines": len(missing), "offenders": len(offenders)}}


def write_lines(repo: Path, lines: list[str]) -> Path:
    gi = repo / ".gitignore"
    if gi.is_symlink() or (gi.exists() and not gi.is_file()):
        raise ValueError(f"refusing to write {gi}: not a regular file (symlink?)")
    existing = gi.read_text(encoding="utf-8", errors="replace") if gi.is_file() else ""
    have = {ln.strip() for ln in existing.splitlines()}
    new = [ln for ln in lines if ln.strip() not in have]
    if not new:
        return gi
    prefix = "" if not existing or existing.endswith("\n") else "\n"
    block = prefix + ("\n" if existing.strip() else "") + MARKER + "\n" + "\n".join(new) + "\n"
    fd = os.open(gi, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o644)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(block)
    return gi


def render_md(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    out = ["## .gitignore check", "", f"Ignore files: {', '.join(rep['gitignore_files']) or '_none_'} "
           f"({rep['rules']} rules). Covered {s['covered']}/{s['expected']} expected entries; "
           f"{s['missing_lines']} lines missing; {s['offenders']} unignored paths present.", "",
           "| Covered | Category | Entry | Present | Matched by |", "|---|---|---|---|---|"]
    for c in rep["coverage"]:
        out.append(f"| {'yes' if c['covered'] else '**no**'} | {c['category']} | `{c['line']}` | "
                   f"{'yes' if c['present'] else ''} | {('`' + c['by'] + '`') if c['by'] else ''} |")
    if rep["offenders"]:
        out += ["", "### Present but not ignored", ""] + [f"- `{o['path']}` ({o['category']})" for o in rep["offenders"]]
    if rep.get("written"):
        out += ["", f"Appended {len(rep['written']['lines'])} lines to `{rep['written']['path']}`."]
    if rep["suggest"]:
        out += ["", "### Suggested lines", "", "```gitignore", *rep["suggest"], "```"]
    return "\n".join(out) + "\n"


def cmd_gitignore_check(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "gitignore-check", DEFAULTS)
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repository not found: {args.repo}")
    extra = conf.get("extra") or []
    if not isinstance(extra, list):
        raise ValueError("features.gitignore-check.extra must be a list of gitignore lines")
    rep = check(repo, extra=[*extra, *(args.expect or [])], limit=int(conf["max_offenders"]))
    if args.write:
        if rep["suggest"]:
            path = write_lines(repo, rep["suggest"])
            rep["written"] = {"path": str(path), "lines": rep["suggest"]}
        else:
            rep["written"] = None
    print(render_md(rep) if args.format == "md" else json.dumps(rep, indent=2) + "\n", end="")
    if args.write:
        return 0
    return 1 if (rep["suggest"] or rep["offenders"]) and not args.no_fail else 0


def register(sub: Any) -> None:
    p = sub.add_parser("gitignore-check", help="check .gitignore coverage and find unignored caches/venvs/secrets",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True, help="working tree to check (read-only unless --write)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--expect", action="append", metavar="LINE", help="extra gitignore line to require (repeatable)")
    p.add_argument("--write", action="store_true", help="append the suggested lines to <repo>/.gitignore")
    p.add_argument("--no-fail", action="store_true", help="exit 0 even when lines are missing")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_gitignore_check)
