"""Hash-pinning audit of pip requirements files (``ariadne hash-audit``).

Usage::

    python -m ariadne hash-audit --repo path/to/repo                       # JSON report on stdout
    python -m ariadne hash-audit --repo R --format md --fail-on high
    python -m ariadne hash-audit --repo R requirements/prod.txt --format text
    python -m ariadne hash-audit --repo R --format sarif --out hashes.sarif

Requirements files are found like the ``deps`` scanner finds them (``requirements*.txt``/``.in``,
``constraints*.txt``, ``requirements/*.txt`` ...) or named as paths. Line continuations, comments,
``-r``/``--requirement`` and ``-c``/``--constraint`` includes are parsed the way pip reads them;
includes are followed only when they resolve to a file *inside* the repo (no URLs, no absolute or
``..`` escapes, cycles detected). Nothing is installed, downloaded or executed.

A file whose include tree holds ``--require-hashes`` or any ``--hash`` makes pip run in
*hash-checking mode*: then every requirement must be ``==``-pinned and hashed, and editables, VCS
and local paths are refused, so those findings become ``high``. Rules (default severity):

* ``missing-hash``        pinned requirement without ``--hash`` (high in hash mode)            low
* ``unpinned``            no version constraint at all (high in hash mode)                    medium
* ``ranged``              a range / wildcard instead of ``==`` (high in hash mode)            low
* ``editable``            ``-e`` requirement (high in hash mode)                               medium
* ``vcs-unpinned``        ``git+``/``hg+``... requirement not pinned to a full commit id       medium
* ``vcs-requirement``     VCS requirement pinned to a commit (cannot be hashed)                low
* ``direct-url``          archive URL requirement without a hash                              medium
* ``insecure-url``        requirement, index or find-links over plain ``http://``              high
* ``local-path``          local directory / file requirement (high in hash mode)              info
* ``extra-index-url``     ``--extra-index-url``: dependency-confusion risk                    medium
* ``trusted-host``        ``--trusted-host`` disables TLS verification for a host             medium
* ``weak-hash``           ``--hash`` with an algorithm pip does not accept (md5, sha1...)     medium
* ``malformed-hash``      ``--hash`` whose digest has the wrong length / characters           medium
* ``include-outside-repo`` ``-r``/``-c`` target outside the repo (not followed)               high
* ``include-remote``      ``-r``/``-c`` of a URL (not followed)                               medium
* ``include-missing``     ``-r``/``-c`` target that does not exist                            low

pip-tools ``.in`` files are inputs, so ``unpinned``/``ranged``/``missing-hash`` are ``info`` there;
entries of constraint-only files never need hashes. The report also lists, per root file
(one no other scanned file includes), its ``--require-hashes`` *readiness*: requirements,
how many are hashed, blockers and the files followed. ``# hash-audit: ignore`` (optionally
``[rule,...]``) or ``# nosec`` at the end of a line silences it. Exit 1 when a finding at or above
``--fail-on`` (default medium) remains, 0 otherwise, 2 on bad input.
Config (``features.hash-audit``): min_severity, fail_on, disabled_rules, include, exclude,
exclude_dirs, max_findings, max_files.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._hash_audit_common import Finding, make
from ariadne.features.complexity import split_lines

FEATURE = {
    "name": "hash-audit",
    "summary": "audit pip requirements files: --hash coverage, unpinned/ranged pins, editable/VCS/URL requirements, "
               "insecure indexes, -r/-c includes followed safely, --require-hashes readiness per root file",
    "commands": ["hash-audit"],
}

DEFAULTS: dict[str, Any] = {"max_files": 500}

RULES: dict[str, tuple[str, str, str]] = {
    "missing-hash": ("low", "CWE-494", "pinned requirement without --hash"),
    "unpinned": ("medium", "CWE-1104", "requirement without a version constraint"),
    "ranged": ("low", "CWE-1104", "requirement pinned to a range instead of =="),
    "editable": ("medium", "CWE-494", "editable (-e) requirement"),
    "vcs-unpinned": ("medium", "CWE-494", "VCS requirement not pinned to a commit"),
    "vcs-requirement": ("low", "CWE-494", "VCS requirement (cannot be hash-checked)"),
    "direct-url": ("medium", "CWE-494", "direct URL requirement without a hash"),
    "insecure-url": ("high", "CWE-319", "package source over plain http"),
    "local-path": ("info", "", "local path requirement"),
    "extra-index-url": ("medium", "CWE-427", "--extra-index-url (dependency confusion)"),
    "trusted-host": ("medium", "CWE-295", "--trusted-host disables TLS verification"),
    "weak-hash": ("medium", "CWE-328", "--hash with an algorithm pip rejects"),
    "malformed-hash": ("medium", "CWE-20", "--hash digest is malformed"),
    "include-outside-repo": ("high", "CWE-22", "-r/-c include outside the repo"),
    "include-remote": ("medium", "CWE-494", "-r/-c include of a URL"),
    "include-missing": ("low", "", "-r/-c include that does not exist"),
}

HASH_LENGTHS = {"sha256": 64, "sha384": 96, "sha512": 128}
_COMMENT_RE = re.compile(r"(^|\s)#.*$")
_VCS_RE = re.compile(r"^(?:git|hg|svn|bzr)\+[a-z]+://|^git://", re.I)
_URL_RE = re.compile(r"^(?:https?|ftp)://", re.I)
_NAME_RE = re.compile(r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(\[[^\]]*\])?\s*(.*)$", re.S)
_CLAUSE_RE = re.compile(r"^\s*(===|~=|==|!=|<=|>=|<|>)\s*([^\s,;]+)\s*$")
_NAMED_URL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\s*(?:\[[^\]]*\])?\s*@")
_SHA_RE = re.compile(r"@([0-9a-f]{40}|[0-9a-f]{64})(?:#|$)")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")
_INCLUDE_OPTS = {"-r": "requirement", "--requirement": "requirement", "-c": "constraint", "--constraint": "constraint"}
_VALUE_OPTS = {"-i": "index-url", "--index-url": "index-url", "--extra-index-url": "extra-index-url",
               "-f": "find-links", "--find-links": "find-links", "--trusted-host": "trusted-host",
               "-e": "editable", "--editable": "editable"}


@dataclass
class Req:
    line: int
    text: str
    kind: str                  # named | vcs | url | path
    name: str = ""
    spec: str = ""
    pinned: bool = False
    hashes: list[str] = field(default_factory=list)
    editable: bool = False
    url: str = ""
    raw: str = ""

    @property
    def hashed(self) -> bool:
        return bool(self.hashes) or bool(re.search(r"#(?:.*&)?(?:sha256|sha384|sha512)=", self.url))


@dataclass
class ReqFile:
    rel: str
    reqs: list[Req] = field(default_factory=list)
    includes: list[tuple[int, str, str]] = field(default_factory=list)   # (line, kind, target as written)
    resolved: list[tuple[str, str]] = field(default_factory=list)        # (kind, repo-relative target)
    require_hashes: bool = False
    findings: list[Finding] = field(default_factory=list)
    raw_lines: list[str] = field(default_factory=list)


def _finding(path: str, line: int, rule: str, message: str, code: str = "", **kw: Any) -> Finding:
    """``make`` with the message redacted too: it quotes URLs, which may carry credentials."""
    from ariadne.guard.policy import redact

    return make(RULES, path, line, rule, redact(message), code, **kw)


def logical_lines(text: str) -> list[tuple[int, str]]:
    """(first physical line, joined text without comments) for each logical line, like pip's reader."""
    out: list[tuple[int, str]] = []
    buf: list[str] = []
    start = 0
    for no, raw in enumerate(split_lines(text), 1):
        line = _COMMENT_RE.sub("", raw).rstrip()
        if not buf:
            start = no
        if line.endswith("\\"):
            buf.append(line[:-1])
            continue
        buf.append(line)
        joined = " ".join(p.strip() for p in buf).strip()
        buf = []
        if joined:
            out.append((start, joined))
    if buf:
        joined = " ".join(p.strip() for p in buf).strip()
        if joined:
            out.append((start, joined))
    return out


def _split_options(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Requirement part and its trailing ``--opt[=value]`` options."""
    m = re.search(r"(?:^|\s)--?[A-Za-z]", text)
    head = text[:m.start()].strip() if m else text.strip()
    opts: list[tuple[str, str]] = []
    if m:
        tokens = text[m.start():].split()
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok.startswith("-"):
                key, eq, val = tok.partition("=")
                if not eq and i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                    val = tokens[i + 1]
                    i += 1
                opts.append((key, val))
            i += 1
    return head, opts


def _option_line(text: str) -> tuple[str, str] | None:
    """(option, value) for a line that starts with an option."""
    if not text.startswith("-"):
        return None
    for opt in sorted(list(_INCLUDE_OPTS) + list(_VALUE_OPTS), key=len, reverse=True):
        if text == opt:
            return opt, ""
        if text.startswith(opt + "=") or text.startswith(opt + " ") or text.startswith(opt + "\t"):
            return opt, text[len(opt):].lstrip(" =\t").strip()
        if len(opt) == 2 and text.startswith(opt) and not text.startswith("--"):
            return opt, text[2:].strip()
    key, _, val = text.partition(" ")
    key, eq, v2 = key.partition("=")
    return key, (v2 if eq else val).strip()


def classify(text: str, line: int, *, editable: bool = False) -> Req:
    head, opts = _split_options(text)
    hashes = [v for k, v in opts if k == "--hash" and v]
    req = Req(line, head, "named", hashes=hashes, editable=editable, raw=text)
    target = head.split(";", 1)[0].strip()
    if _VCS_RE.match(target) or _URL_RE.match(target) or target.startswith("file:"):
        req.url = target
    elif not _NAMED_URL_RE.match(target) and (target.startswith((".", "/", "~")) or "/" in target
                                              or "\\" in target or target.endswith((".whl", ".tar.gz", ".zip"))):
        req.kind = "path"
        req.url = target
        return req
    else:
        m = _NAME_RE.match(target)
        if not m:
            req.kind = "path"
            req.url = target
            return req
        req.name = m.group(1)
        rest = m.group(3).strip()
        if rest.startswith("@"):
            req.url = rest[1:].strip()
        else:
            req.spec = rest.strip("() ")
            clauses = [c for c in req.spec.split(",") if c.strip()]
            parsed = [_CLAUSE_RE.match(c) for c in clauses]
            req.pinned = (len(parsed) == 1 and parsed[0] is not None and parsed[0].group(1) in ("==", "===")
                          and "*" not in parsed[0].group(2))
            return req
    url = req.url
    if _VCS_RE.match(url):
        req.kind = "vcs"
        req.pinned = bool(_SHA_RE.search(url))
    elif url.startswith("file:"):
        req.kind = "path"
    else:
        req.kind = "url"
        req.pinned = True
    if not req.name:
        egg = re.search(r"[#&]egg=([A-Za-z0-9._-]+)", url)
        req.name = egg.group(1) if egg else ""
    return req


def _insecure(url: str) -> bool:
    m = re.match(r"^(?:[a-z]+\+)?http://([^/:@]+@)?([^/:]+)", url.strip(), re.I)
    return bool(m) and m.group(2).lower() not in _LOCAL_HOSTS


def parse_file(rel: str, text: str) -> ReqFile:
    rf = ReqFile(rel, raw_lines=split_lines(text))
    add = lambda line, rule, msg, code, **kw: rf.findings.append(_finding(rel, line, rule, msg, code, **kw))
    for line, ltext in logical_lines(text):
        opt = _option_line(ltext)
        if opt is None:
            req = classify(ltext, line)
            rf.reqs.append(req)
            for h in req.hashes:
                _check_hash(h, line, ltext, add)
            continue
        key, value = opt
        if key in _INCLUDE_OPTS:
            rf.includes.append((line, _INCLUDE_OPTS[key], value))
        elif key == "--require-hashes":
            rf.require_hashes = True
        elif key in ("-e", "--editable"):
            req = classify(value, line, editable=True)
            rf.reqs.append(req)
        elif key in ("-i", "--index-url", "--extra-index-url", "-f", "--find-links"):
            if _insecure(value):
                add(line, "insecure-url", f"{key} uses plain http: packages can be swapped in transit", ltext)
            if key == "--extra-index-url":
                add(line, "extra-index-url", "--extra-index-url lets the public index win a name clash with a "
                    "private package (dependency confusion); prefer a single index that proxies both", ltext)
        elif key == "--trusted-host":
            add(line, "trusted-host", f"--trusted-host {value} skips TLS verification for that host", ltext)
    return rf


def _check_hash(h: str, line: int, ltext: str, add: Any) -> None:
    algo, sep, digest = h.partition(":")
    algo = algo.lower()
    if not sep:
        add(line, "malformed-hash", f"--hash {h!r} is not of the form algo:digest", ltext)
    elif algo not in HASH_LENGTHS:
        add(line, "weak-hash", f"--hash algorithm {algo!r} is not accepted by pip (use sha256)", ltext)
    elif not re.fullmatch(rf"[0-9a-fA-F]{{{HASH_LENGTHS[algo]}}}", digest):
        add(line, "malformed-hash", f"{algo} digest must be {HASH_LENGTHS[algo]} hex characters", ltext)


def _resolve_include(base: Path, rf: ReqFile, line: int, kind: str, target: str) -> tuple[str | None, Finding | None]:
    code = f"-{kind[0]} {target}"
    if not target:
        return None, _finding(rf.rel, line, "include-missing", f"empty -{kind[0]} include", code)
    if re.match(r"^[a-z][a-z0-9+.-]*://", target, re.I):
        return None, _finding(rf.rel, line, "include-remote",
                          f"{kind} file fetched from a URL is not reviewed in the repo (not followed)", code)
    if "$" in target:
        return None, _finding(rf.rel, line, "include-missing",
                          "include path uses an environment variable; not followed", code, severity="info")
    root = base.resolve()  # base may hold a symlink (/tmp -> /private/tmp); the target is resolved
    here = (base / rf.rel).parent
    path = Path(target).expanduser()
    full = (path if path.is_absolute() else here / path).resolve()
    if not full.is_relative_to(root):
        return None, _finding(rf.rel, line, "include-outside-repo",
                          f"{kind} file {target!r} resolves outside the repo; not followed", code)
    if not full.is_file():
        return None, _finding(rf.rel, line, "include-missing", f"{kind} file {target!r} does not exist", code)
    return full.relative_to(root).as_posix(), None


def load_tree(base: Path, start: list[str], max_files: int) -> tuple[dict[str, ReqFile], list[dict[str, str]]]:
    """Parse ``start`` files and every in-repo file they include (breadth first, each once)."""
    from ariadne.features._hash_audit_common import read_text

    files: dict[str, ReqFile] = {}
    errors: list[dict[str, str]] = []
    queue = list(start)
    while queue:
        rel = queue.pop(0)
        if rel in files or any(e["path"] == rel for e in errors):
            continue
        if len(files) >= max_files:
            errors.append({"path": rel, "error": f"max_files ({max_files}) reached; not scanned"})
            continue
        try:
            rf = parse_file(rel, read_text(base / rel))
        except (OSError, ValueError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        files[rel] = rf
        for line, kind, target in rf.includes:
            resolved, finding = _resolve_include(base, rf, line, kind, target)
            if finding:
                rf.findings.append(finding)
            if resolved:
                rf.resolved.append((kind, resolved))
                queue.append(resolved)
    return files, errors


def closure(files: dict[str, ReqFile], root: str) -> tuple[list[str], set[str]]:
    """Files reachable from ``root`` (in order) and which of them are reached only as constraints."""
    order: list[str] = []
    as_req: set[str] = set()
    stack: list[tuple[str, bool]] = [(root, True)]
    seen: set[tuple[str, bool]] = set()
    while stack:
        rel, is_req = stack.pop(0)
        if (rel, is_req) in seen or rel not in files:
            continue
        seen.add((rel, is_req))
        if rel not in order:
            order.append(rel)
        if is_req:
            as_req.add(rel)
        for kind, target in files[rel].resolved:
            stack.append((target, is_req and kind == "requirement"))
    return order, set(order) - as_req


def _req_findings(rf: ReqFile, hash_mode: bool, constraint_only: bool) -> list[Finding]:
    out: list[Finding] = []
    is_input = rf.rel.endswith(".in")
    for r in rf.reqs:
        code = ("-e " if r.editable else "") + r.raw
        label = r.name or r.url or r.text

        def add(rule: str, msg: str, sev: str | None = None) -> None:
            out.append(_finding(rf.rel, r.line, rule, msg, code, severity=sev, package=r.name or None))

        if r.editable:
            add("editable", f"editable install of {label!r} " + ("is refused in hash-checking mode" if hash_mode
                else "installs mutable source, not a hashed release"), "high" if hash_mode else None)
            continue
        if r.url and _insecure(r.url):
            add("insecure-url", f"{label!r} is downloaded over plain http")
        if r.kind == "vcs":
            if hash_mode:
                add("vcs-requirement", f"VCS requirement {label!r} cannot be hash-checked; pip refuses it with "
                    "--require-hashes", "high")
            elif r.pinned:
                add("vcs-requirement", f"VCS requirement {label!r} is pinned to a commit but cannot be hashed")
            else:
                add("vcs-unpinned", f"VCS requirement {label!r} follows a branch/tag that can move; pin @<commit-sha>")
            continue
        if r.kind == "path":
            add("local-path", f"local path requirement {label!r}" + (" cannot be hash-checked" if hash_mode else ""),
                "high" if hash_mode else None)
            continue
        if r.kind == "url":
            if not r.hashed:
                add("direct-url", f"direct URL {label!r} has no hash (add --hash or #sha256=)",
                    "high" if hash_mode else None)
            continue
        if constraint_only:
            if not r.spec:
                add("unpinned", f"constraint {r.name!r} has no version", "low")
            continue
        soft = "info" if is_input else None
        if not r.spec:
            add("unpinned", f"{r.name!r} has no version constraint; any release (or a hijacked one) installs",
                "high" if hash_mode else soft)
        elif not r.pinned:
            add("ranged", f"{r.name!r} uses {r.spec!r}; " + ("hash-checking mode requires an exact == pin"
                if hash_mode else "the installed version changes over time"), "high" if hash_mode else soft)
        elif not r.hashed:
            add("missing-hash", f"{r.name}{r.spec} has no --hash" + ("; pip will refuse it in hash-checking mode"
                if hash_mode else ""), "high" if hash_mode else soft)
    return out


def _blockers(rf: ReqFile) -> int:
    n = 0
    for r in rf.reqs:
        if r.editable or r.kind in ("vcs", "path") or not r.hashed or (r.kind == "named" and not r.pinned):
            n += 1
    return n


def scan(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._deps_update_scan import manifest_kind
    from ariadne.features._hash_audit_common import build_report, ignored
    from ariadne.features._unsafe_calls_common import iter_files, skip_dirs

    explicit = [r for r in roots if r.is_file()]
    start: list[str] = []
    for path, rel in iter_files(base, roots, suffixes=None, include=opts["include"], exclude=opts["exclude"],
                                skip_dirs=skip_dirs(opts)):
        if manifest_kind(rel) == "requirements" or path in explicit:
            start.append(rel)
    files, errors = load_tree(base, start, int(opts["max_files"]))
    included = {t for rf in files.values() for _, t in rf.resolved}
    root_files = [r for r in start if r in files and r not in included] or [r for r in start if r in files]

    mode: dict[str, bool] = {}
    constraint_only: dict[str, bool] = {}
    readiness: list[dict[str, Any]] = []
    for root in root_files:
        order, cons = closure(files, root)
        hash_mode = any(files[f].require_hashes or any(r.hashes for r in files[f].reqs) for f in order)
        for f in order:
            mode[f] = mode.get(f, False) or hash_mode
            constraint_only[f] = constraint_only.get(f, True) and f in cons
        req_files = [f for f in order if f not in cons]
        reqs = [r for f in req_files for r in files[f].reqs]
        blockers = sum(_blockers(files[f]) for f in req_files)
        readiness.append({"file": root, "hash_mode": hash_mode, "requirements": len(reqs),
                          "hashed": sum(r.hashed for r in reqs),
                          "pinned": sum(r.pinned for r in reqs if r.kind == "named"),
                          "blockers": blockers, "ready": bool(reqs) and blockers == 0,
                          "followed": order[1:]})

    findings: list[Finding] = []
    suppressed = 0
    for rel, rf in files.items():
        found = rf.findings + _req_findings(rf, mode.get(rel, False), constraint_only.get(rel, False))
        for f in found:
            text = rf.raw_lines[f.line - 1] if 0 < f.line <= len(rf.raw_lines) else ""
            if ignored(text, "hash-audit", f.rule):
                suppressed += 1
            else:
                findings.append(f)
    files_info = [{"path": rel, "requirements": len(rf.reqs), "hashed": sum(r.hashed for r in rf.reqs),
                   "require_hashes": rf.require_hashes, "hash_mode": mode.get(rel, False),
                   "constraint_only": constraint_only.get(rel, False), "includes": [t for _, t in rf.resolved]}
                  for rel, rf in sorted(files.items())]
    return build_report("hash-audit", base, findings, opts, files_scanned=len(files), errors=errors,
                        suppressed=suppressed, files=files_info, readiness=readiness)


def cmd_hash_audit(args: argparse.Namespace) -> int:
    from ariadne.features._hash_audit_common import emit, resolve_options, resolve_roots
    from ariadne.features._unsafe_calls_common import md_cell

    opts = resolve_options(args, "hash-audit", DEFAULTS, RULES)
    base, roots = resolve_roots(args)
    report = scan(base, roots, opts)
    ready = [f"- `{md_cell(r['file'])}`: {'ready' if r['ready'] else 'not ready'} for --require-hashes "
             f"({r['hashed']}/{r['requirements']} hashed, {r['blockers']} blocker(s)"
             f"{', hash-checking mode' if r['hash_mode'] else ''})" for r in report["readiness"]]
    md = (["## Readiness", ""] + ready + [""]) if ready else []
    text = [line[2:].replace("`", "") for line in ready]
    return emit(args, report, title="Requirements hash audit", tool="hash-audit", rules=RULES,
                md_sections=md, text_lines=text)


def register(sub: Any) -> None:
    from ariadne.features._hash_audit_common import add_args

    p = sub.add_parser("hash-audit", help="audit requirements files: --hash coverage, unpinned/ranged pins, "
                                          "editable/VCS/URL requirements, --require-hashes readiness",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p, RULES)
    p.set_defaults(func=cmd_hash_audit)
