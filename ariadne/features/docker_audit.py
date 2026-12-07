"""Dockerfile / Containerfile lint for supply-chain and hardening issues (``ariadne docker-audit``).

Usage::

    python -m ariadne docker-audit --repo path/to/repo                     # JSON report on stdout
    python -m ariadne docker-audit --repo R --format text --fail-on high
    python -m ariadne docker-audit --repo R docker/Dockerfile.prod --format md
    python -m ariadne docker-audit --repo R --disable-rule missing-healthcheck --format sarif --out d.sarif

Files: ``Dockerfile``, ``Containerfile``, ``Dockerfile.<x>``, ``<x>.Dockerfile`` / ``.dockerfile`` /
``.containerfile``. The parser honours the ``# escape=`` directive, line continuations (comment
lines inside a continuation are dropped, as Docker does), heredocs (``RUN <<EOF``) and multi-stage
builds (``FROM ... AS name``; stage references are not images). Rules (default severity):

* ``from-latest``        ``FROM image:latest``                                            medium
* ``from-untagged``      ``FROM image`` with neither tag nor digest (means ``latest``)      medium
* ``from-no-digest``     tagged but not pinned by ``@sha256:`` digest                        info
* ``from-variable``      image chosen by a build arg (``FROM $BASE``): review its default    info
* ``root-user``          the final stage sets no ``USER`` (or ends as root)                 medium
* ``add-url``            ``ADD https://...`` (no checksum; ``--checksum=`` makes it low)     medium
* ``add-local``          ``ADD`` of a local non-archive file: use ``COPY``                   low
* ``curl-pipe-shell``    ``curl ... | sh`` / ``wget -O- ... | bash`` / ``sh -c "$(curl ...)"`` high
* ``apt-no-recommends``  ``apt-get install`` without ``--no-install-recommends``             low
* ``apt-no-cleanup``     ``apt-get install`` without removing ``/var/lib/apt/lists``         low
* ``apk-no-cache``       ``apk add`` without ``--no-cache``                                  low
* ``secret-in-env``      ``ENV`` of a secret-named variable with a literal value            high
* ``secret-in-arg``      ``ARG`` of a secret-named variable (kept in image history)         medium
* ``hardcoded-secret``   a token/key detected in any instruction                            high
* ``copy-all-no-dockerignore`` ``COPY . ...`` with no ``.dockerignore`` in the build context  medium
* ``chmod-777``          world-writable permissions set in the image                        low
* ``missing-healthcheck`` the final stage has no ``HEALTHCHECK``                             low

Secret values never appear in the output (masked, then ``guard.policy.redact``). A comment line
``# docker-audit: ignore`` (optionally ``[rule,...]``) right above an instruction silences it.
Exit 1 when a finding at or above ``--fail-on`` (default medium) remains, 0 otherwise, 2 on bad input.
Config (``features.docker-audit``): min_severity, fail_on, disabled_rules, include, exclude,
exclude_dirs, max_findings.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._hash_audit_common import Finding, make

FEATURE = {
    "name": "docker-audit",
    "summary": "lint Dockerfiles/Containerfiles: FROM :latest/untagged, root user, ADD URL, curl|sh, apt hygiene, "
               "secrets in ENV/ARG, COPY . without .dockerignore, missing HEALTHCHECK (continuations parsed)",
    "commands": ["docker-audit"],
}

DEFAULTS: dict[str, Any] = {}

RULES: dict[str, tuple[str, str, str]] = {
    "from-latest": ("medium", "CWE-1357", "base image uses the mutable :latest tag"),
    "from-untagged": ("medium", "CWE-1357", "base image without tag or digest"),
    "from-no-digest": ("info", "CWE-1357", "base image not pinned by digest"),
    "from-variable": ("info", "", "base image chosen by a build argument"),
    "root-user": ("medium", "CWE-250", "container runs as root"),
    "add-url": ("medium", "CWE-494", "ADD downloads a remote file"),
    "add-local": ("low", "", "ADD used where COPY suffices"),
    "curl-pipe-shell": ("high", "CWE-494", "remote script piped into a shell"),
    "apt-no-recommends": ("low", "", "apt-get install without --no-install-recommends"),
    "apt-no-cleanup": ("low", "", "apt lists not removed in the same layer"),
    "apk-no-cache": ("low", "", "apk add without --no-cache"),
    "secret-in-env": ("high", "CWE-798", "secret baked into ENV"),
    "secret-in-arg": ("medium", "CWE-214", "secret passed as build ARG"),
    "hardcoded-secret": ("high", "CWE-798", "hard-coded secret in an instruction"),
    "copy-all-no-dockerignore": ("medium", "CWE-538", "whole build context copied without .dockerignore"),
    "chmod-777": ("low", "CWE-732", "world-writable permissions"),
    "missing-healthcheck": ("low", "", "final stage has no HEALTHCHECK"),
}

_SECRET_NAME = re.compile(r"(?i)(passw(or)?d|passwd|pwd|secret|token|api[_-]?key|private[_-]?key|credential|"
                          r"access[_-]?key|auth[_-]?key|client[_-]?secret|\bpat\b)")
_NOT_SECRET_NAME = re.compile(r"(?i)(_file|_path|_dir|_url|_user(name)?|_id$|_length|_header|_name$)")
_ARCHIVE = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".tar.zst")
_PIPE_SHELL = re.compile(r"\b(?:curl|wget)\b[^|;&\n]*\|\s*(?:sudo\s+(?:-\S+\s+)*)?(?:env\s+)?"
                         r"(?:/\S*/)?(?:ba|z|da|k|a)?sh\b|\b(?:curl|wget)\b[^|;&\n]*\|\s*(?:sudo\s+)?"
                         r"(?:/\S*/)?(?:python[0-9.]*|perl|ruby|node)\b"
                         r"|(?:ba|z)?sh\s+(?:-c\s+)?[\"']?\$\(\s*(?:curl|wget)\b|(?:ba|z)?sh\s+<\(\s*(?:curl|wget)\b")
_HEREDOC = re.compile(r"(?<!<)<<(?!<)-?\s*([\"']?)([A-Za-z_][A-Za-z0-9_]*)\1")
_INSTR = re.compile(r"^\s*([A-Za-z]+)(?:\s+(.*))?$", re.S)


@dataclass
class Instruction:
    line: int
    keyword: str
    args: str
    comments: list[str] = field(default_factory=list)


@dataclass
class Stage:
    index: int
    image: str
    name: str = ""
    line: int = 0
    instructions: list[Instruction] = field(default_factory=list)


def is_dockerfile(name: str) -> bool:
    low = name.lower()
    if low.endswith(".dockerignore"):
        return False
    return (low in ("dockerfile", "containerfile") or low.startswith(("dockerfile.", "containerfile."))
            or low.endswith((".dockerfile", ".containerfile")))


def parse(text: str) -> list[Instruction]:
    """Instructions with their first line number; continuations, comments and heredocs resolved."""
    from ariadne.features.complexity import split_lines

    lines = split_lines(text)
    escape = "\\"
    for raw in lines:  # parser directives: only at the very top, as comments
        m = re.match(r"^\s*#\s*([a-zA-Z]+)\s*=\s*(\S+)\s*$", raw)
        if not m:
            break
        if m.group(1).lower() == "escape" and m.group(2) in ("\\", "`"):
            escape = m.group(2)
    out: list[Instruction] = []
    pending: list[str] = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            pending = pending + [stripped] if stripped else []
            i += 1
            continue
        start = i + 1
        parts: list[str] = []
        line = raw
        while True:
            body = line.rstrip()
            if body.endswith(escape):
                parts.append(body[:-1])
                i += 1
                while i < len(lines) and (not lines[i].strip() or lines[i].strip().startswith("#")):
                    i += 1  # comment / blank lines inside a continuation are ignored
                if i >= len(lines):
                    break
                line = lines[i]
                continue
            parts.append(body)
            i += 1
            break
        joined = " ".join(p.strip() for p in parts)
        for m in _HEREDOC.finditer(joined):
            delim = m.group(2)
            body_lines: list[str] = []
            while i < len(lines) and lines[i].strip() != delim:
                body_lines.append(lines[i])
                i += 1
            i += 1
            joined += "\n" + "\n".join(body_lines)
        m = _INSTR.match(joined)
        if m:
            out.append(Instruction(start, m.group(1).upper(), (m.group(2) or "").strip(), pending))
        pending = []
    return out


def split_stages(instrs: list[Instruction]) -> tuple[list[Stage], list[Instruction]]:
    stages: list[Stage] = []
    globals_: list[Instruction] = []
    for ins in instrs:
        if ins.keyword == "FROM":
            words = [w for w in ins.args.split() if not w.startswith("--")]
            image = words[0] if words else ""
            name = words[2].lower() if len(words) >= 3 and words[1].lower() == "as" else ""
            stages.append(Stage(len(stages), image, name, ins.line))
        if stages:
            stages[-1].instructions.append(ins)
        else:
            globals_.append(ins)
    return stages, globals_


def image_ref(image: str) -> tuple[str, str, str]:
    """(name, tag, digest) of an image reference."""
    digest = ""
    if "@" in image:
        image, digest = image.split("@", 1)
    last = image.rsplit("/", 1)[-1]
    tag = ""
    if ":" in last:
        tag = last.split(":", 1)[1]
        image = image[: len(image) - len(tag) - 1]
    return image, tag, digest


def _flags(args: str) -> tuple[dict[str, str], list[str]]:
    flags: dict[str, str] = {}
    words = args.split()
    rest: list[str] = []
    for k, w in enumerate(words):
        if w.startswith("--") and not rest:
            key, _, val = w[2:].partition("=")
            flags[key] = val
        else:
            rest = words[k:]
            break
    return flags, rest


def _kv_pairs(args: str) -> list[tuple[str, str, bool]]:
    """(key, value, has_value) for ENV/ARG; both ``k=v k2=v2`` and legacy ``ENV k v`` forms."""
    import shlex

    try:
        words = shlex.split(args, posix=True)
    except ValueError:
        words = args.split()
    if not words:
        return []
    if "=" not in words[0]:
        return [(words[0], " ".join(words[1:]), len(words) > 1)]
    out = []
    for w in words:
        k, eq, v = w.partition("=")
        out.append((k, v, bool(eq)))
    return out


def _mask_values(args: str, keys: set[str]) -> str:
    for k in keys:
        args = re.sub(rf"(\b{re.escape(k)}\s*[= ]\s*)(\"[^\"]*\"|'[^']*'|\S+)", r"\1********", args)
    return args


def audit(rel: str, text: str, *, has_dockerignore: bool) -> tuple[list[Finding], int]:
    """Findings for one Dockerfile and how many were silenced by an ignore comment."""
    from ariadne.features._hash_audit_common import ignored
    from ariadne.features._secret_scan_detect import GENERIC_KINDS, detect

    instrs = parse(text)
    stages, globals_ = split_stages(instrs)
    stage_names = {s.name for s in stages if s.name}
    found: list[tuple[Instruction | None, Finding]] = []

    def add(ins: Instruction | None, rule: str, msg: str, code: str | None = None, sev: str | None = None,
            **extra: Any) -> None:
        from ariadne.guard.policy import redact

        line = ins.line if ins else 1
        code = code if code is not None else (f"{ins.keyword} {ins.args}".split("\n")[0] if ins else "")
        found.append((ins, make(RULES, rel, line, rule, redact(msg), code, severity=sev, **extra)))

    arg_defaults = {k: v for ins in globals_ if ins.keyword == "ARG" for k, v, has in _kv_pairs(ins.args) if has}
    for st in stages:
        ins = st.instructions[0]
        image = st.image
        if not image or image.lower() == "scratch" or image.lower() in stage_names - {st.name}:
            continue
        if "$" in image:
            var = re.search(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)", image)
            default = arg_defaults.get(var.group(1), "") if var else ""
            add(ins, "from-variable", f"base image comes from a build argument ({image})"
                + (f", default {default!r}" if default else ", no default"), image=image)
            continue
        _, tag, digest = image_ref(image)
        if digest:
            continue
        if tag == "latest":
            add(ins, "from-latest", f"{image} follows :latest; rebuilds silently pick up new images (pin a version "
                "and @sha256 digest)", image=image)
        elif not tag:
            add(ins, "from-untagged", f"{image} has no tag, i.e. :latest; pin a version and @sha256 digest",
                image=image)
        else:
            add(ins, "from-no-digest", f"{image} is not pinned by digest; a tag can be re-pushed", image=image)

    for ins in instrs:
        kw, args = ins.keyword, ins.args
        if kw == "ADD":
            flags, words = _flags(args)
            sources = words[:-1] if len(words) > 1 else words
            for src in sources:
                if re.match(r"^https?://", src, re.I):
                    sev = "low" if "checksum" in flags else None
                    add(ins, "add-url", f"ADD fetches {src} at build time" + (" (checksum verified)" if sev else
                        " without a checksum; download with a verified checksum or use ADD --checksum="), sev=sev)
                elif re.match(r"^git@|^[a-z]+://", src, re.I) or src.endswith(".git"):
                    continue
                elif "from" not in flags and not src.lower().endswith(_ARCHIVE) and not src.startswith("<<"):
                    add(ins, "add-local", f"ADD {src}: use COPY for local files (ADD auto-extracts and fetches URLs)")
        if kw in ("COPY", "ADD") and not has_dockerignore:
            flags, words = _flags(args)
            if "from" not in flags and len(words) >= 2 and any(w in (".", "./", "*", "./*") for w in words[:-1]):
                add(ins, "copy-all-no-dockerignore", "the whole build context is copied and there is no "
                    ".dockerignore: .git, .env files and local secrets can end up in the image")
        if kw == "RUN":
            _check_run(ins, add)
        if kw in ("ENV", "ARG"):
            secret_keys = {k for k, v, has in _kv_pairs(args) if _SECRET_NAME.search(k)
                           and not _NOT_SECRET_NAME.search(k)}
            masked = f"{kw} {_mask_values(args, secret_keys)}"
            for k, v, has in _kv_pairs(args):
                if k not in secret_keys:
                    continue
                literal = has and v.strip() and not re.fullmatch(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?", v.strip())
                if kw == "ENV" and literal:
                    add(ins, "secret-in-env", f"ENV {k} bakes a secret into every layer and `docker inspect`; "
                        "pass it at run time or use a BuildKit secret mount", masked, variable=k)
                elif kw == "ARG":
                    add(ins, "secret-in-arg", f"ARG {k} is recorded in the image history"
                        + (" and has a hard-coded default" if literal else "")
                        + "; use RUN --mount=type=secret", masked, sev="high" if literal else None, variable=k)
            if secret_keys:
                continue
        flat = f"{kw} {args}"
        spans = [s for s in detect(flat) if s.kind not in GENERIC_KINDS or kw in ("ENV", "ARG", "RUN", "LABEL")]
        if spans:
            masked = flat
            for s in sorted(spans, key=lambda s: s.start, reverse=True):
                masked = masked[:s.start] + "********" + masked[s.end:]
            add(ins, "hardcoded-secret", f"{spans[0].kind} found in {kw}; secrets in Dockerfiles end up in image "
                "layers and history", masked.split("\n")[0], kind=spans[0].kind)

    if stages:
        final = stages[-1]
        users = [i for i in final.instructions if i.keyword == "USER"]
        if not users:
            add(final.instructions[0], "root-user", "the final stage never sets USER, so the container runs as "
                "root unless the base image changes it; add a non-root USER", code=f"FROM {final.image}")
        else:
            last = users[-1]
            who = last.args.split(":")[0].strip()
            if who in ("root", "0"):
                add(last, "root-user", "the final stage switches to root last; end with a non-root USER",
                    sev="high")
        if not any(i.keyword == "HEALTHCHECK" for i in final.instructions):
            add(final.instructions[0], "missing-healthcheck", "the final stage has no HEALTHCHECK (add one, or "
                "HEALTHCHECK NONE to state it is intentional)", code=f"FROM {final.image}")

    kept: list[Finding] = []
    hidden = 0
    seen: set[tuple[int, str]] = set()
    for ins, f in found:
        if (f.line, f.rule) in seen:  # one finding per rule per instruction
            continue
        seen.add((f.line, f.rule))
        if ins is not None and any(ignored(c, "docker-audit", f.rule) for c in ins.comments[-1:]):
            hidden += 1
        else:
            kept.append(f)
    return kept, hidden


def _check_run(ins: Instruction, add: Any) -> None:
    args = ins.args
    flags, _ = _flags(args)
    if _PIPE_SHELL.search(args):
        add(ins, "curl-pipe-shell", "a downloaded script is piped straight into an interpreter; download it, "
            "verify a checksum/signature, then run it")
    if re.search(r"\b(?:chmod)\s+(?:-R\s+)?(?:0?777|a\+rwx|o\+w)\b", args):
        add(ins, "chmod-777", "world-writable permissions in the image; grant only what the runtime user needs")
    cache_mount = "type=cache" in " ".join(f"{k}={v}" for k, v in flags.items()) or "--mount=type=cache" in args
    for cmd in re.split(r"&&|\|\||;|\n", args):
        if re.search(r"\bapt(?:-get)?\s+(?:-\S+\s+)*install\b", cmd):
            if "--no-install-recommends" not in cmd and "Install-Recommends" not in cmd:
                add(ins, "apt-no-recommends", "apt-get install without --no-install-recommends pulls extra "
                    "packages (bigger attack surface)")
            if not re.search(r"rm\s+-[rf]+\s[^&;]*?/var/lib/apt/lists", args) and not cache_mount:
                add(ins, "apt-no-cleanup", "apt lists are left in the layer; finish the same RUN with "
                    "`rm -rf /var/lib/apt/lists/*`")
        if re.search(r"\bapk\s+(?:-\S+\s+)*add\b", cmd) and "--no-cache" not in cmd and not cache_mount \
                and "/var/cache/apk" not in args:
            add(ins, "apk-no-cache", "apk add without --no-cache leaves the package index in the layer")


def _has_dockerignore(base: Path, path: Path) -> bool:
    if (path.parent / ".dockerignore").is_file() or path.with_name(path.name + ".dockerignore").is_file():
        return True
    return (base / ".dockerignore").is_file()


def scan(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._hash_audit_common import build_report, read_text
    from ariadne.features._unsafe_calls_common import iter_files, skip_dirs

    explicit = {r for r in roots if r.is_file()}
    findings: list[Finding] = []
    errors: list[dict[str, str]] = []
    n = suppressed = 0
    files: list[dict[str, Any]] = []
    for path, rel in iter_files(base, roots, suffixes=None, include=opts["include"], exclude=opts["exclude"],
                                skip_dirs=skip_dirs(opts)):
        if not (is_dockerfile(path.name) or path in explicit):
            continue
        n += 1
        try:
            text = read_text(path)
            ignore = _has_dockerignore(base, path)
            found, hidden = audit(rel, text, has_dockerignore=ignore)
        except (OSError, ValueError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        stages, _ = split_stages(parse(text))
        files.append({"path": rel, "stages": len(stages), "final_image": stages[-1].image if stages else None,
                      "dockerignore": ignore})
        findings += found
        suppressed += hidden
    return build_report("docker-audit", base, findings, opts, files_scanned=n, errors=errors,
                        suppressed=suppressed, files=files)


def cmd_docker_audit(args: argparse.Namespace) -> int:
    from ariadne.features._hash_audit_common import emit, resolve_options, resolve_roots

    opts = resolve_options(args, "docker-audit", DEFAULTS, RULES)
    base, roots = resolve_roots(args)
    report = scan(base, roots, opts)
    return emit(args, report, title="Dockerfile audit", tool="docker-audit", rules=RULES)


def register(sub: Any) -> None:
    from ariadne.features._hash_audit_common import add_args

    p = sub.add_parser("docker-audit", help="lint Dockerfiles: unpinned FROM, root user, ADD URL, curl|sh, apt "
                                            "hygiene, secrets in ENV/ARG, COPY . without .dockerignore, HEALTHCHECK",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p, RULES)
    p.set_defaults(func=cmd_docker_audit)
