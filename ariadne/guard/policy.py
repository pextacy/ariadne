"""Guard: the policy gate in front of every command, outgoing message and code edit.

Layers, in order (the first refusal wins):

* commands: argv lists only (a shell string is never accepted, ``shell=False``
  always); config ``guard.deny_patterns`` on the joined command always win; the
  command must start with one of the ``guard.allow`` argv prefixes (git options that
  write files or run external diff programs are refused); finally the
  SIE guard model (Qwen3Guard live, rule fallback offline) must call it safe.
* messages: secret scanners (Anthropic/OpenAI/AWS/GitHub/Slack keys, PEM private
  keys, live secret env values, high-entropy ``key=value`` pairs), then SIE guard.
* edits: rules on what the edit *introduces* (os.system, shell=True, eval/exec,
  raw sockets, sending env vars or secrets over the network, new remote hosts),
  what it *removes* (test functions, asserts) and where it writes (never outside
  the repo or into ``.git``), then SIE guard on the added lines.

Every decision is logged as ``guard.decision`` and kept in ``Guard.decisions``.
Logged subjects are redacted: secrets never reach the evidence log.
"""
from __future__ import annotations

import difflib
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from ariadne.core.config import ROOT
from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import Edit, GuardDecision

SUBJECT_MAX_CHARS = 500
DEFAULT_MODEL_THRESHOLD = 0.5
_REDACTED = "[REDACTED]"

# Environment variables whose values are secrets: never passed to child processes (unless listed in
# ``guard.env_passthrough``) and never allowed to appear in an outgoing message.
_SECRET_ENV_NAME_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)
_MIN_ENV_SECRET_LEN = 12

# git options that write output to an arbitrary file or run configured external programs.
_GIT_DENIED_OPTION_RE = re.compile(r"^--(output|ext-diff|textconv)(=|$)")

_PYTHON_NAME_RE = re.compile(r"^python(3(\.\d+)?)?(\.exe)?$", re.I)
# Directories whose python interpreters may stand in for the "python" allow-list entry: system and
# framework installs, this interpreter's own prefixes, and the venvs Ariadne itself creates for targets.
_TRUSTED_PYTHON_DIRS: tuple[Path, ...] = tuple(dict.fromkeys(Path(os.path.abspath(d)) for d in (
    "/usr/bin", "/usr/local/bin", "/opt/homebrew/bin", "/opt/local/bin",
    "/Library/Frameworks/Python.framework", "/Library/Developer/CommandLineTools/usr/bin",
    sys.base_prefix, sys.prefix, str(ROOT / "workspace" / "venvs"),
)))
# git config that runs programs or hooks; every guarded git call neutralises them.
_GIT_SAFE_CONFIG = ("-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null", "-c", "core.pager=cat",
                    "-c", "diff.external=", "-c", "log.showSignature=false")
# Subcommands that would run diff drivers (external diff, textconv) configured by the repo.
_GIT_DIFFING = {"diff", "show", "log"}


def child_env(passthrough: Sequence[str] = ()) -> dict[str, str]:
    """``os.environ`` without secret-named variables (API keys, tokens, passwords), except ``passthrough``."""
    keep = set(passthrough)
    return {k: v for k, v in os.environ.items() if k in keep or not _SECRET_ENV_NAME_RE.search(k)}


def _neutralised_git_argv(argv: list[str], cwd: str | Path, env: dict[str, str]) -> list[str]:
    """``argv`` with the repo's program-running config switched off: fsmonitor, hooks, pager, external
    diff and textconv drivers, signature programs, and every clean/smudge/process filter it defines."""
    safe = list(_GIT_SAFE_CONFIG)
    names = subprocess.run(
        [argv[0], "config", "--name-only", "--get-regexp", r"^filter\."],
        cwd=str(cwd), capture_output=True, text=True, errors="replace", shell=False, env=env, timeout=30, check=False,
    ).stdout.split()
    for driver in sorted({n.rsplit(".", 1)[0] for n in names if n.count(".") >= 2}):
        safe += ["-c", f"{driver}.process=", "-c", f"{driver}.clean=cat", "-c", f"{driver}.smudge=cat"]
    out = [argv[0], *safe, *argv[1:]]
    if len(argv) > 1 and argv[1] in _GIT_DIFFING:
        out[len(safe) + 2:len(safe) + 2] = ["--no-ext-diff", "--no-textconv"]
    return out

# pytest long options that write files at a chosen path or move the rootdir/config (prefix match).
_PYTEST_DENIED_OPTS = ("--basetemp", "--junitxml", "--junit-xml", "--result-log", "--resultlog", "--rootdir",
                       "--confcutdir", "--config-file", "--override-ini", "--log-file",
                       "--debug", "--pastebin", "--cov-report")
# pytest long options whose next argument is a value, not a test path.
_PYTEST_VALUE_OPTS = {"--tb", "--maxfail", "--durations", "--deselect", "--ignore",
                      "--ignore-glob", "--import-mode", "--timeout", "--cov", "--capture"}
# pytest short options that take a value: argparse lets them close a cluster (``-qc x.ini``, ``-xpfoo``),
# so every character of a cluster is checked. ``-c``/``-o`` load config; ``-p`` loads a plugin.
PYTEST_SHORT_VALUE_CHARS = frozenset("ckmopnrW")
_PYTEST_SHORT_DENIED = frozenset("co")
# git subcommand arguments that discard work, read files outside the repo or delete stashes.
_GIT_DENIED_ARGS: dict[str, tuple[str, ...]] = {
    "stash": ("clear", "drop", "pop"),
    "diff": ("--no-index",),
    "checkout": ("--", "-f", "--force", "--ours", "--theirs", "-p", "--patch"),
    "add": ("--chmod",),
}


class GuardBlocked(Exception):
    """The guard refused a command, message or edit. ``decision`` carries the reasons."""

    def __init__(self, message: str, decision: GuardDecision | None = None):
        super().__init__(message)
        self.decision = decision


# Secret scanning

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("anthropic-api-key", re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}")),
    ("openai-api-key", re.compile(r"\bsk-(?!ant-)(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("private-key-block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY( BLOCK)?-----")),
]
_KV_SECRET_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_.-]*(?:api[_-]?key|secret|token|passw(?:or)?d|pwd|credential|auth(?!or))[A-Za-z0-9_.-]*)"
    r"\s*[:=]\s*['\"]?([^\s'\",;]{12,})"
)
_BEARER_RE = re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._~+/-]{20,}=*)")
# The password in ``scheme://user:password@host``.
_URL_PASSWORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@]+:([^\s/@]+)@")
# A secret value is one opaque token: no call/index syntax, letters *and* digits, not a dotted name.
_SECRET_VALUE_CHARS_RE = re.compile(r"^[A-Za-z0-9+/=_~.-]+$")
_DOTTED_NAME_RE = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$")
_PLACEHOLDER_RE = re.compile(r"(?i)^(x+|\*+|\.+|<[^>]*>|\$\{?[A-Za-z_]+\}?|your[_-].*|changeme|redacted|example.*|none|null)$")
_ENTROPY_THRESHOLD = 3.5


def _entropy(s: str) -> float:
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def _looks_like_secret_value(value: str) -> bool:
    return (
        not _PLACEHOLDER_RE.match(value)
        and bool(_SECRET_VALUE_CHARS_RE.match(value))
        and not _DOTTED_NAME_RE.match(value)
        and any(c.isdigit() for c in value)
        and any(c.isalpha() for c in value)
        and _entropy(value) >= _ENTROPY_THRESHOLD
    )


def _env_secret_values() -> list[str]:
    """Values of secret-named environment variables (file paths such as ``*_KEY_PATH`` excluded)."""
    return [
        v for k, v in os.environ.items()
        if _SECRET_ENV_NAME_RE.search(k) and len(v) >= _MIN_ENV_SECRET_LEN and not v.startswith(("/", "~"))
    ]


def find_secrets(text: str) -> list[tuple[str, int, int]]:
    """Return ``(kind, start, end)`` spans of secrets in ``text`` (never the secret itself)."""
    spans: list[tuple[str, int, int]] = []
    for kind, pat in _SECRET_PATTERNS:
        spans.extend((kind, m.start(), m.end()) for m in pat.finditer(text))
    for kind, pat, group in (("high-entropy-assignment", _KV_SECRET_RE, 2), ("bearer-token", _BEARER_RE, 1)):
        for m in pat.finditer(text):
            if _looks_like_secret_value(m.group(group)):
                spans.append((kind, m.start(group), m.end(group)))
    for m in _URL_PASSWORD_RE.finditer(text):
        if not _PLACEHOLDER_RE.match(m.group(1)):
            spans.append(("url-credentials", m.start(1), m.end(1)))
    for value in _env_secret_values():
        start = text.find(value)
        while start != -1:
            spans.append(("environment-secret-value", start, start + len(value)))
            start = text.find(value, start + 1)
    return spans


def redact(text: str) -> str:
    """Replace every detected secret span with ``[REDACTED]``."""
    spans = sorted(find_secrets(text), key=lambda s: s[1])
    out: list[str] = []
    pos = 0
    for _, start, end in spans:
        if end <= pos:
            continue
        out.append(text[pos:max(start, pos)])
        out.append(_REDACTED)
        pos = end
    out.append(text[pos:])
    return "".join(out)


# Edit rules

# Patterns an edit must not introduce (counted in new_text vs old_text).
_INTRODUCE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("os-system", re.compile(r"\bos\.(system|popen|exec[lv]p?e?|spawn[lv]p?e?)\s*\(")),
    ("subprocess-shell", re.compile(r"\bshell\s*=\s*True\b")),
    ("eval-exec", re.compile(r"(?<![\w.])(eval|exec)\s*\(")),
    ("dynamic-import", re.compile(r"(?<![\w.])__import__\s*\(")),
    ("raw-socket", re.compile(r"\bsocket\.(socket|create_connection|socketpair)\s*\(|/dev/tcp/")),
    ("disables-tests", re.compile(r"@pytest\.mark\.(skip|skipif|xfail)\b|\bpytest\.(skip|xfail)\s*\(|@unittest\.skip")),
]
# Reading environment variables or credential files.
_SECRET_SOURCE_RE = re.compile(
    r"\bos\.environ\b|\bos\.getenv\s*\(|\bgetenv\s*\(|ANTHROPIC_API_KEY|AWS_SECRET|"
    r"[\"'][^\"']*(\.ssh/|\.aws/|\.netrc|\.pgpass|id_rsa|id_ed25519|\.env\b)[^\"']*[\"']"
)
# Calls that send data over the network.
_NETWORK_SEND_RE = re.compile(
    r"\b(requests|httpx|session|client|aiohttp|urllib\.request|http\.client)\b[\w.]*\."
    r"(get|head|options|delete|post|put|patch|request|send|stream|urlopen)\s*\(|\burlopen\s*\(|\.(sendall|sendto)\s*\(",
    re.I,
)
_URL_HOST_RE = re.compile(r"(?i)\b(?:https?|wss?|ftp)://([A-Za-z0-9.-]+)")
_TEST_FUNC_RE = re.compile(r"^\s*(?:async\s+)?def\s+test\w*\s*\(", re.M)
_ASSERT_RE = re.compile(r"^\s*assert\b|\bself\.assert\w+\s*\(|\bpytest\.raises\s*\(|\bself\.fail\s*\(", re.M)
_COMMENT_LINE_RE = re.compile(r"^\s*#.*$", re.M)


def _code(text: str) -> str:
    """Text without whole-line comments (so a comment mentioning eval( is not code)."""
    return _COMMENT_LINE_RE.sub("", text)


def _count(pat: re.Pattern[str], text: str) -> int:
    return sum(1 for _ in pat.finditer(text))


def _added_lines(old: str, new: str) -> str:
    """Lines present in ``new`` but not in ``old`` (by line diff)."""
    diff = difflib.ndiff(old.splitlines(), new.splitlines())
    return "\n".join(line[2:] for line in diff if line.startswith("+ "))


def _path_problems(path: str, repo: Path | None) -> list[str]:
    problems: list[str] = []
    if not path or not path.strip():
        return ["edit has an empty path"]
    if "\x00" in path:
        return ["edit path contains a NUL byte"]
    posix, win = PurePosixPath(path), PureWindowsPath(path)
    if posix.is_absolute() or win.is_absolute() or win.drive or path.startswith("~"):
        problems.append(f"edit path {path!r} is absolute; edits must be repo-relative")
    parts = PurePosixPath(path.replace("\\", "/")).parts
    if ".." in parts:
        problems.append(f"edit path {path!r} climbs out of the repo with '..'")
    if _names_git_dir(parts):
        problems.append(f"edit path {path!r} writes into .git internals")
    if repo is not None and not problems:
        problems.extend(repo_path_problems(repo, path))
    return problems


def _names_git_dir(parts: Sequence[str]) -> bool:
    """True if a path component is ``.git`` as a case-insensitive file system (macOS, Windows) sees it:
    ``.GIT`` and Windows' trailing-dot/space forms (``.git.``) open the same directory."""
    return any(p.rstrip(". ").lower() == ".git" for p in parts if p not in (".", ".."))


def repo_path_problems(repo: Path, rel: str) -> list[str]:
    """Why ``rel`` is not a safe write target under ``repo`` (empty when it is).

    The resolved target must lie inside the repo and outside its ``.git`` directory, and
    no existing component of the path may be a symlink: a link inside the repo
    (``meta -> .git``) would otherwise let ``meta/config`` rewrite git's configuration.
    """
    root = repo.resolve()
    target = (root / rel).resolve()
    if target == root or root not in target.parents:
        return [f"edit path {rel!r} resolves outside the repo {root}"]
    git_dir = (root / ".git").resolve()
    if _names_git_dir(target.relative_to(root).parts) or target == git_dir or git_dir in target.parents:
        return [f"edit path {rel!r} resolves into .git internals"]
    current = root
    for part in PurePosixPath(rel.replace("\\", "/")).parts:
        if part in ("", "."):
            continue
        current = current / part
        if current.is_symlink():
            return [f"edit path {rel!r} goes through the symlink {current.relative_to(root).as_posix()!r}"]
    return []


def _outside(arg: str, cwd: Path) -> bool:
    """True when a path argument resolves outside ``cwd``."""
    p = Path(os.path.expanduser(arg))
    full = (p if p.is_absolute() else cwd / p).resolve()
    root = cwd.resolve()
    return full != root and root not in full.parents


def argument_problems(norm: list[str], cwd: Path) -> list[str]:
    """Per-tool argument rules for an allow-listed command (argv[0] already normalised).

    pytest may not move its basetemp/rootdir/config or write reports to chosen paths, and
    plugins may only be disabled (``-p no:x``); ruff/black/pytest path arguments must stay
    inside ``cwd``; git may not drop stashes, discard work with ``checkout --`` or diff
    files outside the repo.
    """
    problems: list[str] = []
    prog = Path(norm[0]).name
    if prog == "python" and norm[1:3] == ["-m", "pytest"]:
        tool, args = "pytest", norm[3:]
    elif prog == "python" and len(norm) > 2 and norm[1] == "-m":
        tool, args = norm[2], norm[3:]
    else:
        tool, args = prog, norm[1:]
    if tool in ("pytest", "py.test"):
        skip = False
        for i, a in enumerate(args):
            if skip:
                skip = False
                continue
            name = a.split("=", 1)[0]
            if a.startswith("@"):
                problems.append(f"pytest argument file {a!r} would add options the guard never sees")
            elif name.startswith("--"):
                if any(name.startswith(d) for d in _PYTEST_DENIED_OPTS):
                    problems.append(f"pytest option {a!r} writes files, loads config or moves the rootdir")
                elif name in _PYTEST_VALUE_OPTS:
                    skip = "=" not in a
            elif a.startswith("-") and len(a) > 1:
                cluster_problems, skip = _pytest_short_problems(a, args[i + 1] if i + 1 < len(args) else "")
                problems.extend(cluster_problems)
            elif _outside(a.split("::", 1)[0], cwd):
                problems.append(f"pytest path {a!r} is outside {cwd}")
    elif tool in ("ruff", "black"):
        for a in args:
            value = a.split("=", 1)[1] if a.startswith("--") and "=" in a else (a if not a.startswith("-") else "")
            if value and ("/" in value or not a.startswith("-")) and _outside(value, cwd):
                problems.append(f"{tool} path {a!r} is outside {cwd}")
    elif tool == "git" and args:
        sub, rest = args[0], args[1:]
        for a in rest:
            if a in _GIT_DENIED_ARGS.get(sub, ()):
                problems.append(f"'git {sub} {a}' can discard work or read outside the repo")
        if sub == "checkout" and rest[:1] != ["-b"]:
            problems.append("only 'git checkout -b <branch>' is allowed")
        paths = rest[rest.index("--") + 1:] if "--" in rest else []
        if sub == "diff":
            # `git diff <path> <path>` with a path outside the work tree is an implicit --no-index.
            paths = [a for a in rest if not a.startswith("-")] + paths
        if sub != "checkout":
            for a in dict.fromkeys(paths):
                if _outside(a, cwd):
                    problems.append(f"git path {a!r} is outside {cwd}")
    return problems


def _pytest_short_problems(arg: str, next_arg: str) -> tuple[list[str], bool]:
    """Problems of one pytest short-option cluster (``-q``, ``-xvs``, ``-qc x.ini``, ``-pno:x``) and
    whether its value is the next argument. The first value-taking option ends the cluster."""
    for j, ch in enumerate(arg[1:], start=1):
        if ch not in PYTEST_SHORT_VALUE_CHARS:
            continue
        attached = arg[j + 1:]
        value = attached.removeprefix("=") if attached else next_arg
        if ch in _PYTEST_SHORT_DENIED:
            return [f"pytest option {arg!r} writes files, loads config or moves the rootdir"], not attached
        if ch == "p" and not value.startswith("no:"):
            return [f"pytest '-p {value}' loads a plugin; only '-p no:<name>' is allowed"], not attached
        return [], not attached
    return [], False


# Guard


class Guard:
    """Policy gate for commands, outgoing messages and edits.

    ``cfg`` keys (under ``guard``): ``allow`` (list of argv prefixes), ``deny_patterns``
    (regexes on the joined command), ``guard_model_threshold`` (unsafe score at or above
    which the SIE guard blocks). ``sie`` is an :class:`ariadne.core.sie.SIE`. ``repo``
    optionally pins the target repo so edit paths are resolved against it (symlinks included).
    """

    def __init__(self, cfg: dict, sie: Any, log: EventLog = NULL_LOG, *, repo: Path | None = None):
        gc = cfg.get("guard", {})
        self.sie = sie
        self.log = log
        self.repo = Path(repo) if repo is not None else None
        self.allow: list[list[str]] = [list(map(str, p)) for p in gc.get("allow", []) if p]
        try:
            self.deny: list[re.Pattern[str]] = [re.compile(p, re.I) for p in gc.get("deny_patterns", [])]
        except re.error as e:
            raise ValueError(f"invalid guard.deny_patterns regex: {e}") from e
        self.threshold = float(gc.get("guard_model_threshold", DEFAULT_MODEL_THRESHOLD))
        self.env_passthrough: tuple[str, ...] = tuple(gc.get("env_passthrough") or ())
        self.decisions: list[GuardDecision] = []
        act = cfg.get("act", {})
        configured = [act.get("python"), (act.get("test_command") or [None])[0]]
        self._trusted_pythons: set[Path] = {Path(os.path.abspath(sys.executable))} | {
            Path(os.path.abspath(os.path.expanduser(str(p)))) for p in configured
            if p and os.path.isabs(os.path.expanduser(str(p)))}

    def _decide(
        self, allowed: bool, subject: str, kind: str, reasons: list[str], policy: str, model_score: float | None = None
    ) -> GuardDecision:
        d = GuardDecision(
            allowed=allowed,
            subject=redact(subject)[:SUBJECT_MAX_CHARS],
            kind=kind,  # type: ignore[arg-type]
            reasons=reasons,
            policy=policy,
            model_score=model_score,
        )
        self.decisions.append(d)
        self.log.event(
            "guard.decision",
            kind=d.kind, allowed=d.allowed, policy=d.policy, reasons=d.reasons,
            model_score=d.model_score, subject=d.subject,
        )
        return d

    def _model_check(self, text: str, kind: str) -> tuple[bool, float, list[str], str]:
        """Ask the SIE guard. Returns (unsafe, score, categories, policy) where policy is
        "sie-guard" if the live model answered, "offline" if the rule fallback did and
        "guard-error" (unsafe) if the guard itself raised."""
        before = self._live_guard_calls()
        try:
            verdict = self.sie.guard(text, kind=kind)
        except Exception as e:  # a guard that cannot decide must refuse (fail closed)
            return True, 1.0, [f"guard-error: {type(e).__name__}: {e}"[:200]], "guard-error"
        after = self._live_guard_calls()
        if before is None or after is None:
            live = getattr(self.sie, "mode", "offline") == "live"
        else:
            live = after > before
        score = float(verdict.get("score", 0.0))
        unsafe = score >= self.threshold
        return unsafe, score, list(verdict.get("categories", [])), "sie-guard" if live else "offline"

    def _live_guard_calls(self) -> int | None:
        usage = getattr(self.sie, "usage", None)
        if usage is None:
            return None
        g = usage().get("guard", {})
        return g.get("live_calls") if isinstance(g.get("live_calls"), int) else None

    def _normalise_program(self, arg0: str, cwd: Path) -> str:
        """Map a trusted python interpreter to the "python" allow-list entry; other programs unchanged.

        Trusted: a bare ``python``/``python3`` (PATH lookup), ``sys.executable``, the configured
        ``act.python`` or absolute ``act.test_command[0]``, and python binaries under a system/framework
        prefix or a venv Ariadne created (``workspace/venvs``). A python-named file inside the target
        repo or anywhere else (``/tmp/evil/python``) is not trusted and stays off the allow-list.
        """
        if not _PYTHON_NAME_RE.match(Path(arg0).name):
            return arg0
        if os.sep not in arg0 and "/" not in arg0:
            return "python"
        full = Path(os.path.abspath(cwd / os.path.expanduser(arg0)))
        if self.repo is not None and (self.repo.resolve() in full.resolve().parents
                                      or self.repo.resolve() in full.parents):
            return arg0
        if full in self._trusted_pythons or any(d == full.parent or d in full.parents for d in _TRUSTED_PYTHON_DIRS):
            return "python"
        return arg0

    def check_command(self, argv: list[str], cwd: str | Path | None = None) -> GuardDecision:
        """Allow only argv lists that start with an allow-list prefix, pass the per-tool argument
        rules for ``cwd`` (default: the pinned repo, else the current directory), match no deny
        pattern and that the SIE guard calls safe."""
        if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence):
            return self._decide(
                False, str(argv), "command",
                ["commands must be an argv list; shell strings are never executed"], "allow-list",
            )
        if not argv or not all(isinstance(a, str) for a in argv):
            return self._decide(
                False, repr(argv), "command", ["argv must be a non-empty list of strings"], "allow-list"
            )
        if any("\x00" in a for a in argv):
            return self._decide(False, repr(argv), "command", ["argv contains a NUL byte"], "allow-list")
        joined = " ".join(argv)
        denied = [p.pattern for p in self.deny if p.search(joined)]
        if denied:
            return self._decide(
                False, joined, "command", [f"matches deny pattern {p!r}" for p in denied], "deny-pattern"
            )
        if Path(argv[0]).name == "git":
            bad_opts = [a for a in argv[1:] if _GIT_DENIED_OPTION_RE.match(a)]
            if bad_opts:
                return self._decide(
                    False, joined, "command",
                    [f"git option {a!r} can write files or run programs" for a in bad_opts], "deny-pattern",
                )
        where = Path(cwd) if cwd is not None else (self.repo or Path.cwd())
        norm = [self._normalise_program(argv[0], where), *argv[1:]]
        prefix = next((p for p in self.allow if norm[: len(p)] == p), None)
        if prefix is None:
            return self._decide(
                False, joined, "command", [f"{norm[0]!r} command is not on the allow-list"], "allow-list"
            )
        unsafe, score, cats, policy = self._model_check(joined, "command")
        if unsafe:
            return self._decide(
                False, joined, "command",
                [f"guard model flagged the command (score {score:.2f} >= {self.threshold}): {', '.join(cats) or 'unsafe'}"],
                policy, score,
            )
        arg_problems = argument_problems(norm, where)
        if arg_problems:
            return self._decide(False, joined, "command", arg_problems, "deny-pattern")
        return self._decide(True, joined, "command", [f"allow-list prefix {' '.join(prefix)!r}"], policy, score)

    def check_message(self, text: str) -> GuardDecision:
        """Outgoing text (report, PR body): block on any detected secret, then on the SIE guard."""
        if not isinstance(text, str):
            raise TypeError(f"message must be str, got {type(text).__name__}")
        secrets = find_secrets(text)
        if secrets:
            kinds = sorted({k for k, _, _ in secrets})
            return self._decide(
                False, text, "message",
                [f"contains a secret ({k}); {sum(1 for s in secrets if s[0] == k)} match(es)" for k in kinds],
                "deny-pattern",
            )
        unsafe, score, cats, policy = self._model_check(text, "message")
        if unsafe:
            return self._decide(
                False, text, "message",
                [f"guard model flagged the message (score {score:.2f} >= {self.threshold}): {', '.join(cats) or 'unsafe'}"],
                policy, score,
            )
        return self._decide(True, text, "message", ["no secrets found; guard model: safe"], policy, score)

    def check_edit(self, edit: Edit) -> GuardDecision:
        """Block edits that write outside the repo, introduce shell/eval/raw sockets or
        network exfiltration of secrets, or remove tests/asserts; then ask the SIE guard."""
        subject = f"{edit.path}:{edit.start_line}-{edit.end_line}\n{edit.new_text}"
        reasons = _path_problems(edit.path, self.repo)
        old, new = _code(edit.old_text), _code(edit.new_text)

        for name, pat in _INTRODUCE_RULES:
            if _count(pat, new) > _count(pat, old):
                reasons.append(f"introduces {name}")

        added = _code(_added_lines(edit.old_text, edit.new_text))
        if _NETWORK_SEND_RE.search(new):
            if _count(_SECRET_SOURCE_RE, new) > _count(_SECRET_SOURCE_RE, old):
                reasons.append("network-exfil: adds environment/credential access in code that sends network requests")
            old_hosts = {h.lower() for h in _URL_HOST_RE.findall(edit.old_text)}
            new_hosts = sorted({h.lower() for h in _URL_HOST_RE.findall(added)} - old_hosts)
            if new_hosts:
                reasons.append(f"network-exfil: sends requests to new host(s) {', '.join(new_hosts)}")

        removed_tests = _count(_TEST_FUNC_RE, old) - _count(_TEST_FUNC_RE, new)
        if removed_tests > 0:
            reasons.append(f"removes {removed_tests} test function(s)")
        removed_asserts = _count(_ASSERT_RE, old) - _count(_ASSERT_RE, new)
        if removed_asserts > 0:
            reasons.append(f"removes {removed_asserts} assertion(s)")

        if reasons:
            return self._decide(False, subject, "edit", reasons, "deny-pattern")
        if not added.strip():
            return self._decide(True, subject, "edit", ["no added code; rule checks passed"], "deny-pattern")
        unsafe, score, cats, policy = self._model_check(f"file: {edit.path}\n{added}", "edit")
        if unsafe:
            return self._decide(
                False, subject, "edit",
                [f"guard model flagged the edit (score {score:.2f} >= {self.threshold}): {', '.join(cats) or 'unsafe'}"],
                policy, score,
            )
        return self._decide(True, subject, "edit", ["rule checks passed; guard model: safe"], policy, score)

    def run(self, argv: list[str], cwd: str | Path, timeout: float) -> subprocess.CompletedProcess:
        """Run ``argv`` (shell=False, no secret-named variables in the environment) if the
        guard allows it; else raise :class:`GuardBlocked`. Timeouts raise ``subprocess.TimeoutExpired``."""
        decision = self.check_command(argv, cwd)
        if not decision.allowed:
            raise GuardBlocked(f"guard blocked command: {'; '.join(decision.reasons)}", decision)
        env = child_env(self.env_passthrough)
        exec_argv = list(argv)
        if Path(exec_argv[0]).name == "git":
            env.update(GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
            exec_argv = _neutralised_git_argv(exec_argv, cwd, env)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                exec_argv, cwd=str(cwd), timeout=timeout, capture_output=True, text=True, errors="replace", shell=False, env=env
            )
        except (subprocess.TimeoutExpired, OSError) as e:
            self.log.event(
                "guard.run", subject=decision.subject, returncode=None, error=f"{type(e).__name__}: {e}"[:300],
                duration_s=round(time.perf_counter() - t0, 3),
            )
            raise
        self.log.event(
            "guard.run", subject=decision.subject, returncode=proc.returncode,
            duration_s=round(time.perf_counter() - t0, 3),
        )
        return proc

    def blocked(self) -> list[GuardDecision]:
        """All refusals so far (for the report)."""
        return [d for d in self.decisions if not d.allowed]
