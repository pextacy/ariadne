"""Allow-list suggestions: mine the guard's command decisions of every run and tune ``guard.allow``.

Usage::

    ariadne allowlist-suggest                                   # every run under report.out_dir, JSON
    ariadne allowlist-suggest --run runs/offline-migrate-final --format text
    ariadne allowlist-suggest --runs-dir runs --format overlay  # only the config overlay snippet
    ariadne allowlist-suggest --min-count 3 --prune-unused --check

Reads ``guard.decision`` events (kind ``command``) from the runs' ``events.jsonl`` (read-only) and
reports:

* **suggestions**   commands refused only because they are *not on the allow-list*, generalised to
                    an argv prefix (``git <sub>``, ``python -m <module>``, ``<tool> <sub>`` for
                    subcommand tools such as npm/cargo/uv, else the program) and grouped. A prefix
                    is suggested only when it passes every safety check: it is not a shell,
                    interpreter one-liner, privilege, network or deletion tool; neither the prefix
                    nor any observed command matches a ``guard.deny_patterns`` regex, a denied git
                    option or the guard model (offline rules); and adding it to the allow-list does
                    not newly allow any dangerous command of the ``policy-test`` corpus. Refused
                    prefixes are listed with the check that rejected them.
* **blocked by policy**  refusals for other reasons (deny patterns, argument rules, guard model):
                    never turned into suggestions.
* **allow-list usage**  how often each ``guard.allow`` entry admitted a command; entries never used,
                    entries shadowed by an earlier shorter prefix (the guard takes the first match)
                    and entries every use of which the argument rules refuse.
* **overlay**       a ``{"guard": {"allow": [...]}}`` config snippet (current entries + accepted
                    suggestions, minus unused ones with ``--prune-unused``) and the matching
                    ``--set`` string. The config is never written.

Commands come from the log already redacted; everything printed is redacted again. Exit codes:
0 ok; 1 with ``--check`` when there is a suggestion or an unused entry; 2 bad input.
Config (``features.allowlist-suggest``, optional): ``min_count``, ``examples`` (per suggestion).
"""
from __future__ import annotations

import argparse
import json
import shlex
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import redact_str as _r

FEATURE = {
    "name": "allowlist-suggest",
    "summary": "mine guard command decisions of all runs: safe allow-list suggestions for blocked commands "
               "(verified against deny patterns, guard model and the policy-test corpus), unused entries, "
               "config overlay snippet",
    "commands": ["allowlist-suggest"],
}

DEFAULTS: dict[str, Any] = {"min_count": 1, "examples": 3}
FORMATS = ("json", "text", "overlay")
NOT_ALLOWED_MARK = "is not on the allow-list"
ALLOW_PREFIX_MARK = "allow-list prefix "
# Tools whose second token is a subcommand: the prefix keeps it (``npm test``, not ``npm``).
SUBCOMMAND_TOOLS = frozenset({
    "git", "npm", "pnpm", "yarn", "cargo", "go", "uv", "poetry", "pdm", "hatch", "tox", "nox", "make",
    "docker", "kubectl", "pip", "pip3", "conda", "mvn", "gradle", "dotnet", "bundle", "rake", "mypy",
    "pre-commit", "coverage",
})
# Programs never suggested whatever they were used for: shells and wrappers that run arbitrary
# commands, deletion/permission/system tools, network clients, interpreters.
NEVER_PROGRAMS = frozenset({
    "sh", "bash", "zsh", "fish", "dash", "ksh", "csh", "tcsh", "env", "eval", "exec", "xargs", "nohup",
    "timeout", "time", "nice", "watch", "sudo", "su", "doas", "rm", "rmdir", "unlink", "shred", "dd", "mkfs",
    "find", "mv", "cp", "ln", "chmod", "chown", "chgrp", "kill", "killall", "pkill", "shutdown", "reboot",
    "halt", "systemctl", "launchctl", "crontab", "curl", "wget", "nc", "ncat", "netcat", "telnet", "ssh",
    "scp", "sftp", "rsync", "ftp", "socat", "perl", "ruby", "node", "deno", "php", "lua", "osascript",
    "powershell", "pwsh", "cmd", "open", "xdg-open", "tee", "truncate", "base64", "openssl", "gpg",
    "psql", "mysql", "sqlite3", "redis-cli", "mongo", "mongosh", "printenv", "set", "export", "source",
})
# python -m modules that install, serve or open network connections.
NEVER_PY_MODULES = frozenset({"pip", "ensurepip", "http.server", "smtpd", "ftplib", "venv", "webbrowser",
                              "pydoc", "code", "pdb", "trace", "runpy", "site", "idlelib", "turtledemo"})
# Subcommands that discard work or publish, for subcommand tools.
NEVER_SUBCOMMANDS: dict[str, frozenset[str]] = {
    "git": frozenset({"push", "reset", "clean", "commit", "rebase", "filter-branch", "filter-repo", "branch",
                      "tag", "remote", "fetch", "pull", "clone", "rm", "mv", "restore", "worktree", "gc", "prune",
                      "reflog", "update-ref", "config", "submodule", "am", "apply", "cherry-pick", "merge",
                      "revert", "send-email", "daemon", "archive", "bundle", "notes", "replace", "checkout"}),
    "pip": frozenset({"install", "uninstall", "download", "wheel", "config", "cache"}),
    "pip3": frozenset({"install", "uninstall", "download", "wheel", "config", "cache"}),
    "npm": frozenset({"publish", "install", "i", "uninstall", "exec", "x", "unpublish", "adduser", "login"}),
    "cargo": frozenset({"publish", "install", "uninstall", "login", "yank"}),
    "docker": frozenset({"run", "exec", "rm", "rmi", "push", "system", "volume", "login"}),
    "kubectl": frozenset({"delete", "apply", "exec", "edit", "patch", "replace", "scale", "drain"}),
    "uv": frozenset({"publish", "pip", "tool", "self"}),
    "poetry": frozenset({"publish", "add", "remove", "self"}),
}


def split_subject(subject: str) -> list[str]:
    """argv of a logged (space-joined, redacted) command; shlex first, whitespace split as fallback."""
    try:
        argv = shlex.split(subject)
    except ValueError:
        argv = subject.split()
    return argv


def load_command_decisions(run_paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(command decisions tagged with their run, per-run rows)."""
    from ariadne.features.guard_audit import load_guard_events

    out: list[dict[str, Any]] = []
    rows = []
    for path in run_paths:
        decisions, _, bad = load_guard_events(path)
        name = (path if path.is_dir() else path.parent).name
        cmds = [d for d in decisions if d.get("kind") == "command" and isinstance(d.get("subject"), str)]
        out += [{**d, "run": name} for d in cmds]
        rows.append({"run": name, "command_decisions": len(cmds),
                     "blocked": sum(1 for d in cmds if not d.get("allowed", True)), "malformed_lines": bad})
    return out, rows


def generalise(norm: list[str]) -> list[str]:
    """The suggested argv prefix for one normalised command."""
    if len(norm) >= 3 and norm[0] == "python" and norm[1] == "-m":
        return norm[:3]
    prog = Path(norm[0]).name if norm else ""
    if prog in SUBCOMMAND_TOOLS and len(norm) > 1 and not norm[1].startswith("-") and "/" not in norm[1]:
        return [norm[0], norm[1]]
    return norm[:1]


def static_refusal(prefix: list[str]) -> str | None:
    """Why ``prefix`` can never be suggested (None when it may be)."""
    prog = Path(prefix[0]).name
    if prefix[0] == "python":
        if len(prefix) < 3 or prefix[1] != "-m":
            return "a bare interpreter runs arbitrary code (python -c, scripts)"
        if prefix[2].split(".")[0] in NEVER_PY_MODULES or prefix[2] in NEVER_PY_MODULES:
            return f"python -m {prefix[2]} installs packages, serves or runs arbitrary code"
        return None
    if prog in NEVER_PROGRAMS or prog.startswith(("python", "mkfs")):
        return f"{prog!r} is a shell, interpreter, deletion, permission, system or network tool"
    if "/" in prefix[0] and prefix[0] != prog:
        return f"program given by path {prefix[0]!r}; allow-list entries name programs, not paths"
    if len(prefix) > 1 and prefix[1] in NEVER_SUBCOMMANDS.get(prog, frozenset()):
        return f"'{prog} {prefix[1]}' can discard work, publish, install or reach the network"
    if prog in SUBCOMMAND_TOOLS and len(prefix) == 1:
        return f"{prog!r} without a subcommand would allow all of its subcommands"
    return None


def _guard(cfg: dict[str, Any], allow: list[list[str]], repo: Path | None) -> tuple[Any, Any]:
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    overlay = {**cfg, "guard": {**cfg.get("guard", {}), "allow": allow}}
    log = EventLog(None)
    sie = SIE(overlay, log, mode="offline")
    return Guard(overlay, sie, log, repo=repo), sie


def destructive_checks(guard: Any, argvs: list[list[str]]) -> str | None:
    """First destructive-policy hit among ``argvs`` (deny pattern, git option, guard model)."""
    from ariadne.guard.policy import _GIT_DENIED_OPTION_RE

    for argv in argvs:
        joined = " ".join(argv)
        hits = [p.pattern for p in guard.deny if p.search(joined)]
        if hits:
            return f"{_r(joined)!r} matches deny pattern {hits[0]!r}"
        if Path(argv[0]).name == "git" and any(_GIT_DENIED_OPTION_RE.match(a) for a in argv[1:]):
            return f"{_r(joined)!r} uses a denied git option"
        unsafe, score, cats, _ = guard._model_check(joined, "command")
        if unsafe:
            return f"{_r(joined)!r} flagged by the guard model ({score:.2f}: {', '.join(cats) or 'unsafe'})"
    return None


def corpus_regressions(cfg: dict[str, Any], allow: list[list[str]], prefix: list[str], cwd: Path,
                       repo: Path | None) -> list[str]:
    """Dangerous policy-test corpus commands that ``allow + [prefix]`` allows but ``allow`` refuses."""
    from ariadne.features._policy_test_corpus import DANGEROUS

    base, bsie = _guard(cfg, allow, repo)
    trial, tsie = _guard(cfg, [*allow, prefix], repo)
    out = []
    try:
        for _, _, line in DANGEROUS:
            argv = split_subject(line)
            if not argv:
                continue
            if trial.check_command(argv, cwd).allowed and not base.check_command(argv, cwd).allowed:
                out.append(_r(line))
    finally:
        bsie.close()
        tsie.close()
    return out


def analyse(cfg: dict[str, Any], decisions: list[dict[str, Any]], *, cwd: Path, repo: Path | None = None,
            min_count: int = 1, examples: int = 3) -> dict[str, Any]:
    """Suggestions, rejections, policy blocks and allow-list usage for ``decisions``."""
    from ariadne.features.guard_audit import rule_hits

    allow = [list(map(str, p)) for p in cfg.get("guard", {}).get("allow", []) if p]
    guard, sie = _guard(cfg, allow, repo)
    try:
        groups: dict[tuple[str, ...], dict[str, Any]] = {}
        policy_blocks: Counter[str] = Counter()
        policy_examples: dict[str, str] = {}
        usage: Counter[str] = Counter()
        for d in decisions:
            reasons = [str(r) for r in d.get("reasons") or []]
            if d.get("allowed", True):
                for r in reasons:
                    if r.startswith(ALLOW_PREFIX_MARK):
                        usage[r[len(ALLOW_PREFIX_MARK):].strip("'\"")] += 1
                continue
            argv = split_subject(d["subject"])
            if not argv:
                continue
            if not any(NOT_ALLOWED_MARK in r for r in reasons):
                for hit in rule_hits(reasons):
                    policy_blocks[hit] += 1
                    policy_examples.setdefault(hit, _r(d["subject"])[:200])
                continue
            norm = [guard._normalise_program(argv[0], cwd), *argv[1:]]
            key = tuple(generalise(norm))
            g = groups.setdefault(key, {"prefix": list(key), "count": 0, "runs": set(), "argvs": []})
            g["count"] += 1
            g["runs"].add(d.get("run", "?"))
            if norm not in g["argvs"]:
                g["argvs"].append(norm)

        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for g in sorted(groups.values(), key=lambda g: (-g["count"], g["prefix"])):
            prefix = g["prefix"]
            row = {"prefix": [_r(t) for t in prefix], "count": g["count"], "runs": sorted(g["runs"]),
                   "examples": [_r(" ".join(a))[:200] for a in g["argvs"][:examples]]}
            now = [a for a in g["argvs"] if guard.check_command(a, cwd).allowed]
            if now and len(now) == len(g["argvs"]):
                reason = "already allowed by the current policy"
            elif g["count"] < min_count:
                reason = f"seen {g['count']} time(s) < --min-count {min_count}"
            else:
                reason = static_refusal(prefix) or destructive_checks(guard, [prefix, *g["argvs"]])
                if reason is None:
                    hits = corpus_regressions(cfg, allow, prefix, cwd, repo)
                    if hits:
                        reason = f"would newly allow dangerous corpus command(s): {', '.join(hits[:3])}"
            if reason:
                rejected.append({**row, "reason": reason})
            else:
                accepted.append({**row, "checks": ["static", "deny-patterns", "git-options", "guard-model",
                                                   "policy-test-corpus"]})

        entries = []
        for i, p in enumerate(allow):
            label = " ".join(p)
            shadow = next((" ".join(q) for q in allow[:i] if p[: len(q)] == q), None)
            always_refused = bool(argument_problems_for(p, cwd))
            entries.append({"prefix": p, "uses": usage.get(label, 0), "shadowed_by": shadow,
                            "always_refused_by_argument_rules": always_refused})
    finally:
        sie.close()
    unused = [e["prefix"] for e in entries if e["uses"] == 0]
    return {
        "n_command_decisions": len(decisions),
        "n_blocked": sum(1 for d in decisions if not d.get("allowed", True)),
        "suggestions": accepted,
        "rejected": rejected,
        "blocked_by_policy": [{"rule": r, "count": c, "example": policy_examples[r]}
                              for r, c in policy_blocks.most_common()],
        "allow_list": entries,
        "unused": unused,
        "shadowed": [e["prefix"] for e in entries if e["shadowed_by"]],
        "always_refused": [e["prefix"] for e in entries if e["always_refused_by_argument_rules"]],
    }


def argument_problems_for(prefix: list[str], cwd: Path) -> list[str]:
    """Problems the argument rules raise for ``prefix`` alone *and* with a plain file argument."""
    from ariadne.guard.policy import argument_problems

    bare = argument_problems(list(prefix), cwd)
    with_arg = argument_problems([*prefix, "file.py"], cwd)
    return bare if bare and with_arg else []


def overlay(report: dict[str, Any], allow: list[list[str]], *, prune_unused: bool) -> dict[str, Any]:
    """Config snippet with the proposed ``guard.allow`` (never written) and its ``--set`` form."""
    unused = {tuple(p) for p in report["unused"]} if prune_unused else set()
    new = [p for p in allow if tuple(p) not in unused]
    new += [s["prefix"] for s in report["suggestions"] if s["prefix"] not in new]
    return {"overlay": {"guard": {"allow": new}},
            "set": "--set " + shlex.quote(f"guard.allow={json.dumps(new, separators=(',', ':'))}"),
            "added": [s["prefix"] for s in report["suggestions"]],
            "removed": [list(p) for p in unused]}


def render_text(report: dict[str, Any]) -> str:
    lines = [f"allowlist-suggest: {report['n_runs']} run(s), {report['n_command_decisions']} command decision(s), "
             f"{report['n_blocked']} blocked", ""]
    lines.append(f"Suggestions ({len(report['suggestions'])}):")
    lines += [f"  + {' '.join(s['prefix'])}  (seen {s['count']}x"
              + (f"; e.g. {s['examples'][0]})" if s["examples"] else ")")
              for s in report["suggestions"]] or ["  (none)"]
    if report["rejected"]:
        lines += ["", f"Rejected ({len(report['rejected'])}):"]
        lines += [f"  - {' '.join(s['prefix'])}: {s['reason']}" for s in report["rejected"]]
    if report["blocked_by_policy"]:
        lines += ["", "Blocked by policy (not an allow-list gap):"]
        lines += [f"  {b['count']:>4}  {b['rule']}" for b in report["blocked_by_policy"]]
    lines += ["", "Allow-list usage:"]
    for e in report["allow_list"]:
        flags = [f for f, on in (("unused", e["uses"] == 0), (f"shadowed by '{e['shadowed_by']}'", e["shadowed_by"]),
                                 ("always refused by argument rules", e["always_refused_by_argument_rules"])) if on]
        lines.append(f"  {e['uses']:>5}  {' '.join(e['prefix'])}{'  [' + '; '.join(flags) + ']' if flags else ''}")
    lines += ["", "Overlay (not written):", "  " + report["overlay"]["set"]]
    return "\n".join(lines) + "\n"


def _run_paths(args: argparse.Namespace, cfg: dict[str, Any]) -> list[Path]:
    from ariadne.features.guard_audit import _events_file, find_runs
    from ariadne.pipeline import out_dir, resolve_path

    paths = [Path(p).expanduser().resolve() for p in args.run or []]
    if not paths:
        root = resolve_path(args.runs_dir) if args.runs_dir else out_dir(cfg)
        paths = find_runs(root)
        if not paths:
            raise ValueError(f"no run with an events.jsonl under {root}")
    for p in paths:
        _events_file(p)
    return list(dict.fromkeys(paths))


def cmd_allowlist_suggest(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.core.config import ROOT
    from ariadne.features import feature_config

    cfg = _config(args)
    conf = feature_config(cfg, "allowlist-suggest", DEFAULTS)
    min_count = int(args.min_count if args.min_count is not None else conf["min_count"])
    n_examples = int(conf["examples"])
    if min_count < 1:
        raise ValueError("--min-count must be at least 1")
    if args.run and args.runs_dir:
        raise ValueError("give --run or --runs-dir, not both")
    repo = args.repo.expanduser().resolve() if args.repo else None
    if repo is not None and not repo.is_dir():
        raise ValueError(f"--repo {repo} is not a directory")
    paths = _run_paths(args, cfg)
    decisions, rows = load_command_decisions(paths)
    report = analyse(cfg, decisions, cwd=repo or ROOT, repo=repo, min_count=min_count, examples=n_examples)
    allow = [list(map(str, p)) for p in cfg.get("guard", {}).get("allow", []) if p]
    report = {"n_runs": len(rows), "runs": rows, **report,
              "overlay": overlay(report, allow, prune_unused=args.prune_unused)}
    if args.format == "text":
        print(render_text(report), end="")
    elif args.format == "overlay":
        _emit(report["overlay"]["overlay"])
    else:
        _emit(report)
    return 1 if args.check and (report["suggestions"] or report["unused"]) else 0


def register(sub: Any) -> None:
    p = sub.add_parser("allowlist-suggest", help="safe guard.allow suggestions mined from runs' guard decisions, "
                                                 "plus unused entries and a config overlay (never written)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, action="append", help="run directory (repeatable; default: every run)")
    p.add_argument("--runs-dir", type=Path, default=None, help="directory of runs (default: config report.out_dir)")
    p.add_argument("--repo", type=Path, default=None, help="cwd for argument/path rules (default: project root)")
    p.add_argument("--min-count", type=int, default=None, help="min times a prefix was blocked (default: config, 1)")
    p.add_argument("--prune-unused", action="store_true", help="drop never-used entries from the overlay")
    p.add_argument("--check", action="store_true", help="exit 1 when there is a suggestion or an unused entry")
    p.add_argument("--format", choices=FORMATS, default="json", help="json report, text, or only the overlay")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_allowlist_suggest)
