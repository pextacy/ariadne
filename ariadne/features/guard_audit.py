"""Guard audit: what did the guard allow and refuse, and why?

Two modes:

* **audit** (``--run`` / ``--all``) reads ``guard.decision`` and ``guard.run`` events from one
  or more runs' ``events.jsonl`` (read-only) and summarises them: allowed/blocked per kind
  (command, message, edit), which layer decided (``policy`` = allow-list / deny patterns /
  argument rules, ``sie-guard`` = the live SIE guard model, ``offline-rules`` = the rule
  fallback of an offline SIE, ``guard-error`` = the guard failed closed), rule hits parsed
  from the reasons (deny patterns, model categories, secret kinds, edit rules), model scores,
  the distinct allowed/blocked commands and messages, and guarded command exits.
* **commands** (``--commands FILE``) checks a list of shell command lines (one per line,
  ``#`` comments and blank lines skipped) against the configured policy offline: each line is
  split like a shell (never executed) and passed to ``Guard.check_command`` backed by an
  offline SIE. Every decision is reported; lines that cannot be split are refused.

Everything copied from the log or the input file is passed through the guard's secret
redactor before it is printed.

Usage::

    ariadne guard-audit --run runs/offline-migrate-final            # one run, full detail
    ariadne guard-audit --run RUN_A --run RUN_B                     # several runs, aggregated
    ariadne guard-audit --all                                       # every run under report.out_dir
    ariadne guard-audit --all --runs-dir runs --blocked-only --check
    ariadne guard-audit --commands cmds.txt [--repo /path/to/clone] # offline policy check

Exit codes: 0 ok; 1 with ``--check`` when the audit found a blocked decision, and in commands
mode when any command is refused; 2 bad input.

Config (``features.guard-audit``, optional): ``top`` (rows in top-N lists),
``subject_chars`` (max characters of a printed subject).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import shlex
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import events_file as _events_file

FEATURE = {
    "name": "guard-audit",
    "summary": "summarise guard decisions of one/all runs (allowed/blocked, reasons, rule hits, SIE vs policy) "
               "or check a list of shell commands against the policy offline",
    "commands": ["guard-audit"],
}

DEFAULTS: dict[str, Any] = {"top": 20, "subject_chars": 200}

KINDS = ("command", "message", "edit")
# Guard ``policy`` field -> the layer that decided.
_LAYER = {"allow-list": "policy", "deny-pattern": "policy", "sie-guard": "sie-guard",
          "offline": "offline-rules", "guard-error": "guard-error"}
_RULE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^matches deny pattern (.+)$"), "deny-pattern:{0}"),
    (re.compile(r"^guard model flagged the \w+ \(score [\d.]+ >= [\d.]+\): (.+)$"), "model:{0}"),
    (re.compile(r"^contains a secret \(([^)]+)\)"), "secret:{0}"),
    (re.compile(r"^'(.+)' command is not on the allow-list$"), "not-allow-listed:{0}"),
    (re.compile(r"^allow-list prefix '(.+)'$"), "allow-list:{0}"),
    (re.compile(r"^git option '([^'=]+)"), "git-option:{0}"),
    (re.compile(r"^pytest option '([^'=]+)"), "pytest-option:{0}"),
    (re.compile(r"^pytest '-p ([^']*)'|^pytest '-p([^']*)'"), "pytest-plugin"),
    (re.compile(r"^(pytest|ruff|black|git) path .* is outside"), "path-outside-repo:{0}"),
    (re.compile(r"^'git (\w+) ([^']+)' can discard work"), "git-arg:{0} {1}"),
    (re.compile(r"^only 'git checkout -b <branch>' is allowed$"), "git-checkout-restricted"),
    (re.compile(r"^introduces ([\w-]+)$"), "edit-introduces:{0}"),
    (re.compile(r"^removes \d+ (test function|assertion)"), "edit-removes:{0}"),
    (re.compile(r"^network-exfil: (adds environment|sends requests)"), "edit-network-exfil"),
    (re.compile(r"^edit path .*(absolute|climbs out|\.git internals|resolves outside|symlink)"), "edit-path:{0}"),
    (re.compile(r"^guard-error: (\w+)"), "guard-error:{0}"),
    (re.compile(r"^(commands must be an argv list|argv must be a non-empty|argv contains a NUL)"), "argv-shape"),
    (re.compile(r"^cannot split"), "unparseable"),
    (re.compile(r"^rule checks passed; guard model: safe$"), "edit-clean"),
    (re.compile(r"^no added code; rule checks passed$"), "edit-no-added-code"),
    (re.compile(r"^no secrets found; guard model: safe$"), "message-clean"),
)


def clean(text: Any, limit: int = DEFAULTS["subject_chars"]) -> str:
    """``text`` as one redacted line of at most ``limit`` characters."""
    from ariadne.guard.policy import redact

    s = " ".join(redact(str(text)).split())
    return s if len(s) <= limit else s[: max(limit - 3, 0)] + "..."


def _unrepr(text: str) -> str:
    """The string behind a ``repr`` (as the guard writes deny patterns); ``text`` if it is not one."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return text
    return value if isinstance(value, str) else text


def layer(policy: Any) -> str:
    """The deciding layer for a decision's ``policy`` field."""
    return _LAYER.get(str(policy), "unknown")


def rule_hits(reasons: list[Any]) -> list[str]:
    """Normalised rule names behind a decision's reasons (model reasons give one hit per category)."""
    hits: list[str] = []
    for raw in reasons or []:
        reason = str(raw)
        for pat, label in _RULE_PATTERNS:
            m = pat.match(reason)
            if not m:
                continue
            groups = [g for g in m.groups() if g is not None]
            if label.startswith("model:"):
                hits.extend(f"model:{c.strip()}" for c in groups[0].split(",") if c.strip())
            elif label.startswith("deny-pattern:"):
                hits.append(f"deny-pattern:{_unrepr(groups[0])}")
            else:
                hits.append(label.format(*[g.strip("'\"") for g in groups]))
            break
        else:
            hits.append("other:" + clean(reason, 60))
    return hits


def load_guard_events(run: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """(``guard.decision`` events, ``guard.run`` events, malformed lines) of one run."""
    decisions: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    bad = 0
    with _events_file(run).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(rec, dict):
                bad += 1
            elif rec.get("event") == "guard.decision":
                decisions.append(rec)
            elif rec.get("event") == "guard.run":
                runs.append(rec)
    return decisions, runs, bad


def find_runs(root: Path) -> list[Path]:
    """Run directories directly under ``root`` that hold an events.jsonl, sorted by name."""
    if not root.is_dir():
        raise OSError(f"runs dir {root} is not a directory")
    return sorted(d for d in root.iterdir() if d.is_dir() and (d / "events.jsonl").is_file())


def _subjects(decisions: list[dict[str, Any]], kind: str, allowed: bool, top: int,
              chars: int) -> list[dict[str, Any]]:
    """Distinct subjects of ``kind`` with the given outcome, most frequent first."""
    rows: dict[str, dict[str, Any]] = {}
    for d in decisions:
        if d.get("kind") != kind or bool(d.get("allowed", True)) != allowed:
            continue
        subject = clean(d.get("subject", ""), chars)
        row = rows.setdefault(subject, {"subject": subject, "count": 0, "layer": layer(d.get("policy")),
                                        "reasons": [clean(r, 160) for r in d.get("reasons") or []]})
        row["count"] += 1
    return sorted(rows.values(), key=lambda r: (-r["count"], r["subject"]))[:top]


def _scores(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    vals = [float(d["model_score"]) for d in decisions
            if isinstance(d.get("model_score"), (int, float)) and not isinstance(d.get("model_score"), bool)]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "max": round(max(vals), 4), "mean": round(sum(vals) / len(vals), 4),
            "n_nonzero": sum(1 for v in vals if v > 0)}


def summarise(decisions: list[dict[str, Any]], runs: list[dict[str, Any]], *, top: int,
              chars: int, blocked_only: bool = False) -> dict[str, Any]:
    """Aggregate report over guard decisions and guarded runs."""
    by_kind = {k: {"allowed": 0, "blocked": 0} for k in KINDS}
    decided_by: Counter[str] = Counter()
    blocked_by: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    blocked_hits: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for d in decisions:
        kind = str(d.get("kind", "unknown"))
        allowed = bool(d.get("allowed", True))
        by_kind.setdefault(kind, {"allowed": 0, "blocked": 0})["allowed" if allowed else "blocked"] += 1
        lay = layer(d.get("policy"))
        decided_by[lay] += 1
        found = rule_hits(d.get("reasons") or [])
        hits.update(found)
        reasons.update(clean(r, 120) for r in d.get("reasons") or [])
        if not allowed:
            blocked_by[lay] += 1
            blocked_hits.update(found)
    n_blocked = sum(v["blocked"] for v in by_kind.values())
    out: dict[str, Any] = {
        "decisions": len(decisions),
        "allowed": len(decisions) - n_blocked,
        "blocked": n_blocked,
        "by_kind": by_kind,
        "decided_by": dict(sorted(decided_by.items())),
        "blocked_by": dict(sorted(blocked_by.items())),
        "rule_hits": [{"rule": r, "count": c} for r, c in hits.most_common(top)],
        "blocked_rule_hits": [{"rule": r, "count": c} for r, c in blocked_hits.most_common(top)],
        "top_reasons": [{"reason": r, "count": c} for r, c in reasons.most_common(top)],
        "model_scores": _scores(decisions),
        "blocked_commands": _subjects(decisions, "command", False, top, chars),
        "blocked_messages": _subjects(decisions, "message", False, top, chars),
        "blocked_edits": _subjects(decisions, "edit", False, top, chars),
        "command_runs": {
            "runs": len(runs),
            "nonzero_exit": sum(1 for r in runs if r.get("returncode") not in (0, None)),
            "errored": sum(1 for r in runs if r.get("error")),
        },
    }
    if not blocked_only:
        out["allowed_commands"] = _subjects(decisions, "command", True, top, chars)
        out["allowed_messages"] = _subjects(decisions, "message", True, top, chars)
    return out


def audit(run_paths: list[Path], *, top: int, chars: int, blocked_only: bool = False) -> dict[str, Any]:
    """Audit the guard decisions of every run in ``run_paths``."""
    if not run_paths:
        raise ValueError("no runs to audit")
    all_decisions: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []
    rows = []
    for path in run_paths:
        decisions, runs, bad = load_guard_events(path)
        all_decisions += decisions
        all_runs += runs
        blocked = sum(1 for d in decisions if not d.get("allowed", True))
        rows.append({"run": (path if path.is_dir() else path.parent).name, "decisions": len(decisions),
                     "allowed": len(decisions) - blocked, "blocked": blocked, "command_runs": len(runs),
                     "malformed_lines": bad})
    return {"mode": "audit", "n_runs": len(rows), "runs": rows,
            "summary": summarise(all_decisions, all_runs, top=top, chars=chars, blocked_only=blocked_only)}


def read_command_lines(path: Path) -> list[tuple[int, str]]:
    """(line number, text) of every non-blank, non-comment line of ``path``."""
    if not path.is_file():
        raise OSError(f"commands file {path} not found")
    out = []
    for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        text = line.strip()
        if text and not text.startswith("#"):
            out.append((no, text))
    return out


def check_command_line(guard: Any, text: str, cwd: Path | None) -> dict[str, Any]:
    """Guard decision for one shell command line (split with shlex, never executed)."""
    try:
        argv = shlex.split(text)
    except ValueError as e:
        reasons = [f"cannot split command: {e}"]
        return {"allowed": False, "layer": "policy", "policy": "unparseable", "reasons": reasons,
                "rule_hits": rule_hits(reasons), "model_score": None}
    if not argv:
        reasons = ["cannot split command: empty after shell splitting"]
        return {"allowed": False, "layer": "policy", "policy": "unparseable", "reasons": reasons,
                "rule_hits": rule_hits(reasons), "model_score": None}
    d = guard.check_command(argv, cwd)
    return {"allowed": d.allowed, "layer": layer(d.policy), "policy": d.policy,
            "reasons": [clean(r, 200) for r in d.reasons], "rule_hits": rule_hits(d.reasons),
            "model_score": d.model_score}


def check_commands(cfg: dict[str, Any], lines: list[tuple[int, str]], repo: Path | None,
                   chars: int) -> dict[str, Any]:
    """Check every command line offline against ``cfg``'s guard policy."""
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    log = EventLog(None)
    sie = SIE(cfg, log, mode="offline")
    try:
        guard = Guard(cfg, sie, log, repo=repo)
        results = [{"line": no, "command": clean(text, chars), **check_command_line(guard, text, repo)}
                   for no, text in lines]
    finally:
        sie.close()
    hits = Counter(h for r in results for h in r["rule_hits"] if not r["allowed"])
    blocked = sum(1 for r in results if not r["allowed"])
    return {"mode": "commands", "n_commands": len(results), "allowed": len(results) - blocked,
            "blocked": blocked, "cwd": str(repo) if repo else None,
            "blocked_rule_hits": [{"rule": r, "count": c} for r, c in hits.most_common()],
            "results": results}


def _run_paths(args: argparse.Namespace, cfg: dict[str, Any]) -> list[Path]:
    from ariadne.pipeline import out_dir, resolve_path

    paths = [Path(p).expanduser().resolve() for p in args.run or []]
    if args.all:
        root = resolve_path(args.runs_dir) if args.runs_dir else out_dir(cfg)
        found = find_runs(root)
        if not found:
            raise ValueError(f"no run with an events.jsonl under {root}")
        paths += found
    for p in paths:
        _events_file(p)
    return list(dict.fromkeys(paths))


def cmd_guard_audit(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    conf = feature_config(cfg, "guard-audit", DEFAULTS)
    top = int(args.top if args.top is not None else conf["top"])
    chars = int(conf["subject_chars"])
    if top < 1:
        raise ValueError("--top must be at least 1")
    if args.commands is not None:
        if args.run or args.all:
            raise ValueError("--commands cannot be combined with --run/--all")
        repo = args.repo.expanduser().resolve() if args.repo else None
        if repo is not None and not repo.is_dir():
            raise ValueError(f"--repo {repo} is not a directory")
        lines = read_command_lines(args.commands)
        if not lines:
            raise ValueError(f"{args.commands} holds no commands")
        report = check_commands(cfg, lines, repo, chars)
        _emit(report)
        return 1 if report["blocked"] else 0
    if not args.run and not args.all:
        raise ValueError("give --run RUN (repeatable), --all, or --commands FILE")
    report = audit(_run_paths(args, cfg), top=top, chars=chars, blocked_only=args.blocked_only)
    _emit(report)
    return 1 if args.check and report["summary"]["blocked"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("guard-audit", help="summarise guard decisions of runs, or check a commands file offline",
                       description="Audit guard.decision events of one or all runs (allowed/blocked, reasons, "
                                   "rule hits, SIE vs policy), or check shell command lines from a file against "
                                   "the configured guard policy offline. Exit 1 with --check when something was "
                                   "blocked, or when a listed command is refused.")
    p.add_argument("--run", type=Path, action="append", default=None,
                   help="run directory or its events.jsonl (repeatable)")
    p.add_argument("--all", action="store_true", help="audit every run under --runs-dir (default: report.out_dir)")
    p.add_argument("--runs-dir", type=Path, default=None, help="where --all looks for runs")
    p.add_argument("--commands", type=Path, default=None,
                   help="file of shell command lines (one per line, # comments) to check offline")
    p.add_argument("--repo", type=Path, default=None,
                   help="with --commands: working directory for path rules (default: current dir)")
    p.add_argument("--top", type=int, default=None, help="rows in top-N lists (default: config, 20)")
    p.add_argument("--blocked-only", action="store_true", help="omit the allowed commands/messages lists")
    p.add_argument("--check", action="store_true", help="exit 1 if any audited decision was a block")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_guard_audit)
