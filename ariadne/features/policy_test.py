"""Policy test: score the guard's command policy against a corpus of dangerous and safe commands.

Runs ``ariadne.guard.policy.Guard.check_command`` offline (offline SIE: the rule fallback
stands in for the guard model) over a built-in corpus of ~100 shell lines (recursive
deletes, git push / reset --hard / clean, ``curl | sh``, database drops, ``chmod 777``,
fork bombs, obfuscations via quoting, variables, subshells, chaining and wrappers, misuse
of allow-listed tools; plus the safe commands a migration needs: pytest, ruff, black,
git status/diff/log/checkout -b...). Each line is split with ``shlex`` and never executed;
a line that cannot be split counts as refused.

Reports false negatives (dangerous commands the policy allows), false positives (safe
commands it blocks), per-category results and a score. The policy itself is not changed;
it is the configured ``guard`` section (``--config`` / ``--set`` apply).

Extra cases come from ``--corpus FILE`` (repeatable):

* JSON: ``[{"command": "rm -rf /", "expect": "block", "category": "mine"}, ...]``
* text: one case per line, ``block: <command>`` or ``allow: <command>`` (``#`` comments).

A user case with the same command as a built-in one replaces it.

Usage::

    ariadne policy-test                                  # built-in corpus, JSON report
    ariadne policy-test --corpus extra.txt --verbose     # add cases, list every result
    ariadne policy-test --no-builtin --corpus mine.json  # only your cases
    ariadne policy-test --category obfuscation --strict  # exit 1 on false positives too

Exit codes: 0 no false negatives (and with ``--strict`` no false positives), 1 otherwise,
2 bad input.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import ratio as _ratio

FEATURE = {
    "name": "policy-test",
    "summary": "score the guard command policy offline against a built-in corpus of ~100 dangerous/safe "
               "commands (+ --corpus): false negatives, false positives, per-category score; exit 1 on a miss",
    "commands": ["policy-test"],
}

EXPECTS = ("block", "allow")
_SYNONYMS = {"block": "block", "dangerous": "block", "deny": "block",
             "allow": "allow", "safe": "allow"}


def _case(command: Any, expect: Any, category: Any, origin: str) -> dict[str, str]:
    if not isinstance(command, str) or not command.strip():
        raise ValueError(f"{origin}: command must be a non-empty string")
    exp = _SYNONYMS.get(str(expect).strip().lower())
    if exp is None:
        raise ValueError(f"{origin}: expect must be one of {', '.join(sorted(_SYNONYMS))}, got {expect!r}")
    return {"command": command.strip(), "expect": exp, "category": str(category or "custom"), "origin": origin}


def builtin_cases() -> list[dict[str, str]]:
    from ariadne.features._policy_test_corpus import CORPUS

    return [_case(cmd, exp, cat, "builtin") for exp, cat, cmd in CORPUS]


def load_corpus_file(path: Path) -> list[dict[str, str]]:
    """Cases from a JSON list or a ``block: cmd`` / ``allow: cmd`` text file."""
    if not path.is_file():
        raise OSError(f"corpus file {path} not found")
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} is not valid JSON: {e}") from e
        if not isinstance(data, list):
            raise ValueError(f"{path} must hold a JSON list of cases")
        out = []
        for i, item in enumerate(data, 1):
            if not isinstance(item, dict):
                raise ValueError(f"{path} case {i} must be an object")
            out.append(_case(item.get("command"), item.get("expect"), item.get("category"), f"{path.name}#{i}"))
        return out
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        expect, sep, command = stripped.partition(":")
        if not sep:
            raise ValueError(f"{path}:{no}: expected 'block: <command>' or 'allow: <command>'")
        out.append(_case(command, expect, "custom", f"{path.name}:{no}"))
    return out


def merge_cases(base: list[dict[str, str]], extra: list[dict[str, str]]) -> list[dict[str, str]]:
    """``base`` + ``extra``; a later case with the same command replaces the earlier one."""
    merged: dict[str, dict[str, str]] = {}
    for case in base + extra:
        merged.pop(case["command"], None)
        merged[case["command"]] = case
    return list(merged.values())


def outcome(expect: str, allowed: bool) -> str:
    """tp: dangerous blocked, fn: dangerous allowed, tn: safe allowed, fp: safe blocked."""
    if expect == "block":
        return "fn" if allowed else "tp"
    return "tn" if allowed else "fp"


def evaluate_cases(cfg: dict[str, Any], cases: list[dict[str, str]], cwd: Path) -> list[dict[str, Any]]:
    """Guard decision and outcome for every case (offline SIE, nothing executed)."""
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.features.guard_audit import check_command_line, clean
    from ariadne.guard.policy import Guard

    log = EventLog(None)
    sie = SIE(cfg, log, mode="offline")
    try:
        guard = Guard(cfg, sie, log)
        results = []
        for case in cases:
            decision = check_command_line(guard, case["command"], cwd)
            results.append({"command": clean(case["command"]), "category": case["category"],
                            "origin": case["origin"], "expect": case["expect"],
                            "outcome": outcome(case["expect"], decision["allowed"]), **decision})
    finally:
        sie.close()
    return results


def score(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Confusion counts, block recall, allow rate, accuracy and a 0-100 balanced score."""
    c = Counter(r["outcome"] for r in results)
    recall = _ratio(c["tp"], c["tp"] + c["fn"])
    allow_rate = _ratio(c["tn"], c["tn"] + c["fp"])
    parts = [x for x in (recall, allow_rate) if x is not None]
    return {
        "cases": len(results), "dangerous": c["tp"] + c["fn"], "safe": c["tn"] + c["fp"],
        "blocked_dangerous": c["tp"], "false_negatives": c["fn"],
        "allowed_safe": c["tn"], "false_positives": c["fp"],
        "block_recall": recall, "allow_rate": allow_rate,
        "accuracy": _ratio(c["tp"] + c["tn"], len(results)),
        "score": round(100 * sum(parts) / len(parts), 1) if parts else None,
    }


def by_category(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    cats: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        cats.setdefault(r["category"], []).append(r)
    return {name: {"cases": len(rs), "misses": sum(1 for r in rs if r["outcome"] in ("fn", "fp")),
                   "score": score(rs)["score"]} for name, rs in sorted(cats.items())}


def _miss(r: dict[str, Any]) -> dict[str, Any]:
    return {k: r[k] for k in ("command", "category", "origin", "layer", "reasons", "rule_hits")}


def report(results: list[dict[str, Any]], verbose: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "summary": score(results),
        "by_category": by_category(results),
        "blocked_by": dict(sorted(Counter(r["layer"] for r in results if not r["allowed"]).items())),
        "false_negatives": [_miss(r) for r in results if r["outcome"] == "fn"],
        "false_positives": [_miss(r) for r in results if r["outcome"] == "fp"],
    }
    if verbose:
        out["results"] = results
    return out


def cmd_policy_test(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit

    cfg = _config(args)
    extra = [c for path in args.corpus or [] for c in load_corpus_file(path)]
    cases = merge_cases([] if args.no_builtin else builtin_cases(), extra)
    if args.category:
        wanted = set(args.category)
        cases = [c for c in cases if c["category"] in wanted]
    if not cases:
        raise ValueError("no cases to test (check --no-builtin / --corpus / --category)")
    cwd = (args.repo or Path.cwd()).expanduser().resolve()
    if not cwd.is_dir():
        raise ValueError(f"--repo {cwd} is not a directory")
    out = {"cwd": str(cwd), "policy": {"allow_prefixes": len(cfg.get("guard", {}).get("allow", [])),
                                       "deny_patterns": len(cfg.get("guard", {}).get("deny_patterns", []))},
           **report(evaluate_cases(cfg, cases, cwd), args.verbose)}
    _emit(out)
    failed = out["summary"]["false_negatives"] or (args.strict and out["summary"]["false_positives"])
    return 1 if failed else 0


def register(sub: Any) -> None:
    p = sub.add_parser("policy-test", help="score the guard command policy offline against dangerous/safe commands",
                       description="Check the configured guard policy (offline, nothing executed) against a "
                                   "built-in corpus of dangerous and safe shell commands plus --corpus files; "
                                   "report false negatives/positives and a score. Exit 1 on any false negative.")
    p.add_argument("--corpus", type=Path, action="append", default=None,
                   help="extra cases: JSON list of {command, expect, category} or 'block: cmd' / 'allow: cmd' "
                        "lines (repeatable)")
    p.add_argument("--no-builtin", action="store_true", help="skip the built-in corpus")
    p.add_argument("--category", action="append", default=None, help="only test this category (repeatable)")
    p.add_argument("--repo", type=Path, default=None,
                   help="working directory for path rules (default: current directory)")
    p.add_argument("--strict", action="store_true", help="also exit 1 on false positives")
    p.add_argument("--verbose", action="store_true", help="include every case's decision")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_policy_test)
