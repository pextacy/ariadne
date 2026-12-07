"""Guard explain: step by step, how the guard policy decides on one command (or outgoing text).

Usage::

    ariadne guard-explain "git status --porcelain"                 # JSON explanation, exit 0 = allowed
    ariadne guard-explain "rm -rf build" --format text             # numbered steps, the deciding rule
    ariadne guard-explain "python -m pytest -q tests" --repo workspace/targets/simple-salesforce
    ariadne guard-explain --text "deploy key: sk-ant-..." --format text   # outgoing message
    ariadne guard-explain "black ." --set 'guard.allow=[["black"]]'      # try a policy change

A command line is split like a shell (never executed) and walked through the same layers, in
the same order, as ``Guard.check_command``:

1. **argv shape**      non-empty list of strings without NUL bytes;
2. **deny patterns**   every ``guard.deny_patterns`` regex against the joined command;
3. **git options**     ``--output``/``--ext-diff``/``--textconv`` on a git command;
4. **normalisation**   ``argv[0]`` mapped to the ``python`` allow-list entry when it is a trusted
                       interpreter (``Guard._normalise_program``);
5. **allow-list**      the first ``guard.allow`` argv prefix the normalised command starts with
                       (plus near misses that share the program name);
6. **guard model**     the offline SIE guard rules (score vs ``guard_model_threshold``);
7. **arguments**       per-tool argument/path rules (``argument_problems``: pytest options,
                       ruff/black/pytest paths outside the cwd, git subcommand arguments).

Outgoing text (``--text``) goes through ``Guard.check_message``: secret detection (kinds and
match counts, never the secrets) and then the guard model.

Each step calls the guard's own functions (nothing is reimplemented); steps after the deciding
one are still shown but marked ``reached: false``. Finally the real ``Guard`` decides on the same
input and the explanation's verdict (allowed + deciding policy) must equal it: a mismatch is an
error (exit 2). The SIE is always offline here: no network. Everything echoed is redacted.

Exit codes: 0 allowed, 1 blocked, 2 bad input or an explanation that disagrees with the guard.
Config (``features.guard-explain``, optional): ``near_misses`` (max near-miss prefixes shown).
"""
from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any

from ariadne.features._shared import redact_str as _r

FEATURE = {
    "name": "guard-explain",
    "summary": "explain step by step how the guard decides on one command or outgoing text (deny patterns, "
               "normalisation, allow-list, guard model, argument rules, secrets) and the rule that decided",
    "commands": ["guard-explain"],
}

DEFAULTS: dict[str, Any] = {"near_misses": 5}
FORMATS = ("json", "text")
_MARK = {"pass": "PASS", "fail": "FAIL", "info": "INFO", "skip": "SKIP"}


def _step(name: str, status: str, detail: str, **evidence: Any) -> dict[str, Any]:
    return {"step": name, "status": status, "detail": detail, "evidence": evidence, "reached": True}


def _offline_guard(cfg: dict[str, Any], repo: Path | None) -> tuple[Any, Any]:
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    log = EventLog(None)
    sie = SIE(cfg, log, mode="offline")
    return Guard(cfg, sie, log, repo=repo), sie


def _model_step(guard: Any, text: str, kind: str) -> tuple[dict[str, Any], bool, str, float]:
    unsafe, score, cats, policy = guard._model_check(text, kind)
    detail = (f"guard model ({policy}) score {score:.2f} {'>=' if unsafe else '<'} threshold {guard.threshold}"
              + (f": {', '.join(cats)}" if cats else ""))
    return (_step("guard-model", "fail" if unsafe else "pass", detail, score=score, threshold=guard.threshold,
                  categories=cats, policy=policy), unsafe, policy, score)


def _mark_unreached(steps: list[dict[str, Any]]) -> None:
    decided = False
    for s in steps:
        if decided:
            s["reached"] = False
        elif s["status"] == "fail":
            decided = True


def explain_command(cfg: dict[str, Any], argv: list[str], *, cwd: Path | None = None,
                    repo: Path | None = None, near_misses: int = DEFAULTS["near_misses"]) -> dict[str, Any]:
    """Every policy step for ``argv``; ``predicted`` is the verdict of the first failing step."""
    from ariadne.guard.policy import _GIT_DENIED_OPTION_RE, argument_problems, find_secrets

    guard, sie = _offline_guard(cfg, repo)
    try:
        steps: list[dict[str, Any]] = []
        predicted: dict[str, Any] | None = None

        def decide(allowed: bool, policy: str, step: str, rule: str) -> None:
            nonlocal predicted
            if predicted is None:
                predicted = {"allowed": allowed, "policy": policy, "step": step, "rule": rule}

        shape_ok = bool(argv) and all(isinstance(a, str) for a in argv)
        nul = shape_ok and any("\x00" in a for a in argv)
        if not shape_ok or nul:
            why = "argv contains a NUL byte" if nul else "argv must be a non-empty list of strings"
            steps.append(_step("argv-shape", "fail", why, n_args=len(argv)))
            decide(False, "allow-list", "argv-shape", "argv-shape")
        else:
            steps.append(_step("argv-shape", "pass", f"{len(argv)} argument(s), shell=False", argv=[_r(a) for a in argv]))
        joined = " ".join(a for a in argv if isinstance(a, str))

        hits = [p.pattern for p in guard.deny if p.search(joined)]
        steps.append(_step("deny-patterns", "fail" if hits else "pass",
                           f"matches {len(hits)} of {len(guard.deny)} deny pattern(s)" if hits
                           else f"none of {len(guard.deny)} deny pattern(s) match",
                           matched=hits, checked=len(guard.deny)))
        if hits:
            decide(False, "deny-pattern", "deny-patterns", f"deny-pattern:{hits[0]}")

        if argv and shape_ok and Path(argv[0]).name == "git":
            bad = [a for a in argv[1:] if _GIT_DENIED_OPTION_RE.match(a)]
            steps.append(_step("git-options", "fail" if bad else "pass",
                               f"git option(s) {', '.join(bad)} can write files or run programs" if bad
                               else "no file-writing / program-running git options", denied=bad))
            if bad:
                decide(False, "deny-pattern", "git-options", f"git-option:{bad[0]}")
        else:
            steps.append(_step("git-options", "skip", "not a git command"))

        where = Path(cwd) if cwd is not None else (guard.repo or Path.cwd())
        norm = list(argv)
        if shape_ok and not nul:
            norm = [guard._normalise_program(argv[0], where), *argv[1:]]
            changed = norm[0] != argv[0]
            steps.append(_step("normalisation", "info",
                               f"{_r(repr(argv[0]))} -> {_r(repr(norm[0]))} (trusted interpreter)" if changed
                               else f"{_r(repr(argv[0]))} kept as is", original=_r(argv[0]), normalised=_r(norm[0]),
                               cwd=_r(where)))
        else:
            steps.append(_step("normalisation", "skip", "argv is malformed"))

        prefix = next((p for p in guard.allow if norm[: len(p)] == p), None) if shape_ok and not nul else None
        near = [" ".join(p) for p in guard.allow if norm and p[:1] == norm[:1] and p != prefix][:near_misses]
        steps.append(_step("allow-list", "pass" if prefix else "fail",
                           f"matches allow-list prefix {' '.join(prefix)!r}" if prefix
                           else f"{_r(norm[0]) if norm else ''!r} command is not on the allow-list "
                                f"({len(guard.allow)} prefix(es) checked)",
                           prefix=prefix, near_misses=near, checked=len(guard.allow)))
        if prefix is None:
            decide(False, "allow-list", "allow-list", f"not-allow-listed:{_r(norm[0]) if norm else ''}")

        model, unsafe, mpolicy, _ = _model_step(guard, joined, "command")
        steps.append(model)
        if unsafe:
            decide(False, mpolicy, "guard-model", "model:" + ",".join(model["evidence"]["categories"] or ["unsafe"]))

        if shape_ok and not nul and prefix is not None:
            problems = argument_problems(norm, where)
            steps.append(_step("arguments", "fail" if problems else "pass",
                               "; ".join(_r(p) for p in problems) if problems else "per-tool argument rules pass",
                               problems=[_r(p) for p in problems]))
            if problems:
                from ariadne.features.guard_audit import rule_hits

                decide(False, "deny-pattern", "arguments", (rule_hits(problems) or ["argument-rule"])[0])
        else:
            steps.append(_step("arguments", "skip", "only checked for allow-listed commands"))

        secrets = sorted({k for k, _, _ in find_secrets(joined)})
        steps.append(_step("secrets", "info", f"secret-like value(s) {', '.join(secrets)} are redacted in the "
                           "decision log (not a deciding layer for commands)" if secrets
                           else "no secrets in the command line", kinds=secrets))
        decide(True, mpolicy, "allowed", f"allow-list:{' '.join(prefix or [])}")
        _mark_unreached(steps)
        real = _offline_guard(cfg, repo)
        try:
            decision = real[0].check_command(list(argv), where)
        finally:
            real[1].close()
    finally:
        sie.close()
    return _finish("command", _r(joined), steps, predicted, decision)


def explain_message(cfg: dict[str, Any], text: str) -> dict[str, Any]:
    """Secret detection then guard model for outgoing ``text``."""
    from ariadne.guard.policy import find_secrets

    guard, sie = _offline_guard(cfg, None)
    try:
        steps: list[dict[str, Any]] = []
        predicted: dict[str, Any] | None = None
        spans = find_secrets(text)
        kinds: dict[str, int] = {}
        for k, _, _ in spans:
            kinds[k] = kinds.get(k, 0) + 1
        positions = [{"kind": k, "start": s, "end": e} for k, s, e in sorted(spans, key=lambda x: x[1])]
        steps.append(_step("secrets", "fail" if spans else "pass",
                           "contains " + ", ".join(f"{k} x{n}" for k, n in sorted(kinds.items())) if spans
                           else "no secrets found", kinds=dict(sorted(kinds.items())), spans=positions))
        if spans:
            predicted = {"allowed": False, "policy": "deny-pattern", "step": "secrets",
                         "rule": f"secret:{sorted(kinds)[0]}"}
        model, unsafe, mpolicy, _ = _model_step(guard, text, "message")
        steps.append(model)
        if predicted is None and unsafe:
            predicted = {"allowed": False, "policy": mpolicy, "step": "guard-model",
                         "rule": "model:" + ",".join(model["evidence"]["categories"] or ["unsafe"])}
        if predicted is None:
            predicted = {"allowed": True, "policy": mpolicy, "step": "allowed", "rule": "message-clean"}
        _mark_unreached(steps)
        real, rsie = _offline_guard(cfg, None)
        try:
            decision = real.check_message(text)
        finally:
            rsie.close()
    finally:
        sie.close()
    return _finish("message", _r(text), steps, predicted, decision)


def _finish(kind: str, subject: str, steps: list[dict[str, Any]], predicted: dict[str, Any] | None,
            decision: Any) -> dict[str, Any]:
    assert predicted is not None
    real = {"allowed": decision.allowed, "policy": decision.policy, "reasons": [_r(r) for r in decision.reasons],
            "model_score": decision.model_score}
    consistent = predicted["allowed"] == decision.allowed and predicted["policy"] == decision.policy
    return {"kind": kind, "subject": subject, "sie_mode": "offline", "steps": steps,
            "verdict": "allowed" if predicted["allowed"] else "blocked", "decided_by": predicted,
            "guard": real, "consistent": consistent}


def render_text(ex: dict[str, Any]) -> str:
    lines = [f"guard-explain ({ex['kind']}): {ex['subject']}", ""]
    for i, s in enumerate(ex["steps"], 1):
        tag = _MARK.get(s["status"], s["status"].upper()) if s["reached"] else "----"
        lines.append(f"{i}. [{tag}] {s['step']:<14} {s['detail']}")
        near = s["evidence"].get("near_misses")
        if near and s["status"] == "fail":
            lines.append(f"   {'':<21}near misses: {', '.join(near)}")
    d = ex["decided_by"]
    lines += ["", f"verdict: {ex['verdict'].upper()} (step {d['step']}, rule {d['rule']}, policy {d['policy']})",
              f"guard:   {'allowed' if ex['guard']['allowed'] else 'blocked'} - {'; '.join(ex['guard']['reasons'])}",
              f"consistent with Guard: {'yes' if ex['consistent'] else 'NO'}"]
    return "\n".join(lines) + "\n"


def cmd_guard_explain(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    conf = feature_config(cfg, "guard-explain", DEFAULTS)
    near = int(conf["near_misses"])
    if (args.command is None) == (args.text is None):
        raise ValueError("give exactly one of COMMAND or --text TEXT")
    if args.text is not None:
        if not args.text.strip():
            raise ValueError("--text must not be empty")
        ex = explain_message(cfg, args.text)
    else:
        try:
            argv = shlex.split(args.command)
        except ValueError as e:
            raise ValueError(f"cannot split command {_r(args.command)!r}: {e}") from e
        if not argv:
            raise ValueError("empty command")
        repo = args.repo.expanduser().resolve() if args.repo else None
        if repo is not None and not repo.is_dir():
            raise ValueError(f"--repo {repo} is not a directory")
        cwd = args.cwd.expanduser().resolve() if args.cwd else None
        ex = explain_command(cfg, argv, cwd=cwd, repo=repo, near_misses=near)
    if args.format == "text":
        print(render_text(ex), end="")
    else:
        _emit(ex)
    if not ex["consistent"]:
        raise RuntimeError(f"explanation ({json.dumps(ex['decided_by'])}) disagrees with the guard "
                           f"({ex['guard']['allowed']}, {ex['guard']['policy']})")
    return 0 if ex["guard"]["allowed"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("guard-explain", help="explain step by step how the guard decides on a command (or --text)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default=None, help="the command line (split like a shell, never executed)")
    p.add_argument("--text", default=None, help="explain this outgoing message instead of a command")
    p.add_argument("--repo", type=Path, default=None, help="pin the target repo (default cwd for path rules)")
    p.add_argument("--cwd", type=Path, default=None, help="working directory for path rules (default: --repo or .)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_guard_explain)
