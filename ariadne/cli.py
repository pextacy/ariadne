"""Command line interface: ``ariadne index|search|plan|migrate|eval|guard-check``.

Every subcommand prints JSON on stdout. Exit codes: 0 ok, 1 guard-check refused,
2 bad input or a failed stage.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

from ariadne.core.config import load_config
from ariadne.core.log import EventLog

SIE_MODES = ("auto", "live", "offline")


def _sie_mode(args: argparse.Namespace) -> str | None:
    return "offline" if args.offline else args.mode


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``--set dotted.key=VALUE`` overrides in place; VALUE is JSON, else a plain string.

    Example: ``--set 'act.test_command=["/venv/bin/python","-m","pytest","-q"]'``.
    """
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        parts = [p for p in key.strip().split(".") if p]
        if not sep or not parts:
            raise ValueError(f"--set expects dotted.key=VALUE, got {item!r}")
        try:
            value: Any = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = cfg
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError(f"--set {key}: {part!r} is not a config section")
            node = child
        node[parts[-1]] = value
    return cfg


def _config(args: argparse.Namespace) -> dict[str, Any]:
    return apply_overrides(load_config(args.config), args.set)


def _path(text: str) -> Path:
    """Path argument with ``~`` expanded (the shell does not expand it in ``--repo=~/x``)."""
    return Path(text).expanduser()


def _emit(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _common(p: argparse.ArgumentParser, *, repo: bool = True, spec: bool = True) -> None:
    p.add_argument("--config", type=_path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. --set act.batch_size=3 (VALUE parsed as JSON; repeatable)")
    p.add_argument("--offline", action="store_true", help="force offline fallbacks (no SIE, no Claude)")
    p.add_argument("--mode", choices=SIE_MODES, default=None, help="SIE mode (default: config sie.mode)")
    if repo:
        p.add_argument("--repo", type=_path, required=True, help="path to the target repository clone")
    if spec:
        p.add_argument("--spec", type=_path, required=True, help="MigrationSpec JSON, e.g. specs/requests-to-httpx.json")


def _open(args: argparse.Namespace, log: EventLog) -> tuple[dict[str, Any], Any]:
    from ariadne.core.sie import SIE

    cfg = _config(args)
    return cfg, SIE(cfg, log, mode=_sie_mode(args))


def cmd_index(args: argparse.Namespace) -> int:
    from ariadne.pipeline import index_dir, index_with_fallback

    log = EventLog(None)
    cfg, sie = _open(args, log)
    try:
        store, sie = index_with_fallback(args.repo, cfg, sie, log, mode=_sie_mode(args))
    finally:
        sie.close()
    _emit({"repo": str(args.repo.resolve()), "sie_mode": sie.mode, "store": str(index_dir(args.repo, cfg)),
           **store.stats})
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from ariadne.pipeline import index_with_fallback, load_spec, make_planner, retrieve

    log = EventLog(None)
    spec = load_spec(args.spec)
    cfg, sie = _open(args, log)
    try:
        store, sie = index_with_fallback(args.repo, cfg, sie, log, mode=_sie_mode(args))
        queries = args.query or make_planner(cfg, log, _sie_mode(args)).expand_queries(spec)
        candidates = retrieve(store, sie, spec, queries, cfg, log)
    finally:
        sie.close()
    _emit({
        "sie_mode": sie.mode, "n_queries": len(queries), "n_candidates": len(candidates),
        "candidates": [
            {"chunk": c.chunk_id, "lines": f"{c.start_line}-{c.end_line}", "fused": round(c.fused_score, 4),
             "rerank": None if c.rerank_score is None else round(c.rerank_score, 4),
             "matched": c.matched_queries[:3]}
            for c in candidates[: args.top]
        ],
    })
    return 0


def _run(args: argparse.Namespace, *, dry_run: bool) -> int:
    from ariadne.pipeline import load_spec, new_run_dir, run

    spec = load_spec(args.spec)
    cfg = _config(args)
    run_dir = args.run_dir.resolve() if args.run_dir else new_run_dir(spec, cfg)
    summary = run(args.repo, spec, cfg, run_dir, mode=_sie_mode(args), dry_run=dry_run)
    _emit(summary)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    return _run(args, dry_run=True)


def cmd_migrate(args: argparse.Namespace) -> int:
    return _run(args, dry_run=args.dry_run)


def cmd_eval(args: argparse.Namespace) -> int:
    from ariadne.eval.baseline import frontier_baseline
    from ariadne.extract.extractor import confirm_sites
    from ariadne.pipeline import evaluate, index_with_fallback, load_spec, make_planner, retrieve

    log = EventLog(None)
    spec = load_spec(args.spec)
    cfg, sie = _open(args, log)
    try:
        store, sie = index_with_fallback(args.repo, cfg, sie, log, mode=_sie_mode(args))
        queries = make_planner(cfg, log, _sie_mode(args)).expand_queries(spec)
        candidates = retrieve(store, sie, spec, queries, cfg, log)
        sites = confirm_sites(candidates, store, sie, spec, log)
        result = evaluate(args.repo, spec, candidates, sites, log)
        usage = sie.usage()
        result["baseline"] = frontier_baseline(args.repo, cfg, n_sites=len(sites), events=log.events,
                                               sie_usage=usage, log=log)
    finally:
        sie.close()
    out = {"spec": spec.id, "repo": str(args.repo.resolve()), "sie_mode": sie.mode,
           "n_candidates": len(candidates), "n_sites": len(sites), **result,
           "sie_modes": {cap: u["mode"] for cap, u in usage.items()}}
    if args.out:
        args.out.write_text(json.dumps(out, indent=2, default=str) + "\n")
    _emit(out)
    return 0


def cmd_guard_check(args: argparse.Namespace) -> int:
    from ariadne.guard.policy import Guard

    log = EventLog(None)
    cfg, sie = _open(args, log)
    try:
        guard = Guard(cfg, sie, log)
        if args.message:
            decision = guard.check_message(args.text)
        else:
            try:
                argv = shlex.split(args.text)
            except ValueError as e:
                raise ValueError(f"cannot split command {args.text!r}: {e}") from e
            if not argv:
                raise ValueError("empty command")
            decision = guard.check_command(argv)
    finally:
        sie.close()
    _emit({"sie_mode": sie.mode, **decision.to_dict()})
    return 0 if decision.allowed else 1


def cmd_features(args: argparse.Namespace) -> int:
    from ariadne.features import catalog

    _emit(catalog())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ariadne", description="Safe, test-gated code migrations with SIE.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="chunk and embed a repo (cached per file hash)")
    _common(p, spec=False)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="retrieve candidate chunks for a spec")
    _common(p)
    p.add_argument("--query", action="append", help="search query (repeatable); default: planner-expanded spec queries")
    p.add_argument("--top", type=int, default=20, help="how many candidates to print")
    p.set_defaults(func=cmd_search)

    for name, func, helptext in (("plan", cmd_plan, "dry run: retrieve, confirm, classify and plan; write plan.json"),
                                 ("migrate", cmd_migrate, "full migration with test-gated batches and a report")):
        p = sub.add_parser(name, help=helptext)
        _common(p)
        p.add_argument("--run-dir", type=_path, default=None, help="artifact dir (default: runs/<spec.id>-<timestamp>)")
        if name == "migrate":
            p.add_argument("--dry-run", action="store_true", help="stop after planning (same as `ariadne plan`)")
        p.set_defaults(func=func)

    p = sub.add_parser("eval", help="recall of retrieval and confirmed sites vs AST ground truth, plus frontier-only baseline")
    _common(p)
    p.add_argument("--out", type=_path, default=None, help="also write the result JSON here")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("guard-check", help='check a command (or --message text) against the guard: guard-check "<cmd>"')
    _common(p, repo=False, spec=False)
    p.add_argument("text", help="the command line to check (split like a shell, never executed)")
    p.add_argument("--message", action="store_true", help="check TEXT as an outgoing message instead of a command")
    p.set_defaults(func=cmd_guard_check)

    p = sub.add_parser("features", help="list the feature plug-ins (ariadne/features) and any that failed to load")
    p.set_defaults(func=cmd_features)

    from ariadne.features import register_all

    register_all(sub)
    return parser


def _input_errors() -> tuple[type[BaseException], ...]:
    """Exceptions reported as a clean error (exit 2) rather than a traceback."""
    from ariadne.act.workspace import WorkspaceError
    from ariadne.guard.policy import GuardBlocked

    return (ValueError, RuntimeError, OSError, WorkspaceError, GuardBlocked)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("ariadne: interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        if not isinstance(e, _input_errors()):
            raise
        print(f"ariadne {args.command}: error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
