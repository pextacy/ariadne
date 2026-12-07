"""Profile: run any ariadne subcommand in-process under cProfile and report where the time goes.

Usage::

    ariadne profile -- residue --repo workspace/targets/simple-salesforce --spec specs/requests-to-httpx.json
    ariadne profile --top 15 --sort tottime -- diffstat --run runs/offline-migrate-final
    ariadne profile --format text -- features                     # human-readable table
    ariadne profile --out /tmp/features.pstats -- features        # also save the raw stats
    ariadne profile --stdout-out /tmp/out.json -- runs-list       # keep the command's own output

Everything after ``--`` is the profiled command line, parsed by the real ``ariadne`` parser and run
through ``ariadne.cli.main`` in this process (nothing is spawned). Its stdout and stderr are captured
separately and never mixed with the profile report: the report shows their size and a short redacted
preview, ``--stdout-out`` saves the full stdout. ``profile`` cannot profile itself (cProfile does not
nest).

Reported: exit code of the profiled command (argparse exits and errors included), wall and CPU time,
profiled function calls, the top-N functions by ``--sort`` (``cumulative`` or ``tottime``) with
calls, own and cumulative seconds and their location, and the own-time split between **feature**
modules (``ariadne/features``, also per module), **core** (the rest of ``ariadne``), **stdlib**,
**third-party** (site-packages) and **builtin** (C functions).

``--out`` writes a ``.pstats`` file (``python -m pstats FILE`` reads it); it must be a new path.
Exit code: the profiled command's exit code (0 when it succeeded); 2 bad input.
Config (``features.profile``, optional): ``top``, ``sort``, ``preview_chars``.
"""
from __future__ import annotations

import argparse
import contextlib
import cProfile
import io
import pstats
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any

from ariadne.features._shared import redact_str as _r

FEATURE = {
    "name": "profile",
    "summary": "run any ariadne subcommand in-process under cProfile: wall/CPU time, top-N functions, "
               "feature vs core vs stdlib split, captured output, optional .pstats file",
    "commands": ["profile"],
}

DEFAULTS: dict[str, Any] = {"top": 25, "sort": "cumulative", "preview_chars": 400}
SORTS = ("cumulative", "tottime")
FORMATS = ("json", "text")
GROUPS = ("feature", "core", "stdlib", "third-party", "builtin", "other")
_SELF = frozenset({"profile"})


def _roots() -> dict[str, Path]:
    from ariadne.core.config import ROOT

    paths = sysconfig.get_paths()
    return {"ariadne": (ROOT / "ariadne").resolve(), "features": (ROOT / "ariadne" / "features").resolve(),
            "stdlib": Path(paths["stdlib"]).resolve(), "platstdlib": Path(paths["platstdlib"]).resolve(),
            "root": ROOT.resolve()}


def classify(filename: str, roots: dict[str, Path] | None = None) -> tuple[str, str | None]:
    """(group, feature module name or None) of a profiled function's file."""
    roots = roots or _roots()
    if filename == "~":
        return "builtin", None
    if filename.startswith("<frozen "):
        return "stdlib", None
    if filename.startswith("<"):
        return "other", None
    try:
        path = Path(filename).resolve()
    except (OSError, ValueError):
        return "other", None
    if roots["features"] in path.parents:
        rel = path.relative_to(roots["features"])
        return "feature", rel.parts[0].removesuffix(".py")
    if roots["ariadne"] in path.parents:
        return "core", None
    if "site-packages" in path.parts or "dist-packages" in path.parts:
        return "third-party", None
    if roots["stdlib"] in path.parents or roots["platstdlib"] in path.parents:
        return "stdlib", None
    return "other", None


def _where(filename: str, line: int, roots: dict[str, Path]) -> str:
    if filename == "~":
        return "<built-in>"
    try:
        p = Path(filename).resolve()
        for key in ("root", "stdlib"):
            if roots[key] in p.parents:
                return f"{p.relative_to(roots[key]).as_posix()}:{line}"
    except (OSError, ValueError):
        pass
    return f"{filename}:{line}"


def validate_argv(argv: list[str]) -> list[str]:
    """The command line to profile (a leading ``--`` dropped); ValueError when it is empty or ``profile``."""
    argv = list(argv)
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if not argv:
        raise ValueError("nothing to profile: give the command after --, e.g. `ariadne profile -- features`")
    if argv[0] in _SELF:
        raise ValueError("refusing to profile `profile` itself (cProfile does not nest)")
    if argv[0].startswith("-"):
        raise ValueError(f"expected an ariadne subcommand after --, got option {argv[0]!r}")
    return argv


def run_profiled(argv: list[str]) -> dict[str, Any]:
    """Run ``ariadne <argv>`` under cProfile; returns profiler, exit code, timings and captured output."""
    from ariadne.cli import main

    prof = cProfile.Profile()
    out, err = io.StringIO(), io.StringIO()
    code: int | None
    error = None
    t0, c0 = time.perf_counter(), time.process_time()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            prof.enable()
            try:
                code = main(list(argv))
            finally:
                prof.disable()
    except SystemExit as e:  # argparse errors and --help
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)  # sys.exit("msg") is 1
    except Exception as e:  # the profiled command crashed: still report the profile
        code, error = 1, f"{type(e).__name__}: {e}"
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    return {"profiler": prof, "exit_code": code, "error": error, "wall_s": wall, "cpu_s": cpu,
            "stdout": out.getvalue(), "stderr": err.getvalue()}


def analyse(prof: cProfile.Profile, *, top: int, sort: str) -> dict[str, Any]:
    """Top-N functions, group split and per-feature-module own time of a finished profile."""
    if sort not in SORTS:
        raise ValueError(f"--sort must be one of {', '.join(SORTS)}")
    stats = pstats.Stats(prof)
    roots = _roots()
    rows = []
    groups = {g: 0.0 for g in GROUPS}
    features: dict[str, float] = {}
    total_calls = 0
    for (filename, line, func), (cc, nc, tt, ct, _) in stats.stats.items():  # type: ignore[attr-defined]
        group, module = classify(filename, roots)
        groups[group] += tt
        total_calls += nc
        if module:
            features[module] = features.get(module, 0.0) + tt
        rows.append({"function": func, "where": _r(_where(filename, line, roots)), "group": group,
                     "feature": module, "calls": nc, "primitive_calls": cc, "tottime_s": tt, "cumtime_s": ct})
    key = "cumtime_s" if sort == "cumulative" else "tottime_s"
    rows.sort(key=lambda r: (-r[key], r["where"]))
    total = sum(groups.values()) or 1.0
    split = {g: {"seconds": round(s, 6), "share": round(s / total, 4)} for g, s in groups.items()}
    for r in rows:
        r["tottime_s"], r["cumtime_s"] = round(r["tottime_s"], 6), round(r["cumtime_s"], 6)
    return {"sort": sort, "functions_profiled": len(rows), "function_calls": total_calls,
            "profiled_s": round(sum(groups.values()), 6), "top": rows[:top], "split": split,
            "features": [{"module": m, "seconds": round(s, 6), "share": round(s / total, 4)}
                         for m, s in sorted(features.items(), key=lambda kv: -kv[1])]}


def _output_info(text: str, preview: int) -> dict[str, Any]:
    clean = _r(text)
    return {"chars": len(text), "lines": text.count("\n") + (1 if text and not text.endswith("\n") else 0),
            "preview": clean[:preview] + ("..." if len(clean) > preview else "")}


def _new_file(path: Path, suffix: str | None, flag: str) -> Path:
    out = path.expanduser().resolve()
    if suffix and out.suffix != suffix:
        raise ValueError(f"{flag} must end with {suffix}, got {out.name}")
    if out.exists():
        raise ValueError(f"{flag} {out} already exists; profile never overwrites files")
    if out.name in ("events.jsonl", "plan.json", "report.json", "summary.json", "diff.patch", "sites.json"):
        raise ValueError(f"{flag} must not be named like a run artifact ({out.name})")
    return out


def render_text(rep: dict[str, Any]) -> str:
    p = rep["profile"]
    lines = [f"profile: ariadne {rep['command']}",
             f"exit {rep['exit_code']}  wall {rep['wall_s']:.3f}s  cpu {rep['cpu_s']:.3f}s  "
             f"{p['function_calls']} calls in {p['functions_profiled']} functions",
             ""]
    if rep["error"]:
        lines += [f"error: {rep['error']}", ""]
    lines.append("split (own time): " + ", ".join(
        f"{g} {v['seconds']:.3f}s ({v['share']:.0%})" for g, v in p["split"].items() if v["seconds"] > 0))
    busy = [f for f in p["features"] if f["seconds"] >= 0.0001][:8]
    if busy:
        lines.append("feature modules: " + ", ".join(f"{f['module']} {f['seconds']:.4f}s" for f in busy))
    lines += ["", f"top {len(p['top'])} by {p['sort']}:",
              f"{'calls':>9} {'tottime':>9} {'cumtime':>9}  {'group':<11} function"]
    for r in p["top"]:
        lines.append(f"{r['calls']:>9} {r['tottime_s']:>9.4f} {r['cumtime_s']:>9.4f}  {r['group']:<11} "
                     f"{r['function']}  ({r['where']})")
    lines += ["", f"captured stdout: {rep['stdout']['chars']} chars, {rep['stdout']['lines']} lines; "
                  f"stderr: {rep['stderr']['chars']} chars"]
    if rep.get("pstats"):
        lines.append(f"pstats: {rep['pstats']}")
    return "\n".join(lines) + "\n"


def cmd_profile(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "profile", DEFAULTS)
    top = int(args.top if args.top is not None else conf["top"])
    sort = str(args.sort or conf["sort"])
    preview = int(conf["preview_chars"])
    if top < 1:
        raise ValueError("--top must be at least 1")
    if sort not in SORTS:
        raise ValueError(f"--sort must be one of {', '.join(SORTS)}")
    argv = validate_argv(args.argv)
    out = _new_file(args.out, ".pstats", "--out") if args.out else None
    stdout_out = _new_file(args.stdout_out, None, "--stdout-out") if args.stdout_out else None
    if out is not None and out == stdout_out:
        raise ValueError("--out and --stdout-out must be different files")
    res = run_profiled(argv)
    rep: dict[str, Any] = {
        "command": _r(" ".join(argv)), "exit_code": res["exit_code"], "error": res["error"] and _r(res["error"]),
        "wall_s": round(res["wall_s"], 6), "cpu_s": round(res["cpu_s"], 6),
        "stdout": _output_info(res["stdout"], preview), "stderr": _output_info(res["stderr"], preview),
        "profile": analyse(res["profiler"], top=top, sort=sort), "pstats": None, "stdout_file": None,
    }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        res["profiler"].dump_stats(str(out))
        rep["pstats"] = str(out)
    if stdout_out:
        stdout_out.parent.mkdir(parents=True, exist_ok=True)
        stdout_out.write_text(res["stdout"], encoding="utf-8")
        rep["stdout_file"] = str(stdout_out)
    if args.format == "text":
        sys.stdout.write(render_text(rep))
    else:
        _emit(rep)
    code = rep["exit_code"]
    return code if isinstance(code, int) else 0


def register(sub: Any) -> None:
    p = sub.add_parser("profile", help="run an ariadne subcommand in-process under cProfile: "
                                       "ariadne profile -- <command> [args]",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--top", type=int, default=None, help="functions to list (default: config, 25)")
    p.add_argument("--sort", choices=SORTS, default=None, help="rank by cumulative or own time (default cumulative)")
    p.add_argument("--out", type=Path, default=None, help="also write a new .pstats file here")
    p.add_argument("--stdout-out", type=Path, default=None, help="save the profiled command's stdout to a new file")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("argv", nargs=argparse.REMAINDER, help="-- then the ariadne command line to profile")
    p.set_defaults(func=cmd_profile)
