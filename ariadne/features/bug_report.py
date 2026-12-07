"""Bug report bundle: everything a maintainer needs to reproduce a problem, with secrets removed.

Usage::

    ariadne bug-report                                   # JSON on stdout
    ariadne bug-report --format md --out bug-report.md   # markdown file + JSON summary on stdout
    ariadne bug-report --run runs/verify-offline --events 50 --note "batch b02 always rolls back"
    ariadne bug-report --no-doctor --no-run              # environment + config only

The report is assembled locally and **never sent anywhere**: no network calls are made (the doctor
checks run in offline mode, so SIE and Anthropic are not probed) and the only write is ``--out``.
It contains:

* ``ariadne``: version and the feature plug-ins that failed to load (``ariadne features`` errors);
* ``python`` / ``platform``: interpreter version and implementation, OS, release, machine;
* ``packages``: installed versions of the relevant distributions (``importlib.metadata``, no imports);
* ``environment``: *names* of set environment variables that affect Ariadne (ANTHROPIC_*, SIE_*,
  ARIADNE_*, VIRTUAL_ENV ...); values are never included;
* ``config``: the effective config (``--config``, ``--set``) masked like ``config show``;
* ``doctor``: the offline ``ariadne doctor`` checks (python, packages, config, runs dir, git, and the
  target repo with ``--repo``);
* ``run``: the latest run under ``report.out_dir`` (or ``--run``): its ``runs`` row (spec, status,
  batches, recall, error) and its last N events (``--events``, default 20), long values truncated.

Redaction: every string passes through ``guard.policy.redact`` (API keys, tokens, high-entropy
values, secret env values) and path scrubbing: the Ariadne install dir becomes ``<ARIADNE>``, the
home dir ``~``, any other ``/Users/<name>`` or ``/home/<name>`` becomes ``/Users/<USER>``, and the
login name ``<USER>``. The output is re-scanned and the remaining counts are reported under
``redaction`` (both should be 0).

Config (``features.bug-report``): ``events`` (20), ``value_chars`` (300), ``packages`` (distributions
to report), ``env_prefixes`` (environment variable prefixes whose names are listed).
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import platform
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "bug-report",
    "summary": "local markdown/JSON bug report: versions, platform, packages, feature load errors, masked "
               "config, offline doctor checks, latest run + last events; secrets and home paths redacted",
    "commands": ["bug-report"],
}

DEFAULTS: dict[str, Any] = {
    "events": 20,
    "value_chars": 300,
    "packages": ["numpy", "tree-sitter", "tree-sitter-python", "httpx", "sie-sdk", "anthropic", "pydantic",
                 "PyYAML", "pytest"],
    "env_prefixes": ["ARIADNE_", "ANTHROPIC_", "SIE_", "CLAUDE_"],
}
FORMATS = ("json", "md")
_ENV_NAMES = ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "SOURCE_DATE_EPOCH", "NO_COLOR")
_USER_PATH_RE = re.compile(r"(?<![\w.-])(/Users|/home)/(?!<USER>)[A-Za-z0-9._-]+")
_WIN_USER_PATH_RE = re.compile(r"(?i)\b([A-Z]:\\{1,2}Users\\{1,2})(?!<USER>)[^\\\s\"'<>|]+")


class Scrubber:
    """Secret redaction plus home / install path anonymisation for every string."""

    def __init__(self, root: Path | None = None, home: Path | None = None, user: str | None = None,
                 value_chars: int = 0):
        from ariadne.core.config import ROOT

        self.root = str((root or ROOT).resolve())
        self.home = str(home or Path.home())
        if user is None:
            try:
                user = getpass.getuser()
            except Exception:  # no login name available (containers)
                user = ""
        self.user = user if user and len(user) >= 3 else ""
        self.value_chars = value_chars

    def text(self, s: str) -> str:
        from ariadne.guard.policy import redact

        out = redact(s)
        for real in sorted({self.root, os.path.realpath(self.root)}, key=len, reverse=True):
            out = out.replace(real, "<ARIADNE>")
        for real in sorted({self.home, os.path.realpath(self.home)}, key=len, reverse=True):
            if real and real != "/":
                out = re.sub(re.escape(real) + r"(?=$|[/\\\s\"'),:;\]])", "~", out)
        out = _USER_PATH_RE.sub(lambda m: f"{m.group(1)}/<USER>", out)
        out = _WIN_USER_PATH_RE.sub(lambda m: f"{m.group(1)}<USER>", out)
        if self.user:
            out = re.sub(rf"(?<![A-Za-z0-9]){re.escape(self.user)}(?![A-Za-z0-9])", "<USER>", out)
        if self.value_chars and len(out) > self.value_chars:
            out = out[: max(self.value_chars - 3, 0)] + "..."
        return out

    def obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.text(str(k)): self.obj(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.obj(v) for v in value]
        return value

    def leftovers(self, text: str) -> dict[str, int]:
        """Secrets and personal paths still present in ``text`` (should both be 0)."""
        from ariadne.guard.policy import find_secrets

        home_hits = len(_USER_PATH_RE.findall(text)) + (text.count(self.home) if self.home not in ("", "/") else 0)
        if self.user:
            home_hits += len(re.findall(rf"(?<![A-Za-z0-9]){re.escape(self.user)}(?![A-Za-z0-9])", text))
        return {"secrets": len(find_secrets(text)), "home_paths": home_hits}


def ariadne_info() -> dict[str, Any]:
    from ariadne.features import catalog
    from ariadne.features.man_pages import ariadne_version

    cat = catalog()
    return {"version": ariadne_version(), "install": "<ARIADNE>", "n_features": cat["n_features"],
            "feature_errors": dict(sorted((cat.get("errors") or {}).items()))}


def python_info() -> dict[str, Any]:
    return {"version": platform.python_version(), "implementation": platform.python_implementation(),
            "executable": sys.executable, "prefix_is_venv": sys.prefix != sys.base_prefix}


def platform_info() -> dict[str, Any]:
    return {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "platform": platform.platform(terse=True)}


def package_versions(dists: list[str]) -> dict[str, str | None]:
    import importlib.metadata

    out: dict[str, str | None] = {}
    for d in dists:
        try:
            out[d] = importlib.metadata.version(d)
        except importlib.metadata.PackageNotFoundError:
            out[d] = None
    return out


def env_names(prefixes: list[str], environ: dict[str, str] | None = None) -> list[str]:
    env = os.environ if environ is None else environ
    return sorted(k for k in env if k.startswith(tuple(prefixes)) or k in _ENV_NAMES)


def config_section(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any] | None]:
    from ariadne.features.config_tools import load_effective, mask, masked_keys

    source = "config/ariadne.json" if args.config is None else str(args.config)
    try:
        cfg = load_effective(args.config, args.set)
    except (ValueError, OSError) as e:
        return {"source": source, "error": f"{type(e).__name__}: {e}"}, None
    return {"source": source, "masked_keys": masked_keys(cfg), "effective": mask(cfg)}, cfg


def doctor_section(args: argparse.Namespace) -> dict[str, Any]:
    from ariadne.features.doctor import run_checks, summarize

    ns = argparse.Namespace(config=args.config, set=args.set, offline=True, mode="offline", repo=args.repo,
                            timeout=None, only=None, strict=False)
    rep = summarize(run_checks(ns), strict=False)
    return {"ok": rep["ok"], "counts": rep["counts"],
            "checks": [{k: c[k] for k in ("name", "status", "detail", "hint")} for c in rep["checks"]]}


def last_events(path: Path, n: int) -> list[dict[str, Any]]:
    if n <= 0 or not path.is_file():
        return []
    buf: deque[str] = deque(maxlen=n)
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                buf.append(line)
    out = []
    for line in buf:
        try:
            ev = json.loads(line)
        except ValueError:
            ev = {"event": "<unparsable line>", "text": line.strip()}
        out.append(ev if isinstance(ev, dict) else {"event": "<non-object>", "value": ev})
    return out


def run_section(run_dir: Path | None, runs_root: Path, n_events: int) -> dict[str, Any] | None:
    from dataclasses import asdict

    from ariadne.features.runs_list import collect, read_run

    if run_dir is None:
        try:
            rows = collect(runs_root)
        except OSError:
            return None
        if not rows:
            return None
        run_dir = Path(max(rows, key=lambda r: (r.ts or 0, r.name)).path)
    elif not run_dir.is_dir():
        raise ValueError(f"--run {run_dir} is not a directory")
    row = asdict(read_run(run_dir))
    files = sorted(p.name + ("/" if p.is_dir() else "") for p in run_dir.iterdir())
    return {"name": run_dir.name, "path": str(run_dir.resolve()), "summary": row, "files": files,
            "last_events": last_events(run_dir / "events.jsonl", n_events)}


def build_report(args: argparse.Namespace, fc: dict[str, Any], scrub: Scrubber) -> dict[str, Any]:
    cfg_part, cfg = config_section(args)
    rep: dict[str, Any] = {
        "generated_by": "ariadne bug-report",
        "notice": "assembled locally; nothing was sent anywhere. Review before sharing.",
        "note": args.note or "",
        "ariadne": ariadne_info(),
        "python": python_info(),
        "platform": platform_info(),
        "packages": package_versions(list(fc["packages"])),
        "environment": {"set_variables": env_names(list(fc["env_prefixes"])), "values": "never included"},
        "config": cfg_part,
    }
    if not args.no_doctor:
        try:
            rep["doctor"] = doctor_section(args)
        except Exception as e:  # a broken doctor must not prevent the bug report about it
            rep["doctor"] = {"ok": False, "counts": {}, "checks": [], "error": f"{type(e).__name__}: {e}"}
    if not args.no_run:
        if args.runs_dir is not None:
            root = args.runs_dir.expanduser()
        else:
            from ariadne.pipeline import out_dir

            root = out_dir(cfg or {"report": {"out_dir": "runs"}})
        n = int(args.events if args.events is not None else fc["events"])
        if n < 0:
            raise ValueError("--events must be >= 0")
        rep["run"] = run_section(args.run.expanduser() if args.run else None, root, n)
    clean = scrub.obj(rep)
    clean["redaction"] = scrub.leftovers(json.dumps(clean, default=str))
    return clean


def _fenced(lang: str, lines: list[str]) -> list[str]:
    """A code block whose fence is longer than any backtick run inside it (values can hold ```)."""
    longest = max((len(m) for ln in lines for m in re.findall(r"`+", ln)), default=0)
    fence = "`" * max(3, longest + 1)
    return [fence + lang, *lines, fence]


def _md_json(obj: Any) -> list[str]:
    return _fenced("json", [json.dumps(obj, indent=2, default=str)])


def render_md(rep: dict[str, Any]) -> str:
    from ariadne.features._plan_ops_io import md_cell

    a, py, pl = rep["ariadne"], rep["python"], rep["platform"]
    out = ["# Ariadne bug report", "", f"> {rep['notice']}", ""]
    if rep.get("note"):
        out += ["## What happened", "", rep["note"], ""]
    out += ["## Environment", "", "| Item | Value |", "|---|---|",
            f"| ariadne | {md_cell(a['version'])} ({a['n_features']} features loaded) |",
            f"| python | {md_cell(py['version'])} {md_cell(py['implementation'])} (`{md_cell(py['executable'])}`"
            f"{', venv' if py['prefix_is_venv'] else ''}) |",
            f"| platform | {md_cell(pl['platform'])} ({md_cell(pl['machine'])}) |", "",
            "### Packages", "", "| Distribution | Version |", "|---|---|"]
    out += [f"| {md_cell(k)} | {md_cell(v or 'not installed')} |" for k, v in rep["packages"].items()]
    out += ["", "### Environment variables (names only)", "",
            ", ".join(f"`{n}`" for n in rep["environment"]["set_variables"]) or "none", ""]
    out += ["## Feature load errors", ""]
    out += [f"- `{md_cell(m)}`: {md_cell(e)}" for m, e in a["feature_errors"].items()] or ["none"]
    out += ["", "## Config", ""]
    cfg = rep["config"]
    if "error" in cfg:
        out += [f"Config `{md_cell(cfg['source'])}` failed to load: {md_cell(cfg['error'])}", ""]
    else:
        out += [f"Effective config from `{md_cell(cfg['source'])}`, secrets masked"
                + (f" ({', '.join(cfg['masked_keys'])})" if cfg["masked_keys"] else "") + ":", ""]
        out += _md_json(cfg["effective"]) + [""]
    if "doctor" in rep:
        d = rep["doctor"]
        out += ["## Doctor (offline)", "", f"{'healthy' if d['ok'] else 'problems found'}: "
                + ", ".join(f"{v} {k}" for k, v in d["counts"].items()), "", "| Check | Status | Detail |",
                "|---|---|---|"]
        out += [f"| {md_cell(c['name'])} | {c['status']} | {md_cell(c['detail'])} |" for c in d["checks"]] + [""]
        if d.get("error"):
            out += [f"The doctor checks crashed: {md_cell(d['error'])}", ""]
    if "run" in rep:
        out += ["## Latest run", ""]
        r = rep["run"]
        if r is None:
            out += ["No run directories found.", ""]
        else:
            s = r["summary"]
            keys = ("status", "spec", "date", "dry_run", "sie_mode", "planner", "n_sites", "n_batches", "kept",
                    "rolled_back", "skipped", "recall", "total_s", "error")
            out += [f"Run `{md_cell(r['name'])}` (`{md_cell(r['path'])}`)", "", "| Field | Value |", "|---|---|"]
            out += [f"| {k} | {md_cell(s.get(k))} |" for k in keys if s.get(k) is not None]
            if s.get("problems"):
                out += ["", "Problems: " + "; ".join(md_cell(p) for p in s["problems"])]
            out += ["", f"Files: {', '.join(md_cell(f) for f in r['files'])}", "",
                    f"### Last {len(r['last_events'])} event(s)", ""]
            out += _fenced("jsonl", [json.dumps(e, default=str) for e in r["last_events"]]) + [""]
    red = rep["redaction"]
    out += ["## Redaction", "", f"Secrets left: {red['secrets']}; home paths left: {red['home_paths']}.", ""]
    return "\n".join(out).rstrip() + "\n"


def cmd_bug_report(args: argparse.Namespace) -> int:
    from ariadne.features import feature_config
    from ariadne.features.config_tools import load_effective

    try:
        cfg = load_effective(args.config, args.set)
    except (ValueError, OSError):
        cfg = {}
    fc = feature_config(cfg, FEATURE["name"], DEFAULTS)
    scrub = Scrubber(value_chars=int(fc["value_chars"]))
    rep = build_report(args, fc, scrub)
    text = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2, default=str) + "\n"
    if args.out is None:
        print(text, end="")
        return 0
    from ariadne.features._plan_ops_io import check_out_file

    out = check_out_file(args.out, [], force=args.force)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(json.dumps({"out": str(out), "format": args.format, "bytes": len(text.encode()),
                      "redaction": scrub.leftovers(text), "sent": False}, indent=2))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("bug-report", help="local bug report (versions, packages, masked config, doctor, latest "
                                          "run + events) with secrets and home paths redacted; never sends anything",
                       description="Assemble a redacted bug report bundle locally.")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default: %(default)s)")
    p.add_argument("--out", type=Path, default=None, help="write the report here and print a JSON summary")
    p.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    p.add_argument("--note", default=None, help="what happened, in your words (included, redacted)")
    p.add_argument("--run", type=Path, default=None, help="run directory to include (default: the latest run)")
    p.add_argument("--runs-dir", type=Path, default=None, help="run root (default: config report.out_dir)")
    p.add_argument("--events", type=int, default=None, help="how many trailing events to include (default 20)")
    p.add_argument("--repo", type=Path, default=None, help="also run the doctor checks on this target repo")
    p.add_argument("--no-doctor", action="store_true", help="skip the doctor checks")
    p.add_argument("--no-run", action="store_true", help="do not include any run")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_bug_report)
