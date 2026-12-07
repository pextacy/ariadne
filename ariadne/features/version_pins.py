"""Inspect the version constraints of a spec's source and target packages in a repo's manifests.

Usage::

    python -m ariadne pins --repo R --spec specs/requests-to-httpx.json
    python -m ariadne pins --repo R --spec S --python /path/to/venv/bin/python   # compare with that env
    python -m ariadne pins --repo R --package requests --package httpx --no-installed
    python -m ariadne pins --repo R --spec S --strict          # unpinned / too-loose also fail

Manifests are found and parsed by the ``deps`` feature's scanner (requirements*.txt / .in,
``pyproject.toml`` ``[project]``, optional deps, dependency groups and ``[tool.poetry]`` tables,
``setup.cfg``, ``setup.py`` ``install_requires``/``extras_require`` via ``ast``, ``Pipfile`` and
``tox.ini``); nothing is executed or written. Packages are the distribution names of the spec's
``source_api`` / ``target_api`` top-level modules (``--package`` replaces them). The installed
version of each comes from ``--python`` (default: config ``act.python``, else this interpreter),
asked through ``importlib.metadata`` in an isolated (``-I``) subprocess with a timeout, run in an
empty temp directory, never inside the repo.

Constraints are PEP 440 (Poetry ``^``/``~`` and Pipfile ``*`` are translated); they are evaluated
with ``packaging`` when it is importable, else with the small built-in comparator of
``_version_pins_pep440`` (the ``engine`` field says which). Findings per package:

* ``conflicting`` (error): no version satisfies all of the package's constraints together;
* ``excludes-installed`` (error): a constraint rejects the installed version;
* ``invalid`` (error): a constraint that cannot be parsed;
* ``unpinned`` (warning): declared with no version constraint;
* ``too-loose`` (warning): a lower bound only, no upper bound (a major release can break it);
* ``review`` (info): an entry the scanner located but cannot read (hashes, VCS, multi-line);
* ``not-declared`` / ``not-installed`` (info).

Each package gets a ``suggested`` pin: ``>=installed,<next-major`` (``<0.(minor+1)`` for 0.x),
or built from the spec's target version when nothing is installed. Exit codes: 0 no errors,
1 errors (``--strict``: warnings too), 2 bad input.
Config (``features.pins``): ``timeout_s``, ``skip_dirs``, ``max_files``, ``module_to_dist``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "pins",
    "summary": "inspect version constraints of the spec's source/target packages across manifests vs the "
               "installed version in --python: unpinned, conflicting, too-loose, excluding-installed; suggests a pin",
    "commands": ["pins"],
}

DEFAULTS: dict[str, Any] = {
    "timeout_s": 30,
    "max_files": 2000,
    "skip_dirs": [".git", ".hg", ".svn", ".venv", "venv", "env", ".env", "node_modules", "__pycache__", ".tox",
                  ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist", ".eggs", "site-packages"],
    "module_to_dist": {},
}

SEVERITY = {"conflicting": "error", "excludes-installed": "error", "invalid": "error", "unpinned": "warning",
            "too-loose": "warning", "review": "info", "not-declared": "info", "not-installed": "info"}

_PROBE = (
    "import json, sys\n"
    "from importlib import metadata\n"
    "out = {}\n"
    "for name in json.loads(sys.argv[1]):\n"
    "    try:\n"
    "        out[name] = metadata.version(name)\n"
    "    except metadata.PackageNotFoundError:\n"
    "        out[name] = None\n"
    "print('ARIADNE-PINS:' + json.dumps(out))\n"
)


@dataclass
class Constraint:
    path: str
    line: int
    group: str
    text: str            # the entry as written
    spec: str = ""       # PEP 440 specifier ("" = none)
    style: str = "pep508"
    marker: str = ""
    note: str = ""


@dataclass
class PackageReport:
    name: str
    role: str
    installed: str | None = None
    constraints: list[Constraint] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    suggested: str = ""

    def add(self, kind: str, detail: str, **extra: Any) -> None:
        self.findings.append({"kind": kind, "severity": SEVERITY[kind], "detail": detail, **extra})


def resolve_packages(spec_path: Path | None, packages: list[str] | None, extra_map: dict[str, str]
                     ) -> tuple[list[tuple[str, str]], str]:
    """[(distribution name, role)] and the target version written in the spec's rules."""
    if packages:
        return [(p.strip(), "cli") for p in dict.fromkeys(packages) if p.strip()], ""
    if spec_path is None:
        raise ValueError("pass --spec or at least one --package")
    from ariadne.features.deps_update import resolve_target
    from ariadne.pipeline import load_spec

    target = resolve_target(load_spec(spec_path).to_dict(), None, None, None, extra_map)
    return [(target.from_pkg, "source"), (target.to_pkg, "target")], target.to_version


def collect_constraints(repo: Path, names: list[str], fcfg: dict[str, Any]
                        ) -> tuple[dict[str, list[Constraint]], list[dict[str, str]]]:
    """Canonical name -> constraints found in the repo's manifests, and manifests that failed to parse."""
    from ariadne.features._deps_update_scan import canonical, parse_requirement, scan
    from ariadne.features.deps_update import find_manifests

    wanted = {canonical(n) for n in names}
    found: dict[str, list[Constraint]] = {n: [] for n in wanted}
    errors: list[dict[str, str]] = []
    for rel, kind in find_manifests(repo, fcfg):
        try:
            text = (repo / rel).read_text(encoding="utf-8")
            entries = scan(rel, kind, text)
        except (OSError, UnicodeDecodeError, ValueError, SyntaxError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        lines = text.splitlines()
        for entry in entries:
            key = canonical(entry.name)
            if key not in wanted:
                continue
            c = Constraint(rel, entry.line, entry.group, entry.text, style=entry.style, note=entry.note)
            if entry.style == "pep508":
                req = parse_requirement(entry.text)
                c.spec = (req.spec.strip().strip("()") if req else "")
                c.marker = req.marker.strip().lstrip(";").strip() if req else ""
            elif entry.style == "key" and entry.value_start >= 0:
                c.spec = lines[entry.line - 1][entry.value_start:entry.value_end]
            found[key].append(c)
    return found, errors


def installed_versions(python: str, names: list[str], timeout: float) -> dict[str, str | None]:
    """Distribution versions in ``python`` (None = not installed); raises RuntimeError/OSError."""
    if "/" in python or os.sep in python:
        python = os.path.abspath(os.path.expanduser(python))  # the child runs in a temp dir; keep venv symlinks
    with tempfile.TemporaryDirectory(prefix="ariadne-pins-") as cwd:
        try:
            proc = subprocess.run([python, "-I", "-c", _PROBE, json.dumps(names)], cwd=cwd, capture_output=True,
                                  text=True, timeout=timeout, check=False, shell=False)
        except FileNotFoundError as e:
            raise OSError(f"python interpreter not found: {python}") from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"querying installed versions timed out after {timeout:g}s in {python}") from e
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("ARIADNE-PINS:"):
            data = json.loads(line[len("ARIADNE-PINS:"):])
            return {n: data.get(n) for n in names}
    from ariadne.guard.policy import redact

    raise RuntimeError(f"{python} could not report package versions (exit {proc.returncode}): "
                       f"{redact((proc.stderr or '').strip()[-300:])}")


def default_python(cfg: dict[str, Any]) -> str:
    configured = (cfg.get("act") or {}).get("python")
    return str(configured) if configured else sys.executable


def suggest(installed: str | None, target_version: str, role: str) -> str:
    """A compatible-range pin around the installed version (or the spec's target version)."""
    from ariadne.features._version_pins_pep440 import BuiltinVersion, InvalidSpec, bump, versions_in

    base = installed
    if base is None and role == "target" and target_version:
        try:
            base = next(iter(versions_in(target_version)), None)
        except InvalidSpec:
            base = None
    if base is None:
        return ""
    try:
        v = BuiltinVersion(base)
    except InvalidSpec:
        return ""
    public = base.split("+")[0]
    major = v.raw_release[0]
    upper = bump(public, 0) if major > 0 or len(v.raw_release) < 2 else bump(public, 1)
    return f">={public},<{upper}"


def _candidates(specs: list[str], installed: str | None) -> list[str]:
    from ariadne.features._version_pins_pep440 import bump, versions_in

    out: set[str] = {"0", "0.0.1"}
    if installed:
        out.add(installed.split("+")[0])
    for spec in specs:
        for v in versions_in(spec):
            out.add(v)
            out.add(f"{v}.post1")
            depth = len(v.split("."))
            out.update(bump(v, i) for i in range(depth + 1))
            out.update(f"{bump(v, i)}.dev0" for i in range(depth + 1))
    return sorted(out)


def analyse(report: PackageReport, engine: str | None) -> None:
    """Fill ``report.findings`` from its constraints and installed version."""
    from ariadne.features._version_pins_pep440 import InvalidSpec, bounds, satisfies, to_pep440, validate

    if not report.constraints:
        report.add("not-declared", f"{report.name} is not declared in any manifest")
    if report.installed is None:
        report.add("not-installed", f"{report.name} is not installed in the chosen python")
    valid: list[tuple[Constraint, str]] = []
    for c in report.constraints:
        where = {"path": c.path, "line": c.line}
        if c.style == "review":
            report.add("review", f"cannot read the constraint of {c.text!r}: {c.note}", **where)
            continue
        try:
            spec = to_pep440(c.spec, c.style)
            validate(spec, engine=engine)
        except InvalidSpec as e:
            report.add("invalid", str(e), **where)
            continue
        c.spec = spec
        valid.append((c, spec))
        if not spec:
            report.add("unpinned", f"{c.text!r} has no version constraint", **where)
            continue
        lower, upper = bounds(spec)
        if lower and not upper:
            report.add("too-loose", f"{spec!r} has no upper bound; a new major release can break it", **where)
        if report.installed and not satisfies(report.installed, spec, engine=engine):
            report.add("excludes-installed", f"installed {report.installed} does not satisfy {spec!r}", **where)
    specs = [s for _, s in valid if s]
    if len(specs) > 1 and not any(all(satisfies(v, s, engine=engine) for s in specs)
                                  for v in _candidates(specs, report.installed)):
        report.add("conflicting", "no version satisfies all of: " + "; ".join(
            f"{c.path}:{c.line} {s}" for c, s in valid if s), specs=specs)


def build_report(repo: Path, packages: list[tuple[str, str]], installed: dict[str, str | None] | None,
                 target_version: str, fcfg: dict[str, Any], engine: str | None) -> dict[str, Any]:
    from ariadne.features._deps_update_scan import canonical
    from ariadne.features._version_pins_pep440 import ENGINE
    from ariadne.guard.policy import redact

    constraints, errors = collect_constraints(repo, [n for n, _ in packages], fcfg)
    reports: list[PackageReport] = []
    for name, role in packages:
        r = PackageReport(name, role, (installed or {}).get(name), constraints.get(canonical(name), []))
        analyse(r, engine)
        if installed is None:
            r.findings = [f for f in r.findings if f["kind"] != "not-installed"]
        r.suggested = suggest(r.installed, target_version, role)
        reports.append(r)
    count = {s: sum(1 for r in reports for f in r.findings if f["severity"] == s) for s in ("error", "warning", "info")}
    return {
        "repo": str(repo), "engine": engine or ENGINE, "n_errors": count["error"], "n_warnings": count["warning"],
        "n_info": count["info"], "manifest_errors": errors,
        "packages": [{
            "name": r.name, "role": r.role, "installed": r.installed, "suggested": r.suggested or None,
            "constraints": [{"path": c.path, "line": c.line, "group": c.group, "text": redact(c.text),
                             "specifier": c.spec, "marker": c.marker or None} for c in r.constraints],
            "findings": [{**f, "detail": redact(f["detail"])} for f in r.findings],
        } for r in reports],
    }


def cmd_pins(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    fcfg = feature_config(cfg, "pins", DEFAULTS)
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    packages, target_version = resolve_packages(args.spec, args.package, dict(fcfg.get("module_to_dist") or {}))
    installed = None
    python = None
    if not args.no_installed:
        python = args.python or default_python(cfg)
        timeout = float(args.timeout if args.timeout is not None else fcfg["timeout_s"])
        installed = installed_versions(python, [n for n, _ in packages], timeout)
    out = build_report(repo, packages, installed, target_version, fcfg, args.engine)
    out["python"] = python
    _emit(out)
    return 1 if out["n_errors"] or (args.strict and out["n_warnings"]) else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("pins", help="version constraints of the spec's source/target packages in the repo's "
                                    "manifests vs the installed version; exit 1 on conflicts/exclusions")
    _common(p, repo=True, spec=False)
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON naming the source/target packages")
    p.add_argument("--package", action="append", metavar="DIST", help="distribution to inspect (repeatable; "
                                                                      "replaces the spec's packages)")
    p.add_argument("--python", default=None, help="interpreter whose installed versions are compared "
                                                  "(default: config act.python, else this python)")
    p.add_argument("--no-installed", action="store_true", help="do not query installed versions")
    p.add_argument("--timeout", type=float, default=None, help="seconds for the installed-version query (default 30)")
    p.add_argument("--engine", choices=("packaging", "builtin"), default=None,
                   help="PEP 440 engine (default: packaging when importable, else builtin)")
    p.add_argument("--strict", action="store_true", help="exit 1 on warnings (unpinned, too-loose) too")
    p.set_defaults(func=cmd_pins)
