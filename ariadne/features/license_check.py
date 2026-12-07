"""License check for a migration: does the target package bring a more restrictive license?

Reads the license metadata of the spec's source and target distributions (and, with
``--all``, of every dependency declared in the repo's manifests) as installed for
``--python`` (default: this interpreter). The metadata is read by a subprocess running
``importlib.metadata`` (isolated ``-I``, no shell, timeout); nothing from the packages is
imported. Each package is classified ``permissive`` < ``weak-copyleft`` <
``strong-copyleft`` (``unknown`` when not installed or unrecognised) from its
``License-Expression``, ``License ::`` classifiers or ``License`` field, in that order.

The migration verdict is ``more-restrictive`` when the target's category ranks above the
source's, ``unknown`` when either side cannot be classified, else ``ok``.

Usage::

    ariadne licenses --spec specs/requests-to-httpx.json --python workspace/venvs/simple-salesforce/bin/python
    ariadne licenses --from-pkg requests --to-pkg httpx
    ariadne licenses --spec SPEC --repo REPO --all --fail-on copyleft
    ariadne licenses --spec SPEC --fail-on restrictive

``--fail-on``: ``restrictive`` (the migration is more restrictive), ``copyleft`` (any listed
package is weak or strong copyleft), ``strong-copyleft``, ``unknown`` (any package could not
be classified); default ``none``.

Exit codes: 0 ok, 1 the ``--fail-on`` condition holds, 2 bad input.

Config (``features.licenses``, optional): ``python_timeout_s`` (default 60).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import load_spec_dict as _load_spec

FEATURE = {
    "name": "licenses",
    "summary": "license metadata of the spec's source/target (and --all manifest deps) via --python: "
               "permissive/weak/strong copyleft, flag a more restrictive migration; --fail-on copyleft",
    "commands": ["licenses"],
}

DEFAULTS: dict[str, Any] = {"python_timeout_s": 60}
FAIL_ON = ("none", "restrictive", "copyleft", "strong-copyleft", "unknown")


def migration_verdict(source: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """Compare the source and target categories."""
    from ariadne.features._license_check_probe import RANK

    s, t = source["category"], target["category"]
    if s not in RANK or t not in RANK:
        verdict = "unknown"
    else:
        verdict = "more-restrictive" if RANK[t] > RANK[s] else "ok"
    return {"from": source["name"], "to": target["name"], "from_category": s, "to_category": t,
            "verdict": verdict}


def package_rows(names: dict[str, str], meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per package: role, installed version and license classification (redacted text)."""
    from ariadne.features._license_check_probe import classify
    from ariadne.guard.policy import redact

    rows = []
    for name, role in names.items():
        m = meta.get(name) or {"found": False}
        info = classify(m)
        rows.append({"name": name, "role": role, "installed": bool(m.get("found")), "version": m.get("version"),
                     "license": redact(info["license"]) if info.get("license") else None,
                     "family": info.get("family"), "category": info["category"], "evidence": info["evidence"]})
    return rows


def failures(fail_on: str, rows: list[dict[str, Any]], migration: dict[str, Any] | None) -> list[str]:
    """Why the ``--fail-on`` condition holds (empty when it does not)."""
    if fail_on == "restrictive":
        return [f"{migration['to']} ({migration['to_category']}) is more restrictive than "
                f"{migration['from']} ({migration['from_category']})"] \
            if migration and migration["verdict"] == "more-restrictive" else []
    wanted = {"copyleft": ("weak-copyleft", "strong-copyleft"), "strong-copyleft": ("strong-copyleft",),
              "unknown": ("unknown",)}.get(fail_on, ())
    return [f"{r['name']} is {r['category']} ({r['license'] or r['evidence']})" for r in rows
            if r["category"] in wanted]


def check(spec: dict[str, Any] | None, *, from_pkg: str | None, to_pkg: str | None, repo: Path | None,
          include_all: bool, python: Path, timeout: float) -> dict[str, Any]:
    """Licenses of the migration's packages (and the repo's declared deps with ``include_all``)."""
    from ariadne.features._deps_update_scan import canonical
    from ariadne.features._license_check_probe import probe
    from ariadne.features.deps_update import resolve_target

    names: dict[str, str] = {}
    pair: tuple[str, str] | None = None
    if spec is not None or from_pkg or to_pkg:
        target = resolve_target(spec, from_pkg, to_pkg, None)
        pair = (target.from_pkg, target.to_pkg)
        names = {target.from_pkg: "source", target.to_pkg: "target"}
    errors: list[str] = []
    if include_all:
        if repo is None:
            raise ValueError("--all needs --repo")
        from ariadne.features.sbom_gen import collect_dependencies

        deps, errors = collect_dependencies(repo)
        known = {canonical(n) for n in names}
        for d in sorted(deps, key=lambda d: d["canonical"]):
            if d["canonical"] not in known:
                known.add(d["canonical"])
                names[d["name"]] = "dependency"
    if not names:
        raise ValueError("nothing to check: give --spec, --from-pkg/--to-pkg, or --repo with --all")
    rows = package_rows(names, probe(python, list(names), timeout))
    by_name = {r["name"]: r for r in rows}
    migration = migration_verdict(by_name[pair[0]], by_name[pair[1]]) if pair else None
    out: dict[str, Any] = {
        "python": os.path.abspath(python), "migration": migration,
        "counts": {c: n for c, n in sorted(Counter(r["category"] for r in rows).items())},
        "packages": sorted(rows, key=lambda r: ({"source": 0, "target": 1}.get(r["role"], 2), r["name"].lower())),
    }
    if errors:
        out["manifest_errors"] = errors
    return out


def cmd_licenses(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "licenses", DEFAULTS)
    repo = args.repo.expanduser().resolve() if args.repo else None
    if repo is not None and not repo.is_dir():
        raise ValueError(f"--repo {repo} is not a directory")
    report = check(_load_spec(args.spec), from_pkg=args.from_pkg, to_pkg=args.to_pkg, repo=repo,
                   include_all=args.all, python=args.python or Path(sys.executable),
                   timeout=float(args.timeout or conf["python_timeout_s"]))
    report["fail_on"] = args.fail_on
    report["failures"] = failures(args.fail_on, report["packages"], report["migration"])
    _emit(report)
    return 1 if report["failures"] else 0


def register(sub: Any) -> None:
    p = sub.add_parser("licenses", help="license categories of the migration's packages (and deps); "
                                        "flag a more restrictive target",
                       description="Read license metadata in --python (importlib.metadata in a subprocess) for "
                                   "the spec's source/target packages and, with --all, every declared dependency; "
                                   "classify permissive / weak copyleft / strong copyleft / unknown.")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (source/target packages)")
    p.add_argument("--from-pkg", default=None, help="source distribution (overrides the spec)")
    p.add_argument("--to-pkg", default=None, help="target distribution (overrides the spec)")
    p.add_argument("--repo", type=Path, default=None, help="repository whose manifests --all reads")
    p.add_argument("--all", action="store_true", help="also check every dependency declared in the repo")
    p.add_argument("--python", type=Path, default=None,
                   help="interpreter whose installed packages to read (default: the one running ariadne)")
    p.add_argument("--timeout", type=float, default=None, help="seconds for the metadata probe (default 60)")
    p.add_argument("--fail-on", choices=FAIL_ON, default="none",
                   help="exit 1 when: restrictive (target more restrictive), copyleft (any weak/strong "
                        "copyleft), strong-copyleft, unknown (any unclassified); default none")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_licenses)
