"""CycloneDX 1.5 SBOM of a repo's declared Python dependencies.

Reads the dependency manifests of ``--repo`` (requirements*.txt / .in, pyproject.toml incl.
Poetry, Pipfile, setup.cfg, setup.py; tox.ini only with ``--include-tox``) with the same
line scanner as ``ariadne deps`` (nothing is executed) and writes one CycloneDX 1.5 JSON
document: one ``library`` component per distribution with a ``pkg:pypi/<name>@<version>``
purl, scope ``required`` (runtime groups) or ``optional`` (extras, dev/test groups, build
requirements), and one ``ariadne:declared`` property per declaration (manifest, line,
group, requirement as written, redacted).

Versions: with ``--python`` each distribution's installed version and license are read from
that interpreter (``importlib.metadata`` in a subprocess with a timeout); otherwise an exact
pin (``==1.2.3``) is used; else the component has no version.

``--run RUN_DIR`` annotates the components a migration run touches: the spec's source and
target packages (``ariadne:migration:role``) and requirements added/removed by the run's
``diff.patch`` in manifest files (``ariadne:migration:change``).

Output is deterministic: components and properties are sorted, there is no timestamp unless
``--timestamp``, and ``serialNumber`` is a UUID derived from the sha256 of the content
(``--random-serial`` for a random one).

Usage::

    ariadne sbom --repo workspace/targets/simple-salesforce                 # SBOM on stdout
    ariadne sbom --repo REPO --python REPO_VENV/bin/python --out sbom.json  # resolved versions
    ariadne sbom --repo REPO --run runs/offline-migrate-final               # migration annotations

Exit codes: 0 written, 2 bad input. ``--out`` writes the file and prints a JSON summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tomllib
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "sbom",
    "summary": "CycloneDX 1.5 JSON SBOM from a repo's manifests (purls, optional resolved versions/licenses via "
               "--python, --run migration annotations), deterministic serialNumber",
    "commands": ["sbom"],
}

DEFAULTS: dict[str, Any] = {"python_timeout_s": 60}
SPEC_VERSION = "1.5"
_RUNTIME_GROUPS = frozenset({"requirements", "project.dependencies", "options.install_requires",
                             "install_requires", "packages", "tool.poetry.dependencies"})
_NON_RUNTIME_FILE = re.compile(r"(dev|test|doc|lint|ci|build|constraint)", re.I)
_EXACT_PIN = re.compile(r"^===?\s*([\w.+!-]+)$")
_KEY_VALUE = re.compile(r"""=\s*(['"])([^'"]*)\1""")
_KEY_VERSION = re.compile(r"""\bversion\s*=\s*(['"])([^'"]*)\1""")
_LINE_NAME = re.compile(r"""^\s*['"]?([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(?:\[[^\]]*\])?\s*(?:[=<>!~;@'",]|$)""")


def _specifier(entry: Any) -> str:
    """Version constraint of a manifest entry as written ("" when none)."""
    from ariadne.features._deps_update_scan import parse_requirement

    if entry.style == "key":
        m = _KEY_VERSION.search(entry.text) or _KEY_VALUE.search(entry.text)
        value = m.group(2).strip() if m else ""
        return "" if value == "*" else value
    req = parse_requirement(entry.text.rstrip("\\ ").strip())
    return req.spec if req else ""


def _is_runtime(entry: Any) -> bool:
    if entry.group not in _RUNTIME_GROUPS:
        return False
    return not (entry.kind == "requirements" and _NON_RUNTIME_FILE.search(entry.path))


def collect_dependencies(repo: Path, *, include_tox: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """Every declared dependency of ``repo`` (self-references such as ``pkg[test]`` in the
    project's own extras excluded) and the manifests that could not be parsed."""
    from ariadne.features._deps_update_scan import canonical, scan
    from ariadne.features.deps_update import DEFAULTS as DEPS_DEFAULTS
    from ariadne.features.deps_update import find_manifests

    deps: list[dict[str, Any]] = []
    errors: list[str] = []
    skip = {"python", canonical(_root_component(repo)["name"])}
    for rel, kind in find_manifests(repo, DEPS_DEFAULTS):
        if kind == "tox.ini" and not include_tox:
            continue
        try:
            entries = scan(rel, kind, (repo / rel).read_text(encoding="utf-8", errors="replace"))
        except (ValueError, SyntaxError, tomllib.TOMLDecodeError) as e:
            errors.append(f"{rel}: {type(e).__name__}: {str(e)[:120]}")
            continue
        for e in entries:
            if not e.name or canonical(e.name) in skip:
                continue
            deps.append({"name": e.name, "canonical": canonical(e.name), "specifier": _specifier(e),
                         "manifest": rel, "kind": kind, "group": e.group, "line": e.line, "text": e.text,
                         "runtime": _is_runtime(e)})
    return deps, errors


def _changed_names(patch_text: str) -> tuple[set[str], set[str]]:
    """Canonical names of requirements added and removed in manifest files of a diff."""
    from ariadne.features._deps_update_scan import canonical, manifest_kind
    from ariadne.features._undo_run_patch import PatchError, parse_patch

    try:
        patches = parse_patch(patch_text)
    except PatchError as e:
        raise ValueError(f"diff.patch: {e}") from e
    added: set[str] = set()
    removed: set[str] = set()
    for fp in patches:
        if not manifest_kind(fp.new_path or fp.old_path or ""):
            continue
        for hunk in fp.hunks:
            for tag, text in hunk.lines:
                m = _LINE_NAME.match(text) if tag in "+-" else None
                if m and not text.lstrip().startswith(("#", "[")):
                    (added if tag == "+" else removed).add(canonical(m.group(1)))
    return added - removed, removed - added


def run_annotations(run_dir: Path) -> dict[str, Any]:
    """Source/target packages of a run's spec and the requirements its diff.patch added/removed."""
    from ariadne.features._deps_update_scan import canonical
    from ariadne.features.deps_update import resolve_target

    run_dir = Path(run_dir).expanduser().resolve()
    plan_path = run_dir / "plan.json"
    if not plan_path.is_file():
        raise ValueError(f"{run_dir} has no plan.json (needed for the run's spec)")
    try:
        spec = json.loads(plan_path.read_text(encoding="utf-8")).get("spec")
    except (json.JSONDecodeError, AttributeError) as e:
        raise ValueError(f"{plan_path} is not a plan JSON object: {e}") from e
    if not isinstance(spec, dict):
        raise ValueError(f"{plan_path} has no spec object")
    target = resolve_target(spec, None, None, None)
    patch = run_dir / "diff.patch"
    added, removed = _changed_names(patch.read_text(encoding="utf-8", errors="replace")) if patch.is_file() \
        else (set(), set())
    return {"run": run_dir.name, "spec": str(spec.get("id", "")),
            "roles": {canonical(target.from_pkg): "source", canonical(target.to_pkg): "target"},
            "added": added, "removed": removed, "has_patch": patch.is_file()}


def purl(name: str, version: str | None) -> str:
    """``pkg:pypi/<normalised name>[@version]``."""
    from ariadne.features._deps_update_scan import canonical

    return f"pkg:pypi/{canonical(name)}" + (f"@{version}" if version else "")


def _license_entry(meta: dict[str, Any]) -> list[dict[str, Any]]:
    from ariadne.features._license_check_probe import SPDX_IDS, classify

    info = classify(meta)
    text = info.get("license")
    if not text:
        return []
    if info["evidence"] == "License-Expression":
        return [{"license": {"id": text}}] if text in SPDX_IDS else [{"expression": text}]
    return [{"license": {"id": text}}] if text in SPDX_IDS else [{"license": {"name": text}}]


def _prop(name: str, value: Any) -> dict[str, str]:
    from ariadne.guard.policy import redact

    return {"name": name, "value": redact(str(value))}


def build_component(name: str, decls: list[dict[str, Any]], meta: dict[str, Any] | None,
                    notes: dict[str, Any] | None) -> dict[str, Any]:
    """One CycloneDX component for all declarations of a distribution."""
    pins = sorted({m.group(1) for d in decls if (m := _EXACT_PIN.match(d["specifier"].replace(" ", "")))})
    if meta and meta.get("found") and meta.get("version"):
        version, source = str(meta["version"]), "installed"
    elif len(pins) == 1:
        version, source = pins[0], "pinned"
    else:
        version, source = None, "unresolved"
    ref = purl(name, version)
    comp: dict[str, Any] = {"type": "library", "bom-ref": ref, "name": name}
    if version:
        comp["version"] = version
    comp["purl"] = ref
    comp["scope"] = "required" if any(d["runtime"] for d in decls) else "optional"
    if meta and meta.get("found"):
        lic = _license_entry(meta)
        if lic:
            comp["licenses"] = lic
    props = [_prop("ariadne:declared", f"{d['manifest']}:{d['line']} [{d['group']}] {d['text']}") for d in decls]
    props.append(_prop("ariadne:version-source", source))
    if notes:
        key = decls[0]["canonical"]
        if key in notes["roles"]:
            props.append(_prop("ariadne:migration:role", notes["roles"][key]))
        if key in notes["added"]:
            props.append(_prop("ariadne:migration:change", "added-by-run"))
        if key in notes["removed"]:
            props.append(_prop("ariadne:migration:change", "removed-by-run"))
    comp["properties"] = sorted(props, key=lambda p: (p["name"], p["value"]))
    return comp


def _root_component(repo: Path) -> dict[str, Any]:
    name, version = repo.name, None
    pyproject = repo / "pyproject.toml"
    if pyproject.is_file():
        try:
            project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project") or {}
        except tomllib.TOMLDecodeError:
            project = {}
        name = str(project.get("name") or name)
        version = project.get("version")
    root: dict[str, Any] = {"type": "application", "bom-ref": f"root:{name}", "name": name}
    if isinstance(version, str):
        root["version"] = version
    return root


def _group(deps: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for d in deps:
        out.setdefault(d["canonical"], []).append(d)
    return out


def content_serial(bom: dict[str, Any]) -> str:
    """``urn:uuid:`` derived from the sha256 of the BOM content (serial and timestamp excluded)."""
    body = {k: v for k, v in bom.items() if k != "serialNumber"}
    body["metadata"] = {k: v for k, v in bom.get("metadata", {}).items() if k != "timestamp"}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).digest()
    return f"urn:uuid:{uuid.UUID(bytes=digest[:16], version=5)}"


def build_sbom(repo: Path, *, python: Path | None = None, run_dir: Path | None = None,
               include_tox: bool = False, timeout: float = DEFAULTS["python_timeout_s"],
               random_serial: bool = False, timestamp: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """(CycloneDX document, run summary) for ``repo``."""
    from ariadne.features._license_check_probe import probe

    repo = Path(repo).expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"--repo {repo} is not a directory")
    root = _root_component(repo)
    deps, errors = collect_dependencies(repo, include_tox=include_tox)
    groups = _group(deps)
    names = {key: sorted(d["name"] for d in decls)[0] for key, decls in groups.items()}
    meta = probe(python, sorted(names.values()), timeout) if python else {}
    notes = run_annotations(run_dir) if run_dir else None
    components = [build_component(names[k], groups[k], meta.get(names[k]), notes) for k in sorted(groups)]
    metadata: dict[str, Any] = {"tools": {"components": [{"type": "application", "name": "ariadne"}]},
                                "component": root}
    if notes:
        metadata["properties"] = sorted(
            [_prop("ariadne:run", notes["run"]), _prop("ariadne:spec", notes["spec"])]
            + [_prop(f"ariadne:migration:{role}", name) for name, role in sorted(notes["roles"].items())]
            + [_prop("ariadne:migration:added-not-declared", n) for n in sorted(notes["added"] - set(groups))]
            + [_prop("ariadne:migration:removed-still-declared", n) for n in sorted(notes["removed"] & set(groups))],
            key=lambda p: (p["name"], p["value"]))
    bom: dict[str, Any] = {
        "bomFormat": "CycloneDX", "specVersion": SPEC_VERSION, "version": 1, "metadata": metadata,
        "components": components,
        "dependencies": [{"ref": root["bom-ref"], "dependsOn": sorted(c["bom-ref"] for c in components)}]
        + [{"ref": c["bom-ref"], "dependsOn": []} for c in components],
    }
    bom = {"bomFormat": bom.pop("bomFormat"), "specVersion": bom.pop("specVersion"),
           "serialNumber": f"urn:uuid:{uuid.uuid4()}" if random_serial else content_serial(bom), **bom}
    if timestamp:
        metadata["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {"repo": str(repo), "components": len(components),
               "required": sum(1 for c in components if c["scope"] == "required"),
               "with_version": sum(1 for c in components if "version" in c),
               "manifests": sorted({d["manifest"] for d in deps}), "errors": errors,
               "serialNumber": bom["serialNumber"]}
    if notes:
        summary["migration"] = {"roles": notes["roles"], "added": sorted(notes["added"]),
                                "removed": sorted(notes["removed"])}
    return bom, summary


def cmd_sbom(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "sbom", DEFAULTS)
    bom, summary = build_sbom(args.repo, python=args.python, run_dir=args.run, include_tox=args.include_tox,
                              timeout=float(args.timeout or conf["python_timeout_s"]),
                              random_serial=args.random_serial, timestamp=args.timestamp)
    text = json.dumps(bom, indent=2) + "\n"
    if args.out:
        out = args.out.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        _emit({"out": str(out), **summary})
    else:
        print(text, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("sbom", help="CycloneDX 1.5 JSON SBOM of a repo's declared dependencies",
                       description="Generate a deterministic CycloneDX 1.5 SBOM from requirements, pyproject, "
                                   "Pipfile and setup.cfg/py; --python resolves installed versions and licenses, "
                                   "--run marks the packages a migration run changed.")
    p.add_argument("--repo", type=Path, required=True, help="repository to describe")
    p.add_argument("--python", type=Path, default=None,
                   help="interpreter whose installed versions/licenses to record (e.g. the repo's venv python)")
    p.add_argument("--run", type=Path, default=None, help="run directory whose migration to annotate")
    p.add_argument("--include-tox", action="store_true", help="also include tox.ini testenv deps")
    p.add_argument("--timeout", type=float, default=None, help="seconds for the --python probe (default 60)")
    p.add_argument("--random-serial", action="store_true", help="random serialNumber instead of a content hash")
    p.add_argument("--timestamp", action="store_true", help="add metadata.timestamp (makes output non-reproducible)")
    p.add_argument("--out", type=Path, default=None, help="write the SBOM here and print a JSON summary")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_sbom)
