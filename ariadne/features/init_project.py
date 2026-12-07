"""Scaffold an Ariadne config for a target repo: detect what the defaults cannot know.

Usage::

    ariadne init --repo path/to/repo                               # print the proposal (dry run)
    ariadne init --repo R --write --out config/myrepo.json         # write the overlay
    ariadne init --repo R --write --out cfg.json --merged --force  # full config, usable as --config

It reads the repo (never runs anything in it) and detects:

* **test runners**  pytest (pyproject ``[tool.pytest.ini_options]``, pytest.ini, setup.cfg
  ``[tool:pytest]``, tox.ini ``[pytest]``, conftest.py, test deps, tox commands), tox, nox and
  unittest, with the evidence for each, plus ``testpaths`` and test directories;
* **interpreters**  an Ariadne venv in ``workspace/venvs/<repo name>``, poetry cache envs and
  in-repo ``.venv``/``venv``/``env`` (version read from ``pyvenv.cfg``). An interpreter inside the
  target repo is reported but never proposed: the guard refuses to run it;
* **source packages**  flat or ``src`` layout packages and top-level modules;
* **manifests**  dependency manifests (the ``deps`` feature's discovery);
* **applicable specs**  for every spec in specs/: files importing its source modules, then an AST
  reference scan of those files (the ``residue`` scanner): ``yes`` (source API used), ``maybe``
  (only imported) or ``no``.

It prints the **overlay**: only the config keys that differ from the current config and should be
set (``act.test_command``, ``act.python``, ``index.exclude_dirs``), the same as ``--set`` arguments,
and suggested next commands. ``--write --out FILE`` writes the overlay (``--merged``: the full
effective config, which ``--config FILE`` accepts). An existing FILE is only replaced with
``--force``, and config/ariadne.json is never written. Without ``--write`` nothing is written.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "init",
    "summary": "scaffold a config for a target repo: detect test runner, interpreter, packages, manifests "
               "and applicable specs; print the overlay, --write --out FILE writes it",
    "commands": ["init"],
}

DEFAULTS: dict[str, Any] = {"pytest_command": ["python", "-m", "pytest", "-x", "-q"], "max_spec_files": 10}
_IMPORT_KINDS = {"import", "import-alias", "from-import"}


def _parse_sources(repo: Path) -> tuple[dict[str, tuple[str, set[str]]], list[dict[str, str]]]:
    """{rel: (source, imported modules)} for every Python file, and the files that failed to parse."""
    from ariadne.eval.groundtruth import _read_source
    from ariadne.features._init_project_detect import imported_modules, iter_py_files

    parsed: dict[str, tuple[str, set[str]]] = {}
    errors: list[dict[str, str]] = []
    for path in iter_py_files(repo):
        rel = path.relative_to(repo).as_posix()
        try:
            src = _read_source(path)
            parsed[rel] = (src, imported_modules(src))
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": type(e).__name__})
    return parsed, errors


def _imports_any(mods: set[str], roots: set[str]) -> set[str]:
    return {r for r in roots for m in mods if m == r or m.startswith(r + ".")}


def spec_usage(spec: dict[str, Any], parsed: dict[str, tuple[str, set[str]]], max_files: int) -> dict[str, Any]:
    """How much of ``spec``'s source API the parsed repo imports and references."""
    from ariadne.features._init_project_detect import module_roots
    from ariadne.features._residue_scan_ast import scan_source

    entries = sorted({str(e).strip() for e in spec.get("source_api") or [] if str(e).strip()})
    roots = module_roots(entries)
    importing = {rel: _imports_any(mods, roots) for rel, (_src, mods) in parsed.items()}
    importing = {rel: hit for rel, hit in importing.items() if hit}
    refs: list[Any] = []
    for rel in sorted(importing):
        try:
            refs.extend(scan_source(parsed[rel][0], rel, entries))
        except (SyntaxError, ValueError, RecursionError):
            continue
    uses = [r for r in refs if r.category in ("code", "test") and r.kind not in _IMPORT_KINDS]
    applies = "yes" if uses else "maybe" if importing else "no"
    use_files = Counter(r.path for r in uses)
    return {"id": spec.get("id"), "title": spec.get("title", ""), "applies": applies,
            "source_modules": sorted(roots),
            "imported_modules": sorted({m for hit in importing.values() for m in hit}),
            "n_importing_files": len(importing), "n_uses": len(uses),
            "uses_by_category": dict(Counter(r.category for r in uses)),
            "top_symbols": dict(Counter(r.symbol for r in uses).most_common(5)),
            "files": [f for f, _ in use_files.most_common(max_files)] or sorted(importing)[:max_files]}


def detect_specs(repo: Path, cfg: dict[str, Any], specs_dir: Path | None, max_files: int
                 ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Usage report for every loadable spec in the catalog, applicable ones first."""
    from ariadne.features.spec_catalog import load_catalog, spec_dir

    parsed, errors = _parse_sources(repo)
    rows = []
    for entry in load_catalog(spec_dir(cfg, specs_dir)):
        if entry.spec is None:
            continue
        row = spec_usage(entry.spec, parsed, max_files)
        row["file"] = str(entry.path)
        rows.append(row)
    order = {"yes": 0, "maybe": 1, "no": 2}
    rows.sort(key=lambda r: (order[r["applies"]], -r["n_uses"], str(r["id"])))
    return rows, errors


def detect(repo: Path, cfg: dict[str, Any], specs_dir: Path | None, opts: dict[str, Any]) -> dict[str, Any]:
    """Everything ``init`` detects about ``repo``."""
    from ariadne.core.config import ROOT
    from ariadne.features import feature_config
    from ariadne.features._init_project_detect import (detect_interpreters, detect_packages,
                                                       detect_test_runners, find_test_dirs, pytest_testpaths,
                                                       read_toml)
    from ariadne.features.deps_update import DEFAULTS as DEPS_DEFAULTS, find_manifests

    pyproject = read_toml(repo / "pyproject.toml")
    tdirs = find_test_dirs(repo)
    conftests = [p.relative_to(repo).as_posix() for d in ["."] + tdirs for p in [repo / d / "conftest.py"]
                 if p.is_file()]
    specs, parse_errors = detect_specs(repo, cfg, specs_dir, int(opts["max_spec_files"]))
    return {
        "test_runners": detect_test_runners(repo, pyproject, conftests),
        "testpaths": pytest_testpaths(repo, pyproject),
        "test_dirs": tdirs,
        "interpreters": detect_interpreters(repo, pyproject, ROOT / "workspace" / "venvs"),
        "project_name": (pyproject.get("project") or {}).get("name")
        or ((pyproject.get("tool") or {}).get("poetry") or {}).get("name"),
        "source": detect_packages(repo),
        "manifests": [{"path": p, "kind": k}
                      for p, k in find_manifests(repo, feature_config(cfg, "deps", DEPS_DEFAULTS))],
        "specs": specs,
        "parse_errors": parse_errors,
    }


def propose_test_command(det: dict[str, Any], base: list[str], pytest_cmd: list[str]) -> tuple[list[str], list[str]]:
    """(test argv, notes). pytest also runs unittest suites and is the runner the guard allows."""
    runners = det["test_runners"]
    notes: list[str] = []
    cmd = list(base) if base and any("pytest" in str(a) for a in base) else list(pytest_cmd)
    if not runners:
        notes.append("no test runner configuration found; assuming pytest")
    elif "pytest" not in runners:
        found = ", ".join(sorted(runners))
        notes.append(f"found {found} but no pytest config; pytest also runs unittest-style tests and is the "
                     "runner the guard allow-lists (tox/nox would build their own environments)")
    if not det["testpaths"] and len(det["test_dirs"]) == 1 and det["test_dirs"][0] not in cmd:
        cmd.append(det["test_dirs"][0])
        notes.append(f"no pytest testpaths configured: limiting collection to {det['test_dirs'][0]}/")
    return cmd, notes


def build_overlay(det: dict[str, Any], repo: Path, base: dict[str, Any], opts: dict[str, Any]
                  ) -> tuple[dict[str, Any], list[str]]:
    """(overlay of keys that should change from ``base``, warnings)."""
    from ariadne.features._init_project_detect import EXCLUDE_CANDIDATES

    act, index = base.get("act") or {}, base.get("index") or {}
    overlay: dict[str, Any] = {}
    cmd, warnings = propose_test_command(det, list(act.get("test_command") or []), list(opts["pytest_command"]))
    if cmd != list(act.get("test_command") or []):
        overlay.setdefault("act", {})["test_command"] = cmd
    usable = [i for i in det["interpreters"] if not i["inside_repo"]]
    inside = [i for i in det["interpreters"] if i["inside_repo"]]
    if usable:
        if act.get("python") != usable[0]["path"]:
            overlay.setdefault("act", {})["python"] = usable[0]["path"]
    elif inside:
        warnings.append(f"interpreter {inside[0]['path']} is inside the target repo, and the guard refuses to run it; "
                        "create a venv under workspace/venvs/<repo name> with the repo's dependencies and re-run init")
    else:
        warnings.append("no virtualenv found for the repo: tests will run with `python` from PATH, which may "
                        "lack the repo's dependencies")
    excluded = list(index.get("exclude_dirs") or [])
    extra = [d for d in EXCLUDE_CANDIDATES if d not in excluded and (repo / d).is_dir()]
    if extra:
        overlay.setdefault("index", {})["exclude_dirs"] = excluded + extra
    if det["parse_errors"]:
        warnings.append(f"{len(det['parse_errors'])} Python file(s) could not be parsed and were not scanned for specs")
    return overlay, warnings


def flatten(overlay: dict[str, Any], prefix: str = "") -> list[str]:
    """``dotted.key=JSON`` strings for ``--set``."""
    out: list[str] = []
    for k, v in overlay.items():
        key = f"{prefix}{k}"
        out += flatten(v, key + ".") if isinstance(v, dict) else [f"{key}={json.dumps(v)}"]
    return out


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in overlay.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def next_steps(repo: Path, specs: list[dict[str, Any]], out: Path | None, merged: bool,
               set_args: list[str]) -> list[str]:
    """Suggested commands: with a merged config file ``--config FILE``, else the overlay as ``--set``."""
    import shlex

    if out is not None and merged:
        cfg_arg = f" --config {shlex.quote(str(out))}"
    else:
        cfg_arg = "".join(f" --set {shlex.quote(a)}" for a in set_args)
    steps = [f"ariadne doctor --repo {shlex.quote(str(repo))}{cfg_arg}"]
    for s in [s for s in specs if s["applies"] == "yes"][:3]:
        steps.append(f"ariadne plan --repo {shlex.quote(str(repo))} --spec {shlex.quote(s['file'])}{cfg_arg}")
    return steps


def write_config(path: Path, data: dict[str, Any], force: bool) -> Path:
    """Write ``data`` to ``path``; never config/ariadne.json, never an existing file without ``force``."""
    from ariadne.core.config import DEFAULT_CONFIG

    target = path.expanduser().resolve()
    if target == DEFAULT_CONFIG.resolve():
        raise ValueError(f"refusing to write {DEFAULT_CONFIG}: init writes a separate file (choose another --out)")
    if target.is_dir():
        raise ValueError(f"--out {target} is a directory")
    if target.exists() and not force:
        raise ValueError(f"{target} exists; pass --force to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return target


def init_report(repo: Path, cfg: dict[str, Any], opts: dict[str, Any], specs_dir: Path | None = None
                ) -> dict[str, Any]:
    """Detection, overlay, ``--set`` args and warnings for ``repo`` against the base ``cfg``."""
    from ariadne.guard.policy import redact

    if not repo.is_dir():
        raise ValueError(f"repo is not a directory: {repo}")
    det = detect(repo, cfg, specs_dir, opts)
    overlay, warnings = build_overlay(det, repo, cfg, opts)
    return {"repo": str(repo), "detected": json.loads(redact(json.dumps(det, default=str))), "overlay": overlay,
            "set_args": flatten(overlay), "warnings": [redact(w) for w in warnings],
            "applicable_specs": [s["id"] for s in det["specs"] if s["applies"] == "yes"]}


def cmd_init(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    opts = feature_config(cfg, "init", DEFAULTS)
    if args.write and args.out is None:
        raise ValueError("--write needs --out FILE")
    if (args.force or args.merged) and not args.out:
        raise ValueError("--force and --merged only apply with --out FILE")
    repo = args.repo.expanduser().resolve()
    report = init_report(repo, cfg, opts, args.specs_dir)
    data = deep_merge(cfg, report["overlay"]) if args.merged else report["overlay"]
    report["next_steps"] = next_steps(repo, report["detected"]["specs"], args.out, args.merged,
                                      report["set_args"])
    if args.write:
        report["written"] = str(write_config(args.out, data, args.force))
    elif args.out is not None:
        report["would_write"] = str(args.out.expanduser().resolve())
        report["note"] = "dry run: pass --write to write the file"
    report["output_kind"] = "merged" if args.merged else "overlay"
    _emit(report)
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("init", help="scaffold a config for a target repo (test command, interpreter, excludes, "
                                    "applicable specs); dry run unless --write --out FILE")
    _common(p, spec=False)
    p.add_argument("--out", type=Path, default=None, help="config file to write (with --write)")
    p.add_argument("--write", action="store_true", help="really write --out (default: print only)")
    p.add_argument("--force", action="store_true", help="replace --out if it exists")
    p.add_argument("--merged", action="store_true",
                   help="write the full effective config (base + overlay) instead of only the overlay")
    p.add_argument("--specs-dir", type=Path, default=None, help="spec catalog to check (default: specs/)")
    p.set_defaults(func=cmd_init)
