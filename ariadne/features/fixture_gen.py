"""Synthetic benchmark repo generator: a realistic package with exactly known true sites.

From a MigrationSpec, ``ariadne fixture`` writes a small Python package into ``--out``
whose modules use the spec's ``source_api`` in varied shapes, together with a pytest
suite and ``ground_truth.json`` listing every true site. It is the controlled target for
measuring retrieval recall and for exercising a full migrate run end to end.

Usage::

    ariadne fixture --spec specs/requests-to-httpx.json --out /tmp/bench
    ariadne fixture --spec specs/requests-to-httpx.json --out /tmp/bench --modules 20 --seed 7
    ariadne fixture --spec ... --out /tmp/bench --shapes exception_tuple,dispatch_table,lazy_import
    ariadne fixture --spec ... --out /tmp/bench --force --run-tests   # regenerate, then run its pytest
    ariadne fixture --list-shapes

What the repo contains
    * ``<package>/`` and ``<package>/integrations/``: N modules. Each API module picks an
      import style (``import x``, ``import x as y``, ``from x import a, b as c`` incl.
      multi-line, a mix, a guarded ``try: import x``, ``from x import *``) and several
      usage shapes (direct, multi-line and chained calls, sessions/classes, context
      managers, try/except incl. multi-line tuples and retry loops, raise, annotations,
      isinstance, default arguments, dispatch tables, lambdas, lazy imports, constants).
      Every few modules is clean (no API use). Every module carries decoys that must NOT
      count: comments, strings, f-strings, docstrings, look-alike identifiers and
      attributes, same-named local classes, method calls on instances.
    * ``tests/`` + ``conftest.py``: one test per generated function. The conftest swaps
      the source and target libraries for recording fakes, so the suite is offline and
      stays green before and after a correct migration.
    * ``pyproject.toml`` / ``requirements.txt`` pinning the third-party source library.
    * ``ground_truth.json``: ``truth`` is the sorted ``[path, line]`` list in the exact
      shape ``eval.groundtruth.ast_ground_truth`` returns (usages plus the first line of
      each import statement); ``sites`` adds kind, symbols and shape per line; ``decoys``
      and ``dependency_pins`` list what is deliberately not a code site.

Output is deterministic: the same spec and ``--seed`` give byte-identical files. After
writing, the generator re-derives the truth with ``ast_ground_truth`` and reports any
disagreement (exit 1); ``--run-tests`` also runs the generated suite through the guard.

``--out`` must be missing or empty; ``--force`` replaces only a directory that holds an
earlier fixture (its ``ground_truth.json`` says so). Paths inside Ariadne's ``runs/`` and
``workspace/`` are refused.

Config (``features.fixture``, all optional): ``modules`` (8), ``seed`` (0), ``package``
(``"benchapp"``), ``shapes_per_module`` (4), ``clean_every`` (5, 0 = never),
``decoys_per_module`` (3), ``verify`` (true), ``test_timeout_s`` (300).
"""
from __future__ import annotations

import argparse
import json
import keyword
import shutil
import sys
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "fixture",
    "summary": "generate a synthetic benchmark package with exact ground_truth.json from a spec (deterministic)",
    "commands": ["fixture"],
}

DEFAULTS: dict[str, Any] = {
    "modules": 8, "seed": 0, "package": "benchapp", "shapes_per_module": 4, "clean_every": 5,
    "decoys_per_module": 3, "verify": True, "test_timeout_s": 300,
}
MAX_MODULES = 500
MAX_LISTED = 50
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PROTECTED_DIRS = ("runs", "workspace")


def _int_in(name: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")
    return value


def _shape_list(raw: str | None) -> list[str]:
    from ariadne.features._fixture_gen_shapes import SHAPES

    if not raw:
        return list(SHAPES)
    names = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = sorted(set(names) - set(SHAPES))
    if unknown or not names:
        raise ValueError(f"unknown shape(s) {unknown or raw!r}; known: {', '.join(SHAPES)}")
    return list(dict.fromkeys(names))


def _options(args: argparse.Namespace, fcfg: dict[str, Any]) -> Any:
    """Validated generation options: CLI flags override ``features.fixture`` config."""
    from ariadne.features._fixture_gen_build import Options

    def pick(flag: str, key: str) -> Any:
        value = getattr(args, flag)
        return fcfg[key] if value is None else value

    package = pick("package", "package")
    if not isinstance(package, str) or not package.isidentifier() or keyword.iskeyword(package) \
            or package in ("tests", "conftest"):
        raise ValueError(f"--package must be a Python identifier (not tests/conftest), got {package!r}")
    return Options(
        n_modules=_int_in("--modules", pick("modules", "modules"), 1, MAX_MODULES),
        seed=_int_in("--seed", pick("seed", "seed"), 0, 2**63 - 1),
        package=package,
        shapes_per_module=_int_in("--shapes-per-module", pick("shapes_per_module", "shapes_per_module"), 1, 20),
        clean_every=_int_in("--clean-every", pick("clean_every", "clean_every"), 0, MAX_MODULES),
        decoys_per_module=_int_in("decoys_per_module", fcfg["decoys_per_module"], 0, 6),
        shapes=_shape_list(args.shapes),
    )


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _prepare_out(out: Path, force: bool) -> Path:
    """Resolve ``out`` and make sure writing there cannot clobber anything we did not create."""
    out = out.expanduser().resolve()
    for name in _PROTECTED_DIRS:
        if _is_within(out, _PROJECT_ROOT / name):
            raise ValueError(f"--out {out} is inside Ariadne's {name}/ directory; choose another path")
    if _is_within(_PROJECT_ROOT, out):
        raise ValueError(f"--out {out} contains the Ariadne project; choose a dedicated directory")
    if out.exists() and not out.is_dir():
        raise ValueError(f"--out {out} exists and is not a directory")
    if out.is_dir() and any(out.iterdir()):
        if not force:
            raise ValueError(f"--out {out} is not empty (use --force to replace an earlier fixture)")
        if not _is_fixture(out):
            raise ValueError(f"--out {out} is not empty and holds no earlier fixture; refusing to replace it")
        shutil.rmtree(out)
    return out


def _is_fixture(path: Path) -> bool:
    from ariadne.features._fixture_gen_build import GENERATOR

    try:
        doc = json.loads((path / "ground_truth.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("generator") == GENERATOR


def write_fixture(out: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def verify_fixture(out: Path, spec: Any, truth: dict[str, Any]) -> dict[str, Any]:
    """Compare ``ground_truth.json`` with ``ast_ground_truth`` (lines and per-line symbols)."""
    from ariadne.eval.groundtruth import ast_ground_truth_detail

    gt = ast_ground_truth_detail(out, spec)
    ast_lines = set(gt.usages) | set(gt.import_spans)
    expected = {(p, n) for p, n in truth["truth"]}
    ast_symbols: dict[tuple[str, int], set[str]] = {}
    for entry, usages in gt.symbols.items():
        for key in usages:
            ast_symbols.setdefault(key, set()).add(entry)
    symbol_mismatches = [
        {"path": s["path"], "line": s["line"], "expected": sorted(s["symbols"]),
         "ast": sorted(ast_symbols.get((s["path"], s["line"]), set()))}
        for s in truth["sites"]
        if s["kind"] == "usage" and set(s["symbols"]) != ast_symbols.get((s["path"], s["line"]), set())
    ]
    missing, unexpected = sorted(expected - ast_lines), sorted(ast_lines - expected)
    return {
        "agree": not (missing or unexpected or symbol_mismatches or gt.parse_errors),
        "n_expected": len(expected),
        "n_ast": len(ast_lines),
        "missing_from_ast": [list(k) for k in missing[:MAX_LISTED]],
        "unexpected_in_ast": [list(k) for k in unexpected[:MAX_LISTED]],
        "symbol_mismatches": symbol_mismatches[:MAX_LISTED],
        "parse_errors": gt.parse_errors[:MAX_LISTED],
    }


def run_generated_tests(out: Path, cfg: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Run the fixture's pytest suite through the guard (offline SIE)."""
    import subprocess

    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard, redact

    log = EventLog(None)
    sie = SIE(cfg, log, mode="offline")
    argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    try:
        proc = Guard(cfg, sie, log, repo=out).run(argv, cwd=out, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"passed": False, "returncode": None, "error": f"timed out after {timeout}s"}
    finally:
        sie.close()
    tail = (proc.stdout or proc.stderr or "").strip().splitlines()[-15:]
    return {"passed": proc.returncode == 0, "returncode": proc.returncode, "tail": [redact(t) for t in tail]}


def _list_shapes() -> dict[str, Any]:
    from ariadne.features._fixture_gen_shapes import SHAPES

    return {"shapes": [{"name": s.name, "needs": s.needs, "doc": s.doc} for s in SHAPES.values()]}


def cmd_fixture(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    if args.list_shapes:
        _emit(_list_shapes())
        return 0
    if args.spec is None or args.out is None:
        raise ValueError("--spec and --out are required (or use --list-shapes)")
    from ariadne.features._fixture_gen_build import build_fixture
    from ariadne.pipeline import load_spec

    cfg = _config(args)
    fcfg = feature_config(cfg, FEATURE["name"], DEFAULTS)
    spec = load_spec(args.spec)
    opts = _options(args, fcfg)
    fixture = build_fixture(spec, opts)
    out = _prepare_out(args.out, args.force)
    write_fixture(out, fixture.files)

    result: dict[str, Any] = {
        "out": str(out), "spec": spec.id, "seed": opts.seed, "package": opts.package,
        "ground_truth": str(out / "ground_truth.json"), **fixture.truth["counts"],
        "by_shape": fixture.truth["by_shape"], "by_style": fixture.truth["by_style"],
        "skipped_source_api": fixture.truth["skipped_source_api"],
    }
    ok = True
    if fcfg["verify"] and not args.no_verify:
        result["verify"] = verify_fixture(out, spec, fixture.truth)
        ok = result["verify"]["agree"]
    if args.run_tests:
        result["tests_run"] = run_generated_tests(out, cfg, float(fcfg["test_timeout_s"]))
        ok = ok and result["tests_run"]["passed"]
    _emit(result)
    return 0 if ok else 1


def register(sub: Any) -> None:
    p = sub.add_parser(
        "fixture", help="generate a synthetic benchmark repo with exact ground truth from a spec",
        description="Write a deterministic Python package using the spec's source API in varied shapes "
                    "(plus decoys, tests and ground_truth.json) into --out.",
    )
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON, e.g. specs/requests-to-httpx.json")
    p.add_argument("--out", type=Path, default=None, help="output directory (missing or empty)")
    p.add_argument("--modules", type=int, default=None, help=f"number of modules (default 8, max {MAX_MODULES})")
    p.add_argument("--seed", type=int, default=None, help="random seed; same seed = identical files (default 0)")
    p.add_argument("--package", default=None, help="package name (default benchapp)")
    p.add_argument("--shapes", default=None, help="comma-separated usage shapes to use (default: all; see --list-shapes)")
    p.add_argument("--shapes-per-module", type=int, default=None, help="usage shapes per API module (default 4)")
    p.add_argument("--clean-every", type=int, default=None,
                   help="every Nth module uses no API at all (default 5; 0 = never)")
    p.add_argument("--force", action="store_true", help="replace --out if it holds an earlier fixture")
    p.add_argument("--no-verify", action="store_true", help="skip the ast_ground_truth agreement check")
    p.add_argument("--run-tests", action="store_true", help="run the generated pytest suite (through the guard)")
    p.add_argument("--list-shapes", action="store_true", help="print the available usage shapes and exit")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. --set features.fixture.decoys_per_module=5")
    p.set_defaults(func=cmd_fixture)
