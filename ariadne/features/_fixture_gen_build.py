"""Generation engine for ``ariadne fixture``: plans modules, renders files, records ground truth.

``build_fixture`` is pure (no I/O): it returns every file's text plus the ground-truth
document, all derived from ``random.Random(f"{spec.id}:{seed}")`` so the same spec and
seed always give byte-identical output.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ariadne.core.types import MigrationSpec
from ariadne.features._fixture_gen_files import (
    conftest_text,
    package_init_text,
    pyproject_text,
    render_test_module,
)
from ariadne.features._fixture_gen_model import (
    SCAFFOLD_MODULES,
    STYLES,
    Api,
    ApiKind,
    Binder,
    Line,
    decoy,
    module_paths,
    parse_apis,
    plain,
    reserved,
    split_module,
    star_candidates,
)
from ariadne.features._fixture_gen_shapes import (
    SHAPES,
    Block,
    Case,
    Ctx,
    clean_helper,
    decoy_blocks,
    module_docstring,
    usable,
)

GENERATOR = "ariadne fixture"
FORMAT_VERSION = 1
NOUNS: tuple[str, ...] = (
    "billing", "inventory", "notifications", "accounts", "reports", "webhooks", "search", "orders",
    "shipping", "payments", "catalog", "metrics", "storage", "feeds", "geocoding", "invoices", "pricing",
    "reviews", "tickets", "uploads", "weather", "exchange", "audit", "profiles", "alerts", "tracking",
    "ledger", "coupons", "media", "translations", "health", "scheduler", "identity", "carts", "leads",
    "contracts", "warehouses", "routes", "forecasts", "subscriptions",
)
SUBPACKAGE = "integrations"


@dataclass
class Options:
    """Generation knobs (validated by ``fixture_gen._options``)."""
    n_modules: int = 8
    seed: int = 0
    package: str = "benchapp"
    shapes_per_module: int = 4
    clean_every: int = 5
    decoys_per_module: int = 3
    shapes: list[str] = field(default_factory=lambda: list(SHAPES))


@dataclass
class Module:
    path: str
    dotted: str
    style: str
    clean: bool
    lines: list[Line]
    cases: list[Case]
    shapes: list[str]


@dataclass
class Fixture:
    files: dict[str, str]
    truth: dict[str, Any]


def _nouns(n: int, rng: random.Random) -> list[str]:
    pool = list(NOUNS)
    rng.shuffle(pool)
    return [pool[i % len(pool)] + (f"_{i // len(pool) + 1}" if i >= len(pool) else "") for i in range(n)]


def _styles(n: int, rng: random.Random, star_ok: bool) -> list[str]:
    """Every style appears once (shuffled) before any repeats."""
    base = [s for s in STYLES if star_ok or s != "star"]
    out: list[str] = []
    while len(out) < n:
        batch = base[:]
        rng.shuffle(batch)
        out += batch
    return out[:n]


def _pool(apis: list[Api], binder: Binder) -> dict[ApiKind, list[Api]]:
    pool: dict[ApiKind, list[Api]] = {}
    for a in apis:
        if binder.accepts(a):
            pool.setdefault(a.kind, []).append(a)
    return pool


def _choose_shapes(candidates: list[str], queue: list[str], k: int, rng: random.Random) -> list[str]:
    """Take uncovered shapes from ``queue`` first (repo-wide coverage), then random ones."""
    chosen: list[str] = []
    for _ in range(min(k, len(candidates))):
        name = next((s for s in queue if s in candidates and s not in chosen), None)
        if name is not None:
            queue.remove(name)
        else:
            name = rng.choice([s for s in candidates if s not in chosen])
        chosen.append(name)
    return chosen


class _Planner:
    """Holds the repo-wide state (rng, coverage queue) while modules are generated."""

    def __init__(self, spec: MigrationSpec, apis: list[Api], opts: Options):
        self.spec, self.apis, self.opts = spec, apis, opts
        self.rng = random.Random(f"{spec.id}:{opts.seed}")
        self.stars = star_candidates(apis)
        full = {k: [a for a in apis if a.kind == k] for k in ("function", "class", "exception", "constant")}
        self.allowed = [s for s in opts.shapes if usable(SHAPES[s], full)]  # type: ignore[arg-type]
        if not self.allowed:
            kinds = sorted({a.kind for a in apis})
            raise ValueError(f"none of the shapes {opts.shapes} fit the spec's API kinds {kinds}")
        self.queue = self.allowed[:]
        self.rng.shuffle(self.queue)
        self.methods = sorted({a.leaf for a in apis if a.kind == "function"})
        self.roots = frozenset(a.root for a in apis)

    def _binder(self, style: str) -> tuple[Binder, dict[ApiKind, list[Api]], list[str]]:
        if style == "star":
            module = self.rng.choice(sorted(self.stars))
            binder = Binder(style, self.rng, star_module=module, star_names=self.stars[module], roots=self.roots)
        else:
            binder = Binder(style, self.rng, roots=self.roots)
        pool = _pool(self.apis, binder)
        return binder, pool, [s for s in self.allowed if usable(SHAPES[s], pool)]

    def api_module(self, noun: str, style: str) -> tuple[str, list[Line], list[Case], list[str]]:
        binder, pool, candidates = self._binder(style)
        if not candidates:  # e.g. a star module whose names fit no requested shape
            style = "plain"
            binder, pool, candidates = self._binder(style)
        chosen = _choose_shapes(candidates, self.queue, self.opts.shapes_per_module, self.rng)
        ctx = Ctx(self.rng, noun, binder, pool, self.methods)
        blocks = [SHAPES[name].build(ctx) for name in chosen]
        bound = binder.bound_names() | ctx.extra_bound
        if style == "guarded" and binder.bound_names():
            blocks.append(self._availability_block(noun, sorted(binder.bound_names())[0]))
        blocks += self._decoys(ctx, list(pool.get("function", []) or self.apis), bound)
        mentions = sorted({a.entry for a in self.rng.sample(self.apis, min(2, len(self.apis)))})
        lines = module_docstring(noun, mentions)
        lines += [plain("from __future__ import annotations"), plain(""), plain("import logging"), plain("")]
        imports = binder.import_lines()
        if imports:
            lines += [*imports, plain("")]
        lines.append(plain("log = logging.getLogger(__name__)"))
        return style, self._body(lines, blocks), [c for b in blocks for c in b.cases], chosen

    def clean_module(self, noun: str) -> tuple[list[Line], list[Case]]:
        ctx = Ctx(self.rng, noun, Binder("plain", self.rng), {}, self.methods)
        blocks = [clean_helper(noun), *self._decoys(ctx, self.apis, set())]
        lines = module_docstring(noun, [self.rng.choice(self.apis).entry])
        lines.append(plain("from __future__ import annotations"))
        return self._body(lines, blocks), [c for b in blocks for c in b.cases]

    def _availability_block(self, noun: str, root: str) -> Block:
        """``<root> is not None`` after a guarded import: a bare module reference, not an API usage."""
        fn = f"{noun}_backend_available"
        text = f"    return {root} is not None"
        line = (Line(text, (root,), "usage", "bare_module") if root in self.spec.source_api
                else decoy(text, "bare-module-reference"))
        return Block([plain(f"def {fn}() -> bool:"), line], [Case(f"test_{fn}", [f"assert mod.{fn}() is True"])])

    def _decoys(self, ctx: Ctx, targets: list[Api], bound: set[str]) -> list[Block]:
        shadows = [a for a in self.apis if a.kind in ("class", "exception")
                   and a.leaf not in bound and not reserved(a.leaf)]
        shadow = self.rng.choice(shadows) if shadows else None
        return decoy_blocks(ctx, self.rng.choice(targets), shadow, self.opts.decoys_per_module)

    def _body(self, head: list[Line], blocks: list[Block]) -> list[Line]:
        self.rng.shuffle(blocks)
        lines = list(head)
        for block in blocks:
            lines += [plain(""), plain(""), *block.lines]
        return lines


def _third_party_roots(entries: list[str]) -> list[str]:
    return sorted({e.split(".", 1)[0] for e in entries if "." in e} - set(sys.stdlib_module_names))


def _exports(entries: list[str]) -> dict[str, list[str]]:
    """Module path -> names directly below it (``__all__`` of the fake, for star imports)."""
    out: dict[str, set[str]] = {}
    for e in entries:
        parts = e.split(".")
        if len(parts) < 2 or not all(p.isidentifier() for p in parts):
            continue
        module, rest = split_module(e)
        if len(rest) == 1:
            out.setdefault(module, set()).add(rest[0])
    return {k: sorted(v) for k, v in out.items()}


def _plan_modules(planner: _Planner, opts: Options) -> list[Module]:
    nouns = _nouns(opts.n_modules, planner.rng)
    styles = _styles(opts.n_modules, planner.rng, bool(planner.stars))
    modules: list[Module] = []
    for i, noun in enumerate(nouns):
        sub = i % 3 == 2
        rel_dir = f"{opts.package}/{SUBPACKAGE}" if sub else opts.package
        dotted = f"{rel_dir.replace('/', '.')}.{noun}"
        clean = opts.clean_every > 0 and (i + 1) % opts.clean_every == 0
        if clean:
            lines, cases = planner.clean_module(noun)
            modules.append(Module(f"{rel_dir}/{noun}.py", dotted, "none", True, lines, cases, []))
        else:
            style, lines, cases, shapes = planner.api_module(noun, styles[i])
            modules.append(Module(f"{rel_dir}/{noun}.py", dotted, style, False, lines, cases, shapes))
    return modules


def _records(modules: list[Module]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sites: list[dict[str, Any]] = []
    decoys: list[dict[str, Any]] = []
    for m in modules:
        for n, line in enumerate(m.lines, start=1):
            if line.kind:
                sites.append({"path": m.path, "line": n, "kind": line.kind, "symbols": list(line.symbols),
                              "shape": line.shape, "text": line.text.strip()})
            elif line.decoy:
                decoys.append({"path": m.path, "line": n, "kind": line.decoy, "text": line.text.strip()})
    return sites, decoys


def build_fixture(spec: MigrationSpec, opts: Options) -> Fixture:
    """Every file of the fixture repo (repo-relative path -> text) and its ground truth."""
    apis, skipped = parse_apis(spec.source_api)
    if not apis:
        raise ValueError(f"spec {spec.id!r} has no usable source_api entry ({'; '.join(skipped) or 'empty'})")
    planner = _Planner(spec, apis, opts)
    modules = _plan_modules(planner, opts)

    files: dict[str, str] = {f"{opts.package}/__init__.py": package_init_text(opts.package, spec.id, opts.seed)}
    if any(m.path.startswith(f"{opts.package}/{SUBPACKAGE}/") for m in modules):
        files[f"{opts.package}/{SUBPACKAGE}/__init__.py"] = '"""Third-party integrations."""\n'
    for m in modules:
        files[m.path] = "\n".join(line.text for line in m.lines) + "\n"
        files[f"tests/test_{m.path.rsplit('/', 1)[1]}"] = render_test_module(
            m.dotted, m.cases, needs_source=not m.clean)
    all_entries = [e for e in (*spec.source_api, *spec.target_api) if e.split(".", 1)[0] not in SCAFFOLD_MODULES]
    files["conftest.py"] = conftest_text(sorted({a.root for a in apis}), module_paths(all_entries),
                                         _exports(all_entries))
    deps = _third_party_roots([a.entry for a in apis])   # only usable entries: no skipped garbage pinned
    files["pyproject.toml"], pins = pyproject_text(opts.package, deps)
    pin_records = [{"path": "pyproject.toml", "line": n, "text": f'"{d}",'} for n, d in zip(pins, deps)]
    if deps:
        files["requirements.txt"] = "\n".join(deps) + "\n"
        pin_records += [{"path": "requirements.txt", "line": i, "text": d} for i, d in enumerate(deps, start=1)]

    sites, decoys = _records(modules)
    truth = _truth_doc(spec, opts, apis, skipped, modules, sites, decoys, pin_records, sorted(files))
    files["ground_truth.json"] = json.dumps(truth, indent=2) + "\n"
    return Fixture(files, truth)


def _truth_doc(spec: MigrationSpec, opts: Options, apis: list[Api], skipped: list[str], modules: list[Module],
               sites: list[dict[str, Any]], decoys: list[dict[str, Any]], pins: list[dict[str, Any]],
               files: list[str]) -> dict[str, Any]:
    by_symbol: Counter[str] = Counter(s for site in sites if site["kind"] == "usage" for s in site["symbols"])
    return {
        "generator": GENERATOR,
        "format_version": FORMAT_VERSION,
        "spec": spec.id,
        "seed": opts.seed,
        "package": opts.package,
        "counts": {
            "modules": len(modules),
            "api_modules": sum(not m.clean for m in modules),
            "clean_modules": sum(m.clean for m in modules),
            "sites": len(sites),
            "usages": sum(s["kind"] == "usage" for s in sites),
            "imports": sum(s["kind"] == "import" for s in sites),
            "decoys": len(decoys),
            "tests": sum(len(m.cases) for m in modules),
            "files": len(files) + 1,
        },
        "truth": [[s["path"], s["line"]] for s in sorted(sites, key=lambda s: (s["path"], s["line"]))],
        "sites": sites,
        "decoys": decoys,
        "dependency_pins": pins,
        "by_shape": dict(sorted(Counter(s["shape"] for s in sites).items())),
        "by_symbol": dict(sorted(by_symbol.items())),
        "by_style": dict(sorted(Counter(m.style for m in modules if not m.clean).items())),
        "modules": [{"path": m.path, "style": m.style, "clean": m.clean, "shapes": m.shapes} for m in modules],
        "source_api": [a.entry for a in apis],
        "skipped_source_api": skipped,
        "files": [*files, "ground_truth.json"],
    }
