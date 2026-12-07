"""Breaking-change detector: which parts of a repo's public API expose the migration's ``source_api``?

Usage::

    python -m ariadne public-api --repo path/to/repo --spec specs/requests-to-httpx.json
    python -m ariadne public-api --repo R --spec S --format md --out RELEASE_NOTES.md
    python -m ariadne public-api --repo R --spec S --fail-on possibly-breaking   # CI gate

Migrating a library's internals is safe; changing what its *users* see is not. This command
lists the repo's public API -- non-underscore top-level functions, classes, their public methods
(plus ``__init__``/``__new__``/``__call__``) and module variables, in non-test, non-private
modules -- and reports every symbol whose surface references a ``source_api`` entry:
parameter annotations, defaults, return types, ``raise`` statements, base classes, public
attributes and docstrings (see ``_public_api_scan`` for the exact rules). A literal ``__all__``
is honoured: only the names it lists are public, and names it re-exports from other repo modules
(``from ._impl import Client``) are followed to their definition, so a symbol defined in a
private module but exported by a package is still reported (``exported_as``). A public
re-export of the source library itself (``from requests import Session`` listed in ``__all__``)
is breaking too.

Each item is ``breaking`` (callers that pass, catch, subclass or receive the source type break)
or ``possibly-breaking`` (docs, inferred return values, re-raised exceptions, references to the
source library outside ``source_api``), with one reason per finding and the spec's suggested
replacement when ``source_api`` and ``target_api`` line up. ``--format md`` renders release
notes for the migration PR.

Exit codes: 0 nothing at or above ``--fail-on`` (default ``breaking``; ``never`` always exits 0),
1 such items were found, 2 bad input. The command only reads the repo; ``--out`` is its sole
write. Signatures and details pass through ``guard.policy.redact``.

Config (``features.public-api`` in config/ariadne.json, all optional): ``exclude_dirs`` (added
to the standard index excludes), ``exclude_files``, ``ignore_kinds`` (reason kinds to drop, e.g.
``["docstring"]``), ``include_methods``, ``fail_on`` and ``max_items``.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._public_api_scan import (
    BREAKING, POSSIBLY, ApiItem, ModuleInfo, Resolver, analyze_symbol, from_imports, literal_all,
    top_level_defs,
)

FEATURE = {
    "name": "public-api",
    "summary": "breaking-change detector: public functions/classes/methods whose signatures, defaults, return "
               "types, raises or docstrings expose the spec's source_api (JSON or markdown release notes)",
    "commands": ["public-api"],
}

DEFAULTS: dict[str, Any] = {
    "exclude_dirs": ["docs", "doc", "examples", "example", "benchmarks", "scripts"],
    "exclude_files": ["setup.py", "conftest.py", "noxfile.py", "fabfile.py"],
    "ignore_kinds": [],
    "include_methods": True,
    "fail_on": "breaking",
    "max_items": 1000,
}
FAIL_ON = ("breaking", "possibly-breaking", "never")
TEST_PATH_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_tests?\.py$")
MAX_FILE_BYTES = 1_000_000
_MAX_EXPORT_HOPS = 8


def module_name(rel: str) -> tuple[str, bool]:
    """Dotted module name of a repo-relative ``.py`` path (``src/`` layout aware) and is-package."""
    parts = rel[:-3].split("/")
    if len(parts) > 1 and parts[0] in ("src", "lib"):
        parts = parts[1:]
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    return ".".join(parts), is_package


def iter_python_files(repo: Path, fcfg: dict[str, Any]) -> list[Path]:
    """Non-test ``.py`` files under ``repo``, honouring the standard and feature exclude lists."""
    from ariadne.index.chunker import ALWAYS_EXCLUDED_DIRS, DEFAULT_EXCLUDE_DIRS

    excluded = set(DEFAULT_EXCLUDE_DIRS) | set(ALWAYS_EXCLUDED_DIRS) | {str(d).strip("/") for d in fcfg["exclude_dirs"]}
    skip_files = set(fcfg["exclude_files"])
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repo):
        current = Path(dirpath)
        rel_dir = current.relative_to(repo).as_posix()
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in excluded and (d if rel_dir == "." else f"{rel_dir}/{d}") not in excluded
            and not d.endswith(".egg-info") and not d.startswith(".") and not (current / d).is_symlink())
        for name in sorted(filenames):
            path = current / name
            rel = path.relative_to(repo).as_posix()
            if (name.endswith(".py") and name not in skip_files and not path.is_symlink()
                    and not TEST_PATH_RE.search(rel)):
                out.append(path)
    return out


def load_modules(repo: Path, fcfg: dict[str, Any]) -> tuple[dict[str, ModuleInfo], list[dict[str, str]]]:
    """Parse every candidate module; unreadable or unparsable files are returned as ``skipped``."""
    modules: dict[str, ModuleInfo] = {}
    skipped: list[dict[str, str]] = []
    for path in iter_python_files(repo, fcfg):
        rel = path.relative_to(repo).as_posix()
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError(f"larger than {MAX_FILE_BYTES} bytes")
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as e:
            skipped.append({"path": rel, "reason": f"{type(e).__name__}: {e}"})
            continue
        name, is_package = module_name(rel)
        if not name:
            continue
        private = any(p.startswith("_") for p in name.split("."))
        modules.setdefault(name, ModuleInfo(name=name, path=rel, tree=tree, is_package=is_package, private=private))
    return modules, skipped


class Surface:
    """Resolves which (module, name) definitions are public and under which exported names."""

    def __init__(self, modules: dict[str, ModuleInfo]) -> None:
        self.modules = modules
        self._defs = {n: top_level_defs(m.tree) for n, m in modules.items()}
        self._imports = {n: from_imports(m) for n, m in modules.items()}
        self.exports: dict[tuple[str, str], list[str]] = {}
        self.external: list[tuple[ModuleInfo, str, str, int]] = []   # (module, name, dotted, line)

    def collect(self) -> dict[tuple[str, str], list[str]]:
        for mod in self.modules.values():
            if not mod.private:
                self._collect_module(mod)
        return self.exports

    def public_names(self, mod: ModuleInfo) -> list[str]:
        declared = literal_all(mod.tree)
        if declared is not None:
            return list(dict.fromkeys(declared))
        names = [n for n in self._defs[mod.name] if not n.startswith("_")]
        if mod.is_package:  # a package without __all__ re-exports what it imports from its own modules
            names += [n for n, (base, _) in self._imports[mod.name].items()
                      if not n.startswith("_") and base in self.modules]
        return names

    def _collect_module(self, mod: ModuleInfo) -> None:
        for name in self.public_names(mod):
            if name in self._defs[mod.name]:
                self.exports.setdefault((mod.name, name), [])
                continue
            target = self._resolve(mod.name, name)
            if target is not None:
                self.exports.setdefault(target, []).append(f"{mod.name}.{name}")
            elif name in self._imports[mod.name]:
                base, orig = self._imports[mod.name][name]
                self.external.append((mod, name, f"{base}.{orig}", self._import_line(mod, name)))

    def _resolve(self, module: str, name: str) -> tuple[str, str] | None:
        for _ in range(_MAX_EXPORT_HOPS):
            if name in self._defs.get(module, {}):
                return module, name
            imported = self._imports.get(module, {}).get(name)
            if imported is None or imported[0] not in self.modules:
                return None
            module, name = imported
        return None

    @staticmethod
    def _import_line(mod: ModuleInfo, name: str) -> int:
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.ImportFrom) and any((a.asname or a.name) == name for a in node.names):
                return node.lineno
        return 1


def _reexport_items(surface: Surface, entries: list[str], replacements: dict[str, str]) -> list[ApiItem]:
    """Public names that re-export the source library itself (``from requests import Session``)."""
    items: list[ApiItem] = []
    for mod, name, dotted, line in surface.external:
        rs = Resolver(mod.tree, entries, replacements)
        hit = rs.classify(dotted)
        if not hit:
            continue
        reason = rs.reason("re-export", line, dotted, hit[0], hit[1], f"public name `{name}` re-exports")
        items.append(ApiItem(symbol=f"{mod.name}.{name}", module=mod.name, qualname=name, kind="re-export",
                             path=mod.path, line=line, signature=f"from {dotted.rpartition('.')[0]} import "
                             f"{dotted.rpartition('.')[2]}" + ("" if name == dotted.rpartition(".")[2]
                                                                 else f" as {name}"),
                             reasons=[reason]))
    return items


def replacement_map(source: list[str], target: list[str]) -> dict[str, str]:
    """source_api[i] -> target_api[i] when the two lists line up one to one, else {}."""
    return dict(zip(source, target)) if source and len(source) == len(target) else {}


def analyze(repo: Path, entries: list[str], target: list[str], fcfg: dict[str, Any]) -> dict[str, Any]:
    """Scan ``repo`` and return the JSON-ready report (items sorted breaking first, then by path/line)."""
    from ariadne.guard.policy import redact

    entries = [e.strip() for e in entries if isinstance(e, str) and e.strip()]
    if not entries:
        raise ValueError("spec has no usable source_api entries")
    replacements = replacement_map(entries, [t for t in target if isinstance(t, str)])
    modules, skipped = load_modules(repo, fcfg)
    surface = Surface(modules)
    exports = surface.collect()
    resolvers: dict[str, Resolver] = {}
    items: list[ApiItem] = []
    for (mod_name, name), exported_as in sorted(exports.items()):
        mod = modules[mod_name]
        rs = resolvers.setdefault(mod_name, Resolver(mod.tree, entries, replacements))
        node = top_level_defs(mod.tree)[name]
        for item in analyze_symbol(mod, name, node, rs, include_methods=bool(fcfg["include_methods"])):
            item.exported_as = [f"{alias}{item.qualname[len(name):]}" for alias in exported_as]
            items.append(item)
    items += _reexport_items(surface, entries, replacements)
    items = _filter_kinds(items, set(fcfg["ignore_kinds"]))
    items.sort(key=lambda i: (i.severity != BREAKING, i.path, i.line, i.symbol))
    return _report(repo, entries, modules, exports, items, skipped, int(fcfg["max_items"]), redact)


def _filter_kinds(items: list[ApiItem], ignore: set[str]) -> list[ApiItem]:
    if not ignore:
        return items
    for item in items:
        item.reasons = [r for r in item.reasons if r.kind not in ignore]
    return [i for i in items if i.reasons]


def _report(repo: Path, entries: list[str], modules: dict[str, ModuleInfo], exports: dict[tuple[str, str], list[str]],
            items: list[ApiItem], skipped: list[dict[str, str]], max_items: int, redact: Any) -> dict[str, Any]:
    kinds = Counter(r.kind for i in items for r in i.reasons)
    out_items = []
    for item in items[: max(max_items, 0)]:
        d = item.to_dict()
        d["signature"] = redact(d["signature"])
        for r in d["reasons"]:
            r["detail"] = redact(r["detail"])
        out_items.append(d)
    return {
        "repo": str(repo),
        "source_api": entries,
        "n_modules": len(modules),
        "n_public_modules": sum(not m.private for m in modules.values()),
        "n_public_symbols": len(exports),
        "n_affected": len(items),
        "by_severity": {BREAKING: sum(i.severity == BREAKING for i in items),
                        POSSIBLY: sum(i.severity == POSSIBLY for i in items)},
        "by_kind": dict(sorted(kinds.items())),
        "truncated": len(items) > len(out_items),
        "items": out_items,
        "skipped": skipped,
    }


def exit_code(report: dict[str, Any], fail_on: str) -> int:
    """1 when items at or above ``fail_on`` exist, else 0."""
    if fail_on == "never":
        return 0
    sev = report["by_severity"]
    n = sev[BREAKING] + (sev[POSSIBLY] if fail_on == POSSIBLY else 0)
    return 1 if n else 0


def render_markdown(report: dict[str, Any], title: str) -> str:
    """Release-notes style markdown: breaking items first, each with its reasons and replacements."""
    sev = report["by_severity"]
    lines = [f"# Public API changes: {title}", "",
             f"{report['n_affected']} public symbol(s) of {report['n_public_symbols']} reference the migrated API: "
             f"**{sev[BREAKING]} breaking**, {sev[POSSIBLY]} possibly breaking.", ""]
    if not report["items"]:
        lines += ["No public signature, default, return type, raised exception or docstring references "
                  "the source API. Users should not notice the migration.", ""]
    for severity, heading in ((BREAKING, "Breaking changes"), (POSSIBLY, "Possibly breaking")):
        chosen = [i for i in report["items"] if i["severity"] == severity]
        if chosen:
            lines += [f"## {heading}", ""]
            for item in chosen:
                lines += _md_item(item)
    if report["truncated"]:
        lines += [f"_Output truncated to {len(report['items'])} of {report['n_affected']} items._", ""]
    if report["skipped"]:
        lines += ["## Not analysed", ""] + [f"- `{s['path']}`: {s['reason']}" for s in report["skipped"]] + [""]
    return "\n".join(lines).rstrip() + "\n"


def _md_item(item: dict[str, Any]) -> list[str]:
    also = f" (exported as {', '.join(f'`{a}`' for a in item['exported_as'])})" if item["exported_as"] else ""
    out = [f"### `{item['symbol']}` ({item['kind']}){also}", "",
           f"`{item['path']}:{item['line']}`", "", "```python", item["signature"], "```", ""]
    for r in item["reasons"]:
        repl = f"; becomes `{r['replacement']}`" if r.get("replacement") else ""
        tag = "" if r["severity"] == item["severity"] else f" _({r['severity']})_"
        out.append(f"- {r['detail']} (line {r['line']}){repl}{tag}")
    return out + [""]


def cmd_public_api(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.pipeline import load_spec

    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repository path is not a directory: {repo}")
    spec = load_spec(args.spec)
    fcfg = feature_config(_config(args), "public-api", DEFAULTS)
    fail_on = args.fail_on or str(fcfg["fail_on"])
    if fail_on not in FAIL_ON:
        raise ValueError(f"fail_on must be one of {', '.join(FAIL_ON)}, got {fail_on!r}")
    if args.ignore_kind:
        fcfg["ignore_kinds"] = [*fcfg["ignore_kinds"], *args.ignore_kind]
    report = {"spec": spec.id, **analyze(repo, spec.source_api, spec.target_api, fcfg)}
    if args.format == "md":
        text = render_markdown(report, spec.title)
    else:
        text = json.dumps(report, indent=2, default=str) + "\n"
    if args.out:
        out = args.out.expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        _emit({"spec": spec.id, "out": str(out.resolve()), "format": args.format, "n_affected": report["n_affected"],
               "by_severity": report["by_severity"]})
    else:
        print(text, end="")
    return exit_code(report, fail_on)


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("public-api", help="breaking-change detector: public API that exposes the spec's source_api",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common(p)
    p.add_argument("--format", choices=("json", "md"), default="json", help="json report (default) or markdown "
                   "release notes")
    p.add_argument("--out", type=Path, default=None, help="write the report here instead of stdout")
    p.add_argument("--fail-on", choices=FAIL_ON, default=None,
                   help="exit 1 when items of this severity or worse exist (default: config, 'breaking')")
    p.add_argument("--ignore-kind", action="append", metavar="KIND",
                   help="drop reasons of this kind, e.g. docstring (repeatable)")
    p.set_defaults(func=cmd_public_api)
