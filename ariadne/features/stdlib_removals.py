"""Uses of deprecated or removed standard-library modules and APIs, against a target Python.

Usage::

    ariadne stdlib-removals --repo path/to/repo                         # JSON, target from config (3.13)
    ariadne stdlib-removals --repo R --target-python 3.12 --format md    # markdown report
    ariadne stdlib-removals --repo R src/ --only removed                 # just what breaks on the target
    ariadne stdlib-removals --repo R --no-heuristic                      # skip receiver-less method matches

Found through imports and the names they bind (``import imp``, ``from collections import Mapping``,
``inspect.getargspec(...)``, ``@asyncio.coroutine``, ``datetime.datetime.utcnow()``):

* PEP 594 "dead batteries" removed in 3.13 (``cgi``, ``cgitb``, ``crypt``, ``telnetlib``, ``nntplib``,
  ``pipes``, ...), ``asyncore``/``asynchat``/``smtpd``/``imp``/``distutils`` removed in 3.12, older
  removals (``parser``, ``formatter``, ``binhex``, ...);
* removed functions and classes (``asyncio.coroutine``, ``inspect.getargspec``, ``configparser.
  SafeConfigParser``, the ``collections`` ABC aliases, ``base64.encodestring``, ``ssl.wrap_socket``, ...);
* ``unittest`` assertion aliases (``self.assertEquals``, ``failUnless``, ...) and other removed methods
  (``readfp``, ``getchildren``, ``isAlive``) matched by name (``confidence: heuristic`` unless the
  receiver is ``self``).

Each finding has ``deprecated_in``, ``removed_in``, a replacement, a ``status`` for the target
(``removed`` / ``deprecated`` / ``future``) and the Ariadne spec in ``specs/`` whose ``source_api``
covers it, if any (``ariadne migrate --spec specs/<id>.json`` then does the rewrite). Uses inside
``try/except ImportError`` or old-version ``sys.version_info`` branches are marked ``guarded``.

Exit codes: 0 ok, 1 an unguarded use of something removed in the target, 2 bad input. Read-only.
Config (``features.stdlib-removals``): ``target_python`` ("3.13"), ``specs_dir`` (the project's specs/),
``heuristic`` (true), ``exclude_dirs``.
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ariadne.features._shared import dotted_name as _dotted

FEATURE = {
    "name": "stdlib-removals",
    "summary": "deprecated/removed stdlib modules and APIs (PEP 594, distutils, asyncio.coroutine, unittest "
               "aliases, ...) with removal version, replacement and covering spec; --target-python X.Y",
    "commands": ["stdlib-removals"],
}

DEFAULTS: dict[str, Any] = {"target_python": "3.13", "specs_dir": None, "heuristic": True, "exclude_dirs": []}
FORMATS = ("json", "md")
STATUSES = ("removed", "deprecated", "future")
_GUARD_EXC = {"ImportError", "ModuleNotFoundError", "AttributeError"}


def default_specs_dir() -> Path:
    import ariadne

    return Path(ariadne.__file__).resolve().parents[1] / "specs"


def load_spec_index(specs_dir: Path | None) -> list[tuple[str, str, list[str]]]:
    """(spec id, file name, source_api entries) for every readable ``*.json`` spec."""
    d = specs_dir or default_specs_dir()
    out: list[tuple[str, str, list[str]]] = []
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("source_api"), list):
            out.append((str(data.get("id") or p.stem), p.name,
                        [str(e).strip() for e in data["source_api"] if str(e).strip()]))
    return out


def covering_spec(name: str, index: list[tuple[str, str, list[str]]]) -> str | None:
    """File name of the first spec whose ``source_api`` names ``name`` or something inside/around it."""
    for _, fname, entries in index:
        if any(e == name or e.startswith(name + ".") or name.startswith(e + ".") for e in entries):
            return f"specs/{fname}"
    return None


class _Scanner(ast.NodeVisitor):
    def __init__(self, heuristic: bool):
        self.heuristic = heuristic
        self.binds: dict[str, str] = {}
        self.guards: list[tuple[int, int]] = []
        self.hits: list[dict[str, Any]] = []

    def hit(self, name: str, kind: str, row: tuple[str | None, str | None, str], node: ast.AST,
            confidence: str = "high") -> None:
        line = getattr(node, "lineno", 0)
        self.hits.append({"name": name, "kind": kind, "deprecated_in": row[0], "removed_in": row[1],
                          "replacement": row[2], "line": line, "confidence": confidence,
                          "guarded": any(a <= line <= b for a, b in self.guards)})

    # guards
    def visit_Try(self, node: ast.Try) -> None:
        names: set[str] = set()
        for h in node.handlers:
            for t in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type] if h.type else []):
                names.add((_dotted(t) or "").rsplit(".", 1)[-1])
        if names & _GUARD_EXC and node.body:
            self.guards.append((node.lineno, max(s.end_lineno or s.lineno for s in node.body)))
        self.generic_visit(node)

    visit_TryStar = visit_Try  # type: ignore[assignment]

    def visit_If(self, node: ast.If) -> None:
        from ariadne.features.pyversion import _version_cmp

        cmp = _version_cmp(node.test)
        body_end = max(s.end_lineno or s.lineno for s in node.body)
        if cmp and cmp[0] == "lt":
            self.guards.append((node.lineno, body_end))
        elif cmp and cmp[0] == "ge" and node.orelse:
            self.guards.append((body_end + 1, node.end_lineno or body_end))
        self.generic_visit(node)

    # imports
    def _module(self, name: str, node: ast.AST) -> bool:
        from ariadne.features._stdlib_removals_table import APIS, MODULES

        parts = name.split(".")
        for i in range(len(parts), 0, -1):
            mod = ".".join(parts[:i])
            if mod in MODULES:
                self.hit(mod, "module", MODULES[mod], node)
                return True
            if mod in APIS:
                self.hit(mod, "api", APIS[mod], node)
                return True
        return False

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            self.binds[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            self._module(a.name, node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        from ariadne.features._stdlib_removals_table import APIS, MODULES

        if node.level or not node.module:
            return
        whole = self._module(node.module, node)
        for a in node.names:
            full = f"{node.module}.{a.name}"
            self.binds[a.asname or a.name] = full
            if whole:
                continue
            if full in APIS:
                self.hit(full, "api", APIS[full], node)
            elif full in MODULES:
                self.hit(full, "module", MODULES[full], node)

    # uses
    def _resolve(self, node: ast.AST) -> str | None:
        d = _dotted(node)
        if d is None:
            return None
        head, _, rest = d.partition(".")
        return self.binds[head] + ("." + rest if rest else "") if head in self.binds else None

    def visit_Attribute(self, node: ast.Attribute) -> None:
        from ariadne.features._stdlib_removals_table import APIS

        full = self._resolve(node)
        if full is not None and full in APIS:
            self.hit(full, "api", APIS[full], node)
            return
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        from ariadne.features._stdlib_removals_table import METHODS, TEST_ALIASES

        f = node.func
        if isinstance(f, ast.Attribute) and f.attr in METHODS and self._resolve(f) is None:
            name, row = METHODS[f.attr]
            on_self = isinstance(f.value, ast.Name) and f.value.id in ("self", "cls")
            confident = on_self and f.attr in TEST_ALIASES
            if confident or self.heuristic:
                self.hit(name, "method", row, node, "high" if confident else "heuristic")
        self.generic_visit(node)


def scan_tree(tree: ast.Module, heuristic: bool = True) -> list[dict[str, Any]]:
    sc = _Scanner(heuristic)
    sc.visit(tree)
    seen: set[tuple[str, int]] = set()
    out = []
    for h in sorted(sc.hits, key=lambda h: (h["line"], h["name"])):
        if (h["name"], h["line"]) not in seen:
            seen.add((h["name"], h["line"]))
            out.append(h)
    return out


def status_for(row: dict[str, Any], target: tuple[int, int]) -> str:
    from ariadne.features._pyversion_files import parse_version

    if row["removed_in"] and parse_version(row["removed_in"]) <= target:
        return "removed"
    if row["deprecated_in"] and parse_version(row["deprecated_in"]) <= target:
        return "deprecated"
    return "future"


def build_report(repo: Path | None, paths: list[Path], include: list[str], exclude: list[str],
                 opts: dict[str, Any], only: str = "all") -> dict[str, Any]:
    from ariadne.features._pyversion_files import collect, fmt_version, parse_version, read_parse, redact

    target = parse_version(str(opts["target_python"]), "--target-python")
    specs_dir = Path(opts["specs_dir"]).expanduser() if opts.get("specs_dir") else None
    if specs_dir is not None and not specs_dir.is_dir():
        raise ValueError(f"specs dir not found: {specs_dir}")
    index = load_spec_index(specs_dir)
    root, sources = collect(repo, paths, include, exclude, opts.get("exclude_dirs") or [])
    findings: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    blocking = 0  # counted before --only hides anything: hiding a removed API must not make the run pass
    for src in sources:
        text, tree, err = read_parse(src)
        if tree is None or text is None:
            errors.append({"path": redact(src.rel), "error": redact(err or "")[:200]})
            continue
        lines = text.splitlines()
        for h in scan_tree(tree, bool(opts["heuristic"])):
            h["status"] = status_for(h, target)
            blocking += h["status"] == "removed" and not h["guarded"]
            if only != "all" and h["status"] != only:
                continue
            h["spec"] = covering_spec(h["name"], index)
            h["path"] = redact(src.rel)
            h["text"] = redact(lines[h["line"] - 1].strip())[:160] if 0 < h["line"] <= len(lines) else ""
            findings.append(h)
    order = {s: i for i, s in enumerate(STATUSES)}
    findings.sort(key=lambda h: (order[h["status"]], h["path"], h["line"]))
    by_name: dict[str, dict[str, Any]] = {}
    for h in findings:
        g = by_name.setdefault(h["name"], {k: h[k] for k in ("name", "kind", "deprecated_in", "removed_in",
                                                             "replacement", "status", "spec")}
                               | {"uses": 0, "guarded": 0, "files": set()})
        g["uses"] += 1
        g["guarded"] += int(h["guarded"])
        g["files"].add(h["path"])
    apis = sorted(({**g, "files": sorted(g["files"])} for g in by_name.values()),
                  key=lambda g: (order[g["status"]], -g["uses"], g["name"]))
    totals: dict[str, int] = defaultdict(int)
    for h in findings:
        totals[h["status"]] += 1
    return {
        "repo": redact(str(root)), "target_python": fmt_version(target), "n_files": len(sources) - len(errors),
        "totals": {s: totals.get(s, 0) for s in STATUSES}, "blocking": blocking,
        "verdict": "fail" if blocking else "ok",
        "apis": apis, "findings": findings, "errors": errors,
        "specs_suggested": sorted({g["spec"] for g in apis if g["spec"]}),
    }


def render_md(rep: dict[str, Any]) -> str:
    from ariadne.features._pyversion_files import md_cell

    t = rep["totals"]
    out = [f"## Stdlib removals (target Python {rep['target_python']})", "",
           f"- **Verdict:** {rep['verdict']} -- {rep['blocking']} unguarded use(s) of APIs removed in the target",
           f"- Removed: {t['removed']}, deprecated: {t['deprecated']}, deprecated later: {t['future']} "
           f"({rep['n_files']} files)", ""]
    if rep["specs_suggested"]:
        out += ["Specs that cover some of these: " + ", ".join(f"`{s}`" for s in rep["specs_suggested"]), ""]
    if not rep["apis"]:
        return "\n".join(out + ["No deprecated or removed stdlib usage found."]) + "\n"
    out += ["| API | Status | Deprecated | Removed | Uses | Replacement | Spec |", "|---|---|---|---|--:|---|---|"]
    for g in rep["apis"]:
        out.append(f"| `{md_cell(g['name'])}` | {g['status']} | {g['deprecated_in'] or '-'} | "
                   f"{g['removed_in'] or '-'} | {g['uses']}{f' ({g['guarded']} guarded)' if g['guarded'] else ''} | "
                   f"{md_cell(g['replacement'])} | {f'`{g['spec']}`' if g['spec'] else '-'} |")
    out += ["", "### Locations", ""]
    for h in rep["findings"][:300]:
        flags = ", ".join(x for x in ("guarded" if h["guarded"] else "",
                                      "heuristic" if h["confidence"] == "heuristic" else "") if x)
        out.append(f"- `{md_cell(h['path'])}:{h['line']}` {h['name']} ({h['status']}{', ' + flags if flags else ''})")
    return "\n".join(out) + "\n"


def cmd_stdlib_removals(args: argparse.Namespace) -> int:
    from ariadne.features._pyversion_files import emit, load_conf

    opts = load_conf(args, "stdlib-removals", DEFAULTS)
    if args.target_python:
        opts["target_python"] = args.target_python
    if args.specs_dir is not None:
        opts["specs_dir"] = str(args.specs_dir)
    if args.no_heuristic:
        opts["heuristic"] = False
    rep = build_report(args.repo, args.paths, args.include, args.exclude, opts, args.only)
    rendered = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2, default=str)
    emit(rendered, args.out, {"format": args.format, "verdict": rep["verdict"], "blocking": rep["blocking"]})
    return 1 if rep["blocking"] else 0


def register(sub: Any) -> None:
    from ariadne.features._pyversion_files import add_scan_args

    p = sub.add_parser("stdlib-removals", help="deprecated/removed stdlib modules and APIs vs a target Python",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--target-python", default=None, metavar="X.Y", help="target version (default: config, 3.13)")
    p.add_argument("--only", choices=("all", *STATUSES), default="all", help="report only this status")
    p.add_argument("--specs-dir", type=Path, default=None, help="where to look for covering specs (default specs/)")
    p.add_argument("--no-heuristic", action="store_true",
                   help="skip method-name matches whose receiver type is unknown")
    p.set_defaults(func=cmd_stdlib_removals)
