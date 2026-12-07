"""Module-level state and import-time side effects, ranked per module.

Usage::

    ariadne globals-audit --repo path/to/repo                    # JSON, riskiest modules first
    ariadne globals-audit --repo R --format md --top 20          # markdown report
    ariadne globals-audit --repo R src/pkg --exclude 'tests/*'
    ariadne globals-audit --repo R --fail-over 25                # exit 1 when a module scores above 25

Per module it finds

* **mutable globals** -- module-level names bound to list/dict/set displays or comprehensions,
  ``list()``/``dict()``/``defaultdict()``/``deque()``/``Counter()``/... or instances (``Foo()``), and
  where functions mutate them (``.append/.update/...``, ``x[k] = v``, ``del x[k]``, ``x.attr = v``) or
  rebind them through ``global``;
* **global / nonlocal statements** -- every one, with the names it rebinds;
* **import-time side effects** -- module-level calls (also inside top-level ``if``/``try``/``with``/
  ``for``; ``if __name__ == "__main__"`` and ``if TYPE_CHECKING`` excluded) classified as ``network``,
  ``subprocess``, ``file-io``, ``env-write``, ``sys-path``, ``thread``, ``logging-config``, ``registry``
  (``atexit``/``signal``/``warnings`` filters), ``print`` or ``call`` (unknown); harmless constructors
  (``re.compile``, ``TypeVar``, ``getLogger``, ``namedtuple``, ...) are ignored;
* **singletons** -- ``global _instance`` lazy getters, classes overriding ``__new__`` with an
  ``_instance`` attribute, and module-level instances of classes defined in the same module.

Modules are ranked by a weighted score (weights in config). ``ALL_CAPS`` mutable globals that are
never mutated count as constants (weight ``constant``). Exit codes: 0 ok, 1 a module scores above
``--fail-over``, 2 bad input. Read-only. Config (``features.globals-audit``): ``weights``, ``top`` (50),
``exclude_dirs``, ``include_tests`` (true).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import dotted_name as _dotted

FEATURE = {
    "name": "globals-audit",
    "summary": "module-level mutable state mutated in functions, global/nonlocal, import-time side effects "
               "(network, file IO, env writes, subprocess), singletons; ranked per module",
    "commands": ["globals-audit"],
}

WEIGHTS: dict[str, float] = {
    "mutated_global": 3, "mutable_global": 1, "constant": 0.25, "global_stmt": 2, "nonlocal_stmt": 1,
    "singleton": 2, "network": 5, "subprocess": 5, "file-io": 4, "env-write": 4, "thread": 4, "sys-path": 3,
    "logging-config": 2, "registry": 2, "print": 1, "call": 1,
}
DEFAULTS: dict[str, Any] = {"weights": {}, "top": 50, "exclude_dirs": [], "include_tests": True}
FORMATS = ("json", "md")

_MUTATORS = {"append", "extend", "insert", "pop", "remove", "clear", "update", "setdefault", "add", "discard",
             "popitem", "appendleft", "extendleft", "popleft", "sort", "reverse", "difference_update",
             "intersection_update", "symmetric_difference_update", "rotate", "__setitem__", "__delitem__"}
_CONTAINERS = {"list", "dict", "set", "bytearray", "collections.defaultdict", "collections.OrderedDict",
               "collections.deque", "collections.Counter", "collections.ChainMap", "weakref.WeakValueDictionary",
               "weakref.WeakKeyDictionary", "weakref.WeakSet", "queue.Queue", "threading.local"}
_IMMUTABLE_CALLS = {"frozenset", "tuple", "str", "int", "float", "bytes", "bool", "object", "range", "property",
                    "staticmethod", "classmethod"}
_CATEGORIES: list[tuple[str, re.Pattern[str]]] = [
    ("network", re.compile(r"^(socket\.|requests\.|httpx\.|urllib\.request\.|urllib3\.|http\.client\.|aiohttp\.|"
                           r"smtplib\.|ftplib\.|ssl\.create_connection|xmlrpc\.client\.)")),
    ("subprocess", re.compile(r"^(subprocess\.|os\.(system|popen|exec\w*|spawn\w*|fork)$)")),
    ("env-write", re.compile(r"^os\.(putenv|unsetenv|environ\.(update|setdefault|pop|clear|__setitem__))$")),
    ("sys-path", re.compile(r"^sys\.path\.(insert|append|extend|remove)$|^site\.addsitedir$")),
    ("file-io", re.compile(r"^(open|io\.open|os\.(makedirs|mkdir|remove|unlink|rename|replace|rmdir|chdir|chmod)|"
                           r"shutil\.\w+|tempfile\.\w+|json\.load|pickle\.load|sqlite3\.connect|"
                           r"pathlib\.Path\.(read_text|write_text|read_bytes|write_bytes|mkdir|touch|unlink))$|"
                           r"\.(read_text|write_text|read_bytes|write_bytes|mkdir|touch|unlink)$")),
    ("thread", re.compile(r"^(threading\.Thread|threading\.Timer|multiprocessing\.\w+|concurrent\.futures\.\w+|"
                          r"asyncio\.(run|get_event_loop|new_event_loop))$|\.start$")),
    ("logging-config", re.compile(r"^logging\.(basicConfig|config\.\w+|disable|captureWarnings)$|\.(setLevel|"
                                  r"addHandler)$")),
    ("registry", re.compile(r"^(atexit\.register|signal\.signal|warnings\.(filterwarnings|simplefilter)|"
                            r"random\.seed|sys\.setrecursionlimit|socket\.setdefaulttimeout|"
                            r"locale\.setlocale|faulthandler\.enable|mimetypes\.add_type)$")),
    ("print", re.compile(r"^(print|pprint\.pprint)$")),
]
_BENIGN = re.compile(r"^(re\.compile|typing\.\w+|TypeVar|NewType|ParamSpec|namedtuple|collections\.namedtuple|"
                     r"logging\.getLogger|getLogger|os\.environ\.get|os\.getenv|os\.path\.\w+|enum\.\w+|"
                     r"dataclasses\.field|field|functools\.\w+|itertools\.\w+|operator\.\w+|struct\.Struct|"
                     r"contextvars\.ContextVar|object|frozenset|tuple|set|dict|list|str|int|float|bytes|bool|"
                     r"type|sorted|len|range|zip|map|filter|getattr|hasattr|isinstance|Path|pathlib\.\w+|"
                     r"datetime\.\w+|decimal\.Decimal|Decimal|uuid\.UUID|__import__|globals|locals|"
                     r"importlib\.import_module|import_module|pkgutil\.extend_path|warnings\.warn|"
                     r"sys\.getdefaultencoding|platform\.\w+|sys\.intern|attr\.\w+|NamedTuple|TypedDict|"
                     r"\w+\.register)$")


def _own_nodes(root: ast.AST) -> list[ast.AST]:
    """``root`` and its descendants, not descending into nested functions, lambdas or classes."""
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(c for c in ast.iter_child_nodes(n)
                     if not isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)))
    return out


def _is_main_guard(test: ast.expr) -> bool:
    return (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "__name__") \
        or (_dotted(test) or "").endswith("TYPE_CHECKING")


class _Module:
    def __init__(self, tree: ast.Module, lines: list[str]):
        self.tree, self.lines = tree, lines
        self.binds: dict[str, str] = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    self.binds[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                for a in n.names:
                    self.binds[a.asname or a.name] = f"{n.module}.{a.name}"
        self.classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}

    def resolve(self, node: ast.AST) -> str:
        d = _dotted(node)
        if d is None:
            if isinstance(node, ast.Attribute):
                return "." + node.attr
            return "?"
        head, _, rest = d.partition(".")
        return (self.binds.get(head, head)) + ("." + rest if rest else "")

    def text(self, line: int) -> str:
        from ariadne.features._pyversion_files import redact

        return redact(self.lines[line - 1].strip())[:160] if 0 < line <= len(self.lines) else ""

    def top_statements(self) -> list[ast.stmt]:
        out: list[ast.stmt] = []

        def walk(stmts: list[ast.stmt]) -> None:
            for s in stmts:
                if isinstance(s, ast.If):
                    if _is_main_guard(s.test):
                        walk(s.orelse)
                        continue
                    out.append(s)
                    walk(s.body)
                    walk(s.orelse)
                elif isinstance(s, (ast.Try, ast.TryStar)):
                    walk(s.body)
                    walk(s.orelse)
                    walk(s.finalbody)
                    for h in s.handlers:
                        walk(h.body)
                elif isinstance(s, (ast.With, ast.For, ast.While)):
                    out.append(s)
                    walk(s.body)
                else:
                    out.append(s)
        walk(self.tree.body)
        return out

    def mutable_kind(self, value: ast.expr | None) -> str | None:
        if isinstance(value, (ast.List, ast.ListComp)):
            return "list"
        if isinstance(value, (ast.Dict, ast.DictComp)):
            return "dict"
        if isinstance(value, (ast.Set, ast.SetComp)):
            return "set"
        if isinstance(value, ast.Call):
            name = self.resolve(value.func)
            if name in _CONTAINERS:
                return name.rsplit(".", 1)[-1]
            leaf = name.rsplit(".", 1)[-1]
            if name not in _IMMUTABLE_CALLS and leaf[:1].isupper() and not _BENIGN.match(name) \
                    and not leaf.isupper():
                return "object"
        return None

    def globals_(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for s in self.top_statements():
            targets: list[ast.expr] = []
            if isinstance(s, ast.Assign):
                targets, value = s.targets, s.value
            elif isinstance(s, ast.AnnAssign) and s.value is not None:
                targets, value = [s.target], s.value
            else:
                continue
            kind = self.mutable_kind(value)
            for t in targets:
                if isinstance(t, ast.Name) and kind and t.id not in ("__all__", "__slots__", "__path__"):
                    cls = self.resolve(value.func) if isinstance(value, ast.Call) else ""
                    out.setdefault(t.id, {"name": t.id, "line": s.lineno, "kind": kind,
                                          "constant_name": t.id.isupper(), "mutations": [],
                                          "singleton": kind == "object" and cls in self.classes})
        return out

    def side_effects(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in self.top_statements():
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                continue
            exprs: list[ast.AST] = []
            if isinstance(s, (ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return)):
                exprs = [s]
            elif isinstance(s, (ast.If, ast.While)):
                exprs = [s.test]
            elif isinstance(s, (ast.With, ast.For)):
                exprs = [*(i.context_expr for i in getattr(s, "items", []))] + ([s.iter] if isinstance(s, ast.For)
                                                                                 else [])
            if isinstance(s, ast.Assign):
                for t in s.targets:
                    if isinstance(t, ast.Subscript) and self.resolve(t.value) == "os.environ":
                        out.append({"line": s.lineno, "category": "env-write", "call": "os.environ[...] =",
                                    "text": self.text(s.lineno)})
            for e in exprs:
                for call in (n for n in _own_nodes(e) if isinstance(n, ast.Call)):
                    name = self.resolve(call.func)
                    if isinstance(call.func, ast.Attribute) and name.startswith("?"):
                        name = "." + call.func.attr
                    cat = next((c for c, rx in _CATEGORIES if rx.search(name)), None)
                    if cat is None:
                        if _BENIGN.match(name) or name.rsplit(".", 1)[-1] in self.classes \
                                or isinstance(s, (ast.Assign, ast.AnnAssign)) and self.mutable_kind(call):
                            continue
                        if not isinstance(s, ast.Expr):
                            continue        # an unknown call feeding an assignment: too noisy to report
                        cat = "call"
                    out.append({"line": call.lineno, "category": cat, "call": name, "text": self.text(call.lineno)})
        seen: set[tuple[int, str]] = set()
        return [x for x in out if (x["line"], x["call"]) not in seen and not seen.add((x["line"], x["call"]))]

    def functions(self) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
        from ariadne.features._typing_audit_common import iter_functions

        return [(q, n) for q, n, _ in iter_functions(self.tree)]

    def scan_functions(self, gl: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        stmts: list[dict[str, Any]] = []
        singletons: list[dict[str, Any]] = []
        for qual, fn in self.functions():
            local = {a.arg for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs,
                                     *(x for x in (fn.args.vararg, fn.args.kwarg) if x)]}
            declared: set[str] = set()
            own = _own_nodes(fn)
            for n in own:
                if isinstance(n, (ast.Global, ast.Nonlocal)):
                    kind = "global" if isinstance(n, ast.Global) else "nonlocal"
                    declared |= set(n.names)
                    rebound = sorted({t.id for t in own if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)
                                      and t.id in n.names})
                    stmts.append({"function": qual, "line": n.lineno, "kind": kind, "names": list(n.names),
                                  "rebinds": rebound})
                elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    local.add(n.id)
            local -= declared
            for n in own:
                target = self._mutation(n)
                if target and target[0] in gl and target[0] not in local:
                    gl[target[0]]["mutations"].append({"function": qual, "line": n.lineno, "how": target[1]})
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in declared and n.id in gl:
                    gl[n.id]["mutations"].append({"function": qual, "line": n.lineno, "how": "global rebind"})
            if any(isinstance(n, ast.Global) for n in own):
                for n in own:
                    if isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name) \
                            and n.test.left.id in declared and any(isinstance(c, ast.Constant) and c.value is None
                                                                   for c in n.test.comparators):
                        singletons.append({"name": n.test.left.id, "line": n.lineno, "kind": "lazy global getter",
                                           "function": qual})
        for c in (n for n in self.tree.body if isinstance(n, ast.ClassDef)):
            has_new = any(isinstance(b, ast.FunctionDef) and b.name == "__new__" for b in c.body)
            has_inst = any(isinstance(t, ast.Name) and "instance" in t.id.lower()
                           for b in c.body if isinstance(b, (ast.Assign, ast.AnnAssign))
                           for t in (b.targets if isinstance(b, ast.Assign) else [b.target]))
            if has_new and has_inst:
                singletons.append({"name": c.name, "line": c.lineno, "kind": "__new__ singleton class"})
        for g in gl.values():
            if g["singleton"]:
                singletons.append({"name": g["name"], "line": g["line"], "kind": "module-level instance"})
        return stmts, singletons

    def _mutation(self, n: ast.AST) -> tuple[str, str] | None:
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) \
                and n.func.attr in _MUTATORS:
            return n.func.value.id, f".{n.func.attr}()"
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.Delete, ast.AnnAssign)):
            targets = n.targets if isinstance(n, (ast.Assign, ast.Delete)) else [n.target]
            for t in targets:
                if isinstance(t, (ast.Subscript, ast.Attribute)) and isinstance(t.value, ast.Name):
                    op = "del" if isinstance(n, ast.Delete) else "augmented" if isinstance(n, ast.AugAssign) else "set"
                    return t.value.id, f"{op} {'item' if isinstance(t, ast.Subscript) else 'attribute'}"
        return None


def audit_module(tree: ast.Module, text: str) -> dict[str, Any]:
    m = _Module(tree, text.splitlines())
    gl = m.globals_()
    stmts, singletons = m.scan_functions(gl)
    effects = m.side_effects()
    return {"globals": sorted(gl.values(), key=lambda g: (-len(g["mutations"]), g["line"])),
            "statements": stmts, "side_effects": effects, "singletons": singletons}


def score(rec: dict[str, Any], weights: dict[str, float]) -> tuple[float, dict[str, float]]:
    parts: Counter[str] = Counter()
    for g in rec["globals"]:
        key = "mutated_global" if g["mutations"] else "constant" if g["constant_name"] else "mutable_global"
        parts[key] += weights.get(key, 0)
    for s in rec["statements"]:
        key = "global_stmt" if s["kind"] == "global" else "nonlocal_stmt"
        parts[key] += weights.get(key, 0) * (1 if s["rebinds"] else 0.5)
    for e in rec["side_effects"]:
        parts[e["category"]] += weights.get(e["category"], 1)
    parts["singleton"] += weights.get("singleton", 0) * len(rec["singletons"])
    breakdown = {k: round(v, 2) for k, v in parts.items() if v}
    return round(sum(breakdown.values()), 2), breakdown


def build_report(repo: Path | None, paths: list[Path], include: list[str], exclude: list[str],
                 opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._pyversion_files import collect, read_parse, redact
    from ariadne.features._residue_scan_ast import is_test_path

    weights = {**WEIGHTS, **{str(k): float(v) for k, v in (opts.get("weights") or {}).items()}}
    root, sources = collect(repo, paths, include, exclude, opts.get("exclude_dirs") or [])
    modules, errors = [], []
    cats: Counter[str] = Counter()
    for src in sources:
        if not opts.get("include_tests", True) and is_test_path(src.rel):
            continue
        text, tree, err = read_parse(src)
        if tree is None or text is None:
            errors.append({"path": redact(src.rel), "error": redact(err or "")[:200]})
            continue
        rec = audit_module(tree, text)
        total, breakdown = score(rec, weights)
        cats.update(e["category"] for e in rec["side_effects"])
        if total <= 0:
            continue
        modules.append({"path": redact(src.rel), "score": total, "breakdown": breakdown,
                        "mutated_globals": sum(1 for g in rec["globals"] if g["mutations"]), **rec})
    modules.sort(key=lambda r: (-r["score"], r["path"]))
    return {
        "repo": redact(str(root)), "n_files": len(sources), "n_modules_flagged": len(modules),
        "totals": {"mutable_globals": sum(len(r["globals"]) for r in modules),
                   "mutated_globals": sum(r["mutated_globals"] for r in modules),
                   "global_statements": sum(s["kind"] == "global" for r in modules for s in r["statements"]),
                   "nonlocal_statements": sum(s["kind"] == "nonlocal" for r in modules for s in r["statements"]),
                   "side_effects": dict(cats.most_common()),
                   "singletons": sum(len(r["singletons"]) for r in modules)},
        "weights": weights, "modules": modules[:int(opts["top"])], "errors": errors,
    }


def render_md(rep: dict[str, Any]) -> str:
    from ariadne.features._pyversion_files import md_cell

    t = rep["totals"]
    eff = ", ".join(f"{k} {v}" for k, v in t["side_effects"].items()) or "none"
    out = ["## Globals audit", "",
           f"- Files: {rep['n_files']}, modules flagged: {rep['n_modules_flagged']}",
           f"- Mutable globals: {t['mutable_globals']} ({t['mutated_globals']} mutated in functions); "
           f"`global`: {t['global_statements']}, `nonlocal`: {t['nonlocal_statements']}; singletons: {t['singletons']}",
           f"- Import-time side effects: {eff}", "",
           "| Module | Score | Mutated globals | global/nonlocal | Side effects | Singletons |",
           "|---|--:|--:|--:|---|--:|"]
    for r in rep["modules"]:
        effs = Counter(e["category"] for e in r["side_effects"])
        out.append(f"| `{md_cell(r['path'])}` | {r['score']} | {r['mutated_globals']} | {len(r['statements'])} | "
                   f"{', '.join(f'{k} {v}' for k, v in effs.most_common()) or '-'} | {len(r['singletons'])} |")
    for r in rep["modules"][:15]:
        out += ["", f"### `{md_cell(r['path'])}` (score {r['score']})", ""]
        for g in r["globals"]:
            muts = ", ".join(f"{m['function']}:{m['line']} {m['how']}" for m in g["mutations"][:5])
            out.append(f"- global `{g['name']}` ({g['kind']}, L{g['line']})" + (f" mutated by {md_cell(muts)}"
                                                                                if muts else ""))
        out += [f"- `{s['kind']} {', '.join(s['names'])}` in {md_cell(s['function'])} (L{s['line']})"
                for s in r["statements"]]
        out += [f"- import-time {e['category']}: `{md_cell(e['text'])}` (L{e['line']})" for e in r["side_effects"]]
        out += [f"- singleton {md_cell(s['name'])}: {s['kind']} (L{s['line']})" for s in r["singletons"]]
    return "\n".join(out) + "\n"


def cmd_globals_audit(args: argparse.Namespace) -> int:
    from ariadne.features._pyversion_files import emit, load_conf

    opts = load_conf(args, "globals-audit", DEFAULTS)
    if args.top is not None:
        opts["top"] = args.top
    if int(opts["top"]) < 1:
        raise ValueError("--top must be >= 1")
    if not isinstance(opts.get("weights") or {}, dict):
        raise ValueError("features.globals-audit.weights must be an object")
    rep = build_report(args.repo, args.paths, args.include, args.exclude, opts)
    over = [m["path"] for m in rep["modules"] if args.fail_over is not None and m["score"] > args.fail_over]
    rep["over_threshold"] = over
    rendered = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2, default=str)
    emit(rendered, args.out, {"format": args.format, "modules_flagged": rep["n_modules_flagged"],
                              "over_threshold": len(over)})
    return 1 if over else 0


def register(sub: Any) -> None:
    from ariadne.features._pyversion_files import add_scan_args

    p = sub.add_parser("globals-audit", help="module-level mutable state, global/nonlocal, import-time side effects",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--top", type=int, default=None, help="list at most N modules (default: config, 50)")
    p.add_argument("--fail-over", type=float, default=None, metavar="SCORE",
                   help="exit 1 when a module's score is above SCORE")
    p.set_defaults(func=cmd_globals_audit)
