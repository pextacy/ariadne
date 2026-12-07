"""Minimum Python version the code needs, per file with reasons, checked against ``requires-python``.

Usage::

    ariadne pyversion --repo path/to/repo                       # JSON on stdout
    ariadne pyversion --repo R --format md --out /tmp/pyver.md   # markdown report
    ariadne pyversion --repo R src/pkg --exclude 'tests/*'       # only some paths
    ariadne pyversion --repo R --declared 3.8                    # compare with this instead of the metadata

Syntax (always counts, the parser must accept the whole file): walrus and positional-only parameters
(3.8), ``f"{x=}"`` (3.8), relaxed decorators (3.9), ``match`` and parenthesized context managers (3.10),
``except*`` and ``a[*b]`` (3.11), PEP 695 type parameters / ``type`` aliases and PEP 701 f-strings --
quote reuse, backslashes, comments or line breaks inside a replacement field (3.12); older markers
(f-strings, variable annotations, numeric underscores 3.6; ``async``/``await``, ``@``, PEP 448 3.5).

Runtime (skipped inside ``if sys.version_info >= ...``, ``if TYPE_CHECKING:`` and ``try/except
ImportError`` fallbacks): stdlib modules (``zoneinfo`` 3.9, ``tomllib`` 3.11, ...), APIs resolved
through the file's imports (``functools.cache`` 3.9, ``itertools.pairwise`` 3.10, ``datetime.UTC``
3.11, ``typing.Self`` 3.11, ...), new builtins and keyword arguments (``zip(strict=)`` 3.10,
``@dataclass(slots=)`` 3.10), distinctive methods (``.removeprefix`` 3.9, a heuristic) and ``X | Y`` /
``list[int]`` in annotations that are evaluated at runtime (no ``from __future__ import annotations``).

The declared minimum comes from ``[project] requires-python`` / poetry's ``python`` in pyproject.toml,
``[options] python_requires`` in setup.cfg or ``python_requires=`` in setup.py. Verdicts: ``ok``,
``mismatch`` (the code needs more than declared; exit 1), ``undeclared``. Exit 2 on bad input.
Read-only. Config (``features.pyversion``): ``floor`` ("3.0"), ``max_reasons`` (20), ``exclude_dirs``.
"""
from __future__ import annotations

import argparse
import ast
import configparser
import io
import json
import re
import tokenize
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import dotted_name as _dotted

FEATURE = {
    "name": "pyversion",
    "summary": "minimum Python version the code needs (syntax + stdlib APIs) per file with reasons; "
               "flags a requires-python mismatch",
    "commands": ["pyversion"],
}

DEFAULTS: dict[str, Any] = {"floor": "3.0", "max_reasons": 20, "exclude_dirs": []}
FORMATS = ("json", "md")
V = tuple[int, int]
SYNTAX = "syntax"
_GUARD_EXC = {"ImportError", "ModuleNotFoundError", "AttributeError", "NameError", "Exception"}


def _version_cmp(test: ast.expr) -> tuple[str, V] | None:
    """``sys.version_info >= (3, 9)`` -> ('ge', (3, 9)); ``< (3, 9)`` -> ('lt', ...)."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return None
    left, op, right = test.left, test.ops[0], test.comparators[0]
    if isinstance(left, ast.Tuple):  # (3, 9) <= sys.version_info
        left, right = right, left
        op = {ast.LtE: ast.GtE(), ast.Lt: ast.Gt(), ast.Gt: ast.Lt(), ast.GtE: ast.LtE()}.get(type(op), op)
    if isinstance(left, ast.Subscript):
        left = left.value
    if _dotted(left) not in ("sys.version_info", "version_info") or not isinstance(right, ast.Tuple):
        return None
    nums = [e.value for e in right.elts if isinstance(e, ast.Constant) and isinstance(e.value, int)]
    if len(nums) < 2:
        return None
    v = (nums[0], nums[1])
    if isinstance(op, (ast.GtE, ast.Gt)):
        return "ge", v
    if isinstance(op, (ast.Lt, ast.LtE)):
        return "lt", v
    return None


class _Scanner(ast.NodeVisitor):
    def __init__(self, text: str, tree: ast.Module):
        from ariadne.features._pyversion_files import Text
        from ariadne.features._tidy_imports_scan import bound_names

        self.text, self.txt, self.tree = text, Text(text), tree
        self.found: list[dict[str, Any]] = []
        self.binds: dict[str, str] = {}
        self.bound = bound_names(tree)
        self.guards: list[tuple[int, int, V | None]] = []
        self.future_ann = any(isinstance(s, ast.ImportFrom) and s.module == "__future__"
                              and any(a.name == "annotations" for a in s.names) for s in tree.body)
        self._ann_depth = 0          # inside an annotation that is evaluated at runtime
        self._func_depth = 0

    def add(self, feature: str, v: V, node: ast.AST | int, kind: str, detail: str = "") -> None:
        line = node if isinstance(node, int) else getattr(node, "lineno", 0)
        guarded = kind != SYNTAX and any(a <= line <= b and (cap is None or v <= cap) for a, b, cap in self.guards)
        self.found.append({"feature": feature, "version": v, "line": line, "kind": kind, "guarded": guarded,
                           **({"detail": detail} if detail else {})})

    def visit_If(self, node: ast.If) -> None:
        end = node.end_lineno or node.lineno
        cmp = _version_cmp(node.test)
        name = _dotted(node.test) or ""
        body_end = max((s.end_lineno or s.lineno) for s in node.body)
        if name.endswith("TYPE_CHECKING"):
            self.guards.append((node.lineno, body_end, None))
        elif cmp and cmp[0] == "ge":
            self.guards.append((node.lineno, body_end, cmp[1]))
        elif cmp and cmp[0] == "lt" and node.orelse:
            self.guards.append((body_end + 1, end, cmp[1]))
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        names: set[str] = set()
        for h in node.handlers:
            if h.type is None:
                names.add("Exception")
            for t in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type] if h.type else []):
                names.add((_dotted(t) or "").rsplit(".", 1)[-1])
        if names & _GUARD_EXC and node.body:
            self.guards.append((node.lineno, max((s.end_lineno or s.lineno) for s in node.body), None))
        self.generic_visit(node)

    def visit_TryStar(self, node: ast.AST) -> None:
        self.add("except* (exception groups)", (3, 11), node, SYNTAX)
        self.visit_Try(node)  # type: ignore[arg-type]

    def _module(self, name: str, node: ast.AST) -> None:
        from ariadne.features._pyversion_rules import MODULES

        parts = name.split(".")
        for i in range(len(parts), 0, -1):
            mod = ".".join(parts[:i])
            if mod in MODULES:
                self.add(f"import {mod}", MODULES[mod], node, "module")
                return

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            self.binds[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            self._module(a.name, node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        from ariadne.features._pyversion_rules import APIS, MODULES

        if node.level or not node.module or node.module == "__future__":
            return
        self._module(node.module, node)
        for a in node.names:
            full = f"{node.module}.{a.name}"
            self.binds[a.asname or a.name] = full
            if full in APIS:
                self.add(full, APIS[full], node, "api")
            elif full in MODULES:
                self.add(f"import {full}", MODULES[full], node, "module")

    def _resolve(self, node: ast.AST) -> str | None:
        d = _dotted(node)
        if d is None:
            return None
        head, _, rest = d.partition(".")
        if head in self.binds:
            return self.binds[head] + ("." + rest if rest else "")
        return None

    def visit_Name(self, node: ast.Name) -> None:
        from ariadne.features._pyversion_rules import BUILTINS

        if isinstance(node.ctx, ast.Load) and node.id in BUILTINS and node.id not in self.bound:
            self.add(f"builtin {node.id}", BUILTINS[node.id], node, "builtin")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        from ariadne.features._pyversion_rules import APIS

        full = self._resolve(node)
        if full in APIS:
            self.add(full, APIS[full], node, "api")
        else:
            self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        from ariadne.features._pyversion_rules import KWARGS, METHODS

        func = node.func
        name = self._resolve(func) or (func.id if isinstance(func, ast.Name) and func.id not in self.bound else None)
        for kw in node.keywords:
            if kw.arg and name and (name, kw.arg) in KWARGS:
                self.add(f"{name}({kw.arg}=...)", KWARGS[(name, kw.arg)], node, "kwarg")
        if isinstance(func, ast.Attribute) and func.attr in METHODS and self._resolve(func) is None:
            v, label = METHODS[func.attr]
            self.add(f".{func.attr}()", v, node, "method", f"assumed {label}")
        if name in ("isinstance", "issubclass") and len(node.args) == 2 and self._has_bitor(node.args[1]):
            self.add(f"{name}() with X | Y", (3, 10), node, "runtime-annotation")
        self.generic_visit(node)

    @staticmethod
    def _has_bitor(node: ast.AST) -> bool:
        return isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr)

    def _annotation(self, ann: ast.expr | None, evaluated: bool) -> None:
        if ann is None:
            return
        if not evaluated or self.future_ann:
            return  # never evaluated: neither X | Y nor list[int] needs a newer runtime
        for sub in ast.walk(ann):
            if self._has_bitor(sub):
                self.add("X | Y in a runtime annotation", (3, 10), sub, "runtime-annotation")
                break
        self._ann_depth += 1
        self.visit(ann)
        self._ann_depth -= 1

    def visit_Subscript(self, node: ast.Subscript) -> None:
        from ariadne.features._pyversion_rules import RUNTIME_GENERIC_BUILTINS

        if isinstance(node.value, ast.Name) and node.value.id in RUNTIME_GENERIC_BUILTINS \
                and node.value.id not in self.bound:
            self.add(f"{node.value.id}[...] generic (PEP 585)", (3, 9), node, "runtime-annotation")
        sl = node.slice
        if isinstance(sl, ast.Starred) or (isinstance(sl, ast.Tuple) and any(isinstance(e, ast.Starred)
                                                                              for e in sl.elts)):
            self.add("star expression in subscript", (3, 11), node, SYNTAX)
        self.generic_visit(node)

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        a = node.args
        if a.posonlyargs:
            self.add("positional-only parameters", (3, 8), node, SYNTAX)
        if isinstance(node, ast.Lambda):
            self.generic_visit(node)
            return
        if getattr(node, "type_params", None):
            self.add("type parameter syntax (PEP 695)", (3, 12), node, SYNTAX)
        if isinstance(node, ast.AsyncFunctionDef):
            self.add("async def", (3, 5), node, SYNTAX)
            if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(node)):
                self.add("async generator", (3, 6), node, SYNTAX)
        for d in node.decorator_list:
            self._decorator(d)
            self.visit(d)
        for p in [*a.posonlyargs, *a.args, *a.kwonlyargs, *(x for x in (a.vararg, a.kwarg) if x)]:
            self._annotation(p.annotation, True)
        for d in [*a.defaults, *(x for x in a.kw_defaults if x is not None)]:
            self.visit(d)
        self._annotation(node.returns, True)
        self._func_depth += 1
        for s in node.body:
            self.visit(s)
        self._func_depth -= 1

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _function  # type: ignore[assignment]

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if getattr(node, "type_params", None):
            self.add("type parameter syntax (PEP 695)", (3, 12), node, SYNTAX)
        for d in node.decorator_list:
            self._decorator(d)
            self.visit(d)
        saved, self._func_depth = self._func_depth, 0   # a class body runs, its annotations are evaluated
        for n in [*node.bases, *node.keywords, *node.body]:
            self.visit(n)
        self._func_depth = saved

    def _decorator(self, d: ast.expr) -> None:
        target = d.func if isinstance(d, ast.Call) else d
        if _dotted(target) is None:
            self.add("relaxed decorator expression (PEP 614)", (3, 9), d, SYNTAX)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.add("variable annotation", (3, 6), node, SYNTAX)
        self._annotation(node.annotation, self._func_depth == 0)
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)

    def visit_NamedExpr(self, node: ast.AST) -> None:
        self.add("assignment expression (walrus)", (3, 8), node, SYNTAX)
        self.generic_visit(node)

    def visit_Match(self, node: ast.AST) -> None:
        self.add("match statement", (3, 10), node, SYNTAX)
        self.generic_visit(node)

    def visit_TypeAlias(self, node: ast.AST) -> None:
        self.add("type alias statement (PEP 695)", (3, 12), node, SYNTAX)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self.add("f-string", (3, 6), node, SYNTAX)
        self.generic_visit(node)

    def visit_Await(self, node: ast.AST) -> None:
        self.add("await", (3, 5), node, SYNTAX)
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.MatMult):
            self.add("matrix multiplication operator", (3, 5), node, SYNTAX)
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        if node.is_async:
            self.add("async comprehension", (3, 6), node.target, SYNTAX)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        v = node.value
        if isinstance(v, ast.Tuple) and any(isinstance(e, ast.Starred) for e in v.elts) \
                and not self.txt.segment(v).startswith("("):
            self.add("unparenthesized star in return/yield", (3, 8), node, SYNTAX)
        self.generic_visit(node)

    visit_Yield = visit_Return  # type: ignore[assignment]

    def visit_Dict(self, node: ast.Dict) -> None:
        if any(k is None for k in node.keys):
            self.add("dict unpacking in display (PEP 448)", (3, 5), node, SYNTAX)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if self._func_depth == 0 and self._has_bitor(node.value) and any(
                isinstance(n, ast.Constant) and n.value is None for n in ast.walk(node.value)):
            self.add("X | None type alias at runtime", (3, 10), node, "runtime-annotation")
        self.generic_visit(node)

    def scan_tokens(self) -> None:
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(self.text).readline))
        except (tokenize.TokenError, SyntaxError, IndentationError):
            return
        off = lambda pos: self.txt.starts[pos[0] - 1] + pos[1] if pos[0] - 1 < len(self.txt.starts) else 0  # noqa
        fstrings: list[tuple[int, int, str]] = []
        stack: list[tuple[int, str]] = []
        comments: list[int] = []
        fs_start = getattr(tokenize, "FSTRING_START", -1)
        fs_end = getattr(tokenize, "FSTRING_END", -1)
        for t in toks:
            if t.type == tokenize.NUMBER and "_" in t.string:
                self.add("underscore in numeric literal", (3, 6), t.start[0], SYNTAX)
            elif t.type == fs_start:
                stack.append((off(t.start), t.string.lstrip("fFrRbBuU")))
            elif t.type == fs_end and stack:
                s, q = stack.pop()
                fstrings.append((s, off(t.end), q))
            elif t.type == tokenize.COMMENT:
                comments.append(off(t.start))
        self._pep701(fstrings, comments)
        self._paren_with(toks, off)

    def _pep701(self, fstrings: list[tuple[int, int, str]], comments: list[int]) -> None:
        seen: set[int] = set()
        for js in ast.walk(self.tree):
            if not isinstance(js, ast.FormattedValue) or not hasattr(js.value, "lineno"):
                continue
            s, e = self.txt.start(js.value), self.txt.end(js.value)
            owner = [f for f in fstrings if f[0] < s and e < f[1]]
            if not owner:
                continue
            q = max(owner)[2]
            expr = self.text[s:e]
            tail = self.text[e:e + 4].lstrip(" ")
            if tail.startswith("=") and not tail.startswith("=="):
                self.add("self-documenting f-string {x=}", (3, 8), js.value, SYNTAX)
            reason = ("reused quote inside replacement field" if q in expr else
                      "backslash inside replacement field" if "\\" in expr else
                      "comment inside replacement field" if any(s <= c < e for c in comments) else
                      "line break in single-quoted f-string field" if "\n" in expr and len(q) == 1 else "")
            if reason and js.value.lineno not in seen:
                seen.add(js.value.lineno)
                self.add(f"f-string: {reason} (PEP 701)", (3, 12), js.value, SYNTAX)

    def _paren_with(self, toks: list[tokenize.TokenInfo], off: Any) -> None:
        withs = [n for n in ast.walk(self.tree) if isinstance(n, (ast.With, ast.AsyncWith))]
        if not withs:
            return
        index = {off(t.start): i for i, t in enumerate(toks)}
        for w in withs:
            i = index.get(self.txt.start(w))
            if i is None:
                continue
            while i < len(toks) and toks[i].string != "with":
                i += 1
            i += 1
            if i >= len(toks) or toks[i].string != "(":
                continue
            depth, j = 0, i
            for j in range(i, len(toks)):
                if toks[j].string in "([{" and toks[j].type == tokenize.OP:
                    depth += 1
                elif toks[j].string in ")]}" and toks[j].type == tokenize.OP:
                    depth -= 1
                    if depth == 0:
                        break
            if j + 1 >= len(toks) or toks[j + 1].string != ":":
                continue
            close = off(toks[j].start)
            if any(it.optional_vars is not None and self.txt.end(it.optional_vars) < close for it in w.items):
                self.add("parenthesized context managers", (3, 10), w, SYNTAX)


def scan_source(text: str, tree: ast.Module) -> list[dict[str, Any]]:
    """Every version-relevant feature of one module (``version`` as a tuple)."""
    sc = _Scanner(text, tree)
    sc.visit(tree)
    sc.scan_tokens()
    return sc.found


def summarise_file(rel: str, found: list[dict[str, Any]], floor: V, max_reasons: int) -> dict[str, Any]:
    from ariadne.features._pyversion_files import fmt_version

    active = [f for f in found if not f["guarded"]]
    groups: dict[str, dict[str, Any]] = {}
    for f in sorted(active, key=lambda f: f["line"]):
        g = groups.setdefault(f["feature"], {"feature": f["feature"], "version": f["version"], "kind": f["kind"],
                                             "line": f["line"], "count": 0, **({"detail": f["detail"]}
                                                                               if "detail" in f else {})})
        g["count"] += 1
    reasons = sorted(groups.values(), key=lambda g: (tuple(-x for x in g["version"]), g["line"]))
    minimum = max([floor, *(g["version"] for g in reasons)])
    return {"path": rel, "minimum": fmt_version(minimum), "_min": minimum,
            "guarded": sum(f["guarded"] for f in found),
            "reasons": [{**g, "version": fmt_version(g["version"])} for g in reasons[:max_reasons]],
            "n_reasons": len(reasons)}


_SPEC_RE = re.compile(r"(>=|>|~=|==|\^|~|<=|<|!=)?\s*(\d+)(?:\.(\d+))?")


def lower_bound(spec: str) -> V | None:
    """Highest lower bound of a ``requires-python`` specifier (``>=3.8,<4`` -> (3, 8))."""
    best: V | None = None
    for clause in re.split(r"[,|]", spec):
        m = _SPEC_RE.search(clause.strip())
        if not m or m.group(1) in ("<", "<=", "!="):
            continue
        v = (int(m.group(2)), int(m.group(3) or 0))
        if m.group(1) == ">" and m.group(3) is None:
            v = (v[0] + 1, 0)
        best = v if best is None or v > best else best
    return best


def declared_requirement(repo: Path) -> dict[str, Any] | None:
    """``{"spec", "source", "minimum"}`` from pyproject.toml, setup.cfg or setup.py (first found)."""
    import tomllib

    pp = repo / "pyproject.toml"
    if pp.is_file():
        try:
            data = tomllib.loads(pp.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError):
            data = {}
        spec = (data.get("project") or {}).get("requires-python") or \
            (((data.get("tool") or {}).get("poetry") or {}).get("dependencies") or {}).get("python")
        if isinstance(spec, str):
            return {"spec": spec, "source": "pyproject.toml", "minimum": lower_bound(spec)}
    cfg = repo / "setup.cfg"
    if cfg.is_file():
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read_string(cfg.read_text(encoding="utf-8"))
            spec = cp.get("options", "python_requires", fallback=None)
        except (configparser.Error, OSError, UnicodeDecodeError):
            spec = None
        if spec:
            return {"spec": spec.strip(), "source": "setup.cfg", "minimum": lower_bound(spec)}
    sp = repo / "setup.py"
    if sp.is_file():
        try:
            tree = ast.parse(sp.read_text(encoding="utf-8"))
        except (SyntaxError, OSError, UnicodeDecodeError, ValueError):
            return None
        for n in ast.walk(tree):
            if isinstance(n, ast.keyword) and n.arg == "python_requires" and isinstance(n.value, ast.Constant) \
                    and isinstance(n.value.value, str):
                return {"spec": n.value.value, "source": "setup.py", "minimum": lower_bound(n.value.value)}
    return None


def build_report(repo: Path | None, paths: list[Path], include: list[str], exclude: list[str],
                 opts: dict[str, Any], declared_override: str | None = None) -> dict[str, Any]:
    from ariadne.features._pyversion_files import collect, fmt_version, parse_version, read_parse, redact

    floor = parse_version(str(opts["floor"]), "floor")
    root, sources = collect(repo, paths, include, exclude, opts.get("exclude_dirs") or [])
    files, errors = [], []
    counts: Counter[str] = Counter()
    for src in sources:
        text, tree, err = read_parse(src)
        if tree is None or text is None:
            errors.append({"path": redact(src.rel), "error": redact(err or "")[:200]})
            continue
        row = summarise_file(redact(src.rel), scan_source(text, tree), floor, int(opts["max_reasons"]))
        counts.update(r["feature"] for r in row["reasons"])
        files.append(row)
    if declared_override:
        declared: dict[str, Any] | None = {"spec": f">={declared_override}", "source": "--declared",
                                           "minimum": parse_version(declared_override, "--declared")}
    else:
        declared = declared_requirement(root)
    overall = max([floor, *(f["_min"] for f in files)])
    dmin = declared.get("minimum") if declared else None
    blockers = [{"path": f["path"], "minimum": f["minimum"],
                 "reasons": [r for r in f["reasons"] if parse_version(r["version"]) > dmin]}
                for f in files if dmin is not None and f["_min"] > dmin]
    verdict = "undeclared" if dmin is None else "mismatch" if overall > dmin else "ok"
    files.sort(key=lambda f: (tuple(-x for x in f["_min"]), f["path"]))
    return {
        "repo": redact(str(root)), "minimum": fmt_version(overall),
        "declared": None if declared is None else {**declared, "minimum": fmt_version(dmin)},
        "verdict": verdict,
        "note": ("declared minimum is stricter than the code needs" if dmin is not None and overall < dmin
                 else None),
        "blockers": blockers,
        "files": [{k: v for k, v in f.items() if k != "_min"} for f in files],
        "features": dict(counts.most_common()),
        "n_files": len(files), "errors": errors,
    }


def render_md(rep: dict[str, Any]) -> str:
    from ariadne.features._pyversion_files import md_cell

    d = rep["declared"]
    out = ["## Minimum Python version", "",
           f"- **Code needs:** Python {rep['minimum']}",
           f"- **Declared:** {f'`{md_cell(d['spec'])}` ({d['source']})' if d else 'nothing declared'}",
           f"- **Verdict:** {rep['verdict']}" + (f" -- {rep['note']}" if rep["note"] else ""),
           f"- Files scanned: {rep['n_files']}" + (f", unparsable: {len(rep['errors'])}" if rep["errors"] else ""),
           ""]
    if rep["blockers"]:
        out += ["### Above the declared minimum", "", "| File | Needs | Line | Feature |", "|---|---|--:|---|"]
        for b in rep["blockers"]:
            for r in b["reasons"]:
                out.append(f"| `{md_cell(b['path'])}` | {r['version']} | {r['line']} | {md_cell(r['feature'])} |")
        out.append("")
    out += ["### Per file", "", "| File | Minimum | Top reasons |", "|---|---|---|"]
    for f in rep["files"]:
        top = "; ".join(f"{md_cell(r['feature'])} ({r['version']}, L{r['line']})" for r in f["reasons"][:3])
        out.append(f"| `{md_cell(f['path'])}` | {f['minimum']} | {top or '-'} |")
    if rep["errors"]:
        out += ["", "### Unparsable", ""] + [f"- `{md_cell(e['path'])}`: {md_cell(e['error'])}" for e in rep["errors"]]
    return "\n".join(out) + "\n"


def cmd_pyversion(args: argparse.Namespace) -> int:
    from ariadne.features._pyversion_files import emit, load_conf, parse_version

    opts = load_conf(args, "pyversion", DEFAULTS)
    if int(opts["max_reasons"]) < 1:
        raise ValueError("max_reasons must be >= 1")
    if args.declared:
        parse_version(args.declared, "--declared")
    rep = build_report(args.repo, args.paths, args.include, args.exclude, opts, args.declared)
    rendered = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2, default=str)
    emit(rendered, args.out, {"format": args.format, "minimum": rep["minimum"], "verdict": rep["verdict"]})
    return 1 if rep["verdict"] == "mismatch" else 0


def register(sub: Any) -> None:
    from ariadne.features._pyversion_files import add_scan_args

    p = sub.add_parser("pyversion", help="minimum Python version the code needs vs requires-python",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--declared", default=None, metavar="X.Y",
                   help="compare with this minimum instead of the project's requires-python")
    p.set_defaults(func=cmd_pyversion)
