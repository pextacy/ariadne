"""PEP 585 / PEP 604 rewrite: ``List[int]`` -> ``list[int]``, ``Optional[X]`` -> ``X | None``,
``Union[A, B]`` -> ``A | B``, then drop the ``typing`` imports that became unused.

Usage::

    ariadne typing-modernize --repo path/to/repo                     # dry run, target from requires-python
    ariadne typing-modernize --repo R --target-python 3.10 --format diff
    ariadne typing-modernize --repo R src/pkg --target-python 3.9 --write
    ariadne typing-modernize --repo R --check                        # exit 1 when something would change

What is rewritten where:

* ``List/Dict/Set/FrozenSet/Tuple/Type`` (from ``typing`` or ``typing.X``) -> builtins when the target is
  3.9+, or -- inside annotations only -- when the module has ``from __future__ import annotations``;
* ``Optional[X]`` -> ``X | None`` and ``Union[A, B, ...]`` -> ``A | B | ...`` when the target is 3.10+, or
  inside annotations under the ``__future__`` import. Runtime positions (type aliases, ``cast()``,
  base classes) are only rewritten when the target itself supports the syntax;
* ``--keep-runtime-typing`` ignores the ``__future__`` import (for code that resolves annotations at
  runtime, e.g. pydantic or dataclass introspection on old Pythons).

Skipped, with a reason: string forward references in ``|`` unions that would be evaluated, bare-name
rewrites when the module rebinds ``list``/``dict``/``type``/..., spans containing comments. Only the
expression spans change (token-exact); imports of names no longer used are removed or shortened
(``__all__`` and string annotations count as uses). The result is re-parsed and a second run is a
no-op. Exit codes: 0 ok, 1 ``--check`` with pending changes, 2 bad input. Writes only with
``--write``. Config (``features.typing-modernize``): ``target_python`` (null: the project's declared
``requires-python``, else 3.9), ``exclude_dirs``.
"""
from __future__ import annotations

import argparse
import ast
import io
import tokenize
from typing import Any

FEATURE = {
    "name": "typing-modernize",
    "summary": "PEP 585/604 rewrite (List->list, Optional[X]->X | None, Union->|) respecting the target Python "
               "and __future__ annotations; removes unused typing imports; diff dry-run, --write",
    "commands": ["typing-modernize"],
}

DEFAULTS: dict[str, Any] = {"target_python": None, "exclude_dirs": []}
PEP585 = {"List": "list", "Dict": "dict", "Set": "set", "FrozenSet": "frozenset", "Tuple": "tuple", "Type": "type"}
PEP604 = {"Optional", "Union"}
_WRAP_PARENTS = (ast.Attribute, ast.Call, ast.Await, ast.UnaryOp, ast.Starred)


def _has_comment(seg: str) -> bool:
    try:
        return any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(seg).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return True


class _Rewriter:
    def __init__(self, text: str, tree: ast.Module, target: tuple[int, int], keep_runtime: bool):
        from ariadne.features._pyversion_files import Text
        from ariadne.features._tidy_imports_scan import bound_names

        self.txt = Text(text)
        self.target = target
        future = any(isinstance(s, ast.ImportFrom) and s.module == "__future__"
                     and any(a.name == "annotations" for a in s.names) for s in tree.body)
        self.lazy_ann = future and not keep_runtime
        self.names: dict[str, str] = {}      # local name -> typing name
        self.modules: set[str] = set()       # local names of the typing module
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module == "typing" and not n.level:
                for a in n.names:
                    self.names[a.asname or a.name] = a.name
            elif isinstance(n, ast.Import):
                self.modules |= {a.asname or a.name for a in n.names if a.name == "typing"}
        bound = bound_names(tree)
        self.shadowed = {b for b in PEP585.values() if b in bound}
        rebinds = _rebinds(tree)
        self.names = {k: v for k, v in self.names.items() if rebinds.get(k, 0) == 0}
        self.skipped: list[dict[str, Any]] = []
        self.changes: list[dict[str, Any]] = []

    def tname(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return self.names.get(node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in self.modules:
            return node.attr
        return None

    def ok585(self, ann: bool) -> bool:
        return self.target >= (3, 9) or (ann and self.lazy_ann)

    def ok604(self, ann: bool) -> bool:
        return self.target >= (3, 10) or (ann and self.lazy_ann)

    def skip(self, node: ast.AST, reason: str) -> None:
        self.skipped.append({"line": node.lineno, "reason": reason,  # type: ignore[attr-defined]
                             "text": self.txt.segment(node).splitlines()[0][:160]})

    def render(self, node: ast.AST, ann: bool) -> str:
        base = self.txt.start(node)
        seg = self.txt.segment(node)
        out, pos = [], 0
        for s, e, r in sorted(self.edits(node, ann)):
            out.append(seg[pos:s - base])
            out.append(r)
            pos = e - base
        out.append(seg[pos:])
        return "".join(out)

    def edits(self, node: ast.AST, ann: bool, parent: ast.AST | None = None) -> list[tuple[int, int, str]]:
        if isinstance(node, ast.Subscript):
            name = self.tname(node.value)
            if name in PEP604:
                res = self._union(node, name, ann, parent)
                if res is not None:
                    return res
            elif name in PEP585:
                builtin = PEP585[name]
                if not self.ok585(ann):
                    self.skip(node, f"{name}[...] -> {builtin}[...] needs Python 3.9 at runtime here")
                elif builtin in self.shadowed:
                    self.skip(node, f"the module rebinds {builtin!r}")
                else:
                    return [(self.txt.start(node.value), self.txt.end(node.value), builtin)] + \
                        self.edits(node.slice, ann, node)
        elif ann and isinstance(node, (ast.Name, ast.Attribute)) and self.tname(node) in PEP585 \
                and self.ok585(ann) and PEP585[self.tname(node) or ""] not in self.shadowed:
            return [(self.txt.start(node), self.txt.end(node), PEP585[self.tname(node) or ""])]
        out: list[tuple[int, int, str]] = []
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                out += self.edits(child, ann, node)
        return out

    def _union(self, node: ast.Subscript, name: str, ann: bool, parent: ast.AST | None
               ) -> list[tuple[int, int, str]] | None:
        if not self.ok604(ann):
            self.skip(node, f"{name}[...] -> X | Y needs Python 3.10 at runtime here")
            return None
        elts = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        evaluated = not (ann and self.lazy_ann)
        if evaluated and any(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in elts):
            self.skip(node, "string forward reference in an evaluated X | Y union")
            return None
        if _has_comment(self.txt.segment(node)):
            self.skip(node, "comment inside the subscript")
            return None
        parts = []
        for e in elts:
            r = self.render(e, ann)
            if isinstance(e, (ast.IfExp, ast.Lambda, ast.NamedExpr)) or (
                    isinstance(e, ast.BinOp) and not isinstance(e.op, ast.BitOr)):
                r = f"({r})"
            parts.append(" ".join(r.split()) if "\n" in r else r)
        if name == "Optional":
            if len(elts) != 1:
                return None
            parts.append("None")
        text = " | ".join(parts)
        if len(parts) > 1 and (isinstance(parent, _WRAP_PARENTS) or (isinstance(parent, ast.Subscript)
                                                                      and parent.value is node)
                               or (isinstance(parent, ast.BinOp) and not isinstance(parent.op, ast.BitOr))):
            text = f"({text})"
        return [(self.txt.start(node), self.txt.end(node), text)]

    def run(self, tree: ast.Module) -> list[tuple[int, int, str]]:
        ann_nodes: list[ast.expr] = []
        for n in ast.walk(tree):
            if isinstance(n, ast.arg) and n.annotation is not None:
                ann_nodes.append(n.annotation)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.returns is not None:
                ann_nodes.append(n.returns)
            elif isinstance(n, ast.AnnAssign):
                ann_nodes.append(n.annotation)
        ann_ids = {id(a) for a in ann_nodes}
        edits = [e for a in ann_nodes for e in self.edits(a, True)]

        def runtime(node: ast.AST, parent: ast.AST | None) -> None:
            for child in ast.iter_child_nodes(node):
                if id(child) in ann_ids:
                    continue
                if isinstance(child, ast.expr):
                    edits.extend(self.edits(child, False, node))
                else:
                    runtime(child, node)

        runtime(tree, None)
        return edits


def _rebinds(tree: ast.Module) -> dict[str, int]:
    """How often each name is (re)bound by something other than an import."""
    out: dict[str, int] = {}
    for n in ast.walk(tree):
        name = None
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            name = n.id
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = n.name
        if name:
            out[name] = out.get(name, 0) + 1
    return out


def _alias_src(a: ast.alias) -> str:
    return f"{a.name} as {a.asname}" if a.asname else a.name


def cleanup_imports(text: str, before: set[str], typing_names: set[str]) -> tuple[str, list[dict[str, Any]],
                                                                                   list[dict[str, Any]]]:
    """Remove/shorten typing imports whose names were used before the rewrite and are unused now."""
    from ariadne.features._pyversion_files import Text, apply_edits
    from ariadne.features._tidy_imports_scan import used_names

    tree = ast.parse(text)
    used = used_names(tree)
    txt = Text(text)
    edits, changes, skipped = [], [], []
    blocks: dict[int, list[ast.stmt]] = {}
    for n in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            for s in (getattr(n, field, None) if isinstance(getattr(n, field, None), list) else []):
                if isinstance(s, ast.stmt):
                    blocks[id(s)] = getattr(n, field)
    for s in ast.walk(tree):
        if isinstance(s, ast.ImportFrom) and s.module == "typing" and not s.level:
            gone = [a for a in s.names if a.name in typing_names and (a.asname or a.name) in before
                    and (a.asname or a.name) not in used]
        elif isinstance(s, ast.Import) and len(s.names) == 1 and s.names[0].name == "typing":
            b = s.names[0].asname or "typing"
            gone = list(s.names) if b in before and b not in used else []
        else:
            continue
        if not gone:
            continue
        seg = txt.segment(s)
        if _has_comment(seg):
            skipped.append({"line": s.lineno, "reason": "comment inside the import; unused names left", "text": seg})
            continue
        kept = [a for a in s.names if a not in gone]
        start, end = txt.start(s), txt.end(s)
        line_start = txt.starts[s.lineno - 1]
        line_end = txt.starts[s.end_lineno] if s.end_lineno < len(txt.starts) else len(text)  # type: ignore[operator]
        if kept:
            if "\n" in seg:
                second = seg.split("\n")[1]
                indent = (second[:len(second) - len(second.lstrip())] if "(" in seg else "") or "    "
                new = "from typing import (\n" + "".join(f"{indent}{_alias_src(a)},\n" for a in kept) + ")"
            else:
                new = "from typing import " + ", ".join(_alias_src(a) for a in kept)
            edits.append((start, end, new))
        elif text[line_start:start].strip() == "" and text[end:line_end].strip() == "" \
                and len(blocks.get(id(s), [])) > 1:
            new = ""
            edits.append((line_start, line_end, ""))
        else:
            skipped.append({"line": s.lineno, "reason": "import shares its line or is alone in its block",
                            "text": seg.splitlines()[0]})
            continue
        changes.append({"line": s.lineno, "kind": "import", "old": seg, "new": new,
                        "removed": [_alias_src(a) for a in gone]})
    return apply_edits(text, edits), changes, skipped


def rewrite_source(text: str, tree: ast.Module, target: tuple[int, int], keep_runtime: bool = False
                   ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """(new text, changes, skipped) for one module."""
    from ariadne.features._pyversion_files import apply_edits, redact
    from ariadne.features._tidy_imports_scan import used_names

    rw = _Rewriter(text, tree, target, keep_runtime)
    if not rw.names and not rw.modules:
        return text, [], []
    edits = sorted(set(rw.run(tree)))
    changes = []
    for s, e, r in edits:
        line = text.count("\n", 0, s) + 1
        changes.append({"line": line, "kind": "annotation", "old": redact(text[s:e])[:200], "new": redact(r)[:200]})
    new = apply_edits(text, edits)
    imp_changes: list[dict[str, Any]] = []
    imp_skipped: list[dict[str, Any]] = []
    if edits:
        new, imp_changes, imp_skipped = cleanup_imports(new, used_names(tree), set(PEP585) | PEP604)
    skipped = sorted({(s["line"], s["reason"]): s for s in rw.skipped + imp_skipped}.values(),
                     key=lambda s: s["line"])
    for s in skipped:
        s["text"] = redact(s["text"])[:160]
    return new, changes + imp_changes, skipped


def resolve_target(opts: dict[str, Any], cli_value: str | None, root: Any) -> tuple[tuple[int, int], str]:
    from ariadne.features._pyversion_files import parse_version
    from ariadne.features.pyversion import declared_requirement

    if cli_value:
        return parse_version(cli_value, "--target-python"), "--target-python"
    if opts.get("target_python"):
        return parse_version(str(opts["target_python"]), "target_python"), "config"
    declared = declared_requirement(root)
    if declared and declared.get("minimum"):
        return tuple(declared["minimum"]), declared["source"]  # type: ignore[return-value]
    return (3, 9), "default"


def cmd_typing_modernize(args: argparse.Namespace) -> int:
    from ariadne.features._pyversion_files import collect, emit_rewrite, fmt_version, load_conf, run_rewriter

    opts = load_conf(args, "typing-modernize", DEFAULTS)
    root, sources = collect(args.repo, args.paths, args.include, args.exclude, opts.get("exclude_dirs") or [])
    target, origin = resolve_target(opts, args.target_python, root)
    rep = run_rewriter(sources, lambda text, tree, rel: rewrite_source(text, tree, target, args.keep_runtime_typing),
                       write=args.write)
    rep = {"repo": str(root), "target_python": fmt_version(target), "target_from": origin,
           "n_files": len(sources), **rep}
    return emit_rewrite(args, f"typing modernize (target Python {fmt_version(target)})", rep)


def register(sub: Any) -> None:
    from ariadne.features._pyversion_files import add_rewrite_args

    p = sub.add_parser("typing-modernize", help="PEP 585/604 rewrite of typing annotations (List->list, X | None)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_rewrite_args(p)
    p.add_argument("--target-python", default=None, metavar="X.Y",
                   help="lowest Python the code must run on (default: config, then requires-python, then 3.9)")
    p.add_argument("--keep-runtime-typing", action="store_true",
                   help="ignore `from __future__ import annotations` (annotations are introspected at runtime)")
    p.set_defaults(func=cmd_typing_modernize)
