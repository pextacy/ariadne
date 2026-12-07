"""Find mutable default arguments and mutable dataclass field defaults; preview or apply the fix.

Usage::

    ariadne mutable-defaults --repo workspace/targets/simple-salesforce      # JSON on stdout (dry run)
    ariadne mutable-defaults --repo REPO --format diff                       # the fix as a unified diff
    ariadne mutable-defaults --repo REPO --format md --out /tmp/mutable.md   # markdown report
    ariadne mutable-defaults --repo REPO pkg/api.py --write                  # apply the fix in place

A default is *mutable* when it is a ``list``/``dict``/``set`` display, a list/dict/set comprehension, or a
call of a mutable constructor (``list()``, ``dict()``, ``set()``, ``bytearray()``, ``defaultdict(...)``,
``OrderedDict()``, ``Counter()``, ``deque()``, also as ``collections.X``; config ``extra_factories`` adds
names). Function, method, async and lambda defaults (positional and keyword-only) are checked, and so are
class-level fields of ``@dataclass`` classes (``x: list = []`` or ``field(default=[])``).

For every function finding the command reports whether the body *mutates* the argument (a mutating method
such as ``append``/``update``/``add``/``setdefault``, item or slice assignment/deletion, augmented
assignment), whether it *escapes* (returned, stored on an attribute, yielded) -- either makes the shared
default a real bug (severity ``high``), otherwise ``low``.

**Fix** (None sentinel): the default becomes ``None`` and ``if NAME is None: NAME = <old default>`` is
inserted at the top of the body (after the docstring). An annotation is widened to ``X | None`` when the
file has ``from __future__ import annotations`` (otherwise it is left alone and noted). Dataclass fields
become ``field(default_factory=...)`` (``field`` is imported when missing). Lambdas, one-line bodies and
parameters whose name is rebound in a nested scope are reported but not rewritten. The rewritten file must
still parse, or it is left alone. The default run is a dry run; ``--write`` applies the fix, and running it
again changes nothing (idempotent).

Exit codes: 0 no findings (or all fixed with ``--write``), 1 findings remain, 2 bad input. Config
(``features.mutable-defaults``): ``extra_factories``, ``include``/``exclude``/``exclude_dirs``.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import io
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._docstring_audit_files import (Source, add_scan_args, clean, decorator_names, docstring_node,
                                                     emit, md_cell, scan_from_args, to_json)

FEATURE = {
    "name": "mutable-defaults",
    "summary": "mutable default arguments and dataclass field defaults, whether they are mutated, and a "
               "None-sentinel fix as a unified diff (--write applies it)",
    "commands": ["mutable-defaults"],
}

DEFAULTS: dict[str, Any] = {"extra_factories": [], "include": [], "exclude": [], "exclude_dirs": []}
FORMATS = ("json", "md", "diff")
FACTORIES = {"list", "dict", "set", "bytearray", "defaultdict", "OrderedDict", "Counter", "deque", "ChainMap",
             "UserDict", "UserList", "array"}
MUTATORS = {"append", "extend", "insert", "remove", "pop", "clear", "sort", "reverse", "update", "setdefault",
            "popitem", "add", "discard", "difference_update", "intersection_update", "symmetric_difference_update",
            "appendleft", "extendleft", "rotate", "__setitem__", "__delitem__", "__iadd__", "fromkeys"}


@dataclass
class Finding:
    path: str
    line: int
    col: int
    kind: str              # function | lambda | dataclass-field
    owner: str             # qualified function/class name
    name: str              # parameter or field
    default: str
    default_type: str
    mutated: bool = False
    escapes: bool = False
    evidence: list[str] = field(default_factory=list)
    fixable: bool = True
    note: str = ""

    @property
    def severity(self) -> str:
        if self.kind == "dataclass-field":
            return "high"          # dataclasses reject list/dict/set defaults or share them across instances
        return "high" if self.mutated or self.escapes else "low"


def mutable_type(node: ast.AST | None, extra: set[str] = frozenset()) -> str | None:  # type: ignore[assignment]
    """The kind of mutable value ``node`` builds, or None."""
    if isinstance(node, ast.List):
        return "list"
    if isinstance(node, ast.Dict):
        return "dict"
    if isinstance(node, ast.Set):
        return "set"
    if isinstance(node, ast.ListComp):
        return "list-comprehension"
    if isinstance(node, ast.DictComp):
        return "dict-comprehension"
    if isinstance(node, ast.SetComp):
        return "set-comprehension"
    if isinstance(node, ast.Call):
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        if name in FACTORIES or name in extra:
            return f"{name}()"
    return None


def _factory_expr(node: ast.AST, seg: str) -> str:
    """``default_factory`` value for a dataclass field default."""
    if isinstance(node, (ast.List, ast.Dict)) and not getattr(node, "elts", getattr(node, "keys", None)):
        return "list" if isinstance(node, ast.List) else "dict"
    if isinstance(node, ast.Call) and not node.args and not node.keywords:
        return ast.unparse(node.func)
    return f"lambda: {seg}"


def usage(fn: ast.AST, name: str) -> tuple[bool, bool, list[str], bool]:
    """(mutated, escapes, evidence, rebound-in-nested-scope) for parameter ``name`` in ``fn``'s body."""
    mutated = escapes = nested_rebind = False
    evidence: list[str] = []
    body = fn.body if isinstance(fn.body, list) else [fn.body]  # type: ignore[attr-defined]

    def is_param(n: ast.AST) -> bool:
        return isinstance(n, ast.Name) and n.id == name

    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and node is not fn:
                a = node.args
                if name in {x.arg for x in [*a.posonlyargs, *a.args, *a.kwonlyargs]}:
                    nested_rebind = True
            if isinstance(node, (ast.Nonlocal, ast.Global)) and name in node.names:
                nested_rebind = True
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and is_param(node.func.value) \
                    and node.func.attr in MUTATORS:
                mutated = True
                evidence.append(f"line {node.lineno}: {name}.{node.func.attr}(...)")
            elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Subscript) and is_param(t.value):
                        mutated = True
                        what = "deletion" if isinstance(node, ast.Delete) else "assignment"
                        evidence.append(f"line {node.lineno}: item {what} on {name}")
                    elif isinstance(node, ast.AugAssign) and is_param(t):
                        mutated = True
                        evidence.append(f"line {node.lineno}: {name} {type(node.op).__name__} in place")
                    elif isinstance(t, ast.Attribute) and isinstance(node, ast.Assign) and is_param(node.value):
                        escapes = True
                        evidence.append(f"line {node.lineno}: stored as {ast.unparse(t)}")
            elif isinstance(node, (ast.Return, ast.Yield)) and node.value is not None and is_param(node.value):
                escapes = True
                evidence.append(f"line {node.lineno}: {'returned' if isinstance(node, ast.Return) else 'yielded'}")
    if isinstance(fn, ast.Lambda) and is_param(fn.body):
        escapes = True
        evidence.append("returned by the lambda")
    return mutated, escapes, evidence, nested_rebind


def _is_dataclass(cls: ast.ClassDef) -> bool:
    return any(d.split(".")[-1] in ("dataclass", "define", "mutable", "frozen") and
               (d.split(".")[0] in ("dataclass", "dataclasses", "attr", "attrs", "define", "mutable", "frozen"))
               for d in decorator_names(cls))


def _field_default(value: ast.AST | None) -> ast.AST | None:
    """The default value of a dataclass field (``field(default=X)`` unwrapped)."""
    if isinstance(value, ast.Call) and ast.unparse(value.func).split(".")[-1] in ("field", "ib", "attrib"):
        for kw in value.keywords:
            if kw.arg == "default":
                return kw.value
        return None
    return value


def scan_file(src: Source, extra: set[str]) -> list[tuple[Finding, ast.AST, ast.AST, ast.AST | None]]:
    """(finding, owner node, default node, arg node) for every mutable default of a file."""
    out: list[tuple[Finding, ast.AST, ast.AST, ast.AST | None]] = []
    rel = clean(src.rel)
    lines = src.text.split("\n")   # ast's numbering (str.splitlines also breaks on \f, \u2028...)

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                qual = f"{prefix}{child.name}" if not isinstance(child, ast.Lambda) else f"{prefix}<lambda>"
                a = child.args
                positional = [*a.posonlyargs, *a.args]
                pairs = list(zip(positional[len(positional) - len(a.defaults):], a.defaults)) + \
                    [(k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
                for arg, default in pairs:
                    kind = mutable_type(default, extra)
                    if not kind:
                        continue
                    mutated, escapes, ev, rebind = usage(child, arg.arg)
                    f = Finding(rel, default.lineno, default.col_offset + 1,
                                "lambda" if isinstance(child, ast.Lambda) else "function", qual, arg.arg,
                                clean(ast.unparse(default))[:120], kind, mutated, escapes, ev)
                    if isinstance(child, ast.Lambda):
                        f.fixable, f.note = False, "lambda: no body to hold a None check"
                    elif rebind:
                        f.fixable, f.note = False, "name rebound in a nested scope; fix by hand"
                    elif lines[child.body[0].lineno - 1][:child.body[0].col_offset].strip():
                        f.fixable, f.note = False, "one-line body; fix by hand"
                    out.append((f, child, default, arg))
                walk(child, qual + ".<locals>." if not isinstance(child, ast.Lambda) else prefix)
            elif isinstance(child, ast.ClassDef):
                if _is_dataclass(child):
                    for stmt in child.body:
                        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
                            if "ClassVar" in ast.unparse(stmt.annotation):
                                continue
                            default = _field_default(stmt.value)
                            kind = mutable_type(default, extra) if default is not None else None
                            if kind:
                                f = Finding(rel, stmt.lineno, stmt.col_offset + 1, "dataclass-field",
                                            f"{prefix}{child.name}", stmt.target.id,
                                            clean(ast.unparse(default))[:120], kind)
                                out.append((f, child, stmt, None))
                walk(child, f"{prefix}{child.name}.")
            else:
                walk(child, prefix)

    walk(src.tree, "")
    return out


class _Text:
    """Line/column (UTF-8 byte offset, as ``ast`` reports) to string index."""

    def __init__(self, text: str):
        self.text = text
        self.starts = [0]
        for line in text.split("\n")[:-1]:   # only "\n" ends a line for ast (the text is newline-normalised)
            self.starts.append(self.starts[-1] + len(line) + 1)

    def index(self, line: int, col: int) -> int:
        start = self.starts[line - 1]
        end = self.starts[line] if line < len(self.starts) else len(self.text)
        return start + len(self.text[start:end].encode("utf-8")[:col].decode("utf-8", errors="ignore"))

    def span(self, node: ast.AST) -> tuple[int, int]:
        return (self.index(node.lineno, node.col_offset),  # type: ignore[attr-defined]
                self.index(node.end_lineno, node.end_col_offset))  # type: ignore[attr-defined]

    def line(self, n: int) -> str:
        return self.text[self.starts[n - 1]:self.starts[n] if n < len(self.starts) else len(self.text)]


def _field_name(tree: ast.Module) -> tuple[str, str | None]:
    """(how to spell ``dataclasses.field`` here, import line to add or None)."""
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "dataclasses":
            for a in node.names:
                if a.name == "field":
                    return a.asname or "field", None
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "dataclasses":
                    return f"{a.asname or 'dataclasses'}.field", None
    return "field", "from dataclasses import field\n"


def fix_source(src: Source, found: list[tuple[Finding, ast.AST, ast.AST, ast.AST | None]]) -> tuple[str, int]:
    """(new text, number of findings fixed). Unfixable findings are left as they are."""
    tx = _Text(src.text)
    future = any(isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations"
                                                                                   for a in n.names)
                 for n in src.tree.body)
    edits: list[tuple[int, int, str]] = []        # (start, end, replacement) on the original text
    inserts: dict[int, list[str]] = {}            # string index -> lines to insert there (per function)
    fixed = 0
    field_spelling, field_import = _field_name(src.tree)
    need_field_import = False
    for f, owner, default, arg in found:
        if not f.fixable:
            continue
        if f.kind == "dataclass-field":
            stmt = default  # the AnnAssign
            value = stmt.value  # type: ignore[attr-defined]
            dflt = _field_default(value)
            dseg = tx.text[slice(*tx.span(dflt))]
            factory = _factory_expr(dflt, dseg)
            if value is dflt:
                edits.append((*tx.span(value), f"{field_spelling}(default_factory={factory})"))
                need_field_import |= field_import is not None
            else:   # field(default=X, ...) -> field(default_factory=..., ...)
                kw = next(k for k in value.keywords if k.arg == "default")
                edits.append((tx.index(kw.lineno, kw.col_offset), tx.span(kw.value)[1], f"default_factory={factory}"))
            fixed += 1
            continue
        seg = tx.text[slice(*tx.span(default))]
        edits.append((*tx.span(default), "None"))
        note = ""
        if arg is not None and arg.annotation is not None:  # type: ignore[attr-defined]
            ann = ast.unparse(arg.annotation)  # type: ignore[attr-defined]
            if "None" not in ann and "Optional" not in ann and ann != "Any":
                if future:
                    span = tx.span(arg.annotation)  # type: ignore[attr-defined]
                    edits.append((*span, f"{tx.text[slice(*span)]} | None"))
                else:
                    note = "annotation not widened to Optional (no `from __future__ import annotations`)"
        f.note = f.note or note
        body = owner.body  # type: ignore[attr-defined]
        first = body[1] if docstring_node(owner) is not None and len(body) > 1 else body[0]
        if docstring_node(owner) is not None and len(body) == 1:
            line_no = (body[0].end_lineno or body[0].lineno) + 1
            indent_line = tx.line(body[0].lineno)
        else:
            line_no = min([first.lineno, *(d.lineno for d in getattr(first, "decorator_list", []))])
            indent_line = tx.line(first.lineno)
        indent = indent_line[:len(indent_line) - len(indent_line.lstrip())]
        pos = tx.starts[line_no - 1] if line_no - 1 < len(tx.starts) else len(tx.text)
        block = f"{indent}if {f.name} is None:\n{indent}    {f.name} = {seg}\n"
        inserts.setdefault(pos, []).append(block)
        fixed += 1
    if not fixed:
        return src.text, 0
    for pos, blocks in inserts.items():
        edits.append((pos, pos, "".join(blocks)))
    text = src.text
    if not text.endswith("\n") and any(p == len(text) for p in inserts):
        text += "\n"
    for start, end, repl in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        text = text[:start] + repl + text[end:]
    if need_field_import and field_import:
        text = _add_import(text, field_import)
    return text, fixed


def _add_import(text: str, line: str) -> str:
    """Insert ``line`` after the last top-level import (or after the module docstring/future imports)."""
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    for node in tree.body:   # extend a one-line ``from dataclasses import a, b`` when there is one
        if isinstance(node, ast.ImportFrom) and node.module == "dataclasses" and node.end_lineno == node.lineno \
                and "(" not in lines[node.lineno - 1] and ";" not in lines[node.lineno - 1] \
                and "#" not in lines[node.lineno - 1]:
            raw = lines[node.lineno - 1]
            body = raw.rstrip("\r\n")
            lines[node.lineno - 1] = f"{body}, field{raw[len(body):]}"
            return "".join(lines)
    last = 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            last = node.end_lineno or node.lineno
        elif last or not (isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant)):
            break
        else:
            last = node.end_lineno or node.lineno
    return "".join(lines[:last]) + line + "".join(lines[last:])


def write_back(path: Path, text: str) -> None:
    """Write ``text`` (read through ``tokenize.open``: newline-normalised, BOM and coding cookie decoded)
    back with the file's own encoding, BOM and line endings."""
    raw = path.read_bytes()
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)   # "utf-8-sig" when there is a BOM
    newline = "\r\n" if b"\r\n" in raw else "\r" if b"\r" in raw else "\n"
    path.write_bytes(text.replace("\n", newline).encode(encoding))


def audit(scan: Any, opts: dict[str, Any], write: bool) -> dict[str, Any]:
    extra = set(opts.get("extra_factories") or [])
    findings: list[Finding] = []
    diffs: list[str] = []
    changed: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for src in scan.files:
        found = scan_file(src, extra)
        if not found:
            continue
        findings.extend(f for f, *_ in found)
        new_text, n = fix_source(src, found)
        if not n or new_text == src.text:
            continue
        try:
            ast.parse(new_text)
        except SyntaxError as e:
            failed.append({"path": clean(src.rel), "error": f"fix does not parse: {e}"})
            continue
        diffs.append("".join(difflib.unified_diff(src.text.splitlines(keepends=True),
                                                  new_text.splitlines(keepends=True),
                                                  f"a/{clean(src.rel).lstrip('/')}",
                                                  f"b/{clean(src.rel).lstrip('/')}")))
        if write:
            write_back(src.path, new_text)
        changed.append({"path": clean(src.rel), "fixed": n})
    findings.sort(key=lambda f: (f.severity != "high", f.path, f.line))
    n_fixable = sum(f.fixable for f in findings)
    remaining = len(findings) - (sum(c["fixed"] for c in changed) if write else 0)
    return {
        "root": clean(str(scan.root)),
        "files_scanned": len(scan.files),
        "parse_errors": scan.errors,
        "mode": "write" if write else "dry-run",
        "counts": {"findings": len(findings), "high": sum(f.severity == "high" for f in findings),
                   "mutated": sum(f.mutated for f in findings), "fixable": n_fixable,
                   "dataclass_fields": sum(f.kind == "dataclass-field" for f in findings)},
        "findings": [{**f.__dict__, "severity": f.severity} for f in findings],
        "files_changed": changed,
        "fix_failures": failed,
        "remaining": remaining,
        "ok": remaining == 0,
        "diff": "".join(diffs),
    }


def render_md(rep: dict[str, Any]) -> str:
    c = rep["counts"]
    out = ["## Mutable defaults", "",
           f"**{c['findings']} finding(s)** ({c['high']} high, {c['mutated']} mutated in the body, {c['fixable']} "
           f"auto-fixable) -- mode: {rep['mode']}", ""]
    if rep["findings"]:
        out += ["| Location | Kind | Owner | Name | Default | Severity | Mutated/escapes | Fix |",
                "|---|---|---|---|---|---|---|---|"]
        out += [f"| `{md_cell(f['path'])}:{f['line']}` | {f['kind']} | `{md_cell(f['owner'])}` | "
                f"`{md_cell(f['name'])}` "
                f"| `{md_cell(f['default'])}` | {f['severity']} | "
                f"{'mutated' if f['mutated'] else ''}{' escapes' if f['escapes'] else ''} | "
                f"{'yes' if f['fixable'] else md_cell(f['note'] or 'no')} |" for f in rep["findings"]]
    if rep["diff"]:
        out += ["", "### Fix preview", "", "```diff", rep["diff"].rstrip("\n"), "```"]
    return "\n".join(out) + "\n"


def cmd_mutable_defaults(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), "mutable-defaults", DEFAULTS)
    if not isinstance(opts.get("extra_factories"), list):
        raise ValueError("extra_factories must be a list of names")
    rep = audit(scan_from_args(args, opts), opts, args.write)
    if args.format == "md":
        rendered = render_md(rep)
    elif args.format == "diff":
        rendered = rep["diff"]
    else:
        rendered = to_json(rep)
    emit(args, rendered, {"findings": rep["counts"]["findings"], "mode": rep["mode"], "ok": rep["ok"]})
    return 0 if rep["ok"] else 1


def register(sub: Any) -> None:
    p = sub.add_parser("mutable-defaults", help="mutable default args / dataclass fields, with a None-sentinel fix",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--write", action="store_true", help="apply the fix to the files in place (default: dry run)")
    p.set_defaults(func=cmd_mutable_defaults)
