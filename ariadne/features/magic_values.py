"""Repeated literal numbers and strings ("magic values"), grouped across files, with constant-name ideas.

Usage::

    ariadne magic-values --repo workspace/targets/simple-salesforce              # JSON on stdout
    ariadne magic-values --repo REPO --min-repeats 4 --format md --out /tmp/m.md  # markdown report
    ariadne magic-values --repo REPO --format csv --out /tmp/magic.csv           # one row per location
    ariadne magic-values pkg/ --numbers-only --fail-over 10                      # exit 1 above 10 groups

Every ``int``/``float``/``complex`` and ``str``/``bytes`` literal is collected (``-5`` counts as one literal)
and grouped by type and value across all scanned files. A group is reported when it occurs at least
``--min-repeats`` times (default 3). Not counted:

* the ignored values: ``0``, ``1``, ``-1``, ``""`` by default (config ``ignore_numbers``/``ignore_strings``);
* booleans and ``None``; docstrings; the literal parts of f-strings and their format specs;
* strings shorter than ``min_string_length`` (default 2) and ``__dunder__`` strings (``"__main__"``);
* type annotations (incl. string annotations and ``Literal[...]``), ``__all__``/``__slots__`` and
  the value of a module/class-level ``UPPER_CASE = literal`` (that already *is* the named constant);
* test files unless ``--include-tests`` (tests repeat fixture values on purpose).

For each group the command suggests a constant name: from the string's content (``"Content-Type"`` ->
``CONTENT_TYPE``), else from the most common *context* -- a keyword argument (``timeout=30`` ->
``TIMEOUT``), an assignment or comparison target (``status == 404`` -> ``STATUS``), a dict key
(``{"retries": 5}`` -> ``RETRIES``) -- else from well-known numbers (``3600`` -> ``SECONDS_PER_HOUR``)
or the value (``NUM_42``). Suggestions are unique within a report. An existing module-level constant
with the same value is reported as ``defined_as`` so the literal can simply reuse it.

Exit codes: 0 ok, 1 more groups than ``--fail-over`` (when given), 2 bad input. Read-only; ``--out`` is
the only write. Config (``features.magic-values``): ``min_repeats``, ``ignore_numbers``, ``ignore_strings``,
``min_string_length``, ``max_items``, ``include``/``exclude``/``exclude_dirs``.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import keyword
import re
import zlib
from collections import Counter, defaultdict
from typing import Any

from ariadne.features._docstring_audit_files import (Source, add_scan_args, clean, docstring_node, emit, md_cell,
                                                     scan_from_args, to_json)

FEATURE = {
    "name": "magic-values",
    "summary": "repeated literal numbers/strings grouped across files with locations and suggested "
               "UPPER_SNAKE constant names (JSON, markdown or CSV)",
    "commands": ["magic-values"],
}

DEFAULTS: dict[str, Any] = {"min_repeats": 3, "ignore_numbers": [0, 1, -1], "ignore_strings": [""],
                            "min_string_length": 2, "max_items": 200, "include": [], "exclude": [],
                            "exclude_dirs": []}
FORMATS = ("json", "md", "csv")
WELL_KNOWN = {60: "SECONDS_PER_MINUTE", 3600: "SECONDS_PER_HOUR", 86400: "SECONDS_PER_DAY", 1024: "KIB",
              1048576: "MIB", 1000: "THOUSAND", 200: "HTTP_OK", 201: "HTTP_CREATED", 204: "HTTP_NO_CONTENT",
              301: "HTTP_MOVED_PERMANENTLY", 302: "HTTP_FOUND", 304: "HTTP_NOT_MODIFIED", 400: "HTTP_BAD_REQUEST",
              401: "HTTP_UNAUTHORIZED", 403: "HTTP_FORBIDDEN", 404: "HTTP_NOT_FOUND", 409: "HTTP_CONFLICT",
              429: "HTTP_TOO_MANY_REQUESTS", 500: "HTTP_INTERNAL_SERVER_ERROR", 502: "HTTP_BAD_GATEWAY",
              503: "HTTP_SERVICE_UNAVAILABLE", 3.14159: "PI", 0.5: "HALF", 100: "PERCENT", 255: "BYTE_MAX",
              65535: "UINT16_MAX", 8080: "DEFAULT_PORT", 443: "HTTPS_PORT", 80: "HTTP_PORT"}
_UPPER_NAME = re.compile(r"^_*[A-Z][A-Z0-9_]*$")
_GENERIC_CONTEXT = {"x", "y", "i", "j", "k", "n", "v", "s", "value", "val", "result", "res", "data", "item",
                    "tmp", "temp", "obj", "arg", "args", "kwargs", "key", "self", "cls", "_"}


def upper_snake(text: str, limit: int = 40) -> str:
    """``"Content-Type"`` -> ``CONTENT_TYPE``; camelCase split; '' when nothing usable remains."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    words = re.findall(r"[A-Za-z0-9]+", text)
    name = "_".join(w.upper() for w in words)
    if len(name) > limit:
        name = name[:limit].rsplit("_", 1)[0] or name[:limit]
    if name and name[0].isdigit():
        name = "V_" + name
    return name


def _value_name(value: Any) -> str:
    if isinstance(value, (int, float)) and value in WELL_KNOWN and type(value) is not bool:
        return WELL_KNOWN[value]
    text = repr(value).replace("-", "NEG_").replace(".", "_").replace("+", "")
    return "NUM_" + re.sub(r"\W", "_", text).strip("_")


def suggest_name(value: Any, contexts: Counter[str]) -> str:
    useful = [(c, n) for c, n in contexts.most_common() if c.lower() not in _GENERIC_CONTEXT]
    ctx = upper_snake(useful[0][0]) if useful else ""
    if isinstance(value, (str, bytes)):
        text = value.decode("latin-1") if isinstance(value, bytes) else value
        content = upper_snake(text)
        words = len(re.findall(r"[A-Za-z0-9]+", text))
        if content and words <= 4 and len(content) <= 32:
            return content
        if ctx:
            return f"{ctx}_MSG" if words > 4 else f"{ctx}_VALUE"
        return content or f"STR_{zlib.crc32(text.encode('utf-8', 'replace')) % 10000:04d}"
    if ctx:
        return ctx
    return _value_name(value)


class _Collector:
    def __init__(self, src: Source, opts: dict[str, Any]):
        self.src = src
        self.opts = opts
        self.ign_num = set(opts["ignore_numbers"])
        self.ign_str = set(opts["ignore_strings"])
        self.min_len = int(opts["min_string_length"])
        self.parents: dict[int, ast.AST] = {}
        self.skip: set[int] = set()
        self.hits: list[tuple[tuple[str, Any], dict[str, Any]]] = []
        self.constants: dict[tuple[str, Any], str] = {}

    def run(self) -> None:
        tree = self.src.tree
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parents[id(child)] = node
        self._mark_skips(tree)
        for node in ast.walk(tree):
            if id(node) in self.skip:
                continue
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
                    and isinstance(node.operand, ast.Constant) and self._is_number(node.operand.value):
                self.skip.add(id(node.operand))
                self._hit(-node.operand.value, node)
            elif isinstance(node, ast.Constant) and id(node) not in self.skip:
                self._hit(node.value, node)

    @staticmethod
    def _is_number(v: Any) -> bool:
        return isinstance(v, (int, float, complex)) and not isinstance(v, bool)

    def _skip_tree(self, node: ast.AST | None) -> None:
        if node is not None:
            self.skip.update(id(n) for n in ast.walk(node))

    def _mark_skips(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                d = docstring_node(node)
                if d is not None:
                    self.skip.add(id(d))
            if isinstance(node, ast.JoinedStr):
                self._skip_tree(node)      # f-string literal parts and format specs
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._skip_tree(node.returns)
                a = node.args
                for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, *[v for v in (a.vararg, a.kwarg) if v]]:
                    self._skip_tree(arg.annotation)
            elif isinstance(node, ast.AnnAssign):
                self._skip_tree(node.annotation)
            elif isinstance(node, ast.Subscript) and ast.unparse(node.value).split(".")[-1] in ("Literal",
                                                                                               "Annotated"):
                self._skip_tree(node)
            elif isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in ("TypeVar", "cast",
                                                                                         "NewType"):
                self._skip_tree(node.args[0] if node.args else None)
        for scope in [tree, *[n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]]:
            for stmt in scope.body:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    names = [t.id for t in targets if isinstance(t, ast.Name)]
                    if any(n in ("__all__", "__slots__", "__version__", "__author__") for n in names):
                        self._skip_tree(stmt.value)
                    elif names and all(_UPPER_NAME.match(n) for n in names) and self._literal(stmt.value):
                        self._skip_tree(stmt.value)
                        key = self._key(self._literal_value(stmt.value))
                        if key is not None and scope is tree:
                            self.constants.setdefault(key, names[0])

    def _literal(self, node: ast.AST | None) -> bool:
        return isinstance(node, ast.Constant) or (isinstance(node, ast.UnaryOp) and isinstance(node.operand,
                                                                                               ast.Constant))

    @staticmethod
    def _literal_value(node: ast.AST) -> Any:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -node.operand.value  # type: ignore[attr-defined, operator]
        return getattr(node, "value", None)

    def _key(self, value: Any) -> tuple[str, Any] | None:
        if isinstance(value, bool) or value is None or value is Ellipsis:
            return None
        if self._is_number(value):
            return ("number", value)
        if isinstance(value, str):
            return ("string", value)
        if isinstance(value, bytes):
            return ("bytes", value)
        return None

    def _ignored(self, key: tuple[str, Any]) -> bool:
        kind, value = key
        if kind == "number":
            return value in self.ign_num
        text = value.decode("latin-1") if isinstance(value, bytes) else value
        return text in self.ign_str or len(text) < self.min_len or bool(re.fullmatch(r"__\w+__", text))

    def _context(self, node: ast.AST) -> str:
        """A name describing where the literal is used (kwarg, target, compared name, dict key)."""
        parent = self.parents.get(id(node))
        if isinstance(parent, ast.keyword) and parent.arg:
            return parent.arg
        if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    return t.id
                if isinstance(t, ast.Attribute):
                    return t.attr
                if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value,
                                                                                                    str):
                    return t.slice.value
        if isinstance(parent, ast.Compare):
            for side in [parent.left, *parent.comparators]:
                if side is not node:
                    if isinstance(side, ast.Name):
                        return side.id
                    if isinstance(side, ast.Attribute):
                        return side.attr
        if isinstance(parent, ast.Dict):
            for k, v in zip(parent.keys, parent.values):
                if v is node and isinstance(k, ast.Constant) and isinstance(k.value, str):
                    return k.value
        if isinstance(parent, ast.arguments):   # a default value: name of the parameter
            a = parent
            positional = [*a.posonlyargs, *a.args]
            for arg, d in zip(positional[len(positional) - len(a.defaults):], a.defaults):
                if d is node:
                    return arg.arg
            for arg, d in zip(a.kwonlyargs, a.kw_defaults):
                if d is node:
                    return arg.arg
        return ""

    def _role(self, node: ast.AST) -> str:
        parent = self.parents.get(id(node))
        if isinstance(parent, ast.Dict) and any(k is node for k in parent.keys):
            return "dict-key"
        if isinstance(parent, ast.Subscript) and parent.slice is node:
            return "subscript"
        if isinstance(parent, ast.Compare):
            return "comparison"
        if isinstance(parent, (ast.keyword, ast.Call)):
            return "argument"
        if isinstance(parent, ast.arguments):
            return "default"
        if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            return "assignment"
        if isinstance(parent, ast.Return):
            return "return"
        return "expression"

    def _hit(self, value: Any, node: ast.AST) -> None:
        key = self._key(value)
        if key is None or self._ignored(key):
            return
        lines = self.src.lines
        line = lines[node.lineno - 1] if node.lineno <= len(lines) else ""  # type: ignore[attr-defined]
        self.hits.append((key, {"path": clean(self.src.rel), "line": node.lineno,  # type: ignore[attr-defined]
                                "col": node.col_offset + 1, "role": self._role(node),  # type: ignore[attr-defined]
                                "context": self._context(node), "source": clean(line.strip())[:160]}))


def _display(key: tuple[str, Any]) -> Any:
    kind, value = key
    if kind == "bytes" or isinstance(value, complex):
        return repr(value)
    return value


def audit(scan: Any, opts: dict[str, Any], kinds: set[str] | None = None) -> dict[str, Any]:
    """Group the repeated literals of ``scan``; ``kinds`` keeps only those group types (before ``max_items``)."""
    groups: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    defined: dict[tuple[str, Any], list[str]] = defaultdict(list)
    total = 0
    for src in scan.files:
        col = _Collector(src, opts)
        col.run()
        total += len(col.hits)
        for key, loc in col.hits:
            groups[(key[0], key[1], type(key[1]).__name__)].append(loc)
        for key, name in col.constants.items():
            defined[(key[0], key[1], type(key[1]).__name__)].append(f"{clean(src.rel)}:{name}")
    min_rep = int(opts["min_repeats"])
    picked = [(k, locs) for k, locs in groups.items() if len(locs) >= min_rep and (kinds is None or k[0] in kinds)]
    picked.sort(key=lambda kv: (-len(kv[1]), -len({loc["path"] for loc in kv[1]}), kv[0][0], str(kv[0][1])))
    used: Counter[str] = Counter()
    out = []
    for (kind, value, _), locs in picked:
        locs.sort(key=lambda loc: (loc["path"], loc["line"], loc["col"]))
        name = suggest_name(value, Counter(loc["context"] for loc in locs if loc["context"]))
        if keyword.iskeyword(name.lower()) or not name:
            name = f"{name or 'VALUE'}_CONST"
        used[name] += 1
        if used[name] > 1:
            name = f"{name}_{used[name]}"
        out.append({"type": kind, "value": _display((kind, value)), "count": len(locs),
                    "files": len({loc["path"] for loc in locs}), "suggested_name": name,
                    "defined_as": defined.get((kind, value, type(value).__name__), []),
                    "roles": dict(Counter(loc["role"] for loc in locs).most_common()),
                    "locations": locs})
    limit = int(opts["max_items"])
    return {
        "root": clean(str(scan.root)),
        "files_scanned": len(scan.files),
        "parse_errors": scan.errors,
        "min_repeats": min_rep,
        "counts": {"literals": total, "distinct": len(groups), "groups": len(out),
                   "numbers": sum(g["type"] == "number" for g in out),
                   "strings": sum(g["type"] in ("string", "bytes") for g in out),
                   "occurrences": sum(g["count"] for g in out)},
        "groups": out[:limit],
        "truncated": len(out) > limit,
    }


def render_md(rep: dict[str, Any]) -> str:
    c = rep["counts"]
    out = ["## Magic values", "",
           f"**{c['groups']} repeated literal(s)** ({c['numbers']} numbers, {c['strings']} strings; "
           f"{c['occurrences']} occurrences, min repeats {rep['min_repeats']}) in {rep['files_scanned']} file(s)", "",
           "| Value | Type | Count | Files | Suggested name | Locations |", "|---|---|--:|--:|---|---|"]
    for g in rep["groups"]:
        locs = ", ".join(f"`{md_cell(loc['path'])}:{loc['line']}`" for loc in g["locations"][:6])
        more = f" (+{g['count'] - 6} more)" if g["count"] > 6 else ""
        name = f"`{g['suggested_name']}`" + (f" (exists: {md_cell(', '.join(g['defined_as']))})" if g["defined_as"]
                                             else "")
        out.append(f"| `{md_cell(repr(g['value']) if g['type'] == 'string' else g['value'])}` | {g['type']} | "
                   f"{g['count']} | {g['files']} | {name} | {locs}{more} |")
    return "\n".join(out) + "\n"


def render_csv(rep: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["value", "type", "count", "suggested_name", "path", "line", "col", "role", "context"])
    for g in rep["groups"]:
        for loc in g["locations"]:
            w.writerow([g["value"], g["type"], g["count"], g["suggested_name"], loc["path"], loc["line"], loc["col"],
                        loc["role"], loc["context"]])
    return buf.getvalue()


def cmd_magic_values(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    opts = feature_config(_config(args), "magic-values", DEFAULTS)
    if args.min_repeats is not None:
        opts["min_repeats"] = args.min_repeats
    if args.min_string_length is not None:
        opts["min_string_length"] = args.min_string_length
    if not isinstance(opts["min_repeats"], int) or opts["min_repeats"] < 2:
        raise ValueError("--min-repeats must be an integer >= 2")
    if not isinstance(opts["min_string_length"], int) or opts["min_string_length"] < 0:
        raise ValueError("min_string_length must be a non-negative integer")
    if not isinstance(opts["ignore_numbers"], list) or not isinstance(opts["ignore_strings"], list):
        raise ValueError("ignore_numbers and ignore_strings must be lists")
    if args.ignore_value:
        for raw in args.ignore_value:
            try:
                num = float(raw) if any(ch in raw for ch in ".eE") else int(raw)
                opts["ignore_numbers"] = [*opts["ignore_numbers"], num]
            except ValueError:
                opts["ignore_strings"] = [*opts["ignore_strings"], raw]
    if args.max_items is not None:
        opts["max_items"] = args.max_items
    if args.numbers_only and args.strings_only:
        raise ValueError("--numbers-only and --strings-only are exclusive")
    kinds = {"number"} if args.numbers_only else {"string", "bytes"} if args.strings_only else None
    rep = audit(scan_from_args(args, opts, default_tests=False), opts, kinds)
    ok = args.fail_over is None or rep["counts"]["groups"] <= args.fail_over
    rep["ok"] = ok
    rendered = render_md(rep) if args.format == "md" else render_csv(rep) if args.format == "csv" else to_json(rep)
    emit(args, rendered, {"groups": rep["counts"]["groups"], "ok": ok})
    return 0 if ok else 1


def register(sub: Any) -> None:
    p = sub.add_parser("magic-values", help="repeated literal numbers/strings with suggested constant names",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--min-repeats", type=int, default=None, help="report literals seen at least N times (default 3)")
    p.add_argument("--min-string-length", type=int, default=None, help="ignore shorter strings (default 2)")
    p.add_argument("--ignore-value", action="append", metavar="VALUE",
                   help="extra value to ignore (number or string; repeatable)")
    p.add_argument("--numbers-only", action="store_true", help="only report numbers")
    p.add_argument("--strings-only", action="store_true", help="only report strings/bytes")
    p.add_argument("--fail-over", type=int, default=None, help="exit 1 when more than N groups are reported")
    p.add_argument("--max-items", type=int, default=None, help="cap the listed groups (default 200)")
    p.set_defaults(func=cmd_magic_values)
