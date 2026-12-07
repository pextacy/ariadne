"""Environment-variable inventory (``ariadne env-usage``): which variables the code reads, with what
defaults, whether they look secret, and where (if anywhere) they are documented.

Usage::

    python -m ariadne env-usage --repo path/to/repo                       # JSON inventory on stdout
    python -m ariadne env-usage --repo R --format md
    python -m ariadne env-usage --repo R --format dotenv-example          # .env.example template on stdout
    python -m ariadne env-usage --repo R --fail-on-undocumented           # exit 1 if a var is undocumented

Reads found in ``.py`` files (names resolved through imports, so ``from os import environ, getenv``
and ``import os as _os`` work): ``os.environ["X"]``, ``os.environ.get("X", d)``, ``os.getenv("X", d)``,
``os.environ.setdefault("X", d)``, ``os.environ.pop("X", d)``, ``"X" in os.environ`` and
``os.getenvb``; writes (``os.environ["X"] = v``, ``del os.environ["X"]``) are listed as such.
A key given by a module-level string constant (``KEY = "API_TOKEN"; os.getenv(KEY)``) is
resolved; other computed keys are reported under ``dynamic``.

Per variable: kinds of access, ``required`` (read by ``[...]`` without a default anywhere),
literal defaults, ``secret`` (name heuristics: TOKEN, SECRET, PASSWORD, *_KEY, CREDENTIAL, DSN...),
locations, and the documentation files mentioning it. Documentation = README*, CONTRIBUTING*,
CHANGES*, ``*.md``/``*.rst``/``*.txt`` under ``docs/``, and env templates (``.env.example``,
``.env.sample``, ``.env.template``, ``.env.dist``, ``example.env``). Real ``.env`` files are never
opened. ``undocumented`` = read but never mentioned; ``unused_documented`` = declared in an env
template, an ``export X=`` line or ``${X}`` in the docs but never read by the code.

Defaults of secret-looking variables are masked; every echoed value goes through
``guard.policy.redact``. ``dotenv-example`` prints a template to stdout (or ``--out`` to a file whose
name is not a real ``.env``): it never writes a ``.env`` file. Exit 0, or 1 with
``--fail-on-undocumented`` when undocumented variables exist; 2 on bad input.
Config (``features.env-usage``): doc_globs, secret_words, include, exclude, exclude_dirs.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "env-usage",
    "summary": "inventory of environment variables read by the code (getenv/environ), defaults, secret-looking "
               "names, documented/undocumented/unused-documented; json/md/.env.example template",
    "commands": ["env-usage"],
}

DEFAULTS: dict[str, Any] = {
    "doc_globs": ["README*", "CONTRIBUTING*", "CHANGES*", "CHANGELOG*", "docs/**", "doc/**", "*.md", "*.rst"],
    "secret_words": [],          # extra name fragments that mark a variable secret
    "include": [], "exclude": [], "exclude_dirs": [],
}
FORMATS = ("json", "md", "dotenv-example")
ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template", ".env.dist", "example.env", "env.example",
                 ".env.defaults", "sample.env"}
_DOC_SUFFIXES = {".md", ".rst", ".txt", ".adoc", ""}
_SECRET_RE = re.compile(r"(SECRET|TOKEN|PASSW(OR)?D|PASSWD|PWD|CREDENTIALS?|PRIVATE|(^|_)KEY$|API_?KEY|ACCESS_?KEY|"
                        r"(^|_)AUTH($|_)|DSN$|SESSION|COOKIE|SALT|SIGNING|WEBHOOK|CONN(ECTION)?_?STR)")
_NAME_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
_TEMPLATE_DECL = re.compile(r"^\s*(?:export\s+)?#?\s*([A-Z][A-Z0-9_]*)\s*=", re.M)
_DOC_DECLS = (re.compile(r"(?<![\w-])export\s+([A-Z][A-Z0-9_]*)="),
              re.compile(r"\$\{([A-Z][A-Z0-9_]+)(?:[:}-])"), re.compile(r"(?<![\w$])\$([A-Z][A-Z0-9_]{2,})\b"),
              re.compile(r"(?:getenv|environ)[\[(.\w]*\(?['\"]([A-Z][A-Z0-9_]*)['\"]"))
_SHELL_VARS = {"PATH", "HOME", "USER", "PWD", "SHELL", "TERM", "LANG", "PYTHONPATH", "VIRTUAL_ENV", "TMPDIR",
               "HOSTNAME", "EDITOR", "OLDPWD", "UID"}
_ENV_FUNCS = {"os.getenv": "getenv", "os.getenvb": "getenv", "os.environ.get": "get",
              "os.environ.setdefault": "setdefault", "os.environ.pop": "pop", "os.environb.get": "get"}


def declared_names(text: str, *, template: bool) -> set[str]:
    """Variables a doc declares: every ``KEY=`` line of an env template; ``export KEY=``, ``${KEY}``,
    ``$KEY`` and ``getenv("KEY")`` in prose docs (common shell variables excluded)."""
    names: set[str] = set()
    if template:
        names.update(m.group(1) for m in _TEMPLATE_DECL.finditer(text))
    for pat in _DOC_DECLS:
        names.update(m.group(1) for m in pat.finditer(text))
    return {n for n in names if n not in _SHELL_VARS}


def is_secret_name(name: str, extra: list[str] | tuple[str, ...] = ()) -> bool:
    upper = name.upper()
    return bool(_SECRET_RE.search(upper)) or any(w.upper() in upper for w in extra if w)


def _is_env_template(name: str) -> bool:
    return name.lower() in ENV_TEMPLATES


def is_real_dotenv(name: str) -> bool:
    """``.env``, ``.env.local``, ``prod.env``...: files that may hold real values (never read or written)."""
    low = name.lower()
    return not _is_env_template(low) and (low == ".env" or low.startswith(".env.") or low.endswith(".env"))


class _EnvVisitor(ast.NodeVisitor):
    def __init__(self, source: str, rel: str, aliases: dict[str, str], consts: dict[str, str]) -> None:
        self.source, self.rel, self.aliases, self.consts = source, rel, aliases, consts
        self.uses: list[dict[str, Any]] = []
        self.dynamic: list[dict[str, Any]] = []

    def _is_environ(self, node: ast.AST) -> bool:
        from ariadne.features._unsafe_calls_common import dotted

        return dotted(node, self.aliases) in ("os.environ", "os.environb")

    def _key(self, node: ast.AST | None) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            v = node.value
            return v.decode("utf-8", "replace") if isinstance(v, bytes) else v
        if isinstance(node, ast.Name) and node.id in self.consts:
            return self.consts[node.id]
        return None

    def record(self, node: ast.AST, key_node: ast.AST | None, kind: str, default: ast.AST | None = None) -> None:
        from ariadne.features._unsafe_calls_common import clean, src

        key = self._key(key_node)
        where = {"path": self.rel, "line": getattr(node, "lineno", 0), "kind": kind}
        if key is None:
            self.dynamic.append({**where, "expr": clean(src(self.source, key_node) if key_node is not None else "?")})
            return
        entry: dict[str, Any] = {**where, "name": key, "default": None,
                                 "default_literal": False}
        if default is not None:
            if isinstance(default, ast.Constant):
                entry["default"], entry["default_literal"] = default.value, True
            else:
                entry["default"] = src(self.source, default, 80)
        self.uses.append(entry)

    def visit_Call(self, node: ast.Call) -> None:
        from ariadne.features._unsafe_calls_common import dotted

        name = dotted(node.func, self.aliases)
        kind = _ENV_FUNCS.get(name or "")
        if kind is None and isinstance(node.func, ast.Attribute) and self._is_environ(node.func.value):
            kind = {"get": "get", "setdefault": "setdefault", "pop": "pop"}.get(node.func.attr)
        if kind:
            default = node.args[1] if len(node.args) > 1 else next(
                (k.value for k in node.keywords if k.arg in ("default", "value")), None)
            self.record(node, node.args[0] if node.args else next(
                (k.value for k in node.keywords if k.arg in ("key", "name")), None), kind, default)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self._is_environ(node.value):
            ctx = node.ctx
            kind = "write" if isinstance(ctx, ast.Store) else "delete" if isinstance(ctx, ast.Del) else "subscript"
            self.record(node, node.slice, kind)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)) and self._is_environ(node.comparators[0]):
            self.record(node, node.left, "membership")
        self.generic_visit(node)


def module_constants(tree: ast.Module) -> dict[str, str]:
    """Module-level ``NAME = "literal"`` assignments (used to resolve ``os.getenv(NAME)``)."""
    out: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = stmt.value.value
    return out


def scan_source(source: str, rel: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from ariadne.features._unsafe_calls_common import collect_aliases

    tree = ast.parse(source, filename=rel)
    v = _EnvVisitor(source, rel, collect_aliases(tree), module_constants(tree))
    v.visit(tree)
    return v.uses, v.dynamic


def _is_doc(rel: str, globs: list[str]) -> bool:
    from ariadne.features._unsafe_calls_common import _matches

    name = rel.rsplit("/", 1)[-1]
    if _is_env_template(name):
        return True
    if is_real_dotenv(name):
        return False
    suffix = Path(name).suffix.lower()
    return suffix in _DOC_SUFFIXES and _matches(rel, globs)


def scan_docs(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    """``mentions``: name -> doc files mentioning it; ``declared``: name -> files that declare it."""
    from ariadne.features._unsafe_calls_common import iter_files, skip_dirs

    mentions: dict[str, set[str]] = defaultdict(set)
    declared: dict[str, set[str]] = defaultdict(set)
    files: list[str] = []
    for path, rel in iter_files(base, roots, suffixes=None, include=None, exclude=opts["exclude"],
                                skip_dirs=skip_dirs(opts)):
        if not _is_doc(rel, opts["doc_globs"]):
            continue
        try:
            if path.stat().st_size > 2_000_000:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        files.append(rel)
        for m in _NAME_RE.finditer(text):
            mentions[m.group(0)].add(rel)
        for name in declared_names(text, template=_is_env_template(path.name)):
            declared[name].add(rel)
            mentions[name].add(rel)
    return {"files": files, "mentions": mentions, "declared": declared}


def build_inventory(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._unsafe_calls_common import clean, iter_files, read_source, skip_dirs

    uses: list[dict[str, Any]] = []
    dynamic: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    n_files = 0
    for path, rel in iter_files(base, roots, include=opts["include"], exclude=opts["exclude"],
                                skip_dirs=skip_dirs(opts)):
        n_files += 1
        try:
            u, d = scan_source(read_source(path), rel)
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        uses += u
        dynamic += d
    docs = scan_docs(base, [base], opts)
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for u in uses:
        by_name[u["name"]].append(u)
    variables = []
    for name in sorted(by_name):
        items = by_name[name]
        secret = is_secret_name(name, opts["secret_words"])
        reads = [u for u in items if u["kind"] not in ("write", "delete")]
        defaults = []
        for u in items:
            if u["default"] is None or u["kind"] in ("write", "delete", "membership"):
                continue
            shown = "***" if secret else clean(repr(u["default"]) if u["default_literal"] else u["default"])
            if shown not in defaults:
                defaults.append(shown)
        documented_in = sorted(docs["mentions"].get(name, set()))
        variables.append({
            "name": name, "secret": secret, "read": bool(reads),
            "required": any(u["kind"] == "subscript" for u in reads),
            "kinds": sorted({u["kind"] for u in items}), "defaults": defaults,
            "secret_literal_default": secret and any(u["default_literal"] and u["default"] not in (None, "")
                                                     for u in items if u["kind"] in ("get", "getenv", "setdefault", "pop")),
            "documented": bool(documented_in), "documented_in": documented_in,
            "locations": [f"{clean(u['path'])}:{u['line']}" for u in items],
        })
    read_names = {v["name"] for v in variables}
    unused = sorted(n for n in docs["declared"] if n not in read_names)
    undocumented = [v["name"] for v in variables if v["read"] and not v["documented"]]
    return {
        "root": str(base), "files_scanned": n_files, "doc_files": sorted(docs["files"]), "parse_errors": errors,
        "counts": {"variables": len(variables), "required": sum(v["required"] for v in variables),
                   "secret": sum(v["secret"] for v in variables), "undocumented": len(undocumented),
                   "unused_documented": len(unused), "dynamic": len(dynamic),
                   "secret_literal_defaults": sum(v["secret_literal_default"] for v in variables)},
        "variables": variables, "undocumented": undocumented,
        "unused_documented": [{"name": n, "declared_in": sorted(docs["declared"][n])} for n in unused],
        "dynamic": dynamic,
    }


def render_md(inv: dict[str, Any]) -> str:
    from ariadne.features._unsafe_calls_common import md_cell

    c = inv["counts"]
    out = ["# Environment variables", "",
           f"- Variables read: {c['variables']} ({c['required']} required, {c['secret']} secret-looking)",
           f"- Undocumented: {c['undocumented']}; documented but unused: {c['unused_documented']}; "
           f"computed keys: {c['dynamic']}", f"- Doc files searched: {len(inv['doc_files'])}", ""]
    if inv["variables"]:
        out += ["| Variable | Required | Secret | Default(s) | Documented in | Used at |", "|---|---|---|---|---|---|"]
        for v in inv["variables"]:
            out.append(f"| `{v['name']}` | {'yes' if v['required'] else ''} | {'yes' if v['secret'] else ''} | "
                       f"{md_cell(', '.join(v['defaults']))} | {md_cell(', '.join(v['documented_in'][:3])) or '**no**'} | "
                       f"{md_cell(', '.join(v['locations'][:4]))}{' ...' if len(v['locations']) > 4 else ''} |")
        out.append("")
    if inv["unused_documented"]:
        out += ["## Documented but never read", ""]
        out += [f"- `{u['name']}` ({md_cell(', '.join(u['declared_in']))})" for u in inv["unused_documented"]]
        out.append("")
    if inv["dynamic"]:
        out += ["## Computed keys", ""]
        out += [f"- `{md_cell(d['path'])}:{d['line']}` {d['kind']} `{md_cell(d['expr'])}`" for d in inv["dynamic"]]
        out.append("")
    return "\n".join(out) + "\n"


def render_dotenv_example(inv: dict[str, Any]) -> str:
    """A ``.env.example`` template: every read variable, empty values for secrets and required ones."""
    out = ["# Environment variables read by this project (generated by `ariadne env-usage`).",
           "# Copy to .env and fill in; never commit real secrets.", ""]
    for v in inv["variables"]:
        if not v["read"]:
            continue
        notes = ["required" if v["required"] else "optional"]
        if v["secret"]:
            notes.append("secret")
        if not v["documented"]:
            notes.append("undocumented")
        out.append(f"# {', '.join(notes)}; used at {', '.join(v['locations'][:3])}"
                   f"{' ...' if len(v['locations']) > 3 else ''}")
        value = ""
        if not v["secret"] and len(v["defaults"]) == 1:
            d = v["defaults"][0]
            if len(d) >= 2 and d[0] == d[-1] and d[0] in "'\"":
                d = d[1:-1]
            value = d if re.fullmatch(r"[\w./:@,+-]*", d) else json.dumps(d)
        out.append(f"{v['name']}={value}")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def cmd_env_usage(args: argparse.Namespace) -> int:
    from ariadne.features._unsafe_calls_common import config_list, emit_output, resolve_roots, scan_options

    opts = scan_options(args, "env-usage", DEFAULTS)
    opts["doc_globs"] = config_list(opts, "doc_globs")
    opts["secret_words"] = config_list(opts, "secret_words")
    if args.out is not None and is_real_dotenv(args.out.name):
        raise ValueError(f"refusing to write {args.out.name}: env-usage never writes a real .env file "
                         "(use e.g. --out .env.example)")
    base, roots = resolve_roots(args)
    inv = build_inventory(base, roots, opts)
    if args.format == "md":
        rendered = render_md(inv)
    elif args.format == "dotenv-example":
        rendered = render_dotenv_example(inv)
    else:
        rendered = json.dumps(inv, indent=2, default=str) + "\n"
    emit_output(args, rendered, {"variables": inv["counts"]["variables"], "undocumented": inv["counts"]["undocumented"]})
    return 1 if args.fail_on_undocumented and inv["undocumented"] else 0


def register(sub: Any) -> None:
    from ariadne.features._unsafe_calls_common import add_scan_args

    p = sub.add_parser("env-usage", help="inventory of environment variables read by the code: defaults, secrets, "
                                         "documented/undocumented; json, md or a .env.example template",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scan_args(p, FORMATS)
    p.add_argument("--fail-on-undocumented", action="store_true", help="exit 1 when a read variable is undocumented")
    p.set_defaults(func=cmd_env_usage)
