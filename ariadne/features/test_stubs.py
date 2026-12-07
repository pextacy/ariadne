"""Characterization-test stubs for the functions a migration touches.

Usage::

    ariadne test-stubs --run runs/offline-migrate-final                     # JSON (stubs inline)
    ariadne test-stubs --run RUN --format text                              # the Python sources
    ariadne test-stubs --run RUN --out /tmp/stubs                           # one test file per module
    ariadne test-stubs --run RUN --out tests/characterization --force       # overwrite existing stubs
    ariadne test-stubs --repo path/to/clone --spec specs/requests-to-httpx.json --min-risk medium

Before a migration rewrites a function, a *characterization test* pins what that function does
today, so the test gate notices when the rewrite changes behaviour. This command finds every
function that contains a site (the run's ``sites.json``, or an AST scan of the spec's
``source_api`` with ``--repo``/``--spec``) and writes a pytest stub per function:

* the import of the function (or its class) from its module (``src/`` layouts and packages handled);
* one ``test_<function>_characterization`` per function, with ``# Arrange`` / ``# Act`` / ``# Assert``
  TODO blocks, every parameter as a local (its default when it has one, else ``...``) and the exact
  call (``obj.method(...)`` for methods, ``Class.method(...)`` for class/static methods,
  ``obj.prop`` for properties, ``asyncio.run(...)`` for coroutines);
* a ``mock.patch`` decorator per ``source_api`` name the function looks up (patched where it is
  used, e.g. ``pkg.api.requests``), with the mock passed in as an argument;
* the sites it covers as comments, and ``@pytest.mark.skip`` until the TODOs are filled in
  (``features.test-stubs.skip_marker``).

Sites at module level, in non-Python files or inside test files are listed as ``skipped`` with a
reason. A site in a nested function is attributed to the outermost callable function around it.

Output: JSON by default (functions, mocks and each generated file's source); ``--format text``
prints the sources. ``--out DIR`` writes ``test_<module>_characterization.py`` files and refuses to
overwrite existing files unless ``--force``; it never writes into the run directory. Snippets in
comments are redacted. Exit codes: 0 ok; 2 bad input.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._test_inventory_common import import_bindings as _bindings

FEATURE = {
    "name": "test-stubs",
    "summary": "pytest characterization-test stubs for the functions containing a run's sites (or a spec's "
               "source_api users): imports, arrange/act/assert TODOs, call signature, suggested mock.patch targets",
    "commands": ["test-stubs"],
}

DEFAULTS: dict[str, Any] = {"skip_marker": True, "snippet_chars": 100, "max_sites_listed": 5,
                            "file_prefix": "test_", "file_suffix": "_characterization"}
FORMATS: tuple[str, ...] = ("json", "text")
RISKS = ("low", "medium", "high")
FuncNode = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class Callable_:
    """A function or method as found in a module (``chain`` = enclosing classes/functions, outermost first)."""
    qualname: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    chain: list[ast.AST]

    @property
    def cls(self) -> ast.ClassDef | None:
        return self.chain[-1] if self.chain and isinstance(self.chain[-1], ast.ClassDef) else None

    @property
    def nested_in_function(self) -> bool:
        return any(isinstance(c, FuncNode) for c in self.chain)

    @property
    def top_level(self) -> bool:
        """Importable by name: a module-level function or a method of (nested) classes only."""
        return not self.nested_in_function


def index_callables(tree: ast.Module) -> list[Callable_]:
    out: list[Callable_] = []

    def walk(node: ast.AST, chain: list[ast.AST], prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, FuncNode):
                qual = f"{prefix}{child.name}"
                out.append(Callable_(qual, child, chain))
                walk(child, chain + [child], qual + ".")
            elif isinstance(child, ast.ClassDef):
                walk(child, chain + [child], f"{prefix}{child.name}.")
            elif not isinstance(child, ast.Lambda):
                walk(child, chain, prefix)

    walk(tree, [], "")
    return out


def innermost_callable(callables: list[Callable_], line: int) -> Callable_ | None:
    hits = [c for c in callables if c.node.lineno <= line <= (c.node.end_lineno or c.node.lineno)]
    return min(hits, key=lambda c: (c.node.end_lineno or 0) - c.node.lineno) if hits else None


def callable_target(callables: list[Callable_], hit: Callable_) -> Callable_:
    """The outermost importable function around ``hit`` (itself unless it is nested in a function)."""
    if hit.top_level:
        return hit
    outer_fn = next(c for c in hit.chain if isinstance(c, FuncNode))
    return next(c for c in callables if c.node is outer_fn)


def module_name(rel: str) -> str:
    """``src/pkg/api.py`` -> ``pkg.api``; ``pkg/__init__.py`` -> ``pkg``."""
    parts = rel.replace("\\", "/").removesuffix(".py").split("/")
    if parts and parts[0] in ("src", "lib") and len(parts) > 1:
        parts = parts[1:]
    if parts[-1] == "__init__" and len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts)


def _decorator_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    out = set()
    for d in fn.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if isinstance(target, ast.Name):
            out.add(target.id)
        elif isinstance(target, ast.Attribute):
            out.add(target.attr)
    return out


def kind_of(c: Callable_) -> str:
    decs = _decorator_names(c.node)
    if c.cls is None:
        return "function"
    if "staticmethod" in decs:
        return "staticmethod"
    if "classmethod" in decs:
        return "classmethod"
    if "property" in decs or "cached_property" in decs:
        return "property"
    if c.node.name == "__init__":
        return "constructor"
    return "method"


def _default_text(node: ast.AST | None) -> str:
    """Source of a default value (shortened), ``""`` for a required parameter."""
    if node is None:
        return ""
    text = " ".join(ast.unparse(node).split())
    return text if len(text) <= 40 else text[:37] + "..."


def parameters(fn: ast.FunctionDef | ast.AsyncFunctionDef, drop_first: bool) -> list[dict[str, Any]]:
    """Each parameter: name, kind (positional/keyword/var_positional/var_keyword), default source."""
    a = fn.args
    positional = a.posonlyargs + a.args
    defaults: list[ast.AST | None] = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    out: list[dict[str, Any]] = []
    for i, (p, d) in enumerate(zip(positional, defaults)):
        if i == 0 and drop_first:
            continue
        out.append({"name": p.arg, "kind": "positional", "has_default": d is not None,
                    "default": _default_text(d), "annotation": ast.unparse(p.annotation) if p.annotation else None})
    if a.vararg:
        out.append({"name": a.vararg.arg, "kind": "var_positional", "has_default": True, "default": "()",
                    "annotation": None})
    for p, d in zip(a.kwonlyargs, a.kw_defaults):
        out.append({"name": p.arg, "kind": "keyword", "has_default": d is not None, "default": _default_text(d),
                    "annotation": ast.unparse(p.annotation) if p.annotation else None})
    if a.kwarg:
        out.append({"name": a.kwarg.arg, "kind": "var_keyword", "has_default": True, "default": "{}",
                    "annotation": None})
    return out


def required(params: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parameters the call must pass (no default, not ``*args``/``**kwargs``)."""
    return [p for p in params if not p["has_default"]]


def call_args(params: list[dict[str, Any]], prefix: str = "") -> str:
    """Call arguments for the required parameters (keyword-only ones as ``name=value``)."""
    parts = []
    for p in required(params):
        n = prefix + p["name"]
        parts.append(n if p["kind"] == "positional" else f"{p['name']}={n}")
    return ", ".join(parts)


def _optional_note(params: list[dict[str, Any]], what: str) -> list[str]:
    opt = [p for p in params if p["has_default"]]
    if not opt:
        return []
    shown = ", ".join(f"*{p['name']}" if p["kind"] == "var_positional" else
                      f"**{p['name']}" if p["kind"] == "var_keyword" else f"{p['name']}={p['default']}"
                      for p in opt[:8])
    more = f", ... (+{len(opt) - 8})" if len(opt) > 8 else ""
    return [f"# optional {what}: {shown}{more}"]


def _matches_api(full: str, apis: list[str]) -> list[str]:
    return [a for a in apis if full == a or full.startswith(a + ".") or a.startswith(full + ".")]


def suggest_mocks(fn: ast.AST, bindings: dict[str, str], module: str, apis: list[str]) -> list[dict[str, Any]]:
    """``mock.patch`` targets for the ``source_api`` names ``fn`` looks up through module-level imports."""
    from ariadne.features._test_inventory_common import dotted

    found: dict[str, set[str]] = {}
    roots: list[ast.AST] = list(getattr(fn, "body", [fn]))
    if isinstance(fn, FuncNode):  # defaults run at definition time but are part of the contract
        roots += [d for d in fn.args.defaults + fn.args.kw_defaults if d is not None]
    for node in (n for r in roots for n in ast.walk(r)):
        if isinstance(node, ast.Attribute) and isinstance(getattr(node, "ctx", None), ast.Load) or \
                isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            name = dotted(node)
            if not name:
                continue
            head = name.split(".")[0]
            if head not in bindings:
                continue
            full = bindings[head] + name[len(head):]
            hits = [a for a in _matches_api(full, apis) if full == a or full.startswith(a + ".")]
            if not hits and not any(a.startswith(full + ".") for a in apis):
                continue
            found.setdefault(head, set()).update(hits or [full])
    out = []
    for head in sorted(found):
        names = found[head]
        specific = {n for n in names if not any(o != n and o.startswith(n + ".") for o in names)}
        arg = _fresh("mock_" + "".join(ch if ch.isalnum() else "_" for ch in head).strip("_").lower(),
                     {m["arg"] for m in out})  # Requests / requests must not become duplicate parameters
        exc = all(_is_exception(n) for n in specific)
        out.append({"target": f"{module}.{head}", "local_name": head, "binding": bindings[head],
                    "apis": sorted(specific), "arg": arg, "patch": not exc,
                    "note": "exception classes only: patching them breaks except clauses, left unpatched"
                    if exc else ("also used for exception classes: give the mock real exception attributes"
                                 if any(_is_exception(n) for n in specific) else "")})
    return out


def _is_exception(name: str) -> bool:
    last = name.split(".")[-1]
    return last[:1].isupper() and any(w in last for w in ("Error", "Exception", "Timeout", "Redirects", "Warning"))


def _ident(text: str) -> str:
    s = "".join(ch if ch.isalnum() else "_" for ch in text).strip("_").lower()
    while "__" in s:
        s = s.replace("__", "_")
    return s or "x"


def _doc_text(text: str) -> str:
    """One redacted line that cannot end the generated module docstring early."""
    return _snippet(text, 200).replace("\\", "/").replace('"', "'")


def _snippet(text: str, limit: int) -> str:
    from ariadne.guard.policy import redact

    s = " ".join(redact(str(text or "")).split())
    return s if len(s) <= limit else s[: limit - 3] + "..."


@dataclass
class FunctionStub:
    path: str
    module: str
    qualname: str
    kind: str
    is_async: bool
    line: int
    class_name: str | None
    params: list[dict[str, Any]]
    init_params: list[dict[str, Any]]
    mocks: list[dict[str, Any]]
    sites: list[dict[str, Any]] = field(default_factory=list)
    via_nested: list[str] = field(default_factory=list)
    test_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "module": self.module, "function": self.qualname, "kind": self.kind,
                "async": self.is_async, "line": self.line, "class": self.class_name, "test": self.test_name,
                "signature": [p["name"] for p in self.params],
                "mocks": [{k: m[k] for k in ("target", "apis", "arg", "patch", "note")} for m in self.mocks],
                "sites": [{k: s[k] for k in ("id", "line", "risk")} for s in self.sites],
                "via_nested": self.via_nested}


def render_test(stub: FunctionStub, opts: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    if opts["skip_marker"]:
        lines.append('@pytest.mark.skip(reason="TODO: characterization stub, fill in arrange/act/assert")')
    patched = [m for m in stub.mocks if m["patch"]]
    for m in reversed(patched):  # bottom decorator -> first argument
        lines.append(f'@mock.patch("{m["target"]}")')
    args = ", ".join(m["arg"] for m in patched)
    lines.append(f"def {stub.test_name}({args}):")
    body: list[str] = []
    doc = f'"""Pin the current behaviour of {stub.module}.{stub.qualname} before migrating it."""'
    body.append(doc)
    shown = stub.sites[: int(opts["max_sites_listed"])]
    for s in shown:
        body.append(f"# site {_snippet(stub.path, 200)}:{s['line']} [{_snippet(s['risk'], 20)}]: "
                    f"{_snippet(s.get('snippet', ''), int(opts['snippet_chars']))}")
    if len(stub.sites) > len(shown):
        body.append(f"# ... and {len(stub.sites) - len(shown)} more site(s)")
    for n in stub.via_nested:
        body.append(f"# reached through nested function {n}")
    body.append("# Arrange")
    for m in stub.mocks:
        if m["patch"]:
            body.append(f"# TODO: configure {m['arg']} (stands in for {', '.join(m['apis'])})")
        if m["note"]:
            body.append(f"# note on {m['target']}: {m['note']}")
    cls = stub.class_name
    taken = {p["name"] for p in stub.params} | {m["arg"] for m in patched} | {
        "init_" + p["name"] for p in stub.init_params}
    obj = _fresh("obj", taken)
    res = _fresh("result", taken | {obj})
    if stub.kind in ("method", "property"):
        for p in required(stub.init_params):
            body.append(f"init_{p['name']} = ...  # TODO: choose a value")
        body += _optional_note(stub.init_params, f"{cls}() arguments")
        body.append(f"{obj} = {cls}({call_args(stub.init_params, 'init_')})  # TODO: build a realistic instance")
    for p in required(stub.params):
        body.append(f"{p['name']} = ...  # TODO: choose a value")
    body += _optional_note(stub.params, "arguments")
    body.append("# Act")
    callee_name = stub.qualname.split(".")[-1]
    if stub.kind == "property":
        expr = f"{obj}.{callee_name}"
    elif stub.kind == "method":
        expr = f"{obj}.{callee_name}({call_args(stub.params)})"
    elif stub.kind in ("classmethod", "staticmethod"):
        expr = f"{cls}.{callee_name}({call_args(stub.params)})"
    elif stub.kind == "constructor":
        expr = f"{cls}({call_args(stub.params)})"
    else:
        expr = f"{callee_name}({call_args(stub.params)})"
    if stub.is_async and stub.kind != "property":
        expr = f"asyncio.run({expr})"
    body.append(f"{res} = {expr}")
    body.append("# Assert")
    body.append(f"# TODO: pin the observed behaviour, e.g. assert {res} == <value seen before the migration>")
    for m in patched:
        body.append(f"# TODO: assert {m['arg']} was called as before, e.g. {m['arg']}.assert_called()")
    body.append(f'pytest.fail(f"TODO: pin the observed behaviour of {{{res}!r}}")')
    return lines + ["    " + b for b in body]


def _fresh(base: str, taken: set[str]) -> str:
    name = base
    while name in taken:
        name += "_"
    return name


def _import_name(stub: FunctionStub) -> str:
    return stub.class_name.split(".")[0] if stub.class_name else stub.qualname.split(".")[0]


def render_module(path: str, module: str, stubs: list[FunctionStub], opts: dict[str, Any], source: str) -> str:
    names = sorted({_import_name(s) for s in stubs})
    needs_mock = any(m["patch"] for s in stubs for m in s.mocks)
    needs_asyncio = any(s.is_async and s.kind != "property" for s in stubs)
    head = [f'"""Characterization tests for {module} ({_doc_text(path)}).', "",
            f"Generated by `ariadne test-stubs` from {_doc_text(source)}. Each test pins today's behaviour of a",
            "function the migration will rewrite; fill in the TODOs, run them green on the unmigrated",
            'code, then remove the skip marker."""']
    imports = []
    if needs_asyncio:
        imports.append("import asyncio")
    if needs_mock:
        imports.append("from unittest import mock")
    if imports:
        imports.append("")
    imports.append("import pytest")
    imports.append("")
    imports.append(f"from {module} import {', '.join(names)}" if len(", ".join(names)) < 70 else
                   f"from {module} import (\n" + "".join(f"    {n},\n" for n in names) + ")")
    out = head + [""] + imports
    for s in stubs:
        cls_note = [f"# Nested class: build {s.class_name} through its parent"] if s.class_name and "." in s.class_name else []
        out += ["", ""] + cls_note + render_test(s, opts)
    return "\n".join(out) + "\n"


def _risk_ok(site: dict[str, Any], min_risk: str | None) -> bool:
    if not min_risk:
        return True
    risk = site.get("risk") if site.get("risk") in RISKS else "medium"
    return RISKS.index(risk) >= RISKS.index(min_risk)


def build(repo: Path, sites: list[dict[str, Any]], apis: list[str], opts: dict[str, Any], *,
          min_risk: str | None = None, statuses: list[str] | None = None, source: str = "") -> dict[str, Any]:
    from ariadne.features._test_inventory_common import is_test_file
    from ariadne.features.complexity import locate, read_lines

    skipped: list[dict[str, Any]] = []
    stubs: dict[tuple[str, str], FunctionStub] = {}
    parsed: dict[str, tuple[ast.Module, list[Callable_], dict[str, str]] | str] = {}
    selected = [s for s in sites if _risk_ok(s, min_risk) and (not statuses or s.get("status") in statuses)]
    for s in selected:
        rel = str(s["path"]).replace("\\", "/")
        sid = str(s.get("id") or f"{rel}#{s['line']}")

        def skip(reason: str) -> None:
            skipped.append({"id": sid, "path": rel, "line": s["line"], "reason": reason})

        if not rel.endswith(".py"):
            skip("not a Python file")
            continue
        if is_test_file(Path(rel).name) or Path(rel).name == "conftest.py":
            skip("site is inside a test file")
            continue
        if rel not in parsed:
            path = (repo / rel).resolve()
            if not path.is_relative_to(repo.resolve()) or not path.is_file():
                parsed[rel] = "file not found in repo"
            else:
                try:
                    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=rel)
                    parsed[rel] = (tree, index_callables(tree), _bindings(tree))
                except (SyntaxError, ValueError) as e:
                    parsed[rel] = f"does not parse: {type(e).__name__}"
        info = parsed[rel]
        if isinstance(info, str):
            skip(info)
            continue
        tree, callables, bindings = info
        line, _ = locate(int(s["line"]), str(s.get("snippet") or ""), read_lines(repo / rel), 40)
        hit = innermost_callable(callables, line)
        if hit is None:
            skip("module-level site (covered by importing the module)")
            continue
        target = callable_target(callables, hit)
        key = (rel, target.qualname)
        if key not in stubs:
            kind = kind_of(target)
            cls = target.cls
            init_params: list[dict[str, Any]] = []
            if cls is not None and kind in ("method", "property"):
                init = next((n for n in cls.body if isinstance(n, FuncNode) and n.name == "__init__"), None)
                init_params = parameters(init, True) if init else []
            module = module_name(rel)
            cls_name = ".".join(c.name for c in target.chain if isinstance(c, ast.ClassDef)) or None
            stubs[key] = FunctionStub(
                path=rel, module=module, qualname=target.qualname, kind=kind,
                is_async=isinstance(target.node, ast.AsyncFunctionDef), line=target.node.lineno,
                class_name=cls_name, params=parameters(target.node, kind not in ("function", "staticmethod")),
                init_params=init_params, mocks=suggest_mocks(target.node, bindings, module, apis))
        stub = stubs[key]
        stub.sites.append({"id": sid, "line": line, "risk": s.get("risk") or "medium",
                           "snippet": s.get("snippet") or ""})
        if hit is not target and hit.qualname not in stub.via_nested:
            stub.via_nested.append(hit.qualname)

    by_file: dict[str, list[FunctionStub]] = {}
    for (rel, _), stub in sorted(stubs.items(), key=lambda kv: (kv[0][0], kv[1].line)):
        by_file.setdefault(rel, []).append(stub)
    files = []
    for rel, items in by_file.items():
        used: set[str] = set()
        for st in items:
            base = f"test_{_ident(st.qualname)}_characterization"
            name, i = base, 2
            while name in used:
                name, i = f"{base}_{i}", i + 1
            used.add(name)
            st.test_name = name
        module = items[0].module
        fname = f"{opts['file_prefix']}{_ident(module.replace('.', '_'))}{opts['file_suffix']}.py"
        files.append({"file": fname, "path": rel, "module": module, "tests": [st.test_name for st in items],
                      "source": render_module(rel, module, items, opts, source)})
    _dedupe_file_names(files)
    funcs = [st.to_dict() for items in by_file.values() for st in items]
    return {"summary": {"n_sites": len(selected), "n_functions": len(funcs), "n_files": len(files),
                        "n_skipped": len(skipped), "n_mocks": sum(m["patch"] for f in funcs for m in f["mocks"])},
            "functions": funcs, "skipped": skipped, "files": files}


def _dedupe_file_names(files: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for f in files:
        name, i = f["file"], 2
        while name in seen:
            name, i = f["file"].removesuffix(".py") + f"_{i}.py", i + 1
        seen.add(name)
        f["file"] = name


def write_files(out_dir: Path, files: list[dict[str, Any]], force: bool, run_dir: Path | None) -> list[str]:
    out = out_dir.expanduser().resolve()
    run = run_dir.expanduser().resolve() if run_dir is not None else None
    if run is not None and (out == run or run in out.parents):
        raise ValueError("--out must not be inside the run directory")
    if out.exists() and not out.is_dir():
        raise ValueError(f"--out must be a directory: {out}")
    targets = [out / f["file"] for f in files]
    for t in targets:
        if t.parent != out or t.name in ("", ".", ".."):
            raise ValueError(f"generated file name {t.name!r} leaves --out (check file_prefix/file_suffix)")
        if t.is_symlink():
            raise ValueError(f"refusing to write through the symlink {t}")
    existing = [t.name for t in targets if t.exists()]
    if existing and not force:
        raise ValueError(f"refusing to overwrite {len(existing)} existing file(s) in {out} "
                         f"({', '.join(existing[:5])}); pass --force")
    out.mkdir(parents=True, exist_ok=True)
    for t, f in zip(targets, files):
        t.write_text(f["source"], encoding="utf-8")
    return [str(t) for t in targets]


def render_text(result: dict[str, Any]) -> str:
    if not result["files"]:
        return "# no functions with sites: nothing to stub\n"
    chunks = [f"# ===== {f['file']} ({f['path']}) =====\n{f['source']}" for f in result["files"]]
    return "\n".join(chunks)


def cmd_test_stubs(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._churn_hotspots_sites import load_site_set
    from ariadne.features.residue_scan import resolve_spec
    from ariadne.guard.policy import redact

    cfg = _config(args)
    opts = feature_config(cfg, FEATURE["name"], DEFAULTS)
    site_set = load_site_set(cfg, args.run, args.repo, args.spec)
    if site_set.repo is None:
        raise ValueError("no repo: pass --repo")
    run_dir = site_set.run_dir
    try:
        apis = list(resolve_spec(args.spec, run_dir).source_api)
    except ValueError:
        if args.spec is not None:  # an explicit spec that does not load is bad input, not "no mocks"
            raise
        apis = []
    source = f"run {run_dir.name}" if run_dir else f"spec {site_set.spec_id}"
    result = build(site_set.repo, site_set.sites, apis, opts, min_risk=args.min_risk, statuses=args.status,
                   source=source)
    header = {"source": site_set.source, "run": redact(str(run_dir)) if run_dir else None,
              "repo": redact(site_set.repo.as_posix()), "spec": site_set.spec_id, "source_api": apis,
              "filters": {"min_risk": args.min_risk, "status": args.status or []}}
    if args.out:
        written = write_files(args.out, result["files"], args.force, run_dir)
        _emit({**header, **{"summary": result["summary"], "written": written, "skipped": result["skipped"]}})
        return 0
    if args.format == "text":
        print(render_text(result), end="")
    else:
        _emit({**header, **result})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("test-stubs", help="pytest characterization-test stubs for the functions containing sites",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, default=None, help="run directory (sites.json; repo from summary.json)")
    p.add_argument("--repo", type=Path, default=None, help="target repo (with --spec, or to override the run's)")
    p.add_argument("--spec", type=Path, default=None, help="spec JSON: scan its source_api users in --repo")
    p.add_argument("--min-risk", choices=RISKS, default=None, help="only sites at or above this risk")
    p.add_argument("--status", action="append", default=None, help="only sites with this status (repeatable)")
    p.add_argument("--format", choices=FORMATS, default="json", help="json (default) or text (the Python sources)")
    p.add_argument("--out", type=Path, default=None, help="write one test file per module into this directory")
    p.add_argument("--force", action="store_true", help="overwrite existing files in --out")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_test_stubs)
