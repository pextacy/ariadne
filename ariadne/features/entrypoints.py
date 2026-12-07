"""Entrypoints: inventory how a project's programs are started, and flag broken declarations.

Usage::

    ariadne entrypoints --repo workspace/targets/simple-salesforce          # JSON on stdout
    ariadne entrypoints --repo REPO --format md                             # markdown inventory
    ariadne entrypoints --repo REPO --no-scan                               # declared entry points only

Collected statically (nothing is imported or executed):

* **declared** entry points: ``[project.scripts]``, ``[project.gui-scripts]``,
  ``[project.entry-points.<group>]`` and ``[tool.poetry.scripts]`` in pyproject.toml,
  ``[options.entry_points]`` in setup.cfg and a literal ``entry_points=`` of ``setup()`` in
  setup.py (dict of lists or an INI string). Each ``module:attr.path`` target is resolved against the
  repo (roots: repo, ``src/``, ``[tool.setuptools] package-dir``): the module must exist as
  ``mod.py`` or ``mod/__init__.py`` and define ``attr`` at top level (def, class, assignment or
  import). Status is ``ok``, ``missing-module``, ``missing-attr``, ``unparsable`` or ``invalid``;
* **main blocks**: module-level ``if __name__ == "__main__":`` blocks with the names they call;
* **runnable packages**: ``__main__.py`` files (``python -m <package>``);
* **CLI frameworks** per file: ``argparse`` (parsers, ``add_parser`` sub-commands, ``prog=``),
  ``click`` / ``typer`` (``@*.command``/``@*.group`` functions; the command name from the decorator
  or the function name with ``_`` -> ``-``), ``fire.Fire(target)`` and ``docopt``.

Exit 1 when a declared entry point is broken (``--no-fail`` reports only), 2 on bad input.
Read-only. Config (``features.entrypoints``, optional): ``exclude_dirs``, ``max_files``.
"""
from __future__ import annotations

import argparse
import ast
import configparser
import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any

from ariadne.features._shared import as_dict as _table

FEATURE = {
    "name": "entrypoints",
    "summary": "inventory entry points: declared scripts/entry-points (resolved, broken ones flagged), "
               "__main__ blocks and packages, argparse/click/typer/fire commands",
    "commands": ["entrypoints"],
}

DEFAULTS: dict[str, Any] = {"exclude_dirs": [], "max_files": 20000}
FORMATS: tuple[str, ...] = ("json", "md")
SKIP_DIRS = frozenset({".git", ".hg", ".venv", "venv", ".venv-sie", "env", "node_modules", "__pycache__", "build",
                       "dist", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".eggs", "site-packages"})
FRAMEWORKS = ("argparse", "click", "typer", "fire", "docopt")
_TARGET_RE = re.compile(r"^\s*(?P<mod>[A-Za-z_][\w.]*)\s*(?::\s*(?P<attr>[A-Za-z_][\w.]*))?\s*(?:\[[^\]]*\])?\s*$")


def _ini_entries(text: str) -> dict[str, dict[str, str]]:
    """``[group]\\nname = target`` INI text (setup.py string form) -> {group: {name: target}}."""
    cp = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    cp.optionxform = str  # type: ignore[assignment,method-assign]
    try:
        cp.read_string(text)
    except configparser.Error:
        return {}
    return {s: dict(cp.items(s)) for s in cp.sections()}


def _lines_to_entries(lines: list[str]) -> dict[str, str]:
    out = {}
    for line in lines:
        if "=" in line:
            name, target = line.split("=", 1)
            if name.strip():
                out[name.strip()] = target.strip()
    return out


def declared(repo: Path) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """(entries, source roots, errors). Each entry: source, group, name, target."""
    entries: list[dict[str, Any]] = []
    errors: list[str] = []
    roots = [".", "src"]

    def add(source: str, group: str, items: dict[str, Any]) -> None:
        for name, target in _table(items).items():
            if isinstance(target, dict):  # poetry: {reference = "...", type = "console"} or callable
                target = target.get("callable") or target.get("reference") or ""
            entries.append({"source": source, "group": group, "name": str(name), "target": str(target)})

    pp = repo / "pyproject.toml"
    if pp.is_file():
        try:
            data = tomllib.loads(pp.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"pyproject.toml is not valid TOML: {e}") from e
        project, tool = _table(data.get("project")), _table(data.get("tool"))
        add("pyproject.toml", "console_scripts", project.get("scripts") or {})
        add("pyproject.toml", "gui_scripts", project.get("gui-scripts") or {})
        for group, items in _table(project.get("entry-points")).items():
            add("pyproject.toml", group, items or {})
        add("pyproject.toml", "console_scripts", _table(tool.get("poetry")).get("scripts") or {})
        st = _table(tool.get("setuptools"))
        pkg_dir = st.get("package-dir") or {}
        if isinstance(pkg_dir, dict) and pkg_dir.get(""):
            roots.insert(0, str(pkg_dir[""]))
    cfg = repo / "setup.cfg"
    if cfg.is_file():
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read_string(cfg.read_text(encoding="utf-8"))
        except configparser.Error as e:
            errors.append(f"setup.cfg: {e}")
        else:
            if cp.has_section("options.entry_points"):
                for group, value in cp.items("options.entry_points"):
                    add("setup.cfg", group, _lines_to_entries(value.splitlines()))
            if cp.has_option("options", "package_dir"):
                m = re.search(r"^\s*=\s*(\S+)", cp.get("options", "package_dir"), re.M)
                if m:
                    roots.insert(0, m.group(1))
    sp = repo / "setup.py"
    if sp.is_file():
        try:
            tree = ast.parse(sp.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as e:
            errors.append(f"setup.py does not parse: {e.msg} (line {e.lineno})")
            tree = None
        for node in ast.walk(tree) if tree else ():
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "setup"):
                continue
            for kw in node.keywords:
                if kw.arg == "entry_points":
                    try:
                        value = ast.literal_eval(kw.value)
                    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                        errors.append(f"setup.py line {node.lineno}: entry_points is not a literal")
                        continue
                    groups = _ini_entries(value) if isinstance(value, str) else value if isinstance(value, dict) else {}
                    for group, items in groups.items():
                        add("setup.py", group, _lines_to_entries([items] if isinstance(items, str) else list(items))
                            if not isinstance(items, dict) else items)
                elif kw.arg == "package_dir":
                    try:
                        pd = ast.literal_eval(kw.value)
                    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                        pd = {}
                    if isinstance(pd, dict) and pd.get(""):
                        roots.insert(0, str(pd[""]))
    return entries, list(dict.fromkeys(roots)), errors


def find_module(repo: Path, roots: list[str], module: str) -> Path | None:
    """The resolved module file (or namespace package dir) under one of ``roots``; never outside ``repo``
    (a package-dir like ``../x`` or an absolute path in the project metadata is ignored)."""
    top = repo.resolve()
    parts = module.split(".")
    for root in roots:
        base = (repo / root).joinpath(*parts)
        for cand in (base.with_suffix(".py"), base / "__init__.py", base):
            full = cand.resolve()
            if full != top and top in full.parents and (full.is_file() if cand is not base else full.is_dir()):
                return full
    return None


def top_level_names(tree: ast.Module) -> dict[str, ast.AST]:
    names: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        names[n.id] = node
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            names[node.target.id] = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                names[(a.asname or a.name).split(".")[0]] = node
        elif isinstance(node, (ast.If, ast.Try)):   # names bound under `if TYPE_CHECKING`/try-import fallbacks
            sub = ast.Module(body=list(getattr(node, "body", [])) + list(getattr(node, "orelse", [])) +
                             [s for h in getattr(node, "handlers", []) for s in h.body], type_ignores=[])
            names.update({k: v for k, v in top_level_names(sub).items() if k not in names})
    return names


def resolve(repo: Path, roots: list[str], target: str) -> dict[str, Any]:
    m = _TARGET_RE.match(target)
    if not m:
        return {"status": "invalid", "detail": "target is not module[:attr]"}
    module, attr = m.group("mod"), m.group("attr")
    path = find_module(repo, roots, module)
    if path is None:
        return {"status": "missing-module", "detail": f"module {module} not found under {', '.join(roots)}"}
    rel = path.relative_to(repo.resolve()).as_posix()
    if attr is None:
        return {"status": "ok", "file": rel, "detail": "module entry point"}
    if path.is_dir():
        return {"status": "missing-attr", "file": rel, "detail": f"{module} is a namespace package; no {attr}"}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as e:
        return {"status": "unparsable", "file": rel, "detail": f"{e.msg} (line {e.lineno})"}
    first = attr.split(".")[0]
    node = top_level_names(tree).get(first)
    if node is None:
        return {"status": "missing-attr", "file": rel, "detail": f"{first} not defined at top level of {module}"}
    if "." in attr and isinstance(node, ast.ClassDef):
        method = attr.split(".")[1]
        if not any(getattr(n, "name", None) == method for n in node.body):
            return {"status": "missing-attr", "file": rel, "line": node.lineno,
                    "detail": f"class {first} has no {method}"}
    return {"status": "ok", "file": rel, "line": getattr(node, "lineno", None),
            "detail": "imported name" if isinstance(node, (ast.Import, ast.ImportFrom)) else type(node).__name__}


def _is_main_test(test: ast.expr) -> bool:
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return False
    sides = [test.left, test.comparators[0]]
    return (any(isinstance(s, ast.Name) and s.id == "__name__" for s in sides)
            and any(isinstance(s, ast.Constant) and s.value == "__main__" for s in sides))


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    return ""


def _str_arg(call: ast.Call, pos: int = 0, kw: str | None = None) -> str | None:
    if len(call.args) > pos and isinstance(call.args[pos], ast.Constant) and isinstance(call.args[pos].value, str):
        return call.args[pos].value
    for k in call.keywords:
        if k.arg == kw and isinstance(k.value, ast.Constant) and isinstance(k.value.value, str):
            return k.value.value
    return None


def scan_file(tree: ast.Module) -> dict[str, Any]:
    """Main blocks and CLI framework usage of one module."""
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    mains = []
    for node in tree.body:
        if isinstance(node, ast.If) and _is_main_test(node.test):
            calls = sorted({_dotted(c.func) for s in node.body for c in ast.walk(s) if isinstance(c, ast.Call)} - {""})
            mains.append({"line": node.lineno, "calls": calls})
    fw: dict[str, dict[str, Any]] = {}
    for name in FRAMEWORKS:
        if name in imported:
            fw[name] = {"commands": [], "parsers": 0}
    if not fw:
        return {"main_blocks": mains, "frameworks": {}}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = _dotted(node.func)
            tail = fn.rsplit(".", 1)[-1]
            if "argparse" in fw and tail == "ArgumentParser":
                fw["argparse"]["parsers"] += 1
                prog = _str_arg(node, 99, "prog")
                if prog:
                    fw["argparse"].setdefault("prog", []).append(prog)
            elif "argparse" in fw and tail == "add_parser":
                cmd = _str_arg(node, 0, "name")
                if cmd:
                    fw["argparse"]["commands"].append(cmd)
            elif "fire" in fw and fn in ("fire.Fire", "Fire"):
                fw["fire"]["commands"].append(_dotted(node.args[0]) if node.args else "<module>")
            elif "docopt" in fw and tail == "docopt":
                fw["docopt"]["parsers"] += 1
            elif "typer" in fw and fn in ("typer.Typer", "Typer"):
                fw["typer"]["parsers"] += 1
            elif "typer" in fw and fn in ("typer.run",) and node.args:
                fw["typer"]["commands"].append(_dotted(node.args[0]).replace("_", "-"))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                d = _dotted(dec)
                tail = d.rsplit(".", 1)[-1]
                if tail not in ("command", "group"):
                    continue
                explicit = _str_arg(dec, 0, "name") if isinstance(dec, ast.Call) else None
                cmd = explicit or node.name.replace("_", "-")
                owner = ("click" if d.startswith("click.") and "click" in fw else
                         "typer" if "typer" in fw else "click" if "click" in fw else None)
                if owner:
                    fw[owner]["commands"].append(f"{cmd} (group)" if tail == "group" else cmd)
                    if tail == "group":
                        fw[owner]["parsers"] += 1
    for v in fw.values():
        v["commands"] = list(dict.fromkeys(v["commands"]))
    return {"main_blocks": mains, "frameworks": fw}


def iter_py(repo: Path, exclude: set[str], limit: int) -> list[Path]:
    out: list[Path] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in exclude and not d.endswith(".egg-info")
                         and not os.path.isfile(os.path.join(root, d, "pyvenv.cfg")))
        out += [Path(root) / f for f in sorted(files) if f.endswith(".py")]
        if len(out) >= limit:
            return out[:limit]
    return out


def inventory(repo: Path, *, scan: bool = True, exclude: set[str] | None = None,
              max_files: int = 20000) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    entries, roots, errors = declared(repo)
    for e in entries:
        e.update(resolve(repo, roots, e["target"]))
    rep: dict[str, Any] = {"repo": redact(str(repo)), "roots": roots, "declared": entries,
                           "broken": [e for e in entries if e["status"] != "ok"], "errors": errors,
                           "main_blocks": [], "runnable_packages": [], "cli": [], "unparsable_files": []}
    if scan:
        for path in iter_py(repo, set(SKIP_DIRS) | set(exclude or ()), max_files):
            rel = redact(path.relative_to(repo).as_posix())
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            except (SyntaxError, ValueError, OSError):
                rep["unparsable_files"].append(rel)
                continue
            if path.name == "__main__.py":
                pkg = path.parent.relative_to(repo).as_posix()
                for r in roots:
                    if r != "." and (pkg + "/").startswith(r.rstrip("/") + "/"):
                        pkg = pkg[len(r.rstrip("/")) + 1:]
                rep["runnable_packages"].append({"file": rel, "run": f"python -m {pkg.replace('/', '.')}"})
            info = scan_file(tree)
            rep["main_blocks"] += [{"file": rel, **m} for m in info["main_blocks"]]
            for name, data in info["frameworks"].items():
                if data["commands"] or data["parsers"] or name in ("fire", "docopt"):
                    rep["cli"].append({"file": rel, "framework": name, **data})
    rep["summary"] = {"declared": len(entries), "broken": len(rep["broken"]), "main_blocks": len(rep["main_blocks"]),
                      "runnable_packages": len(rep["runnable_packages"]),
                      "cli_frameworks": sorted({c["framework"] for c in rep["cli"]})}
    return rep


def render_md(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    out = ["## Entry points", "", f"{s['declared']} declared ({s['broken']} broken), {s['main_blocks']} `__main__` "
           f"blocks, {s['runnable_packages']} runnable packages; CLI frameworks: "
           f"{', '.join(s['cli_frameworks']) or 'none'}", ""]
    if rep["declared"]:
        out += ["### Declared", "", "| Status | Group | Name | Target | Source | Detail |", "|---|---|---|---|---|---|"]
        for e in rep["declared"]:
            out.append(f"| {'ok' if e['status'] == 'ok' else '**' + e['status'] + '**'} | {e['group']} | `{e['name']}` | "
                       f"`{e['target']}` | {e['source']} | {e.get('file', '')} {e['detail']} |")
        out.append("")
    if rep["runnable_packages"]:
        out += ["### Runnable packages", ""] + [f"- `{p['run']}` ({p['file']})" for p in rep["runnable_packages"]] + [""]
    if rep["main_blocks"]:
        out += ["### `__main__` blocks", "", "| File | Line | Calls |", "|---|--:|---|"]
        out += [f"| `{m['file']}` | {m['line']} | {', '.join(f'`{c}`' for c in m['calls'][:8])} |"
                for m in rep["main_blocks"]] + [""]
    if rep["cli"]:
        out += ["### CLI frameworks", "", "| File | Framework | Commands |", "|---|---|---|"]
        out += [f"| `{c['file']}` | {c['framework']} | {', '.join(c['commands'][:20]) or '-'} |" for c in rep["cli"]]
    if rep["errors"]:
        out += ["", "### Errors", ""] + [f"- {e}" for e in rep["errors"]]
    return "\n".join(out) + "\n"


def cmd_entrypoints(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    cfg = _config(args)
    conf = feature_config(cfg, "entrypoints", DEFAULTS)
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repository not found: {args.repo}")
    exclude = set(conf.get("exclude_dirs") or ()) | set((cfg.get("index") or {}).get("exclude_dirs") or ())
    rep = inventory(repo, scan=not args.no_scan, exclude=exclude, max_files=int(conf["max_files"]))
    print(render_md(rep) if args.format == "md" else json.dumps(rep, indent=2) + "\n", end="")
    return 1 if rep["broken"] and not args.no_fail else 0


def register(sub: Any) -> None:
    p = sub.add_parser("entrypoints", help="inventory entry points, __main__ blocks and CLI commands; flag broken ones",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True, help="project root (read-only)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--no-scan", action="store_true", help="only declared entry points; skip scanning source files")
    p.add_argument("--no-fail", action="store_true", help="exit 0 even when declared entry points are broken")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_entrypoints)
