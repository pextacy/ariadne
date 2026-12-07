"""Introspect Python modules in another interpreter (helper for ``ariadne spec-new``).

The modules are imported in a child process of the chosen ``--python`` so the scaffold
reflects the library versions installed *there* (the target repo's virtualenv), not
Ariadne's own. The child runs a small inspect script passed with ``-c``; its working
directory is a fresh empty temp dir and the script drops ``''``/``'.'`` from ``sys.path``
first, so no file in the caller's directory can shadow a module. The result is one JSON
line after a marker, so modules that print at import time do not corrupt it.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_MODULE_RE = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")
_MARKER = "@@ARIADNE-SPEC-NEW@@"
KINDS = ("function", "class", "exception")

# Runs inside the target interpreter: keep it compatible with old Pythons (3.8+), stdlib only.
_SCRIPT = r'''
import importlib, inspect, json, sys
sys.path[:] = [p for p in sys.path if p not in ("", ".")]
req = json.loads(sys.argv[1])
sys.path[:0] = req["paths"]
VAR = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)

def kind_of(obj):
    if inspect.isclass(obj):
        return "exception" if issubclass(obj, BaseException) else "class"
    if inspect.ismodule(obj):
        return None
    try:
        return "function" if callable(obj) else None
    except Exception:
        return None

def params_of(obj, kind):
    if kind == "exception":
        return None
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    return [p.name for p in sig.parameters.values() if p.kind not in VAR]

def public_names(mod):
    names = getattr(mod, "__all__", None)
    if isinstance(names, (list, tuple)) and all(isinstance(n, str) for n in names):
        return list(names), True
    return [n for n in dir(mod) if not n.startswith("_")], False

def scan(root_name, depth):
    root = importlib.import_module(root_name)
    top = root_name.split(".")[0]
    seen, symbols, queue, visited = {}, [], [(root, root_name, 0)], set()
    while queue:
        mod, path, level = queue.pop(0)
        if id(mod) in visited:
            continue
        visited.add(id(mod))
        names, declared = public_names(mod)
        for name in names:
            if name.startswith("_"):
                continue
            try:
                obj = getattr(mod, name)
            except Exception:
                continue
            if inspect.ismodule(obj):
                sub = getattr(obj, "__name__", "")
                if level < depth and sub.startswith(root_name + "."):
                    queue.append((obj, path + "." + name, level + 1))
                continue
            kind = kind_of(obj)
            if kind is None:
                continue
            origin = getattr(obj, "__module__", None)
            home = top if level == 0 else mod.__name__
            if not declared and isinstance(origin, str) and not (origin == home or origin.startswith(home + ".")):
                continue
            dotted = path + "." + name
            if id(obj) in seen:
                seen[id(obj)]["aliases"].append(dotted)
                continue
            rec = {"name": name, "path": dotted, "kind": kind, "params": params_of(obj, kind), "aliases": []}
            if kind == "exception":
                rec["bases"] = [b.__name__ for b in obj.__mro__[1:] if b not in (BaseException, Exception, object)]
            seen[id(obj)] = rec
            symbols.append(rec)
    version = getattr(root, "__version__", None)
    return {"module": root_name, "version": str(version)[:40] if version is not None else None,
            "file": getattr(root, "__file__", None), "symbols": symbols}

out = {"python": sys.version.split()[0], "modules": {}}
for name in req["modules"]:
    try:
        out["modules"][name] = scan(name, req["depth"])
    except BaseException as e:
        out["modules"][name] = {"module": name, "error": "%s: %s" % (type(e).__name__, e)}
sys.stdout.write("\n" + req["marker"] + json.dumps(out) + "\n")
'''


@dataclass(frozen=True)
class Symbol:
    """One public callable, class or exception of a module, as seen in the target interpreter."""
    name: str
    path: str                                  # primary dotted access path, e.g. "requests.Session"
    kind: str                                  # "function" | "class" | "exception"
    params: tuple[str, ...] | None = None      # parameter names (no *args/**kwargs), None if unknown
    aliases: tuple[str, ...] = ()              # other access paths, e.g. "requests.sessions.Session"
    bases: tuple[str, ...] = ()                # exception base classes (most derived first)

    @property
    def paths(self) -> tuple[str, ...]:
        return (self.path, *self.aliases)


@dataclass
class ModuleInfo:
    """Introspection result for one module."""
    module: str
    version: str | None = None
    symbols: list[Symbol] = field(default_factory=list)


@dataclass
class Introspection:
    python: str                                # interpreter version, e.g. "3.12.4"
    modules: dict[str, ModuleInfo]


def check_module_name(name: str) -> str:
    """Validate a dotted module name (it is passed to ``importlib`` in the child)."""
    if not _MODULE_RE.match(name or ""):
        raise ValueError(f"not a valid module name: {name!r}")
    return name


def introspect(modules: list[str], *, python: str, paths: list[Path] | None = None, depth: int = 1,
               timeout: float = 30.0) -> Introspection:
    """Import ``modules`` in ``python`` and return their public symbols.

    Raises ``OSError`` when the interpreter cannot be started, ``RuntimeError`` on a
    timeout, a crash, unreadable output or a module that fails to import.
    """
    from ariadne.guard.policy import redact

    request = {"modules": [check_module_name(m) for m in modules], "depth": max(0, int(depth)),
               "paths": [str(Path(p).expanduser().resolve()) for p in paths or []], "marker": _MARKER}
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONSTARTUP", "PYTHONINSPECT")}
    with tempfile.TemporaryDirectory(prefix="ariadne-spec-new-") as cwd:
        try:
            proc = subprocess.run([python, "-c", _SCRIPT, json.dumps(request)], cwd=cwd, env=env,
                                  capture_output=True, text=True, timeout=timeout, check=False)
        except FileNotFoundError as e:
            raise OSError(f"python interpreter not found: {python}") from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"introspection timed out after {timeout:g}s in {python}") from e
    data = _parse_output(proc.stdout)
    if data is None:
        tail = redact((proc.stderr or proc.stdout or "").strip()[-400:])
        raise RuntimeError(f"introspection failed in {python} (exit {proc.returncode}): {tail}")
    return _to_introspection(data, redact)


def _parse_output(stdout: str) -> dict[str, Any] | None:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(_MARKER):
            try:
                data = json.loads(line[len(_MARKER):])
            except json.JSONDecodeError:
                return None
            return data if isinstance(data, dict) else None
    return None


def _to_introspection(data: dict[str, Any], redact: Any) -> Introspection:
    modules: dict[str, ModuleInfo] = {}
    for name, raw in (data.get("modules") or {}).items():
        if raw.get("error"):
            raise RuntimeError(f"cannot import {name!r}: {redact(str(raw['error']))[:400]}")
        modules[name] = ModuleInfo(module=name, version=raw.get("version"),
                                   symbols=[_symbol(s) for s in raw.get("symbols") or [] if s.get("kind") in KINDS])
    return Introspection(python=str(data.get("python", "")), modules=modules)


def _symbol(raw: dict[str, Any]) -> Symbol:
    params = raw.get("params")
    return Symbol(name=str(raw["name"]), path=str(raw["path"]), kind=str(raw["kind"]),
                  params=tuple(params) if isinstance(params, list) else None,
                  aliases=tuple(raw.get("aliases") or ()), bases=tuple(raw.get("bases") or ()))
