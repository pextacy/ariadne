"""Feature plug-ins: every module in this package adds one capability to Ariadne.

A feature module is self-contained and must define:

    FEATURE = {
        "name": "html-report",            # kebab-case, unique
        "summary": "one line shown by `ariadne features`",
        "commands": ["html-report"],      # CLI subcommands it registers
    }

    def register(sub) -> None:
        '''Add its subcommand(s) to the ``argparse`` sub-parsers object ``sub``.
        Each parser sets ``func=<handler(args) -> int>``.'''

Modules are discovered automatically (``pkgutil``); a module whose name starts with an
underscore is a private helper and is not loaded as a feature. A feature that fails to
import is reported by ``ariadne features`` and never breaks the rest of the CLI.

Feature config lives under ``cfg["features"][<name>]`` in config/ariadne.json and every
feature has working defaults when that section is missing (see ``feature_config``).
"""
from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType
from typing import Any

_LOADED: dict[str, ModuleType] = {}
_ERRORS: dict[str, str] = {}


def discover() -> tuple[dict[str, ModuleType], dict[str, str]]:
    """Import every feature module once; returns (modules by module name, import errors)."""
    if _LOADED or _ERRORS:
        return _LOADED, _ERRORS
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        try:
            mod = importlib.import_module(f"{__name__}.{info.name}")
        except Exception as e:  # a broken feature must not break the CLI
            _ERRORS[info.name] = f"{type(e).__name__}: {e}"
            continue
        if not isinstance(getattr(mod, "FEATURE", None), dict) or not callable(getattr(mod, "register", None)):
            _ERRORS[info.name] = "missing FEATURE dict or register()"
            continue
        _LOADED[info.name] = mod
    return _LOADED, _ERRORS


def register_all(sub: Any) -> None:
    """Let every discovered feature add its subcommands; a failing ``register`` is recorded."""
    mods, _ = discover()
    for name, mod in list(mods.items()):
        try:
            mod.register(sub)
        except Exception as e:  # a broken feature must not break the CLI
            _ERRORS[name] = f"register failed: {type(e).__name__}: {e}"
            del mods[name]


def feature_config(cfg: dict[str, Any] | None, name: str, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """``defaults`` overlaid with ``cfg["features"][name]`` (missing sections are fine)."""
    out = dict(defaults or {})
    out.update(((cfg or {}).get("features") or {}).get(name) or {})
    return out


def catalog() -> dict[str, Any]:
    """What ``ariadne features`` prints: loaded features and any that failed."""
    mods, errors = discover()
    return {
        "n_features": len(mods),
        "features": [{"module": n, **{k: m.FEATURE.get(k) for k in ("name", "summary", "commands")}}
                     for n, m in mods.items()],
        "errors": errors,
    }
