"""Individual health checks for ``ariadne doctor`` (see :mod:`ariadne.features.doctor`).

Every check returns a :class:`Check` with a status of ``ok``, ``warn``, ``fail`` or
``skip`` plus a human hint. Checks never print and never return secret values: the
Anthropic check reports only *where* a credential would come from. Probes that touch the
network or the shell are module-level functions so tests can monkeypatch them.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import redact_str as _redact

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"

# import name -> (distribution name, required?). Optional packages have offline fallbacks.
PACKAGES: dict[str, tuple[str, bool]] = {
    "numpy": ("numpy", True),
    "tree_sitter": ("tree-sitter", True),
    "tree_sitter_python": ("tree-sitter-python", True),
    "httpx": ("httpx", True),
    "sie_sdk": ("sie-sdk", False),
    "anthropic": ("anthropic", False),
}

# Config sections the pipeline cannot run sensibly without, then ones that have defaults.
REQUIRED_SECTIONS = ("sie", "act", "guard")
RECOMMENDED_SECTIONS = ("planner", "index", "search", "risk", "report")
SIE_MODEL_KEYS = ("dense", "sparse", "rerank", "extract", "classify", "guard")
READY_STATES = {"ready", "loaded", "running", "ok", "available"}
TEST_FILE_SCAN_LIMIT = 20000


@dataclass
class Check:
    """Result of one health check."""

    name: str
    status: str
    detail: str
    hint: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_python(min_version: tuple[int, int]) -> Check:
    v = sys.version_info
    found = f"{v.major}.{v.minor}.{v.micro}"
    data = {"version": found, "executable": sys.executable}
    if (v.major, v.minor) < tuple(min_version):
        need = ".".join(map(str, min_version))
        return Check("python", FAIL, f"Python {found} is older than {need}",
                     f"run Ariadne with Python >= {need} (e.g. .venv/bin/python -m ariadne)", data)
    return Check("python", OK, f"Python {found}", data=data)


def _package_version(module: Any, dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        v = getattr(module, "__version__", None)
        return str(v) if v is not None else None


def import_package(name: str) -> tuple[bool, str | None, str]:
    """(importable, version, error) for one module; never raises."""
    try:
        module = importlib.import_module(name)
    except Exception as e:  # ImportError, or a package that crashes on import
        return False, None, f"{type(e).__name__}: {e}"[:200]
    return True, _package_version(module, PACKAGES.get(name, (name, True))[0]), ""


def check_packages() -> list[Check]:
    out: list[Check] = []
    for name, (dist, required) in PACKAGES.items():
        ok, version, error = import_package(name)
        check_name = f"package:{name}"
        if ok:
            out.append(Check(check_name, OK, f"{name} {version or '(version unknown)'}",
                             data={"version": version, "required": required}))
            continue
        status = FAIL if required else WARN
        why = "required" if required else "optional; Ariadne falls back to offline mode without it"
        out.append(Check(check_name, status, f"{name} not importable ({why}): {_redact(error)}",
                         f"install it into this interpreter: {sys.executable} -m pip install {dist}",
                         {"version": None, "required": required}))
    return out


def check_config(cfg: dict[str, Any] | None, error: str | None, path: str) -> Check:
    if cfg is None:
        return Check("config", FAIL, f"cannot load config {path}: {_redact(error or 'unknown error')}",
                     "fix the JSON or pass --config <file>", {"path": path})
    missing_req = [s for s in REQUIRED_SECTIONS if not isinstance(cfg.get(s), dict)]
    missing_rec = [s for s in RECOMMENDED_SECTIONS if not isinstance(cfg.get(s), dict)]
    problems = _config_problems(cfg)
    data = {"path": path, "missing_required": missing_req, "missing_recommended": missing_rec,
            "problems": problems}
    if missing_req or problems:
        parts = ([f"missing section(s): {', '.join(missing_req)}"] if missing_req else []) + problems
        return Check("config", FAIL, "; ".join(parts), "compare with config/ariadne.json", data)
    if missing_rec:
        return Check("config", WARN, f"sections using built-in defaults: {', '.join(missing_rec)}",
                     "add them to the config to make settings explicit", data)
    return Check("config", OK, f"{path} loads with all sections", data=data)


def _config_problems(cfg: dict[str, Any]) -> list[str]:
    """Value-level problems that would make a pipeline stage raise."""
    import re

    problems: list[str] = []
    sie = cfg.get("sie") if isinstance(cfg.get("sie"), dict) else {}
    if str(sie.get("mode", "auto")).lower() not in ("auto", "live", "offline"):
        problems.append(f"sie.mode must be auto|live|offline, got {sie.get('mode')!r}")
    planner = cfg.get("planner") if isinstance(cfg.get("planner"), dict) else {}
    if planner.get("mode", "auto") not in ("auto", "claude", "offline-rules"):
        problems.append(f"planner.mode must be auto|claude|offline-rules, got {planner.get('mode')!r}")
    guard = cfg.get("guard") if isinstance(cfg.get("guard"), dict) else {}
    for pat in guard.get("deny_patterns", []) or []:
        try:
            re.compile(str(pat))
        except re.error as e:
            problems.append(f"guard.deny_patterns {pat!r} is not a valid regex: {e}")
    act = cfg.get("act") if isinstance(cfg.get("act"), dict) else {}
    tc = act.get("test_command")
    if tc is not None and (not isinstance(tc, list) or not tc or not all(isinstance(a, str) for a in tc)):
        problems.append("act.test_command must be a non-empty list of strings")
    return problems


def sie_probe(base_url: str, timeout_s: float) -> bool:
    from ariadne.core.sie import probe

    return probe(base_url, timeout_s)


def sie_model_states(base_url: str, timeout_s: float) -> dict[str, dict[str, Any]]:
    from ariadne.core.sie import model_states

    return model_states(base_url, timeout_s)


def check_sie(cfg: dict[str, Any], mode: str | None, timeout_s: float) -> list[Check]:
    sc = cfg.get("sie") if isinstance(cfg.get("sie"), dict) else {}
    requested = str(mode or sc.get("mode") or "auto").lower()
    real_url = str(sc.get("base_url", "http://localhost:8080"))
    base_url = _shown_url(real_url)
    if requested == "offline":
        return [Check("sie", SKIP, "SIE mode is offline; deterministic fallbacks will be used",
                      data={"mode": requested, "base_url": base_url})]
    try:
        ready = sie_probe(real_url, timeout_s)
    except Exception as e:  # httpx missing or a broken URL
        ready, err = False, _redact(f"{type(e).__name__}: {e}")
    else:
        err = ""
    data = {"mode": requested, "base_url": base_url, "ready": ready}
    if not ready:
        status = FAIL if requested == "live" else WARN
        effect = "every SIE stage will fail" if requested == "live" else "runs will use offline fallbacks"
        return [Check("sie", status, f"SIE not ready at {base_url}/readyz; {effect}" + (f" ({err})" if err else ""),
                      "start the SIE server (docker run ... ghcr.io/superlinked/sie-server) or use --offline", data)]
    checks = [Check("sie", OK, f"SIE ready at {base_url}", data=data)]
    checks.append(_check_models(sc, real_url, timeout_s))
    return checks


def _shown_url(url: str) -> str:
    """``url`` without ``user:password@`` (the report may be pasted into an issue)."""
    from urllib.parse import urlsplit, urlunsplit

    try:
        parts = urlsplit(url)
        if parts.username is None and parts.password is None:
            return _redact(url)
        host = parts.hostname or ""
        netloc = f"***@{host}" + (f":{parts.port}" if parts.port else "")
        return _redact(urlunsplit(parts._replace(netloc=netloc)))
    except ValueError:
        return _redact(url)


def _check_models(sc: dict[str, Any], base_url: str, timeout_s: float) -> Check:
    from ariadne.core.sie import DEFAULT_MODELS

    models = {**DEFAULT_MODELS, **(sc.get("models") or {})}
    try:
        states = sie_model_states(base_url, timeout_s)
    except Exception as e:
        states, note = {}, _redact(f"{type(e).__name__}: {e}")
    else:
        note = ""
    if not states:
        return Check("sie:models", WARN, "SIE did not list its models" + (f" ({note})" if note else ""),
                     "check GET /v1/models on the server", {"models": {}})
    per_key: dict[str, dict[str, Any]] = {}
    failed, missing, loading = [], [], []
    for key in SIE_MODEL_KEYS:
        name = models.get(key)
        st = states.get(str(name)) if name else None
        state = st["state"] if st else "not served"
        per_key[key] = {"model": name, "state": state, "error": (st or {}).get("error", "")}
        if st is None:
            missing.append(f"{key}={name}")
        elif state == "failed":
            failed.append(f"{key}={name}")
        elif state.lower() not in READY_STATES:
            loading.append(f"{key}={name} ({state})")
    data = {"models": per_key}
    if failed or missing:
        parts = ([f"failed: {', '.join(failed)}"] if failed else []) + (
            [f"not served: {', '.join(missing)}"] if missing else [])
        return Check("sie:models", WARN, "; ".join(parts) + " (those capabilities fall back to offline)",
                     "load the models on the SIE server or change sie.models in the config", data)
    if loading:
        return Check("sie:models", WARN, f"not ready yet: {', '.join(loading)}",
                     "wait for the server to finish loading, then re-run doctor", data)
    return Check("sie:models", OK, f"all {len(SIE_MODEL_KEYS)} configured models served", data=data)


def credential_source() -> str | None:
    from ariadne.plan.planner import _credential_source

    return _credential_source()


def check_anthropic(cfg: dict[str, Any], offline: bool) -> Check:
    planner = cfg.get("planner") if isinstance(cfg.get("planner"), dict) else {}
    requested = "offline-rules" if offline else planner.get("mode", "auto")
    if requested == "offline-rules":
        return Check("anthropic", SKIP, "planner forced offline; no credential needed", data={"mode": requested})
    try:
        source = credential_source()
    except Exception as e:  # the planner module itself failed to import
        source, err = None, f"{type(e).__name__}: {e}"
    else:
        err = ""
    data = {"mode": requested, "source": source, "model": planner.get("model")}
    if source:
        return Check("anthropic", OK, f"credential present ({source}); value not shown", data=data)
    status = FAIL if requested == "claude" else WARN
    effect = "planner.mode=claude will refuse to start" if requested == "claude" else \
        "the planner will run offline-rules"
    return Check("anthropic", status, f"no Anthropic credential found; {effect}" + (f" ({_redact(err)})" if err else ""),
                 "export ANTHROPIC_API_KEY in your shell for this session or run `ant auth login`", data)


def _nearest_existing(path: Path) -> Path:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def check_runs_dir(cfg: dict[str, Any]) -> Check:
    from ariadne.pipeline import out_dir

    root = out_dir(cfg)
    data = {"path": str(root), "exists": root.exists()}
    if root.exists() and not root.is_dir():
        return Check("runs-dir", FAIL, f"{root} exists but is not a directory",
                     "set report.out_dir to a directory", data)
    target = root if root.exists() else _nearest_existing(root)
    if not os.access(target, os.W_OK | os.X_OK):
        return Check("runs-dir", FAIL, f"{target} is not writable", "fix permissions or set report.out_dir", data)
    if not root.exists():
        return Check("runs-dir", OK, f"{root} will be created on first run (parent {target} is writable)", data=data)
    return Check("runs-dir", OK, f"{root} is writable", data=data)


def git_version(timeout_s: float) -> str | None:
    """``git --version`` output, or None when git is missing or broken. Runs outside any repo."""
    exe = shutil.which("git")
    if exe is None:
        return None
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=timeout_s, shell=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def check_git(timeout_s: float) -> Check:
    version = git_version(timeout_s)
    if version is None:
        return Check("git", WARN, "git not found or not runnable; git targets cannot be migrated",
                     "install git; Ariadne uses it for the work branch and diffs of git targets", {"version": None})
    return Check("git", OK, version, data={"version": version})
