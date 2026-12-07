"""Pyproject audit: check a project's packaging metadata as a scored checklist.

Usage::

    ariadne pyproject-audit --repo workspace/targets/simple-salesforce      # JSON on stdout
    ariadne pyproject-audit --repo REPO --format md                         # markdown checklist
    ariadne pyproject-audit --repo REPO --strict                            # exit 1 when any error

Metadata is read from ``pyproject.toml`` (``tomllib``), ``setup.cfg`` (``configparser``,
``[metadata]``/``[options]``) and ``setup.py`` (``ast`` only: the keyword arguments of the
``setup(...)`` call that are literals; the file is never executed). The sources are merged in that
order of precedence and every finding names where the value came from.

Checks (severity in brackets; the score is the percentage of weighted checks that pass,
error = 3, warning = 2, info = 1):

* **required fields** [error]: name, version (static or ``dynamic``), build-system declared
  (``[build-system] requires`` + ``build-backend``);
* **recommended fields** [warning]: description, readme, license, requires-python, classifiers,
  project URLs; authors [info];
* **dynamic fields**: listed with how they are resolved (``[tool.setuptools.dynamic]`` or a
  setup.py keyword); a dynamic field with neither source is a [warning];
* **deprecated setup.py usage** [warning]: ``setup_requires``, ``tests_require``, ``test_suite``,
  ``use_2to3``, ``python setup.py test``-era keys, and ``exec``/``open`` of version files;
* **license mismatch** [warning]: a ``License ::`` classifier that disagrees with the ``license``
  field (SPDX expression or table), and both declared under PEP 639 (classifier deprecated) [info];
* **python mismatch** [warning]: ``Programming Language :: Python :: 3.X`` classifiers outside
  ``requires-python`` (and supported versions with no classifier) [info];
* **duplicate metadata** [info]: the same field set in pyproject.toml and setup.py/setup.cfg with
  different values.

Exit codes: 0, or 1 with ``--strict`` when an error-level check fails; 2 when no packaging file
exists. Read-only. Config (``features.pyproject-audit``, optional): ``min_score`` (with ``--strict``
a lower score also exits 1; default 0).
"""
from __future__ import annotations

import argparse
import ast
import configparser
import json
import re
import tomllib
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "pyproject-audit",
    "summary": "audit packaging metadata (pyproject.toml, setup.cfg, setup.py via AST): required/recommended "
               "fields, dynamic fields, deprecated setup.py keys, license/python classifier mismatches; scored",
    "commands": ["pyproject-audit"],
}

DEFAULTS: dict[str, Any] = {"min_score": 0}
FORMATS: tuple[str, ...] = ("json", "md")
WEIGHTS = {"error": 3, "warning": 2, "info": 1}
DEPRECATED_SETUP_KEYS = {
    "setup_requires": "use [build-system] requires",
    "tests_require": "declare test deps as an optional-dependency extra",
    "test_suite": "`setup.py test` was removed from setuptools; run pytest directly",
    "use_2to3": "2to3 support was removed from setuptools",
    "test_loader": "`setup.py test` was removed from setuptools",
    "dependency_links": "unsupported by pip; use direct references",
    "zip_safe": "obsolete (eggs are deprecated)",
}
# license classifier suffix (lower) -> SPDX ids it is compatible with
LICENSE_CLASSIFIERS: dict[str, set[str]] = {
    "apache software license": {"apache-2.0", "apache-1.1"},
    "mit license": {"mit"}, "mit no attribution license (mit-0)": {"mit-0"},
    "bsd license": {"bsd-2-clause", "bsd-3-clause", "0bsd", "bsd-4-clause"},
    "isc license (iscl)": {"isc"},
    "gnu general public license v2 (gplv2)": {"gpl-2.0", "gpl-2.0-only", "gpl-2.0-or-later"},
    "gnu general public license v3 (gplv3)": {"gpl-3.0", "gpl-3.0-only", "gpl-3.0-or-later"},
    "gnu general public license v2 or later (gplv2+)": {"gpl-2.0-or-later", "gpl-2.0+"},
    "gnu general public license v3 or later (gplv3+)": {"gpl-3.0-or-later", "gpl-3.0+"},
    "gnu lesser general public license v3 (lgplv3)": {"lgpl-3.0", "lgpl-3.0-only", "lgpl-3.0-or-later"},
    "gnu lesser general public license v2 (lgplv2)": {"lgpl-2.0", "lgpl-2.1", "lgpl-2.1-only"},
    "mozilla public license 2.0 (mpl 2.0)": {"mpl-2.0"},
    "the unlicense (unlicense)": {"unlicense"},
    "python software foundation license": {"psf-2.0", "python-2.0"},
}
_PY_CLASSIFIER_RE = re.compile(r"^Programming Language :: Python :: (\d+)\.(\d+)$")
_SPEC_RE = re.compile(r"(~=|===|==|!=|<=|>=|<|>)\s*([0-9][0-9.*]*)")
_FIELDS = ("name", "version", "description", "readme", "license", "requires-python", "classifiers", "urls",
           "authors")
_CFG_MAP = {"name": "name", "version": "version", "description": "description",
            "long_description": "readme", "license": "license", "classifiers": "classifiers",
            "url": "urls", "project_urls": "urls", "author": "authors"}
_SETUP_MAP = {"name": "name", "version": "version", "description": "description", "long_description": "readme",
              "license": "license", "python_requires": "requires-python", "classifiers": "classifiers",
              "url": "urls", "project_urls": "urls", "author": "authors"}


def read_pyproject(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path.name} is not valid TOML: {e}") from e


def read_setup_cfg(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read_string(path.read_text(encoding="utf-8"))
    except configparser.Error as e:
        raise ValueError(f"setup.cfg cannot be parsed: {e}") from e
    meta: dict[str, Any] = {}
    if cp.has_section("metadata"):
        for key, field in _CFG_MAP.items():
            if cp.has_option("metadata", key) and cp.get("metadata", key).strip():
                raw = cp.get("metadata", key).strip()
                meta[field] = [ln.strip() for ln in raw.splitlines() if ln.strip()] if field == "classifiers" else raw
    options: dict[str, str] = dict(cp.items("options")) if cp.has_section("options") else {}
    if options.get("python_requires"):
        meta["requires-python"] = options["python_requires"].strip()
    return {"metadata": meta, "options": options}


def read_setup_py(path: Path) -> dict[str, Any] | None:
    """Keywords of the ``setup()`` call (literals evaluated, the rest as source text), never executed."""
    if not path.is_file():
        return None
    src = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return {"error": f"setup.py does not parse: {e.msg} (line {e.lineno})", "keywords": {}, "calls": 0,
                "dynamic_tricks": []}
    keywords: dict[str, Any] = {}
    literal: dict[str, bool] = {}
    calls = 0
    tricks: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name == "setup":
                calls += 1
                for kw in node.keywords:
                    if kw.arg is None:
                        tricks.append(f"line {node.lineno}: setup(**kwargs) hides metadata from static tools")
                        continue
                    try:
                        keywords[kw.arg] = ast.literal_eval(kw.value)
                        literal[kw.arg] = True
                    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                        keywords[kw.arg] = ast.unparse(kw.value)
                        literal[kw.arg] = False
            elif name in ("exec", "execfile"):
                tricks.append(f"line {node.lineno}: {name}() of a file to read metadata")
    return {"keywords": keywords, "literal": literal, "calls": calls, "dynamic_tricks": tricks}


def python_minors(spec: str, major: int = 3, upto: int = 20) -> set[tuple[int, int]] | None:
    """Python 3.x minors allowed by a ``requires-python`` spec (None when it cannot be read)."""
    clauses = _SPEC_RE.findall(spec or "")
    if not clauses:
        return None

    def ok(v: tuple[int, int], op: str, target: str) -> bool:
        wild = target.endswith(".*")
        nums = [int(p) for p in target.rstrip(".*").split(".") if p.isdigit()]
        if not nums:
            return True
        t = (nums[0], nums[1] if len(nums) > 1 else 0)
        patch = len(nums) > 2 and any(nums[2:])          # e.g. 3.9.1: the 3.9 line is partly allowed
        if op in ("==", "==="):
            return v[0] == t[0] if wild and len(nums) == 1 else v == t
        if op == "!=":
            return not (v == t and (wild or len(nums) == 2 or not patch)) if len(nums) > 1 else v[0] != t[0]
        if op == ">=":
            return v >= t
        if op == ">":
            return v >= t if patch else v > t
        if op == "<=":
            return v <= t
        if op == "<":
            return v <= t if patch else v < t
        if op == "~=":
            return v >= t and (v[0] == t[0] if len(nums) == 2 else v == t)
        return True

    return {(major, m) for m in range(0, upto + 1) if all(ok((major, m), op, tgt) for op, tgt in clauses)}


def _spdx_ids(expr: str) -> set[str]:
    tokens = re.split(r"\s+|\(|\)", expr or "")
    return {t.lower() for t in tokens if t and t.upper() not in ("AND", "OR", "WITH")}


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.split())
    return value


def collect(repo: Path) -> dict[str, Any]:
    """Merged metadata view: per field the value and its source, plus the raw parsed sources."""
    pyproject = read_pyproject(repo / "pyproject.toml")
    cfg = read_setup_cfg(repo / "setup.cfg")
    setup = read_setup_py(repo / "setup.py")
    if pyproject is None and cfg is None and setup is None:
        raise ValueError(f"no pyproject.toml, setup.cfg or setup.py in {repo}")
    fields: dict[str, dict[str, Any]] = {}
    project = (pyproject or {}).get("project") or {}
    dynamic = [str(d) for d in project.get("dynamic") or []]
    for key in _FIELDS:
        if key in project:
            fields[key] = {"value": project[key], "source": "pyproject.toml"}
    if project.get("authors") or project.get("maintainers"):
        fields["authors"] = {"value": project.get("authors") or project.get("maintainers"), "source": "pyproject.toml"}
    duplicates: list[dict[str, Any]] = []

    def merge(field: str, value: Any, source: str, literal: bool = True) -> None:
        if field in fields:
            prev = fields[field]
            if literal and prev["source"] == "pyproject.toml" and _norm(prev["value"]) != _norm(value):
                duplicates.append({"field": field, "pyproject": prev["value"], source: value})
            return
        fields[field] = {"value": value, "source": source}

    for field, value in ((cfg or {}).get("metadata") or {}).items():
        merge(field, value, "setup.cfg")
    for key, field in _SETUP_MAP.items():
        if setup and key in setup["keywords"]:
            merge(field, setup["keywords"][key], "setup.py", bool((setup.get("literal") or {}).get(key)))
    return {"pyproject": pyproject, "setup_cfg": cfg, "setup_py": setup, "fields": fields, "dynamic": dynamic,
            "duplicates": duplicates}


def _check(checks: list[dict[str, Any]], cid: str, severity: str, ok: bool, message: str, **extra: Any) -> None:
    checks.append({"id": cid, "severity": severity, "ok": bool(ok), "message": message, **extra})


def audit(repo: Path) -> dict[str, Any]:
    data = collect(repo)
    fields, dynamic = data["fields"], data["dynamic"]
    pyproject = data["pyproject"] or {}
    setup = data["setup_py"] or {}
    tool_dyn = (((pyproject.get("tool") or {}).get("setuptools") or {}).get("dynamic") or {})
    checks: list[dict[str, Any]] = []

    def present(field: str) -> tuple[bool, str]:
        if field in fields and fields[field]["value"] not in ("", [], {}, None):
            return True, f"{field} set in {fields[field]['source']}"
        if field in dynamic:
            return True, f"{field} is dynamic"
        return False, f"{field} is missing"

    for field in ("name", "version"):
        ok, msg = present(field)
        _check(checks, f"field:{field}", "error", ok, msg)
    bs = pyproject.get("build-system") or {}
    ok = bool(bs.get("requires")) and bool(bs.get("build-backend"))
    _check(checks, "build-system", "error", ok,
           "build-system declared" if ok else "[build-system] requires/build-backend missing in pyproject.toml "
           "(pip falls back to legacy setuptools)", backend=bs.get("build-backend"))
    for field in ("description", "readme", "license", "requires-python", "classifiers", "urls"):
        ok, msg = present(field)
        _check(checks, f"field:{field}", "warning", ok, msg)
    ok, msg = present("authors")
    _check(checks, "field:authors", "info", ok, msg)

    # dynamic fields: each needs a resolver
    resolvers = {**{k: "[tool.setuptools.dynamic]" for k in tool_dyn},
                 **{_SETUP_MAP.get(k, k): "setup.py" for k in setup.get("keywords") or {}}}
    if (data["setup_cfg"] or {}).get("metadata"):
        resolvers.update({k: "setup.cfg" for k in data["setup_cfg"]["metadata"]})
    dyn_rows = []
    for d in dynamic:
        key = {"optional-dependencies": "extras_require", "dependencies": "install_requires"}.get(d, d)
        src = resolvers.get(d) or resolvers.get(key) or (
            "setup.py" if key in (setup.get("keywords") or {}) else None)
        dyn_rows.append({"field": d, "resolved_by": src})
        _check(checks, f"dynamic:{d}", "warning", src is not None,
               f"dynamic {d} resolved by {src}" if src else f"dynamic {d} has no static source "
               "(no [tool.setuptools.dynamic] entry or setup.py keyword)")
    if pyproject.get("project") and "version" not in dynamic and "version" in fields \
            and fields["version"]["source"] != "pyproject.toml":
        _check(checks, "dynamic:version-undeclared", "error", False,
               "[project] exists but version comes from setup.py/setup.cfg without being listed in dynamic")

    # deprecated setup.py usage
    for key, advice in DEPRECATED_SETUP_KEYS.items():
        if key in (setup.get("keywords") or {}) or key in ((data["setup_cfg"] or {}).get("options") or {}):
            _check(checks, f"deprecated:{key}", "warning", False, f"deprecated `{key}`: {advice}")
    for trick in setup.get("dynamic_tricks") or []:
        _check(checks, "setup.py:dynamic", "info", False, trick)
    if setup.get("error"):
        _check(checks, "setup.py:parse", "error", False, setup["error"])
    if setup.get("calls", 0) > 1:
        _check(checks, "setup.py:calls", "warning", False, f"setup() called {setup['calls']} times")

    # license vs classifiers
    classifiers = [str(c) for c in (fields.get("classifiers") or {}).get("value") or []]
    lic_cls = [c for c in classifiers if c.startswith("License ::")]
    lic = (fields.get("license") or {}).get("value")
    if isinstance(lic, dict):
        lic_text = str(lic.get("text") or "")
        lic_ids = _spdx_ids(lic_text) if lic_text and len(lic_text) < 60 else set()
    else:
        lic_text = str(lic or "")
        lic_ids = _spdx_ids(lic_text)
    for c in lic_cls:
        suffix = c.split("::")[-1].strip().lower()
        compat = LICENSE_CLASSIFIERS.get(suffix)
        if compat is not None and lic_ids:
            ok = bool(compat & lic_ids) or any(i.startswith(tuple(compat)) for i in lic_ids)
            _check(checks, "license:classifier", "warning", ok,
                   f"classifier {c!r} {'matches' if ok else 'does not match'} license {lic_text!r}")
    if lic_cls and isinstance(lic, str) and fields["license"]["source"] == "pyproject.toml":
        _check(checks, "license:pep639", "info", False,
               "license is an SPDX expression (PEP 639); License :: classifiers are deprecated alongside it")

    # python classifiers vs requires-python
    rp = (fields.get("requires-python") or {}).get("value")
    declared = sorted({(int(m.group(1)), int(m.group(2))) for c in classifiers if (m := _PY_CLASSIFIER_RE.match(c))})
    allowed = python_minors(str(rp)) if rp else None
    if declared and allowed is not None:
        outside = [f"{a}.{b}" for a, b in declared if (a, b) not in allowed]
        _check(checks, "python:classifiers", "warning", not outside,
               f"classifiers outside requires-python {rp!r}: {', '.join(outside)}" if outside
               else f"python classifiers within requires-python {rp!r}", outside=outside)
        lo = min(allowed) if allowed else None
        missing = [f"{a}.{b}" for a, b in sorted(allowed) if lo and (a, b) <= max(declared) and (a, b) not in declared]
        if missing:
            _check(checks, "python:gaps", "info", False,
                   f"versions allowed by requires-python without a classifier: {', '.join(missing)}")
    for dup in data["duplicates"]:
        _check(checks, f"duplicate:{dup['field']}", "info", False,
               f"{dup['field']} differs between pyproject.toml and setup.py/setup.cfg", detail=dup)

    total = sum(WEIGHTS[c["severity"]] for c in checks) or 1
    passed = sum(WEIGHTS[c["severity"]] for c in checks if c["ok"])
    failed = [c for c in checks if not c["ok"]]
    counts = {s: sum(1 for c in failed if c["severity"] == s) for s in WEIGHTS}
    from ariadne.guard.policy import redact

    return {
        "repo": redact(str(repo)),
        "sources": [n for n, v in (("pyproject.toml", data["pyproject"]), ("setup.cfg", data["setup_cfg"]),
                                   ("setup.py", data["setup_py"])) if v is not None],
        "fields": {k: {"value": redact(json.dumps(v["value"], default=str)) if not isinstance(v["value"], str)
                       else redact(v["value"]), "source": v["source"]} for k, v in sorted(fields.items())},
        "dynamic": dyn_rows, "score": round(100 * passed / total, 1), "failed": counts,
        "checks": checks,
    }


def render_md(rep: dict[str, Any]) -> str:
    out = ["## Packaging metadata audit", "", f"Sources: {', '.join(rep['sources'])}  ", f"**Score: {rep['score']}/100** "
           f"({rep['failed']['error']} errors, {rep['failed']['warning']} warnings, {rep['failed']['info']} notes)", "",
           "| | Severity | Check | Detail |", "|---|---|---|---|"]
    order = {"error": 0, "warning": 1, "info": 2}
    for c in sorted(rep["checks"], key=lambda c: (c["ok"], order[c["severity"]])):
        mark = "x" if c["ok"] else " "
        out.append(f"| [{mark}] | {c['severity']} | `{c['id']}` | {c['message'].replace('|', '/')} |")
    if rep["dynamic"]:
        out += ["", "### Dynamic fields", ""] + [f"- `{d['field']}` -> {d['resolved_by'] or '**unresolved**'}"
                                                  for d in rep["dynamic"]]
    return "\n".join(out) + "\n"


def cmd_pyproject_audit(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "pyproject-audit", DEFAULTS)
    repo = args.repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"repository not found: {args.repo}")
    rep = audit(repo)
    print(render_md(rep) if args.format == "md" else json.dumps(rep, indent=2), end="\n" if args.format == "json" else "")
    min_score = float(args.min_score if args.min_score is not None else conf["min_score"])
    if args.strict and (rep["failed"]["error"] or rep["score"] < min_score):
        return 1
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("pyproject-audit", help="audit packaging metadata (pyproject.toml/setup.cfg/setup.py)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, required=True, help="project root holding pyproject.toml/setup.* (read-only)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--strict", action="store_true", help="exit 1 when an error-level check fails")
    p.add_argument("--min-score", type=float, default=None,
                   help="with --strict also exit 1 below this score (0-100; default: config, 0)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_pyproject_audit)
