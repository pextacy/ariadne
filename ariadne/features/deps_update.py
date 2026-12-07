"""Dependency manifest migration: swap the source package for the target in every manifest.

Usage::

    ariadne deps --repo R --spec specs/requests-to-httpx.json          # dry run: JSON report + diff
    ariadne deps --repo R --spec S --format diff                       # only the unified diff
    ariadne deps --repo R --from-pkg requests --to-pkg httpx --to-version ">=0.27"
    ariadne deps --repo R --spec S --strategy add                      # keep requests, add httpx next to it
    ariadne deps --repo R --spec S --check                             # exit 1 while requests is declared
    ariadne deps --repo R --spec S --write                             # really edit the manifests

Manifests searched (see ``_deps_update_scan``): requirements/constraints ``.txt``/``.in`` files,
``pyproject.toml`` (PEP 621 dependencies and optional-dependencies, dependency-groups,
build-system requires, PDM/uv dev dependencies, Poetry tables), ``Pipfile``, ``setup.cfg``,
``setup.py`` (``ast``, never executed) and ``tox.ini`` ``deps``.

Package names: ``--from-pkg``/``--to-pkg`` win; otherwise the most common top-level module of
the spec's ``source_api``/``target_api`` is mapped to its distribution name (``yaml`` ->
``PyYAML``, extendable with ``features["deps"]["module_to_dist"]``). The target version comes
from ``--to-version`` (``0.27`` means ``>=0.27``), else from a ``<to-pkg><specifier>`` pin found
in the spec's rules, else none (the old package's version pin is never carried over).

Strategies: ``replace`` (default) renames the requirement in place, keeping indentation,
quotes, extras (unless ``--drop-extras``), environment markers and comments; when the target
is already declared in the same group the source line is removed instead. ``add`` keeps the
source and declares the target right after it (useful while code still imports both).
Entries that cannot be rewritten safely (hashes, VCS/path sources, line continuations,
sub-tables, escaped literals) are reported with ``action: review`` and left untouched.

Edited TOML is re-parsed with ``tomllib`` and edited ``setup.py`` with ``ast`` before anything
is written; a file that would break is not written. Without ``--write`` nothing changes on disk.
Output text from the repo goes through the guard's secret redaction.
Config: ``features["deps"]`` with the keys in ``DEFAULTS``.
"""
from __future__ import annotations

import argparse
import difflib
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import load_spec_dict as _load_spec

FEATURE = {
    "name": "deps",
    "summary": "migrate dependency manifests (requirements, pyproject, Pipfile, setup.cfg/py, tox.ini) "
               "from the spec's source package to the target; dry-run diff, --write applies",
    "commands": ["deps"],
}

DEFAULTS: dict[str, Any] = {
    "strategy": "replace",        # replace | add
    "keep_extras": True,          # carry [extras] over to the target requirement
    "max_files": 2000,            # stop walking the repo after this many files
    "skip_dirs": [".git", ".hg", ".svn", ".venv", "venv", "env", ".env", "node_modules", "__pycache__",
                  ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist", ".eggs",
                  "site-packages"],
    "module_to_dist": {},         # extra import-name -> distribution-name mappings
}

_MODULE_TO_DIST: dict[str, str] = {
    "yaml": "PyYAML", "bs4": "beautifulsoup4", "PIL": "Pillow", "sklearn": "scikit-learn",
    "cv2": "opencv-python", "dateutil": "python-dateutil", "jwt": "PyJWT", "attr": "attrs",
    "dotenv": "python-dotenv", "magic": "python-magic", "serial": "pyserial", "Crypto": "pycryptodome",
    "OpenSSL": "pyOpenSSL", "google.protobuf": "protobuf", "docx": "python-docx", "pptx": "python-pptx",
    "jose": "python-jose", "multipart": "python-multipart", "MySQLdb": "mysqlclient", "psycopg2": "psycopg2",
    "zmq": "pyzmq", "git": "GitPython", "slugify": "python-slugify", "ldap": "python-ldap",
    "usb": "pyusb", "socks": "PySocks", "fitz": "PyMuPDF", "skimage": "scikit-image",
}
_OP = r"(?:===|~=|==|!=|<=|>=|<|>)"
_VERSION_RE = re.compile(rf"^{_OP}\s*[\w.*+!-]+(?:\s*,\s*{_OP}\s*[\w.*+!-]+)*$")
_BARE_VERSION_RE = re.compile(r"^\d[\w.*+!-]*$")
_STRATEGIES = ("replace", "add")
_TOML_KINDS = ("pyproject", "pipfile")


@dataclass
class Target:
    """What to migrate from and to, and where each name came from."""
    from_pkg: str
    to_pkg: str
    to_version: str           # PEP 440 specifier ("" = unpinned)
    sources: dict[str, str] = field(default_factory=dict)


@dataclass
class Finding:
    """One manifest entry declaring the source package and what is proposed for it."""
    path: str
    line: int
    kind: str
    group: str
    name: str
    action: str               # replace | add | remove | keep | review
    original: str
    proposed: list[str]
    note: str = ""


def _top_module(apis: list[str]) -> str:
    tops = Counter(a.strip().split(".")[0] for a in apis if isinstance(a, str) and a.strip())
    return tops.most_common(1)[0][0] if tops else ""


def module_to_dist(module: str, extra: dict[str, str] | None = None) -> str:
    """Distribution name for an import name (identity when unknown)."""
    table = {**_MODULE_TO_DIST, **(extra or {})}
    return table.get(module, module)


def normalize_version(raw: str | None) -> str:
    """``0.27`` -> ``>=0.27``; a PEP 440 specifier is kept (spaces removed); ``""`` stays unpinned."""
    text = (raw or "").strip()
    if not text:
        return ""
    if _BARE_VERSION_RE.match(text):
        return f">={text}"
    compact = re.sub(r"\s+", "", text)
    if not _VERSION_RE.match(compact):
        raise ValueError(f"--to-version {raw!r} is not a PEP 440 specifier (e.g. '>=0.27' or '0.27')")
    return compact


def version_from_rules(spec: dict[str, Any], to_pkg: str) -> str:
    """A ``<to_pkg><specifier>`` pin written in any of the spec's rule replacements."""
    pat = re.compile(rf"(?<![A-Za-z_.-]){re.escape(to_pkg)}\s*({_OP}\s*[\w.*+!-]+(?:\s*,\s*{_OP}\s*[\w.*+!-]+)*)",
                     re.I)
    for rule in spec.get("rules") or []:
        m = pat.search(str((rule or {}).get("replace", "")))
        if m:
            return re.sub(r"\s+", "", m.group(1))
    return ""


def resolve_target(spec: dict[str, Any] | None, from_pkg: str | None, to_pkg: str | None,
                   to_version: str | None, extra_map: dict[str, str] | None = None) -> Target:
    """Work out source/target distribution names and the target version."""
    spec = spec or {}
    sources: dict[str, str] = {}
    names: dict[str, str] = {}
    for role, cli_value, apis in (("from_pkg", from_pkg, spec.get("source_api")),
                                  ("to_pkg", to_pkg, spec.get("target_api"))):
        if cli_value:
            names[role], sources[role] = cli_value.strip(), "cli"
            continue
        module = _top_module(list(apis or []))
        if not module:
            flag = role.replace("_", "-")
            raise ValueError(f"cannot derive {role}: give --{flag} or a --spec with "
                             f"{'source_api' if role == 'from_pkg' else 'target_api'}")
        names[role], sources[role] = module_to_dist(module, extra_map), f"spec:{module}"
    from ariadne.features._deps_update_scan import canonical

    if canonical(names["from_pkg"]) == canonical(names["to_pkg"]):
        raise ValueError(f"source and target package are the same: {names['from_pkg']!r}")
    version, sources["to_version"] = normalize_version(to_version), "cli"
    if not version:
        version, sources["to_version"] = version_from_rules(spec, names["to_pkg"]), "spec-rule"
    if not version:
        sources["to_version"] = "none"
    return Target(names["from_pkg"], names["to_pkg"], version, sources)


def find_manifests(repo: Path, opts: dict[str, Any], only: list[str] | None = None) -> list[tuple[str, str]]:
    """(repo-relative path, kind) of every dependency manifest, sorted."""
    from ariadne.features._deps_update_scan import manifest_kind

    if only:
        out = []
        for rel in only:
            path = (repo / rel).resolve()
            if not path.is_file() or not path.is_relative_to(repo):
                raise ValueError(f"--file {rel!r} is not a file inside the repo")
            kind = manifest_kind(path.name) or ("requirements" if path.suffix in (".txt", ".in") else None)
            if kind is None:
                raise ValueError(f"--file {rel!r} is not a supported dependency manifest")
            out.append((path.relative_to(repo).as_posix(), kind))
        return sorted(set(out))
    skip, limit, seen = set(opts["skip_dirs"]), int(opts["max_files"]), 0
    found: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in skip and not d.endswith(".egg-info"))
        for name in sorted(files):
            if (Path(root) / name).is_symlink():   # its content may live outside the repo
                continue
            seen += 1
            if seen > limit:
                return sorted(found)
            rel = (Path(root) / name).relative_to(repo).as_posix()
            kind = manifest_kind(rel)
            if kind:
                found.append((rel, kind))
    return sorted(found)


@dataclass
class _FilePlan:
    rel: str
    kind: str
    lines: list[str]                                   # with line endings
    findings: list[Finding] = field(default_factory=list)
    subs: dict[int, list[tuple[int, int, str]]] = field(default_factory=dict)
    inserts: dict[int, list[str]] = field(default_factory=dict)
    deletes: set[int] = field(default_factory=set)

    def new_text(self) -> str:
        eol = "\r\n" if any(line.endswith("\r\n") for line in self.lines) else "\n"
        out: list[str] = []
        for no, raw in enumerate(self.lines, 1):
            body = raw.rstrip("\r\n")
            ending = raw[len(body):]
            for start, end, text in sorted(self.subs.get(no, []), reverse=True):
                body = body[:start] + text + body[end:]
            if no not in self.deletes:
                out.append(body + (ending or (eol if no in self.inserts else "")))
            for k, extra in enumerate(self.inserts.get(no, [])):
                last = k == len(self.inserts[no]) - 1
                out.append(extra + (ending if last else eol))
        return "".join(out)


def _requirement_text(text: str, target: Target, keep_extras: bool) -> tuple[str, str]:
    """The target requirement built from a source requirement, plus a note on anything dropped."""
    from ariadne.features._deps_update_scan import parse_requirement

    req = parse_requirement(text)
    if req is None:
        raise ValueError(f"not a requirement: {text!r}")
    notes = []
    if req.url:
        notes.append("direct URL reference of the old package dropped")
    if req.extras and not keep_extras:
        notes.append(f"extras {req.extras} dropped")
    extras = req.extras if keep_extras else ""
    if req.spec and not target.to_version:
        notes.append(f"old pin {req.spec!r} not carried over")
    return f"{target.to_pkg}{extras}{target.to_version}{req.marker}", "; ".join(notes)


def _plan_entry(fp: _FilePlan, entry: Any, target: Target, strategy: str, keep_extras: bool,
                target_groups: set[str], added: set[str]) -> Finding:
    line = fp.lines[entry.line - 1].rstrip("\r\n")
    finding = Finding(entry.path, entry.line, entry.kind, entry.group, entry.name, "review", line.strip(), [],
                      entry.note)
    if entry.style == "review":
        return finding
    present = entry.group in target_groups or entry.group in added
    if strategy == "add" and present:
        finding.action, finding.note = "keep", f"{target.to_pkg} already declared in {entry.group}"
        return finding
    if strategy == "replace" and present:
        if not entry.alone:
            finding.note = f"{target.to_pkg} already declared in {entry.group}; remove this item by hand"
            return finding
        fp.deletes.add(entry.line)
        finding.action, finding.note = "remove", f"{target.to_pkg} already declared in {entry.group}"
        return finding
    if entry.style == "key":
        return _plan_key(fp, entry, finding, line, target, strategy, added)
    return _plan_pep508(fp, entry, finding, line, target, strategy, keep_extras, added)


def _plan_key(fp: _FilePlan, entry: Any, finding: Finding, line: str, target: Target, strategy: str,
              added: set[str]) -> Finding:
    version = target.to_version or "*"
    if strategy == "add":
        indent = line[:len(line) - len(line.lstrip())]
        new = f'{indent}{target.to_pkg} = "{version}"'
        fp.inserts.setdefault(entry.line, []).append(new)
        added.add(entry.group)
        finding.action, finding.proposed = "add", [line.strip(), new.strip()]
        return finding
    subs = [(entry.start, entry.end, target.to_pkg)]
    if entry.value_start >= 0:
        subs.append((entry.value_start, entry.value_end, version))
    fp.subs.setdefault(entry.line, []).extend(subs)
    new = line
    for start, end, text in sorted(subs, reverse=True):
        new = new[:start] + text + new[end:]
    finding.action, finding.proposed = "replace", [new.strip()]
    return finding


def _plan_pep508(fp: _FilePlan, entry: Any, finding: Finding, line: str, target: Target, strategy: str,
                 keep_extras: bool, added: set[str]) -> Finding:
    new_req, finding.note = _requirement_text(entry.text, target, keep_extras)
    if strategy == "replace":
        fp.subs.setdefault(entry.line, []).append((entry.start, entry.end, new_req))
        finding.action, finding.proposed = "replace", [(line[:entry.start] + new_req + line[entry.end:]).strip()]
        return finding
    q = entry.quote
    if entry.alone:
        prefix = line[:entry.start]
        if entry.kind in ("setup.cfg", "tox.ini") and not line[:1].isspace():
            prefix = "    "  # the source sits on the `key = value` line: continue the value below it
        tail = line[entry.end + len(q):].split("#", 1)[0].strip() if q else ""
        new_line = f"{prefix}{new_req}{q}{tail}"
        fp.inserts.setdefault(entry.line, []).append(new_line)
        finding.proposed = [line.strip(), new_line.strip()]
    else:
        insert_at = entry.end + len(q)
        fp.subs.setdefault(entry.line, []).append((insert_at, insert_at, f", {q}{new_req}{q}"))
        finding.proposed = [(line[:insert_at] + f", {q}{new_req}{q}" + line[insert_at:]).strip()]
    added.add(entry.group)
    finding.action = "add"
    return finding


def _validate(kind: str, text: str) -> str:
    """Error message when an edited manifest no longer parses ("" when it is fine)."""
    import ast
    import tomllib

    try:
        if kind in _TOML_KINDS:
            tomllib.loads(text)
        elif kind == "setup.py":
            ast.parse(text)
    except (tomllib.TOMLDecodeError, SyntaxError, ValueError) as e:
        return f"edit would break {kind}: {e}"
    return ""


def plan_file(repo: Path, rel: str, kind: str, target: Target, strategy: str,
              keep_extras: bool) -> tuple[_FilePlan, dict[str, Any]]:
    """Scan one manifest and plan its edits; also returns related/unlocated/error info."""
    import tomllib

    from ariadne.features._deps_update_scan import canonical, scan, toml_declared

    text = (repo / rel).read_bytes().decode("utf-8", errors="replace")
    fp = _FilePlan(rel, kind, text.splitlines(keepends=True))
    info: dict[str, Any] = {"related": [], "unlocated": [], "error": ""}
    try:
        entries = scan(rel, kind, text)
    except (ValueError, SyntaxError, tomllib.TOMLDecodeError) as e:
        info["error"] = f"{type(e).__name__}: {e}"
        return fp, info
    src, dst = canonical(target.from_pkg), canonical(target.to_pkg)
    target_groups = {e.group for e in entries if canonical(e.name) == dst}
    added: set[str] = set()
    for entry in entries:
        name = canonical(entry.name)
        if name == src:
            fp.findings.append(_plan_entry(fp, entry, target, strategy, keep_extras, target_groups, added))
        elif src in name.split("-") and name != dst:
            info["related"].append({"path": rel, "line": entry.line, "name": entry.name, "group": entry.group})
    if kind in _TOML_KINDS:
        located = {(f.group, canonical(f.name)) for f in fp.findings}
        for group, names in toml_declared(kind, tomllib.loads(text)).items():
            if any(canonical(n) == src for n in names) and (group, src) not in located:
                info["unlocated"].append({"path": rel, "group": group,
                                          "note": f"{target.from_pkg} declared here but its line was not found"})
    error = _validate(kind, fp.new_text()) if (fp.subs or fp.inserts or fp.deletes) else ""
    if error:
        _abandon(fp, error)
    return fp, info


def _abandon(fp: _FilePlan, error: str) -> None:
    fp.subs.clear()
    fp.inserts.clear()
    fp.deletes.clear()
    for f in fp.findings:
        if f.action != "keep":
            f.action, f.proposed, f.note = "review", [], error


def run(repo: Path, target: Target, *, strategy: str = "replace", keep_extras: bool = True, write: bool = False,
        opts: dict[str, Any] | None = None, only: list[str] | None = None) -> dict[str, Any]:
    """Scan, plan and (with ``write``) apply; returns the JSON-ready report."""
    from ariadne.guard.policy import redact

    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(_STRATEGIES)}, got {strategy!r}")
    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"--repo {repo} is not a directory")
    options = {**DEFAULTS, **(opts or {})}
    manifests = find_manifests(repo, options, only)
    findings: list[Finding] = []
    related: list[dict[str, Any]] = []
    unlocated: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    diffs: list[str] = []
    changed: dict[str, str] = {}
    for rel, kind in manifests:
        fp, info = plan_file(repo, rel, kind, target, strategy, keep_extras)
        findings.extend(fp.findings)
        related.extend(info["related"])
        unlocated.extend(info["unlocated"])
        if info["error"]:
            errors.append({"path": rel, "error": redact(info["error"])})
        old, new = "".join(fp.lines), fp.new_text()
        if new != old:
            changed[rel] = new
            diffs.append("".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                                      f"a/{rel}", f"b/{rel}")))
    written = _write(repo, changed) if write else []
    actions = Counter(f.action for f in findings)
    return {
        "repo": str(repo),
        "from_pkg": target.from_pkg,
        "to_pkg": target.to_pkg,
        "to_version": target.to_version,
        "resolved_from": target.sources,
        "strategy": strategy,
        "dry_run": not write,
        "manifests": [{"path": rel, "kind": kind} for rel, kind in manifests],
        "summary": {"manifests": len(manifests), "declarations": len(findings), "files_changed": len(changed),
                    **{a: actions.get(a, 0) for a in ("replace", "add", "remove", "keep", "review")}},
        "findings": [_redacted(f) for f in findings],
        "related": related,
        "unlocated": unlocated,
        "errors": errors,
        "changed_files": sorted(changed),
        "written": written,
        "diff": redact("".join(diffs)),
    }


def _redacted(f: Finding) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    return {"path": f.path, "line": f.line, "kind": f.kind, "group": f.group, "name": f.name, "action": f.action,
            "original": redact(f.original), "proposed": [redact(p) for p in f.proposed], "note": redact(f.note)}


def _write(repo: Path, changed: dict[str, str]) -> list[str]:
    """Atomically replace each changed manifest, keeping its file mode."""
    written = []
    for rel, text in sorted(changed.items()):
        path = repo / rel
        if path.is_symlink():
            raise ValueError(f"refusing to write {rel}: it is a symlink")
        # A fresh O_EXCL temp file: a fixed name could be a planted symlink pointing outside the repo.
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".ariadne-deps.tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(text.encode("utf-8"))
            os.chmod(tmp_name, path.stat().st_mode & 0o7777)
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        written.append(rel)
    return written


def cmd_deps(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    spec = _load_spec(args.spec)
    if spec is None and not (args.from_pkg and args.to_pkg):
        raise ValueError("give --spec, or both --from-pkg and --to-pkg")
    target = resolve_target(spec, args.from_pkg, args.to_pkg, args.to_version, opts.get("module_to_dist") or {})
    keep_extras = bool(opts["keep_extras"]) and not args.drop_extras
    report = run(args.repo, target, strategy=args.strategy or opts["strategy"], keep_extras=keep_extras,
                 write=args.write, opts=opts, only=args.file)
    if args.format == "diff":
        print(report["diff"], end="")
    else:
        _emit(report)
    if report["errors"]:
        return 1
    pending = report["summary"]["replace"] + report["summary"]["review"] + report["summary"]["remove"]
    return 1 if args.check and not args.write and pending else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("deps", help="migrate dependency manifests from the source package to the target "
                                    "(dry run shows a diff; --write applies)")
    _common(p, repo=True, spec=False)
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (derives the package names)")
    p.add_argument("--from-pkg", default=None, help="source distribution name (default: from spec source_api)")
    p.add_argument("--to-pkg", default=None, help="target distribution name (default: from spec target_api)")
    p.add_argument("--to-version", default=None,
                   help="target specifier, e.g. '>=0.27' or '0.27' (default: a pin found in the spec rules)")
    p.add_argument("--strategy", choices=_STRATEGIES, default=None,
                   help="replace the source (default) or add the target next to it")
    p.add_argument("--drop-extras", action="store_true", help="do not carry [extras] over to the target")
    p.add_argument("--file", action="append", metavar="PATH",
                   help="only this repo-relative manifest (repeatable; default: search the repo)")
    p.add_argument("--format", choices=("json", "diff"), default="json", help="output format (default json)")
    p.add_argument("--check", action="store_true",
                   help="exit 1 when the source package is still declared (CI gate)")
    p.add_argument("--write", "--yes", dest="write", action="store_true",
                   help="apply the edits (default: dry run)")
    p.set_defaults(func=cmd_deps)
