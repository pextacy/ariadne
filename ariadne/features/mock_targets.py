"""Mock targets: every string a test patches, checked against the repo, and against a migration spec.

Usage::

    ariadne mock-targets --repo path/to/clone                                  # JSON on stdout
    ariadne mock-targets --repo . --format md --out /tmp/mocks.md
    ariadne mock-targets --repo . --spec specs/requests-to-httpx.json --strict # gate before migrating

Collected statically (``ast``) from the test files and conftest.py files:

* ``mock.patch("a.b.c")`` / ``patch(...)`` / ``unittest.mock.patch`` / ``mocker.patch`` (decorator,
  context manager or ``.start()``), ``patch.dict("os.environ")``, ``patch.multiple("mod", a=...)``;
* ``patch.object(obj, "attr")`` / ``mocker.patch.object``: ``obj`` is resolved through the file's imports;
* ``monkeypatch.setattr("a.b.c", value)`` and ``monkeypatch.setattr(obj, "name", value)``, ``delattr``.

Targets built from module-level string constants (``MOD = "pkg.api"``; ``patch(f"{MOD}.x")``,
``MOD + ".x"``) are expanded; anything else is ``dynamic``.

Each target is resolved against the repo's modules (packages found via ``__init__.py``, src layouts
and top-level modules), longest module prefix first. Statuses:

* ``ok``                 the module exists and defines (def/class/assignment) or imports the attribute;
                         for ``Class.attr`` the class body is checked too;
* ``unverified``         found the module but cannot tell (star import, module ``__getattr__``,
                         an attribute of an instance or of an inherited class);
* ``missing_attribute``  the module exists but has no such name: the patch raises ``AttributeError``;
* ``missing_module``     the top package is in the repo but the submodule is not;
* ``stdlib`` / ``external``  the target lives outside the repo; ``dynamic``  not a literal string.

``via_import`` tells when the patched name is an import inside the module (``pkg.api.requests``
patches the ``requests`` module as seen by ``pkg.api``) and ``effective`` is the real object patched.
``binds_elsewhere`` lists repo modules that ``from X import name`` an external target, where patching
``X.name`` has no effect (patch where it is used).

With ``--spec``, every effective target equal to, inside, or containing a spec ``source_api`` name is
flagged: ``breaks`` (the patch will fail or patch nothing after the migration) with the suggested new
target, e.g. ``pkg.api.requests`` -> ``pkg.api.httpx``, ``requests.get`` -> ``httpx.get``; a
``from requests import get`` binding keeps its name, so it is reported as a behaviour change instead.

Exit codes: 0 ok; 1 with ``--strict`` when a target is missing or breaks under the spec; 2 bad input.

Config (``features.mock-targets``, optional): ``test_patterns``, ``monkeypatch_names``
(receivers treated as monkeypatch, default monkeypatch/mp).
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features import _test_inventory_common as tc
from ariadne.features._init_project_detect import iter_py_files

FEATURE = {
    "name": "mock-targets",
    "summary": "resolve mock.patch/patch.object/mocker/monkeypatch targets against the repo (missing modules/"
               "attributes) and flag patches of spec source APIs with the rewritten target",
    "commands": ["mock-targets"],
}

DEFAULTS: dict[str, Any] = {"test_patterns": list(tc.TEST_PATTERNS), "monkeypatch_names": ["monkeypatch", "mp"]}
FORMATS = tc.FORMATS_BASIC
MOCK_ROOTS = ("unittest.mock", "mock", "asynctest", "pytest_mock")
PROBLEM_STATUSES = ("missing_attribute", "missing_module")


@dataclass
class ModInfo:
    name: str
    path: Path
    defs: dict[str, str] = field(default_factory=dict)          # name -> def|class|assign
    imports: dict[str, tuple[str, str]] = field(default_factory=dict)   # local -> (fq name, import|from)
    classes: dict[str, tuple[set[str], bool]] = field(default_factory=dict)  # name -> (members, has bases)
    star: bool = False
    getattr_hook: bool = False
    parsed: bool = False


def module_name(repo: Path, path: Path) -> str:
    """Dotted import name of ``path``, following ``__init__.py`` packages up (so src layouts work)."""
    parts = [path.stem] if path.name != "__init__.py" else []
    d = path.parent
    while (d / "__init__.py").is_file() and d != repo:
        parts.insert(0, d.name)
        d = d.parent
    return ".".join(parts)


class ModuleIndex:
    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.mods: dict[str, ModInfo] = {}
        for path in iter_py_files(repo):
            name = module_name(repo, path)
            if name and name not in self.mods:
                self.mods[name] = ModInfo(name, path)
        self.top_packages = {n.split(".")[0] for n in self.mods}

    def get(self, name: str) -> ModInfo | None:
        info = self.mods.get(name)
        if info is not None and not info.parsed:
            self._parse(info)
        return info

    def _parse(self, info: ModInfo) -> None:
        info.parsed = True
        try:
            tree = ast.parse(info.path.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError, OSError):
            info.star = True  # cannot tell: treat as unverified
            return

        def scan(body: list[ast.stmt]) -> None:
            for s in body:
                if isinstance(s, tc.FuncDef):
                    info.defs[s.name] = "def"
                    if s.name == "__getattr__":
                        info.getattr_hook = True
                elif isinstance(s, ast.ClassDef):
                    info.defs[s.name] = "class"
                    members: set[str] = set()
                    for c in s.body:
                        if isinstance(c, (tc.FuncDef + (ast.ClassDef,))):
                            members.add(c.name)
                        elif isinstance(c, ast.Assign):
                            members |= {n.id for t in c.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
                        elif isinstance(c, ast.AnnAssign) and isinstance(c.target, ast.Name):
                            members.add(c.target.id)
                    has_bases = any((tc.dotted(b) or "?") != "object" for b in s.bases)
                    info.classes[s.name] = (members, has_bases)
                elif isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    targets = s.targets if isinstance(s, ast.Assign) else [s.target]
                    for t in targets:
                        for n in ast.walk(t):
                            if isinstance(n, ast.Name):
                                info.defs.setdefault(n.id, "assign")
                elif isinstance(s, ast.Import):
                    for a in s.names:
                        if a.asname:
                            info.imports[a.asname] = (a.name, "import_as")
                        else:
                            root = a.name.split(".")[0]
                            info.imports.setdefault(root, (root, "import"))
                elif isinstance(s, ast.ImportFrom):
                    base = s.module or ""
                    if s.level:
                        pkg = info.name.split(".")
                        pkg = pkg[:len(pkg) - s.level + (1 if info.path.name == "__init__.py" else 0)]
                        base = ".".join(pkg + ([base] if base else []))
                    for a in s.names:
                        if a.name == "*":
                            info.star = True
                        else:
                            info.imports[a.asname or a.name] = (f"{base}.{a.name}" if base else a.name, "from")
                elif isinstance(s, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                    for block in ("body", "orelse", "finalbody"):
                        scan(getattr(s, block, []) or [])
                    for h in getattr(s, "handlers", []) or []:
                        scan(h.body)

        scan(tree.body)

    def from_import_sites(self, test_paths: set[Path]) -> dict[str, list[str]]:
        """fq name -> repo modules (tests excluded) that ``from X import name`` it."""
        out: dict[str, list[str]] = defaultdict(list)
        for name in list(self.mods):
            info = self.get(name)
            if info is None or info.path.resolve() in test_paths:
                continue
            for fq, kind in info.imports.values():
                if kind == "from":
                    out[fq].append(name)
        return out


def resolve_target(index: ModuleIndex, target: str) -> dict[str, Any]:
    parts = target.split(".")
    if not all(p.isidentifier() for p in parts):
        return {"status": "dynamic", "detail": "not a dotted name"}
    for i in range(len(parts), 0, -1):
        info = index.get(".".join(parts[:i]))
        if info is None:
            continue
        rest = parts[i:]
        res: dict[str, Any] = {"module": info.name, "module_path": tc.rel_path(index.repo, info.path)}
        if not rest:
            return {**res, "status": "ok", "detail": "module"}
        head = rest[0]
        if head in info.imports:
            fq, kind = info.imports[head]
            return {**res, "status": "ok", "detail": f"imported name ({kind})", "via_import":
                    {"local": head, "imports": fq, "kind": kind},
                    "effective": ".".join([fq] + rest[1:])}
        kind = info.defs.get(head)
        if kind is None and ".".join(parts[:i + 1]) in index.mods:
            return {**res, "status": "ok", "detail": "submodule"}
        if kind is None:
            if info.star or info.getattr_hook:
                return {**res, "status": "unverified", "detail": "star import or module __getattr__"}
            if info.path.name == "__init__.py" and len(rest) > 1:
                return {**res, "status": "missing_module", "detail": f"no module {info.name}.{head} in the repo"}
            return {**res, "status": "missing_attribute", "detail": f"{info.name} defines or imports no {head!r}"}
        if kind == "class" and len(rest) > 1:
            members, has_bases = info.classes[head]
            if rest[1] in members:
                return {**res, "status": "ok", "detail": f"class attribute {head}.{rest[1]}"}
            if has_bases:
                return {**res, "status": "unverified", "detail": f"{head}.{rest[1]} may be inherited"}
            return {**res, "status": "missing_attribute", "detail": f"class {head} has no {rest[1]!r}"}
        if len(rest) > 1:
            return {**res, "status": "unverified", "detail": f"attribute of {head} (a {kind})"}
        return {**res, "status": "ok", "detail": kind}
    top = parts[0]
    if top in index.top_packages:
        return {"status": "missing_module", "detail": f"no module {'.'.join(parts[:2])} in the repo"}
    if top in sys.stdlib_module_names or top in sys.builtin_module_names or top == "builtins":
        return {"status": "stdlib", "detail": "standard library", "effective": target}
    return {"status": "external", "detail": "third-party (not in the repo)", "effective": target}


def _string_constants(tree: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for s in tree.body:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
            v = _static_str(s.value, out)
            if v is not None:
                out[s.targets[0].id] = v
    return out


def _static_str(node: ast.AST | None, consts: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    if isinstance(node, ast.JoinedStr):
        out = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                out.append(str(v.value))
            elif isinstance(v, ast.FormattedValue) and v.format_spec is None and \
                    (s := _static_str(v.value, consts)) is not None:
                out.append(s)
            else:
                return None
        return "".join(out)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _static_str(node.left, consts), _static_str(node.right, consts)
        return a + b if a is not None and b is not None else None
    return None


def _patch_api(call: ast.Call, bindings: dict[str, str], mp_names: set[str]) -> str | None:
    raw = tc.call_name(call) or ""
    parts = raw.split(".")
    if not parts or not parts[0]:
        return None
    if parts[0] in mp_names and len(parts) == 2 and parts[1] in ("setattr", "delattr"):
        return "monkeypatch." + parts[1]
    full = tc.resolve_name(raw, bindings) or ""
    for suffix in ("patch.object", "patch.dict", "patch.multiple", "patch"):
        if full == suffix or full.endswith("." + suffix):
            head = full[: -len(suffix)].rstrip(".")
            if head in MOCK_ROOTS or "mocker" in parts[0] or head.endswith("mock"):
                return "mocker." + suffix if "mocker" in parts[0] else suffix
            if not head and raw == "patch" and bindings.get("patch", "").endswith("mock.patch"):
                return suffix
    return None


def collect(suite: tc.Suite, mp_names: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in suite.conftests + suite.test_files:
        tree = suite.tree(path)
        if tree is None:
            continue
        bindings = tc.import_bindings(tree)
        consts = _string_constants(tree)
        src = suite.source(path)
        local_names = {s.name for s in tree.body if isinstance(s, (ast.ClassDef,) + tc.FuncDef)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            api = _patch_api(node, bindings, mp_names)
            if api is None:
                continue
            base = {"file": suite.rel(path), "line": node.lineno, "api": api, "code": tc.segment(src, node, 120)}
            args = node.args
            targets: list[str | None] = []
            if api.endswith("patch.object") or (api.startswith("monkeypatch.") and len(args) >= 2
                                                 and tc.str_const(args[0]) is None):
                obj = tc.dotted(args[0]) if args else None
                attr = _static_str(args[1], consts) if len(args) > 1 else None
                if obj and attr and obj.split(".")[0] in local_names and obj.split(".")[0] not in bindings:
                    owner = module_name(suite.repo, path)
                    targets.append(f"{owner}.{obj}.{attr}" if owner else None)
                elif obj and attr and obj.split(".")[0] not in ("self", "cls"):
                    targets.append(f"{tc.resolve_name(obj, bindings)}.{attr}")
                else:
                    targets.append(None)
            elif api.endswith("patch.multiple"):
                mod = _static_str(args[0], consts) if args else None
                kws = [k.arg for k in node.keywords if k.arg]
                targets += [f"{mod}.{k}" if mod else None for k in kws] or [mod]
            else:
                targets.append(_static_str(args[0] if args else tc.kwarg(node, "target"), consts))
            for t in targets:
                rows.append({**base, "target": t})
    return rows


def spec_map(source_api: list[str], target_api: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    pairs: dict[str, str] = {}
    roots: dict[str, Counter[str]] = defaultdict(Counter)
    for s, t in zip(source_api, target_api):
        pairs.setdefault(s, t)
        roots[s.split(".")[0]][t.split(".")[0]] += 1
    for s in source_api[len(target_api):]:
        roots.setdefault(s.split(".")[0], Counter())
    return pairs, {r: (c.most_common(1)[0][0] if c else "") for r, c in roots.items()}


def rewrite(name: str, pairs: dict[str, str], roots: dict[str, str]) -> tuple[str | None, str | None]:
    """(matching source api, rewritten name) for ``name``, or (None, None) when it is not a source API."""
    best = max((s for s in pairs if name == s or name.startswith(s + ".")), key=len, default=None)
    if best is not None:
        return best, pairs[best] + name[len(best):]
    inner = sorted(s for s in pairs if s.startswith(name + "."))
    root = name.split(".")[0]
    if inner or (name == root and root in roots):
        new_root = roots.get(root) or None
        return (inner[0] if inner else root), (new_root + name[len(root):] if new_root else None)
    return None, None


def spec_check(row: dict[str, Any], pairs: dict[str, str], roots: dict[str, str]) -> dict[str, Any] | None:
    eff = row.get("effective") or (row["target"] if row["status"] in ("stdlib", "external") else None)
    if not eff:
        return None
    source, new_eff = rewrite(eff, pairs, roots)
    if source is None:
        return None
    via = row.get("via_import")
    if via is None:
        return {"source_api": source, "suggestion": new_eff, "breaks": True,
                "reason": "patches the source API directly; migrated code will no longer use it"}
    module, local, fq = row["module"], via["local"], via["imports"]
    rest = row["target"].split(".")[len(module.split(".")) + 1:]
    _, new_fq = rewrite(fq, pairs, roots)
    if new_fq is None:
        return {"source_api": source, "suggestion": None, "breaks": True,
                "reason": "no target API maps this source API; rewrite by hand"}
    if via["kind"] == "import":
        new_local = new_fq.split(".")[0]
    elif via["kind"] == "from":
        new_local = new_fq.split(".")[-1] if local == fq.split(".")[-1] else local
    else:
        new_local = local
    suggestion = ".".join([module, new_local] + rest)
    if suggestion == row["target"]:
        return {"source_api": source, "suggestion": suggestion, "breaks": False,
                "reason": "binding keeps its name, but the mocked object's behaviour (return types, exceptions) "
                          "changes; review the mock's configuration"}
    return {"source_api": source, "suggestion": suggestion, "breaks": True,
            "reason": f"{module} will no longer bind {local!r} after the migration (AttributeError on patch)"}


def analyse(suite: tc.Suite, conf: dict[str, Any], spec: Any = None) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    index = ModuleIndex(suite.repo)
    rows = collect(suite, set(conf.get("monkeypatch_names") or []))
    pairs, roots = spec_map(list(spec.source_api), list(spec.target_api)) if spec is not None else ({}, {})
    binds: dict[str, list[str]] | None = None
    for row in rows:
        target = row["target"]
        if target is None:
            row.update({"status": "dynamic", "detail": "target is not a static string"})
            continue
        row.update(resolve_target(index, target))
        if row["status"] in ("stdlib", "external"):
            if binds is None:
                binds = index.from_import_sites({p.resolve() for p in suite.test_files + suite.conftests})
            if binds.get(target):
                row["binds_elsewhere"] = sorted(binds[target])
        if spec is not None and (sc := spec_check(row, pairs, roots)):
            row["spec"] = sc
        for key in ("target", "code", "effective", "detail"):
            if row.get(key):
                row[key] = redact(row[key])
    rows.sort(key=lambda r: (r["file"], r["line"]))
    statuses = Counter(r["status"] for r in rows)
    unique: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = r["target"] or "<dynamic>"
        u = unique.setdefault(key, {"target": key, "status": r["status"], "uses": 0, "files": set(),
                                    "breaks": bool((r.get("spec") or {}).get("breaks")),
                                    "suggestion": (r.get("spec") or {}).get("suggestion")})
        u["uses"] += 1
        u["files"].add(r["file"])
    breaking = [r for r in rows if (r.get("spec") or {}).get("breaks")]
    return {**tc.suite_header(suite), "spec": getattr(spec, "id", None),
            "totals": {"patches": len(rows), "unique_targets": len(unique), "by_status": dict(statuses.most_common()),
                       "by_api": dict(Counter(r["api"] for r in rows).most_common()),
                       "problems": sum(statuses[s] for s in PROBLEM_STATUSES),
                       "spec_matches": sum(1 for r in rows if r.get("spec")), "spec_breaks": len(breaking)},
            "targets": sorted(({**u, "files": sorted(u["files"])} for u in unique.values()),
                              key=lambda u: (-u["uses"], u["target"])),
            "patches": rows, "parse_errors": dict(suite.parse_errors)}


def render_md(rep: dict[str, Any]) -> str:
    t = rep["totals"]
    out = ["## Mock targets", "", f"**{t['patches']} patches** of {t['unique_targets']} targets; "
           f"{t['problems']} broken" + (f"; spec `{tc.md_cell(rep['spec'])}`: {t['spec_matches']} touch source APIs, "
                                         f"{t['spec_breaks']} will break" if rep["spec"] else "") + ".", "",
           "| Status | Count |", "|---|--:|"] + [f"| {s} | {n} |" for s, n in t["by_status"].items()]
    out += ["", "### Targets", "", "| Target | Status | Uses | Files | Spec |", "|---|---|--:|---|---|"]
    for u in rep["targets"]:
        spec = (f"breaks -> `{tc.md_cell(u['suggestion'])}`" if u["breaks"] else
                (f"review (`{tc.md_cell(u['suggestion'])}`)" if u["suggestion"] else "-"))
        out.append(f"| `{tc.md_cell(u['target'])}` | {u['status']} | {u['uses']} | "
                   f"{', '.join('`' + tc.md_cell(f) + '`' for f in u['files'][:3])}"
                   f"{' ...' if len(u['files']) > 3 else ''} | {spec} |")
    bad = [r for r in rep["patches"] if r["status"] in PROBLEM_STATUSES or (r.get("spec") or {}).get("breaks")]
    if bad:
        out += ["", "### Needs attention", ""]
        for r in bad:
            why = r["detail"] if r["status"] in PROBLEM_STATUSES else r["spec"]["reason"]
            out.append(f"- `{tc.md_cell(r['file'])}:{r['line']}` `{tc.md_cell(r['target'])}`: {tc.md_cell(why)}"
                       + (f" -> `{tc.md_cell(r['spec']['suggestion'])}`" if (r.get("spec") or {}).get("suggestion")
                          else ""))
    return "\n".join(out) + "\n"


def cmd_mock_targets(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.pipeline import load_spec

    conf = feature_config(_config(args), "mock-targets", DEFAULTS)
    spec = load_spec(args.spec) if args.spec else None
    suite = tc.discover(args.repo, args.tests, conf["test_patterns"])
    rep = analyse(suite, conf, spec)
    rendered = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2, default=str) + "\n"
    tc.emit(args, rendered, {"totals": rep["totals"]})
    return 1 if args.strict and (rep["totals"]["problems"] or rep["totals"]["spec_breaks"]) else 0


def register(sub: Any) -> None:
    p = sub.add_parser("mock-targets", help="resolve mock.patch/monkeypatch targets; flag ones a spec migration breaks",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_args(p, FORMATS)
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON whose source_api patches will break")
    p.add_argument("--strict", action="store_true", help="exit 1 on missing targets or spec-breaking patches")
    p.set_defaults(func=cmd_mock_targets)
