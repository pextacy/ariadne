"""Requirements diff: compare dependency sets between two manifests, or between manifest kinds in one repo.

Usage::

    ariadne requirements-diff --old old/requirements.txt --new requirements.txt      # two files
    ariadne requirements-diff --old pyproject.toml#dependencies --new setup.cfg      # pick a group with #
    ariadne requirements-diff --repo workspace/targets/simple-salesforce             # every manifest vs the base
    ariadne requirements-diff --repo REPO --base requirements.txt --format md
    ariadne requirements-diff --old A --new B --check                                # exit 1 on any difference

Understood manifests (parsed, never executed):

* ``requirements*.txt`` / ``requirements/*.txt`` / ``*.in``: one requirement per line, ``\\``
  continuations, ``-r``/``--requirement`` includes (relative, cycle-safe); options such as ``-e``,
  ``-c``, ``--index-url`` and local paths are skipped and listed;
* ``pyproject.toml``: ``[project] dependencies`` (group ``dependencies``), ``optional-dependencies``
  (``extra:<name>``), PEP 735 ``[dependency-groups]`` (``group:<name>``) and
  ``[tool.poetry.*dependencies]`` (``poetry`` / ``poetry:<group>``);
* ``setup.cfg``: ``[options] install_requires`` and ``[options.extras_require]``;
* ``setup.py``: literal ``install_requires`` / ``extras_require`` keywords of ``setup()`` (AST);
* ``Pipfile``: ``[packages]`` and ``[dev-packages]``;
* ``tox.ini``: ``deps`` of every ``[testenv*]`` (``tox:<env>``; factor prefixes stripped,
  ``{...}`` substitutions and ``.[extra]`` self-installs skipped).

Names are compared by their PEP 503 normalised form (``Foo_Bar`` == ``foo-bar``); specifier
clauses are compared order-insensitively, extras as sets and markers whitespace/quote-insensitively.
For each package the diff says ``added``, ``removed`` or ``changed`` (with which of specifier,
extras, marker or URL changed). A ``#group`` suffix restricts a file to one group; otherwise all of
its groups are merged (``--group`` filters both sides, repeatable).

In ``--repo`` mode every manifest source is compared with the base (default: the first of
pyproject ``dependencies``, setup.cfg/setup.py ``install_requires``, ``requirements.txt``) and a
package x source matrix is included. Read-only. Exit 1 only with ``--check`` when a difference
exists. Config (``features.requirements-diff``, optional): ``max_include_depth``.
"""
from __future__ import annotations

import argparse
import ast
import configparser
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ariadne.features._shared import canonical_dist_name as canonical, redact_str as _red

FEATURE = {
    "name": "requirements-diff",
    "summary": "compare dependency sets between two manifests or between manifest kinds in one repo "
               "(requirements, pyproject, setup.cfg/py, Pipfile, tox) with PEP 503 names, extras and markers",
    "commands": ["requirements-diff"],
}

DEFAULTS: dict[str, Any] = {"max_include_depth": 5}
FORMATS: tuple[str, ...] = ("json", "md")
_REQ_RE = re.compile(r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[(?P<extras>[^\]]*)\])?\s*(?P<rest>.*)$")
_SPEC_OK = re.compile(r"^\(?\s*(~=|===|==|!=|<=|>=|<|>)")
_REQS_NAME = re.compile(r"^(.*requirements.*|constraints.*|reqs.*)\.(txt|in)$", re.I)
_FACTOR_RE = re.compile(r"^[A-Za-z0-9_,.!{}-]+:\s+")


@dataclass
class Req:
    name: str                       # as written
    key: str                        # PEP 503 canonical
    extras: tuple[str, ...] = ()
    spec: str = ""                  # normalised, sorted clauses
    marker: str = ""
    url: str = ""
    groups: list[str] = field(default_factory=list)
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "extras": list(self.extras), "spec": self.spec, "marker": self.marker,
                "url": self.url, "groups": sorted(set(self.groups))}


def normalise_spec(spec: str) -> str:
    spec = spec.strip().strip("()").strip()
    clauses = [re.sub(r"\s+", "", c) for c in spec.split(",") if c.strip()]
    return ",".join(sorted(clauses))


def normalise_marker(marker: str) -> str:
    return re.sub(r"\s+", " ", marker.replace("'", '"')).strip()


def parse_req(text: str, group: str = "") -> Req | None:
    """A PEP 508 requirement, or None for options, paths, URLs without a name and junk."""
    text = text.strip()
    if not text or text.startswith(("-", ".", "/", "{")) or "://" in text.split("@")[0]:
        return None
    m = _REQ_RE.match(text)
    if not m:
        return None
    rest = m.group("rest")
    marker = ""
    if ";" in rest:
        rest, marker = rest.split(";", 1)
    rest = rest.strip()
    url = ""
    if rest.startswith("@"):
        url, rest = rest[1:].strip(), ""
    elif rest and not _SPEC_OK.match(rest):
        return None
    extras = tuple(sorted({canonical(e.strip()) for e in (m.group("extras") or "").split(",") if e.strip()}))
    return Req(m.group("name"), canonical(m.group("name")), extras, normalise_spec(rest), normalise_marker(marker),
               url, [group] if group else [], text)


def kind_of(path: Path) -> str | None:
    name = path.name
    if name == "pyproject.toml":
        return "pyproject"
    if name in ("setup.cfg", "setup.py", "tox.ini", "Pipfile"):
        return name
    if _REQS_NAME.match(name) or (path.suffix in (".txt", ".in") and path.parent.name.lower() in
                                  ("requirements", "reqs")):
        return "requirements"
    return None


def _add(groups: dict[str, list[Req]], group: str, text: str, skipped: list[str]) -> None:
    r = parse_req(text, group)
    if r is None:
        if text.strip():
            skipped.append(f"{group}: {text.strip()}")
        return
    groups.setdefault(group, []).append(r)


def read_requirements(path: Path, skipped: list[str], depth: int = 5, _seen: set[Path] | None = None,
                      group: str = "requirements") -> dict[str, list[Req]]:
    seen = _seen if _seen is not None else set()
    real = path.resolve()
    if real in seen:
        return {}
    seen.add(real)
    groups: dict[str, list[Req]] = {}
    text = path.read_text(encoding="utf-8", errors="replace").replace("\\\r\n", "").replace("\\\n", "")
    for line in text.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", line).strip()
        if not line:
            continue
        m = re.match(r"^(-r|--requirement)[\s=]+(\S+)", line)
        if m:
            inc = (path.parent / m.group(2))
            if depth <= 0 or not inc.is_file():
                skipped.append(f"{group}: unresolved include {m.group(2)}")
                continue
            for g, reqs in read_requirements(inc, skipped, depth - 1, seen, group).items():
                groups.setdefault(g, []).extend(reqs)
            continue
        line = re.sub(r"\s+--?[A-Za-z][\w-]*(=\S+)?.*$", "", line) if not line.startswith("-") else line
        _add(groups, group, line, skipped)
    return groups


def read_pyproject(text: str, skipped: list[str]) -> dict[str, list[Req]]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"pyproject.toml is not valid TOML: {e}") from e
    groups: dict[str, list[Req]] = {}
    project = data.get("project") or {}
    for item in project.get("dependencies") or []:
        _add(groups, "dependencies", str(item), skipped)
    for extra, items in (project.get("optional-dependencies") or {}).items():
        for item in items or []:
            _add(groups, f"extra:{extra}", str(item), skipped)
    for gname, items in (data.get("dependency-groups") or {}).items():
        for item in items or []:
            if isinstance(item, str):
                _add(groups, f"group:{gname}", item, skipped)
    poetry = (data.get("tool") or {}).get("poetry") or {}
    tables = [("poetry", poetry.get("dependencies") or {}), ("poetry:dev", poetry.get("dev-dependencies") or {})]
    tables += [(f"poetry:{g}", (t or {}).get("dependencies") or {}) for g, t in (poetry.get("group") or {}).items()]
    for gname, table in tables:
        for name, value in table.items():
            if name.lower() == "python":
                continue
            _add(groups, gname, name + _poetry_spec(value), skipped)
    return groups


def _poetry_spec(value: Any) -> str:
    if isinstance(value, dict):
        extras = f"[{','.join(value.get('extras') or [])}]" if value.get("extras") else ""
        return extras + _poetry_spec(value.get("version", "*"))
    v = str(value).strip()
    if v in ("", "*"):
        return ""
    out = []
    for c in v.split(","):
        c = c.strip()
        if c.startswith("^"):
            parts = c[1:].split(".")
            first = next((i for i, p in enumerate(parts) if p != "0"), len(parts) - 1)
            upper = [*parts[:first], str(int(parts[first]) + 1)] if parts[first].isdigit() else parts
            out += [f">={c[1:]}", f"<{'.'.join(upper)}"]
        elif c.startswith("~") and not c.startswith("~="):
            parts = c[1:].split(".")
            up = parts[:2] if len(parts) > 1 else parts[:1]
            up[-1] = str(int(up[-1]) + 1) if up[-1].isdigit() else up[-1]
            out += [f">={c[1:]}", f"<{'.'.join(up)}"]
        elif re.match(r"^\d", c):
            out.append(f"=={c}")
        else:
            out.append(c)
    return ",".join(out)


def read_setup_cfg(text: str, skipped: list[str]) -> dict[str, list[Req]]:
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read_string(text)
    except configparser.Error as e:
        raise ValueError(f"setup.cfg cannot be parsed: {e}") from e
    groups: dict[str, list[Req]] = {}
    if cp.has_option("options", "install_requires"):
        for line in cp.get("options", "install_requires").splitlines():
            _add(groups, "dependencies", line.split("#")[0], skipped)
    if cp.has_section("options.extras_require"):
        for extra, value in cp.items("options.extras_require"):
            for line in value.splitlines():
                _add(groups, f"extra:{extra}", line.split("#")[0], skipped)
    return groups


def read_setup_py(text: str, skipped: list[str]) -> dict[str, list[Req]]:
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise ValueError(f"setup.py does not parse: {e.msg} (line {e.lineno})") from e
    groups: dict[str, list[Req]] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "setup"):
            continue
        for kw in node.keywords:
            if kw.arg not in ("install_requires", "extras_require"):
                continue
            try:
                value = ast.literal_eval(kw.value)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                skipped.append(f"setup.py: {kw.arg} is not a literal ({ast.unparse(kw.value)[:60]})")
                continue
            if kw.arg == "install_requires":
                for item in [value] if isinstance(value, str) else value or []:
                    _add(groups, "dependencies", str(item), skipped)
            elif isinstance(value, dict):
                for extra, items in value.items():
                    for item in [items] if isinstance(items, str) else items or []:
                        _add(groups, f"extra:{str(extra).split(':')[0]}", str(item), skipped)
    return groups


def read_pipfile(text: str, skipped: list[str]) -> dict[str, list[Req]]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"Pipfile is not valid TOML: {e}") from e
    groups: dict[str, list[Req]] = {}
    for section, group in (("packages", "dependencies"), ("dev-packages", "dev")):
        for name, value in (data.get(section) or {}).items():
            if isinstance(value, dict):
                if any(k in value for k in ("path", "git", "file")):
                    skipped.append(f"{group}: {name} (non-index source)")
                    continue
                extras = f"[{','.join(value.get('extras') or [])}]" if value.get("extras") else ""
                ver = str(value.get("version", "*"))
                marker = f"; {value['markers']}" if value.get("markers") else ""
                text_ = f"{name}{extras}{'' if ver == '*' else ver}{marker}"
            else:
                text_ = name + ("" if str(value).strip() == "*" else str(value))
            _add(groups, group, text_, skipped)
    return groups


def read_tox(text: str, skipped: list[str]) -> dict[str, list[Req]]:
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        cp.read_string(text)
    except configparser.Error as e:
        raise ValueError(f"tox.ini cannot be parsed: {e}") from e
    groups: dict[str, list[Req]] = {}
    for section in cp.sections():
        if not section.startswith("testenv") or not cp.has_option(section, "deps"):
            continue
        env = section.split(":", 1)[1] if ":" in section else "testenv"
        for line in cp.get(section, "deps").splitlines():
            line = _FACTOR_RE.sub("", line.split("#")[0].strip())
            if line:
                _add(groups, f"tox:{env}", line, skipped)
    return groups


def read_manifest(path: Path, *, max_depth: int = 5) -> tuple[str, dict[str, list[Req]], list[str]]:
    """(kind, groups, skipped lines) for a manifest file; ValueError when unknown/unreadable."""
    if not path.is_file():
        raise ValueError(f"manifest not found: {path}")
    kind = kind_of(path) or ("requirements" if path.suffix in (".txt", ".in") else None)
    if kind is None:
        raise ValueError(f"not a dependency manifest: {path.name}")
    skipped: list[str] = []
    if kind == "requirements":
        return kind, read_requirements(path, skipped, max_depth), skipped
    text = path.read_text(encoding="utf-8", errors="replace")
    reader = {"pyproject": read_pyproject, "setup.cfg": read_setup_cfg, "setup.py": read_setup_py,
              "Pipfile": read_pipfile, "tox.ini": read_tox}[kind]
    return kind, reader(text, skipped), skipped


def merge(groups: dict[str, list[Req]], only: set[str] | None = None) -> dict[str, Req]:
    """Name -> requirement over the selected groups (same name twice: specs/extras united)."""
    out: dict[str, Req] = {}
    for gname, reqs in groups.items():
        if only and gname not in only and not any(gname.startswith(o.rstrip("*")) for o in only if o.endswith("*")):
            continue
        for r in reqs:
            cur = out.get(r.key)
            if cur is None:
                out[r.key] = Req(r.name, r.key, r.extras, r.spec, r.marker, r.url, [gname], r.raw)
                continue
            cur.groups.append(gname)
            cur.extras = tuple(sorted(set(cur.extras) | set(r.extras)))
            if r.spec and r.spec not in cur.spec.split(","):
                cur.spec = normalise_spec(",".join(filter(None, [cur.spec, r.spec])))
            if not r.marker:
                cur.marker = ""  # an unconditional declaration wins over any conditional one
            elif cur.marker and cur.marker != r.marker:
                cur.marker = f"{cur.marker} | {r.marker}"
    return out


def diff(old: dict[str, Req], new: dict[str, Req]) -> dict[str, Any]:
    added = [new[k].to_dict() for k in sorted(set(new) - set(old))]
    removed = [old[k].to_dict() for k in sorted(set(old) - set(new))]
    changed, same = [], 0
    for k in sorted(set(old) & set(new)):
        a, b = old[k], new[k]
        what = [f for f, x, y in (("spec", a.spec, b.spec), ("extras", a.extras, b.extras),
                                  ("marker", a.marker, b.marker), ("url", a.url, b.url)) if x != y]
        if what:
            changed.append({"package": k, "changed": what, "old": a.to_dict(), "new": b.to_dict()})
        else:
            same += 1
    return {"added": added, "removed": removed, "changed": changed, "unchanged": same,
            "identical": not (added or removed or changed)}


def _split_selector(arg: str) -> tuple[Path, str | None]:
    p = Path(arg).expanduser()
    if p.is_file() or "#" not in arg:
        return p, None
    path, group = arg.rsplit("#", 1)
    return Path(path).expanduser(), group or None


def compare_files(old_arg: str, new_arg: str, groups: set[str] | None, max_depth: int = 5) -> dict[str, Any]:
    out: dict[str, Any] = {"mode": "files"}
    sides = {}
    for label, arg in (("old", old_arg), ("new", new_arg)):
        path, sel = _split_selector(arg)
        kind, g, skipped = read_manifest(path, max_depth=max_depth)
        only = {sel} if sel else groups
        if sel and sel not in g:
            raise ValueError(f"{path.name} has no group {sel!r} (groups: {', '.join(sorted(g)) or 'none'})")
        sides[label] = merge(g, only)
        out[label] = {"path": _red(str(path)), "kind": kind, "groups": sorted(g), "selected": sorted(only or g),
                      "packages": len(sides[label]), "skipped": skipped}
    out["diff"] = diff(sides["old"], sides["new"])
    return out


def discover(repo: Path) -> list[Path]:
    found = [repo / n for n in ("pyproject.toml", "setup.cfg", "setup.py", "Pipfile", "tox.ini") if (repo / n).is_file()]
    found += sorted(p for p in repo.glob("*") if p.is_file() and kind_of(p) == "requirements")
    for sub in ("requirements", "reqs"):
        found += sorted(p for p in (repo / sub).glob("*") if p.is_file() and p.suffix in (".txt", ".in"))
    return found


def compare_repo(repo: Path, base: str | None, max_depth: int = 5) -> dict[str, Any]:
    sources: dict[str, dict[str, Req]] = {}
    info: list[dict[str, Any]] = []
    for path in discover(repo):
        rel = path.relative_to(repo).as_posix()
        try:
            kind, groups, skipped = read_manifest(path, max_depth=max_depth)
        except ValueError as e:
            info.append({"path": rel, "error": str(e)})
            continue
        info.append({"path": rel, "kind": kind, "groups": sorted(groups), "skipped": skipped})
        for g, reqs in groups.items():
            sources[f"{rel}#{g}"] = merge({g: reqs})
    if not sources:
        raise ValueError(f"no dependency declarations found in {repo}")
    if base is not None:
        hits = [x for x in sources if x == base or x.split("#")[0] == base]
        if not hits:
            raise ValueError(f"--base {base!r} is not a source (sources: {', '.join(sources)})")
        base = hits[0]
        comparisons = [{"role": "explicit", "base": base, "source": x, **diff(sources[base], sources[x])}
                       for x in sources if x != base]
        roles = {"explicit": list(sources)}
    else:
        roles = {}
        for x in sources:
            roles.setdefault(role_of(x), []).append(x)
        comparisons = []
        for role, members in roles.items():
            members.sort(key=_base_rank)
            comparisons += [{"role": role, "base": members[0], "source": x, **diff(sources[members[0]], sources[x])}
                            for x in members[1:]]
    names = sorted({k for reqs in sources.values() for k in reqs})
    matrix = {k: {s: (reqs[k].spec or "*") for s, reqs in sources.items() if k in reqs} for k in names}
    return {"mode": "repo", "repo": _red(str(repo)), "manifests": info, "base": base, "sources": list(sources),
            "roles": roles, "unpaired": sorted(r for r, m in roles.items() if len(m) == 1),
            "comparisons": comparisons, "matrix": matrix}


_RUNTIME_GROUPS = ("dependencies", "requirements", "poetry")
_ROLE_ALIASES = {"tests": "test", "testing": "test", "develop": "dev", "development": "dev", "docs": "docs",
                 "doc": "docs", "lint": "lint"}
_BASE_ORDER = ("pyproject.toml", "setup.cfg", "setup.py", "Pipfile", "requirements", "tox.ini")


def role_of(source: str) -> str:
    """Comparable role of ``file#group``: ``runtime``, ``extra:<name>`` (dev/test/docs aliases) or ``tox:<env>``."""
    path, group = source.split("#", 1)
    name = PurePosixPath(path).name
    if group.startswith(("extra:", "group:", "poetry:")):
        extra = canonical(group.split(":", 1)[1])
        return f"extra:{_ROLE_ALIASES.get(extra, extra)}"
    if group == "dev":
        return "extra:dev"
    if group.startswith("tox:"):
        env = group.split(":", 1)[1]
        return f"extra:{_ROLE_ALIASES.get(env, env)}" if env in _ROLE_ALIASES else group
    if group == "requirements":
        m = re.match(r"^(?:requirements|reqs)[-_.]?(.*)\.(?:txt|in)$", name, re.I)
        tail = canonical(m.group(1)) if m and m.group(1) else ""
        if PurePosixPath(path).parent.name.lower() in ("requirements", "reqs"):
            tail = canonical(PurePosixPath(name).stem)
        if tail in ("", "base", "main", "prod", "production", "runtime", "install"):
            return "runtime"
        return f"extra:{_ROLE_ALIASES.get(tail, tail)}"
    return "runtime" if group in _RUNTIME_GROUPS else group


def _base_rank(source: str) -> tuple[int, str]:
    path = source.split("#", 1)[0]
    name = PurePosixPath(path).name
    for i, prefix in enumerate(_BASE_ORDER):
        if name.startswith(prefix) or (prefix == "requirements" and kind_of(Path(path)) == "requirements"):
            return i, source
    return len(_BASE_ORDER), source


def _md_diff(d: dict[str, Any]) -> list[str]:
    if d["identical"]:
        return [f"_identical ({d['unchanged']} packages)_"]
    out = ["| Package | Change | Old | New |", "|---|---|---|---|"]
    for r in d["added"]:
        out.append(f"| `{r['name']}` | added | | `{r['spec'] or '*'}` |")
    for r in d["removed"]:
        out.append(f"| `{r['name']}` | removed | `{r['spec'] or '*'}` | |")
    for c in d["changed"]:
        def show(x: dict[str, Any]) -> str:
            ex = f"[{','.join(x['extras'])}]" if x["extras"] else ""
            mk = f"; {x['marker']}" if x["marker"] else ""
            return f"`{ex}{x['spec'] or '*'}{mk}`".replace("|", "\\|")
        out.append(f"| `{c['package']}` | {', '.join(c['changed'])} | {show(c['old'])} | {show(c['new'])} |")
    out.append(f"\n{d['unchanged']} unchanged")
    return out


def render_md(rep: dict[str, Any]) -> str:
    if rep["mode"] == "files":
        out = ["## Requirements diff", "", f"- old: `{rep['old']['path']}` ({rep['old']['kind']}, "
               f"{rep['old']['packages']} packages)", f"- new: `{rep['new']['path']}` ({rep['new']['kind']}, "
               f"{rep['new']['packages']} packages)", ""] + _md_diff(rep["diff"])
        return "\n".join(out) + "\n"
    out = ["## Requirements across manifests", ""]
    if not rep["comparisons"]:
        out += ["_No two manifests declare the same role; nothing to compare._", ""]
    for c in rep["comparisons"]:
        out += [f"### {c['role']}: `{c['source']}` vs `{c['base']}`", ""] + _md_diff(c) + [""]
    if rep["unpaired"]:
        out += ["Declared in only one place: " + ", ".join(f"`{r}` ({rep['roles'][r][0]})" for r in rep["unpaired"]),
                ""]
    out += ["### Matrix", "", "| Package | " + " | ".join(f"`{s}`" for s in rep["sources"]) + " |",
            "|---|" + "---|" * len(rep["sources"])]
    for name, row in rep["matrix"].items():
        out.append(f"| `{name}` | " + " | ".join(row.get(s, "").replace("|", "\\|") for s in rep["sources"]) + " |")
    return "\n".join(out) + "\n"


def cmd_requirements_diff(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "requirements-diff", DEFAULTS)
    depth = int(conf["max_include_depth"])
    groups = set(args.group) if args.group else None
    if args.repo:
        if args.old or args.new:
            raise ValueError("give either --repo or --old/--new, not both")
        repo = args.repo.expanduser().resolve()
        if not repo.is_dir():
            raise ValueError(f"repository not found: {args.repo}")
        rep = compare_repo(repo, args.base, depth)
        differs = any(not c["identical"] for c in rep["comparisons"])
    else:
        if not (args.old and args.new):
            raise ValueError("give --repo, or both --old and --new")
        rep = compare_files(args.old, args.new, groups, depth)
        differs = not rep["diff"]["identical"]
    print(render_md(rep) if args.format == "md" else json.dumps(rep, indent=2) + "\n", end="")
    return 1 if args.check and differs else 0


def register(sub: Any) -> None:
    p = sub.add_parser("requirements-diff", help="compare dependency sets between manifests (PEP 503 names)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old", default=None, help="old manifest path, optionally PATH#group")
    p.add_argument("--new", default=None, help="new manifest path, optionally PATH#group")
    p.add_argument("--repo", type=Path, default=None, help="compare every manifest kind inside this repo (read-only)")
    p.add_argument("--base", default=None, help="--repo mode: base source (file or file#group)")
    p.add_argument("--group", action="append", help="only these groups (e.g. dependencies, extra:test, tox:*)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--check", action="store_true", help="exit 1 when any difference is found")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_requirements_diff)
