"""Typosquatting check of declared dependency names (``ariadne typosquat``), fully offline.

Usage::

    python -m ariadne typosquat --repo path/to/repo                       # JSON report on stdout
    python -m ariadne typosquat --repo R --format text --fail-on high
    python -m ariadne typosquat --name reqeusts --name python-dateutils   # check names, no repo
    python -m ariadne typosquat --repo R --allow internal-reqs --format md

Dependency names come from every manifest the ``deps`` scanner understands (requirements files,
``pyproject.toml``, ``setup.cfg``, ``setup.py``, ``Pipfile``, ``tox.ini``) plus ``--name``. Each
PEP 503-normalised name that is not itself a known package is compared with a built-in list of
~450 popular PyPI names (``_typosquat_names``; extend it with config ``extra_popular``). Techniques
(rule ``typosquat``; the severity depends on the technique):

* ``separator``     same letters, different separators: ``python-dateutil`` vs ``pythondateutil``  high
* ``homoglyph``     look-alike characters: ``0/o``, ``1/l/i``, ``rn/m``, ``vv/w``                   high
* ``transposition`` two adjacent letters swapped: ``reqeusts``                                   high
* ``keyboard``      one letter replaced by a neighbouring QWERTY key: ``requwsts``               high
* ``repeated``      one letter doubled: ``requestss``, ``nummpy``                                high
* ``affix``         a ``python-``/``py``/``-python``/``-lib``/``-dev``/``3``... prefix or suffix
                    added to or removed from a popular name: ``python-requests``, ``dateutil``   medium
* ``omission`` / ``typo`` any other single edit (Damerau-Levenshtein distance 1)                  medium
* ``near-miss``     distance 2 from a long (>= 8 letters) popular name                           low

Short popular names (<= 4 letters) only match through the high-confidence techniques. Each finding
names the ``likely_intended`` package and other candidates. Known real packages near popular
names (``KNOWN_REAL``) and config/CLI ``allow`` names are never reported. No network is used: a
finding means "check this name on the index by hand", not proof of malice. ``# typosquat: ignore``
on the manifest line silences it. Exit 1 when a finding at or above ``--fail-on`` (default medium)
remains, 0 otherwise, 2 on bad input.
Config (``features.typosquat``): allow, extra_popular, min_severity, fail_on, include, exclude,
exclude_dirs, max_findings.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from ariadne.features._hash_audit_common import Finding, make

FEATURE = {
    "name": "typosquat",
    "summary": "offline typosquatting check: dependency names in all manifests vs ~450 popular PyPI names "
               "(Damerau-Levenshtein, keyboard typos, homoglyphs, separators, python-/py prefixes)",
    "commands": ["typosquat"],
}

DEFAULTS: dict[str, Any] = {"allow": [], "extra_popular": []}

RULES: dict[str, tuple[str, str, str]] = {
    "typosquat": ("medium", "CWE-1357", "dependency name is a near-miss of a popular package"),
}

TECHNIQUE_SEVERITY = {"separator": "high", "homoglyph": "high", "transposition": "high", "keyboard": "high",
                      "repeated": "high", "affix": "medium", "omission": "medium", "typo": "medium",
                      "near-miss": "low"}
DESCRIBE = {"separator": "separator variant", "homoglyph": "homoglyph look-alike",
            "transposition": "transposed-letter typo", "keyboard": "keyboard typo", "repeated": "doubled-letter typo",
            "affix": "prefix/suffix variant", "omission": "missing-letter typo", "typo": "one-letter typo",
            "near-miss": "near-miss"}
_RANK = {t: i for i, t in enumerate(TECHNIQUE_SEVERITY)}
PREFIXES = ("python-", "python3-", "python", "py-", "py", "lib")
SUFFIXES = ("-python", "-py", "-py3", "py", "3", "2", "-lib", "lib", "-dev", "-sdk", "-official", "-core")
_HOMOGLYPHS = (("rn", "m"), ("vv", "w"), ("cl", "d"), ("0", "o"), ("1", "l"), ("i", "l"), ("5", "s"), ("$", "s"))
_ROWS = ("1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm")
SKIP_NAMES = frozenset({"python", "pip"})


def _keyboard() -> dict[str, set[str]]:
    near: dict[str, set[str]] = {}
    for r, row in enumerate(_ROWS):
        for i, ch in enumerate(row):
            n = near.setdefault(ch, set())
            for j in (i - 1, i + 1):
                if 0 <= j < len(row):
                    n.add(row[j])
            for rr, cols in ((r - 1, (i, i + 1)), (r + 1, (i - 1, i))):
                if 0 <= rr < len(_ROWS):
                    n.update(_ROWS[rr][c] for c in cols if 0 <= c < len(_ROWS[rr]))
    return near


KEYBOARD = _keyboard()


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _flat(name: str) -> str:
    return name.replace("-", "")


def _glyphs(name: str) -> str:
    out = _flat(name)
    for a, b in _HOMOGLYPHS:
        out = out.replace(a, b)
    return out


def osa_distance(a: str, b: str, limit: int = 3) -> int:
    """Optimal-string-alignment Damerau-Levenshtein distance (capped at ``limit``)."""
    if abs(len(a) - len(b)) >= limit:
        return limit
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) >= limit:
            return limit
        prev2, prev = prev, cur
    return min(prev[-1], limit)


def _single_edit(a: str, b: str) -> str:
    """Which kind of single edit turns popular ``b`` into ``a`` (distance already known to be 1)."""
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) == 2 and diff[1] == diff[0] + 1:
            return "transposition"
        i = diff[0]
        return "keyboard" if a[i] in KEYBOARD.get(b[i], set()) else "typo"
    if len(a) == len(b) + 1:  # insertion
        i = next((k for k in range(len(b)) if a[k] != b[k]), len(b))
        if (i > 0 and a[i] == a[i - 1]) or (i + 1 < len(a) and a[i] == a[i + 1]):
            return "repeated"
        near = KEYBOARD.get(a[i], set())
        neighbours = {b[i - 1] if i > 0 else "", b[i] if i < len(b) else ""}
        return "keyboard" if near & neighbours else "typo"
    return "omission"


def _affix(name: str, pop: str) -> bool:
    for pre in PREFIXES:
        if name == pre + pop or pop == pre + name:
            return True
    for suf in SUFFIXES:
        if name == pop + suf or pop == name + suf:
            return True
    return False


def match(name: str, popular: list[str]) -> list[dict[str, Any]]:
    """Every popular name ``name`` imitates, best first: ``{intended, technique, distance, severity}``."""
    hits: list[dict[str, Any]] = []
    flat, glyph = _flat(name), _glyphs(name)
    for pop in popular:
        if pop == name:
            continue
        pflat = _flat(pop)
        technique, dist = None, 0
        if flat == pflat:
            technique = "separator"
        elif glyph == _glyphs(pop) and len(pflat) >= 3:
            technique, dist = "homoglyph", osa_distance(flat, pflat)
        elif _affix(name, pop) and len(pflat) >= 4:
            technique, dist = "affix", abs(len(flat) - len(pflat))
        elif abs(len(flat) - len(pflat)) <= 2 and len(pflat) >= 3:
            dist = osa_distance(flat, pflat)
            if dist == 1:
                kind = _single_edit(flat, pflat)
                if len(pflat) > 4 or kind in ("transposition", "keyboard", "repeated"):
                    if len(pflat) > 3 or kind == "transposition":
                        technique = kind
            elif dist == 2 and len(pflat) >= 8:
                technique = "near-miss"
        if technique:
            hits.append({"intended": pop, "technique": technique, "distance": dist,
                         "severity": TECHNIQUE_SEVERITY[technique]})
    hits.sort(key=lambda h: (_RANK[h["technique"]], h["distance"], h["intended"]))
    return hits


def declared_names(base: Path, roots: list[Path], opts: dict[str, Any]
                   ) -> tuple[list[tuple[str, str, int, str]], list[dict[str, str]], int]:
    """(name as written, path, line, source line) for every declared dependency; errors; files scanned."""
    from ariadne.features._deps_update_scan import manifest_kind, scan
    from ariadne.features._hash_audit_common import read_text
    from ariadne.features._unsafe_calls_common import iter_files, skip_dirs

    out: list[tuple[str, str, int, str]] = []
    errors: list[dict[str, str]] = []
    n = 0
    explicit = {r for r in roots if r.is_file()}
    for path, rel in iter_files(base, roots, suffixes=None, include=opts["include"], exclude=opts["exclude"],
                                skip_dirs=skip_dirs(opts)):
        kind = manifest_kind(rel) or ("requirements" if path in explicit and path.suffix in (".txt", ".in") else None)
        if kind is None:
            continue
        n += 1
        try:
            text = read_text(path)
            entries = scan(rel, kind, text)
        except (OSError, ValueError, SyntaxError, UnicodeDecodeError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
            continue
        lines = text.splitlines()
        for e in entries:
            if e.name and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", e.name):
                raw = lines[e.line - 1].strip() if 0 < e.line <= len(lines) else e.text
                out.append((e.name, rel, e.line, raw))
    return out, errors, n


def _own_names(base: Path) -> set[str]:
    """The project's own distribution name(s) (pyproject / setup.cfg), never a typosquat of itself."""
    import tomllib

    def table(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    names: set[str] = set()
    try:
        data = tomllib.loads((base / "pyproject.toml").read_text(encoding="utf-8"))
        for n in (table(data.get("project")).get("name"), table(table(data.get("tool")).get("poetry")).get("name")):
            if isinstance(n, str):
                names.add(canonical(n))
    except (OSError, ValueError):
        pass
    try:
        m = re.search(r"^\s*name\s*=\s*(\S+)", (base / "setup.cfg").read_text(encoding="utf-8"), re.M)
        if m:
            names.add(canonical(m.group(1)))
    except (OSError, ValueError):  # ValueError: not UTF-8
        pass
    return names


def scan_names(entries: list[tuple[str, str, int, str]], opts: dict[str, Any], own: set[str] | None = None
               ) -> tuple[list[Finding], list[dict[str, Any]], int]:
    from ariadne.features._hash_audit_common import ignored
    from ariadne.features._typosquat_names import KNOWN_REAL, POPULAR

    popular = list(dict.fromkeys([*POPULAR, *(canonical(p) for p in opts.get("extra_popular") or [])]))
    known = set(popular) | set(KNOWN_REAL) | {canonical(a) for a in opts.get("allow") or []} | (own or set())
    findings: list[Finding] = []
    checked: dict[str, dict[str, Any]] = {}
    suppressed = 0
    cache: dict[str, list[dict[str, Any]]] = {}
    for raw, rel, line, text in entries:
        name = canonical(raw)
        info = checked.setdefault(name, {"name": name, "known": name in known, "locations": 0})
        info["locations"] += 1
        if name in known or name in SKIP_NAMES:
            continue
        if name not in cache:
            cache[name] = match(name, popular)
        hits = cache[name]
        if not hits:
            continue
        best = hits[0]
        if ignored(text, "typosquat", "typosquat"):
            suppressed += 1
            continue
        findings.append(make(RULES, rel, line, "typosquat",
                             f"{raw!r} looks like a {DESCRIBE[best['technique']]} of popular package {best['intended']!r}; "
                             f"verify it is the package you meant", text, severity=best["severity"], package=name,
                             likely_intended=best["intended"], technique=best["technique"],
                             distance=best["distance"], also=[h["intended"] for h in hits[1:4]]))
    return findings, sorted(checked.values(), key=lambda d: d["name"]), suppressed


def cmd_typosquat(args: argparse.Namespace) -> int:
    from ariadne.features._hash_audit_common import build_report, emit, resolve_options, resolve_roots

    from ariadne.features._unsafe_calls_common import config_list

    opts = resolve_options(args, "typosquat", DEFAULTS, RULES)
    opts["extra_popular"] = config_list(opts, "extra_popular")  # a bare string would be split into letters
    opts["allow"] = config_list(opts, "allow") + list(args.allow or [])
    names = list(args.name or [])
    entries: list[tuple[str, str, int, str]] = [(n, "<cli>", 0, n) for n in names]
    errors: list[dict[str, str]] = []
    n_files, own = 0, set()
    if names and args.repo is None and not args.paths:
        base = Path.cwd()
    else:
        base, roots = resolve_roots(args)
        found, errors, n_files = declared_names(base, roots, opts)
        entries += found
        own = _own_names(base)
    findings, checked, suppressed = scan_names(entries, opts, own)
    report = build_report("typosquat", base, findings, opts, files_scanned=n_files, errors=errors,
                          suppressed=suppressed, names_checked=len(checked),
                          unknown_names=[c["name"] for c in checked if not c["known"]])
    if names and args.repo is None and not args.paths:
        report["root"] = None
    return emit(args, report, title="Typosquatting check", tool="typosquat", rules=RULES,
                text_lines=[f"names checked: {report['names_checked']}"])


def register(sub: Any) -> None:
    from ariadne.features._hash_audit_common import add_args

    p = sub.add_parser("typosquat", help="offline check of dependency names against popular PyPI names "
                                         "(typos, homoglyphs, separators, prefixes)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p, RULES)
    p.add_argument("--name", action="append", metavar="NAME", help="also check this package name (repeatable); "
                                                                   "with no --repo/paths only these are checked")
    p.add_argument("--allow", action="append", metavar="NAME", help="never report this name (repeatable)")
    p.set_defaults(func=cmd_typosquat)
