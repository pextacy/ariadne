"""Small PEP 440 version/specifier engine for ``pins`` (private helper).

``packaging`` is used when it is importable (``ENGINE == "packaging"``); otherwise a built-in
comparator handles the common subset: epochs, release segments, ``a``/``b``/``rc`` pre-releases,
``.post`` and ``.dev`` releases, local versions, and the operators ``==`` (with ``.*``
wildcards), ``!=``, ``<``, ``<=``, ``>``, ``>=``, ``~=`` and ``===``. Pre-releases are always
allowed to match, because the question asked is "does this *installed* version satisfy the pin".
Poetry (``^1.2``, ``~1.2``, ``1.2.*``) and Pipfile (``*``) constraints are translated to PEP 440
first by :func:`to_pep440`.
"""
from __future__ import annotations

import re
from typing import Any

_VERSION_RE = re.compile(
    r"^\s*v?(?:(?P<epoch>\d+)!)?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre_l>a|b|rc|alpha|beta|c|pre|preview)[-_.]?(?P<pre_n>\d+)?)?"
    r"(?:(?:-(?P<post_n1>\d+))|(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?))?"
    r"(?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?"
    r"(?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?\s*$", re.I)
_CLAUSE_RE = re.compile(r"^\s*(===|~=|==|!=|<=|>=|<|>)\s*([^\s,;]+)\s*$")
_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "rc": 2, "c": 2, "pre": 2, "preview": 2}
_INF = float("inf")


class InvalidSpec(ValueError):
    """A version or specifier that cannot be parsed."""


def _packaging() -> Any:
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
    except ImportError:
        return None
    return SpecifierSet, Version


ENGINE = "packaging" if _packaging() is not None else "builtin"


class BuiltinVersion:
    """Comparable PEP 440 version (the subset described in the module docstring)."""

    def __init__(self, text: str):
        m = _VERSION_RE.match(text)
        if not m:
            raise InvalidSpec(f"not a PEP 440 version: {text!r}")
        self.text = text.strip()
        self.epoch = int(m["epoch"] or 0)
        rel = [int(x) for x in m["release"].split(".")]
        while len(rel) > 1 and rel[-1] == 0:
            rel.pop()
        self.release = tuple(rel)
        self.raw_release = tuple(int(x) for x in m["release"].split("."))
        self.pre = (_PRE_RANK[m["pre_l"].lower()], int(m["pre_n"] or 0)) if m["pre_l"] else None
        post = m["post_n1"] or (m["post_n2"] or "0" if m["post_l"] else None)
        self.post = int(post) if post is not None else None
        self.dev = int(m["dev_n"] or 0) if m["dev_l"] else None
        self.local = m["local"] or ""

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    def key(self, *, with_local: bool = True) -> tuple[Any, ...]:
        # dev-only releases sort before pre-releases of the same release; post after the release.
        pre: tuple[float, ...] = self.pre if self.pre is not None else ((-_INF,) if self.dev is not None and
                                                                        self.post is None else (_INF,))
        post = (-_INF,) if self.post is None else (self.post,)
        dev = (_INF,) if self.dev is None else (self.dev,)
        local = tuple((0, int(p)) if p.isdigit() else (-1, p) for p in re.split(r"[-_.]", self.local)) \
            if with_local and self.local else ()
        return (self.epoch, self.release, pre, post, dev, local)

    def public(self) -> BuiltinVersion:
        return BuiltinVersion(self.text.split("+")[0])

    def __lt__(self, other: BuiltinVersion) -> bool:
        return self.key() < other.key()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BuiltinVersion) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())

    def __str__(self) -> str:
        return self.text


def _wildcard_match(version: BuiltinVersion, prefix: str) -> bool:
    want = BuiltinVersion(prefix)
    have = version.raw_release + (0,) * max(0, len(want.raw_release) - len(version.raw_release))
    return version.epoch == want.epoch and have[: len(want.raw_release)] == want.raw_release


def _clause_ok(version: BuiltinVersion, op: str, target: str) -> bool:
    if op == "===":
        return version.text == target
    if target.endswith(".*"):
        if op not in ("==", "!="):
            raise InvalidSpec(f"wildcard only allowed with == and !=: {op}{target}")
        hit = _wildcard_match(version, target[:-2])
        return hit if op == "==" else not hit
    t = BuiltinVersion(target)
    v = version if t.local else version.public()
    if op == "==":
        return v.key() == t.key()
    if op == "!=":
        return v.key() != t.key()
    if op == "~=":
        if len(t.raw_release) < 2:
            raise InvalidSpec(f"~= needs at least two release segments: ~={target}")
        prefix = ".".join(map(str, t.raw_release[:-1]))
        return v.key() >= t.key() and _wildcard_match(v, prefix)
    if op == ">=":
        return v.key(with_local=False) >= t.key()
    if op == "<=":
        return v.key(with_local=False) <= t.key()
    if op == ">":
        return v.key(with_local=False) > t.key() and not (v.post is not None and t.post is None and
                                                          v.public().release == t.release and v.pre == t.pre)
    if op == "<":
        return v.key(with_local=False) < t.key() and not (v.is_prerelease and not t.is_prerelease and
                                                          v.release == t.release)
    raise InvalidSpec(f"unknown operator {op!r}")


def parse_clauses(spec: str) -> list[tuple[str, str]]:
    """``">=1.0, <2"`` -> ``[(">=", "1.0"), ("<", "2")]``; raises InvalidSpec."""
    out: list[tuple[str, str]] = []
    for part in (p for p in spec.split(",") if p.strip()):
        m = _CLAUSE_RE.match(part)
        if not m:
            raise InvalidSpec(f"not a PEP 440 specifier clause: {part.strip()!r}")
        op, ver = m.groups()
        if op != "===" and not ver.endswith(".*"):
            BuiltinVersion(ver)
        elif ver.endswith(".*"):
            BuiltinVersion(ver[:-2])
        out.append((op, ver))
    return out


def satisfies(version: str, spec: str, *, engine: str | None = None) -> bool:
    """Does ``version`` satisfy the PEP 440 ``spec`` (empty spec: anything)? Raises InvalidSpec."""
    if (engine or ENGINE) == "packaging" and _packaging() is not None:
        SpecifierSet, Version = _packaging()
        try:
            return SpecifierSet(spec).contains(Version(version), prereleases=True)
        except Exception as e:  # InvalidSpecifier / InvalidVersion
            raise InvalidSpec(str(e)) from e
    v = BuiltinVersion(version)
    return all(_clause_ok(v, op, t) for op, t in parse_clauses(spec))


def validate(spec: str, *, engine: str | None = None) -> None:
    """Raise InvalidSpec when ``spec`` is not a valid PEP 440 specifier."""
    if spec.strip():
        satisfies("0", spec, engine=engine)


def bounds(spec: str) -> tuple[bool, bool]:
    """(has a lower bound, has an upper bound) of a PEP 440 specifier."""
    clauses = parse_clauses(spec)
    lower = any(op in (">", ">=", "~=", "==", "===") for op, _ in clauses)
    upper = any(op in ("<", "<=", "~=", "==", "===") for op, _ in clauses)
    return lower, upper


def versions_in(spec: str) -> list[str]:
    return [v[:-2] if v.endswith(".*") else v for op, v in parse_clauses(spec) if op != "==="]


def bump(version: str, index: int) -> str:
    """``bump("1.4.2", 0) == "2"``, ``bump("1.4.2", 1) == "1.5"``."""
    v = BuiltinVersion(version)
    rel = list(v.raw_release) + [0] * (index + 1)
    epoch = f"{v.epoch}!" if v.epoch else ""
    return epoch + ".".join(map(str, rel[:index] + [rel[index] + 1]))


def _poetry_clause(c: str) -> str:
    c = c.strip()
    if c in ("", "*"):
        return ""
    if c.startswith("^"):
        v = c[1:].strip()
        rel = list(BuiltinVersion(v).raw_release)
        idx = next((i for i, x in enumerate(rel) if x != 0), len(rel) - 1)
        return f">={v},<{bump(v, idx)}"
    if c.startswith("~") and not c.startswith("~="):
        v = c[1:].strip()
        rel = BuiltinVersion(v).raw_release
        return f">={v},<{bump(v, 0 if len(rel) == 1 else 1)}"
    if re.match(r"^\d", c):  # a bare version, wildcard (1.2.*) included
        return f"=={c}"
    return re.sub(r"^(===|~=|==|!=|<=|>=|<|>)\s+", r"\1", c)


def to_pep440(constraint: str, style: str) -> str:
    """Translate a Poetry/Pipfile constraint (``style="key"``) to PEP 440; PEP 508 specs pass through."""
    text = constraint.strip().strip("()")
    if style != "key":
        return text
    if "||" in text:
        raise InvalidSpec(f"'||' alternatives cannot be expressed as one PEP 440 specifier: {constraint!r}")
    parts = [p for p in re.split(r",|\s+(?=[\^~<>=!\d])", text) if p.strip()]
    return ",".join(filter(None, (_poetry_clause(p) for p in parts)))
