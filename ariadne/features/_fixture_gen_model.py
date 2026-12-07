"""Data model for ``ariadne fixture``: source-API entries, generated lines and import binders.

An :class:`Api` is one ``spec.source_api`` entry split into the importable module path
and the attribute chain below it (``requests.exceptions.Timeout`` -> module
``requests.exceptions``, rest ``("Timeout",)``; ``datetime.datetime.utcnow`` -> module
``datetime``, rest ``("datetime", "utcnow")``). A :class:`Binder` is one import style for
one generated module: it hands out the expression text that names an API in that module
(``requests.get``, ``rq.get``, ``get``, ``req_get``...) and renders the matching import
statements as :class:`Line` objects, each import's first line marked as a true site.
"""
from __future__ import annotations

import builtins
import importlib.util
import keyword
import random
import re
import sys
from dataclasses import dataclass, field
from typing import Literal

ApiKind = Literal["function", "class", "exception", "constant"]
SiteKind = Literal["usage", "import"]

# Leaf names the generated conftest also turns into real exception classes (kept in sync by
# embedding this pattern into the conftest it renders).
EXCEPTION_PATTERN = r"(Error|Exception|Timeout|Redirects|Warning|NotFound|Exit|Interrupt|Failure)$"
_EXC_RX = re.compile(EXCEPTION_PATTERN)

# Identifiers the templates use as plain names; an imported binding must never shadow them,
# because the AST ground truth is scope-unaware and would count every such Name as a usage.
TEMPLATE_NAMES: frozenset[str] = frozenset({
    "annotations", "logging", "log", "url", "urls", "payload", "resp", "result", "results", "client",
    "exc", "params", "retries", "attempt", "timeout_s", "headers", "status", "kind", "obj", "sender",
    "items", "item", "path", "base_url", "self", "pytest", "sys", "types", "importlib", "conftest",
    "source", "value", "values", "settings", "count", "label", "seen", "text", "key", "args", "kwargs",
    "mod", "api_calls",
})
# Modules the generated scaffolding imports; a spec migrating away from one cannot be faked safely.
SCAFFOLD_MODULES: frozenset[str] = frozenset({"logging", "pytest", "sys", "types", "importlib", "re", "__future__"})
_RESERVED: frozenset[str] = TEMPLATE_NAMES | frozenset(keyword.kwlist) | frozenset(dir(builtins)) - {
    # builtins a library may legitimately rebind (requests.ConnectionError ...); templates never use them
    "ConnectionError", "TimeoutError", "Warning", "DeprecationWarning",
}

def reserved(name: str) -> bool:
    """True if binding ``name`` would collide with template names, keywords or builtins."""
    return name in _RESERVED


STYLES: tuple[str, ...] = ("plain", "alias", "from", "mixed", "guarded", "star")


@dataclass(frozen=True)
class Api:
    """One ``source_api`` entry: ``module`` is importable, ``rest`` the attribute chain below it."""
    entry: str
    module: str
    rest: tuple[str, ...]
    kind: ApiKind

    @property
    def root(self) -> str:
        return self.module.split(".", 1)[0]

    @property
    def leaf(self) -> str:
        return self.rest[-1]


@dataclass
class Line:
    """One generated source line; ``symbols`` non-empty marks a true site (kind usage/import)."""
    text: str
    symbols: tuple[str, ...] = ()
    kind: SiteKind | None = None
    shape: str = ""
    decoy: str = ""


def site(text: str, *apis: Api, shape: str = "") -> Line:
    """A line where one or more source-API chains start."""
    return Line(text, tuple(dict.fromkeys(a.entry for a in apis)), "usage", shape)


def decoy(text: str, kind: str) -> Line:
    """A line that mentions the source API textually but is not a usage."""
    return Line(text, decoy=kind)


def plain(text: str = "") -> Line:
    return Line(text)


def _is_stdlib_present(root: str) -> bool:
    return root in sys.stdlib_module_names and importlib.util.find_spec(root) is not None


def split_module(entry: str) -> tuple[str, tuple[str, ...]]:
    """Importable module path and attribute chain of a dotted ``entry``.

    Stdlib roots that are installed are probed with ``importlib.util.find_spec`` (cheap and
    side-effect free for the stdlib); anything else uses the convention that module path
    components are lower case and stop at the first capitalised component.
    """
    parts = entry.split(".")
    n = 1
    if _is_stdlib_present(parts[0]):
        while n < len(parts) - 1:
            try:
                found = importlib.util.find_spec(".".join(parts[: n + 1]))
            except (ImportError, AttributeError, ValueError):
                found = None
            if found is None:
                break
            n += 1
    else:
        while n < len(parts) - 1 and parts[n][:1].islower():
            n += 1
    return ".".join(parts[:n]), tuple(parts[n:])


def classify(leaf: str, module: str) -> ApiKind:
    """Function / class / exception / constant, from the leaf name's shape."""
    if leaf[:1].isupper() and (_EXC_RX.search(leaf) or module.rsplit(".", 1)[-1] in ("exceptions", "errors")):
        return "exception"
    if leaf.isupper() and len(leaf) > 1:
        return "constant"
    return "class" if leaf[:1].isupper() else "function"


def parse_apis(entries: list[str]) -> tuple[list[Api], list[str]]:
    """Usable :class:`Api` objects for ``entries`` plus the entries skipped (with reasons)."""
    apis: list[Api] = []
    skipped: list[str] = []
    for entry in sorted({e.strip() for e in entries if e and e.strip()}):
        parts = entry.split(".")
        if len(parts) < 2 or not all(p.isidentifier() and not keyword.iskeyword(p) for p in parts):
            skipped.append(f"{entry}: needs a dotted module.attribute path of identifiers")
            continue
        if parts[0] in SCAFFOLD_MODULES:
            skipped.append(f"{entry}: module {parts[0]!r} is used by the generated scaffolding")
            continue
        module, rest = split_module(entry)
        apis.append(Api(entry, module, rest, classify(rest[-1], module)))
    return apis, skipped


def module_paths(entries: list[str]) -> list[str]:
    """Every module path (and parent package) the ``entries`` live in, sorted."""
    out: set[str] = set()
    for entry in entries:
        parts = entry.split(".")
        if len(parts) < 2 or not all(p.isidentifier() for p in parts):
            continue
        module, _ = split_module(entry)
        mparts = module.split(".")
        out.update(".".join(mparts[: i + 1]) for i in range(len(mparts)))
    return sorted(out)


def module_alias(root: str) -> str:
    """``import <root> as <alias>``: a short, valid, non-reserved alias."""
    for cand in (root[:3], root[:4], f"{root}_lib"):
        if cand != root and cand.isidentifier() and not reserved(cand):
            return cand
    return f"{root}_mod"


@dataclass
class Binder:
    """One module's import style; ``ref`` records what must be imported for each API used."""
    style: str
    rng: random.Random
    star_module: str = ""
    star_names: frozenset[str] = frozenset()
    roots: frozenset[str] = frozenset()  # top-level API modules: a from-import must not rebind one
    _plain: set[str] = field(default_factory=set)          # module paths imported with `import x`
    _from: dict[tuple[str, str], str] = field(default_factory=dict)  # (module, name) -> bound name

    def accepts(self, api: Api) -> bool:
        if self.style == "star":
            return api.module == self.star_module and len(api.rest) == 1
        return True

    def bound_names(self) -> set[str]:
        """Plain Names this module binds through its imports (whatever ``ref`` handed out so far)."""
        roots = {m.split(".", 1)[0] for m in self._plain}
        names = {module_alias(r) for r in roots} if self.style == "alias" else roots
        names |= set(self._from.values())
        if self.style == "star":
            names |= self.star_names
        return names

    def ref(self, api: Api) -> str:
        """Expression text naming ``api`` in this module."""
        if not self.accepts(api):
            raise ValueError(f"{self.style} binder cannot name {api.entry}")
        if self.style == "star":
            return api.leaf
        if self.style == "from" or (self.style == "mixed" and api.kind == "exception"):
            return self._from_ref(api)
        self._plain.add(api.module)
        dotted = f"{api.module}.{'.'.join(api.rest)}"
        if self.style == "alias":
            return f"{module_alias(api.root)}{dotted[len(api.root):]}"
        return dotted

    def _from_ref(self, api: Api) -> str:
        key = (api.module, api.rest[0])
        if key not in self._from:
            taken = set(self._from.values())
            name = api.rest[0]
            if reserved(name) or name in taken or name in self.roots or self.rng.random() < 0.3:
                name = f"{api.root[:3]}_{name}"
            while name in taken or reserved(name) or name in self.roots:
                name += "_"
            self._from[key] = name
        tail = api.rest[1:]
        return ".".join((self._from[key], *tail))

    def import_lines(self) -> list[Line]:
        """The import statements for every API ``ref`` handed out (first line of each is a site)."""
        lines: list[Line] = []
        if self.style == "star":
            lines.append(Line(f"from {self.star_module} import *  # noqa: F403",
                              (self.star_module,), "import", "star-import"))
        roots = sorted({m.split(".", 1)[0] for m in self._plain})
        for root in roots:
            subs = sorted(m for m in self._plain if m.startswith(root + "."))
            if self.style == "alias":
                lines.append(Line(f"import {root} as {module_alias(root)}", (root,), "import", "alias-import"))
            elif self.style == "guarded":
                lines += [plain("try:"),
                          Line(f"    import {root}", (root,), "import", "guarded-import"),
                          plain("except ImportError:  # pragma: no cover - optional dependency"),
                          plain(f"    {root} = None")]
            else:
                lines.append(Line(f"import {root}", (root,), "import", "plain-import"))
            if self.style != "alias":
                lines += [Line(f"import {s}", (s,), "import", "submodule-import") for s in subs]
        lines += self._from_import_lines()
        return lines

    def _from_import_lines(self) -> list[Line]:
        lines: list[Line] = []
        for module in sorted({m for m, _ in self._from}):
            names = sorted((n, b) for (m, n), b in self._from.items() if m == module)
            parts = [n if n == b else f"{n} as {b}" for n, b in names]
            symbols = tuple(f"{module}.{n}" for n, _ in names)
            if len(parts) <= 2:
                lines.append(Line(f"from {module} import {', '.join(parts)}", symbols, "import", "from-import"))
                continue
            lines.append(Line(f"from {module} import (", symbols, "import", "from-import-multiline"))
            lines += [plain(f"    {p},") for p in parts]
            lines.append(plain(")"))
        return lines


def star_candidates(apis: list[Api]) -> dict[str, frozenset[str]]:
    """Module path -> names ``from <module> import *`` would bind, for modules where that is safe."""
    roots = {a.root for a in apis}
    by_module: dict[str, set[str]] = {}
    for a in apis:
        if len(a.rest) == 1:
            by_module.setdefault(a.module, set()).add(a.leaf)
    return {m: frozenset(n) for m, n in by_module.items() if len(n) >= 2 and not (n & (_RESERVED | roots))}
