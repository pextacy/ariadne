"""Code templates for ``ariadne fixture``: usage shapes (true sites) and decoys (not sites).

Every shape builds a :class:`Block`: the source :class:`Line` objects (true sites marked
via ``site``), plus the pytest cases that exercise it. Test bodies use ``mod`` for the
module under test. Shapes only reach the source API through ``ctx.binder.ref`` (or their
own local import), so whatever import style the module uses, the lines they mark are
exactly the lines where an AST usage chain starts.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from ariadne.features._fixture_gen_model import Api, ApiKind, Binder, Line, decoy, plain, site


@dataclass
class Case:
    """One generated pytest function; ``calls_api`` asserts the fake recorded a call."""
    name: str
    body: list[str]
    calls_api: bool = False


@dataclass
class Block:
    lines: list[Line]
    cases: list[Case] = field(default_factory=list)


@dataclass
class Ctx:
    """What a shape may use: the module's noun, binder and the APIs it accepts by kind."""
    rng: random.Random
    noun: str
    binder: Binder
    pool: dict[ApiKind, list[Api]]
    method_names: list[str]
    extra_bound: set[str] = field(default_factory=set)

    def pick(self, kind: ApiKind, n: int = 1) -> list[Api]:
        apis = self.pool.get(kind, [])
        return self.rng.sample(apis, min(n, len(apis)))

    def ref(self, api: Api) -> str:
        return self.binder.ref(api)

    @property
    def cap(self) -> str:
        return "".join(p.title() for p in self.noun.split("_"))

    def method(self) -> str:
        return self.rng.choice(self.method_names) if self.method_names else "send"


@dataclass(frozen=True)
class Shape:
    name: str
    needs: dict[ApiKind, int]
    build: Callable[[Ctx], Block]
    doc: str


def _direct_call(c: Ctx) -> Block:
    (f,) = c.pick("function")
    fn = f"load_{c.noun}"
    return Block([
        plain(f"def {fn}(source: str) -> object:"),
        plain(f'    """Load one {c.noun} record."""'),
        site(f"    result = {c.ref(f)}(source)", f, shape="direct_call"),
        plain('    log.debug("loaded %s", source)'),
        plain("    return result"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}("{c.noun}-1") is not None'], True)])


def _multiline_call(c: Ctx) -> Block:
    (f,) = c.pick("function")
    fn = f"submit_{c.noun}"
    return Block([
        plain(f"def {fn}(source: str, *args: object, **kwargs: object) -> object:"),
        plain(f'    """Send a {c.noun} record; extra arguments pass through unchanged."""'),
        site(f"    return {c.ref(f)}(", f, shape="multiline_call"),
        plain("        source,"),
        plain("        *args,"),
        plain("        **kwargs,"),
        plain("    )"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}("{c.noun}-2", 1, flag=True) is not None'], True)])


def _paren_continuation(c: Ctx) -> Block:
    (f,) = c.pick("function")
    fn = f"probe_{c.noun}"
    return Block([
        plain(f"def {fn}(source: str) -> object:"),
        plain("    result = ("),
        site(f"        {c.ref(f)}(source)", f, shape="paren_continuation"),
        plain("    )"),
        plain("    return result"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}("{c.noun}-3") is not None'], True)])


def _chained_call(c: Ctx) -> Block:
    (f,) = c.pick("function")
    fn = f"describe_{c.noun}_source"
    return Block([
        plain(f"def {fn}(source: str) -> str:"),
        site(f"    return str({c.ref(f)}(source).value)", f, shape="chained_call"),
    ], [Case(f"test_{fn}", [f'assert isinstance(mod.{fn}("{c.noun}-4"), str)'], True)])


def _session_class(c: Ctx) -> Block:
    (k,) = c.pick("class")
    meth = c.method()
    cls = f"{c.cap}Client"
    return Block([
        plain(f"class {cls}:"),
        plain(f'    """Keeps one {k.leaf} alive for every {c.noun} call."""'),
        plain(""),
        plain("    def __init__(self, base_url: str) -> None:"),
        plain("        self.base_url = base_url"),
        site(f"        self._conn = {c.ref(k)}()", k, shape="session_class"),
        plain(""),
        plain("    def fetch(self, path: str) -> object:"),
        decoy(f"        return self._conn.{meth}(self.base_url + path)", "instance-method"),
        plain(""),
        plain("    def close(self) -> None:"),
        plain("        self._conn.close()"),
    ], [Case(f"test_{c.noun}_client", [
        f'client = mod.{cls}("https://example.invalid")',
        'assert client.fetch("/items") is not None',
        "client.close()",
    ], True)])


def _context_manager(c: Ctx) -> Block:
    (k,) = c.pick("class")
    fn = f"batch_{c.noun}"
    return Block([
        plain(f"def {fn}(items: list[str]) -> list[object]:"),
        plain("    results = []"),
        site(f"    with {c.ref(k)}() as client:", k, shape="context_manager"),
        plain("        for item in items:"),
        decoy(f"            results.append(client.{c.method()}(item))", "instance-method"),
        plain("    return results"),
    ], [Case(f"test_{fn}", [f'assert len(mod.{fn}(["a", "b"])) == 2'], True)])


def _exception_handler(c: Ctx) -> Block:
    (f,), (e,) = c.pick("function"), c.pick("exception")
    fn = f"safe_{c.noun}"
    return Block([
        plain(f"def {fn}(source: str) -> object | None:"),
        plain("    try:"),
        site(f"        return {c.ref(f)}(source)", f, shape="exception_handler"),
        site(f"    except {c.ref(e)} as exc:", e, shape="exception_handler"),
        plain(f'        log.warning("{c.noun} lookup failed: %s", exc)'),
        plain("        return None"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}("{c.noun}-5") is not None'], True)])


def _exception_tuple(c: Ctx) -> Block:
    (f,), (e1, e2) = c.pick("function"), c.pick("exception", 2)
    fn = f"guarded_{c.noun}"
    return Block([
        plain(f"def {fn}(source: str) -> object | None:"),
        plain("    try:"),
        site(f"        result = {c.ref(f)}(source)", f, shape="exception_tuple"),
        plain("    except ("),
        site(f"        {c.ref(e1)},", e1, shape="exception_tuple"),
        site(f"        {c.ref(e2)},", e2, shape="exception_tuple"),
        plain("    ) as exc:"),
        plain(f'        log.error("{c.noun} failed: %s", exc)'),
        plain("        return None"),
        plain("    return result"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}("{c.noun}-6") is not None'], True)])


def _retry_loop(c: Ctx) -> Block:
    (f,), excs = c.pick("function"), c.pick("exception", 2)
    fn = f"fetch_{c.noun}_with_retry"
    caught = f"({', '.join(c.ref(e) for e in excs)})" if len(excs) > 1 else c.ref(excs[0])
    return Block([
        plain(f"def {fn}(source: str, retries: int = 3) -> object | None:"),
        plain("    for attempt in range(retries):"),
        plain("        try:"),
        site(f"            return {c.ref(f)}(source)", f, shape="retry_loop"),
        site(f"        except {caught} as exc:", *excs, shape="retry_loop"),
        plain('            log.info("retry %d for %s: %s", attempt + 1, source, exc)'),
        plain("    return None"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}("{c.noun}-7") is not None'], True)])


def _raise_exception(c: Ctx) -> Block:
    (e,) = c.pick("exception")
    fn = f"ensure_{c.noun}_status"
    return Block([
        plain(f"def {fn}(status: int) -> None:"),
        plain(f'    """Raise when a {c.noun} call reports a failing status."""'),
        plain("    if status >= 400:"),
        site(f'        raise {c.ref(e)}(f"{c.noun} call failed with status {{status}}")', e, shape="raise_exception"),
    ], [Case(f"test_{fn}", [f"mod.{fn}(200)", "with pytest.raises(Exception):", f"    mod.{fn}(503)"])])


def _annotation(c: Ctx) -> Block:
    (k,) = c.pick("class")
    fn = f"summarize_{c.noun}"
    return Block([
        site(f"def {fn}(obj: {c.ref(k)}) -> str:", k, shape="annotation"),
        plain(f'    return f"{c.noun}: {{obj!r}}"'),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}(object()).startswith("{c.noun}")'])])


def _isinstance_check(c: Ctx) -> Block:
    (k,) = c.pick("class")
    fn = f"is_{c.noun}_handle"
    return Block([
        plain(f"def {fn}(obj: object) -> bool:"),
        site(f"    return isinstance(obj, {c.ref(k)})", k, shape="isinstance_check"),
    ], [Case(f"test_{fn}", [f"assert mod.{fn}(object()) is False"])])


def _default_arg(c: Ctx) -> Block:
    (f,) = c.pick("function")
    fn = f"run_{c.noun}"
    return Block([
        site(f"def {fn}(source: str, sender={c.ref(f)}) -> object:", f, shape="default_arg"),
        plain("    return sender(source)"),
    ], [Case(f"test_{fn}", [
        f'assert mod.{fn}("abc", sender=str.upper) == "ABC"',
        f'assert mod.{fn}("abc") is not None',
    ], True)])


def _dispatch_table(c: Ctx) -> Block:
    f1, f2 = c.pick("function", 2)
    table, fn = f"_{c.noun.upper()}_HANDLERS", f"dispatch_{c.noun}"
    return Block([
        plain(f"{table} = {{"),
        site(f'    "primary": {c.ref(f1)},', f1, shape="dispatch_table"),
        site(f'    "fallback": {c.ref(f2)},', f2, shape="dispatch_table"),
        plain("}"),
        plain(""),
        plain(""),
        plain(f"def {fn}(kind: str, source: str) -> object:"),
        plain(f"    return {table}[kind](source)"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}("fallback", "{c.noun}-8") is not None'], True)])


def _lambda_alias(c: Ctx) -> Block:
    (f,) = c.pick("function")
    name = f"{c.noun}_loader"
    return Block([
        site(f"{name} = lambda source: {c.ref(f)}(source)  # noqa: E731", f, shape="lambda_alias"),
    ], [Case(f"test_{name}", [f'assert mod.{name}("{c.noun}-9") is not None'], True)])


def _lazy_import(c: Ctx) -> Block:
    (f,) = c.pick("function")
    fn = f"lazy_{c.noun}"
    c.extra_bound.add(f.root)
    return Block([
        plain(f"def {fn}(source: str) -> object:"),
        plain('    """Import on first use to keep start-up fast."""'),
        Line(f"    import {f.module}", (f.module,), "import", "lazy_import"),
        site(f"    return {f.entry}(source)", f, shape="lazy_import"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}("{c.noun}-10") is not None'], True)])


def _constant_read(c: Ctx) -> Block:
    (k,) = c.pick("constant")
    fn = f"{c.noun}_flag"
    return Block([
        plain(f"def {fn}() -> object:"),
        site(f"    return {c.ref(k)}", k, shape="constant_read"),
    ], [Case(f"test_{fn}", [f"assert mod.{fn}() is not None"])])


SHAPES: dict[str, Shape] = {s.name: s for s in (
    Shape("direct_call", {"function": 1}, _direct_call, "result = api(x)"),
    Shape("multiline_call", {"function": 1}, _multiline_call, "call split over several lines"),
    Shape("paren_continuation", {"function": 1}, _paren_continuation, "call inside a parenthesised continuation"),
    Shape("chained_call", {"function": 1}, _chained_call, "api(x).attr chained on the result"),
    Shape("session_class", {"class": 1}, _session_class, "class keeping an API object; its method calls are not sites"),
    Shape("context_manager", {"class": 1}, _context_manager, "with api() as client: ..."),
    Shape("exception_handler", {"function": 1, "exception": 1}, _exception_handler, "try/except api.Error"),
    Shape("exception_tuple", {"function": 1, "exception": 2}, _exception_tuple, "except ( ... ) tuple over lines"),
    Shape("retry_loop", {"function": 1, "exception": 1}, _retry_loop, "retry loop catching API errors"),
    Shape("raise_exception", {"exception": 1}, _raise_exception, "raise api.Error(...)"),
    Shape("annotation", {"class": 1}, _annotation, "API class used only as a type annotation"),
    Shape("isinstance_check", {"class": 1}, _isinstance_check, "isinstance(obj, api.Class)"),
    Shape("default_arg", {"function": 1}, _default_arg, "API function as a default argument value"),
    Shape("dispatch_table", {"function": 2}, _dispatch_table, "dict of API functions over lines"),
    Shape("lambda_alias", {"function": 1}, _lambda_alias, "lambda wrapping an API call"),
    Shape("lazy_import", {"function": 1}, _lazy_import, "import inside a function body"),
    Shape("constant_read", {"constant": 1}, _constant_read, "API constant read"),
)}


def usable(shape: Shape, pool: dict[ApiKind, list[Api]]) -> bool:
    return all(len(pool.get(kind, [])) >= n for kind, n in shape.needs.items())


def module_docstring(noun: str, mentions: list[str]) -> list[Line]:
    """Module docstring; when ``mentions`` is set, a line naming the API (a docstring decoy)."""
    lines = [plain(f'"""{noun.replace("_", " ").title()} integration helpers.')]
    if mentions:
        lines += [plain(""), decoy(f"Historically this module called {' and '.join(mentions)} directly.", "docstring")]
    return [*lines, plain('"""')]


def decoy_blocks(c: Ctx, api: Api, shadow: Api | None, k: int) -> list[Block]:
    """Up to ``k`` decoy blocks mentioning ``api`` without using it (``shadow``: an unbound class leaf)."""
    builders: list[Callable[[], Block]] = [
        lambda: _decoy_comment(c, api), lambda: _decoy_string(c, api),
        lambda: _decoy_fstring(c, api), lambda: _decoy_attribute(c, api),
        lambda: _decoy_identifier(c, api),
    ]
    if shadow is not None:
        builders.append(lambda: _decoy_shadow_class(c, shadow))
    chosen = c.rng.sample(builders, min(k, len(builders)))
    return [b() for b in chosen]


def _decoy_comment(c: Ctx, api: Api) -> Block:
    return Block([decoy(f"# TODO: the {api.entry}(...) calls below predate the shared {c.noun} client.", "comment")])


def _decoy_string(c: Ctx, api: Api) -> Block:
    return Block([decoy(f'_{c.noun.upper()}_NOTE = "{api.entry} is wrapped here; do not call it directly"',
                        "string")])


def _decoy_fstring(c: Ctx, api: Api) -> Block:
    fn = f"{c.noun}_usage_hint"
    return Block([
        plain(f"def {fn}(count: int) -> str:"),
        decoy(f'    return f"{{count}} calls still go through {api.entry}()"', "fstring"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}(3).startswith("3 calls")'])])


def _decoy_attribute(c: Ctx, api: Api) -> Block:
    cls, fn = f"_{c.cap}Settings", f"{c.noun}_timeout"
    return Block([
        plain(f"class {cls}:"),
        decoy(f'    {api.root} = {{"timeout": 5, "retries": 2}}', "attribute-lookalike"),
        plain(""),
        plain(""),
        plain(f"def {fn}() -> int:"),
        decoy(f'    return {cls}.{api.root}["timeout"]', "attribute-lookalike"),
    ], [Case(f"test_{fn}", [f"assert mod.{fn}() == 5"])])


def _decoy_identifier(c: Ctx, api: Api) -> Block:
    name = f"{api.root}_{c.noun}_sent"
    return Block([decoy(f"{name}: int = 0  # counts outbound {c.noun} calls", "identifier-lookalike")],
                 [Case(f"test_{name}", [f"assert mod.{name} == 0"])])


def _decoy_shadow_class(c: Ctx, api: Api) -> Block:
    fn = f"make_{c.noun}_{api.leaf.lower()}"
    return Block([
        plain(f"class {api.leaf}:"),
        plain(f'    """Local value object that only shares its name with {api.entry}."""'),
        plain(""),
        plain("    def __init__(self, label: str) -> None:"),
        plain("        self.label = label"),
        plain(""),
        plain(""),
        decoy(f"def {fn}(label: str) -> {api.leaf}:", "shadow-class"),
        decoy(f"    return {api.leaf}(label)", "shadow-class"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}("x").label == "x"'])])


def clean_helper(noun: str) -> Block:
    """A pure helper for modules that never touch the source API."""
    fn = f"normalise_{noun}"
    return Block([
        plain(f"def {fn}(items: list[str]) -> list[str]:"),
        plain(f'    """Strip, de-duplicate and sort {noun} keys."""'),
        plain("    return sorted({item.strip() for item in items if item.strip()})"),
    ], [Case(f"test_{fn}", [f'assert mod.{fn}([" b", "a", "b "]) == ["a", "b"]'])])
