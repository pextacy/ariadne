"""Static ReDoS analysis of one regex (private helper of ``redos``) and the optional timing probe.

The pattern is parsed with the stdlib's own regex parser (``re._parser``; ``sre_parse`` before
3.11) and its tree is checked for the shapes that make a backtracking engine exponential or
polynomial. Character classes are compared by evaluating them on a fixed sample alphabet
(printable ASCII plus a few non-ASCII letters, digits and spaces), so overlap tests are cheap,
deterministic and conservative.

* ``nested-quantifier``      an unbounded repeat inside another one, with no mandatory separator
                             whose characters the inner repeat cannot consume: ``(a+)+``,
                             ``(\\w+\\s?)*``, ``(x+x+)+``                                    exponential
* ``overlapping-alternation`` an unbounded repeat of alternatives that can match the same text:
                             ``(\\w|\\d)+``, ``(a|aa)*``, ``(x|x)*``                          exponential
* ``polynomial``             two adjacent unbounded repeats over overlapping characters with
                             only optional items between: ``\\s*.*\\s*``, ``\\d+\\d+``         polynomial

Possessive repeats and atomic groups never backtrack and are skipped. ``probe`` builds an attack
string for a finding (a minimal prefix, the ambiguous character pumped ``n`` times, a failing
character) and times the regex on growing ``n`` in an isolated ``python -I`` subprocess with a hard
timeout, so a catastrophic pattern can never hang the caller.
"""
from __future__ import annotations

import json
import string
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

try:  # Python >= 3.11
    from re import _constants as C  # type: ignore[attr-defined]
    from re import _parser as P  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - older Pythons
    import sre_constants as C  # type: ignore[no-redef]
    import sre_parse as P  # type: ignore[no-redef]

ALPHABET: tuple[str, ...] = tuple(dict.fromkeys(string.printable + "\x00éßΩжÄ٣  _"))
_ALL = frozenset(ALPHABET)
_LARGE = 16                     # a bounded repeat with max >= this counts as unbounded
_FAIL_CANDIDATES = ("!", "\x00", "\n", "#", "~", " ", "@", "Z", "0", "é")
_I, _S = 2, 16                  # re.IGNORECASE, re.DOTALL


@dataclass
class Issue:
    kind: str                   # nested-quantifier | overlapping-alternation | polynomial
    complexity: str             # exponential | polynomial
    detail: str
    pump: str                   # the character an attack repeats
    prefix: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.prefix = str(self.prefix) if self.prefix is not None else ""


def _ops(name: str) -> Any:
    return getattr(C, name, None)


LITERAL, NOT_LITERAL, ANY, IN = _ops("LITERAL"), _ops("NOT_LITERAL"), _ops("ANY"), _ops("IN")
BRANCH, SUBPATTERN, AT, CATEGORY = _ops("BRANCH"), _ops("SUBPATTERN"), _ops("AT"), _ops("CATEGORY")
MAX_REPEAT, MIN_REPEAT, POSSESSIVE_REPEAT = _ops("MAX_REPEAT"), _ops("MIN_REPEAT"), _ops("POSSESSIVE_REPEAT")
ASSERT, ASSERT_NOT, ATOMIC_GROUP = _ops("ASSERT"), _ops("ASSERT_NOT"), _ops("ATOMIC_GROUP")
GROUPREF, GROUPREF_EXISTS, NEGATE, RANGE = _ops("GROUPREF"), _ops("GROUPREF_EXISTS"), _ops("NEGATE"), _ops("RANGE")
REPEATS = (MAX_REPEAT, MIN_REPEAT)


def _category(cat: Any, ch: str) -> bool:
    name = str(cat)
    if "DIGIT" in name:
        hit = ch.isdecimal()
    elif "SPACE" in name:
        hit = ch.isspace()
    elif "WORD" in name:
        hit = ch.isalnum() or ch == "_"
    elif "LINEBREAK" in name:
        hit = ch == "\n"
    else:
        hit = False
    return not hit if "NOT" in name else hit


def _in_set(items: list[Any], ch: str, icase: bool) -> bool:
    cands = {c for c in (ch, ch.lower(), ch.upper()) if len(c) == 1} if icase else {ch}
    negate = False
    hit = False
    for op, av in items:
        if op is NEGATE:
            negate = True
        elif op is LITERAL:
            hit = hit or chr(av) in cands
        elif op is RANGE:
            hit = hit or any(av[0] <= ord(c) <= av[1] for c in cands)
        elif op is CATEGORY:
            hit = hit or _category(av, ch)
    return hit != negate


_CHAR_CACHE: dict[tuple[str, str, int], frozenset[str]] = {}


def item_chars(op: Any, av: Any, flags: int) -> frozenset[str]:
    """Sample characters a single-character item can match (empty for non-character items)."""
    key = (str(op), repr(av), flags & (_I | _S))
    hit = _CHAR_CACHE.get(key)
    if hit is None:
        if len(_CHAR_CACHE) > 20000:
            _CHAR_CACHE.clear()
        hit = _CHAR_CACHE[key] = _item_chars(op, av, flags)
    return hit


def _item_chars(op: Any, av: Any, flags: int) -> frozenset[str]:
    icase = bool(flags & _I)
    if op is LITERAL:
        c = chr(av)
        return frozenset(x for x in ALPHABET if x == c or (icase and x.lower() == c.lower())) or frozenset({c})
    if op is NOT_LITERAL:
        c = chr(av)
        return frozenset(x for x in ALPHABET if not (x == c or (icase and x.lower() == c.lower())))
    if op is ANY:
        return _ALL if flags & _S else _ALL - {"\n"}
    if op is IN:
        return frozenset(x for x in ALPHABET if _in_set(av, x, icase))
    return frozenset()


def _sub_flags(av: Any, flags: int) -> int:
    add, dele = (av[1] or 0), (av[2] or 0)
    return (flags | add) & ~dele


def nullable(seq: Any, flags: int = 0) -> bool:
    return all(_item_nullable(op, av, flags) for op, av in seq)


def _item_nullable(op: Any, av: Any, flags: int) -> bool:
    if op in (LITERAL, NOT_LITERAL, ANY, IN):
        return False
    if op is SUBPATTERN:
        return nullable(av[3], _sub_flags(av, flags))
    if op is ATOMIC_GROUP:
        return nullable(av, flags)
    if op is BRANCH:
        return any(nullable(b, flags) for b in av[1])
    if op in REPEATS or op is POSSESSIVE_REPEAT:
        return av[0] == 0 or nullable(av[2], flags)
    if op is GROUPREF_EXISTS:
        return nullable(av[1], flags) or av[2] is None or nullable(av[2], flags)
    return True  # AT, ASSERT, ASSERT_NOT, GROUPREF (may be empty)


def chars(seq: Any, flags: int = 0) -> frozenset[str]:
    """Every sample character that can appear in a match of ``seq``."""
    out: set[str] = set()
    for op, av in seq:
        out |= _item_all_chars(op, av, flags)
    return frozenset(out)


def _item_all_chars(op: Any, av: Any, flags: int) -> frozenset[str]:
    if op in (LITERAL, NOT_LITERAL, ANY, IN):
        return item_chars(op, av, flags)
    if op is SUBPATTERN:
        return chars(av[3], _sub_flags(av, flags))
    if op is ATOMIC_GROUP:
        return chars(av, flags)
    if op is BRANCH:
        return frozenset().union(*(chars(b, flags) for b in av[1]))
    if op in REPEATS or op is POSSESSIVE_REPEAT:
        return chars(av[2], flags)
    if op is GROUPREF_EXISTS:
        return chars(av[1], flags) | (chars(av[2], flags) if av[2] is not None else frozenset())
    if op is GROUPREF:
        return _ALL
    return frozenset()


def first(seq: Any, flags: int = 0) -> frozenset[str]:
    """Sample characters a match of ``seq`` can start with."""
    out: set[str] = set()
    for op, av in seq:
        if op in (LITERAL, NOT_LITERAL, ANY, IN):
            out |= item_chars(op, av, flags)
        elif op is SUBPATTERN:
            out |= first(av[3], _sub_flags(av, flags))
        elif op is ATOMIC_GROUP:
            out |= first(av, flags)
        elif op is BRANCH:
            for b in av[1]:
                out |= first(b, flags)
        elif op in REPEATS or op is POSSESSIVE_REPEAT:
            out |= first(av[2], flags)
        elif op is GROUPREF_EXISTS:
            out |= first(av[1], flags) | (first(av[2], flags) if av[2] is not None else set())
        elif op is GROUPREF:
            out |= _ALL
        if not _item_nullable(op, av, flags):
            break
    return frozenset(out)


def example(seq: Any, flags: int = 0, depth: int = 0) -> str:
    """A short string matching ``seq`` (best effort; used to reach a vulnerable repeat)."""
    if depth > 20:
        return ""
    out: list[str] = []
    for op, av in seq:
        if op in (LITERAL, NOT_LITERAL, ANY, IN):
            cs = sorted(item_chars(op, av, flags), key=lambda c: (not c.isalnum(), c))
            out.append(cs[0] if cs else "")
        elif op is SUBPATTERN:
            out.append(example(av[3], _sub_flags(av, flags), depth + 1))
        elif op is ATOMIC_GROUP:
            out.append(example(av, flags, depth + 1))
        elif op is BRANCH:
            out.append(min((example(b, flags, depth + 1) for b in av[1]), key=len))
        elif op in REPEATS or op is POSSESSIVE_REPEAT:
            out.append(example(av[2], flags, depth + 1) * min(av[0], 4))
        elif op is GROUPREF_EXISTS:
            out.append(example(av[1], flags, depth + 1))
    return "".join(out)


def _unbounded(av: Any) -> bool:
    return av[1] == C.MAXREPEAT or av[1] >= _LARGE


def _unwrap(seq: Any, flags: int) -> tuple[list[Any], int]:
    """Strip single-item capturing/non-capturing group wrappers."""
    items = list(seq)
    while len(items) == 1 and items[0][0] is SUBPATTERN:
        flags = _sub_flags(items[0][1], flags)
        items = list(items[0][1][3])
    return items, flags


def _inner_repeats(seq: Any, flags: int) -> list[tuple[Any, int, tuple[Any, Any]]]:
    """(body, flags, item) of every backtracking unbounded repeat inside ``seq`` (not through atomics)."""
    found: list[tuple[Any, int, tuple[Any, Any]]] = []
    for it in seq:
        op, av = it
        if op in REPEATS:
            if _unbounded(av) and not nullable(av[2], flags):
                found.append((av[2], flags, it))
            found += _inner_repeats(av[2], flags)
        elif op is SUBPATTERN:
            found += _inner_repeats(av[3], _sub_flags(av, flags))
        elif op is BRANCH:
            for b in av[1]:
                found += _inner_repeats(b, flags)
        elif op is GROUPREF_EXISTS:
            found += _inner_repeats(av[1], flags)
            if av[2] is not None:
                found += _inner_repeats(av[2], flags)
    return found


def _contains(item: tuple[Any, Any], target: tuple[Any, Any]) -> bool:
    if item is target:
        return True
    op, av = item
    subs: list[Any] = []
    if op is SUBPATTERN:
        subs = [av[3]]
    elif op in REPEATS or op is POSSESSIVE_REPEAT:
        subs = [av[2]]
    elif op is BRANCH:
        subs = list(av[1])
    elif op is ATOMIC_GROUP:
        subs = [av]
    elif op is GROUPREF_EXISTS:
        subs = [av[1]] + ([av[2]] if av[2] is not None else [])
    return any(_contains(x, target) for s in subs for x in s)


def _single_char(seq: Any, flags: int) -> frozenset[str] | None:
    items, flags = _unwrap(seq, flags)
    if len(items) == 1 and items[0][0] in (LITERAL, NOT_LITERAL, ANY, IN):
        return item_chars(items[0][0], items[0][1], flags)
    return None


def _char_seq(seq: Any, flags: int) -> list[frozenset[str]] | None:
    """Per-position character sets when ``seq`` is a fixed-length string of single characters."""
    items, flags = _unwrap(seq, flags)
    out: list[frozenset[str]] = []
    for op, av in items:
        if op in (LITERAL, NOT_LITERAL, ANY, IN):
            out.append(item_chars(op, av, flags))
        else:
            return None
    return out


def _pick(cs: frozenset[str] | set[str]) -> str:
    return sorted(cs, key=lambda c: (not c.isalnum(), c))[0] if cs else "a"


class Prefix:
    """The text leading to a sub-pattern, built only when an issue needs it."""

    def __init__(self, parent: "Prefix | None" = None, items: list[Any] | None = None, flags: int = 0) -> None:
        self.parent, self.items, self.flags = parent, items or [], flags

    def __str__(self) -> str:
        return (str(self.parent) if self.parent else "") + example(self.items, self.flags)

    def __add__(self, other: str) -> str:
        return str(self) + other


def _must_hold(items: list[Any], flags: int) -> bool:
    """True when ``items`` can make a match fail (a mandatory item or an anchor/assertion)."""
    return any(op in (AT, ASSERT, ASSERT_NOT) or not _item_nullable(op, av, flags) for op, av in items)


def analyze_seq(seq: Any, flags: int, prefix: Any, out: list[Issue], tail: bool = False) -> None:
    """``tail``: something after ``seq`` (in the enclosing pattern) can still fail."""
    items = list(seq)
    for idx, (op, av) in enumerate(items):
        here = Prefix(prefix, items[:idx], flags)
        sub_tail = tail or _must_hold(items[idx + 1:], flags) or op in REPEATS
        if op in REPEATS and _unbounded(av):
            _check_repeat(av[2], flags, here, out)
            analyze_seq(av[2], flags, here, out, sub_tail)
        elif op is SUBPATTERN:
            analyze_seq(av[3], _sub_flags(av, flags), here, out, sub_tail)
        elif op is BRANCH:
            for b in av[1]:
                analyze_seq(b, flags, here, out, sub_tail)
        elif op is GROUPREF_EXISTS:
            analyze_seq(av[1], flags, here, out, sub_tail)
        elif op in (ASSERT, ASSERT_NOT):
            analyze_seq(av[1], flags, here, out, sub_tail)
    _check_polynomial(items, flags, prefix, out, tail)


def _separated(seq: Any, inner: tuple[Any, Any], cin: frozenset[str], flags: int) -> bool:
    """True when, on the path from ``seq`` down to ``inner``, a mandatory item matches none of ``cin``."""
    for it in seq:
        op, av = it
        if it is inner:
            continue
        if _contains(it, inner):
            if op is SUBPATTERN and _separated(av[3], inner, cin, _sub_flags(av, flags)):
                return True
            if op is BRANCH and any(_separated(b, inner, cin, flags) for b in av[1]
                                    if any(_contains(x, inner) for x in b)):
                return True
            continue
        if not _item_nullable(op, av, flags) and not (_item_all_chars(op, av, flags) & cin):
            return True
    return False


def _check_repeat(body: Any, flags: int, prefix: str, out: list[Issue]) -> None:
    items, bflags = _unwrap(body, flags)
    # nested quantifier
    for inner_body, iflags, inner in _inner_repeats(items, bflags):
        cin = chars(inner_body, iflags)
        if cin and not _separated(items, inner, cin, bflags):
            out.append(Issue("nested-quantifier", "exponential", "an unbounded repeat inside another unbounded "
                             "repeat can split the same text in exponentially many ways", _pick(cin), prefix))
            return
    # overlapping alternation (also after the parser factored a common prefix: ``a|aa`` -> ``a(?:|a)``)
    body_first = first(items, bflags)
    for op, av in items:
        if op is BRANCH and _ambiguous_branch(av[1], bflags, out, prefix, body_first):
            return
    mandatory = [k for k, (op, av) in enumerate(items) if not _item_nullable(op, av, bflags)]
    if mandatory:
        for op, av in items[mandatory[-1] + 1:]:
            common = first([(op, av)], bflags) & body_first
            if common:
                out.append(Issue("overlapping-alternation", "exponential", "an optional tail of the repeated group "
                                 "can also start the next repetition (like `(a|aa)*`), so the text splits in "
                                 "exponentially many ways", _pick(common), prefix))
                return


def _ambiguous_branch(branches: Any, flags: int, out: list[Issue], prefix: str, fallback: frozenset[str]) -> bool:
    seqs = [_char_seq(b, flags) for b in branches]
    singles = [_single_char(b, flags) for b in branches]
    for i in range(len(branches)):
        for j in range(i + 1, len(branches)):
            common: frozenset[str] = frozenset()
            dup = seqs[i] is not None and seqs[i] == seqs[j]
            if dup:
                common = seqs[i][0] if seqs[i] else (fallback or frozenset({"a"}))
            elif singles[i] is not None and singles[j] is not None:
                common = singles[i] & singles[j]
            elif singles[i] is not None or singles[j] is not None:
                one, other = (singles[i], seqs[j]) if singles[i] is not None else (singles[j], seqs[i])
                if other and len(other) > 1 and all(cs & one for cs in other):
                    common = one & other[0]
            if common:
                out.append(Issue("overlapping-alternation", "exponential",
                                 "alternatives under an unbounded repeat " + ("are identical" if dup else
                                 "can match the same text") + ", so a failing match explores every combination",
                                 _pick(common), prefix, {"duplicate": dup}))
                return True
    return False


def _check_polynomial(items: list[Any], flags: int, prefix: Any, out: list[Issue], tail: bool) -> None:
    reps = [(k, av) for k, (op, av) in enumerate(items)
            if op in REPEATS and _unbounded(av) and _single_char(av[2], flags) is not None]
    for (k1, a1), (k2, a2) in zip(reps, reps[1:]):
        if not nullable(items[k1 + 1:k2], flags):
            continue
        if not (tail or _must_hold(items[k2 + 1:], flags)):
            continue  # nothing after the second repeat can fail: the first attempt succeeds
        common = (_single_char(a1[2], flags) or frozenset()) & (_single_char(a2[2], flags) or frozenset())
        if common:
            out.append(Issue("polynomial", "polynomial", "adjacent unbounded repeats over overlapping characters "
                             "make a failing match quadratic (or worse) in the input length", _pick(common),
                             str(Prefix(prefix, items[:k1], flags))))
            return


def analyze(pattern: str | bytes, flags: int = 0) -> list[Issue]:
    """ReDoS issues of ``pattern``; raises ``re.error`` when it does not parse."""
    import re

    if isinstance(pattern, bytes):
        pattern = pattern.decode("latin-1")
    parsed = P.parse(pattern, flags & ~re.DEBUG)
    gflags = parsed.state.flags | flags
    out: list[Issue] = []
    analyze_seq(parsed.data if hasattr(parsed, "data") else parsed, gflags, None, out)
    seen: set[tuple[str, str]] = set()
    unique: list[Issue] = []
    for issue in out:
        key = (issue.kind, issue.pump)
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    return unique


def fail_char(pattern: str | bytes, flags: int = 0) -> str:
    """A character the pattern can never consume (makes the attack string fail at the end)."""
    import re

    if isinstance(pattern, bytes):
        pattern = pattern.decode("latin-1")
    try:
        parsed = P.parse(pattern, flags & ~re.DEBUG)
    except (re.error, OverflowError, RecursionError):
        return "!"
    used = chars(parsed.data, parsed.state.flags | flags)
    return next((c for c in _FAIL_CANDIDATES if c not in used), "\x00")


_PROBE_CHILD = r"""
import json, re, sys, time
d = json.loads(sys.stdin.read())
pat = d["pattern"].encode("latin-1") if d["bytes"] else d["pattern"]
rx = re.compile(pat, d["flags"])
out = []
for n in d["sizes"]:
    s = d["prefix"] + d["pump"] * n + d["fail"]
    s = s.encode("latin-1", "replace") if d["bytes"] else s
    t = time.perf_counter()
    rx.search(s)
    dt = time.perf_counter() - t
    out.append([n, round(dt, 6)])
    print(json.dumps(out), flush=True)
    if dt > d["stop_s"]:
        break
"""


def probe(pattern: str | bytes, flags: int, issue: Issue, *, timeout_s: float = 3.0, stop_s: float = 0.25,
          python: str | None = None) -> dict[str, Any]:
    """Time the regex on growing attack strings in a subprocess; never hangs longer than ``timeout_s``."""
    is_bytes = isinstance(pattern, bytes)
    text = pattern.decode("latin-1") if is_bytes else pattern
    sizes = [10, 14, 18, 22, 26, 30] if issue.complexity == "exponential" else [1000, 2000, 4000, 8000, 16000]
    fail = fail_char(pattern, flags)
    payload = json.dumps({"pattern": text, "bytes": is_bytes, "flags": int(flags), "sizes": sizes,
                          "prefix": issue.prefix, "pump": issue.pump, "fail": fail,
                          "stop_s": stop_s})
    timings: list[list[float]] = []
    status = "ok"
    try:
        proc = subprocess.run([python or sys.executable, "-I", "-c", _PROBE_CHILD], input=payload,
                              capture_output=True, text=True, timeout=timeout_s, check=False)
        timings = _last_timings(proc.stdout)
        if proc.returncode != 0 and not timings:
            status = "error"
    except subprocess.TimeoutExpired as e:
        status = "timeout"
        timings = _last_timings(e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else e.stdout or "")
    slowest = max((t for _, t in timings), default=0.0)
    growth = None
    if len(timings) >= 2 and timings[0][1] > 0:
        growth = round(timings[-1][1] / max(timings[0][1], 1e-6), 1)
    confirmed = status == "timeout" or slowest > stop_s or (
        issue.complexity == "exponential" and growth is not None and growth > 100 and slowest > 0.01)
    return {"status": status, "timings": timings, "slowest_s": slowest, "growth": growth, "confirmed": confirmed,
            "attack": {"prefix_len": len(issue.prefix), "pump": issue.pump, "fail": repr(fail)}}


def _last_timings(out: str) -> list[list[float]]:
    """The last complete timings line of the child (a kill can cut the final line short)."""
    for line in reversed(out.splitlines()):
        if line.startswith("["):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return []
