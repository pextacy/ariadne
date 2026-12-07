"""Rewrite simple ``"..." % (a, b)`` and ``"...{}".format(x)`` expressions to f-strings, when safe.

Usage::

    ariadne fstring-upgrade --repo path/to/repo                   # dry run: JSON with changes, skips, diff
    ariadne fstring-upgrade --repo R --format diff                # unified diff only
    ariadne fstring-upgrade --repo R src/pkg/mod.py --write       # rewrite in place
    ariadne fstring-upgrade --repo R --check                      # exit 1 when something would change

A rewrite happens only when the result is equivalent and stays valid before Python 3.12:

* the receiver/left operand is one plain string literal (no bytes, no f-string, no implicit
  concatenation, no ``\\N{...}`` escape; ``u`` is dropped, ``r`` kept) and escapes do not change its fields;
* ``.format``: auto-numbered, indexed or named fields with optional ``.attr``/``[N]`` access, ``!r/!s/!a``
  and plain format specs (no nested ``{}`` in a spec); no ``*args``/``**kwargs``; every argument used;
* ``%``: the right side is a tuple literal with one item per conversion; ``%s %r %a`` (with width or
  precision through ``!s``/``!r``) and ``%f %e %g %x %o`` with their flags; ``%d``/``%i`` (they truncate
  floats), ``%c``, ``*`` widths and ``%(key)s`` mappings are skipped;
* every argument is a name, attribute, number, subscript or a call of those; calls and subscripts
  used more than once are skipped (their side effects would repeat); no argument text may contain
  the literal's quote character, a backslash, a newline or a comment.

Edits replace exactly the expression's source span (token-exact); everything else is untouched, the
result is re-parsed and its literal text checked, and a second run finds nothing to do. Skipped
candidates are listed with the reason. Exit codes: 0 ok, 1 ``--check`` with pending changes, 2 bad
input. Writes only with ``--write``. Config (``features.fstring-upgrade``): ``exclude_dirs``,
``convert_percent`` (true), ``convert_format`` (true).
"""
from __future__ import annotations

import argparse
import ast
import io
import re
import string
import tokenize
from typing import Any

FEATURE = {
    "name": "fstring-upgrade",
    "summary": "rewrite simple '%' formatting and str.format() calls to f-strings when provably safe "
               "(token-exact, diff dry-run, --write, skipped cases with reasons)",
    "commands": ["fstring-upgrade"],
}

DEFAULTS: dict[str, Any] = {"exclude_dirs": [], "convert_percent": True, "convert_format": True}
_PREFIX_RE = re.compile(r"^([A-Za-z]*)('''|\"\"\"|'|\")", re.S)
_REST_RE = re.compile(r"^(?:\.[A-Za-z_]\w*|\[\d+\])*$")
_PCT_RE = re.compile(r"%(?:\((?P<key>[^)]*)\))?(?P<flags>[-#0 +]*)(?P<width>\*|\d+)?(?:\.(?P<prec>\*|\d*))?"
                     r"(?P<len>[hlL])?(?P<conv>[diouxXeEfFgGcrsa%])")


class Skip(Exception):
    """A candidate that is not rewritten; the message is the reason."""


def _literal(seg: str) -> tuple[str, str, str]:
    """(prefix without u, quote, raw body) of a single plain string literal's source."""
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(seg).readline)
                if t.type not in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER, tokenize.COMMENT)]
    except (tokenize.TokenError, SyntaxError):
        raise Skip("literal could not be tokenized") from None
    if len(toks) != 1 or toks[0].type != tokenize.STRING:
        raise Skip("implicitly concatenated or parenthesized string literal")
    m = _PREFIX_RE.match(seg)
    if not m:
        raise Skip("unrecognised string literal")
    prefix, quote = m.group(1), m.group(2)
    if "b" in prefix.lower() or "f" in prefix.lower():
        raise Skip("bytes or f-string literal")
    body = seg[len(prefix) + len(quote):-len(quote)]
    if "r" not in prefix.lower() and "\\N{" in body:
        raise Skip("\\N{...} escape in the literal")
    return prefix.replace("u", "").replace("U", ""), quote, body


def _simple(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Constant):
        return node.value is None or isinstance(node.value, (int, float, bool))
    if isinstance(node, ast.Attribute):
        return _simple(node.value) and not isinstance(node.value, ast.Constant)
    if isinstance(node, ast.Subscript):
        return _simple(node.value) and isinstance(node.slice, (ast.Name, ast.Constant)) \
            and not isinstance(getattr(node.slice, "value", 0), (str, bytes))
    if isinstance(node, ast.Call):
        return (isinstance(node.func, (ast.Name, ast.Attribute)) and _simple(node.func)
                and all(_simple(a) for a in node.args) and all(k.arg and _simple(k.value) for k in node.keywords))
    return False


def _has_effects(node: ast.expr) -> bool:
    return any(isinstance(n, (ast.Call, ast.Subscript)) for n in ast.walk(node))


def _arg_text(node: ast.expr, txt: Any, quote: str) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        raise Skip("string literal argument")
    if not _simple(node):
        raise Skip(f"argument too complex ({type(node).__name__})")
    text = txt.segment(node)
    if "\n" in text or "\\" in text or "#" in text:
        raise Skip("argument spans lines or contains a backslash/comment")
    if quote[0] in text:
        raise Skip("argument contains the literal's quote character")
    if "{" in text or "}" in text:
        raise Skip("argument contains braces")
    return text


def _esc(literal: str) -> str:
    return literal.replace("{", "{{").replace("}", "}}")


def _no_comment(seg: str) -> None:
    try:
        if any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(seg).readline)):
            raise Skip("comment inside the expression")
    except (tokenize.TokenError, SyntaxError):
        raise Skip("expression could not be tokenized") from None


def _verify(new: str, literal_parts: str, n_fields: int) -> None:
    try:
        node = ast.parse(new, mode="eval").body
    except SyntaxError:
        raise Skip("result does not parse") from None
    if not isinstance(node, ast.JoinedStr) and n_fields:
        raise Skip("result is not an f-string")
    values = node.values if isinstance(node, ast.JoinedStr) else [node]
    lit = "".join(v.value for v in values if isinstance(v, ast.Constant))
    fields = sum(isinstance(v, ast.FormattedValue) for v in values)
    if lit != literal_parts or fields != n_fields:
        raise Skip("verification of the rewritten literal failed")


def _fields(fmt: str) -> list[tuple[str, str | None, str | None, str | None]]:
    try:
        return list(string.Formatter().parse(fmt))
    except ValueError as e:
        raise Skip(f"invalid format string: {e}") from None


def convert_format(call: ast.Call, txt: Any) -> str:
    """The f-string for ``"...".format(...)``; Skip with a reason when unsafe."""
    lit = call.func.value  # type: ignore[attr-defined]
    prefix, quote, body = _literal(txt.segment(lit))
    raw, val = _fields(body), _fields(lit.value)
    if [(f, s, c) for _, f, s, c in raw] != [(f, s, c) for _, f, s, c in val]:
        raise Skip("escape sequences change the format fields")
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        raise Skip("*args or **kwargs")
    if not any(f is not None for _, f, _, _ in raw):
        raise Skip("no replacement fields")
    _no_comment(txt.segment(call))
    pos, kw = list(call.args), {k.arg: k.value for k in call.keywords}
    uses: dict[int | str, int] = {}
    auto = manual = False
    out: list[str] = []
    lit_text: list[str] = []
    counter = 0
    for (literal, field, spec, conv), (vlit, *_rest) in zip(raw, val):
        out.append(_esc(literal))
        lit_text.append(vlit)
        if field is None:
            continue
        m = re.match(r"^([^.\[]*)(.*)$", field)
        first, rest = m.group(1), m.group(2)  # type: ignore[union-attr]
        if not _REST_RE.match(rest):
            raise Skip("field uses a string key index or unusual access")
        key: int | str
        if first == "":
            auto, key, counter = True, counter, counter + 1
        elif first.isdigit():
            manual, key = True, int(first)
        elif first.isidentifier():
            key = first
        else:
            raise Skip(f"unsupported field name {field!r}")
        if auto and manual:
            raise Skip("mixes automatic and manual field numbering")
        node = pos[key] if isinstance(key, int) and key < len(pos) else kw.get(key) if isinstance(key, str) else None
        if node is None:
            raise Skip(f"no argument for field {field or key!r}")
        if spec and ("{" in spec or "}" in spec):
            raise Skip("nested replacement field in a format spec")
        if rest and isinstance(node, ast.Constant):
            raise Skip("attribute access on a literal argument")
        uses[key] = uses.get(key, 0) + 1
        piece = _arg_text(node, txt, quote) + rest
        out.append("{" + piece + (f"!{conv}" if conv else "") + (f":{spec}" if spec else "") + "}")
    used = set(uses)
    if set(range(len(pos))) | set(kw) != used:
        raise Skip("an argument is not used by the format string")
    for key, n in uses.items():
        node = pos[key] if isinstance(key, int) else kw[key]
        if n > 1 and _has_effects(node):
            raise Skip("call/subscript argument used more than once (duplicate side effects)")
    new = f"{prefix}f{quote}{''.join(out)}{quote}"
    _verify(new, "".join(lit_text), sum(1 for _, f, _, _ in raw if f is not None))
    return new


def _pct_specs(s: str) -> list[tuple[int, int, re.Match[str]]]:
    specs, i = [], 0
    while True:
        j = s.find("%", i)
        if j < 0:
            return specs
        m = _PCT_RE.match(s, j)
        if not m:
            raise Skip("unsupported % conversion")
        specs.append((j, m.end(), m))
        i = m.end()


def _pct_field(m: re.Match[str], expr: str) -> str:
    if m.group("key") is not None:
        raise Skip("%(key)s mapping formatting")
    flags, width, prec, conv = m.group("flags"), m.group("width") or "", m.group("prec"), m.group("conv")
    if width == "*" or prec == "*":
        raise Skip("* width or precision")
    if conv in "diu":
        raise Skip(f"%{conv} truncates floats, format() would raise")
    if conv == "c":
        raise Skip("%c conversion")
    precision = "" if prec is None else "." + (prec or "0")
    if conv in "sra":
        if set(flags) - {"-"}:
            raise Skip(f"flags {flags!r} on %{conv}")
        if not width and not precision:
            return "{" + expr + ("" if conv == "s" else f"!{conv}") + "}"
        align = "<" if "-" in flags else ">"
        return "{" + expr + f"!{conv}:{align if width else ''}{width}{precision}" + "}"
    align = "<" if "-" in flags else ""
    sign = "+" if "+" in flags else " " if " " in flags else ""
    alt = "#" if "#" in flags else ""
    zero = "0" if "0" in flags and not align else ""
    spec = f"{align}{sign}{alt}{zero}{width}{precision}{conv}"
    return "{" + expr + ":" + spec + "}"


def convert_percent(node: ast.BinOp, txt: Any) -> str:
    """The f-string for ``"..." % (a, b)``; Skip with a reason when unsafe."""
    prefix, quote, body = _literal(txt.segment(node.left))
    right = node.right
    if isinstance(right, ast.Dict):
        raise Skip("%(key)s mapping formatting")
    if not isinstance(right, ast.Tuple):
        raise Skip("right operand is not a tuple literal (it could be a tuple at runtime)")
    if any(isinstance(e, ast.Starred) for e in right.elts):
        raise Skip("starred tuple item")
    _no_comment(txt.segment(node))
    raw, val = _pct_specs(body), _pct_specs(node.left.value)  # type: ignore[attr-defined]
    if [m.group(0) for *_, m in raw] != [m.group(0) for *_, m in val]:
        raise Skip("escape sequences change the % conversions")
    args = [s for s in raw if s[2].group("conv") != "%"]
    if not args:
        raise Skip("no conversions")
    for *_, m in args:
        _pct_field(m, "x")          # unsupported conversions are reported before the count check
    if len(args) != len(right.elts):
        raise Skip("number of conversions and tuple items differ")
    out, lit, pos, vpos, k = [], [], 0, 0, 0
    for (a, b, m), (va, vb, _) in zip(raw, val):
        out.append(_esc(body[pos:a]))
        lit.append(node.left.value[vpos:va])  # type: ignore[attr-defined]
        pos, vpos = b, vb
        if m.group("conv") == "%":
            if m.group(0) != "%%":
                raise Skip("flags on %%")
            out.append("%")
            lit.append("%")
            continue
        out.append(_pct_field(m, _arg_text(right.elts[k], txt, quote)))
        k += 1
    out.append(_esc(body[pos:]))
    lit.append(node.left.value[vpos:])  # type: ignore[attr-defined]
    new = f"{prefix}f{quote}{''.join(out)}{quote}"
    _verify(new, "".join(lit), len(args))
    return new


def _candidates(tree: ast.Module, opts: dict[str, Any]) -> list[tuple[str, ast.expr]]:
    out: list[tuple[str, ast.expr]] = []
    for n in ast.walk(tree):
        if (opts.get("convert_format", True) and isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "format" and isinstance(n.func.value, ast.Constant)
                and isinstance(n.func.value.value, str)):
            out.append(("format", n))
        elif (opts.get("convert_percent", True) and isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod)
              and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str)):
            out.append(("percent", n))
    return out


def rewrite_source(text: str, tree: ast.Module, opts: dict[str, Any] | None = None
                   ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """(new text, changes, skipped) for one module."""
    from ariadne.features._pyversion_files import Text, apply_edits, redact

    opts = opts or DEFAULTS
    txt = Text(text)
    done: list[tuple[int, int, str, dict[str, Any]]] = []
    skipped: list[dict[str, Any]] = []
    for kind, node in _candidates(tree, opts):
        seg = txt.segment(node)
        info = {"line": node.lineno, "kind": kind, "text": redact(seg.splitlines()[0] if seg else "")[:160]}
        try:
            new = convert_format(node, txt) if kind == "format" else convert_percent(node, txt)  # type: ignore[arg-type]
        except Skip as e:
            skipped.append({**info, "reason": str(e)})
            continue
        done.append((txt.start(node), txt.end(node), new,
                     {"line": node.lineno, "kind": kind, "old": redact(seg)[:200], "new": redact(new)[:200]}))
    keep = []
    for s, e, new, info in done:
        if any(s2 >= s and e2 <= e and (s2, e2) != (s, e) for s2, e2, *_ in done):
            skipped.append({"line": info["line"], "kind": info["kind"], "text": info["old"][:160],
                            "reason": "contains another rewritable expression (that one is rewritten)"})
            continue
        keep.append((s, e, new, info))
    keep.sort(key=lambda k: k[0])
    skipped.sort(key=lambda s: s["line"])
    return apply_edits(text, [(s, e, n) for s, e, n, _ in keep]), [k[3] for k in keep], skipped


def cmd_fstring_upgrade(args: argparse.Namespace) -> int:
    from ariadne.features._pyversion_files import collect, emit_rewrite, load_conf, run_rewriter

    opts = load_conf(args, "fstring-upgrade", DEFAULTS)
    root, sources = collect(args.repo, args.paths, args.include, args.exclude, opts.get("exclude_dirs") or [])
    rep = run_rewriter(sources, lambda text, tree, rel: rewrite_source(text, tree, opts), write=args.write)
    rep = {"repo": str(root), "n_files": len(sources), **rep}
    return emit_rewrite(args, "f-string upgrade", rep)


def register(sub: Any) -> None:
    from ariadne.features._pyversion_files import add_rewrite_args

    p = sub.add_parser("fstring-upgrade", help="rewrite simple %% / str.format() expressions to f-strings",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_rewrite_args(p)
    p.set_defaults(func=cmd_fstring_upgrade)
