"""Call-shape normalisation for the ``cluster`` feature (private helper of site_cluster.py).

A site's snippet is usually one line cut out of a larger statement (a parameter line, a
keyword argument, a ``) -> requests.Response:`` tail), so it is parsed with a few
syntactic repairs. The parsed tree is rewritten so that two sites with the same *call
shape* print identically:

* literals and local variable names become ``_`` (module roots seen in the run, builtins, ``self``/``cls``
  and CapitalisedNames such as classes and type hints are kept);
* callees keep their qualified name, keyword arguments are sorted;
* function and parameter names are masked.

When no repair parses, a regex tokeniser produces a masked token shape instead.
"""
from __future__ import annotations

import ast
import builtins
import keyword
import re
import textwrap
from dataclasses import dataclass, field

FRAGMENT_CALLEE = "__frag__"
_WRAP_DEF = "_f"
_KEEP_NAMES = (frozenset({"self", "cls"}) | frozenset(keyword.kwlist) | frozenset(keyword.softkwlist)
               | frozenset(n for n in dir(builtins) if not n.startswith("_")))
_CLAUSE_OPENERS = {"except": "try: pass", "finally": "try: pass", "elif": "if _: pass", "else": "if _: pass"}
_IGNORED_TOKENS = frozenset({"_", FRAGMENT_CALLEE, _WRAP_DEF, "pass", "def"})
_TOKEN_RE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*=?|\d[\w.]*|'(?:\\.|[^'\\])*'?|\"(?:\\.|[^\"\\])*\"?|\S")


@dataclass
class CallInfo:
    """One call found in a snippet: qualified callee, positional arg count, keyword names."""
    callee: str
    n_args: int
    keywords: list[str]


@dataclass
class Shape:
    """The normalised form of one snippet."""
    key: str                                   # canonical masked rendering; equal key = same shape
    parsed: bool                               # False when the regex fallback was used
    calls: list[CallInfo] = field(default_factory=list)
    kind: str = "text"                         # statement kind: Assign, Import, Fragment, Signature...

    def tokens(self) -> frozenset[str]:
        """Token set for the Jaccard merge: statement kind, callees, identifiers, ``kw=`` markers."""
        out: set[str] = {f"<{self.kind}>"} | {f"{c.callee}()" for c in self.calls}
        for tok in re.findall(r"[A-Za-z_][\w.]*=?", self.key):
            name = tok.rstrip("=")
            if name in _IGNORED_TOKENS:
                continue
            out.add(tok)
            if "." in name:
                out.update(p for p in name.split(".") if p not in _IGNORED_TOKENS)
        return frozenset(out)


class _Masker(ast.NodeTransformer):
    """Rewrite a tree in place so that only its call shape survives ``ast.unparse``."""

    def __init__(self, known: frozenset[str]):
        self.known = known
        self.calls: list[CallInfo] = []

    def _keep(self, name: str) -> bool:
        return name in self.known or name in _KEEP_NAMES or name[:1].isupper()

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        return node if node.value is Ellipsis else self._mask(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
        return self._mask(node)

    @staticmethod
    def _mask(node: ast.expr) -> ast.AST:
        return ast.copy_location(ast.Name(id="_", ctx=ast.Load()), node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if not self._keep(node.id):
            node.id = "_"
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        if node.arg not in ("self", "cls"):
            node.arg = "_"
        self.generic_visit(node)
        return node

    def _visit_def(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        node.name = "_"
        self.generic_visit(node)
        return node

    visit_FunctionDef = _visit_def
    visit_AsyncFunctionDef = _visit_def

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.name:
            node.name = "_"
        self.generic_visit(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if isinstance(node.func, ast.Name):
            callee = node.func.id                  # a called bare name is an API, keep it
        else:
            node.func = self.visit(node.func)
            callee = ast.unparse(node.func)
        node.args = [self.visit(a) for a in node.args]
        node.keywords = sorted((self.visit(k) for k in node.keywords), key=lambda k: (k.arg is None, k.arg or ""))
        self.calls.append(CallInfo(callee="<fragment>" if callee == FRAGMENT_CALLEE else callee,
                                   n_args=len(node.args), keywords=[k.arg or "**" for k in node.keywords]))
        return node


def _repairs(snippet: str) -> list[str]:
    """Candidate parseable variants of a (possibly partial) snippet, most natural first."""
    base = textwrap.dedent(snippet).strip()
    flat = " ".join(line.strip() for line in base.splitlines() if line.strip())
    out: list[str] = []
    for b in dict.fromkeys((base, flat)):
        bare = b.rstrip(",;").rstrip()
        frag = [f"{FRAGMENT_CALLEE}({bare})", f"{FRAGMENT_CALLEE}({b}"]
        natural = [bare, b]
        out += (frag + natural) if b.endswith(",") and re.match(r"^\*{0,2}\w+=", b) else (natural + frag)
        out += [f"{bare})", f"{b.rstrip(':')}: pass", f"def {_WRAP_DEF}({b} pass",
                f"def {_WRAP_DEF}({bare}): pass"]
        if b.startswith("@"):
            out.append(f"{b}\ndef {_WRAP_DEF}(): pass")
        opener = _CLAUSE_OPENERS.get(b.split(" ", 1)[0].rstrip(":"))
        if opener:
            out.append(f"{opener}\n{b.rstrip(':')}: pass")
    return list(dict.fromkeys(v for v in out if v))


def _parse(snippet: str) -> ast.Module | None:
    for variant in _repairs(snippet):
        try:
            return ast.parse(variant)
        except (SyntaxError, ValueError):
            continue
    return None


def _token_shape(snippet: str, known: frozenset[str]) -> str:
    """Fallback for unparseable text: regex tokens with literals and local names masked."""
    parts: list[str] = []
    for tok in _TOKEN_RE.findall(snippet):
        if tok[0] in "'\"" or tok[0].isdigit():
            parts.append("_")
        elif tok[0].isalpha() or tok[0] == "_":
            name = tok.rstrip("=")
            root = name.split(".")[0]
            if tok.endswith("=") or "." in name or root in known or root in _KEEP_NAMES or root[:1].isupper():
                parts.append(tok)
            else:
                parts.append("_")
        else:
            parts.append(tok)
    return " ".join(parts)


def normalise(snippet: str, known: frozenset[str] = frozenset(), *, python: bool = True) -> Shape:
    """The call shape of ``snippet``; ``known`` names (module roots) are never masked."""
    tree = _parse(snippet) if python else None
    if tree is None:
        return Shape(key="~ " + _token_shape(snippet.strip(), known), parsed=False)
    masker = _Masker(known)
    tree = masker.visit(tree)
    text = ast.unparse(tree)
    key = " ".join(line.strip() for line in text.splitlines() if line.strip())
    return Shape(key=key, parsed=True, calls=masker.calls, kind=_kind(tree))


def _kind(tree: ast.Module) -> str:
    """The snippet's statement kind, seeing through the repair wrappers."""
    if not tree.body:
        return "empty"
    node = tree.body[-1] if isinstance(tree.body[0], ast.Try | ast.If) and len(tree.body) > 1 else tree.body[0]
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
            and isinstance(node.value.func, ast.Name) and node.value.func.id == FRAGMENT_CALLEE:
        return "Fragment"
    if isinstance(node, ast.FunctionDef) and node.name == "_" and not node.decorator_list:
        return "Signature"
    return type(node).__name__


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """|a & b| / |a | b|; two empty sets are identical (1.0)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
