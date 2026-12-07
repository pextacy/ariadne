"""Near-duplicate function detection, to suggest a shared helper before migrating copy-pasted call sites.

Usage::

    python -m ariadne dupes --repo path/to/repo
    python -m ariadne dupes --run runs/<run> --focus-sites           # only groups holding a site function
    python -m ariadne dupes --repo R --threshold 0.7 --min-tokens 40 --out dupes.json

Each function or method (``min_tokens`` or longer, docstring dropped) is tokenized with ``tokenize``;
literals become ``STR``/``NUM`` and the function's own parameters and local variables become ``V`` (so
renamed copies still match) while attribute, call and global names stay. Token ``shingle``-grams are hashed
and summarized as a MinHash signature (numpy, ``num_perm`` hash functions); LSH banding (``bands``) yields
candidate pairs whose exact Jaccard similarity is then checked against ``threshold``. Pairs are merged into
groups (connected components).

Each group lists its members (path, qualified name, lines, tokens, run site lines), the minimum / mean
pairwise similarity, and a suggestion. With ``--run`` the groups holding a function with a site come first
and ``--focus-sites`` keeps only those; with a spec, the source_api entries each member uses are listed.
Exit code 0 (2 on bad input). Read-only; ``--out`` is the only write. Config (``features.dupes``):
``threshold`` (0.8), ``min_tokens`` (30), ``shingle`` (5), ``num_perm`` (128), ``bands`` (32), ``seed``,
``include_tests`` (false), ``exclude_dirs``, ``max_groups`` (100).
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import keyword
import textwrap
import tokenize
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "dupes",
    "summary": "near-duplicate functions (token shingles, numpy MinHash + LSH, exact Jaccard), focused on "
               "functions holding run sites, to suggest a shared helper before migrating",
    "commands": ["dupes"],
}

DEFAULTS: dict[str, Any] = {
    "threshold": 0.8, "min_tokens": 30, "shingle": 5, "num_perm": 128, "bands": 32, "seed": 7,
    "include_tests": False, "exclude_dirs": [], "max_groups": 100,
}

_PRIME = (1 << 31) - 1
_SKIP_TOKENS = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENCODING, tokenize.ENDMARKER,
                tokenize.INDENT, tokenize.DEDENT}
_FSTART = tokenize.FSTRING_START
_FEND = tokenize.FSTRING_END


@dataclass
class Func:
    path: str
    qualname: str
    start: int
    end: int
    tokens: list[str]
    shingles: set[int] = field(default_factory=set)
    site_lines: list[int] = field(default_factory=list)
    source_api: list[str] = field(default_factory=list)


def _local_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Parameters and names assigned in the function's own body."""
    a = node.args
    names = {p.arg for p in [*a.posonlyargs, *a.args, *a.kwonlyargs, *(x for x in (a.vararg, a.kwarg) if x)]}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            names.add(sub.id)
        elif isinstance(sub, ast.arg):
            names.add(sub.arg)
    return names


def _body_source(node: ast.FunctionDef | ast.AsyncFunctionDef, lines: list[str]) -> str:
    """Source of the function from its ``def`` line, docstring removed."""
    body = node.body
    first = body[0]
    if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str) and len(body) > 1):
        head = lines[node.lineno - 1: first.lineno - 1]
        rest = lines[(first.end_lineno or first.lineno): node.end_lineno]
        return "\n".join(head + rest)
    return "\n".join(lines[node.lineno - 1: node.end_lineno])


def normalized_tokens(source: str, local: set[str]) -> list[str]:
    """Token stream with literals and local names abstracted; layout tokens dropped."""
    out: list[str] = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(textwrap.dedent(source)).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return out
    prev, fdepth = "", 0
    for t in toks:
        if t.type == _FSTART:
            fdepth += 1
            if fdepth == 1:
                out.append("STR")
            continue
        if t.type == _FEND:
            fdepth -= 1
            continue
        if fdepth or t.type in _SKIP_TOKENS:
            continue
        if t.type == tokenize.STRING:
            out.append("STR")
        elif t.type == tokenize.NUMBER:
            out.append("NUM")
        elif t.type == tokenize.NAME and not keyword.iskeyword(t.string) and prev != "." and t.string in local:
            out.append("V")
        else:
            out.append(t.string)
        prev = t.string
    return out


def shingles(tokens: list[str], k: int) -> set[int]:
    if len(tokens) < k:
        return {zlib.crc32(" ".join(tokens).encode())} if tokens else set()
    return {zlib.crc32("\x1f".join(tokens[i:i + k]).encode()) for i in range(len(tokens) - k + 1)}


def minhash(sets: list[set[int]], num_perm: int, seed: int) -> Any:
    """(n, num_perm) uint64 MinHash signatures, universal hashing ``(a*x + b) mod 2^31-1``."""
    import numpy as np

    rng = np.random.default_rng(seed)
    a = rng.integers(1, _PRIME, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, _PRIME, size=num_perm, dtype=np.uint64)
    sig = np.full((len(sets), num_perm), np.iinfo(np.uint64).max, dtype=np.uint64)
    for i, s in enumerate(sets):
        if not s:
            continue
        x = np.fromiter((v % _PRIME for v in s), dtype=np.uint64, count=len(s))
        sig[i] = ((np.outer(x, a) + b) % _PRIME).min(axis=0)
    return sig


def lsh_pairs(sig: Any, bands: int) -> set[tuple[int, int]]:
    """Candidate pairs sharing at least one identical band of their signatures."""
    n, num_perm = sig.shape
    if bands < 1 or num_perm % bands:
        raise ValueError(f"bands ({bands}) must divide num_perm ({num_perm})")
    rows = num_perm // bands
    pairs: set[tuple[int, int]] = set()
    for b in range(bands):
        buckets: dict[bytes, list[int]] = {}
        for i in range(n):
            buckets.setdefault(sig[i, b * rows:(b + 1) * rows].tobytes(), []).append(i)
        for members in buckets.values():
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    pairs.add((members[x], members[y]))
    return pairs


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def _components(n: int, edges: list[tuple[int, int, float]]) -> list[list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, _ in edges:
        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in {x for e in edges for x in e[:2]}:
        groups.setdefault(find(i), []).append(i)
    return [sorted(g) for g in groups.values()]


def collect_functions(ctx: Any, opts: dict[str, Any]) -> tuple[list[Func], int, list[dict[str, str]]]:
    """Functions long enough to compare, with shingles, site lines and source_api uses."""
    from ariadne.features._typing_audit_common import (bindings, innermost_with_site, iter_functions,
                                                        matched_entry, parse_repo, resolve_chain, site_lines)

    files, errors = parse_repo(ctx.repo, list(opts["exclude_dirs"]))
    if not opts["include_tests"]:
        files = [f for f in files if not f.is_test]
    sites = site_lines(ctx.sites)
    out: list[Func] = []
    for pf in files:
        lines = pf.text.splitlines()
        with_sites = innermost_with_site(pf.tree, sites.get(pf.rel, set()))
        bind = bindings(pf.tree, ctx.entries) if ctx.entries else {}
        for qual, node, _ in iter_functions(pf.tree):
            toks = normalized_tokens(_body_source(node, lines), _local_names(node))
            if len(toks) < int(opts["min_tokens"]):
                continue
            apis = sorted({e for n in ast.walk(node) if isinstance(n, (ast.Name, ast.Attribute))
                           if (e := matched_entry(resolve_chain(n, bind), ctx.entries))}) if bind else []
            out.append(Func(pf.rel, qual, node.lineno, node.end_lineno or node.lineno, toks,
                            shingles(toks, int(opts["shingle"])), with_sites.get(qual, []), apis))
    return out, len(files), errors


def _group_record(funcs: list[Func], idx: list[int], sims: dict[tuple[int, int], float]) -> dict[str, Any]:
    vals = [sims[(i, j)] if (i, j) in sims else jaccard(funcs[i].shingles, funcs[j].shingles)
            for x, i in enumerate(idx) for j in idx[x + 1:]]
    members = [funcs[i] for i in idx]
    with_sites = [m for m in members if m.site_lines]
    apis = sorted({a for m in members for a in m.source_api})
    names = ", ".join(m.qualname for m in members[:4]) + (" ..." if len(members) > 4 else "")
    suggestion = (f"extract one shared helper for {names} and migrate it once"
                  + (f" ({sum(len(m.site_lines) for m in members)} run sites)" if with_sites else ""))
    return {
        "size": len(members),
        "similarity_min": round(min(vals), 3),
        "similarity_mean": round(sum(vals) / len(vals), 3),
        "contains_sites": bool(with_sites),
        "source_api": apis,
        "tokens": sum(len(m.tokens) for m in members),
        "suggestion": suggestion,
        "members": [{"path": m.path, "function": m.qualname, "start_line": m.start, "end_line": m.end,
                     "tokens": len(m.tokens), "site_lines": m.site_lines, "source_api": m.source_api}
                    for m in members],
    }


def find_dupes(ctx: Any, opts: dict[str, Any], focus_sites: bool) -> dict[str, Any]:
    funcs, n_files, errors = collect_functions(ctx, opts)
    edges: list[tuple[int, int, float]] = []
    n_candidates = 0
    if len(funcs) > 1:
        sig = minhash([f.shingles for f in funcs], int(opts["num_perm"]), int(opts["seed"]))
        candidates = lsh_pairs(sig, int(opts["bands"]))
        n_candidates = len(candidates)
        for i, j in sorted(candidates):
            sim = jaccard(funcs[i].shingles, funcs[j].shingles)
            if sim >= float(opts["threshold"]):
                edges.append((i, j, sim))
    sims = {(i, j): s for i, j, s in edges}
    groups = [_group_record(funcs, g, sims) for g in _components(len(funcs), edges)]
    if focus_sites:
        groups = [g for g in groups if g["contains_sites"]]
    groups.sort(key=lambda g: (not g["contains_sites"], -g["size"], -g["similarity_mean"], -g["tokens"]))
    limit = int(opts["max_groups"])
    return {
        "repo": str(ctx.repo),
        "spec": getattr(ctx.spec, "id", None),
        "run": str(ctx.run_dir) if ctx.run_dir else None,
        "files_scanned": n_files,
        "parse_errors": errors,
        "functions_compared": len(funcs),
        "candidate_pairs": n_candidates,
        "similar_pairs": len(edges),
        "params": {k: opts[k] for k in ("threshold", "min_tokens", "shingle", "num_perm", "bands")},
        "focus_sites": focus_sites,
        "n_groups": len(groups),
        "groups_with_sites": sum(g["contains_sites"] for g in groups),
        "functions_in_groups": sum(g["size"] for g in groups),
        "groups": groups[:limit],
        "truncated": len(groups) > limit,
    }


def _validate(opts: dict[str, Any]) -> None:
    if not 0 < float(opts["threshold"]) <= 1:
        raise ValueError("threshold must be in (0, 1]")
    for key in ("min_tokens", "shingle", "num_perm", "bands", "max_groups"):
        if int(opts[key]) < 1:
            raise ValueError(f"{key} must be >= 1")
    if int(opts["num_perm"]) % int(opts["bands"]):
        raise ValueError(f"bands ({opts['bands']}) must divide num_perm ({opts['num_perm']})")


def cmd_dupes(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._typing_audit_common import load_context

    opts = feature_config(_config(args), "dupes", DEFAULTS)
    for key in ("threshold", "min_tokens", "shingle", "num_perm", "bands", "max_groups"):
        if getattr(args, key) is not None:
            opts[key] = getattr(args, key)
    if args.include_tests:
        opts["include_tests"] = True
    if args.exclude_dir:
        opts["exclude_dirs"] = [*opts["exclude_dirs"], *args.exclude_dir]
    _validate(opts)
    ctx = load_context(args.repo, args.spec, args.run)
    if args.focus_sites and ctx.sites is None:
        raise ValueError("--focus-sites needs --run")
    report = find_dupes(ctx, opts, args.focus_sites)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    _emit(report)
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("dupes", help="near-duplicate functions (MinHash + Jaccard) to share a helper before "
                                     "migrating; groups with locations, similarity and run sites")
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="repo to scan (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None,
                   help="MigrationSpec JSON: list the source_api each member uses (default: the spec in --run)")
    p.add_argument("--run", type=Path, default=None, help="run dir whose site functions are put first")
    p.add_argument("--focus-sites", action="store_true", help="keep only groups holding a function with a site")
    p.add_argument("--threshold", type=float, default=None, help="minimum Jaccard similarity, 0-1 (default 0.8)")
    p.add_argument("--min-tokens", type=int, default=None, help="skip functions shorter than this (default 30)")
    p.add_argument("--shingle", type=int, default=None, help="tokens per shingle (default 5)")
    p.add_argument("--num-perm", type=int, default=None, help="MinHash hash functions (default 128)")
    p.add_argument("--bands", type=int, default=None, help="LSH bands, must divide --num-perm (default 32)")
    p.add_argument("--max-groups", type=int, default=None, help="cap the groups listed (default 100)")
    p.add_argument("--include-tests", action="store_true", help="also compare test functions")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.set_defaults(func=cmd_dupes)
