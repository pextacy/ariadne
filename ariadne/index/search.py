"""Candidate retrieval: hybrid (dense + sparse) search with RRF fusion and SIE rerank,
plus an exact-token lexical safety net so recall never drops below grep.

Public API:
    hybrid_search(store, sie, queries, cfg, log=NULL_LOG) -> list[Candidate]
    lexical_candidates(store, spec, log=NULL_LOG) -> list[Candidate]
    merge_candidates(a, b) -> list[Candidate]
"""
from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable

from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import Candidate, Chunk, MigrationSpec

if TYPE_CHECKING:  # imported for type hints only; avoids a hard import cycle at load time
    from ariadne.core.sie import SIE
    from ariadne.index.store import VectorStore

# Fused score given to every lexical hit. Any RRF score is at most
# n_lists / (rrf_k + 1) < 1 for realistic settings, so exact-token hits are never cut
# by a fused-score cut-off. ``merge_candidates`` orders by rerank score first, so a
# lexical-only hit (no rerank score) sorts after reranked hits but is always kept.
LEXICAL_FUSED_FLOOR = 1.0

_DEFAULTS: dict[str, Any] = {
    "dense_k": 100,
    "sparse_k": 100,
    "rrf_k": 60,
    "rerank_top_n": 60,
    "rerank_threshold": 0.05,
}

_IDENT = r"[A-Za-z_]\w*"
_DOTTED = rf"{_IDENT}(?:\.{_IDENT})*"
_IMPORT_RE = re.compile(r"^[ \t]*import[ \t]+([^#\n;]+)", re.M)
_FROM_RE = re.compile(rf"^[ \t]*from[ \t]+({_DOTTED})[ \t]+import[ \t]+(\([^)]*\)|[^#\n;]+)", re.M)


def _search_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    s = cfg.get("search", {}) or {}
    return {k: type(v)(s.get(k, v)) for k, v in _DEFAULTS.items()}


def _usage_counts(sie: "SIE") -> dict[str, tuple[int, int]]:
    """(live_calls, offline_calls) per capability, to tell which mode a call actually ran in."""
    return {cap: (int(u.get("live_calls", 0)), int(u.get("offline_calls", 0))) for cap, u in sie.usage().items()}


def _mode_since(sie: "SIE", before: dict[str, tuple[int, int]], capability: str) -> str:
    """"live", "offline" or "mixed" for the ``capability`` calls made since ``before``."""
    live0, off0 = before.get(capability, (0, 0))
    live1, off1 = _usage_counts(sie).get(capability, (0, 0))
    live, off = live1 - live0, off1 - off0
    if live and off:
        return "mixed"
    if live:
        return "live"
    if off:
        return "offline"
    return sie.mode


def _chunk_to_candidate(chunk: Chunk) -> Candidate:
    return Candidate(chunk_id=chunk.id, path=chunk.path, start_line=chunk.start_line, end_line=chunk.end_line)


def _rerank_text(chunk: Chunk) -> str:
    return f"# {chunk.path} :: {chunk.symbol} (lines {chunk.start_line}-{chunk.end_line})\n{chunk.text}"


def hybrid_search(
    store: "VectorStore",
    sie: "SIE",
    queries: list[str],
    cfg: dict[str, Any],
    log: EventLog = NULL_LOG,
) -> list[Candidate]:
    """Dense + sparse search for every query, reciprocal-rank fusion across all ranked
    lists, SIE rerank of the top ``search.rerank_top_n`` (each candidate scored against
    the query that contributed most to its fused score), keep ``>= rerank_threshold``.

    Returns candidates sorted by rerank score (desc), then fused score. Returns ``[]`` (and
    logs ``skipped``) when the store's embeddings are not comparable to the query vectors:
    store built in another mode/model, or SIE fell back to offline encode mid-run. The
    lexical safety net still covers recall in that case.
    """
    sc = _search_cfg(cfg)
    t0 = time.perf_counter()
    qs = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))

    def skip(reason: str) -> list[Candidate]:
        log.event("search.hybrid", queries=len(qs), chunks=len(store.chunks), fused=0, reranked=0, kept=0,
                  skipped=reason, store_mode=store.signature.get("mode"), mode=sie.mode,
                  ms=round((time.perf_counter() - t0) * 1000, 1))
        return []

    if not qs or not store.chunks:
        return skip("no queries" if not qs else "empty store")
    if not store.compatible(sie):
        # Vectors from different models/modes are not comparable; the lexical net still runs.
        return skip(f"store built in {store.signature.get('mode')!r} mode, SIE is {sie.mode!r}")

    before = _usage_counts(sie)
    encoded = sie.encode(qs, is_query=True, kinds=("dense", "sparse"))
    if len(encoded) != len(qs):
        raise RuntimeError(f"sie.encode returned {len(encoded)} results for {len(qs)} queries")
    encode_mode = _mode_since(sie, before, "encode")
    if encode_mode != store.signature.get("mode"):
        # SIE went down mid-run and encode fell back to offline vectors: not comparable to a live index.
        return skip(f"query encode ran {encode_mode!r}, store is {store.signature.get('mode')!r}")

    rrf_k = sc["rrf_k"]
    fused: dict[str, float] = defaultdict(float)
    dense_best: dict[str, float] = {}
    sparse_best: dict[str, float] = {}
    # per chunk: query -> summed RRF contribution, to pick its best-matching query
    contrib: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    n_lists = 0

    for q, enc in zip(qs, encoded):
        lists: list[tuple[str, list[tuple[str, float]]]] = []
        if enc.get("dense") is not None:
            lists.append(("dense", store.dense_search(enc["dense"], sc["dense_k"])))
        if enc.get("sparse"):
            lists.append(("sparse", store.sparse_search(enc["sparse"], sc["sparse_k"])))
        for kind, hits in lists:
            n_lists += 1
            best = dense_best if kind == "dense" else sparse_best
            for rank, (cid, score) in enumerate(hits, start=1):
                if cid not in store.chunks:
                    continue
                r = 1.0 / (rrf_k + rank)
                fused[cid] += r
                contrib[cid][q] += r
                best[cid] = max(best.get(cid, float("-inf")), float(score))

    ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    top = ranked[: sc["rerank_top_n"]]

    candidates: dict[str, Candidate] = {}
    by_query: dict[str, list[str]] = defaultdict(list)
    for cid, fscore in top:
        c = _chunk_to_candidate(store.chunks[cid])
        c.fused_score = fscore
        c.dense_score = dense_best.get(cid, 0.0)
        c.sparse_score = sparse_best.get(cid, 0.0)
        qc = contrib[cid]
        c.matched_queries = sorted(qc, key=lambda q: -qc[q])
        candidates[cid] = c
        by_query[c.matched_queries[0]].append(cid)

    for q, cids in by_query.items():
        scores = sie.score(q, [_rerank_text(store.chunks[cid]) for cid in cids])
        if len(scores) != len(cids):
            raise RuntimeError(f"sie.score returned {len(scores)} scores for {len(cids)} items")
        for cid, s in zip(cids, scores):
            candidates[cid].rerank_score = float(s)

    thr = sc["rerank_threshold"]
    kept = [c for c in candidates.values() if (c.rerank_score or 0.0) >= thr]
    kept.sort(key=lambda c: (-(c.rerank_score or 0.0), -c.fused_score, c.chunk_id))

    log.event(
        "search.hybrid",
        queries=len(qs),
        ranked_lists=n_lists,
        chunks=len(store.chunks),
        fused=len(fused),
        reranked=len(candidates),
        rerank_calls=len(by_query),
        kept=len(kept),
        dropped_below_threshold=len(candidates) - len(kept),
        rerank_threshold=thr,
        rrf_k=rrf_k,
        mode=sie.mode,
        encode_mode=encode_mode,
        rerank_mode=_mode_since(sie, before, "score") if by_query else "unused",
        ms=round((time.perf_counter() - t0) * 1000, 1),
    )
    return kept


@dataclass
class _FileImports:
    modules: dict[str, str] = field(default_factory=dict)   # local name -> fully qualified module
    names: dict[str, str] = field(default_factory=dict)     # local name -> "module.name"
    imported: set[str] = field(default_factory=set)         # every module imported/from-imported


def _parse_imports(text: str) -> _FileImports:
    fi = _FileImports()
    text = text.replace("\\\n", " ")
    for m in _IMPORT_RE.finditer(text):
        for part in m.group(1).split(","):
            toks = part.split()
            if not toks or not re.fullmatch(_DOTTED, toks[0]):
                continue
            mod = toks[0]
            fi.imported.add(mod)
            if len(toks) == 3 and toks[1] == "as":
                fi.modules[toks[2]] = mod
            else:  # `import a.b` binds `a`; `a.b.x` references resolve through the dotted path
                root = mod.split(".")[0]
                fi.modules.setdefault(root, root)
    for m in _FROM_RE.finditer(text):
        mod, body = m.group(1), m.group(2).strip().strip("()")
        fi.imported.add(mod)
        for part in body.replace("\n", " ").split(","):
            toks = part.split()
            if not toks or toks[0] == "*":
                continue
            name = toks[0]
            local = toks[2] if len(toks) == 3 and toks[1] == "as" else name
            fi.names[local] = f"{mod}.{name}"
    return fi


def _dotted_pattern(dotted: str) -> str:
    return r"\s*\.\s*".join(re.escape(p) for p in dotted.split("."))


def _file_tokens(fi: _FileImports, apis: list[str]) -> dict[str, str]:
    """Regex pattern -> human-readable token for references to ``apis`` in one file."""
    out: dict[str, str] = {}
    bindings = [*fi.modules.items(), *fi.names.items()]
    for api in apis:
        out[rf"(?<![\w.]){_dotted_pattern(api)}\b"] = api  # fully-qualified use, e.g. mock.patch("a.b")
        for local, q in bindings:
            if q == api or q.startswith(api + "."):
                out[rf"(?<![\w.]){re.escape(local)}\b"] = local
            elif api.startswith(q + "."):
                ref = local + api[len(q):]
                out[rf"(?<![\w.]){_dotted_pattern(ref)}\b"] = ref
    return out


def _import_pattern(apis: list[str]) -> re.Pattern[str]:
    """Matches import statements that bring in any source API's module (or a parent/child)."""
    roots = sorted({a.split(".")[0] for a in apis})
    alt = "|".join(re.escape(r) for r in roots)
    return re.compile(rf"^[ \t]*(?:import[ \t]+[^#\n]*(?<![\w.])(?:{alt})\b|from[ \t]+(?:{alt})(?:\.[\w.]*)?[ \t]+import\b)", re.M)


def lexical_candidates(
    store: "VectorStore",
    spec: MigrationSpec,
    log: EventLog = NULL_LOG,
    *,
    floor: float = LEXICAL_FUSED_FLOOR,
) -> list[Candidate]:
    """Exact-token safety net: every chunk that imports a source API module or references a
    source API symbol (through its fully-qualified name, a module alias, or a from-import
    alias) becomes a candidate with ``fused_score = floor``. Config chunks match on the
    root package name (dependency pins). ``matched_queries`` records ``lexical:<token>``.
    """
    t0 = time.perf_counter()
    apis = sorted({a.strip() for a in spec.source_api if a and a.strip()})
    if not apis:
        log.event("search.lexical", apis=0, files=0, hits=0, ms=0.0)
        return []

    import_re = _import_pattern(apis)
    roots = sorted({a.split(".")[0] for a in apis})
    config_res = [(re.compile(rf"(?<![\w.-]){re.escape(r)}(?![\w-])"), r) for r in roots]

    by_file: dict[str, list[Chunk]] = defaultdict(list)
    for ch in store.chunks.values():
        by_file[ch.path].append(ch)

    out: list[Candidate] = []
    files_hit: set[str] = set()
    for path, chunks in by_file.items():
        chunks.sort(key=lambda c: (c.start_line, c.end_line))
        is_python = any(c.language == "python" for c in chunks)
        if is_python:
            fi = _parse_imports("\n".join(c.text for c in chunks))
            token_res = [(re.compile(p), t) for p, t in _file_tokens(fi, apis).items()]
        else:
            token_res = config_res
        for ch in chunks:
            matched: list[str] = []
            if is_python and import_re.search(ch.text):
                matched.append("lexical:import")
            for rx, tok in token_res:
                if rx.search(ch.text):
                    matched.append(f"lexical:{tok}")
            if not matched:
                continue
            c = _chunk_to_candidate(ch)
            c.fused_score = floor
            c.matched_queries = list(dict.fromkeys(matched))
            out.append(c)
            files_hit.add(path)

    out.sort(key=lambda c: (c.path, c.start_line, c.chunk_id))
    log.event(
        "search.lexical",
        apis=len(apis),
        files=len(by_file),
        files_hit=len(files_hit),
        hits=len(out),
        ms=round((time.perf_counter() - t0) * 1000, 1),
    )
    return out


def _max_opt(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def merge_candidates(a: Iterable[Candidate], b: Iterable[Candidate]) -> list[Candidate]:
    """Union of two candidate lists, deduplicated by ``chunk_id``; numeric scores keep the
    max, ``matched_queries`` is the ordered union. Sorted by rerank score, then fused score.
    """
    merged: dict[str, Candidate] = {}
    for c in [*a, *b]:
        cur = merged.get(c.chunk_id)
        if cur is None:
            merged[c.chunk_id] = Candidate.from_dict(c.to_dict())
            continue
        cur.dense_score = max(cur.dense_score, c.dense_score)
        cur.sparse_score = max(cur.sparse_score, c.sparse_score)
        cur.fused_score = max(cur.fused_score, c.fused_score)
        cur.rerank_score = _max_opt(cur.rerank_score, c.rerank_score)
        cur.matched_queries = list(dict.fromkeys([*cur.matched_queries, *c.matched_queries]))
    return sorted(
        merged.values(),
        key=lambda c: (-(c.rerank_score if c.rerank_score is not None else -1.0), -c.fused_score, c.chunk_id),
    )
