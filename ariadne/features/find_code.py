"""Free-form semantic code search over a repo, no MigrationSpec needed.

    ariadne find "where do we set request timeouts" --repo R
    ariadne find "retry with backoff" --repo R --kind function --kind method \\
        --path-glob 'src/**' --exclude-glob '*/tests/*' --top 5 --format text
    ariadne find "oauth token refresh" --repo R --offline --no-rerank --out hits.json

Pipeline: build or refresh the cached index (``pipeline.index_with_fallback``), encode the
query with SIE (dense + sparse; the offline fallback works without a server), rank every
chunk that passes the ``--kind`` / ``--path-glob`` / ``--exclude-glob`` filters by dense
cosine and by sparse dot product, fuse both lists with reciprocal-rank fusion, then let the
SIE reranker re-score the best ``rerank_top_n`` fused hits (``--no-rerank`` skips it).
Filtering happens before ranking, so a narrow filter never loses hits to the top-k cut.

Each hit carries ``path``, ``lines``, ``symbol``, ``kind``, ``score`` (rerank score, or the
fused RRF score with ``--no-rerank``), the per-signal scores and a snippet centred on the
lines that mention the query terms. Output is JSON (default) or a readable text listing;
snippets and the echoed query pass through ``guard.policy.redact``.

Exit codes: 0 hits found, 1 no hit passed the filters / ``min_score``, 2 bad input.
The index cache defaults to ``index.cache_dir`` (``runs/.index``); ``--index-dir`` moves it.

Config (``features.find`` in config/ariadne.json, all optional): ``top``, ``rerank_top_n``,
``min_score`` (minimum rerank score kept), ``snippet_lines``, ``rrf_k``.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ariadne.core.sie import SIE
    from ariadne.core.types import Chunk
    from ariadne.index.store import VectorStore

FEATURE = {
    "name": "find",
    "summary": "free-form semantic code search: hybrid dense+sparse RRF, optional SIE rerank, kind/path filters",
    "commands": ["find"],
}

DEFAULTS: dict[str, Any] = {
    "top": 10,
    "rerank_top_n": 50,
    "min_score": 0.01,
    "snippet_lines": 8,
    "rrf_k": 60,
}

_WORD_RE = re.compile(r"[A-Za-z_]+")
_FILLER = frozenset(
    "where what which who whom how why when do does did done we our us i my me you your is are was were be "
    "the a an there any all code codebase repo find show me please can could should would handled happen happens "
    "located defined set sets use uses used using handle handles make makes".split()
)
CHUNK_KINDS = ("function", "method", "class", "module", "import_block", "config")
MAX_QUERY_CHARS = 2000


@dataclass
class Filters:
    """Which chunks may be returned: kinds (empty = all), include and exclude path globs."""
    kinds: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    def accepts(self, chunk: "Chunk") -> bool:
        if self.kinds and chunk.kind not in self.kinds:
            return False
        if self.include and not any(glob_match(chunk.path, g) for g in self.include):
            return False
        return not any(glob_match(chunk.path, g) for g in self.exclude)


@dataclass
class Hit:
    """One search result."""
    rank: int
    path: str
    start_line: int
    end_line: int
    symbol: str
    kind: str
    language: str
    score: float
    scores: dict[str, float | None] = field(default_factory=dict)
    snippet_start: int = 0
    snippet: str = ""

    @property
    def location(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def to_dict(self) -> dict[str, Any]:
        return {"rank": self.rank, "location": self.location, **asdict(self)}


def glob_match(path: str, pattern: str) -> bool:
    """fnmatch on the repo-relative posix path (``*`` also crosses ``/``).

    A pattern without ``/`` also matches the file name alone (``test_*.py``); a leading
    ``**/`` also matches at the repo root; ``dir/**`` matches that subtree and ``dir/`` (trailing
    slash) matches a directory of that name at any depth.
    """
    pattern = pattern.strip()
    if not pattern:
        return False
    if pattern.endswith("/"):  # a directory, at any depth
        return fnmatch.fnmatchcase(path, pattern + "*") or fnmatch.fnmatchcase(path, "*/" + pattern + "*")
    if fnmatch.fnmatchcase(path, pattern):
        return True
    if pattern.startswith("**/") and glob_match(path, pattern[3:]):
        return True
    if pattern.endswith("/**") and fnmatch.fnmatchcase(path, pattern[:-3]):
        return True
    return "/" not in pattern and fnmatch.fnmatchcase(path.rsplit("/", 1)[-1], pattern)


def parse_kinds(values: Iterable[str] | None) -> tuple[str, ...]:
    """``--kind`` values (repeatable, comma-separated allowed), validated against chunk kinds."""
    kinds: list[str] = []
    for value in values or ():
        for k in value.split(","):
            k = k.strip().lower()
            if not k:
                continue
            if k not in CHUNK_KINDS:
                raise ValueError(f"unknown --kind {k!r}; choose from {', '.join(CHUNK_KINDS)}")
            kinds.append(k)
    return tuple(dict.fromkeys(kinds))


def _rrf(lists: Sequence[Sequence[tuple[str, float]]], allowed: set[str], rrf_k: int) -> dict[str, float]:
    """Reciprocal-rank fusion over ranked lists restricted to ``allowed`` ids (ranks recounted)."""
    fused: dict[str, float] = {}
    for hits in lists:
        rank = 0
        for cid, _ in hits:
            if cid not in allowed:
                continue
            rank += 1
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    return fused


def search_text(query: str) -> str:
    """The text actually encoded and reranked.

    Question filler (``where do we ...``) is dropped when something else remains, and the
    singular of each plural word is appended (``timeouts`` -> ``timeout``): code names
    things in the singular and the offline encoder matches tokens exactly.
    """
    words = query.split()
    kept = [w for w in words if w.strip("?!.,;:'\"").lower() not in _FILLER]
    words = kept or words
    seen = {w.lower() for w in _WORD_RE.findall(" ".join(words))}
    extra: list[str] = []
    for w in _WORD_RE.findall(" ".join(words)):
        stem = _singular(w.lower())
        if stem and stem not in seen:
            seen.add(stem)
            extra.append(stem)
    return " ".join(words + extra)


def _singular(word: str) -> str | None:
    """Naive English singular of a plural ``word``, or None when it does not look plural."""
    if len(word) <= 3 or not word.endswith("s") or word.endswith(("ss", "us", "is")):
        return None
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    return word[:-1]


def _encode_query(store: "VectorStore", sie: "SIE", query: str) -> dict[str, Any]:
    """Encode the query; refuse vectors from another mode than the store (not comparable)."""
    before = sie.usage().get("encode", {})
    enc = sie.encode([query], is_query=True, kinds=("dense", "sparse"))
    if len(enc) != 1:
        raise RuntimeError(f"sie.encode returned {len(enc)} results for 1 query")
    after = sie.usage().get("encode", {})
    offline_now = int(after.get("offline_calls", 0)) > int(before.get("offline_calls", 0))
    mode = "offline" if offline_now else "live"
    if store.signature.get("mode") not in (None, "", mode):
        raise RuntimeError(f"query was encoded in {mode!r} mode but the index was built in "
                           f"{store.signature.get('mode')!r} mode; retry, or pass --offline")
    return enc[0]


def _rerank_text(chunk: "Chunk") -> str:
    return f"# {chunk.path} :: {chunk.symbol} (lines {chunk.start_line}-{chunk.end_line})\n{chunk.text}"


def rank_chunks(store: "VectorStore", sie: "SIE", query: str, filters: Filters, *, top: int,
                rerank_top_n: int, rerank: bool, min_score: float, rrf_k: int) -> tuple[list[tuple[str, dict]], dict]:
    """Ranked ``(chunk_id, scores)`` pairs (best first, at most ``top``) plus ranking stats."""
    allowed = {cid for cid, c in store.chunks.items() if filters.accepts(c)}
    stats: dict[str, Any] = {"n_chunks": len(store.chunks), "n_filtered": len(allowed), "n_fused": 0, "n_reranked": 0}
    if not allowed:
        return [], stats
    text = search_text(query)
    enc = _encode_query(store, sie, text)
    n = len(store.ids)
    dense = store.dense_search(enc["dense"], n) if enc.get("dense") is not None else []
    sparse = store.sparse_search(enc["sparse"], n) if enc.get("sparse") else []
    dense_by, sparse_by = dict(dense), dict(sparse)
    fused = _rrf([dense, sparse], allowed, rrf_k)
    stats["n_fused"] = len(fused)
    ordered = sorted(fused, key=lambda cid: (-fused[cid], cid))
    pool = ordered[: max(top, rerank_top_n)] if rerank else ordered[:top]
    rows = [(cid, {"fused": fused[cid], "dense": dense_by.get(cid), "sparse": sparse_by.get(cid), "rerank": None})
            for cid in pool]
    if rerank and rows:
        scores = sie.score(text, [_rerank_text(store.chunks[cid]) for cid, _ in rows])
        if len(scores) != len(rows):
            raise RuntimeError(f"sie.score returned {len(scores)} scores for {len(rows)} chunks")
        for (_, s), r in zip(rows, scores):
            s["rerank"] = float(r)
        stats["n_reranked"] = len(rows)
        rows = [row for row in rows if row[1]["rerank"] >= min_score]
        rows.sort(key=lambda row: (-row[1]["rerank"], -row[1]["fused"], row[0]))
    return rows[:top], stats


def snippet(chunk: "Chunk", query: str, n_lines: int) -> tuple[int, str]:
    """``(first_line, text)``: an ``n_lines`` window of the chunk around the densest query-term lines."""
    from ariadne.core.offline import tokenize
    from ariadne.guard.policy import redact

    lines = chunk.text.splitlines() or [""]
    n_lines = max(1, n_lines)
    if len(lines) <= n_lines:
        return chunk.start_line, redact("\n".join(lines))
    terms = set(tokenize(query))
    hits = [len(terms.intersection(tokenize(line))) for line in lines]
    best_start, best = 0, -1
    for start in range(len(lines) - n_lines + 1):
        total = sum(hits[start:start + n_lines])
        if total > best:
            best_start, best = start, total
    window = lines[best_start:best_start + n_lines]
    return chunk.start_line + best_start, redact("\n".join(window))


def build_hits(store: "VectorStore", query: str, rows: list[tuple[str, dict]], snippet_lines: int,
               reranked: bool) -> list[Hit]:
    hits: list[Hit] = []
    for rank, (cid, scores) in enumerate(rows, start=1):
        c = store.chunks[cid]
        first, text = snippet(c, query, snippet_lines)
        score = scores["rerank"] if reranked else scores["fused"]
        hits.append(Hit(rank=rank, path=c.path, start_line=c.start_line, end_line=c.end_line, symbol=c.symbol,
                        kind=c.kind, language=c.language, score=round(float(score), 6),
                        scores={k: None if v is None else round(float(v), 6) for k, v in scores.items()},
                        snippet_start=first, snippet=text))
    return hits


def render_text(result: dict[str, Any]) -> str:
    """Human-readable listing: one header line per hit, then the numbered snippet."""
    out = [f'# {result["n_hits"]} hit(s) for "{result["query"]}" '
           f'(sie {result["sie_mode"]}, {result["n_filtered"]}/{result["n_chunks"]} chunks searched, '
           f'rerank {"on" if result["rerank"] else "off"})']
    for h in result["hits"]:
        out.append("")
        out.append(f'{h["rank"]:>2}. {h["location"]}  {h["symbol"]}  [{h["kind"]}]  score={h["score"]:.4f}')
        lines = h["snippet"].splitlines()
        width = len(str(h["snippet_start"] + max(len(lines) - 1, 0)))
        out.extend(f'    {h["snippet_start"] + i:>{width}} | {line}' for i, line in enumerate(lines))
    return "\n".join(out) + "\n"


def _settings(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from ariadne.features import feature_config

    s = feature_config(cfg, "find", DEFAULTS)
    for key in ("top", "rerank_top_n", "min_score", "snippet_lines"):
        if getattr(args, key, None) is not None:
            s[key] = getattr(args, key)
    s["top"], s["rerank_top_n"], s["snippet_lines"], s["rrf_k"] = (
        int(s["top"]), int(s["rerank_top_n"]), int(s["snippet_lines"]), int(s["rrf_k"]))
    s["min_score"] = float(s["min_score"])
    if s["top"] < 1:
        raise ValueError(f"--top must be >= 1, got {s['top']}")
    if s["rerank_top_n"] < 0 or s["snippet_lines"] < 1 or s["rrf_k"] < 1:
        raise ValueError("rerank_top_n must be >= 0, snippet_lines and rrf_k must be >= 1")
    return s


def _query(words: Sequence[str]) -> str:
    q = " ".join(w.strip() for w in words if w.strip())
    if not q:
        raise ValueError("empty query")
    if len(q) > MAX_QUERY_CHARS:
        raise ValueError(f"query is {len(q)} chars; the limit is {MAX_QUERY_CHARS}")
    return q


def find(repo: Path, query: str, cfg: dict[str, Any], filters: Filters, settings: dict[str, Any], *,
         mode: str | None = None, rerank: bool = True) -> dict[str, Any]:
    """Index (cached) + search ``repo`` for ``query``; the JSON-ready result."""
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import redact
    from ariadne.pipeline import index_with_fallback

    t0 = time.perf_counter()
    log = EventLog(None)
    sie = SIE(cfg, log, mode=mode)
    try:
        store, sie = index_with_fallback(repo, cfg, sie, log, mode=mode)
        rows, stats = rank_chunks(store, sie, query, filters, top=settings["top"],
                                  rerank_top_n=settings["rerank_top_n"], rerank=rerank,
                                  min_score=settings["min_score"], rrf_k=settings["rrf_k"])
        usage = sie.usage()
    finally:
        sie.close()
    reranked = rerank and stats["n_reranked"] > 0
    hits = build_hits(store, query, rows, settings["snippet_lines"], reranked)
    return {
        "query": redact(query),
        "repo": str(Path(repo).resolve()),
        "sie_mode": sie.mode,
        "sie_modes": {cap: u.get("mode") for cap, u in usage.items()},
        "rerank": reranked,
        "filters": {"kinds": list(filters.kinds), "path_globs": list(filters.include),
                    "exclude_globs": list(filters.exclude)},
        **stats,
        "n_hits": len(hits),
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "hits": [h.to_dict() for h in hits],
    }


def cmd_find(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit, _sie_mode

    cfg = _config(args)
    if args.index_dir is not None:
        cfg.setdefault("index", {})["cache_dir"] = str(args.index_dir.expanduser().resolve())
    settings = _settings(cfg, args)
    filters = Filters(kinds=parse_kinds(args.kind), include=tuple(args.path_glob or ()),
                      exclude=tuple(args.exclude_glob or ()))
    result = find(args.repo, _query(args.query), cfg, filters, settings, mode=_sie_mode(args),
                  rerank=not args.no_rerank)
    if args.format == "text":
        payload = render_text(result)
    else:
        payload = json.dumps(result, indent=2, default=str) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload)
        _emit({"out": str(args.out.resolve()), "format": args.format, "n_hits": result["n_hits"]})
    elif args.format == "text":
        print(payload, end="")
    else:
        _emit(result)
    return 0 if result["n_hits"] else 1


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("find", help='free-form semantic code search: find "where do we set timeouts" --repo R',
                       description=(__doc__ or "").split("\n\n")[0])
    _common(p, spec=False)
    p.add_argument("query", nargs="+", help="what to look for, in plain words or identifiers")
    p.add_argument("--top", type=int, default=None, help=f"hits to return (default {DEFAULTS['top']})")
    p.add_argument("--kind", action="append", metavar="KIND",
                   help=f"only chunks of this kind (repeatable or comma-separated): {', '.join(CHUNK_KINDS)}")
    p.add_argument("--path-glob", action="append", metavar="GLOB",
                   help="only paths matching this glob (repeatable; 'src/**', '*.py', 'test_*.py')")
    p.add_argument("--exclude-glob", action="append", metavar="GLOB", help="drop paths matching this glob (repeatable)")
    p.add_argument("--no-rerank", action="store_true", help="skip the SIE rerank; score = fused RRF score")
    p.add_argument("--rerank-top-n", dest="rerank_top_n", type=int, default=None,
                   help=f"fused hits sent to the reranker (default {DEFAULTS['rerank_top_n']})")
    p.add_argument("--min-score", dest="min_score", type=float, default=None,
                   help=f"drop reranked hits below this score (default {DEFAULTS['min_score']})")
    p.add_argument("--snippet-lines", dest="snippet_lines", type=int, default=None,
                   help=f"snippet length in lines (default {DEFAULTS['snippet_lines']})")
    p.add_argument("--format", choices=("json", "text"), default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="write the output here instead of stdout")
    p.add_argument("--index-dir", type=Path, default=None, help="vector-store cache root (overrides index.cache_dir)")
    p.set_defaults(func=cmd_find)
