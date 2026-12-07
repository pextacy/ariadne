"""Local vector store: dense matrix + sparse inverted index over repo chunks.

Embeddings come from ``ariadne.core.sie.SIE.encode`` (live SIE or the offline
fallback). The store records which mode and which models produced its vectors in
``manifest.json`` and refuses to mix them: a store built offline is never
searched with live query vectors, and vice versa.

On-disk layout (one directory)::

    dense.npy       float32 matrix, one L2-normalised row per chunk
    chunks.json     list of Chunk dicts, in row order
    sparse.json     inverted index {term_id: [[row, weight], ...]}
    manifest.json   format version, mode, model ids, dim, per-file content hashes

Incremental re-index: ``build(chunks, sie, previous=old_store)`` re-encodes only
the chunks of files whose content hash changed (or that the previous store does
not have); vectors of unchanged files are copied over.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.offline import MODEL_NAMES as OFFLINE_MODEL_NAMES
from ariadne.core.types import Chunk

FORMAT_VERSION = 1
DEFAULT_BATCH_SIZE = 32

_DENSE_FILE = "dense.npy"
_CHUNKS_FILE = "chunks.json"
_SPARSE_FILE = "sparse.json"
_MANIFEST_FILE = "manifest.json"


class Encoder(Protocol):
    """The part of ``ariadne.core.sie.SIE`` the store needs."""

    mode: str

    def encode(self, texts: list[str], *, is_query: bool, kinds: Sequence[str] = ...) -> list[dict]: ...


class StoreMismatch(ValueError):
    """A persisted store was built with a different embedding mode/model than the current SIE."""


class EncodeFallback(RuntimeError):
    """A live SIE fell back to offline vectors mid-build; the store would mix embeddings."""


def embed_text(chunk: Chunk) -> str:
    """Text actually embedded for a chunk: path and symbol give retrieval context."""
    return f"# {chunk.path} :: {chunk.symbol}\n{chunk.text}"


def file_hashes(chunks: Iterable[Chunk]) -> dict[str, str]:
    """sha256 per file over its chunks (ids + embedded text), order-independent of input."""
    by_file: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_file[c.path].append(c)
    out: dict[str, str] = {}
    for path, cs in by_file.items():
        h = hashlib.sha256()
        for c in sorted(cs, key=lambda c: (c.start_line, c.id)):
            h.update(c.id.encode())
            h.update(b"\0")
            h.update(embed_text(c).encode())
            h.update(b"\0")
        out[path] = h.hexdigest()
    return out


def embedding_signature(sie: Encoder) -> dict[str, str]:
    """Mode + model ids that determine whether two sets of vectors are comparable."""
    mode = str(getattr(sie, "mode", "") or "")
    if mode not in ("live", "offline"):
        raise ValueError(f"SIE mode must be resolved to 'live' or 'offline', got {mode!r}")
    if mode == "offline":
        return {"mode": "offline", "dense_model": OFFLINE_MODEL_NAMES["dense"],
                "sparse_model": OFFLINE_MODEL_NAMES["sparse"]}
    models: dict[str, Any] = {}
    explicit = getattr(sie, "models", None)
    if isinstance(explicit, dict):
        models = explicit
    else:
        cfg = getattr(sie, "cfg", None)
        if isinstance(cfg, dict):
            models = cfg.get("sie", {}).get("models", {}) or {}
    return {
        "mode": "live",
        "dense_model": str(models.get("dense", "unknown")),
        "sparse_model": str(models.get("sparse", "unknown")),
    }


class _BuildMethod:
    """Lets ``build`` be called on the class (returns a new store) or on an instance (fills it)."""

    def __init__(self, fn):
        self.fn = fn
        self.__doc__ = fn.__doc__

    def __get__(self, obj, owner):
        target = obj if obj is not None else owner()

        def bound(*args, **kwargs):
            return self.fn(target, *args, **kwargs)

        bound.__doc__ = self.fn.__doc__
        return bound


class VectorStore:
    """Dense + sparse index over chunks. ``chunks`` maps chunk id -> Chunk."""

    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.ids: list[str] = []                      # row -> chunk id
        self.dense: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.sparse_rows: list[dict[int, float]] = []  # row -> {term: weight}
        self.inverted: dict[int, list[tuple[int, float]]] = {}
        self.signature: dict[str, str] = {}
        self.file_hashes: dict[str, str] = {}
        self.stats: dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def dim(self) -> int:
        return int(self.dense.shape[1]) if self.dense.ndim == 2 else 0

    def compatible(self, sie: Encoder) -> bool:
        """True if this store's vectors were produced by the same mode/models as ``sie``."""
        return self.signature == embedding_signature(sie)

    @_BuildMethod
    def build(
        self,
        chunks: Sequence[Chunk],
        sie: Encoder,
        *,
        previous: VectorStore | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        log: EventLog = NULL_LOG,
    ) -> VectorStore:
        """Encode ``chunks`` (document side) and index them. Returns the store.

        With ``previous``, chunks of files whose content hash is unchanged reuse the
        previous vectors; ``previous`` is ignored entirely if it was built with a
        different embedding mode or model.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        t0 = time.perf_counter()
        seen: set[str] = set()
        ordered: list[Chunk] = []
        for c in chunks:
            if c.id in seen:
                raise ValueError(f"duplicate chunk id {c.id!r}")
            seen.add(c.id)
            ordered.append(c)

        signature = embedding_signature(sie)
        hashes = file_hashes(ordered)
        reuse_ok = previous is not None and previous.signature == signature
        if previous is not None and not reuse_ok:
            log.event("index.store.previous_rejected", reason="embedding signature mismatch",
                      previous=previous.signature, current=signature)
        prev_rows = {cid: i for i, cid in enumerate(previous.ids)} if reuse_ok and previous else {}

        dense_rows: list[np.ndarray | None] = [None] * len(ordered)
        sparse_rows: list[dict[int, float] | None] = [None] * len(ordered)
        to_encode: list[int] = []
        for i, c in enumerate(ordered):
            row = prev_rows.get(c.id)
            if (
                row is not None
                and previous is not None
                and previous.file_hashes.get(c.path) == hashes[c.path]
            ):
                dense_rows[i] = previous.dense[row]
                sparse_rows[i] = previous.sparse_rows[row]
            else:
                to_encode.append(i)

        self._encode_rows(ordered, to_encode, sie, signature["mode"], batch_size, dense_rows, sparse_rows)
        fresh_dims = {dense_rows[i].shape[0] for i in to_encode}  # type: ignore[union-attr]
        if reuse_ok and previous is not None and fresh_dims and fresh_dims != {previous.dim}:
            # Same model ids but a different vector size: previous vectors are unusable.
            encoded = set(to_encode)
            stale = [i for i in range(len(ordered)) if i not in encoded]
            log.event("index.store.previous_rejected", reason="dense dimension changed",
                      previous_dim=previous.dim, current_dims=sorted(fresh_dims))
            self._encode_rows(ordered, stale, sie, signature["mode"], batch_size, dense_rows, sparse_rows)
            to_encode = sorted(to_encode + stale)

        dims = {v.shape[0] for v in dense_rows if v is not None}
        if len(dims) > 1:
            raise RuntimeError(f"SIE returned inconsistent dense dimensions {sorted(dims)} in one build")

        self.chunks = {c.id: c for c in ordered}
        self.ids = [c.id for c in ordered]
        if ordered:
            self.dense = _normalise(np.vstack([v for v in dense_rows if v is not None]).astype(np.float32))
        else:
            self.dense = np.zeros((0, 0), dtype=np.float32)
        self.sparse_rows = [s if s is not None else {} for s in sparse_rows]
        self.inverted = _invert(self.sparse_rows)
        self.signature = signature
        self.file_hashes = hashes
        self.stats = {
            "n_chunks": len(ordered),
            "n_files": len(hashes),
            "encoded": len(to_encode),
            "reused": len(ordered) - len(to_encode),
            "dim": self.dim,
            "n_terms": len(self.inverted),
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        log.event("index.store.build", mode=signature["mode"], dense_model=signature["dense_model"],
                  sparse_model=signature["sparse_model"], **self.stats)
        return self

    @staticmethod
    def _encode_rows(
        ordered: Sequence[Chunk],
        indices: list[int],
        sie: Encoder,
        mode: str,
        batch_size: int,
        dense_rows: list[np.ndarray | None],
        sparse_rows: list[dict[int, float] | None],
    ) -> None:
        """Encode ``ordered[i]`` for each i in ``indices`` in batches, filling the row lists in place.

        In live mode the gateway silently substitutes offline vectors when SIE fails; the
        ``encode`` usage counters reveal that, and the build stops rather than mix embeddings.
        """
        usage = getattr(sie, "usage", None)
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            before = _offline_calls(usage)
            results = sie.encode([embed_text(ordered[i]) for i in idx], is_query=False,
                                 kinds=("dense", "sparse"))
            if mode == "live" and _offline_calls(usage) > before:
                raise EncodeFallback(
                    "SIE stopped answering during indexing and the gateway fell back to offline "
                    "vectors; refusing to build a store that mixes live and offline embeddings. "
                    "Restore the SIE server or re-run in offline mode."
                )
            if len(results) != len(idx):
                raise RuntimeError(f"SIE encode returned {len(results)} results for {len(idx)} texts")
            for i, res in zip(idx, results):
                if res.get("dense") is None:
                    raise RuntimeError(f"SIE encode result for chunk {ordered[i].id!r} has no dense vector")
                dense_rows[i] = np.asarray(res["dense"], dtype=np.float32).reshape(-1)
                sparse_rows[i] = {int(t): float(w) for t, w in (res.get("sparse") or {}).items() if w}

    def dense_search(self, qvec: np.ndarray | Sequence[float], k: int) -> list[tuple[str, float]]:
        """Cosine top-k: [(chunk_id, score)] sorted by score desc."""
        if k <= 0 or not self.ids:
            return []
        q = np.asarray(qvec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"query vector has dim {q.shape[0]}, store has dim {self.dim} "
                             f"(store mode={self.signature.get('mode')})")
        norm = float(np.linalg.norm(q))
        if norm == 0.0:
            return []
        scores = self.dense @ (q / norm)
        k = min(k, scores.shape[0])
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.ids[i], float(scores[i])) for i in top]

    def sparse_search(self, qsparse: dict[int, float], k: int) -> list[tuple[str, float]]:
        """Dot-product top-k over the inverted index: [(chunk_id, score)], only score > 0."""
        if k <= 0 or not self.ids or not qsparse:
            return []
        acc: dict[int, float] = defaultdict(float)
        for term, qw in qsparse.items():
            if not qw:
                continue
            for row, w in self.inverted.get(int(term), ()):
                acc[row] += float(qw) * w
        ranked = sorted(((s, r) for r, s in acc.items() if s > 0), key=lambda x: (-x[0], x[1]))[:k]
        return [(self.ids[r], float(s)) for s, r in ranked]

    def save(self, directory: str | Path) -> Path:
        """Write the store to ``directory`` (created if needed). Manifest is written last."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        # Drop the old manifest first: an interrupted save then leaves an unloadable
        # (rebuilt) store instead of an old manifest over new data files.
        (d / _MANIFEST_FILE).unlink(missing_ok=True)
        np.save(d / _DENSE_FILE, self.dense.astype(np.float32), allow_pickle=False)
        _write_json(d / _CHUNKS_FILE, [self.chunks[cid].to_dict() for cid in self.ids])
        _write_json(d / _SPARSE_FILE, {str(t): [[r, w] for r, w in post] for t, post in self.inverted.items()})
        _write_json(d / _MANIFEST_FILE, {
            "format_version": FORMAT_VERSION,
            **self.signature,
            "dim": self.dim,
            "n_chunks": len(self.ids),
            "file_hashes": self.file_hashes,
            "saved_at": round(time.time(), 3),
        })
        return d

    @classmethod
    def load(cls, directory: str | Path, sie: Encoder | None = None) -> VectorStore:
        """Read a store saved by ``save``.

        If ``sie`` is given and the store was built with a different mode or model,
        raises ``StoreMismatch`` so the caller rebuilds instead of mixing embeddings.
        """
        d = Path(directory)
        missing = [n for n in (_MANIFEST_FILE, _DENSE_FILE, _CHUNKS_FILE, _SPARSE_FILE) if not (d / n).is_file()]
        if missing:
            raise FileNotFoundError(f"vector store at {d} is incomplete, missing: {', '.join(missing)}")
        manifest = json.loads((d / _MANIFEST_FILE).read_text())
        if manifest.get("format_version") != FORMAT_VERSION:
            raise StoreMismatch(f"store format {manifest.get('format_version')} != {FORMAT_VERSION}; rebuild")
        signature = {k: str(manifest.get(k, "")) for k in ("mode", "dense_model", "sparse_model")}
        if sie is not None:
            current = embedding_signature(sie)
            if signature != current:
                raise StoreMismatch(f"store at {d} was built with {signature}, current SIE is {current}; rebuild")

        store = cls()
        store.signature = signature
        store.file_hashes = dict(manifest.get("file_hashes", {}))
        chunk_list = [Chunk.from_dict(c) for c in json.loads((d / _CHUNKS_FILE).read_text())]
        store.ids = [c.id for c in chunk_list]
        store.chunks = {c.id: c for c in chunk_list}
        store.dense = np.load(d / _DENSE_FILE, allow_pickle=False).astype(np.float32)
        n = len(store.ids)
        if n and (store.dense.ndim != 2 or store.dense.shape[0] != n):
            raise ValueError(f"corrupt store at {d}: dense shape {store.dense.shape} vs {n} chunks")
        store.inverted = {int(t): [(int(r), float(w)) for r, w in post]
                          for t, post in json.loads((d / _SPARSE_FILE).read_text()).items()}
        store.sparse_rows = [{} for _ in range(n)]
        for t, post in store.inverted.items():
            for r, w in post:
                if not 0 <= r < n:
                    raise ValueError(f"corrupt store at {d}: sparse row {r} out of range")
                store.sparse_rows[r][t] = w
        store.stats = {"n_chunks": n, "n_files": len(store.file_hashes), "encoded": 0, "reused": n,
                       "dim": store.dim, "n_terms": len(store.inverted)}
        return store

    @classmethod
    def refresh(
        cls,
        directory: str | Path,
        chunks: Sequence[Chunk],
        sie: Encoder,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        log: EventLog = NULL_LOG,
    ) -> VectorStore:
        """Load the cached store in ``directory`` if compatible, rebuild incrementally, save, return."""
        previous: VectorStore | None = None
        d = Path(directory)
        if (d / _MANIFEST_FILE).is_file():
            try:
                previous = cls.load(d, sie=sie)
            except (OSError, ValueError, TypeError, KeyError) as e:  # incl. StoreMismatch, JSON errors
                log.event("index.store.cache_rejected", dir=str(d), reason=str(e))
        store = cls().build(chunks, sie, previous=previous, batch_size=batch_size, log=log)
        store.save(d)
        return store


def _offline_calls(usage: Any) -> int:
    """Offline ``encode`` calls so far, per ``SIE.usage()``; 0 if the encoder has no counters."""
    if not callable(usage):
        return 0
    return int(usage().get("encode", {}).get("offline_calls", 0))


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


def _invert(rows: list[dict[int, float]]) -> dict[int, list[tuple[int, float]]]:
    inv: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for r, sp in enumerate(rows):
        for t, w in sp.items():
            inv[t].append((r, w))
    return dict(inv)


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)
