"""Tests for the vector store, hybrid search, lexical safety net and the SIE rerank/encode
wrappers. Everything runs offline: controlled fake encoders/scorers for exact ranking
checks, the real offline fallbacks for end-to-end checks, and a fake ``SIEClient``
monkeypatched into ``ariadne.core.sie`` for live-mode result mapping (no network).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sie_sdk

from ariadne.core import sie as sie_mod
from ariadne.core.log import EventLog
from ariadne.core.offline import DENSE_DIM
from ariadne.core.sie import SIE
from ariadne.core.types import Candidate, Chunk, MigrationSpec
from ariadne.index.search import LEXICAL_FUSED_FLOOR, hybrid_search, lexical_candidates, merge_candidates
from ariadne.index.store import StoreMismatch, VectorStore, embed_text

RRF_K = 60


def chunk(path: str, symbol: str, start: int, text: str, *, kind: str = "function", language: str = "python") -> Chunk:
    end = start + text.rstrip("\n").count("\n")
    return Chunk(id=f"{path}::{symbol}::{start}", path=path, language=language, kind=kind,
                 symbol=symbol, start_line=start, end_line=end, text=text)


def search_cfg(**overrides: Any) -> dict[str, Any]:
    base = {"dense_k": 100, "sparse_k": 100, "rrf_k": RRF_K, "rerank_top_n": 60, "rerank_threshold": 0.05}
    base.update(overrides)
    return {"search": base}


class FakeEncoder:
    """Deterministic SIE stand-in. Vectors are chosen by marker words found in the text,
    so the tests control exactly how every chunk ranks in the dense and sparse lists."""

    def __init__(
        self,
        dense: dict[str, Sequence[float]],
        sparse: dict[str, dict[int, float]],
        scorer: Callable[[str, str], float] | None = None,
        mode: str = "offline",
    ):
        self.mode = mode
        self.dense_map = dense
        self.sparse_map = sparse
        self.scorer = scorer or (lambda q, t: 0.5)
        self.encoded: list[tuple[str, bool]] = []
        self.score_calls: list[tuple[str, list[str]]] = []
        self.offline_encode_calls = 0
        self.dim = len(next(iter(dense.values())))

    def _pick(self, text: str, table: dict[str, Any], default: Any) -> Any:
        for marker, value in table.items():
            if marker in text:
                return value
        return default

    def encode(self, texts: list[str], *, is_query: bool, kinds: Sequence[str] = ("dense", "sparse")) -> list[dict]:
        out = []
        for t in texts:
            self.encoded.append((t, is_query))
            if self.mode == "offline":
                self.offline_encode_calls += 1
            r: dict[str, Any] = {}
            if "dense" in kinds:
                r["dense"] = np.asarray(self._pick(t, self.dense_map, [0.0] * self.dim), dtype=np.float32)
            if "sparse" in kinds:
                r["sparse"] = dict(self._pick(t, self.sparse_map, {}))
            out.append(r)
        return out

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.score_calls.append((query, list(texts)))
        return [self.scorer(query, t) for t in texts]

    def usage(self) -> dict:
        live = len(self.encoded) - self.offline_encode_calls
        return {
            "encode": {"live_calls": live, "offline_calls": self.offline_encode_calls},
            "score": {"live_calls": len(self.score_calls) if self.mode == "live" else 0,
                      "offline_calls": 0 if self.mode == "live" else len(self.score_calls)},
        }


class CountingSIE:
    """Wraps the real offline SIE and records every text encoded on the document side."""

    def __init__(self) -> None:
        self.inner = SIE({}, mode="offline")
        self.mode = self.inner.mode
        self.doc_texts: list[str] = []

    def encode(self, texts: list[str], *, is_query: bool, kinds: Sequence[str] = ("dense", "sparse")) -> list[dict]:
        if not is_query:
            self.doc_texts.extend(texts)
        return self.inner.encode(texts, is_query=is_query, kinds=tuple(kinds))

    def score(self, query: str, texts: list[str]) -> list[float]:
        return self.inner.score(query, texts)

    def usage(self) -> dict:
        return self.inner.usage()


# Three chunks with hand-picked vectors. Query "q1": dense ranks A > B > C, sparse ranks B > C
# (A has no sparse overlap). RRF (k=60): B = 1/62 + 1/61, C = 1/63 + 1/62, A = 1/61.
CH_A = chunk("pkg/a.py", "alpha", 1, "def alpha():\n    return MARK_A\n")
CH_B = chunk("pkg/b.py", "beta", 1, "def beta():\n    return MARK_B\n")
CH_C = chunk("pkg/c.py", "gamma", 1, "def gamma():\n    return MARK_C\n")
DENSE = {
    "MARK_A": [1.0, 0.0, 0.0],
    "MARK_B": [0.8, 0.6, 0.0],
    "MARK_C": [0.6, 0.0, 0.8],
    "q1": [1.0, 0.0, 0.0],
    "q2": [0.1, 0.0, 1.0],
}
SPARSE = {
    "MARK_A": {1: 1.0},
    "MARK_B": {7: 2.0},
    "MARK_C": {7: 1.0, 8: 1.0},
    "q1": {7: 1.0},
    "q2": {8: 1.0},
}


def fake_store(enc: FakeEncoder, chunks: Sequence[Chunk] = (CH_A, CH_B, CH_C)) -> VectorStore:
    return VectorStore().build(list(chunks), enc)


def test_rrf_fusion_order_and_scores() -> None:
    enc = FakeEncoder(DENSE, SPARSE)
    store = fake_store(enc)
    log = EventLog()

    got = hybrid_search(store, enc, ["q1"], search_cfg(), log=log)

    assert [c.chunk_id for c in got] == [CH_B.id, CH_C.id, CH_A.id]
    expected = {
        CH_B.id: 1 / (RRF_K + 2) + 1 / (RRF_K + 1),
        CH_C.id: 1 / (RRF_K + 3) + 1 / (RRF_K + 2),
        CH_A.id: 1 / (RRF_K + 1),
    }
    for c in got:
        assert c.fused_score == pytest.approx(expected[c.chunk_id])
        assert c.rerank_score == pytest.approx(0.5)
        assert c.matched_queries == ["q1"]
    by_id = {c.chunk_id: c for c in got}
    assert by_id[CH_A.id].dense_score == pytest.approx(1.0)
    assert by_id[CH_A.id].sparse_score == 0.0          # not in the sparse list
    assert by_id[CH_B.id].sparse_score == pytest.approx(2.0)
    assert by_id[CH_C.id].dense_score == pytest.approx(0.6)
    # candidate geometry comes from the chunk
    assert (by_id[CH_A.id].path, by_id[CH_A.id].start_line, by_id[CH_A.id].end_line) == ("pkg/a.py", 1, 2)

    ev = log.of("search.hybrid")[-1]
    assert ev["ranked_lists"] == 2 and ev["fused"] == 3 and ev["kept"] == 3 and ev["rrf_k"] == RRF_K
    # queries were encoded on the query side
    assert ("q1", True) in enc.encoded


def test_rrf_sums_contributions_across_queries_and_reranks_with_best_query() -> None:
    enc = FakeEncoder(DENSE, SPARSE)
    store = fake_store(enc)

    got = hybrid_search(store, enc, ["q1", "q2", "q1", "  "], search_cfg(), log=EventLog())

    # q2 dense ranks C > A > B (dot products 0.86, 0.1, 0.08); q2 sparse hits only C.
    q2_dense = [CH_C.id, CH_A.id, CH_B.id]
    fused = {
        CH_A.id: 1 / (RRF_K + 1) + 1 / (RRF_K + 1 + q2_dense.index(CH_A.id)),
        CH_B.id: 1 / (RRF_K + 2) + 1 / (RRF_K + 1) + 1 / (RRF_K + 1 + q2_dense.index(CH_B.id)),
        CH_C.id: 1 / (RRF_K + 3) + 1 / (RRF_K + 2) + 1 / (RRF_K + 1) + 1 / (RRF_K + 1),
    }
    by_id = {c.chunk_id: c for c in got}
    for cid, f in fused.items():
        assert by_id[cid].fused_score == pytest.approx(f)
    assert [c.chunk_id for c in got] == sorted(fused, key=lambda k: -fused[k])
    # C gets 2/61 from q2 vs 1/63 + 1/62 from q1 -> it is reranked against q2
    assert by_id[CH_C.id].matched_queries[0] == "q2"
    assert set(by_id[CH_C.id].matched_queries) == {"q1", "q2"}
    scored_with = {q: texts for q, texts in enc.score_calls}
    assert any("MARK_C" in t for t in scored_with["q2"])
    assert not any("MARK_C" in t for t in scored_with["q1"])
    # duplicates and blank queries are dropped before encoding
    assert [t for t, is_q in enc.encoded if is_q] == ["q1", "q2"]


def test_rerank_top_n_limits_reranked_candidates() -> None:
    enc = FakeEncoder(DENSE, SPARSE)
    store = fake_store(enc)
    got = hybrid_search(store, enc, ["q1"], search_cfg(rerank_top_n=2), log=EventLog())
    assert [c.chunk_id for c in got] == [CH_B.id, CH_C.id]
    assert sum(len(t) for _, t in enc.score_calls) == 2


def test_rerank_threshold_keeps_at_or_above_and_sorts_by_rerank() -> None:
    scores = {"MARK_A": 0.9, "MARK_B": 0.30, "MARK_C": 0.2999}
    enc = FakeEncoder(DENSE, SPARSE, scorer=lambda q, t: next(v for k, v in scores.items() if k in t))
    store = fake_store(enc)
    log = EventLog()

    got = hybrid_search(store, enc, ["q1"], search_cfg(rerank_threshold=0.30), log=log)

    # A has the lowest fused score but the highest rerank score: rerank decides the order.
    assert [c.chunk_id for c in got] == [CH_A.id, CH_B.id]
    assert [c.rerank_score for c in got] == [pytest.approx(0.9), pytest.approx(0.30)]
    ev = log.of("search.hybrid")[-1]
    assert ev["reranked"] == 3 and ev["kept"] == 2 and ev["dropped_below_threshold"] == 1
    assert ev["rerank_threshold"] == pytest.approx(0.30)


def test_rerank_text_carries_path_symbol_and_lines() -> None:
    enc = FakeEncoder(DENSE, SPARSE)
    store = fake_store(enc)
    hybrid_search(store, enc, ["q1"], search_cfg(), log=EventLog())
    texts = [t for _, ts in enc.score_calls for t in ts]
    assert any(t.startswith("# pkg/a.py :: alpha (lines 1-2)\n") and "MARK_A" in t for t in texts)


def test_hybrid_skips_incompatible_store_and_empty_inputs() -> None:
    enc_off = FakeEncoder(DENSE, SPARSE, mode="offline")
    store = fake_store(enc_off)
    enc_live = FakeEncoder(DENSE, SPARSE, mode="live")
    log = EventLog()

    assert hybrid_search(store, enc_live, ["q1"], search_cfg(), log=log) == []
    assert "store built in 'offline' mode" in log.of("search.hybrid")[-1]["skipped"]
    assert enc_live.encoded == []                     # never encodes against an incomparable store

    assert hybrid_search(store, enc_off, ["", "   "], search_cfg(), log=log) == []
    assert log.of("search.hybrid")[-1]["skipped"] == "no queries"
    assert hybrid_search(VectorStore(), enc_off, ["q1"], search_cfg(), log=log) == []
    assert log.of("search.hybrid")[-1]["skipped"] == "empty store"


def test_hybrid_end_to_end_with_offline_sie() -> None:
    sie = SIE({}, mode="offline")
    chunks = [
        chunk("app/net.py", "fetch", 3, "def fetch(url):\n    return requests.get(url, timeout=5).json()\n"),
        chunk("app/math.py", "add", 1, "def add(a, b):\n    return a + b\n"),
        chunk("app/io.py", "save", 1, "def save(path, data):\n    path.write_text(data)\n"),
    ]
    store = VectorStore().build(chunks, sie)
    log = EventLog()
    got = hybrid_search(store, sie, ["requests.get call with timeout"], search_cfg(), log=log)
    assert got and got[0].chunk_id == chunks[0].id
    assert all(c.rerank_score is not None and c.rerank_score >= 0.05 for c in got)
    assert chunks[1].id not in {c.chunk_id for c in got}   # no lexical overlap -> rerank 0 -> dropped
    ev = log.of("search.hybrid")[-1]
    assert ev["encode_mode"] == "offline" and ev["rerank_mode"] == "offline"
    # deterministic
    again = hybrid_search(store, sie, ["requests.get call with timeout"], search_cfg(), log=EventLog())
    assert [c.to_dict() for c in again] == [c.to_dict() for c in got]


LEX_CHUNKS = [
    chunk("svc/a.py", "<module>", 1, "import requests\nimport os\n", kind="import_block"),
    chunk("svc/a.py", "load", 4, "def load(u):\n    return requests.get(u)\n"),
    chunk("svc/a.py", "other", 8, "def other():\n    return os.getcwd()\n"),
    chunk("svc/b.py", "<module>", 1, "from requests import Session as S\n", kind="import_block"),
    chunk("svc/b.py", "make", 3, "def make():\n    return S()\n"),
    chunk("svc/c.py", "unrelated", 1, "def unrelated():\n    requestsx = 1\n    return my.requests.get\n"),
    chunk("svc/d.py", "aliased", 1, "import requests as rq\n\ndef aliased():\n    return rq.get('x')\n"),
    chunk("requirements.txt", "<config>", 1, "requests==2.31\nflask==3.0\n", kind="config", language="text"),
    chunk("setup.cfg", "<config>", 1, "[options]\ninstall_requires = requests-toolbelt\n", kind="config", language="ini"),
]
LEX_SPEC = MigrationSpec(id="requests-to-httpx", title="t", description="d",
                         source_api=["requests.get", "requests.Session"], target_api=["httpx.get", "httpx.Client"])


@pytest.fixture(scope="module")
def lex_store() -> VectorStore:
    return VectorStore().build(LEX_CHUNKS, SIE({}, mode="offline"))


def test_lexical_candidates_find_every_reference_kind(lex_store: VectorStore) -> None:
    log = EventLog()
    got = {c.chunk_id: c for c in lexical_candidates(lex_store, LEX_SPEC, log=log)}
    ids = {c.id: c for c in LEX_CHUNKS}

    expected = {
        "svc/a.py::<module>::1",         # import requests
        "svc/a.py::load::4",             # requests.get(...)
        "svc/b.py::<module>::1",         # from requests import Session as S
        "svc/b.py::make::3",             # S()  (from-import alias)
        "svc/d.py::aliased::1",          # import requests as rq; rq.get
        "requirements.txt::<config>::1",  # dependency pin
    }
    assert set(got) == expected, sorted(set(got) ^ expected)
    assert all(ids[cid] for cid in got)
    assert all(c.fused_score == LEXICAL_FUSED_FLOOR and c.rerank_score is None for c in got.values())
    assert "lexical:import" in got["svc/a.py::<module>::1"].matched_queries
    assert "lexical:requests.get" in got["svc/a.py::load::4"].matched_queries
    assert "lexical:S" in got["svc/b.py::make::3"].matched_queries
    assert "lexical:rq.get" in got["svc/d.py::aliased::1"].matched_queries
    assert got["requirements.txt::<config>::1"].matched_queries == ["lexical:requests"]
    ev = log.of("search.lexical")[-1]
    assert ev["hits"] == len(expected) and ev["apis"] == 2


def test_lexical_candidates_empty_spec(lex_store: VectorStore) -> None:
    spec = MigrationSpec(id="x", title="", description="", source_api=["  "], target_api=[])
    assert lexical_candidates(lex_store, spec, log=EventLog()) == []


def test_lexical_net_merges_hits_hybrid_missed_or_dropped(lex_store: VectorStore) -> None:
    sie = SIE({}, mode="offline")
    # High threshold: the reranker drops everything, yet recall must not fall below grep.
    hybrid = hybrid_search(lex_store, sie, ["requests.get"], search_cfg(rerank_threshold=0.999), log=EventLog())
    lexical = lexical_candidates(lex_store, LEX_SPEC, log=EventLog())
    merged = merge_candidates(hybrid, lexical)
    assert {c.chunk_id for c in lexical} <= {c.chunk_id for c in merged}

    # Normal threshold: overlapping hits are deduplicated with max scores and query union.
    hybrid = hybrid_search(lex_store, sie, ["requests.get"], search_cfg(), log=EventLog())
    load_id = "svc/a.py::load::4"
    h = next(c for c in hybrid if c.chunk_id == load_id)
    merged = merge_candidates(hybrid, lexical)
    assert len({c.chunk_id for c in merged}) == len(merged)
    m = next(c for c in merged if c.chunk_id == load_id)
    assert m.rerank_score == h.rerank_score
    assert m.fused_score == LEXICAL_FUSED_FLOOR
    assert m.dense_score == h.dense_score
    assert m.matched_queries[0] == "requests.get" and "lexical:requests.get" in m.matched_queries
    # inputs are not mutated by merging
    assert h.fused_score < LEXICAL_FUSED_FLOOR and "lexical:requests.get" not in h.matched_queries


def test_merge_candidates_ordering_and_dedup() -> None:
    a = [Candidate("x", "p", 1, 2, fused_score=0.01, rerank_score=0.2, matched_queries=["q"]),
         Candidate("y", "p", 3, 4, fused_score=0.02, rerank_score=0.9, dense_score=0.4)]
    b = [Candidate("x", "p", 1, 2, fused_score=1.0, rerank_score=None, matched_queries=["lexical:import", "q"]),
         Candidate("z", "p", 5, 6, fused_score=1.0),
         Candidate("y", "p", 3, 4, dense_score=0.1, sparse_score=3.0)]
    merged = merge_candidates(a, b)
    assert [c.chunk_id for c in merged] == ["y", "x", "z"]
    x = merged[1]
    assert x.rerank_score == 0.2 and x.fused_score == 1.0 and x.matched_queries == ["q", "lexical:import"]
    y = merged[0]
    assert y.dense_score == 0.4 and y.sparse_score == 3.0 and y.rerank_score == 0.9
    assert merged[2].rerank_score is None


def test_store_save_load_round_trip(tmp_path: Path) -> None:
    sie = SIE({}, mode="offline")
    store = VectorStore().build(LEX_CHUNKS, sie)
    assert store.dim == DENSE_DIM and len(store) == len(LEX_CHUNKS)
    np.testing.assert_allclose(np.linalg.norm(store.dense, axis=1), 1.0, rtol=1e-5)

    out = store.save(tmp_path / "idx")
    assert {p.name for p in out.iterdir()} == {"dense.npy", "chunks.json", "sparse.json", "manifest.json"}
    loaded = VectorStore.load(out, sie=sie)

    assert loaded.ids == store.ids
    assert {k: v.to_dict() for k, v in loaded.chunks.items()} == {k: v.to_dict() for k, v in store.chunks.items()}
    np.testing.assert_array_equal(loaded.dense, store.dense)
    assert loaded.sparse_rows == store.sparse_rows
    assert loaded.signature == store.signature and loaded.signature["mode"] == "offline"
    assert loaded.file_hashes == store.file_hashes
    assert loaded.compatible(sie)

    q = sie.encode(["requests get session"], is_query=True)[0]
    assert loaded.dense_search(q["dense"], 5) == store.dense_search(q["dense"], 5)
    assert loaded.sparse_search(q["sparse"], 5) == store.sparse_search(q["sparse"], 5)
    a = hybrid_search(store, sie, ["requests.get"], search_cfg(), log=EventLog())
    b = hybrid_search(loaded, sie, ["requests.get"], search_cfg(), log=EventLog())
    assert [c.to_dict() for c in a] == [c.to_dict() for c in b]


def test_store_load_rejects_mismatch_and_incomplete(tmp_path: Path) -> None:
    store = VectorStore().build([CH_A, CH_B], SIE({}, mode="offline"))
    d = store.save(tmp_path / "idx")
    with pytest.raises(StoreMismatch):
        VectorStore.load(d, sie=FakeEncoder(DENSE, SPARSE, mode="live"))
    (d / "sparse.json").unlink()
    with pytest.raises(FileNotFoundError, match="sparse.json"):
        VectorStore.load(d)


def test_store_search_primitives() -> None:
    enc = FakeEncoder(DENSE, SPARSE)
    store = fake_store(enc)
    assert [cid for cid, _ in store.dense_search([1.0, 0.0, 0.0], 2)] == [CH_A.id, CH_B.id]
    assert store.dense_search([0.0, 0.0, 0.0], 3) == []
    assert store.dense_search([1.0, 0.0, 0.0], 0) == []
    with pytest.raises(ValueError, match="dim"):
        store.dense_search([1.0, 0.0], 2)
    assert store.sparse_search({7: 1.0}, 5) == [(CH_B.id, 2.0), (CH_C.id, 1.0)]
    assert store.sparse_search({12345: 1.0}, 5) == []
    with pytest.raises(ValueError, match="duplicate chunk id"):
        VectorStore().build([CH_A, CH_A], enc)


def test_incremental_rebuild_skips_unchanged_files() -> None:
    enc = CountingSIE()
    first = VectorStore().build(LEX_CHUNKS, enc)
    assert len(enc.doc_texts) == len(LEX_CHUNKS)
    assert first.stats["encoded"] == len(LEX_CHUNKS) and first.stats["reused"] == 0

    changed = chunk("svc/b.py", "make", 3, "def make():\n    return S(timeout=3)\n")
    new_chunks = [changed if c.id == changed.id else c for c in LEX_CHUNKS]
    enc.doc_texts.clear()
    second = VectorStore().build(new_chunks, enc, previous=first)

    b_chunks = [c for c in new_chunks if c.path == "svc/b.py"]
    assert sorted(enc.doc_texts) == sorted(embed_text(c) for c in b_chunks)  # whole changed file, nothing else
    assert second.stats["encoded"] == len(b_chunks)
    assert second.stats["reused"] == len(new_chunks) - len(b_chunks)
    fresh = VectorStore().build(new_chunks, CountingSIE())
    np.testing.assert_allclose(second.dense, fresh.dense, atol=1e-6)
    assert second.sparse_rows == fresh.sparse_rows

    # unchanged input: nothing re-encoded
    enc.doc_texts.clear()
    third = VectorStore().build(new_chunks, enc, previous=second)
    assert enc.doc_texts == [] and third.stats["reused"] == len(new_chunks)


def test_incremental_rebuild_new_and_removed_files() -> None:
    enc = CountingSIE()
    first = VectorStore().build(LEX_CHUNKS[:3], enc)
    added = chunk("svc/new.py", "f", 1, "def f():\n    return 1\n")
    enc.doc_texts.clear()
    second = VectorStore().build([*LEX_CHUNKS[1:3], added], enc, previous=first)
    # svc/a.py lost a chunk -> its hash changed -> re-encoded; new file encoded too
    assert sorted(enc.doc_texts) == sorted(embed_text(c) for c in [*LEX_CHUNKS[1:3], added])
    assert set(second.ids) == {LEX_CHUNKS[1].id, LEX_CHUNKS[2].id, added.id}


def test_incremental_rebuild_ignores_previous_with_other_signature() -> None:
    enc = FakeEncoder(DENSE, SPARSE, mode="live")
    previous = VectorStore().build([CH_A, CH_B], enc)
    counting = CountingSIE()
    log = EventLog()
    VectorStore().build([CH_A, CH_B], counting, previous=previous, log=log)
    assert len(counting.doc_texts) == 2
    assert log.of("index.store.previous_rejected")[0]["reason"] == "embedding signature mismatch"


def test_refresh_uses_disk_cache(tmp_path: Path) -> None:
    d = tmp_path / "cache"
    enc = CountingSIE()
    s1 = VectorStore.refresh(d, LEX_CHUNKS, enc)
    assert s1.stats["encoded"] == len(LEX_CHUNKS)
    enc.doc_texts.clear()
    s2 = VectorStore.refresh(d, LEX_CHUNKS, enc)
    assert enc.doc_texts == [] and s2.stats["reused"] == len(LEX_CHUNKS)
    # a corrupt cache is rejected and rebuilt, not fatal
    (d / "manifest.json").write_text("{not json")
    log = EventLog()
    s3 = VectorStore.refresh(d, LEX_CHUNKS, enc, log=log)
    assert s3.stats["encoded"] == len(LEX_CHUNKS) and log.of("index.store.cache_rejected")


class FakeSIEClient:
    """Stands in for ``sie_sdk.SIEClient``; returns SDK-shaped results without network."""

    instances: list["FakeSIEClient"] = []

    def __init__(self, base_url: str, timeout_s: float = 0.0) -> None:
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.encode_calls: list[dict[str, Any]] = []
        self.score_calls: list[dict[str, Any]] = []
        self.score_mode = "logits"
        self.fail_encode = False
        FakeSIEClient.instances.append(self)

    @staticmethod
    def _dense(text: str) -> list[float]:
        # unnormalised 4-d vector derived from the text
        return [float(len(text)), 2.0, float(text.count("e")), 1.0]

    def encode(self, model: str, items: list[dict], output_types: list[str], is_query: bool = False,
               **kwargs: Any) -> list[dict]:
        self.encode_calls.append({"model": model, "items": items, "output_types": list(output_types),
                                  "is_query": is_query, **kwargs})
        if self.fail_encode:
            raise sie_sdk.SIEError("server gone")
        out = []
        for it in items:
            r: dict[str, Any] = {}
            if "dense" in output_types:
                r["dense"] = np.asarray(self._dense(it["text"]), dtype=np.float32)
            if "sparse" in output_types:
                toks = it["text"].split()
                r["sparse"] = {"indices": np.arange(len(toks)), "values": np.ones(len(toks), dtype=np.float32)}
            out.append(r)
        return out

    def score(self, model: str, query: dict, items: list[dict], **kwargs: Any) -> dict:
        self.score_calls.append({"model": model, "query": query, "items": items, **kwargs})
        entries = []
        for rank, it in enumerate(items):
            raw = float(len(it["text"]))
            s = raw - 10.0 if self.score_mode == "logits" else min(1.0, raw / 100.0)
            entries.append({"item_id": it["id"], "score": s, "rank": rank})
        if self.score_mode == "drop_one":
            entries = entries[:-1]
        # SDK returns entries sorted by score desc, not in input order
        return {"model": model, "scores": sorted(entries, key=lambda e: -e["score"])}


@pytest.fixture
def live_sie(monkeypatch: pytest.MonkeyPatch) -> Callable[..., SIE]:
    FakeSIEClient.instances.clear()
    monkeypatch.setattr(sie_mod, "probe", lambda base_url, timeout_s=2.0: True)
    monkeypatch.setattr(sie_mod, "model_states", lambda base_url, timeout_s=2.0: {})
    monkeypatch.setattr(sie_sdk, "SIEClient", FakeSIEClient)

    def make(log: EventLog | None = None) -> SIE:
        cfg = {"sie": {"base_url": "http://fake-sie:1", "timeout_s": 7,
                       "models": {"dense": "m/dense", "sparse": "m/dense", "rerank": "m/rerank"}}}
        return SIE(cfg, log=log or EventLog(), mode="live")

    return make


def test_live_encode_maps_sdk_results(live_sie: Callable[..., SIE]) -> None:
    sie = live_sie()
    assert sie.mode == "live"
    client = FakeSIEClient.instances[-1]
    assert client.base_url == "http://fake-sie:1" and client.timeout_s == 7.0

    texts = ["alpha beta", "hello there everyone"]
    res = sie.encode(texts, is_query=True)
    # dense and sparse share one model -> a single SDK call asking for both outputs
    assert len(client.encode_calls) == 1
    call = client.encode_calls[0]
    assert call["model"] == "m/dense" and call["is_query"] is True
    assert sorted(call["output_types"]) == ["dense", "sparse"]
    assert [it["text"] for it in call["items"]] == texts
    for t, r in zip(texts, res):
        v = np.asarray(FakeSIEClient._dense(t), dtype=np.float32)
        assert r["dense"].dtype == np.float32
        np.testing.assert_allclose(r["dense"], v / np.linalg.norm(v), rtol=1e-6)
        assert r["sparse"] == {i: 1.0 for i in range(len(t.split()))}
        assert all(isinstance(k, int) and isinstance(w, float) for k, w in r["sparse"].items())
    u = sie.usage()["encode"]
    assert u["live_calls"] == 1 and u["offline_calls"] == 0


def test_live_score_maps_item_ids_and_sigmoids_logits(live_sie: Callable[..., SIE]) -> None:
    sie = live_sie()
    client = FakeSIEClient.instances[-1]
    texts = [f"text {'x' * i}" for i in range(40)]        # 40 items -> two SDK batches (32 + 8)

    scores = sie.score("find x", texts)

    assert len(client.score_calls) == 2
    assert client.score_calls[0]["query"] == {"text": "find x"} and client.score_calls[0]["model"] == "m/rerank"
    assert [it["id"] for it in client.score_calls[1]["items"]] == [str(i) for i in range(32, 40)]
    expected = [1.0 / (1.0 + math.exp(-(len(t) - 10.0))) for t in texts]
    assert scores == pytest.approx(expected)              # aligned to input order, not SDK order
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert sie.usage()["score"]["live_calls"] == 1


def test_live_score_keeps_probabilities(live_sie: Callable[..., SIE]) -> None:
    sie = live_sie()
    FakeSIEClient.instances[-1].score_mode = "probs"
    texts = ["a" * 5, "b" * 50, "c" * 20]
    assert sie.score("q", texts) == pytest.approx([0.05, 0.5, 0.2])


def test_live_score_incomplete_response_falls_back_offline(live_sie: Callable[..., SIE]) -> None:
    log = EventLog()
    sie = live_sie(log)
    FakeSIEClient.instances[-1].score_mode = "drop_one"
    texts = ["requests.get(url)", "nothing here"]
    scores = sie.score("requests.get", texts)
    from ariadne.core import offline
    assert scores == offline.score("requests.get", texts)
    u = sie.usage()["score"]
    assert u["offline_calls"] == 1 and u["fallbacks"] == 1
    ev = log.of("sie.score")[-1]
    assert ev["mode"] == "offline" and ev["fallback_from"] == "live" and "ValueError" in ev["error"]


def test_hybrid_search_live_mode_with_fake_client(live_sie: Callable[..., SIE]) -> None:
    sie = live_sie()
    client = FakeSIEClient.instances[-1]
    client.score_mode = "probs"
    store = VectorStore().build([CH_A, CH_B, CH_C], sie)
    assert store.signature == {"mode": "live", "dense_model": "m/dense", "sparse_model": "m/dense"}
    assert store.dim == 4

    log = EventLog()
    got = hybrid_search(store, sie, ["def beta"], search_cfg(rerank_threshold=0.0), log=log)
    assert {c.chunk_id for c in got} == {CH_A.id, CH_B.id, CH_C.id}
    assert all(c.rerank_score is not None and 0.0 < c.rerank_score <= 1.0 for c in got)
    ev = log.of("search.hybrid")[-1]
    assert ev["mode"] == "live" and ev["encode_mode"] == "live" and ev["rerank_mode"] == "live"
    assert len(client.score_calls) == 1


def test_hybrid_search_skips_when_live_encode_falls_back(live_sie: Callable[..., SIE]) -> None:
    sie = live_sie()
    store = VectorStore().build([CH_A, CH_B], sie)
    FakeSIEClient.instances[-1].fail_encode = True
    log = EventLog()
    assert hybrid_search(store, sie, ["alpha"], search_cfg(), log=log) == []
    assert log.of("search.hybrid")[-1]["skipped"] == "query encode ran 'offline', store is 'live'"
    # the lexical safety net still works on that store
    spec = MigrationSpec(id="x", title="", description="", source_api=["MARK_A"], target_api=[])
    assert [c.chunk_id for c in lexical_candidates(store, spec, log=EventLog())] == [CH_A.id]
