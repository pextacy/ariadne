"""Tests for the ``query-tune`` feature: offline leave-one-out / single-query ablation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.config import load_config
from ariadne.core.types import MigrationSpec
from ariadne.eval.groundtruth import ast_ground_truth
from ariadne.features._fixture_gen_build import Options, build_fixture
from ariadne.features.fixture_gen import write_fixture
from ariadne.features.query_tune import _query_rows, _suggest, pick_queries, render_md, tune

from _support import index_cfg as _cfg

SPEC = {"id": "req-mini", "title": "requests to httpx", "description": "Replace requests with httpx.",
        "source_api": ["requests.get", "requests.post", "requests.Session", "requests.RequestException"],
        "target_api": ["httpx.get", "httpx.post", "httpx.Client", "httpx.HTTPError"],
        "queries": ["requests.get call", "requests.Session used as a client"]}
NONSENSE = "zebra quantum marmalade orchestra"


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, MigrationSpec, Path]:
    root = tmp_path_factory.mktemp("qtune")
    spec = MigrationSpec.from_dict(SPEC)
    repo = root / "repo"
    write_fixture(repo, build_fixture(spec, Options(n_modules=4, seed=2)).files)
    spec_file = root / "spec.json"
    spec_file.write_text(json.dumps(SPEC))
    return repo, spec, spec_file


class _FakeRunner:
    """Deterministic stand-in: each query finds a fixed set; a set's hits are the union."""

    def __init__(self, hits: dict[str, set], n_truth: int = 4):
        self.hits, self.n, self.runs = hits, n_truth, 0

    def run(self, queries: list[str]) -> dict:
        self.runs += 1
        matched = set().union(*(self.hits[q] for q in queries)) if queries else set()
        return {"recall": round(len(matched) / self.n, 4), "precision": 1.0, "n_candidates": len(matched),
                "matched": matched}


def test_recommendation_logic() -> None:
    hits = {"a": {1, 2}, "b": {2}, "c": set(), "d": {3}}
    runner = _FakeRunner(hits)
    full = runner.run(list(hits))
    rows = {r["query"]: r for r in _query_rows(list(hits), {}, runner, full, lexical={1}, tol=0.0)}
    assert rows["a"]["recommendation"] == "keep" and rows["a"]["unique"] == 1 and rows["a"]["loo_loss"] == 0.25
    assert rows["b"]["recommendation"] == "drop" and rows["b"]["redundancy"] == 1.0
    assert rows["c"]["recommendation"] == "drop" and "no ground-truth" in rows["c"]["reason"]
    assert rows["c"]["redundancy"] is None
    assert rows["d"]["recommendation"] == "keep" and rows["a"]["beyond_lexical"] == 1
    sug = _suggest(list(rows.values()), runner, full, 0.0)
    assert sug["queries"] == ["a", "d"] and sug["recall"] == full["recall"] and sug["readded"] == []


def test_tolerance_turns_small_losses_into_drops() -> None:
    hits = {"a": {1, 2, 3}, "b": {4}}
    runner = _FakeRunner(hits, n_truth=100)
    full = runner.run(["a", "b"])
    rows = _query_rows(["a", "b"], {}, runner, full, lexical=set(), tol=0.02)
    # b is the only query finding site 4, so it stays even though its loss (0.01) is within tolerance
    assert [r["recommendation"] for r in rows] == ["keep", "keep"]


def test_suggest_readds_when_keep_set_falls_short() -> None:
    rows = [{"query": "x", "recommendation": "drop", "single": {"recall": 0.5}},
            {"query": "y", "recommendation": "drop", "single": {"recall": 0.25}}]
    runner = _FakeRunner({"x": {1, 2}, "y": {3}})
    sug = _suggest(rows, runner, {"recall": 0.75}, 0.0)
    assert sug["readded"] == ["x", "y"] and sug["recall"] == 0.75 and sug["recall_delta"] == 0.0


def test_pick_queries_sources(bench: tuple) -> None:
    _, spec, _ = bench
    cfg = load_config(None)
    qs, origins = pick_queries(spec, cfg, None, spec_only=True)
    assert qs == SPEC["queries"] and set(origins.values()) == {"spec"}
    qs, origins = pick_queries(spec, cfg, None, spec_only=False)
    assert qs[:2] == SPEC["queries"] and "planner" in origins.values()
    qs, origins = pick_queries(spec, cfg, ["  a   b ", "a b", "c"], spec_only=False)
    assert qs == ["a b", "c"] and origins == {"a b": "cli", "c": "cli"}


def test_tune_on_fixture(bench: tuple, tmp_path: Path) -> None:
    repo, spec, _ = bench
    truth = ast_ground_truth(repo, spec)
    queries = [*SPEC["queries"], NONSENSE]
    r = tune(repo, spec, queries, {}, truth, _cfg(tmp_path))
    assert r["n_queries"] == 3 and r["n_truth"] == len(truth) and r["sie_mode"] == "offline"
    assert 0 < r["all"]["recall"] <= 1 and r["lexical_net"]["recall"] > 0
    rows = {q["query"]: q for q in r["queries"]}
    assert rows[NONSENSE]["single"]["recall"] == 0.0 and rows[NONSENSE]["recommendation"] == "drop"
    assert NONSENSE not in r["suggested"]["queries"]
    assert r["suggested"]["recall"] >= r["all"]["recall"]
    assert r["search_runs"] == 1 + 2 * 3 + 1 + len(r["suggested"]["readded"])
    assert "zebra" in render_md(r)
    assert (tmp_path / "idx").is_dir() and not any(p.name.startswith(".index") for p in repo.iterdir())


def test_tune_with_truth_file_and_empty_queries(bench: tuple, tmp_path: Path) -> None:
    repo, spec, _ = bench
    one = [tuple(ast_ground_truth(repo, spec)[0])]
    r = tune(repo, spec, ["import requests"], {}, one, _cfg(tmp_path))
    assert r["n_truth"] == 1 and r["all"]["recall"] in (0.0, 1.0)
    with pytest.raises(ValueError, match="no queries"):
        tune(repo, spec, [], {}, one, _cfg(tmp_path))


def test_cli_json_and_md(bench: tuple, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    repo, _, spec_file = bench
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"truth": [list(t) for t in ast_ground_truth(repo, MigrationSpec.from_dict(SPEC))]}))
    rc = main(["query-tune", "--repo", str(repo), "--spec", str(spec_file), "--spec-only", "--truth", str(gt)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["truth_source"] == "file:gt.json" and out["n_queries"] == 2
    md = tmp_path / "qt.md"
    rc = main(["query-tune", "--repo", str(repo), "--spec", str(spec_file), "--query", NONSENSE,
               "--query", "requests.get call", "--format", "md", "--out", str(md)])
    text = capsys.readouterr().out
    assert rc == 0 and text.startswith("# Query ablation: req-mini") and md.read_text() == text


def test_cli_bad_input(bench: tuple, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    repo, _, spec_file = bench
    assert main(["query-tune", "--repo", str(repo), "--spec", str(spec_file), "--tolerance", "2"]) == 2
    assert "tolerance" in capsys.readouterr().err
    assert main(["query-tune", "--repo", str(tmp_path / "nope"), "--spec", str(spec_file)]) == 2
    assert "not a directory" in capsys.readouterr().err
    no_q = tmp_path / "noq.json"
    no_q.write_text(json.dumps({**SPEC, "queries": []}))
    assert main(["query-tune", "--repo", str(repo), "--spec", str(no_q), "--spec-only"]) == 2
    assert "no queries" in capsys.readouterr().err
