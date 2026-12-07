"""Tests for the ``sweep`` feature: one config key over many values, offline eval per value."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import MigrationSpec
from ariadne.eval.groundtruth import ast_ground_truth
from ariadne.features._fixture_gen_build import Options, build_fixture
from ariadne.features.fixture_gen import write_fixture
from ariadne.features.threshold_sweep import COLUMNS, key_known, parse_values, render_csv, render_md, sweep

from _support import index_cfg as _cfg

SPEC = {"id": "req-mini", "title": "requests to httpx", "description": "Replace requests with httpx.",
        "source_api": ["requests.get", "requests.post", "requests.Session"],
        "target_api": ["httpx.get", "httpx.post", "httpx.Client"]}


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, MigrationSpec, Path]:
    root = tmp_path_factory.mktemp("sweep")
    spec = MigrationSpec.from_dict(SPEC)
    repo = root / "repo"
    write_fixture(repo, build_fixture(spec, Options(n_modules=4, seed=3)).files)
    spec_file = root / "spec.json"
    spec_file.write_text(json.dumps(SPEC))
    return repo, spec, spec_file


def test_parse_values() -> None:
    assert parse_values("10, 0.5,abc,true", None) == [10, 0.5, "abc", True]
    assert parse_values(None, ['[".git","tests"]', "x"]) == [[".git", "tests"], "x"]
    with pytest.raises(ValueError, match="--values"):
        parse_values(" , ", None)


def test_key_known() -> None:
    cfg = {"search": {"rrf_k": 60}, "act": 3}
    assert key_known(cfg, "search.rrf_k") and not key_known(cfg, "search.top_k")
    assert not key_known(cfg, "act.batch_size")


def test_sweep_rerank_top_n(bench: tuple, tmp_path: Path) -> None:
    repo, spec, _ = bench
    truth = ast_ground_truth(repo, spec)
    r = sweep(repo, spec, truth, _cfg(tmp_path), "search.rerank_top_n", [1, 60])
    assert [row["value"] for row in r["rows"]] == [1, 60] and {row["status"] for row in r["rows"]} == {"ok"}
    small, big = r["rows"]
    assert small["n_candidates"] <= big["n_candidates"]
    assert 0 < small["retrieval_recall"] <= big["retrieval_recall"]  # the lexical net still finds most sites
    for row in r["rows"]:
        assert 0 <= row["sites_f1"] <= 1 and row["seconds"] >= 0
    assert r["best"]["value"] in (1, 60) and r["key_known"] and r["n_truth"] == len(truth)


def test_failing_value_is_recorded_and_sweep_continues(bench: tuple, tmp_path: Path) -> None:
    repo, spec, _ = bench
    truth = ast_ground_truth(repo, spec)
    r = sweep(repo, spec, truth, _cfg(tmp_path), "search.rrf_k", ["abc", 60])
    assert r["rows"][0]["status"] == "error" and "ValueError" in r["rows"][0]["error"]
    assert r["rows"][1]["status"] == "ok" and r["best"]["value"] == 60


def test_best_tie_breaks_on_precision_then_order(bench: tuple, tmp_path: Path) -> None:
    repo, spec, _ = bench
    truth = ast_ground_truth(repo, spec)
    r = sweep(repo, spec, truth, _cfg(tmp_path), "features.sweep.unused", [1, 2])
    assert r["best"]["value"] == 1 and not r["key_known"]  # identical runs: the earlier value wins
    with pytest.raises(ValueError, match="metric"):
        sweep(repo, spec, truth, _cfg(tmp_path), "search.rrf_k", [1], metric="nope")


def test_renderers() -> None:
    r = {"key": "search.rrf_k", "spec": "s", "n_truth": 3, "metric": "sites_f1", "key_known": False,
         "rows": [{"value": 10, "status": "ok", "retrieval_recall": 1.0, "retrieval_precision": 0.5,
                   "sites_recall": 1.0, "sites_precision": 1.0, "sites_f1": 1.0, "n_candidates": 4,
                   "n_sites": 3, "seconds": 0.1},
                  {"value": "x|y", "status": "error", "error": "ValueError: bad"}],
         "best": {"value": 10, "sites_f1": 1.0, "seconds": 0.1}}
    rows = list(csv.reader(io.StringIO(render_csv(r))))
    assert rows[0] == list(COLUMNS) and rows[1][0] == "10" and rows[2][-1] == "ValueError: bad"
    md = render_md(r)
    assert "| **10** | ok |" in md and "error: ValueError: bad" in md and "warning" in md


def test_cli_formats(bench: tuple, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    repo, _, spec_file = bench
    base = ["sweep", "--repo", str(repo), "--spec", str(spec_file), "--key", "search.rerank_threshold"]
    rc = main([*base, "--values", "0,0.9"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and len(out["rows"]) == 2 and out["truth_source"] == "ast"
    out_file = tmp_path / "s.csv"
    rc = main([*base, "--value", "0.05", "--format", "csv", "--out", str(out_file)])
    text = capsys.readouterr().out
    assert rc == 0 and text.splitlines()[0].startswith("value,status") and out_file.read_text() == text
    rc = main([*base, "--values", "0.05", "--format", "md", "--metric", "retrieval_recall"])
    assert rc == 0 and "metric `retrieval_recall`" in capsys.readouterr().out


def test_cli_truth_file_and_unknown_key_warning(bench: tuple, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    repo, spec, spec_file = bench
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps([list(t) for t in ast_ground_truth(repo, spec)][:2]))
    rc = main(["sweep", "--repo", str(repo), "--spec", str(spec_file), "--truth", str(gt),
               "--key", "search.top_k", "--values", "10"])
    cap = capsys.readouterr()
    out = json.loads(cap.out)
    assert rc == 0 and out["n_truth"] == 2 and not out["key_known"] and "not in the loaded config" in cap.err


def test_cli_bad_input(bench: tuple, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    repo, _, spec_file = bench
    assert main(["sweep", "--repo", str(repo), "--spec", str(spec_file), "--key", "a..b", "--values", "1"]) == 2
    assert "dotted" in capsys.readouterr().err
    assert main(["sweep", "--repo", str(repo), "--spec", str(spec_file), "--key", "search.rrf_k"]) == 2
    assert "--values" in capsys.readouterr().err
    assert main(["sweep", "--repo", str(tmp_path / "x"), "--spec", str(spec_file), "--key", "k",
                 "--values", "1"]) == 2


def test_render_md_escapes_pipes_in_values() -> None:
    result = {"key": "k", "spec": "s", "rows": [{"value": "a|b", "status": "ok", "sites_f1": 1.0}],
              "n_truth": 0, "metric": "sites_f1", "key_known": True, "best": None}
    row = [ln for ln in render_md(result).splitlines() if ln.startswith("| a")][0]
    assert "a\\|b" in row and row.count(" | ") == len(COLUMNS) - 2
