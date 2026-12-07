"""Tests for the ``score-dist`` feature. Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import score_dist as sd

SPEC = {"id": "req-mini", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.post"], "target_api": ["httpx.get", "httpx.post"]}
MOD = """import requests


def a(u):
    return requests.get(u)


def b(u):
    return requests.post(u)


def c(u):
    return u + 1


def d(u):
    return u * 2
"""
# truth: lines 1, 5, 9. (path, start, end, rerank, fused)
CANDS = [
    ("pkg/mod.py", 4, 5, 0.9, 1.0),     # TP
    ("pkg/mod.py", 12, 13, 0.6, 0.95),  # FP
    ("pkg/mod.py", 8, 9, 0.8, 0.9),     # TP
    ("pkg/mod.py", 16, 17, 0.3, 0.4),   # FP
    ("pkg/mod.py", 1, 1, None, 0.5),    # TP, unscored for rerank
]


def _setup(tmp_path: Path, cands=CANDS, *, repo: bool = True) -> Path:
    r = tmp_path / "repo"
    (r / "pkg").mkdir(parents=True)
    (r / "pkg" / "mod.py").write_text(MOD)
    run = tmp_path / "run"
    run.mkdir()
    rows = [{"chunk_id": f"{p}::{s}", "path": p, "start_line": s, "end_line": e, "rerank_score": rr,
             "fused_score": f, "dense_score": 0.2, "sparse_score": 3.0} for p, s, e, rr, f in cands]
    (run / "candidates.json").write_text(json.dumps({"candidates": rows}))
    (run / "summary.json").write_text(json.dumps({"repo": str(r) if repo else None, "dry_run": True}))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC}))
    (run / "eval.json").write_text(json.dumps({"retrieval": {
        "recall": 1.0, "n_truth": 3, "false_positives": [{"path": "pkg/mod.py", "start_line": 12, "end_line": 13},
                                                         {"path": "pkg/mod.py", "start_line": 16, "end_line": 17}]}}))
    return run


def test_quantile_interpolates() -> None:
    assert sd.quantile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert sd.quantile([5.0], 0.9) == 5.0
    with pytest.raises(ValueError):
        sd.quantile([], 0.5)


def test_describe_empty_and_full() -> None:
    e = sd.describe([], 2)
    assert e["n"] == 0 and e["unscored"] == 2 and e["median"] is None
    d = sd.describe([3.0, 1.0, 2.0], 0)
    assert d["min"] == 1.0 and d["max"] == 3.0 and d["median"] == 2.0 and d["mean"] == 2.0


def test_auc_cases() -> None:
    assert sd.auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert sd.auc([0.1], [0.9]) == 0.0
    assert sd.auc([0.5], [0.5]) == 0.5
    assert sd.auc([0.9, 0.5], [0.5, 0.1]) == 0.875
    assert sd.auc([], [1.0]) is None


def test_cohen_d_and_ks() -> None:
    assert sd.cohen_d([1.0, 2.0], [1.0]) is None
    assert sd.cohen_d([2.0, 2.0], [1.0, 1.0]) is None  # zero variance
    assert sd.cohen_d([3.0, 4.0], [1.0, 2.0]) > 0
    assert sd.ks_stat([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert sd.ks_stat([], [0.1]) is None


def test_histogram_bins() -> None:
    h = sd.histogram([0.0, 1.0], [0.5], 2)
    assert len(h) == 2 and h[0]["tp"] == 1 and h[1]["tp"] == 1 and sum(b["fp"] for b in h) == 1
    single = sd.histogram([0.4], [0.4], 5)
    assert len(single) == 1 and single[0]["tp"] == 1 and single[0]["fp"] == 1
    assert sd.histogram([], [], 3) == []


def test_sweep_and_suggest() -> None:
    covers = [frozenset({1}), frozenset(), frozenset({2}), frozenset()]
    scores = [0.9, 0.6, 0.8, 0.3]
    rows = sd.sweep(scores, covers, 0.5, keep_unscored=True)
    assert [r["threshold"] for r in rows] == [0.3, 0.6, 0.8, 0.9]
    best = sd.suggest(rows, None)
    assert best["threshold"] == 0.8 and best["f1"] == 1.0
    assert sd.suggest(rows, 1.0)["threshold"] == 0.8
    assert sd.suggest(rows, 1.01) is None
    assert sd.suggest([], None) is None


def test_sweep_unscored_drop_vs_keep() -> None:
    covers = [frozenset({1}), frozenset({2})]
    keep = sd.sweep([0.5, None], covers, 0.5, keep_unscored=True)
    drop = sd.sweep([0.5, None], covers, 0.5, keep_unscored=False)
    assert keep[0]["recall"] == 1.0 and drop[0]["recall"] == 0.5


def test_build_rerank_ast(tmp_path: Path) -> None:
    r = sd.build(_setup(tmp_path), scores=["rerank_score"], rerank_threshold=0.05)
    assert r["truth_source"] == "ast" and r["n_true"] == 3 and r["n_false"] == 2
    s = r["scores"][0]
    assert s["true_positives"]["n"] == 2 and s["true_positives"]["unscored"] == 1
    assert s["false_positives"]["n"] == 2
    assert s["separation"]["auc"] == 1.0
    assert s["suggested"]["threshold"] == 0.8 and s["suggested"]["recall"] == 1.0
    assert s["suggested"]["precision"] == 1.0
    assert s["current"]["threshold"] == 0.05 and s["current"]["precision"] == 0.6
    assert s["keep_all"]["kept"] == 5


def test_build_min_recall(tmp_path: Path) -> None:
    r = sd.build(_setup(tmp_path), scores=["fused_score"], min_recall=1.0)
    s = r["scores"][0]
    assert s["suggested"]["recall"] == 1.0 and "recall >= 1.0" in s["suggested"]["criterion"]
    assert s["current"] is None  # only rerank_score has a configured threshold


def test_build_all_scores_and_eval_truth(tmp_path: Path) -> None:
    from ariadne.features._recall_curve_rank import SCORE_KEYS

    r = sd.build(_setup(tmp_path, repo=False), scores=list(SCORE_KEYS))
    assert [s["score"] for s in r["scores"]] == list(SCORE_KEYS)
    assert r["truth_source"] == "eval" and r["exact"] is False and r["n_false"] == 2


def test_build_validation(tmp_path: Path) -> None:
    run = _setup(tmp_path)
    with pytest.raises(ValueError):
        sd.build(run, scores=["nope"])
    with pytest.raises(ValueError):
        sd.build(run, scores=["rerank_score"], bins=0)
    with pytest.raises(ValueError):
        sd.build(run, scores=["rerank_score"], min_recall=1.5)


def test_sweep_sampling_keeps_suggestion() -> None:
    rows = [{"threshold": i / 100} for i in range(100)]
    out = sd._sample(rows, 5, [0.37])
    assert len(out) <= 6 and {"threshold": 0.37} in out and out[0] == rows[0] and out[-1] == rows[-1]


def test_render_text_and_md(tmp_path: Path) -> None:
    r = sd.build(_setup(tmp_path), scores=["rerank_score"], rerank_threshold=0.05)
    text = sd.render(r)
    assert "== rerank_score ==" in text and "AUC 1.0000" in text and "suggested threshold 0.8" in text
    md = sd.render(r, md=True)
    assert md.startswith("# Score distributions: req-mini") and "```" in md


def test_render_notes_inverted_auc(tmp_path: Path) -> None:
    cands = [("pkg/mod.py", 4, 5, 0.1, 1.0), ("pkg/mod.py", 12, 13, 0.9, 1.0)]
    r = sd.build(_setup(tmp_path, cands), scores=["rerank_score"])
    assert r["scores"][0]["separation"]["auc"] == 0.0
    assert "AUC < 0.5" in sd.render(r)


def test_cli_json_default_uses_config_threshold(tmp_path: Path, capsys) -> None:
    run = _setup(tmp_path)
    assert main(["score-dist", "--run", str(run), "--set", "search.rerank_threshold=0.5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["scores"][0]["current"]["threshold"] == 0.5 and out["scores"][0]["current"]["kept"] == 4


def test_cli_text_all_out(tmp_path: Path, capsys) -> None:
    run = _setup(tmp_path)
    out_file = tmp_path / "sd.txt"
    assert main(["score-dist", "--run", str(run), "--score", "all", "--format", "text", "--bins", "3",
                 "--out", str(out_file)]) == 0
    text = capsys.readouterr().out
    assert text.count("== ") == 4 and out_file.read_text() == text


def test_cli_unscored_drop_and_truth_file(tmp_path: Path, capsys) -> None:
    run = _setup(tmp_path)
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"truth": [["pkg/mod.py", 1], ["pkg/mod.py", 5], ["pkg/mod.py", 9]]}))
    assert main(["score-dist", "--run", str(run), "--truth", str(gt), "--unscored", "drop"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["unscored"] == "drop" and out["truth_source"] == "file:gt.json"
    assert out["scores"][0]["keep_all"]["recall"] == 0.6667


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["score-dist", "--run", str(tmp_path / "nope")]) == 2
    assert main(["score-dist", "--run", str(_setup(tmp_path)), "--bins", "0"]) == 2


def test_cli_config_bins(tmp_path: Path, capsys) -> None:
    run = _setup(tmp_path)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"score-dist": {"bins": 2}}}))
    assert main(["score-dist", "--run", str(run), "--config", str(cfg)]) == 0
    assert len(json.loads(capsys.readouterr().out)["scores"][0]["histogram"]) == 2


def test_cli_out_refuses_run_artifact(tmp_path: Path) -> None:
    run = _setup(tmp_path)
    before = (run / "eval.json").read_text()
    assert main(["score-dist", "--run", str(run), "--out", str(run / "eval.json")]) == 2
    assert (run / "eval.json").read_text() == before


def test_nan_scores_are_unscored(tmp_path: Path, capsys) -> None:
    run = _setup(tmp_path)
    doc = json.loads((run / "candidates.json").read_text())
    doc["candidates"][0]["rerank_score"] = float("nan")
    (run / "candidates.json").write_text(json.dumps(doc))
    assert main(["score-dist", "--run", str(run)]) == 0
    s = json.loads(capsys.readouterr().out)["scores"][0]
    assert s["true_positives"]["unscored"] + s["false_positives"]["unscored"] >= 1
    assert all(r["threshold"] == r["threshold"] for r in s["sweep"])  # no NaN thresholds
