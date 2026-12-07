"""Tests for the ``recall-curve`` feature (and its shared ``_recall_curve_rank`` helper). Offline, tmp_path only."""
from __future__ import annotations

import json
import math
import xml.dom.minidom
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _recall_curve_rank as rk
from ariadne.features import recall_curve as rc

SPEC = {"id": "req-mini", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.post"], "target_api": ["httpx.get", "httpx.post"]}
MOD = """import requests


def a(u):
    return requests.get(u)


def b(u):
    return requests.post(u)


def c(u):
    return u + 1
"""
# AST truth: pkg/mod.py lines 1 (import), 5, 9
CANDS = [  # stored order = the pipeline's ranking
    ("pkg/mod.py", 4, 5, 0.9, 1.0),     # relevant (line 5)
    ("pkg/mod.py", 12, 13, 0.8, 0.95),  # false positive
    ("pkg/mod.py", 8, 9, 0.7, 0.9),     # relevant (line 9)
    ("pkg/mod.py", 1, 1, None, 0.5),    # relevant (import), lexical only: no rerank score
]


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text(MOD)
    return repo


def _run(tmp_path: Path, repo: Path | None, cands=CANDS, *, name: str = "run", eval_doc: dict | None = None,
         plan: bool = True) -> Path:
    run = tmp_path / name
    run.mkdir()
    rows = [{"chunk_id": f"{p}::{s}", "path": p, "start_line": s, "end_line": e, "rerank_score": r,
             "fused_score": f, "dense_score": 0.1, "sparse_score": 1.0, "matched_queries": []}
            for p, s, e, r, f in cands]
    (run / "candidates.json").write_text(json.dumps({"queries": ["q"], "candidates": rows}))
    (run / "summary.json").write_text(json.dumps({"spec": SPEC["id"], "repo": str(repo) if repo else None,
                                                  "dry_run": True}))
    if plan:
        (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": []}))
    if eval_doc is not None:
        (run / "eval.json").write_text(json.dumps(eval_doc))
    return run


def _eval_doc() -> dict:
    return {"retrieval": {"recall": 1.0, "precision": 0.75, "n_truth": 3,
                          "false_positives": [{"path": "pkg/mod.py", "start_line": 12, "end_line": 13}]}}


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Path, Path]:
    repo = _repo(tmp_path)
    return repo, _run(tmp_path, repo, eval_doc=_eval_doc())


def test_rank_file_order_and_by_score() -> None:
    cands = [{"path": "a", "start_line": 1, "end_line": 1, "rerank_score": s} for s in (0.2, None, 0.9)]
    assert rk.rank(cands, "file") == cands
    assert [c["rerank_score"] for c in rk.rank(cands, "rerank_score")] == [0.9, 0.2, None]
    with pytest.raises(ValueError):
        rk.rank(cands, "bogus")


def test_match_sets_with_statement_widening(setup) -> None:
    from ariadne.eval.groundtruth import TruthList

    repo, _ = setup
    truth = TruthList([("pkg/mod.py", 5)])
    cands = [{"path": "pkg/mod.py", "start_line": 4, "end_line": 4}, {"path": "./pkg/mod.py", "start_line": 5,
                                                                      "end_line": 5}]
    sets = rk.match_sets(cands, truth, repo)
    assert sets[1] == {("pkg/mod.py", 5)}
    assert sets[0] == frozenset()  # line 4 is the def header, a different statement


def test_match_sets_agree_with_recall_report(setup) -> None:
    from ariadne.eval.groundtruth import ast_ground_truth
    from ariadne.core.types import MigrationSpec
    from ariadne.eval.recall import recall_report

    repo, _ = setup
    truth = ast_ground_truth(repo, MigrationSpec.from_dict(SPEC))
    cands = [{"path": p, "start_line": s, "end_line": e} for p, s, e, *_ in CANDS]
    sets = rk.match_sets(cands, truth, repo)
    rep = recall_report(cands, truth, repo=repo)
    assert len(set().union(*sets)) == rep["tp"]
    assert sum(1 for s in sets if s) == rep["matched_predictions"]


def test_eval_labels_and_errors() -> None:
    cands = [{"path": p, "start_line": s, "end_line": e} for p, s, e, *_ in CANDS]
    rel, n, rec = rk.eval_labels(cands, _eval_doc())
    assert rel == [True, False, True, True] and n == 3 and rec == 1.0
    with pytest.raises(ValueError):
        rk.eval_labels(cands, {"retrieval": {}})


def test_resolve_truth_auto_picks(setup, tmp_path: Path) -> None:
    repo, run = setup
    assert rk.resolve_truth(run)["source"] == "ast"
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"truth": [["pkg/mod.py", 5]]}))
    assert rk.resolve_truth(run, truth_path=gt)["source"] == "file"
    no_repo = _run(tmp_path, None, name="norepo", eval_doc=_eval_doc())
    assert rk.resolve_truth(no_repo)["source"] == "eval"
    with pytest.raises(ValueError):
        rk.resolve_truth(run, source="file")
    with pytest.raises(ValueError):
        rk.resolve_truth(no_repo, source="ast")


def test_resolve_truth_requires_candidates(tmp_path: Path) -> None:
    run = tmp_path / "r"
    run.mkdir()
    (run / "summary.json").write_text("{}")
    with pytest.raises(ValueError):
        rk.resolve_truth(run)


def test_curve_values() -> None:
    covers = [frozenset({1}), frozenset(), frozenset({2}), frozenset({3})]
    rows = rc.curve(covers, 1 / 3)
    assert [r["recall"] for r in rows] == [0.3333, 0.3333, 0.6667, 1.0]
    assert [r["precision"] for r in rows] == [1.0, 0.5, 0.6667, 0.75]
    assert rows[0]["ndcg"] == 1.0
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    dcg = 1 + 1 / math.log2(4) + 1 / math.log2(5)
    assert rows[3]["ndcg"] == round(dcg / idcg, 4)
    assert rows[-1]["hits"] == 3


def test_curve_overlapping_covers_count_once() -> None:
    rows = rc.curve([frozenset({1, 2}), frozenset({2})], 0.5)
    assert [r["recall"] for r in rows] == [1.0, 1.0]
    assert rows[1]["precision"] == 1.0


def test_summary_metrics() -> None:
    covers = [frozenset(), frozenset({"a"}), frozenset({"a", "b"})]
    m = rc.summary_metrics(covers, 3, exact=True)
    assert m["first_relevant_rank"] == 2 and m["rr"] == 0.5
    assert m["mrr_truth"] == round((1 / 2 + 1 / 3) / 3, 4)
    assert m["ap"] == round((1 / 2 + 2 / 3) / 2, 4)
    assert rc.summary_metrics([frozenset()], 1, exact=False) == {
        "first_relevant_rank": None, "rr": 0.0, "mrr_truth": None, "ap": 0.0, "n_relevant": 0}


def test_k_at_and_parse_ks() -> None:
    rows = [{"k": 1, "recall": 0.5}, {"k": 2, "recall": 0.95}]
    assert rc.k_at(rows, 0.95) == 2 and rc.k_at(rows, 0.99) is None
    assert rc.parse_ks("1, 3,10", [5]) == [1, 3, 10]
    assert rc.parse_ks(None, [5]) == [5]
    for bad in ("x", "0", ""):
        with pytest.raises(ValueError):
            rc.parse_ks(bad, [1])


def test_build_ast_truth(setup) -> None:
    _, run = setup
    r = rc.build(run, target=0.6)
    assert r["truth_source"] == "ast" and r["exact"] and r["n_truth"] == 3
    assert r["n_candidates"] == 4 and r["k_at_target"] == 3
    assert r["final"]["recall"] == 1.0 and r["final"]["precision"] == 0.75
    assert [row["k"] for row in r["at_k"]] == [1, 4]
    assert r["curve"][0] == [1, 0.3333, 1.0]


def test_build_by_score_changes_order(setup) -> None:
    _, run = setup
    by_fused = rc.build(run, by="fused_score")
    by_rerank = rc.build(run, by="rerank_score")
    assert by_fused["ranked_by"] == "fused_score"
    # rerank puts the unscored import chunk last; both still end at full recall
    assert by_rerank["final"]["recall"] == by_fused["final"]["recall"] == 1.0


def test_build_eval_truth_is_approximate(tmp_path: Path) -> None:
    run = _run(tmp_path, None, eval_doc=_eval_doc())
    r = rc.build(run)
    assert r["truth_source"] == "eval" and r["exact"] is False and r["mrr_truth"] is None
    assert r["final"]["recall"] == 1.0 and r["final"]["precision"] == 0.75
    assert r["warnings"]


def test_build_target_validation(setup) -> None:
    _, run = setup
    with pytest.raises(ValueError):
        rc.build(run, target=0)


def test_ascii_plot_shape() -> None:
    pts = [[k, k / 10, 1.0] for k in range(1, 11)]
    plot = rc.ascii_plot(pts, target=0.5, width=10, height=5)
    lines = plot.splitlines()
    assert lines[0].startswith("1.00 |") and "P" in lines[0]
    assert any("-" in ln.split("|", 1)[1] for ln in lines[:5])
    assert "k=10" in plot
    assert rc.ascii_plot([]) == "(no candidates)"


def test_svg_is_valid_xml(setup) -> None:
    _, run = setup
    doc = rc.svg(rc.build(run, target=0.6))
    xml.dom.minidom.parseString(doc)
    assert doc.count("<polyline") == 2 and "k=3" in doc


def test_cli_json(setup, capsys) -> None:
    _, run = setup
    assert main(["recall-curve", "--run", str(run)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_truth"] == 3 and out["target"] == 0.95


def test_cli_text_svg_out(setup, tmp_path: Path, capsys) -> None:
    _, run = setup
    svg_path, out_path = tmp_path / "c.svg", tmp_path / "c.txt"
    assert main(["recall-curve", "--run", str(run), "--format", "text", "--k", "1,2",
                 "--svg", str(svg_path), "--out", str(out_path)]) == 0
    text = capsys.readouterr().out
    assert "recall  precision" in text and "R recall" in text
    assert out_path.read_text() == text and svg_path.read_text().startswith("<svg")


def test_cli_md(setup, capsys) -> None:
    _, run = setup
    assert main(["recall-curve", "--run", str(run), "--format", "md"]) == 0
    assert capsys.readouterr().out.startswith("# Recall curve: req-mini")


def test_cli_check_exit_codes(tmp_path: Path, capsys) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, cands=[("pkg/mod.py", 12, 13, 0.9, 1.0)])
    assert main(["recall-curve", "--run", str(run), "--check"]) == 1
    assert json.loads(capsys.readouterr().out)["target_reached"] is False
    assert main(["recall-curve", "--run", str(run)]) == 0


def test_cli_truth_file(setup, tmp_path: Path, capsys) -> None:
    _, run = setup
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"truth": [["pkg/mod.py", 5], ["pkg/mod.py", 9]]}))
    assert main(["recall-curve", "--run", str(run), "--truth", str(gt)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["truth_source"] == "file:gt.json" and out["n_truth"] == 2 and out["k_at_target"] == 3


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["recall-curve", "--run", str(tmp_path / "missing")]) == 2
    assert main(["recall-curve", "--run", str(tmp_path), "--k", "zero"]) == 2


def test_config_defaults(setup, tmp_path: Path, capsys) -> None:
    _, run = setup
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"recall-curve": {"target": 0.3, "ks": [2]}}}))
    assert main(["recall-curve", "--run", str(run), "--config", str(cfg)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["target"] == 0.3 and out["k_at_target"] == 1 and [r["k"] for r in out["at_k"]] == [2, 4]


def test_run_dir_untouched(setup, capsys) -> None:
    _, run = setup
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    main(["recall-curve", "--run", str(run), "--format", "text"])
    capsys.readouterr()
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before


def test_nan_and_inf_scores_count_as_unscored() -> None:
    cands = [{"path": "a", "start_line": 1, "end_line": 1, "rerank_score": s}
             for s in (0.2, float("nan"), 0.9, float("inf"))]
    assert rk.score_of(cands[1], "rerank_score") is None and rk.score_of(cands[3], "rerank_score") is None
    ranked = rk.rank(cands, "rerank_score")
    assert [c["rerank_score"] for c in ranked[:2]] == [0.9, 0.2]


def test_eval_labels_non_finite_recall_and_malformed_fp() -> None:
    cands = [{"path": "a", "start_line": 1, "end_line": 2}]
    doc = {"retrieval": {"recall": float("nan"), "n_truth": True,
                         "false_positives": [{"path": "b", "start_line": None, "end_line": "x"}]}}
    rel, n_truth, recall = rk.eval_labels(cands, doc)
    assert rel == [True] and n_truth == 0 and recall == 1.0


def test_malformed_candidate_lines_are_bad_input(tmp_path: Path, capsys) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo)
    doc = json.loads((run / "candidates.json").read_text())
    doc["candidates"][0]["start_line"] = None
    (run / "candidates.json").write_text(json.dumps(doc))
    assert main(["recall-curve", "--run", str(run)]) == 2
    assert "integer start_line" in capsys.readouterr().err


def test_out_and_svg_refuse_run_artifacts(setup) -> None:
    _, run = setup
    before = (run / "candidates.json").read_text()
    assert main(["recall-curve", "--run", str(run), "--out", str(run / "candidates.json")]) == 2
    assert main(["recall-curve", "--run", str(run), "--svg", str(run / "eval.json")]) == 2
    assert (run / "candidates.json").read_text() == before


def test_config_ks_below_one_is_bad_input() -> None:
    with pytest.raises(ValueError):
        rc.parse_ks(None, [0, 5])
