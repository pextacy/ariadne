"""Tests for the ``label`` feature: hand-labelled ground truth from a run's sites."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.eval.recall import recall_report
from ariadne.features import label_tool
from ariadne.features._label_tool_truth import load_truth, truth_from_doc

SPEC = {"id": "req-mini", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.Session"], "target_api": ["httpx.get", "httpx.Client"]}
API = """import requests
from requests import Session as S


def fetch(url):
    return requests.get(
        url,
        timeout=3,
    )


def client():
    return S()


NOTE = "requests.get is mentioned here"
"""


def _run(tmp_path: Path, sites: list[tuple[str, int]]) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "api.py").write_text(API)
    run = tmp_path / "run"
    run.mkdir()
    lines = API.splitlines()
    (run / "sites.json").write_text(json.dumps([
        {"id": f"pkg/api.py::<module>::1#{ln}", "path": p, "line": ln, "snippet": lines[ln - 1], "risk": "low"}
        for p, ln in sites]))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo), "spec": SPEC["id"]}))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": [], "planner": "offline-rules"}))
    return run, repo


def _cli(capsys: pytest.CaptureFixture, *argv: str) -> tuple[int, dict | None, str]:
    rc = main(["label", *map(str, argv)])
    cap = capsys.readouterr()
    return rc, (json.loads(cap.out) if cap.out.strip() else None), cap.err


def test_init_seeds_unlabeled_entries(tmp_path: Path) -> None:
    run, repo = _run(tmp_path, [("pkg/api.py", 1), ("pkg/api.py", 6), ("pkg/api.py", 16)])
    doc = label_tool.init_labels(run)
    assert [lab["id"] for lab in doc["labels"]] == ["L0001", "L0002", "L0003"]
    assert {lab["status"] for lab in doc["labels"]} == {"unlabeled"}
    assert doc["repo"] == str(repo.resolve()) and doc["spec"] == "req-mini"
    assert doc["labels"][1]["snippet"] == "return requests.get("


def test_init_merges_duplicate_site_lines(tmp_path: Path) -> None:
    run, _ = _run(tmp_path, [("pkg/api.py", 6), ("pkg/api.py", 6)])
    doc = label_tool.init_labels(run)
    assert len(doc["labels"]) == 1 and len(doc["labels"][0]["site_ids"]) == 2


def test_mark_by_id_site_id_location_and_unlabeled(tmp_path: Path) -> None:
    run, _ = _run(tmp_path, [("pkg/api.py", 1), ("pkg/api.py", 6), ("pkg/api.py", 16)])
    doc = label_tool.init_labels(run)
    assert label_tool.mark(doc, ["pkg/api.py:16"], "false", "string") == ["L0003"]
    assert label_tool.mark(doc, ["pkg/api.py::<module>::1#1"], "true", None) == ["L0001"]
    assert label_tool.mark(doc, ["unlabeled"], "true", None) == ["L0002"]
    assert doc["labels"][2]["note"] == "string"
    with pytest.raises(ValueError, match="no label matches"):
        label_tool.mark(doc, ["L0099"], "true", None)


def test_add_missed_site_and_rejects_duplicates(tmp_path: Path) -> None:
    run, _ = _run(tmp_path, [("pkg/api.py", 1)])
    doc = label_tool.init_labels(run)
    lab = label_tool.add(doc, "./pkg/api.py:13", "alias call")
    assert lab["id"] == "L0002" and lab["status"] == "true" and lab["source"] == "manual"
    assert lab["snippet"] == "return S()"
    with pytest.raises(ValueError, match="already label"):
        label_tool.add(doc, "pkg/api.py:13", None)
    with pytest.raises(ValueError, match="does not exist"):
        label_tool.add(doc, "pkg/nope.py:1", None)
    with pytest.raises(ValueError, match="path:line"):
        label_tool.add(doc, "pkg/api.py", None)


def test_stats_precision_and_recall(tmp_path: Path) -> None:
    run, _ = _run(tmp_path, [("pkg/api.py", 1), ("pkg/api.py", 6), ("pkg/api.py", 16)])
    doc = label_tool.init_labels(run)
    label_tool.mark(doc, ["L0003"], "false", None)
    label_tool.mark(doc, ["L0001"], "true", None)
    st = label_tool.stats(doc)
    assert st["by_status"] == {"unlabeled": 1, "true": 1, "false": 1} and not st["complete"]
    label_tool.mark(doc, ["L0002"], "true", None)
    label_tool.add(doc, "pkg/api.py:2", None)
    label_tool.add(doc, "pkg/api.py:13", None)
    st = label_tool.stats(doc)
    assert st["precision"] == round(2 / 3, 4) and st["recall"] == 0.5 and st["n_truth"] == 4 and st["complete"]


def test_export_matches_ast_recall_semantics(tmp_path: Path) -> None:
    run, repo = _run(tmp_path, [("pkg/api.py", 1), ("pkg/api.py", 7), ("pkg/api.py", 16)])
    doc = label_tool.init_labels(run)
    label_tool.mark(doc, ["L0001", "L0002"], "true", None)
    label_tool.mark(doc, ["L0003"], "false", None)
    with pytest.raises(ValueError, match="unlabeled"):
        label_tool.export({**doc, "labels": doc["labels"] + [{**doc["labels"][0], "id": "L9", "status": "unlabeled",
                                                              "line": 2}]}, allow_unlabeled=False)
    truth_doc = label_tool.export(doc, allow_unlabeled=False)
    assert truth_doc["truth"] == [["pkg/api.py", 1], ["pkg/api.py", 7]]
    assert ["pkg/api.py", 7, 6, 9] in truth_doc["statement_spans"]  # multi-line call statement span
    truth = truth_from_doc(truth_doc)
    # a prediction on another line of the same statement matches, exactly like AST truth spans
    assert recall_report([("pkg/api.py", 6)], truth)["tp"] == 1


def test_load_truth_accepts_all_shapes(tmp_path: Path) -> None:
    shapes = [
        [["a.py", 3], ["a.py", 1]],
        [{"path": "a.py", "line": 1}, {"path": "a.py", "line": 3}],
        {"truth": [["a.py", 1], ["a.py", 3]]},
        {"usages": [["a.py", 3]], "statement_spans": [["a.py", 3, 3, 4]],
         "import_statements": [["a.py", 1, 1, 2]]},
    ]
    for i, doc in enumerate(shapes):
        f = tmp_path / f"t{i}.json"
        f.write_text(json.dumps(doc))
        assert list(load_truth(f)) == [("a.py", 1), ("a.py", 3)]
    assert load_truth(f).spans == {("a.py", 3): (3, 4), ("a.py", 1): (1, 2)}
    f.write_text(json.dumps({"nope": 1}))
    with pytest.raises(ValueError):
        load_truth(f)


def test_cli_full_workflow(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    run, _ = _run(tmp_path, [("pkg/api.py", 1), ("pkg/api.py", 6), ("pkg/api.py", 16)])
    labels, gt = tmp_path / "labels.json", tmp_path / "gt.json"
    rc, out, _ = _cli(capsys, "--init", "--run", run, "--out", labels)
    assert rc == 0 and out["n_labels"] == 3
    rc, _, err = _cli(capsys, "--init", "--run", run, "--out", labels)
    assert rc == 2 and "already exists" in err
    rc, out, _ = _cli(capsys, "--labels", labels, "--mark", "L0003", "--as", "false", "--note", "string")
    assert rc == 0 and out["marked"] == ["L0003"] and out["remaining_unlabeled"] == 2
    rc, _, err = _cli(capsys, "--labels", labels, "--export", gt)
    assert rc == 2 and "unlabeled" in err and not gt.exists()
    _cli(capsys, "--labels", labels, "--mark", "unlabeled", "--as", "true")
    rc, out, _ = _cli(capsys, "--labels", labels, "--add", "pkg/api.py:13")
    assert rc == 0 and out["label"]["id"] == "L0004"
    rc, out, _ = _cli(capsys, "--labels", labels, "--stats")
    assert out["precision"] == round(2 / 3, 4) and out["recall"] == round(2 / 3, 4)
    rc, out, _ = _cli(capsys, "--labels", labels, "--export", gt)
    assert rc == 0 and out["sites"] == 3 and out["false_positives"] == 1
    assert json.loads(gt.read_text())["generator"] == "ariadne label"


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rc, _, err = _cli(capsys, "--stats")
    assert rc == 2 and "--labels" in err
    bad = tmp_path / "bad.json"
    bad.write_text("[]")
    rc, _, err = _cli(capsys, "--labels", bad, "--stats")
    assert rc == 2 and "not an ariadne labels file" in err
    run, _ = _run(tmp_path, [("pkg/api.py", 1)])
    labels = tmp_path / "l.json"
    _cli(capsys, "--init", "--run", run, "--out", labels)
    rc, _, err = _cli(capsys, "--labels", labels, "--mark", "L0001")
    assert rc == 2 and "--as" in err
    rc, _, err = _cli(capsys, "--init", "--run", tmp_path / "missing", "--out", tmp_path / "x.json")
    assert rc == 2 and "not found" in err


def test_add_rejects_paths_outside_the_repo(tmp_path: Path) -> None:
    run, _ = _run(tmp_path, [("pkg/api.py", 1)])
    doc = label_tool.init_labels(run)
    (tmp_path / "secret.txt").write_text("token\n")
    for loc in ("../secret.txt:1", "pkg/../../secret.txt:1", "/etc/passwd:1"):
        with pytest.raises(ValueError, match="repo-relative"):
            label_tool.add(doc, loc, None)
