"""Tests for the ``errors`` feature: categorized false positives / negatives of a run."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import MigrationSpec
from ariadne.eval.groundtruth import ast_ground_truth
from ariadne.features._error_analysis_classify import Classifier, is_test_path
from ariadne.features._fixture_gen_build import Options, build_fixture
from ariadne.features.error_analysis import analyze, render_md
from ariadne.features.fixture_gen import write_fixture

SPEC = {"id": "req-mini", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.post", "requests.Session"],
        "target_api": ["httpx.get", "httpx.post", "httpx.Client"]}
MOD = '''import requests
import requests as rq
from requests import get
import importlib


def a(u):
    """Calls requests.get under the hood."""
    return rq.get(u)


def b(u):
    return get(u)


def c(u):
    return getattr(requests, "get")(u)


def d(u):
    return requests.get(u)
'''
TEST = "import requests\n\n\ndef test_x():\n    assert requests.get\n"


def _spec() -> MigrationSpec:
    return MigrationSpec.from_dict(SPEC)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "mod.py").write_text(MOD)
    (repo / "tests" / "test_mod.py").write_text(TEST)
    (repo / "requirements.txt").write_text("requests>=2\n")
    return repo


def _run(tmp_path: Path, repo: Path, sites: list[tuple[str, int]], name: str = "run",
         candidates: list[tuple[str, int, int]] | None = None) -> Path:
    run = tmp_path / name
    run.mkdir()
    (run / "sites.json").write_text(json.dumps([{"id": f"{p}#{ln}", "path": p, "line": ln} for p, ln in sites]))
    (run / "candidates.json").write_text(json.dumps({"queries": [], "candidates": [
        {"chunk_id": f"{p}::{s}", "path": p, "start_line": s, "end_line": e} for p, s, e in candidates or []]}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo), "dry_run": True}))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": []}))
    return run


def test_classifier_categories(tmp_path: Path) -> None:
    clf = Classifier(_repo(tmp_path), SPEC["source_api"])
    assert clf.classify("pkg/mod.py", 2, 2).category == "import-only"
    assert clf.classify("pkg/mod.py", 8, 8).category == "string-mention"       # docstring line
    v = clf.classify("pkg/mod.py", 9, 9)
    assert v.category == "aliased-call" and v.refs == ["rq -> requests"]
    assert clf.classify("pkg/mod.py", 13, 13).category == "aliased-call"       # bare from-import
    assert clf.classify("pkg/mod.py", 17, 17).category == "dynamic-access"
    assert clf.classify("pkg/mod.py", 21, 21).category == "other"              # plain requests.get
    assert clf.classify("tests/test_mod.py", 5, 5).category == "test-file"
    assert clf.classify("requirements.txt", 1, 1).category == "other"
    assert "non-Python" in clf.classify("requirements.txt", 1, 1).reason
    assert clf.classify("pkg/gone.py", 1, 1).reason.startswith("file not readable")


def test_is_test_path() -> None:
    assert is_test_path("tests/a.py") and is_test_path("pkg/test_a.py") and is_test_path("a/conftest.py")
    assert is_test_path("pkg/a_test.py") and not is_test_path("pkg/contest.py")


def test_analyze_counts_and_suggestions(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    truth = ast_ground_truth(repo, _spec())
    kept = [t for t in truth if t not in {("pkg/mod.py", 2), ("pkg/mod.py", 9), ("pkg/mod.py", 13),
                                          ("tests/test_mod.py", 5)}]
    run = _run(tmp_path, repo, [*kept, ("pkg/mod.py", 8), ("pkg/mod.py", 17), ("requirements.txt", 1)])
    r = analyze(run, context=1)
    assert r["fn"] == 4 and r["fp"] == 3 and r["truth_source"] == "ast"
    assert r["counts"]["false_negatives"] == {"import-only": 1, "dynamic-access": 0, "string-mention": 0,
                                              "aliased-call": 2, "test-file": 1, "other": 0}
    assert r["counts"]["false_positives"]["string-mention"] == 1
    assert r["counts"]["false_positives"]["dynamic-access"] == 1
    assert r["counts"]["false_positives"]["other"] == 1
    alias = next(s for s in r["suggestions"] if s["kind"] == "false_negative" and s["category"] == "aliased-call")
    assert "rq (requests) call via alias" in alias["queries"] and "get (requests.get) call via alias" in alias["queries"]
    fn9 = next(i for i in r["false_negatives"] if i["line"] == 9)
    assert fn9["context"] == ["      8 |     \"\"\"Calls requests.get under the hood.\"\"\"",
                              ">     9 |     return rq.get(u)", "     10 | "]


def test_analyze_with_truth_file_and_clean_run(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    truth_file = tmp_path / "gt.json"
    truth_file.write_text(json.dumps({"truth": [["pkg/mod.py", 21]]}))
    run = _run(tmp_path, repo, [("pkg/mod.py", 21)])
    r = analyze(run, truth_path=truth_file)
    assert r["recall"] == 1.0 and r["precision"] == 1.0 and r["truth_source"] == "file:gt.json"
    assert r["suggestions"] == [] and r["false_positives"] == []


def test_retrieval_level_uses_candidates(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [], candidates=[("pkg/mod.py", 7, 9), ("pkg/mod.py", 16, 17)])
    r = analyze(run, level="retrieval")
    assert r["n_predicted"] == 2 and r["fp"] == 1
    assert r["false_positives"][0]["start_line"] == 16 and r["false_positives"][0]["category"] == "dynamic-access"


def test_drift_warning_for_kept_batches(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [("pkg/mod.py", 21)])
    (run / "summary.json").write_text(json.dumps({"repo": str(repo), "dry_run": False, "batches": {"kept": 2}}))
    assert "drifted" in analyze(run)["warnings"][0]


def test_fixture_decoys_and_alias_misses(tmp_path: Path) -> None:
    spec = _spec()
    fx = build_fixture(spec, Options(n_modules=4, seed=1))
    repo = tmp_path / "fx"
    write_fixture(repo, fx.files)
    truth = [tuple(t) for t in fx.truth["truth"]]
    missed = [t for t in truth if any(s["path"] == t[0] and s["line"] == t[1] and s["kind"] == "usage"
                                      for s in fx.truth["sites"])][:3]
    decoys = [(d["path"], d["line"]) for d in fx.truth["decoys"] if d["kind"] in ("docstring", "string")][:3]
    run = _run(tmp_path, repo, [t for t in truth if t not in missed] + decoys)
    r = analyze(run)
    assert r["fn"] == len(missed) and r["fp"] == len(decoys)
    assert {i["category"] for i in r["false_positives"]} == {"string-mention"}
    assert all(i["category"] in ("aliased-call", "other", "dynamic-access") for i in r["false_negatives"])


def test_cli_json_md_and_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [("pkg/mod.py", 21), ("pkg/mod.py", 8)])
    out_file = tmp_path / "errors.md"
    rc = main(["errors", "--run", str(run), "--format", "md", "--out", str(out_file)])
    text = capsys.readouterr().out
    assert rc == 1 and text.startswith("# Error analysis: req-mini (sites)") and out_file.read_text() == text
    assert "| string-mention | 1 |" in text and "## False negatives" in text
    clean = _run(tmp_path, repo, [("pkg/mod.py", 21)], name="clean")
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps([["pkg/mod.py", 21]]))
    rc = main(["errors", "--run", str(clean), "--truth", str(gt)])
    assert rc == 0 and json.loads(capsys.readouterr().out)["fp"] == 0
    rc = main(["errors", "--run", str(tmp_path / "nope")])
    assert rc == 2 and "not found" in capsys.readouterr().err
    rc = main(["errors", "--run", str(run), "--context", "-1"])
    assert rc == 2


def test_render_md_without_errors() -> None:
    r = {"spec": "s", "level": "sites", "run": "r", "truth_source": "ast", "recall": 1.0, "precision": 1.0,
         "tp": 1, "fp": 0, "fn": 0, "n_truth": 1, "warnings": [], "suggestions": [],
         "counts": {"false_positives": dict.fromkeys(["import-only", "dynamic-access", "string-mention",
                                                      "aliased-call", "test-file", "other"], 0),
                    "false_negatives": dict.fromkeys(["import-only", "dynamic-access", "string-mention",
                                                      "aliased-call", "test-file", "other"], 0)},
         "false_positives": [], "false_negatives": []}
    assert "no errors" in render_md(r)


def test_coverage_suggestion_lists_unpredicted_files(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    truth = ast_ground_truth(repo, _spec())
    run = _run(tmp_path, repo, [t for t in truth if t[0] == "pkg/mod.py"])
    r = analyze(run)
    cov = next(s for s in r["suggestions"] if s["category"] == "coverage")
    assert cov["files"] == ["tests/test_mod.py"] and r["fn"] == 2
    assert r["counts"]["false_negatives"]["import-only"] == 1 and r["counts"]["false_negatives"]["test-file"] == 1


def test_classifier_never_reads_outside_the_repo(tmp_path: Path) -> None:
    # Paths come from run/truth JSON; "../secret.py" used to be read and quoted into the report context.
    repo = _repo(tmp_path)
    (tmp_path / "secret.py").write_text("import requests\nTOKEN = 'outside'\n")
    clf = Classifier(repo, SPEC["source_api"])
    for path in ("../secret.py", str(tmp_path / "secret.py")):
        assert clf.lines(path) is None
        assert clf.classify(path, 1, 1).reason.startswith("file not readable")
