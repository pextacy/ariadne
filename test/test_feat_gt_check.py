"""Tests for the ``gt-check`` feature. Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import MigrationSpec
from ariadne.features import gt_check as gc

SPEC = {"id": "req-mini", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.post"], "target_api": ["httpx.get", "httpx.post"]}
MOD = """import requests


def a(u):
    return requests.get(
        u,
    )


def b(u):
    return u + 1
"""
# AST truth: pkg/mod.py 1 (import) and 5 (call spanning 5-7)


@pytest.fixture
def env(tmp_path: Path) -> dict:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text(MOD)
    (repo / "requirements.txt").write_text("requests>=2\nhttpx\n")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    return {"repo": repo, "spec": spec, "tmp": tmp_path}


def _write(env: dict, doc, name: str = "gt.json") -> Path:
    p = env["tmp"] / name
    p.write_text(json.dumps(doc))
    return p


def _check(env: dict, doc) -> dict:
    return gc.check(doc, env["repo"], MigrationSpec.from_dict(SPEC))


def _codes(rep: dict) -> list[str]:
    return [i["code"] for i in rep["issues"]]


def test_detect_kinds() -> None:
    assert gc.detect([]) == "list"
    assert gc.detect({"truth": []}) == "truth"
    assert gc.detect({"usages": []}) == "truth"
    assert gc.detect({"format": "ariadne-labels", "labels": []}) == "labels"
    for bad in ({}, "x", 3):
        with pytest.raises(ValueError):
            gc.detect(bad)


@pytest.mark.parametrize("item", [["a.py"], ["a.py", 0], ["a.py", "3"], ["/abs.py", 1], ["../x.py", 2],
                                  ["", 1], ["a.py", True], {"path": "a.py"}, "a.py:3", ["C:/x.py", 1]])
def test_schema_errors(item) -> None:
    rep = gc.parse([item])
    assert [i["code"] for i in rep["issues"]] == ["schema"] and rep["entries"] == []


def test_dot_slash_and_backslash_normalized() -> None:
    rep = gc.parse([["./pkg\\mod.py", 1]])
    assert rep["entries"][0]["path"] == "pkg/mod.py" and rep["issues"] == []


def test_duplicates_and_unsorted() -> None:
    rep = gc.parse([["b.py", 2], ["a.py", 1], ["b.py", 2]])
    codes = sorted(i["code"] for i in rep["issues"])
    assert codes == ["duplicate", "unsorted"]
    unsorted = next(i for i in rep["issues"] if i["code"] == "unsorted")
    assert unsorted["severity"] == "warning" and unsorted["index"] == 1


def test_labels_schema_and_duplicate_ids() -> None:
    doc = {"format": "ariadne-labels", "labels": [
        {"id": "L1", "path": "a.py", "line": 1, "status": "true"},
        {"id": "L1", "path": "a.py", "line": 2, "status": "false"},
        {"id": "L3", "path": "a.py", "line": 3, "status": "maybe"}]}
    rep = gc.parse(doc)
    assert sorted(i["code"] for i in rep["issues"]) == ["duplicate", "schema"]
    assert len(rep["entries"]) == 2


def test_truth_usages_inconsistent_and_spans() -> None:
    doc = {"truth": [["a.py", 1], ["a.py", 5]], "usages": [["a.py", 1]],
           "statement_spans": [["a.py", 5, 6, 7], ["a.py", 1, 1, 1], ["b.py", 9, 9, 9], ["bad"]]}
    rep = gc.parse(doc)
    codes = [i["code"] for i in rep["issues"]]
    assert codes.count("inconsistent") == 1 and codes.count("bad_span") == 3


def test_groundtruth_to_dict_includes_import_lines_without_unsorted(env: dict) -> None:
    from ariadne.eval.groundtruth import ast_ground_truth_detail

    doc = ast_ground_truth_detail(env["repo"], MigrationSpec.from_dict(SPEC)).to_dict()
    rep = _check(env, doc)
    assert rep["n_errors"] == 0 and rep["n_warnings"] == 0
    assert rep["n_valid"] == 2 and rep["coverage"]["n_unlisted"] == 0


def test_clean_truth_passes(env: dict) -> None:
    rep = _check(env, {"truth": [["pkg/mod.py", 1], ["pkg/mod.py", 5]]})
    assert rep["n_errors"] == 0 and rep["symbol_ok"] == 2 and rep["checked_lines"] == 2


def test_line_inside_multiline_statement_ok(env: dict) -> None:
    rep = _check(env, {"truth": [["pkg/mod.py", 6]]})
    assert rep["n_errors"] == 0


def test_missing_file_and_out_of_range(env: dict) -> None:
    rep = _check(env, [["nope.py", 1], ["pkg/mod.py", 999]])
    assert sorted(_codes(rep)) == ["line_out_of_range", "missing_file"]


def test_no_symbol_python_and_text(env: dict) -> None:
    rep = _check(env, [["pkg/mod.py", 11], ["requirements.txt", 1], ["requirements.txt", 2]])
    bad = [i for i in rep["issues"] if i["code"] == "no_symbol"]
    assert [(i["path"], i["line"]) for i in bad] == [("pkg/mod.py", 11), ("requirements.txt", 2)]
    assert "ast check" in bad[0]["message"] and "text check" in bad[1]["message"]
    assert bad[0]["snippet"] == "return u + 1"


def test_unparsable_python_falls_back_to_text(env: dict) -> None:
    (env["repo"] / "broken.py").write_text("import requests\ndef (:\n")
    rep = _check(env, [["broken.py", 1], ["broken.py", 2]])
    assert [(i["line"], i["message"]) for i in rep["issues"]] == [(2, "line no longer uses a source_api symbol (text check)")]


def test_false_label_that_is_usage_warns(env: dict) -> None:
    doc = {"format": "ariadne-labels", "labels": [
        {"id": "L1", "path": "pkg/mod.py", "line": 5, "status": "false"},
        {"id": "L2", "path": "pkg/mod.py", "line": 11, "status": "false"}]}
    rep = _check(env, doc)
    assert _codes(rep) == ["false_label_is_usage"] and rep["n_errors"] == 0 and rep["coverage"] is None


def test_coverage_lists_unlisted(env: dict) -> None:
    rep = _check(env, {"truth": [["pkg/mod.py", 5]]})
    assert rep["coverage"] == {"ast_truth": 2, "n_unlisted": 1, "unlisted": [{"path": "pkg/mod.py", "line": 1}]}


def test_no_repo_or_spec_skips(env: dict) -> None:
    rep = gc.check([["pkg/mod.py", 1]], None, None)
    assert rep["checked_lines"] == 0 and len(rep["notes"]) == 2
    rep = gc.check([["pkg/mod.py", 11]], env["repo"], None)
    assert rep["checked_lines"] == 1 and rep["n_errors"] == 0


def test_secret_in_snippet_is_redacted(env: dict) -> None:
    key = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"
    (env["repo"] / "cfg.py").write_text(f'TOKEN = "{key}"\n')
    rep = _check(env, [["cfg.py", 1]])
    assert key not in json.dumps(rep)


def test_normalize_list_and_truth() -> None:
    out, stats = gc.normalize([["b.py", 2], ["a.py", 1], ["b.py", 2], ["x"]])
    assert out == [["a.py", 1], ["b.py", 2]] and stats == {"dropped_invalid": 1, "dropped_duplicates": 1}
    doc = {"truth": [["b.py", 2], ["a.py", 1]], "statement_spans": [["b.py", 2, 2, 3], ["a.py", 1, 1, 1],
                                                                    ["a.py", 1, 1, 1]], "meta": "kept"}
    out, _ = gc.normalize(doc)
    assert out["truth"] == [["a.py", 1], ["b.py", 2]] and out["meta"] == "kept"
    assert out["statement_spans"] == [["a.py", 1, 1, 1], ["b.py", 2, 2, 3]]
    assert doc["truth"][0] == ["b.py", 2]  # input untouched


def test_normalize_labels() -> None:
    doc = {"format": "ariadne-labels", "labels": [
        {"id": "L2", "path": "b.py", "line": 1, "status": "true"},
        {"id": "L1", "path": "a.py", "line": 3, "status": "false"},
        {"id": "L3", "path": "a.py", "line": 3, "status": "true"},
        {"id": "L4", "path": "a.py", "line": 4, "status": "bogus"}]}
    out, stats = gc.normalize(doc)
    assert [lab["id"] for lab in out["labels"]] == ["L1", "L2"]
    assert stats == {"dropped_invalid": 1, "dropped_duplicates": 1}


def test_cli_ok_json(env: dict, capsys) -> None:
    gt = _write(env, {"truth": [["pkg/mod.py", 1], ["pkg/mod.py", 5]]})
    assert main(["gt-check", "--truth", str(gt), "--repo", str(env["repo"]), "--spec", str(env["spec"])]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["spec"] == "req-mini" and out["n_errors"] == 0


def test_cli_errors_exit_1_and_text(env: dict, capsys) -> None:
    gt = _write(env, [["pkg/mod.py", 11]])
    assert main(["gt-check", "--truth", str(gt), "--repo", str(env["repo"]), "--spec", str(env["spec"]),
                 "--format", "text"]) == 1
    text = capsys.readouterr().out
    assert "FAILED" in text and "[error] no_symbol pkg/mod.py:11" in text


def test_cli_strict_warnings(env: dict) -> None:
    gt = _write(env, [["pkg/mod.py", 5], ["pkg/mod.py", 1]])
    args = ["gt-check", "--truth", str(gt), "--repo", str(env["repo"]), "--spec", str(env["spec"])]
    assert main(args) == 0
    assert main([*args, "--strict"]) == 1


def test_cli_fix_sort(env: dict, capsys) -> None:
    gt = _write(env, [["pkg/mod.py", 5], ["pkg/mod.py", 1], ["pkg/mod.py", 5]])
    original = gt.read_text()
    out = env["tmp"] / "fixed.json"
    args = ["gt-check", "--truth", str(gt), "--repo", str(env["repo"]), "--fix-sort", "--out", str(out)]
    assert main(args) == 1  # the duplicate is still an error in the input
    assert json.loads(out.read_text()) == [["pkg/mod.py", 1], ["pkg/mod.py", 5]]
    assert gt.read_text() == original
    rep = json.loads(capsys.readouterr().out)
    assert rep["written"]["dropped_duplicates"] == 1
    assert main(args) == 2  # exists without --force
    assert main([*args, "--force"]) == 1
    assert main(["gt-check", "--truth", str(out), "--repo", str(env["repo"])]) == 0


def test_cli_fix_sort_argument_errors(env: dict) -> None:
    gt = _write(env, [["pkg/mod.py", 1]])
    assert main(["gt-check", "--truth", str(gt), "--fix-sort"]) == 2
    assert main(["gt-check", "--truth", str(gt), "--fix-sort", "--out", str(gt), "--force"]) == 2
    assert main(["gt-check", "--truth", str(gt), "--out", str(env["tmp"] / "x.json")]) == 2


def test_cli_labels_file_uses_its_repo(env: dict, capsys) -> None:
    doc = {"format": "ariadne-labels", "repo": str(env["repo"]), "spec": SPEC,
           "labels": [{"id": "L0001", "path": "pkg/mod.py", "line": 5, "status": "true"}]}
    gt = _write(env, doc, "labels.json")
    assert main(["gt-check", "--truth", str(gt), "--format", "md"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("# Ground-truth check: labels.json") and "OK" in text


def test_cli_fixture_dir_repo_default(env: dict, capsys) -> None:
    gt = env["repo"] / "ground_truth.json"
    gt.write_text(json.dumps({"truth": [["pkg/mod.py", 1]]}))
    assert main(["gt-check", "--truth", str(gt), "--spec", str(env["spec"])]) == 0
    assert json.loads(capsys.readouterr().out)["repo"] == str(env["repo"].resolve())


def test_cli_bad_input(env: dict) -> None:
    assert main(["gt-check", "--truth", str(env["tmp"] / "missing.json")]) == 2
    bad = env["tmp"] / "bad.json"
    bad.write_text("{not json")
    assert main(["gt-check", "--truth", str(bad)]) == 2
    assert main(["gt-check", "--truth", str(_write(env, {"x": 1}))]) == 2
    assert main(["gt-check", "--truth", str(_write(env, [])), "--repo", str(env["tmp"] / "nope")]) == 2


def test_labels_non_object_entry_is_schema_error_not_crash() -> None:
    doc = {"format": "ariadne-labels", "labels": [["a.py", 1], {"id": "L1", "path": "a.py", "line": 2,
                                                                 "status": "true"}]}
    rep = gc.parse(doc)
    assert [i["code"] for i in rep["issues"]] == ["schema"] and len(rep["entries"]) == 1
    fixed, stats = gc.normalize(doc)
    assert stats["dropped_invalid"] == 1 and len(fixed["labels"]) == 1


def test_labels_without_ids_are_not_duplicates() -> None:
    doc = {"format": "ariadne-labels", "labels": [{"path": "a.py", "line": 1, "status": "true"},
                                                  {"path": "a.py", "line": 2, "status": "true"}]}
    assert gc.parse(doc)["issues"] == []


def test_line_numbers_match_ast_with_form_feed(env: dict) -> None:
    (env["repo"] / "pkg" / "ff.py").write_text("x = 1  # \f page\nimport requests\n")
    rep = _check(env, [["pkg/ff.py", 2]])
    assert rep["n_errors"] == 0 and rep["symbol_ok"] == 1


def test_cli_fix_sort_refuses_run_dir(env: dict) -> None:
    gt = _write(env, [["pkg/mod.py", 1]])
    run = env["tmp"] / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "events.jsonl").write_text("")
    assert main(["gt-check", "--truth", str(gt), "--fix-sort", "--out", str(run / "gt.json")]) == 2
    assert not (run / "gt.json").exists()
