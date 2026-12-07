"""Tests for the ``diff-coverage`` feature (ariadne/features/diff_coverage.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import diff_coverage as dc

from _support import run_cli_json_rc as _run

PATCH = """\
diff --git a/pkg/api.py b/pkg/api.py
index 1111111..2222222 100644
--- a/pkg/api.py
+++ b/pkg/api.py
@@ -1,7 +1,10 @@
-import requests
+import httpx

 def f(url):
-    return requests.get(url)
+    r = httpx.get(url)
+    # a comment
+    return r

 def g():
+    raise RuntimeError("never")
     return 1
diff --git a/pkg/util.py b/pkg/util.py
--- a/pkg/util.py
+++ b/pkg/util.py
@@ -10,2 +10,3 @@
 x = 1
+y = 2
 z = 3
diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -1 +1 @@
-requests
+httpx
diff --git a/old.py b/old.py
deleted file mode 100644
--- a/old.py
+++ /dev/null
@@ -1 +0,0 @@
-gone = 1
diff --git a/img.png b/img.png
Binary files a/img.png and b/img.png differ
"""

# new-side lines of pkg/api.py: 1 import, 4 r=, 5 comment, 6 return r, 9 raise
COV_JSON = {
    "meta": {"version": "7.4.0"},
    "files": {
        "pkg/api.py": {"executed_lines": [1, 3, 4, 6, 8], "missing_lines": [9, 10], "excluded_lines": [],
                       "missing_branches": [[4, 6]]},
        "/abs/repo/pkg/util.py": {"executed_lines": [10, 12], "missing_lines": [11], "excluded_lines": []},
    },
    "totals": {"percent_covered": 70.0},
}

COBERTURA = """<?xml version="1.0" ?>
<coverage version="7.4" line-rate="0.8">
  <sources><source>/abs/repo</source></sources>
  <packages><package name="pkg"><classes>
    <class name="api.py" filename="pkg/api.py">
      <lines>
        <line number="1" hits="1"/>
        <line number="4" hits="1" branch="true" condition-coverage="50% (1/2)"/>
        <line number="6" hits="1"/>
        <line number="9" hits="1"/>
      </lines>
    </class>
    <class name="util.py" filename="pkg/util.py">
      <lines><line number="11" hits="0"/><line number="10" hits="2"/></lines>
    </class>
  </classes></package></packages>
</coverage>
"""


@pytest.fixture
def env(tmp_path: Path) -> dict:
    patch = tmp_path / "change.diff"
    patch.write_text(PATCH)
    cov = tmp_path / "coverage.json"
    cov.write_text(json.dumps(COV_JSON))
    xml = tmp_path / "coverage.xml"
    xml.write_text(COBERTURA)
    run = tmp_path / "run"
    run.mkdir()
    (run / "diff.patch").write_text(PATCH)
    (run / "summary.json").write_text(json.dumps({"repo": "/abs/repo"}))
    return {"patch": patch, "cov": cov, "xml": xml, "run": run, "tmp": tmp_path}


def test_feature_registered():
    assert dc.FEATURE["commands"] == ["diff-coverage"]


def test_ranges():
    assert dc.ranges([1, 2, 3, 7, 9, 10]) == "1-3, 7, 9-10"
    assert dc.ranges([]) == ""
    assert dc.ranges([5, 5, 4]) == "4-5"


def test_json_report_per_file(env, capsys):
    rep = _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                        "--repo", "/abs/repo"])
    files = {f["path"]: f for f in rep["files"]}
    api = files["pkg/api.py"]
    assert (api["added_lines"], api["covered"], api["uncovered"], api["not_measurable"]) == (5, 3, 1, 1)
    assert api["uncovered_lines"] == "9" and api["percent"] == 75.0
    assert api["partial_branches"] == "4"
    assert api["uncovered_snippets"] == [{"line": 9, "text": 'raise RuntimeError("never")'}]
    util = files["pkg/util.py"]
    assert (util["covered"], util["uncovered"], util["percent"]) == (0, 1, 0.0)


def test_totals_and_not_in_report(env, capsys):
    rep = _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                        "--repo", "/abs/repo"])
    t = rep["totals"]
    assert (t["covered"], t["uncovered"], t["measurable_lines"]) == (3, 2, 5)
    assert t["percent"] == 60.0
    assert rep["not_in_report"] == [{"path": "pyproject.toml", "added_lines": 1}]
    ignored = {i["path"]: i["reason"] for i in rep["ignored"]}
    assert ignored == {"old.py": "deleted", "img.png": "binary file"}
    # lowest coverage first
    assert [f["path"] for f in rep["files"]] == ["pkg/util.py", "pkg/api.py"]


def test_absolute_key_matched_by_suffix_without_repo(env, capsys):
    rep = _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"])])
    assert {f["path"] for f in rep["files"]} == {"pkg/api.py", "pkg/util.py"}


def test_run_mode_uses_recorded_repo(env, capsys):
    rep = _run(capsys, ["diff-coverage", "--run", str(env["run"]), "--coverage", str(env["cov"])])
    assert rep["repo"] == "/abs/repo" and rep["totals"]["percent"] == 60.0


def test_cobertura_only(env, capsys):
    rep = _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--cobertura", str(env["xml"]),
                        "--repo", "/abs/repo"])
    files = {f["path"]: f for f in rep["files"]}
    assert files["pkg/api.py"]["covered"] == 4 and files["pkg/api.py"]["uncovered"] == 0
    assert files["pkg/api.py"]["partial_branches"] == "4"
    assert files["pkg/util.py"]["uncovered_lines"] == "11"


def test_json_and_cobertura_union(env, capsys):
    rep = _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                        "--cobertura", str(env["xml"]), "--repo", "/abs/repo"])
    api = next(f for f in rep["files"] if f["path"] == "pkg/api.py")
    # line 9 is missing in the JSON report but executed per Cobertura: covered
    assert api["uncovered"] == 0 and api["covered"] == 4
    assert len(rep["reports"]) == 2


def test_parse_cobertura_shape():
    rep = dc.parse_cobertura(COBERTURA)
    assert rep["meta"]["sources"] == ["/abs/repo"]
    assert rep["files"]["pkg/api.py"]["executed_lines"] == [1, 4, 6, 9]
    assert rep["files"]["pkg/util.py"]["missing_lines"] == [11]
    rebased = dc._rebase(rep)
    assert "/abs/repo/pkg/api.py" in rebased["files"]


def test_fail_under(env, capsys):
    base = ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]), "--repo", "/abs/repo"]
    rep = _run(capsys, base + ["--fail-under", "80"], rc=1)
    assert rep["check"] == {"fail_under": 80.0, "passed": False}
    rep = _run(capsys, base + ["--fail-under", "60"])
    assert rep["check"]["passed"] is True


def test_fail_under_from_config(env, capsys):
    _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                  "--repo", "/abs/repo", "--set", "features.diff-coverage.fail_under=90"], rc=1)


def test_no_measurable_lines_passes(env, tmp_path, capsys):
    p = tmp_path / "toml.diff"
    p.write_text("--- a/pyproject.toml\n+++ b/pyproject.toml\n@@ -1 +1 @@\n-a\n+b\n")
    rep = _run(capsys, ["diff-coverage", "--patch", str(p), "--coverage", str(env["cov"]), "--fail-under", "100"])
    assert rep["totals"]["percent"] is None and rep["check"]["passed"] is True


def test_include_exclude(env, capsys):
    rep = _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                        "--repo", "/abs/repo", "--exclude", "pkg/util.py"])
    assert [f["path"] for f in rep["files"]] == ["pkg/api.py"]
    rep = _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                        "--repo", "/abs/repo", "--include", "pkg/u*"])
    assert [f["path"] for f in rep["files"]] == ["pkg/util.py"]
    assert rep["not_in_report"] == []


def test_snippets_limit(env, capsys):
    rep = _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                        "--repo", "/abs/repo", "--snippets", "0"])
    assert all(f["uncovered_snippets"] == [] for f in rep["files"])


def test_text_format(env, capsys):
    assert main(["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                 "--repo", "/abs/repo", "--format", "text", "--fail-under", "50"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("diff coverage: 60.0% (3/5 measurable added lines")
    assert "pkg/api.py  missing: 9" in out and "not in report: pyproject.toml" in out
    assert "fail-under 50%: PASS" in out


def test_md_format_to_out(env, capsys):
    out = env["tmp"] / "o" / "dc.md"
    summary = _run(capsys, ["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                            "--repo", "/abs/repo", "--format", "md", "--out", str(out)])
    assert summary["totals"]["percent"] == 60.0
    md = out.read_text()
    assert md.startswith("# Diff coverage") and "| `pkg/api.py` | 3 | 1 | 75.0% | 9 |" in md
    assert "## Uncovered added lines" in md


def test_out_inside_run_refused(env):
    assert main(["diff-coverage", "--run", str(env["run"]), "--coverage", str(env["cov"]),
                 "--out", str(env["run"] / "dc.json")]) == 2
    assert not (env["run"] / "dc.json").exists()


def test_secret_redacted_in_snippets(env, tmp_path, capsys):
    secret = "ghp_" + "c" * 36
    p = tmp_path / "s.diff"
    p.write_text(f"--- a/pkg/util.py\n+++ b/pkg/util.py\n@@ -10,1 +10,2 @@\n x = 1\n+TOKEN = '{secret}'\n")
    rep = _run(capsys, ["diff-coverage", "--patch", str(p), "--coverage", str(env["cov"]), "--repo", "/abs/repo"])
    assert secret not in json.dumps(rep)
    assert rep["files"][0]["uncovered"] == 1


@pytest.mark.parametrize("extra,err", [
    ([], "--coverage"),
    (["--coverage", "nope.json"], "not found"),
    (["--cobertura", "nope.xml"], "not found"),
    (["--coverage", "COV", "--fail-under", "150"], "between 0 and 100"),
])
def test_bad_inputs(env, capsys, extra, err):
    extra = [str(env["cov"]) if x == "COV" else x for x in extra]
    assert main(["diff-coverage", "--patch", str(env["patch"]), *extra]) == 2
    assert err in capsys.readouterr().err


def test_needs_exactly_one_diff_source(env):
    assert main(["diff-coverage", "--coverage", str(env["cov"])]) == 2
    assert main(["diff-coverage", "--run", str(env["run"]), "--patch", str(env["patch"]),
                 "--coverage", str(env["cov"])]) == 2
    empty = env["tmp"] / "empty_run"
    empty.mkdir()
    assert main(["diff-coverage", "--run", str(empty), "--coverage", str(env["cov"])]) == 2


def test_invalid_cobertura(env, tmp_path, capsys):
    bad = tmp_path / "bad.xml"
    bad.write_text("<report/>")
    assert main(["diff-coverage", "--patch", str(env["patch"]), "--cobertura", str(bad)]) == 2
    assert "Cobertura" in capsys.readouterr().err


def test_cobertura_infinite_hits_skipped_and_entities_refused():
    rep = dc.parse_cobertura('<coverage><classes><class filename="a.py"><lines>'
                             '<line number="1" hits="inf"/><line number="2" hits="1"/></lines></class></classes></coverage>')
    assert rep["files"]["a.py"]["executed_lines"] == [2]
    bomb = '<?xml version="1.0"?><!DOCTYPE coverage [<!ENTITY a "aaaa">]><coverage>&a;</coverage>'
    with pytest.raises(ValueError, match="entity"):
        dc.parse_cobertura(bomb)


def test_negative_snippets_refused(env):
    assert main(["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                 "--snippets", "-1"]) == 2


def test_out_may_not_overwrite_an_input(env):
    before = env["patch"].read_text()
    assert main(["diff-coverage", "--patch", str(env["patch"]), "--coverage", str(env["cov"]),
                 "--out", str(env["patch"])]) == 2
    assert env["patch"].read_text() == before


def test_md_snippet_fence_not_broken_by_backticks(env, tmp_path, capsys):
    p = tmp_path / "s.diff"
    p.write_text("--- a/pkg/util.py\n+++ b/pkg/util.py\n@@ -10,1 +10,2 @@\n x = 1\n+s = '```'\n")
    assert main(["diff-coverage", "--patch", str(p), "--coverage", str(env["cov"]), "--repo", "/abs/repo",
                 "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert "\n````\n" in md and "```'" in md
