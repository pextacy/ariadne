"""Tests for the ``test-durations`` feature (ariadne/features/test_durations.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import test_durations as td

from _support import run_cli_json_rc as _run

JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites name="pytest tests" time="7.5">
  <testsuite name="pytest" errors="1" failures="1" skipped="2" tests="7" time="7.4">
    <testcase classname="tests.test_api.TestClient" name="test_get" time="3.0"/>
    <testcase classname="tests.test_api.TestClient" name="test_post" time="2.0">
      <failure message="AssertionError: assert 1 == 2">long trace</failure>
    </testcase>
    <testcase classname="tests.test_api.TestClient.TestNested" name="test_deep" time="0.5"/>
    <testcase classname="tests.test_api" name="test_plain[a-1]" time="1.0"/>
    <testcase classname="tests.test_util" name="test_err" time="0.4">
      <error message="fixture 'db' not found" type="Error"/>
    </testcase>
    <testcase classname="tests.test_util" name="test_skipped" time="0.0">
      <skipped message="no network" type="pytest.skip"/>
    </testcase>
    <testcase classname="tests.test_util" name="test_xf" time="0.5">
      <skipped message="expected to fail" type="pytest.xfail"/>
    </testcase>
  </testsuite>
</testsuites>
"""

BASE_JUNIT = """<testsuite name="pytest" tests="5" time="4">
  <testcase classname="tests.test_api.TestClient" name="test_get" time="1.0"/>
  <testcase classname="tests.test_api.TestClient" name="test_post" time="2.05"/>
  <testcase classname="tests.test_api" name="test_plain[a-1]" time="1.5"/>
  <testcase classname="tests.test_util" name="test_err" time="0.4"/>
  <testcase classname="tests.test_old" name="test_gone" time="0.1"><failure message="x"/></testcase>
</testsuite>
"""

PYTEST_OUT = """\
============================= test session starts ==============================
collected 3 items

tests/test_api.py ..F                                                     [100%]

============================== slowest durations ===============================
1.50s call     tests/test_api.py::TestClient::test_get
0.20s setup    tests/test_api.py::TestClient::test_get
0.10s teardown tests/test_api.py::TestClient::test_get
0.70s call     tests/test_api.py::test_other
0.30s call     tests/test_web.py::test_fail

(2 durations < 0.005s hidden.  Use -vv to show these durations.)
=========================== short test summary info ============================
PASSED tests/test_api.py::TestClient::test_get
PASSED tests/test_api.py::test_other
FAILED tests/test_web.py::test_fail - assert False
========================= 1 failed, 2 passed in 2.81s ==========================
"""


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    out = {"junit": tmp_path / "junit.xml", "base": tmp_path / "base.xml", "text": tmp_path / "out.txt"}
    out["junit"].write_text(JUNIT)
    out["base"].write_text(BASE_JUNIT)
    out["text"].write_text(PYTEST_OUT)
    return out


def test_feature_registered():
    assert td.FEATURE["commands"] == ["test-durations"]


def test_junit_totals_and_outcomes(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["junit"])])
    t = rep["totals"]
    assert t["tests"] == 7 and t["time_s"] == pytest.approx(7.4)
    assert (t["passed"], t["failed"], t["error"], t["skipped"], t["xfailed"]) == (3, 1, 1, 1, 1)
    assert t["slow_tests"] == 3
    assert rep["inputs"][0]["kind"] == "junit" and rep["inputs"][0]["wall_time_s"] == 7.5


def test_junit_ids_files_and_classes(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["junit"])])
    assert rep["slowest_tests"][0] == {"id": "tests/test_api.py::TestClient::test_get", "time_s": 3.0,
                                       "outcome": "passed", "share_pct": pytest.approx(40.54, abs=0.01)}
    classes = {c["class"]: c for c in rep["slowest_classes"]}
    assert classes["tests/test_api.py::TestClient"]["tests"] == 2
    assert "tests/test_api.py::TestClient.TestNested" in classes
    files_ = {f["file"]: f for f in rep["slowest_files"]}
    assert files_["tests/test_api.py"]["time_s"] == 6.5 and files_["tests/test_api.py"]["failed"] == 1
    assert files_["tests/test_util.py"]["tests"] == 3


def test_failures_listed_with_messages(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["junit"])])
    fails = {f["id"]: f for f in rep["failures"]}
    assert fails["tests/test_api.py::TestClient::test_post"]["message"] == "AssertionError: assert 1 == 2"
    assert fails["tests/test_util.py::test_err"]["outcome"] == "error"
    assert "fixture 'db' not found" in fails["tests/test_util.py::test_err"]["message"]


def test_percentiles():
    values = sorted([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    assert td.percentile(values, 50) == 5.0
    assert td.percentile(values, 90) == 9.0
    assert td.percentile(values, 99) == 10.0
    assert td.percentile([], 50) == 0.0
    assert td.percentile([3.0], 95) == 3.0


def test_percentiles_in_report(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["junit"])])
    assert rep["percentiles"]["max"] == 3.0
    assert rep["percentiles"]["p50"] == 0.5


def test_pytest_durations_text(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["text"])])
    ids = {r["id"]: r for r in rep["slowest_tests"]}
    assert ids["tests/test_api.py::TestClient::test_get"]["time_s"] == pytest.approx(1.8)
    assert ids["tests/test_web.py::test_fail"]["outcome"] == "failed"
    assert rep["inputs"][0]["kind"] == "pytest-durations" and rep["inputs"][0]["wall_time_s"] == 2.81
    assert rep["totals"]["failed"] == 1


def test_split_node_id():
    assert td.split_node_id("a/b.py::C::D::test_x[1-2]") == ("a/b.py", "C.D", "test_x[1-2]")
    assert td.split_node_id("a.py::test_y") == ("a.py", None, "test_y")
    assert td.split_node_id("weird") == (None, None, "weird")


def test_merge_keeps_longest_and_worst(tmp_path, capsys):
    a = tmp_path / "a.xml"
    a.write_text('<testsuite><testcase classname="t.test_m" name="test_a" time="1.0"/></testsuite>')
    b = tmp_path / "b.txt"
    b.write_text("== slowest durations ==\n2.00s call     t/test_m.py::test_a\n"
                 "== short test summary info ==\nFAILED t/test_m.py::test_a - boom\n== 1 failed in 2s ==\n")
    rep = _run(capsys, ["test-durations", str(a), str(b)])
    assert rep["totals"]["tests"] == 1
    assert rep["slowest_tests"][0] == {"id": "t/test_m.py::test_a", "time_s": 2.0, "outcome": "failed",
                                       "share_pct": 100.0}


def test_junit_file_attribute_and_single_suite():
    xml = ('<testsuite><testcase classname="pkg.test_x.TestA" file="pkg/test_x.py" name="test_1" time="0.2"/>'
           '<testcase classname="" name="lonely" time="bad"/></testsuite>')
    tests, meta = td.parse_junit(xml, "x.xml")
    assert tests[0].id == "pkg/test_x.py::TestA::test_1"
    assert tests[1].id == "lonely" and tests[1].time == 0.0
    assert meta["suites"] == 1


def test_baseline_comparison(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["junit"]), "--baseline", str(files["base"])])
    c = rep["comparison"]
    assert [r["id"] for r in c["regressions"]] == ["tests/test_api.py::TestClient::test_get"]
    assert c["regressions"][0]["delta_s"] == 2.0 and c["regressions"][0]["ratio"] == 3.0
    assert [r["id"] for r in c["improvements"]] == ["tests/test_api.py::test_plain[a-1]"]
    assert "tests/test_old.py::test_gone" in c["removed_tests"]
    assert "tests/test_util.py::test_xf" in c["new_tests"]
    assert set(c["newly_failing"]) == {"tests/test_api.py::TestClient::test_post", "tests/test_util.py::test_err"}
    assert c["fixed"] == []
    assert c["baseline_time_s"] == pytest.approx(5.05)
    # 2.0 -> 2.05 is below --min-delta and the ratio: not a regression
    assert all(r["id"] != "tests/test_api.py::TestClient::test_post" for r in c["regressions"])


def test_fixed_tests(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["base"]), "--baseline", str(files["junit"])])
    assert "tests/test_util.py::test_err" in rep["comparison"]["fixed"]


def test_thresholds_from_cli(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["junit"]), "--baseline", str(files["base"]),
                        "--regress-ratio", "5", "--min-delta", "0"])
    assert rep["comparison"]["regressions"] == []


def test_fail_on_regression_exit_code(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["junit"]), "--baseline", str(files["base"]),
                        "--fail-on-regression"], rc=1)
    assert rep["check"]["passed"] is False
    rep = _run(capsys, ["test-durations", str(files["junit"]), "--fail-on-regression"])
    assert rep["check"]["passed"] is True


def test_top_and_slow_options(files, capsys):
    rep = _run(capsys, ["test-durations", str(files["junit"]), "--top", "2", "--slow", "0.45"])
    assert len(rep["slowest_tests"]) == 2 and rep["totals"]["slow_tests"] == 5


def test_text_format(files, capsys):
    assert main(["test-durations", str(files["junit"]), "--baseline", str(files["base"]), "--format", "text"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("7 tests, 7.400s total")
    assert "slowest tests:" in out and "slowest files:" in out
    assert "REGRESSION tests/test_api.py::TestClient::test_get" in out
    assert "NEWLY FAILING" in out


def test_md_format_and_out(files, tmp_path, capsys):
    out = tmp_path / "r" / "d.md"
    summary = _run(capsys, ["test-durations", str(files["junit"]), "--baseline", str(files["base"]),
                            "--format", "md", "--out", str(out)])
    assert summary["out"] == str(out.resolve()) and summary["totals"]["tests"] == 7
    md = out.read_text()
    assert md.startswith("# Test durations") and "## Slowest tests" in md and "## Compared with baseline" in md
    assert "## Failures" in md


def test_out_refuses_input_file(files):
    assert main(["test-durations", str(files["junit"]), "--out", str(files["junit"])]) == 2
    assert files["junit"].read_text() == JUNIT


def test_secret_in_failure_message_redacted(tmp_path, capsys):
    secret = "ghp_" + "b" * 36
    x = tmp_path / "s.xml"
    x.write_text(f'<testsuite><testcase classname="t" name="test_s" time="1">'
                 f'<failure message="token {secret} rejected"/></testcase></testsuite>')
    rep = _run(capsys, ["test-durations", str(x)])
    assert secret not in json.dumps(rep)


@pytest.mark.parametrize("content,err", [
    ("<testsuite><testcase", "not valid XML"),
    ("<html></html>", "expected <testsuites>"),
    ("just some text\n", "slowest durations"),
])
def test_bad_inputs(tmp_path, capsys, content, err):
    p = tmp_path / "bad.x"
    p.write_text(content)
    assert main(["test-durations", str(p)]) == 2
    assert err in capsys.readouterr().err


def test_missing_file_and_bad_options(files, tmp_path):
    assert main(["test-durations", str(tmp_path / "nope.xml")]) == 2
    assert main(["test-durations", str(files["junit"]), "--top", "0"]) == 2
    assert main(["test-durations", str(files["junit"]), "--min-delta", "-1"]) == 2


def test_empty_suite(tmp_path, capsys):
    p = tmp_path / "e.xml"
    p.write_text("<testsuites/>")
    rep = _run(capsys, ["test-durations", str(p)])
    assert rep["totals"]["tests"] == 0 and rep["percentiles"]["max"] == 0.0 and rep["slowest_tests"] == []


def test_entity_declarations_rejected(tmp_path, capsys):
    bomb = tmp_path / "bomb.xml"
    bomb.write_text('<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
                    '<testsuite><testcase name="&b;" time="1"/></testsuite>')
    assert main(["test-durations", str(bomb)]) == 2
    assert "entity declarations" in capsys.readouterr().err


def test_junit_with_utf8_bom(tmp_path, capsys):
    bom = tmp_path / "bom.xml"
    bom.write_bytes(b"\xef\xbb\xbf" + JUNIT.encode())
    assert _run(capsys, ["test-durations", str(bom)])["totals"]["tests"] == 7


def test_nan_thresholds_rejected(files):
    assert main(["test-durations", str(files["junit"]), "--regress-ratio", "nan"]) == 2
    assert main(["test-durations", str(files["junit"]), "--slow", "inf"]) == 2


def test_out_refuses_run_directory(files, tmp_path):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "events.jsonl").write_text("")
    assert main(["test-durations", str(files["junit"]), "--out", str(run / "d.json")]) == 2
    assert not (run / "d.json").exists()
