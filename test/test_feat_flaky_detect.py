"""Tests for ``ariadne flaky`` (ariadne/features/flaky_detect.py)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _flaky_detect_parse as fp
from ariadne.features import flaky_detect as fd

PYTEST_CMD = json.dumps([sys.executable, "-m", "pytest", "-x", "-q"])

FLIP_TEST = '''
from pathlib import Path
STATE = Path(__file__).with_name(".flip_state")

def test_steady():
    assert True

def test_flip():
    n = int(STATE.read_text()) if STATE.exists() else 0
    STATE.write_text(str(n + 1))
    assert n % 2 == 0
'''

STEADY_TEST = '''
import pytest

def test_one():
    assert 1 + 1 == 2

@pytest.mark.parametrize("v", ["a b", "c"])
def test_param(v):
    assert v

def test_always_red():
    assert False, "boom - always"
'''

SAMPLE_OUTPUT = """\
.Fs.E                                                                    [100%]
==================================== PASSES ====================================
PASSED this_is_captured_output_not_a_result
============================== slowest durations ===============================
0.30s call     tests/test_a.py::test_ok
0.10s setup    tests/test_a.py::test_ok
0.05s teardown tests/test_a.py::test_ok
0.02s call     tests/test_a.py::test_p[a b]
=========================== short test summary info ============================
PASSED tests/test_a.py::test_ok
PASSED tests/test_a.py::test_p[a b]
PASSED tests/test_a.py::test_td
SKIPPED [1] tests/test_a.py:4: no reason
XFAIL tests/test_a.py::test_xf
ERROR tests/test_a.py::test_td - RuntimeError at teardown
FAILED tests/test_a.py::test_bad - AssertionError: boom - x
1 failed, 3 passed, 1 skipped, 1 xfailed, 1 error in 0.02s
"""


def _repo(tmp_path: Path, name: str, body: str) -> Path:
    repo = tmp_path / name
    repo.mkdir()
    (repo / f"test_{name}.py").write_text(body)
    return repo


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict]:
    code = main(["flaky", *args])
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else {}


def _run(outcomes: dict[str, str], *, passed: bool = True, error: str = "", rc: int = 0,
         durations: dict[str, float] | None = None, duration_s: float = 1.0) -> dict:
    return {"returncode": rc, "passed": passed, "tests_ran": True, "duration_s": duration_s,
            "summary": "", "collected": len(outcomes), "n_passed": sum(o == "passed" for o in outcomes.values()),
            "n_failed": sum(o == "failed" for o in outcomes.values()), "n_errors": 0, "n_skipped": 0,
            "error": error, "outcomes": outcomes, "durations": durations or {}}


def test_parse_test_outcomes_reads_short_summary_only():
    outcomes = fp.parse_test_outcomes(SAMPLE_OUTPUT)
    assert outcomes == {
        "tests/test_a.py::test_ok": "passed",
        "tests/test_a.py::test_p[a b]": "passed",
        "tests/test_a.py::test_td": "error",  # teardown error outranks the PASSED line
        "tests/test_a.py::test_xf": "xfailed",
        "tests/test_a.py::test_bad": "failed",
    }
    assert fp.parse_test_outcomes("3 passed in 0.1s\n") == {}


def test_parse_durations_sums_phases():
    durs = fp.parse_durations(SAMPLE_OUTPUT)
    assert durs["tests/test_a.py::test_ok"] == pytest.approx(0.45)
    assert durs["tests/test_a.py::test_p[a b]"] == pytest.approx(0.02)
    assert fp.parse_durations("no durations here") == {}


def test_build_argv_for_pytest_strips_exitfirst_and_adds_reporting():
    cfg = {"act": {"test_command": [sys.executable, "-m", "pytest", "-x", "--maxfail", "2", "-q", "-rfE"]}}
    argv = fd.build_argv(cfg, ["tests/test_a.py"])
    assert "-x" not in argv and "--maxfail" not in argv and "2" not in argv
    assert argv.index("-rA") > argv.index("-rfE")
    assert argv[-1] == "tests/test_a.py"
    for flag in ("--durations=0", "--durations-min=0", "--continue-on-collection-errors", "no:cacheprovider"):
        assert flag in argv
    assert "--durations=0" not in fd.build_argv(cfg, durations=False)


def test_build_argv_non_pytest_and_bad_select():
    cfg = {"act": {"test_command": ["make", "test"]}}
    assert fd.build_argv(cfg) == ["make", "test"]
    with pytest.raises(ValueError, match="not options"):
        fd.build_argv(cfg, ["--junitxml=x.xml"])


def test_analyse_missing_outcome_and_consistent_failures():
    runs = [_run({"t::a": "passed", "t::b": "failed"}, passed=False, rc=1),
            _run({"t::b": "failed"}, passed=False, rc=1)]
    rep = fp.analyse(runs, cv_threshold=0.5, min_duration_s=0.05)
    assert rep["verdict"] == "flaky"
    assert rep["flaky_tests"][0]["test"] == "t::a"
    assert rep["flaky_tests"][0]["outcomes"] == ["passed", fp.MISSING]
    assert rep["consistently_failing"] == ["t::b"]


def test_analyse_stable_red_suite_and_duration_outliers():
    runs = [_run({"t::slow": "passed", "t::fast": "passed"}, durations={"t::slow": d, "t::fast": 0.001})
            for d in (0.1, 1.0, 0.1)]
    rep = fp.analyse(runs, cv_threshold=0.5, min_duration_s=0.05)
    assert rep["verdict"] == "stable" and rep["n_flaky"] == 0
    assert [o["test"] for o in rep["duration_outliers"]] == ["t::slow"]  # t::fast is below min_duration_s
    assert rep["suite"]["duration_s"]["cv"] == 0.0


def test_analyse_inconclusive_when_runs_error():
    runs = [_run({}, passed=False, error="timeout after 1s", rc=-1), _run({"t::a": "passed"})]
    rep = fp.analyse(runs, cv_threshold=0.5, min_duration_s=0.05)
    assert rep["verdict"] == "inconclusive"
    assert "timeout after 1s" in rep["reasons"]


def test_cli_detects_flaky_test(tmp_path, capsys):
    repo = _repo(tmp_path, "flip", FLIP_TEST)
    out = tmp_path / "out" / "flaky.json"
    code, rep = _cli(capsys, "--repo", str(repo), "--set", f"act.test_command={PYTEST_CMD}",
                     "--out", str(out))
    assert code == 1
    assert rep["verdict"] == "flaky"
    assert [t["test"] for t in rep["flaky_tests"]] == ["test_flip.py::test_flip"]
    assert rep["flaky_tests"][0]["outcomes"] == ["passed", "failed", "passed"]
    assert rep["suite"]["pass_fail_varies"] is True
    assert [r["passed"] for r in rep["runs"]] == [True, False, True]
    assert "output_tail" in rep["runs"][1] and "output_tail" not in rep["runs"][0]
    assert json.loads(out.read_text())["verdict"] == "flaky"
    assert rep["out"] == str(out.resolve())


def test_cli_stable_suite_with_consistent_failure(tmp_path, capsys):
    repo = _repo(tmp_path, "steady", STEADY_TEST)
    code, rep = _cli(capsys, "--repo", str(repo), "--set", f"act.test_command={PYTEST_CMD}", "--runs", "2")
    assert code == 0
    assert rep["verdict"] == "stable" and rep["n_runs"] == 2
    assert rep["n_tests"] == 4  # -x was dropped, so every test ran after the failure
    assert rep["consistently_failing"] == ["test_steady.py::test_always_red"]
    assert all(r["summary"].startswith("1 failed, 3 passed") for r in rep["runs"])


def test_cli_select_limits_tests(tmp_path, capsys):
    repo = _repo(tmp_path, "steady", STEADY_TEST)
    code, rep = _cli(capsys, "--repo", str(repo), "--set", f"act.test_command={PYTEST_CMD}", "--runs", "2",
                     "--select", "test_steady.py::test_one")
    assert code == 0 and rep["n_tests"] == 1 and rep["consistently_failing"] == []
    assert rep["argv"][-1] == "test_steady.py::test_one"


def test_cli_guard_block_is_inconclusive(tmp_path, capsys):
    repo = _repo(tmp_path, "steady", STEADY_TEST)
    code, rep = _cli(capsys, "--repo", str(repo), "--set", 'act.test_command=["ls", "-la"]', "--runs", "2")
    assert code == 1
    assert rep["verdict"] == "inconclusive"
    assert all(r["error"].startswith("guard-blocked") for r in rep["runs"])


def test_cli_timeout_is_inconclusive(tmp_path, capsys):
    repo = _repo(tmp_path, "slow", "import time\n\ndef test_slow():\n    time.sleep(5)\n")
    code, rep = _cli(capsys, "--repo", str(repo), "--set", f"act.test_command={PYTEST_CMD}", "--runs", "2",
                     "--timeout", "0.5")
    assert code == 1 and rep["verdict"] == "inconclusive"
    assert rep["runs"][0]["error"] == "timeout after 0.5s"


@pytest.mark.parametrize("args", [["--runs", "1"], ["--runs", "999"], ["--timeout", "0"]])
def test_cli_bad_input_exit_2(tmp_path, capsys, args):
    repo = _repo(tmp_path, "steady", STEADY_TEST)
    assert main(["flaky", "--repo", str(repo), *args]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_missing_repo_exit_2(tmp_path):
    assert main(["flaky", "--repo", str(tmp_path / "nope")]) == 2


class _OldPytestGuard:
    """Fake guard: rejects --durations-min like pytest < 6.2, then passes."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def run(self, argv: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess:
        self.calls.append(list(argv))
        if "--durations-min=0" in argv:
            return subprocess.CompletedProcess(argv, 4, "", "error: unrecognized arguments: --durations-min=0")
        out = "=== short test summary info ===\nPASSED t.py::test_a\n1 passed in 0.01s\n"
        return subprocess.CompletedProcess(argv, 0, out, "")


def test_durations_min_fallback(tmp_path):
    guard = _OldPytestGuard()
    cfg = {"act": {"test_command": [sys.executable, "-m", "pytest", "-q"]}}
    rep = fd.flaky_baseline(tmp_path, cfg, guard, runs=2)
    assert rep["verdict"] == "stable" and rep["n_tests"] == 1
    assert len(guard.calls) == 3  # one rejected attempt, then two runs without the duration flags
    assert "--durations=0" not in rep["argv"]


def test_feature_is_listed(capsys):
    assert main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert "flaky_detect" not in cat["errors"]
    assert any(f["module"] == "flaky_detect" and f["commands"] == ["flaky"] for f in cat["features"])
