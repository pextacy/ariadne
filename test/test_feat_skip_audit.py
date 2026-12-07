"""Tests for the ``skip-audit`` feature (ariadne/features/skip_audit.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _test_inventory_common as tc
from ariadne.features import skip_audit as sa

TESTS = '''
import sys
import unittest
from unittest import skip
import pytest
from pytest import mark

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="posix only")

@pytest.mark.skip
def test_no_reason():
    pass

@pytest.mark.skip("positional reason")
def test_positional():
    pass

@mark.skip(reason="")
def test_empty_reason():
    pass

@pytest.mark.skipif(sys.version_info < (3, 8), reason="needs 3.8")
def test_dead_skip():
    pass

@pytest.mark.skipif("sys.version_info >= (3, 0)", reason="py2 only")
def test_always_skipped():
    pass

@pytest.mark.skipif(sys.version_info >= (3, 12), reason="changed in 3.12")
def test_depends():
    pass

@pytest.mark.xfail(reason="bug 1")
def test_xfail_loose():
    pass

@pytest.mark.xfail(sys.version_info[0] == 2, reason="py2", strict=True, raises=ValueError, run=False)
def test_xfail_strict():
    pass

@pytest.mark.parametrize("x", [1, pytest.param(2, marks=pytest.mark.xfail(reason="two"))])
def test_param(x):
    if x > 5:
        pytest.skip("too big")
    pytest.importorskip("json")
    pytest.importorskip("numpy", reason="numpy optional")
    pytest.xfail()

class TestUT(unittest.TestCase):
    @unittest.skip("ut reason")
    def test_a(self):
        pass

    @skip
    def test_bare(self):
        pass

    @unittest.skipUnless(sys.version_info >= (3, 6), "needs 3.6")
    def test_unless(self):
        pass

    @unittest.skipIf(True, "")
    def test_if(self):
        pass

    @unittest.expectedFailure
    def test_expected(self):
        pass

    def test_inline(self):
        self.skipTest("later")
        raise unittest.SkipTest("never")

@pytest.mark.skip(reason="whole class")
class TestSkipped:
    pytestmark = [pytest.mark.xfail(strict=False, reason="cls")]

    def test_x(self):
        pass
'''


def make_repo(root: Path, text: str = TESTS, pyproject: str | None = '[project]\nrequires-python = ">=3.9"\n') -> Path:
    repo = root / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_s.py").write_text(text)
    if pyproject is not None:
        (repo / "pyproject.toml").write_text(pyproject)
    return repo


def run_audit(repo: Path, lo: tuple[int, int] = (3, 9)) -> dict:
    return sa.audit(tc.discover(repo), lo, (3, 14), "test")


def find(rep: dict, target: str, kind: str | None = None) -> dict:
    return next(e for e in rep["entries"] if e["target"] == target and (kind is None or e["kind"] == kind))


def cond(text: str) -> ast.AST:
    return ast.parse(text, mode="eval").body


@pytest.mark.parametrize("text,verdict", [
    ("sys.version_info < (3, 8)", "always_false"),
    ("sys.version_info >= (3, 0)", "always_true"),
    ("sys.version_info >= (3, 12)", "depends"),
    ("sys.version_info[0] == 2", "always_false"),
    ("sys.version_info[:2] < (3, 9)", "always_false"),
    ("sys.version_info.minor >= 9", "always_true"),
    ("six.PY2", "always_false"),
    ("not PY3", "always_false"),
    ("sys.version_info < (3, 10) and sys.platform == 'win32'", "unknown"),
    ("sys.version_info < (3, 8) or six.PY2", "always_false"),
    ("'sys.version_info < (3, 8)'", "always_false"),
])
def test_evaluate_conditions(text: str, verdict: str) -> None:
    assert sa.evaluate(cond(text), (3, 9), (3, 14)) == verdict


def test_declared_min_python_sources(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert sa.declared_min_python(repo) == ((3, 9), "pyproject.toml requires-python")
    other = tmp_path / "other"
    other.mkdir()
    (other / "setup.py").write_text("setup(python_requires='>=3.10')\n")
    assert sa.declared_min_python(other) == ((3, 10), "setup.py python_requires")
    assert sa.declared_min_python(tmp_path) == (None, None)


def test_reasons_and_no_reason_flags(tmp_path: Path) -> None:
    rep = run_audit(make_repo(tmp_path))
    assert "no_reason" in find(rep, "test_no_reason")["flags"]
    assert find(rep, "test_positional")["reason"] == "positional reason"
    assert "no_reason" in find(rep, "test_empty_reason")["flags"]  # mark alias followed
    assert find(rep, "test_a", "unittest.skip")["reason"] == "ut reason"
    assert "no_reason" in find(rep, "test_if")["flags"]
    assert "no_reason" not in find(rep, "test_expected")["flags"]
    assert find(rep, "test_param", "pytest.xfail()")["flags"] == ["no_reason"]


def test_stale_conditions(tmp_path: Path) -> None:
    rep = run_audit(make_repo(tmp_path))
    assert "always_false" in find(rep, "test_dead_skip")["flags"]
    assert "always_true" in find(rep, "test_always_skipped")["flags"]
    assert find(rep, "test_depends")["condition_verdict"] == "depends" and not find(rep, "test_depends")["flags"]
    unless = find(rep, "test_unless")
    assert unless["condition_verdict"] == "always_false" and "always_false" in unless["flags"]  # skipUnless inverted
    assert "always_true" in find(rep, "test_if")["flags"]
    assert find(rep, "<module>")["condition_verdict"] == "unknown"


def test_xfail_details(tmp_path: Path) -> None:
    rep = run_audit(make_repo(tmp_path))
    loose = find(rep, "test_xfail_loose")
    assert loose["strict"] is False and "non_strict_xfail" in loose["flags"]
    strict = find(rep, "test_xfail_strict")
    assert strict["strict"] is True and strict["raises"] == "ValueError"
    assert set(strict["flags"]) == {"xfail_not_run", "always_false"}
    cls = find(rep, "TestSkipped", "xfail")
    assert cls["scope"] == "class" and cls["strict"] is False


def test_xfail_strict_ini_default(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "pytest.ini").write_text("[pytest]\nxfail_strict = true\n")
    rep = run_audit(repo)
    assert rep["xfail_strict_default"] is True
    assert "non_strict_xfail" not in find(rep, "test_xfail_loose")["flags"]


def test_inline_calls_params_and_unittest(tmp_path: Path) -> None:
    rep = run_audit(make_repo(tmp_path))
    kinds = {(e["target"], e["kind"]) for e in rep["entries"]}
    assert {("test_param", "pytest.skip()"), ("test_param", "importorskip"), ("test_inline", "skipTest"),
            ("test_inline", "SkipTest"), ("test_param", "xfail")} <= kinds
    param = find(rep, "test_param", "xfail")
    assert param["scope"] == "param" and param["reason"] == "two"
    stdlib = [e for e in rep["entries"] if e.get("module") == "json"][0]
    assert stdlib["flags"] == ["stdlib_importorskip"]
    numpy = [e for e in rep["entries"] if e.get("module") == "numpy"][0]
    assert numpy["flags"] == [] and numpy["reason"] == "numpy optional"
    assert "bare_unittest_skip" in find(rep, "test_bare")["flags"]


def test_scopes_and_totals(tmp_path: Path) -> None:
    rep = run_audit(make_repo(tmp_path))
    assert find(rep, "<module>")["scope"] == "module"
    assert find(rep, "TestSkipped", "skip")["scope"] == "class"
    t = rep["totals"]
    assert t["entries"] == len(rep["entries"])
    assert t["no_reason"] == sum("no_reason" in e["flags"] for e in rep["entries"])
    assert rep["by_file"][0]["file"] == "tests/test_s.py" and rep["by_file"][0]["total"] == t["entries"]


def test_reason_is_redacted(tmp_path: Path) -> None:
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    repo = make_repo(tmp_path, f'import pytest\n@pytest.mark.skip(reason="token {secret}")\ndef test_x():\n    pass\n')
    rep = run_audit(repo)
    assert secret not in json.dumps(rep)


def test_render_md(tmp_path: Path) -> None:
    md = sa.render_md(run_audit(make_repo(tmp_path)))
    assert md.startswith("## Skip audit") and "`tests/test_s.py:" in md and "always_false" in md


def test_cli_fail_on_unreasoned(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["skip-audit", "--repo", str(repo)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["python_range"] == {"min": "3.9", "max": "3.14", "source": "pyproject.toml requires-python"}
    assert main(["skip-audit", "--repo", str(repo), "--fail-on-unreasoned"]) == 1
    assert main(["skip-audit", "--repo", str(repo), "--fail-on-stale", "--format", "md"]) == 1


def test_cli_clean_repo_passes_gates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, 'import pytest\n@pytest.mark.skip(reason="r")\ndef test_x():\n    pass\n', None)
    assert main(["skip-audit", "--repo", str(repo), "--fail-on-unreasoned", "--fail-on-stale"]) == 0
    assert json.loads(capsys.readouterr().out)["python_range"]["source"] == "config min_python"


def test_cli_min_python_override_changes_verdict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = 'import sys, pytest\n@pytest.mark.skipif(sys.version_info < (3, 8), reason="r")\ndef test_x():\n    pass\n'
    repo = make_repo(tmp_path, text, None)
    assert main(["skip-audit", "--repo", str(repo), "--min-python", "3.6", "--fail-on-stale"]) == 0
    capsys.readouterr()
    assert main(["skip-audit", "--repo", str(repo), "--min-python", "3.8", "--fail-on-stale"]) == 1


def test_cli_bad_inputs(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["skip-audit", "--repo", str(repo), "--min-python", "three"]) == 2
    assert main(["skip-audit", "--repo", str(repo), "--min-python", "3.20"]) == 2
    assert main(["skip-audit", "--repo", str(tmp_path / "nope")]) == 2


def test_cli_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    out = tmp_path / "skips.md"
    assert main(["skip-audit", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    assert out.read_text().startswith("## Skip audit")
    assert json.loads(capsys.readouterr().out)["totals"]["entries"] > 10


def test_help_works(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["skip-audit", "--help"])
    assert e.value.code == 0 and "--fail-on-unreasoned" in capsys.readouterr().out


def test_non_int_version_slice_is_unknown_not_a_crash() -> None:
    # Regression: sys.version_info[:"2"] raised TypeError out of evaluate() and aborted the audit.
    assert sa.evaluate(cond('sys.version_info[:"2"] >= (3, 8)'), (3, 9), (3, 12)) == "unknown"
