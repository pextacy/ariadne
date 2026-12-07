"""Tests for the NumPy 2 spec pack: the spec loads and lints, every rule is exercised by a
before/after case through the offline planner, and planned code computes the same values on NumPy 2."""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_pack_numpy2 as pack
from ariadne.features.spec_test import Case, compile_indexed, run_cases
from ariadne.pipeline import load_spec

from _support import dedent as _d, exec_module as _exec, make_package_repo as _make_repo, planned_texts as _planned

SPEC_ID = "numpy2-removals"

# (removed name, replacement) pairs that are plain attribute renames
RENAMES: list[tuple[str, str]] = [
    ("float_", "float64"), ("complex_", "complex128"), ("cfloat", "complex128"), ("singlecomplex", "complex64"),
    ("longfloat", "longdouble"), ("longcomplex", "clongdouble"), ("clongfloat", "clongdouble"),
    ("string_", "bytes_"), ("unicode_", "str_"), ("NaN", "nan"), ("NAN", "nan"), ("Inf", "inf"),
    ("Infinity", "inf"), ("PINF", "inf"), ("infty", "inf"), ("alltrue", "all"), ("sometrue", "any"),
    ("product", "prod"), ("cumproduct", "cumprod"), ("row_stack", "vstack"), ("trapz", "trapezoid"),
    ("round_", "round"), ("mat", "asmatrix"),
]


CASES: dict[str, tuple[str, str]] = {
    "attribute-renames": (
        "import numpy as np\n" + "\n".join(f"v{i} = np.{old}" for i, (old, _) in enumerate(RENAMES)),
        "import numpy as np\n" + "\n".join(f"v{i} = np.{new}" for i, (_, new) in enumerate(RENAMES)),
    ),
    "full-module-name": ('''
        import numpy
        x = numpy.float_(1) + numpy.NaN
        ''', '''
        import numpy
        x = numpy.float64(1) + numpy.nan
        '''),
    "constants-and-relocations": ('''
        import numpy as np
        lo = np.NINF
        z = (np.PZERO, np.NZERO)
        b = np.byte_bounds(arr)
        ''', '''
        import numpy as np
        lo = (-np.inf)
        z = (0.0, (-0.0))
        b = np.lib.array_utils.byte_bounds(arr)
        '''),
    "call-rewrites": ('''
        import numpy as np
        a = np.cast["f4"](values)
        m = np.in1d(xs, [1, 2], invert=True)
        f = np.asfarray(ints)
        s = np.msort(grid)
        ''', '''
        import numpy as np
        a = np.asarray(values).astype("f4")
        m = np.isin(xs, [1, 2], invert=True).ravel()
        f = np.asanyarray(ints, dtype=np.float64)
        s = np.sort(grid, axis=0)
        '''),
    "calls-with-nested-parentheses-left": ('''
        import numpy as np
        m = np.in1d(f(x), y)
        g = np.asfarray(a, dtype)
        ''', '''
        import numpy as np
        m = np.in1d(f(x), y)
        g = np.asfarray(a, dtype)
        '''),
    "untouched-lookalikes": ('''
        import numpy as np
        a = np.float64(1) + np.float_power(2, 3)
        m = np.matrix([[1]]) @ np.matmul(a, a)
        p = np.prod([1]) + np.ma.product([2])
        ''', '''
        import numpy as np
        a = np.float64(1) + np.float_power(2, 3)
        m = np.matrix([[1]]) @ np.matmul(a, a)
        p = np.prod([1]) + np.ma.product([2])
        '''),
    "keep-version-shim": ('''
        import numpy as np
        if np.__version__.startswith("1."):
            integrate = np.trapz
        ''', '''
        import numpy as np
        if np.__version__.startswith("1."):
            integrate = np.trapz
        '''),
    "from-import-mixed": ('''
        from numpy import float_, NaN as N, array
        x = array([N], dtype=float_)
        ''', '''
        from numpy import float64 as float_, nan as N, array
        x = array([N], dtype=float_)
        '''),
}
for _old, _new in RENAMES:
    CASES[f"from-import-{_old}"] = (f"from numpy import {_old}\nx = {_old}",
                                    f"from numpy import {_new} as {_old}\nx = {_old}")
    CASES[f"from-import-{_old}-as"] = (f"from numpy import {_old} as alias\nx = alias",
                                       f"from numpy import {_new} as alias\nx = alias")


def _case(name: str) -> Case:
    before, after = CASES[name]
    return Case(name, _d(before), _d(after))


REPO_FILES = {
    "sci/stats.py": '''
        """Numeric helpers written for NumPy 1.x."""
        import numpy as np


        def clean(values):
            arr = np.asfarray(values)
            arr[arr == -1] = np.NaN
            return arr


        def total(values):
            return np.product(np.array(values, dtype=np.float_))


        def area(ys):
            return np.trapz(ys)


        def members(xs, allowed):
            return np.in1d(xs, allowed)


        def stacked(a, b):
            return np.row_stack([a, b])


        def bounds():
            return (np.NINF, np.Inf, np.PINF)


        def checks(mask):
            return bool(np.alltrue(mask)), bool(np.sometrue(mask)), np.cumproduct([1, 2, 3]).tolist()


        def as_float32(values):
            return np.cast["float32"](values)
        ''',
    "sci/names.py": '''
        from numpy import float_, string_, unicode_


        def kinds():
            return float_, string_, unicode_
        ''',
    "sci/plain.py": '''
        import math


        def root(x):
            return math.sqrt(x)
        ''',
}


def _plan(tmp_path: Path, files: dict[str, str], capsys: pytest.CaptureFixture[str]) -> Path:
    repo = _make_repo(tmp_path / "repo", files)
    run_dir = tmp_path / "run"
    rc = cli.main(["plan", "--repo", str(repo), "--spec", str(pack.spec_paths()[0]), "--offline",
                   "--run-dir", str(run_dir), "--set", f"report.out_dir={tmp_path / 'out'}"])
    assert rc == 0
    capsys.readouterr()
    return run_dir


def test_feature_contract_and_spec_loads() -> None:
    assert pack.FEATURE["name"] == "spec-pack-numpy2" and pack.FEATURE["commands"] == []
    pack.register(object())
    specs = pack.load_pack()
    assert [s.id + ".json" for s in specs] == pack.SPECS == [f"{SPEC_ID}.json"]
    assert all(p.is_file() for p in pack.spec_paths())


def test_spec_shape_and_rules_compile() -> None:
    spec = load_spec(pack.spec_paths()[0])
    assert len(spec.source_api) == len(spec.target_api) == len(set(spec.source_api))
    assert all(s != t for s, t in zip(spec.source_api, spec.target_api, strict=True))
    assert len(spec.queries) >= 5 and "SEMANTIC DIFFERENCES" in spec.description
    assert {r["scope"] for r in spec.rules} == {"keep", "line", "import"}
    for rule in spec.rules:
        assert rule["note"]
        re.compile(rule.get("match") or rule["file_match"], re.MULTILINE)
    assert len(compile_indexed(spec)) == len(spec.rules)


def test_every_source_name_is_really_gone_and_every_target_exists() -> None:
    np = pytest.importorskip("numpy")
    if not np.__version__.startswith("2."):
        pytest.skip("needs NumPy 2")
    spec = load_spec(pack.spec_paths()[0])
    for src, dst in zip(spec.source_api, spec.target_api, strict=True):
        assert not hasattr(np, src.removeprefix("numpy.")), src
        if dst.startswith("numpy."):
            obj: Any = np
            for part in dst.removeprefix("numpy.").split("."):
                obj = getattr(obj, part)


def test_spec_lint_strict_is_clean(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-lint", str(pack.spec_paths()[0]), "--strict"]) == 0, capsys.readouterr().out


def test_specs_validate_and_features_list_the_pack(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["specs", "validate"])
    report = json.loads(capsys.readouterr().out)
    mine = [r for r in report["results"] if r["id"] == SPEC_ID]
    assert len(mine) == 1 and mine[0]["ok"] and not mine[0]["errors"] and not mine[0]["warnings"]
    assert cli.main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert {f["module"]: f for f in cat["features"]}["spec_pack_numpy2"]["commands"] == []


@pytest.mark.parametrize("name", sorted(CASES))
def test_rule_case_through_the_offline_planner(name: str) -> None:
    spec = load_spec(pack.spec_paths()[0])
    report = run_cases(spec, [_case(name)], "planner")
    assert report["n_failed"] == 0, report["results"][0]["diff"]


def test_rules_engine_agrees_and_every_rule_is_covered() -> None:
    spec = load_spec(pack.spec_paths()[0])
    report = run_cases(spec, [_case(n) for n in sorted(CASES)], "rules")
    assert report["n_failed"] == 0, [r["name"] for r in report["results"] if not r["passed"]]
    assert report["coverage"]["unmatched"] == [], report["coverage"]["unmatched"]


def test_keep_case_is_reported_as_kept() -> None:
    spec = load_spec(pack.spec_paths()[0])
    report = run_cases(spec, [_case("keep-version-shim")], "planner")
    assert report["results"][0]["kept"]


def test_offline_plan_finds_every_usage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = _plan(tmp_path, REPO_FILES, capsys)
    sites = json.loads((run_dir / "sites.json").read_text())
    assert {s["path"] for s in sites} == {"sci/stats.py", "sci/names.py"}
    stats_lines = {s["line"] for s in sites if s["path"] == "sci/stats.py"}
    assert stats_lines == {2, 6, 7, 12, 16, 20, 24, 28, 32, 36}
    ev = json.loads((run_dir / "eval.json").read_text())
    assert ev["sites"]["recall"] == 1.0
    # only `import numpy as np` (nothing to rewrite) is skipped; every usage line has an edit
    skipped = {(s["path"], s["line"]) for s in sites if s["status"] == "skipped"}
    assert skipped == {("sci/stats.py", 2)}


def test_planned_code_runs_on_numpy2(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    np = pytest.importorskip("numpy")
    if not np.__version__.startswith("2."):
        pytest.skip("needs NumPy 2")
    run_dir = _plan(tmp_path, REPO_FILES, capsys)
    planned = _planned(run_dir, tmp_path / "repo")
    assert "sci/plain.py" not in planned
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ns = _exec(planned["sci/stats.py"], monkeypatch, "fixture_np_stats")
        cleaned = ns["clean"]([1, -1, 2])
        assert cleaned.dtype == np.float64 and np.isnan(cleaned[1]) and cleaned[2] == 2.0
        assert ns["total"]([2, 3, 4]) == 24.0
        assert ns["area"]([0.0, 1.0, 2.0]) == 2.0
        assert ns["members"](np.array([[1, 5], [2, 7]]), [1, 2]).tolist() == [True, False, True, False]
        assert ns["stacked"]([1, 2], [3, 4]).shape == (2, 2)
        assert ns["bounds"]() == (-np.inf, np.inf, np.inf)
        assert ns["checks"](np.array([True, False])) == (False, True, [1, 2, 6])
        src = np.array([1, 2], dtype=np.float32)
        out = ns["as_float32"](src)
        assert out.dtype == np.float32 and out is not src  # astype copies like np.cast did
        names = _exec(planned["sci/names.py"], monkeypatch, "fixture_np_names")
        assert names["kinds"]() == (np.float64, np.bytes_, np.str_)
