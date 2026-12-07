"""Tests for the pandas 2 spec pack: the spec loads and lints, every rule is exercised by
before/after cases through the offline planner, unsafe shapes stay untouched, and an offline
plan on a fixture repo rewrites the safe sites (pandas itself is not needed)."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from ariadne import cli
from ariadne.features import spec_pack_pandas2 as pack
from ariadne.features.spec_test import Case, compile_indexed, run_cases
from ariadne.pipeline import load_spec

from _support import dedent as _d, make_package_repo as _make_repo, planned_texts as _planned

SPEC_ID = "pandas2-deprecations"


CASES: dict[str, tuple[str, str]] = {
    "iteritems-and-is-monotonic": ('''
        import pandas as pd
        for name, col in df.iteritems():
            ok = col.is_monotonic and df.index.is_monotonic_decreasing
        pairs = list(df["a"].iteritems())
        ''', '''
        import pandas as pd
        for name, col in df.items():
            ok = col.is_monotonic_increasing and df.index.is_monotonic_decreasing
        pairs = list(df["a"].items())
        '''),
    "applymap-and-fillna": ('''
        import pandas as pd
        a = df.applymap(str)
        b = df.fillna(method="ffill")
        c = s.fillna(method='pad')
        d = df.fillna(method="bfill")
        e = s.fillna(method="backfill")
        f = df.fillna(method="ffill", limit=2)
        ''', '''
        import pandas as pd
        a = df.map(str)
        b = df.ffill()
        c = s.ffill()
        d = df.bfill()
        e = s.bfill()
        f = df.fillna(method="ffill", limit=2)
        '''),
    "to-csv-line-terminator": ('''
        import pandas as pd
        df.to_csv(path, index=False, line_terminator="\\n")
        ''', '''
        import pandas as pd
        df.to_csv(path, index=False, lineterminator="\\n")
        '''),
    "str-replace-regex-default": ('''
        import pandas as pd
        a = s.str.replace("a.b", "x")
        b = s.str.replace(r"\\d+", "")
        c = s.str.replace("ab", "x")
        d = s.str.replace(".", "")
        e = s.str.replace("a.b", "x", regex=False)
        f = s.str.replace(pat, "x")
        ''', '''
        import pandas as pd
        a = s.str.replace("a.b", "x", regex=True)
        b = s.str.replace(r"\\d+", "", regex=True)
        c = s.str.replace("ab", "x")
        d = s.str.replace(".", "")
        e = s.str.replace("a.b", "x", regex=False)
        f = s.str.replace(pat, "x")
        '''),
    "read-csv-squeeze": ('''
        import pandas as pd
        s = pd.read_csv("one.csv", squeeze=True, header=None)
        t = pd.read_table(path, squeeze=False)
        u = pd.read_csv(path, squeeze=True, chunksize=10)
        ''', '''
        import pandas as pd
        s = pd.read_csv("one.csv", header=None).squeeze("columns")
        t = pd.read_table(path)
        u = pd.read_csv(path, squeeze=True, chunksize=10)
        '''),
    "bad-lines-flags": ('''
        import pandas as pd
        a = pd.read_csv(p, error_bad_lines=False, warn_bad_lines=False)
        b = pd.read_csv(p, warn_bad_lines=False, error_bad_lines=False)
        c = pd.read_csv(p, error_bad_lines=False, warn_bad_lines=True)
        d = pd.read_csv(p, warn_bad_lines=True, error_bad_lines=False)
        e = pd.read_csv(p, error_bad_lines=False)
        f = pd.read_csv(p, error_bad_lines=True)
        ''', '''
        import pandas as pd
        a = pd.read_csv(p, on_bad_lines="skip")
        b = pd.read_csv(p, on_bad_lines="skip")
        c = pd.read_csv(p, on_bad_lines="warn")
        d = pd.read_csv(p, on_bad_lines="warn")
        e = pd.read_csv(p, on_bad_lines="warn")
        f = pd.read_csv(p, on_bad_lines="error")
        '''),
    "multi-line-read-csv-call": ('''
        import pandas as pd
        frame = pd.read_csv(
            path,
            sep=";",
            error_bad_lines=False,
            infer_datetime_format=True,
        )
        ''', '''
        import pandas as pd
        frame = pd.read_csv(
            path,
            sep=";",
            on_bad_lines="warn",
        )
        '''),
    "infer-datetime-format": ('''
        import pandas as pd
        ts = pd.to_datetime(col, infer_datetime_format=True)
        other = parse(x, infer_datetime_format=True)
        ''', '''
        import pandas as pd
        ts = pd.to_datetime(col)
        other = parse(x, infer_datetime_format=True)
        '''),
    "numeric-index-classes": ('''
        import pandas as pd
        a = pd.Int64Index([1, 2])
        b = pd.UInt64Index(values, name="u")
        c = pd.Float64Index(xs)
        d = pd.Int64Index(xs, dtype="int32")
        ok = isinstance(i, pd.Int64Index)
        ''', '''
        import pandas as pd
        a = pd.Index([1, 2], dtype="int64")
        b = pd.Index(values, name="u", dtype="uint64")
        c = pd.Index(xs, dtype="float64")
        d = pd.Int64Index(xs, dtype="int32")
        ok = isinstance(i, pd.Int64Index)
        '''),
    "util-testing-import": ('''
        from pandas.util.testing import assert_frame_equal, assert_series_equal as ase
        assert_frame_equal(a, b)
        ase(c, d)
        ''', '''
        from pandas.testing import assert_frame_equal, assert_series_equal as ase
        assert_frame_equal(a, b)
        ase(c, d)
        '''),
    "util-testing-other-names-left": ('''
        from pandas.util.testing import makeDataFrame
        df = makeDataFrame()
        ''', '''
        from pandas.util.testing import makeDataFrame
        df = makeDataFrame()
        '''),
    "keep-dataframe-append": ('''
        import pandas as pd
        out = pd.DataFrame(columns=["a"])
        for row in rows:
            out = out.append(row, ignore_index=True)
        pairs = list(out.iteritems())
        ''', '''
        import pandas as pd
        out = pd.DataFrame(columns=["a"])
        for row in rows:
            out = out.append(row, ignore_index=True)
        pairs = list(out.iteritems())
        '''),
    "list-append-not-kept": ('''
        import pandas as pd
        rows = []
        rows.append({"a": 1})
        df = pd.DataFrame(rows)
        cols = list(df.iteritems())
        ''', '''
        import pandas as pd
        rows = []
        rows.append({"a": 1})
        df = pd.DataFrame(rows)
        cols = list(df.items())
        '''),
    "left-for-review": ('''
        import pandas as pd
        m = df.mad()
        t = df.swapaxes(0, 1)
        c = pd.api.types.is_categorical_dtype(s)
        x = pd.read_csv(p, date_parser=parse)
        ''', '''
        import pandas as pd
        m = df.mad()
        t = df.swapaxes(0, 1)
        c = pd.api.types.is_categorical_dtype(s)
        x = pd.read_csv(p, date_parser=parse)
        '''),
}


def _case(name: str) -> Case:
    before, after = CASES[name]
    return Case(name, _d(before), _d(after))


REPO_FILES = {
    "etl/load.py": '''
        """CSV loading for the reports."""
        import pandas as pd


        def load(path):
            frame = pd.read_csv(path, error_bad_lines=False, infer_datetime_format=True)
            return frame


        def single(path):
            return pd.read_csv(path, squeeze=True)


        def columns(frame):
            return [name for name, _ in frame.iteritems()]


        def clean(frame):
            frame["code"] = frame["code"].str.replace(r"\\s+", "")
            return frame.fillna(method="ffill").applymap(str)
        ''',
    "etl/grow.py": '''
        import pandas as pd


        def grow(rows):
            out = pd.DataFrame()
            for row in rows:
                out = out.append(row, ignore_index=True)
            return out
        ''',
    "etl/plain.py": '''
        def add(a, b):
            return a + b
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
    assert pack.FEATURE["name"] == "spec-pack-pandas2" and pack.FEATURE["commands"] == []
    pack.register(object())
    specs = pack.load_pack()
    assert [s.id + ".json" for s in specs] == pack.SPECS == [f"{SPEC_ID}.json"]
    assert all(p.is_file() for p in pack.spec_paths())


def test_spec_shape_and_rules_compile() -> None:
    spec = load_spec(pack.spec_paths()[0])
    assert len(spec.source_api) == len(spec.target_api) == len(set(spec.source_api))
    assert all(s != t for s, t in zip(spec.source_api, spec.target_api, strict=True))
    assert all(t.startswith("pandas.") for t in spec.target_api)  # no import rename can be derived
    assert len(spec.queries) >= 5 and "SEMANTIC DIFFERENCES" in spec.description
    assert {r["scope"] for r in spec.rules} == {"keep", "line", "import", "file"}
    for rule in spec.rules:
        assert rule["note"]
        re.compile(rule.get("match") or rule["file_match"], re.MULTILINE)
    assert len(compile_indexed(spec)) == len(spec.rules)


def test_spec_lint_strict_is_clean(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-lint", str(pack.spec_paths()[0]), "--strict"]) == 0, capsys.readouterr().out


def test_specs_validate_and_features_list_the_pack(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["specs", "validate"])
    report = json.loads(capsys.readouterr().out)
    mine = [r for r in report["results"] if r["id"] == SPEC_ID]
    assert len(mine) == 1 and mine[0]["ok"] and not mine[0]["warnings"]
    assert cli.main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert {f["module"]: f for f in cat["features"]}["spec_pack_pandas2"]["commands"] == []


@pytest.mark.parametrize("name", sorted(CASES))
def test_rule_case_through_the_offline_planner(name: str) -> None:
    report = run_cases(load_spec(pack.spec_paths()[0]), [_case(name)], "planner")
    assert report["n_failed"] == 0, report["results"][0]["diff"]


def test_rules_engine_agrees_and_every_rule_is_covered() -> None:
    report = run_cases(load_spec(pack.spec_paths()[0]), [_case(n) for n in sorted(CASES)], "rules")
    assert report["n_failed"] == 0, [r["name"] for r in report["results"] if not r["passed"]]
    assert report["coverage"]["unmatched"] == [], report["coverage"]["unmatched"]


def test_append_file_is_kept() -> None:
    report = run_cases(load_spec(pack.spec_paths()[0]), [_case("keep-dataframe-append")])
    assert report["results"][0]["kept"]


def test_rewritten_cases_parse() -> None:
    for name, (_, after) in CASES.items():
        ast.parse(_d(after), filename=name)


def test_offline_plan_rewrites_safe_sites_and_keeps_append(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = _plan(tmp_path, REPO_FILES, capsys)
    sites = json.loads((run_dir / "sites.json").read_text())
    assert {s["path"] for s in sites} == {"etl/load.py", "etl/grow.py"}
    assert {s["status"] for s in sites if s["path"] == "etl/grow.py"} == {"skipped"}
    assert all("kept on the source API" in s["skip_reason"] for s in sites if s["path"] == "etl/grow.py")
    planned = _planned(run_dir, tmp_path / "repo")
    assert set(planned) == {"etl/load.py"}
    text = planned["etl/load.py"]
    assert 'pd.read_csv(path, on_bad_lines="warn")' in text
    assert 'pd.read_csv(path).squeeze("columns")' in text
    assert "frame.items()" in text and 'str.replace(r"\\s+", "", regex=True)' in text
    assert "frame.ffill().map(str)" in text
    ast.parse(text)
