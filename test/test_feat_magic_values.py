"""Tests for the ``magic-values`` feature (ariadne/features/magic_values.py)."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import magic_values as mv
from ariadne.features._docstring_audit_files import collect

A = '''\
"""Module docstring "Content-Type" repeated."""
TIMEOUT_DEFAULT = 30
__all__ = ["fetch", "fetch", "fetch"]


def fetch(session, url, timeout=30):
    """Docstring 'Content-Type'."""
    headers = {"Content-Type": "application/json"}
    if session.status == 404:
        return None
    session.get(url, timeout=30, retries=5)
    return f"{url}?q=Content-Type{404:>5}"


def other(resp, mode: Literal["Content-Type"] = "fast"):
    if resp.status == 404:
        return -7
    x = -7
    y = 0 + 1 - 1 + 0
    return {"Content-Type": "text/plain", "retries": 5}, x, y, ""
'''

B = '''\
def third(resp):
    if resp.code == 404:
        resp.headers["Content-Type"] = "x"
    resp.send(retries=5, wait=-7)
    return 3600, 3600, 3600, b"raw-bytes", b"raw-bytes", b"raw-bytes", True, True, True, None, None, None
'''


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_text(A)
    (repo / "pkg" / "b.py").write_text(B)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_a.py").write_text("def test_x():\n    assert 404 == 404 == 404 == 404\n")
    return repo


def audit(repo: Path, tests: bool = False, kinds: set[str] | None = None, **over) -> dict:
    return mv.audit(collect(repo, include_tests=tests), {**mv.DEFAULTS, **over}, kinds)


def groups(rep: dict) -> dict:
    return {(g["type"], g["value"]): g for g in rep["groups"]}


def test_upper_snake_and_suggestions() -> None:
    from collections import Counter

    assert mv.upper_snake("Content-Type") == "CONTENT_TYPE"
    assert mv.upper_snake("queryAll") == "QUERY_ALL"
    assert mv.upper_snake("2fa code") == "V_2FA_CODE"
    assert mv.suggest_name(30, Counter({"timeout": 2})) == "TIMEOUT"
    assert mv.suggest_name(3600, Counter()) == "SECONDS_PER_HOUR"
    assert mv.suggest_name(42, Counter({"x": 3})) == "NUM_42"            # generic context ignored
    assert mv.suggest_name("an error happened while doing work", Counter({"message": 2})) == "MESSAGE_MSG"
    assert mv.suggest_name(", ", Counter()).startswith("STR_")


def test_groups_found_across_files(tmp_path: Path) -> None:
    g = groups(audit(make_repo(tmp_path)))
    ct = g[("string", "Content-Type")]
    assert ct["count"] == 3 and ct["files"] == 2 and ct["suggested_name"] == "CONTENT_TYPE"
    assert g[("number", 404)]["count"] == 3 and g[("number", 404)]["suggested_name"] in ("STATUS", "HTTP_NOT_FOUND")
    assert g[("number", 5)]["suggested_name"] == "RETRIES"
    assert g[("number", -7)]["count"] == 3


def test_ignored_values_docstrings_fstrings_annotations(tmp_path: Path) -> None:
    g = groups(audit(make_repo(tmp_path)))
    keys = set(g)
    assert ("number", 0) not in keys and ("number", 1) not in keys and ("string", "") not in keys
    assert ("string", "fetch") not in keys                 # __all__ skipped
    # 404 appears 3x in code + 1x inside an f-string format spec (skipped); Content-Type in docstrings,
    # f-string text and Literal[...] is skipped too
    assert g[("string", "Content-Type")]["count"] == 3


def test_upper_constant_definitions_excluded_and_reported(tmp_path: Path) -> None:
    assert ("number", 30) not in groups(audit(make_repo(tmp_path)))   # TIMEOUT_DEFAULT = 30 is not a use
    rep = audit(make_repo(tmp_path / "x"), min_repeats=2)
    t = groups(rep)[("number", 30)]
    assert t["count"] == 2 and t["defined_as"] == ["pkg/a.py:TIMEOUT_DEFAULT"]


def test_bools_none_ignored_bytes_counted(tmp_path: Path) -> None:
    g = groups(audit(make_repo(tmp_path)))
    assert ("bytes", "b'raw-bytes'") in g
    assert not any(isinstance(v, bool) for _, v in g)


def test_tests_excluded_by_default(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert groups(audit(repo))[("number", 404)]["count"] == 3
    assert groups(audit(repo, tests=True))[("number", 404)]["count"] == 7


def test_min_repeats_and_string_length(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert len(audit(repo, min_repeats=10)["groups"]) == 0
    assert ("string", "x") not in groups(audit(repo, min_repeats=1))      # shorter than 2
    assert ("string", "x") in groups(audit(repo, min_repeats=1, min_string_length=1))


def test_locations_sorted_with_roles(tmp_path: Path) -> None:
    g = groups(audit(make_repo(tmp_path)))[("number", 404)]
    locs = [(loc["path"], loc["line"]) for loc in g["locations"]]
    assert locs == sorted(locs) and set(g["roles"]) == {"comparison"}


def test_unique_suggestions(tmp_path: Path) -> None:
    repo = tmp_path / "u"
    repo.mkdir()
    (repo / "m.py").write_text("f(timeout=7)\nf(timeout=7)\nf(timeout=7)\nf(timeout=9)\nf(timeout=9)\n"
                               "f(timeout=9)\n")
    names = sorted(g["suggested_name"] for g in audit(repo)["groups"])
    assert names == ["TIMEOUT", "TIMEOUT_2"]


def test_cli_json(tmp_path: Path, capsys) -> None:
    assert main(["magic-values", "--repo", str(make_repo(tmp_path))]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["counts"]["groups"] == len(data["groups"]) > 0 and data["ok"]


def test_cli_md_and_csv(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    main(["magic-values", "--repo", str(repo), "--format", "md"])
    md = capsys.readouterr().out
    assert md.startswith("## Magic values") and "`CONTENT_TYPE`" in md
    main(["magic-values", "--repo", str(repo), "--format", "csv"])
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert rows and {"value", "suggested_name", "path", "line"} <= set(rows[0])
    assert sum(r["value"] == "Content-Type" for r in rows) == 3


def test_cli_filters_and_fail_over(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    main(["magic-values", "--repo", str(repo), "--numbers-only"])
    assert {g["type"] for g in json.loads(capsys.readouterr().out)["groups"]} == {"number"}
    main(["magic-values", "--repo", str(repo), "--strings-only"])
    assert "number" not in {g["type"] for g in json.loads(capsys.readouterr().out)["groups"]}
    assert main(["magic-values", "--repo", str(repo), "--fail-over", "0"]) == 1
    capsys.readouterr()
    main(["magic-values", "--repo", str(repo), "--ignore-value", "404", "--ignore-value", "Content-Type"])
    keys = {(g["type"], g["value"]) for g in json.loads(capsys.readouterr().out)["groups"]}
    assert ("number", 404) not in keys and ("string", "Content-Type") not in keys


def test_cli_include_tests_flag(tmp_path: Path, capsys) -> None:
    main(["magic-values", "--repo", str(make_repo(tmp_path)), "--include-tests"])
    assert json.loads(capsys.readouterr().out)["files_scanned"] == 3


def test_cli_bad_input(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["magic-values", "--repo", str(repo), "--min-repeats", "1"]) == 2
    assert main(["magic-values", "--repo", str(repo), "--numbers-only", "--strings-only"]) == 2
    assert main(["magic-values", "--repo", str(repo), "--set", "features.magic-values.ignore_numbers=3"]) == 2


def test_cli_out_csv(tmp_path: Path, capsys) -> None:
    out = tmp_path / "m.csv"
    main(["magic-values", "--repo", str(make_repo(tmp_path)), "--format", "csv", "--out", str(out)])
    assert out.read_text().startswith("value,type,count")
    assert json.loads(capsys.readouterr().out)["groups"] > 0


def test_help_renders(capsys) -> None:
    with pytest.raises(SystemExit) as e:
        main(["magic-values", "--help"])
    assert e.value.code == 0 and "--min-repeats" in capsys.readouterr().out



def test_numbers_only_filter_applies_before_max_items(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    full = audit(repo, kinds={"number"})
    capped = audit(repo, max_items=1, kinds={"number"})
    assert full["counts"]["groups"] >= 2 and capped["counts"]["groups"] == full["counts"]["groups"]
    assert [g["type"] for g in capped["groups"]] == ["number"] and capped["truncated"]
