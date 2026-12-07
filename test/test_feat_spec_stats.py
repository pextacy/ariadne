"""Tests for spec-stats: per-spec statistics table (coverage, rules, regex complexity, warnings)."""
from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_stats as st
from ariadne.features._spec_stats_cover import load_spec_file, probes, regex_complexity, symbol_rules

BASE: dict[str, Any] = {
    "id": "a-to-b",
    "title": "Move from a to b",
    "description": "Replace the a library with b everywhere. The b API raises on errors; review each call site.",
    "source_api": ["a.get", "a.post", "a.Session", "a.weird"],
    "target_api": ["b.get", "b.post", "b.Client", "b.odd"],
    "rules": [
        {"scope": "line", "match": r"\ba\.(get|post)\(", "replace": r"b.\1(", "note": "verbs"},
        {"scope": "line", "match": r"\ba\.Session\b", "replace": "b.Client", "note": "session"},
        {"scope": "import", "match": r"^import a$", "replace": "import b", "note": "import"},
        {"scope": "keep", "file_match": r"import legacy", "note": "legacy stays"},
    ],
    "queries": ["a.get(url)", "import a"],
}


def _write(d: Path, name: str, data: Any) -> Path:
    p = d / f"{name}.json"
    p.write_text(json.dumps(data) if not isinstance(data, str) else data)
    return p


def _spec(**changes: Any) -> dict[str, Any]:
    d = copy.deepcopy(BASE)
    d.update(changes)
    return d


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    rc = cli.main(argv)
    return rc, capsys.readouterr().out


def test_probes_cover_call_import_and_suffix_shapes() -> None:
    ps = probes("datetime.datetime.utcnow")
    assert "datetime.datetime.utcnow()" in ps and "from datetime.datetime import utcnow" in ps
    assert "datetime.utcnow()" in ps and "self.utcnow(x)" in ps
    assert probes("") == []


def test_symbol_rules_marks_manual_symbols(tmp_path: Path) -> None:
    spec, _ = load_spec_file(_write(tmp_path, "s", BASE))
    cov = symbol_rules(spec)
    assert cov["a.get"] == [0] and cov["a.Session"] == [1]
    assert cov["a.weird"] == []


def test_regex_complexity_counts_constructs() -> None:
    simple = regex_complexity(r"\ba\.b\b")
    hard = regex_complexity(r"(?<![\w.])(\w+)\.x\((a|b|c)+\)\1")
    assert hard["groups"] == 2 and hard["lookarounds"] == 1 and hard["backrefs"] == 1
    assert hard["alternations"] == 2 and hard["score"] > simple["score"]


def test_spec_row_numbers(tmp_path: Path) -> None:
    row = st.spec_row(_write(tmp_path, "a-to-b", BASE), dict(st.DEFAULTS))
    assert row["symbols"] == 4 and row["pairs"] == 4
    assert row["pairs_with_rule"] == 3 and row["manual_only"] == 1
    assert row["coverage_pct"] == 75.0 and row["manual_symbols"] == ["a.weird"]
    assert (row["rules_line"], row["rules_import"], row["rules_file"], row["rules_keep"]) == (2, 1, 0, 1)
    assert row["queries"] == 2 and row["description_chars"] == len(BASE["description"])
    assert row["regex_score_max"] > 0 and row["most_complex_rule"] is not None


def test_low_coverage_and_short_description_warn(tmp_path: Path) -> None:
    data = _spec(rules=[], queries=[], description="short text for the planner here, about forty")
    row = st.spec_row(_write(tmp_path, "a-to-b", data), dict(st.DEFAULTS))
    joined = " ".join(row["warnings"])
    assert row["coverage_pct"] == 0.0 and "rewrite rule" in joined
    assert "no retrieval queries" in joined and "description is short" in joined


def test_lint_findings_are_reused(tmp_path: Path) -> None:
    data = _spec(rules=BASE["rules"] + [{"scope": "line", "match": "(", "replace": "x"}])
    row = st.spec_row(_write(tmp_path, "a-to-b", data), dict(st.DEFAULTS))
    assert row["lint_errors"] >= 1 and any("bad-regex" in w for w in row["warnings"])


def test_broken_file_listed_with_error(tmp_path: Path) -> None:
    row = st.spec_row(_write(tmp_path, "broken", "{nope"), dict(st.DEFAULTS))
    assert "error" in row and row["file"].endswith("broken.json")


def test_sort_and_errors_last(tmp_path: Path) -> None:
    _write(tmp_path, "a-to-b", BASE)
    _write(tmp_path, "c-to-d", _spec(id="c-to-d", source_api=["c.x"], target_api=["d.x"], rules=[]))
    _write(tmp_path, "bad", "[]")
    rep = st.build_report(sorted(tmp_path.glob("*.json")), dict(st.DEFAULTS), "coverage_pct", True)
    assert [r["id"] for r in rep["specs"]] == ["a-to-b", "c-to-d", "bad"]
    asc = st.build_report(sorted(tmp_path.glob("*.json")), dict(st.DEFAULTS), "coverage_pct", False)
    assert asc["specs"][0]["id"] == "c-to-d"
    assert rep["totals"]["failed"] == 1 and rep["totals"]["loaded"] == 2


def test_sort_rejects_unknown_key() -> None:
    with pytest.raises(ValueError):
        st.sort_rows([], "nope", False)


def test_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = _write(tmp_path, "a-to-b", BASE)
    rc, out = _run(["spec-stats", str(p)], capsys)
    data = json.loads(out)
    assert rc == 0 and data["totals"]["pairs_with_rule"] == 3 and data["specs"][0]["id"] == "a-to-b"


def test_cli_md_and_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(tmp_path, "a-to-b", BASE)
    rc, out = _run(["spec-stats", str(tmp_path), "--format", "md"], capsys)
    assert rc == 0 and "| `a-to-b` |" in out and "manual only: `a.weird`" in out
    rc, out = _run(["spec-stats", str(tmp_path), "--format", "csv"], capsys)
    rows = list(csv.DictReader(io.StringIO(out)))
    assert rc == 0 and rows[0]["id"] == "a-to-b" and rows[0]["coverage_pct"] == "75.0"


def test_cli_min_coverage_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = _write(tmp_path, "a-to-b", BASE)
    assert _run(["spec-stats", str(p), "--min-coverage", "80"], capsys)[0] == 1
    assert _run(["spec-stats", str(p), "--min-coverage", "70"], capsys)[0] == 0
    assert _run(["spec-stats", str(p), "--min-coverage", "170"], capsys)[0] == 2


def test_cli_out_writes_file_and_refuses_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = _write(tmp_path, "a-to-b", BASE)
    out = tmp_path / "r" / "stats.md"
    rc, text = _run(["spec-stats", str(p), "--format", "md", "--out", str(out)], capsys)
    assert rc == 0 and out.read_text().startswith("## Spec statistics") and json.loads(text)["out"] == str(out)
    assert _run(["spec-stats", str(p), "--out", str(p)], capsys)[0] == 2


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(["spec-stats", str(tmp_path / "missing.json")], capsys)[0] == 2


def test_default_dir_from_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(tmp_path, "a-to-b", BASE)
    rc, out = _run(["spec-stats", "--set", f"features.spec-stats.dir={json.dumps(str(tmp_path))}"], capsys)
    assert rc == 0 and json.loads(out)["totals"]["specs"] == 1


def test_cli_min_coverage_fails_on_unloadable_spec(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Regression: a spec that failed to load was left out of the coverage gate, so CI passed (exit 0).
    good = _write(tmp_path, "a-to-b", BASE)
    bad = tmp_path / "broken.json"
    bad.write_text("{not json")
    assert _run(["spec-stats", str(good), str(bad), "--min-coverage", "10"], capsys)[0] == 1
