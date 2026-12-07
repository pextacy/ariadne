"""Tests for the spec-lint feature (ariadne/features/spec_lint.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import spec_lint as sl

SETTINGS = dict(sl.DEFAULTS)


def _spec(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "foo-to-bar",
        "title": "Migrate foo to bar",
        "description": "Replace the foo library with bar; foo.get becomes bar.fetch and foo.Client stays.",
        "source_api": ["foo.get", "foo.Client"],
        "target_api": ["bar.fetch", "bar.Client"],
        "rules": [
            {"scope": "line", "match": r"\bfoo\.get\(", "replace": "bar.fetch(", "note": "get -> fetch"},
            {"scope": "line", "match": r"\bfoo\.Client\b", "replace": "bar.Client", "note": "Client"},
            {"scope": "import", "match": r"^(\s*)import\s+foo\b", "replace": r"\1import bar", "note": "imp"},
        ],
        "queries": ["call to foo.get", "foo.Client construction"],
    }
    base.update(over)
    return base


def _write(tmp_path: Path, data: Any, name: str = "foo-to-bar.json") -> Path:
    p = tmp_path / name
    p.write_text(data if isinstance(data, str) else json.dumps(data))
    return p


def _codes(data: Any, name: str = "foo-to-bar.json") -> dict[str, str]:
    return {f.code: f.severity for f in sl.lint_data(data, Path(name), SETTINGS)}


def test_clean_spec_has_no_findings() -> None:
    assert sl.lint_data(_spec(), Path("foo-to-bar.json"), SETTINGS) == []


def test_real_example_spec_is_clean() -> None:
    root = Path(__file__).resolve().parents[1]
    report = sl.lint_paths([root / "specs" / "requests-to-httpx.json"], SETTINGS)
    assert report["ok"] and report["n_errors"] == 0 and report["n_warnings"] == 0


def test_missing_and_wrong_type_fields() -> None:
    data = _spec(title="", source_api="foo.get")
    del data["description"]
    codes = _codes(data)
    assert codes["missing-field"] == "error"
    assert codes["empty-field"] == "error"
    assert codes["wrong-type"] == "error"
    assert _codes([1, 2]) == {"not-object": "error"}


def test_bad_id_and_filename_mismatch() -> None:
    assert _codes(_spec(id="bad id!"))["bad-id"] == "error"
    assert _codes(_spec(id="a..b"))["bad-id"] == "error"
    assert _codes(_spec(), name="other.json") == {"id-filename": "info"}


def test_symbols_alignment_duplicates_and_identity() -> None:
    codes = _codes(_spec(source_api=["foo.get", "foo-x.y", "foo.get", "foo.Client"],
                         target_api=["bar.fetch", "bar.y", "bar.other"]))
    assert codes["bad-symbol"] == "error"
    assert codes["length-mismatch"] == "warning"
    assert codes["conflicting-source"] == "error"
    same = _codes(_spec(source_api=["foo.get", "foo.get"], target_api=["foo.get", "foo.get"]))
    assert same["duplicate-source"] == "warning"
    assert same["target-equals-source"] == "warning"


def test_rule_problems() -> None:
    rules = [
        {"scope": "line", "match": "foo.get(", "replace": "x", "note": "n"},          # bad regex
        {"scope": "line", "match": r"\bfoo\.get\(", "note": "n"},                     # no replace
        {"scope": "line", "match": r"(foo)\.get", "replace": r"\2", "note": "n"},      # bad group
        {"scope": "weird", "match": "x", "replace": "y"},                              # bad scope
        {"scope": "file", "match": "x", "replace": "y", "note": "n", "extra": 1},      # no file_match
        {"scope": "keep", "note": "n"},                                                 # no file_match
        "not a rule",
        {"scope": "line", "match": "", "replace": "y", "note": "n"},                   # empty regex
    ]
    findings = sl.lint_data(_spec(rules=rules), Path("foo-to-bar.json"), SETTINGS)
    by_where = {(f.where, f.code) for f in findings}
    assert ("rules[0].match", "bad-regex") in by_where
    assert ("rules[1]", "rule-missing-key") in by_where
    assert ("rules[2].replace", "bad-replace") in by_where
    assert ("rules[3].scope", "bad-scope") in by_where
    assert ("rules[4]", "rule-missing-key") in by_where and ("rules[4].extra", "unknown-key") in by_where
    assert ("rules[5]", "rule-missing-key") in by_where
    assert ("rules[6]", "wrong-type") in by_where
    assert ("rules[7].match", "empty-regex") in by_where


def test_duplicate_rule_missing_note_and_uncovered_source() -> None:
    rule = {"scope": "line", "match": r"\bfoo\.get\(", "replace": "bar.fetch("}
    codes = _codes(_spec(rules=[rule, rule]))
    assert codes["duplicate-rule"] == "warning"
    assert codes["no-note"] == "info"
    assert codes["uncovered-source"] == "info"  # foo.Client has no rule


def test_queries_description_and_unknown_keys() -> None:
    codes = _codes(_spec(queries=["a", " ", "A", 3], description="too short", extra=True))
    assert codes["empty-query"] == "error"
    assert codes["duplicate-query"] == "warning"
    assert codes["short-description"] == "warning"
    assert codes["unknown-key"] == "warning"
    assert _codes(_spec(queries=[]))["few-queries"] == "warning"


def test_expand_inputs_dirs_globs_and_missing(tmp_path: Path) -> None:
    a = _write(tmp_path, _spec(), "a.json")
    (tmp_path / "sub").mkdir()
    b = _write(tmp_path / "sub", _spec(), "b.json")
    assert sl.expand_inputs([str(tmp_path)]) == [a.resolve()]
    assert set(sl.expand_inputs([str(tmp_path / "**" / "*.json"), str(a)])) == {a.resolve(), b.resolve()}
    with pytest.raises(ValueError):
        sl.expand_inputs([str(tmp_path / "nope-*.json")])


def test_bad_json_file_reported(tmp_path: Path) -> None:
    report = sl.lint_paths([_write(tmp_path, "{not json")], SETTINGS)
    assert not report["ok"]
    assert report["files"][0]["findings"][0]["code"] == "bad-json"


def test_python_probe(tmp_path: Path) -> None:
    data = _spec(source_api=["json.loads"], target_api=["zz_no_such_module_ariadne.loads"],
                 rules=[{"match": r"\bjson\.loads\(", "replace": "x(", "note": "n"}])
    report = sl.lint_paths([_write(tmp_path, data)], SETTINGS, Path(sys.executable))
    assert report["modules"] == {"json": True, "zz_no_such_module_ariadne": False}
    found = report["files"][0]["findings"]
    assert any(f["code"] == "not-importable" and f["severity"] == "error" for f in found)
    with pytest.raises(ValueError):
        sl.probe_modules(tmp_path / "missing-python", ["json"], 5)


def test_secret_in_message_is_redacted(tmp_path: Path) -> None:
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    report = sl.lint_paths([_write(tmp_path, _spec(source_api=[f"x-{secret}"], target_api=["bar.x"]))], SETTINGS)
    assert secret not in json.dumps(report)


def test_cli_exit_codes_and_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = _write(tmp_path, _spec())
    assert main(["spec-lint", str(good)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["n_files"] == 1

    warn = _write(tmp_path, _spec(id="warn", description="short"), "warn.json")
    assert main(["spec-lint", str(warn)]) == 0
    capsys.readouterr()
    assert main(["spec-lint", str(warn), "--strict"]) == 1
    capsys.readouterr()

    bad = _write(tmp_path, _spec(id="bad", source_api=["not a symbol"]), "bad.json")
    assert main(["spec-lint", str(tmp_path / "*.json"), "--format", "text"]) == 1
    text = capsys.readouterr().out
    assert "bad-symbol" in text and str(bad.resolve()) in text and "3 file(s)" in text

    assert main(["spec-lint", str(tmp_path / "none-*.json")]) == 2


def test_non_string_rule_scope_is_a_finding_not_a_crash(tmp_path: Path) -> None:
    # Regression: {"scope": ["line"]} raised "unhashable type: 'list'" instead of a bad-scope finding.
    findings = sl.lint_data(_spec(rules=[{"scope": ["line"], "match": "a", "replace": "b"}]),
                            tmp_path / "foo-to-bar.json", sl.DEFAULTS)
    assert any(f.code == "bad-scope" for f in findings)
