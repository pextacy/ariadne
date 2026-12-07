"""Tests for spec-fmt: canonical formatting of spec JSON files (check / dry-run / write)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_fmt as sf

BASE: dict[str, Any] = {
    "id": "a-to-b",
    "title": "Move from a to b",
    "description": "Replace a with b. The b API raises on errors. Review every call site by hand.",
    "source_api": ["a.get", "a.post", "a.Session"],
    "target_api": ["b.get", "b.post", "b.Client"],
    "rules": [
        {"scope": "line", "match": r"\ba\.(get|post)\(", "replace": r"b.\1(", "note": "verbs"},
        {"scope": "line", "match": r"\ba\.Session\b", "replace": "b.Client", "note": "session"},
        {"scope": "keep", "file_match": "import legacy", "note": "legacy"},
    ],
    "queries": ["a.get(url)", "import a"],
}


def _canon_text(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _write(tmp_path: Path, text: str, name: str = "a-to-b") -> Path:
    p = tmp_path / f"{name}.json"
    p.write_text(text, encoding="utf-8")
    return p


def _messy() -> dict[str, Any]:
    d = copy.deepcopy(BASE)
    d["source_api"].append("a.get")
    d["target_api"].append("b.get")
    d["rules"].append({"note": "verbs", "replace": r"b.\1(", "match": r"\ba\.(get|post)\(", "scope": "line"})
    d["queries"].append(" import a ")
    return {"queries": d["queries"], "rules": d["rules"], "zzz": 1, **{k: v for k, v in d.items()
                                                                        if k not in ("queries", "rules")}}


def test_canonical_file_is_untouched(tmp_path: Path) -> None:
    res = sf.format_file(_write(tmp_path, _canon_text(BASE)))
    assert res.canonical and res.error is None and res.changes == [] and sf.diff(res) == ""


def test_key_order_dedupe_and_trailing_newline(tmp_path: Path) -> None:
    res = sf.format_file(_write(tmp_path, json.dumps(_messy())))
    assert not res.canonical and res.error is None
    data = json.loads(res.formatted)
    assert list(data) == ["id", "title", "description", "source_api", "target_api", "rules", "queries", "zzz"]
    assert data["source_api"] == BASE["source_api"] and data["target_api"] == BASE["target_api"]
    assert len(data["rules"]) == 3 and data["queries"] == ["a.get(url)", "import a"]
    assert res.formatted.endswith("}\n") and '\n  "id"' in res.formatted
    joined = " ".join(res.changes)
    assert "duplicate pair" in joined and "duplicate rule" in joined and "duplicate query" in joined


def test_rule_keys_reordered() -> None:
    data, changes = sf.canonical_data({**BASE, "rules": [{"note": "n", "replace": "y", "match": "x", "scope": "line"}]})
    assert list(data["rules"][0]) == ["scope", "match", "replace", "note"]
    assert "reordered rule keys" in changes


def test_pairs_with_same_source_different_target_are_kept() -> None:
    changes: list[str] = []
    s, t = sf.dedupe_pairs(["a.x", "a.x"], ["b.x", "b.y"], changes)
    assert s == ["a.x", "a.x"] and t == ["b.x", "b.y"] and changes == []


def test_misaligned_pairs_left_alone() -> None:
    changes: list[str] = []
    s, t = sf.dedupe_pairs(["a.x", "a.x", "a.y"], ["b.x", "b.x"], changes)
    assert s == ["a.x", "a.x", "a.y"] and t == ["b.x", "b.x"] and "differ in length" in changes[0]


def test_non_idempotent_duplicate_rule_is_kept() -> None:
    rule = {"scope": "line", "match": "x", "replace": "xx", "note": "grow"}
    changes: list[str] = []
    out = sf.dedupe_rules([rule, dict(rule)], changes)
    assert len(out) == 2 and "not idempotent" in changes[0]


def test_whitespace_only_change_reported(tmp_path: Path) -> None:
    res = sf.format_file(_write(tmp_path, json.dumps(BASE, indent=4)))
    assert not res.canonical and res.changes == ["whitespace/indentation/escaping"]


def test_unicode_kept_unescaped(tmp_path: Path) -> None:
    data = {**BASE, "title": "Move from a to b — naïve"}
    res = sf.format_file(_write(tmp_path, json.dumps(data)))  # json.dumps escapes it to \u2014
    assert "— naïve" in res.formatted and not res.canonical


def test_semantics_preserved_check(tmp_path: Path) -> None:
    res = sf.format_file(_write(tmp_path, json.dumps(_messy())))
    before = sf._load_text(json.dumps(_messy()), "x.json")
    after = sf._load_text(res.formatted, "x.json")
    assert sf.semantic_view(before) == sf.semantic_view(after)


def test_invalid_json_and_invalid_spec_are_errors(tmp_path: Path) -> None:
    assert "not valid JSON" in (sf.format_file(_write(tmp_path, "{nope", "bad")).error or "")
    missing = {k: v for k, v in BASE.items() if k != "title"}
    assert "title" in (sf.format_file(_write(tmp_path, json.dumps(missing), "missing")).error or "")


def test_cli_check_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = _write(tmp_path, _canon_text(BASE), "good")
    assert cli.main(["spec-fmt", str(good), "--check"]) == 0
    bad = _write(tmp_path, json.dumps(_messy()), "messy")
    capsys.readouterr()
    assert cli.main(["spec-fmt", str(bad), "--check"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("---") and "(formatted)" in out
    assert bad.read_text() == json.dumps(_messy())  # --check never writes


def test_cli_dry_run_does_not_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = _write(tmp_path, json.dumps(_messy()))
    assert cli.main(["spec-fmt", str(p)]) == 0
    assert "@@" in capsys.readouterr().out and p.read_text() == json.dumps(_messy())


def test_cli_write_rewrites_in_place_and_is_stable(tmp_path: Path) -> None:
    p = _write(tmp_path, json.dumps(_messy()))
    assert cli.main(["spec-fmt", str(p), "--write"]) == 0
    assert json.loads(p.read_text())["source_api"] == BASE["source_api"]
    assert not list(tmp_path.glob(".*.tmp"))
    assert cli.main(["spec-fmt", str(p), "--check"]) == 0  # idempotent


def test_cli_json_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(tmp_path, _canon_text(BASE), "good")
    _write(tmp_path, json.dumps(_messy()), "messy")
    assert cli.main(["spec-fmt", str(tmp_path), "--format", "json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["n_files"] == 2 and rep["n_reformat"] == 1 and rep["mode"] == "dry-run"
    assert {f["canonical"] for f in rep["files"]} == {True, False}


def test_cli_error_file_exits_2_but_others_processed(tmp_path: Path) -> None:
    _write(tmp_path, "{nope", "bad")
    messy = _write(tmp_path, json.dumps(_messy()), "messy")
    assert cli.main(["spec-fmt", str(tmp_path), "--write"]) == 2
    assert json.loads(messy.read_text())["queries"] == ["a.get(url)", "import a"]


def test_cli_check_and_write_conflict(tmp_path: Path) -> None:
    p = _write(tmp_path, _canon_text(BASE))
    assert cli.main(["spec-fmt", str(p), "--check", "--write"]) == 2


def test_cli_no_inputs_match(tmp_path: Path) -> None:
    assert cli.main(["spec-fmt", str(tmp_path / "nothing*.json")]) == 2


def test_write_atomic_keeps_mode_and_symlink(tmp_path: Path) -> None:
    # Regression: --write replaced files with a mkstemp 0600 copy and turned symlinks into regular files.
    import os

    real = tmp_path / "real.json"
    real.write_text("{}\n")
    os.chmod(real, 0o644)
    link = tmp_path / "link.json"
    link.symlink_to(real)
    sf.write_atomic(link,'{"a": 1}\n')
    assert link.is_symlink() and real.read_text() == '{"a": 1}\n'
    assert real.stat().st_mode & 0o777 == 0o644
