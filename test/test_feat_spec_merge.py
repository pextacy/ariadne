"""Tests for spec-merge: composite specs with dedupe, conflicts and provenance."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_merge as sm
from ariadne.pipeline import load_spec

SIX: dict[str, Any] = {
    "id": "six-mini",
    "title": "Drop six",
    "description": "Remove six shims. Review text_type uses.",
    "source_api": ["six.text_type", "six.moves.range"],
    "target_api": ["builtins.str", "builtins.range"],
    "rules": [{"scope": "line", "match": r"\bsix\.text_type\b", "replace": "str", "note": "text_type"},
              {"scope": "keep", "file_match": "^# legacy", "note": "legacy file"}],
    "queries": ["six.text_type", "import six"],
}
MOCK: dict[str, Any] = {
    "id": "mock-mini",
    "title": "Use unittest.mock",
    "description": "Replace the mock backport.",
    "source_api": ["mock.patch", "six.moves.range"],
    "target_api": ["unittest.mock.patch", "builtins.range"],
    "rules": [{"scope": "line", "match": r"\bsix\.text_type\b", "replace": "str", "note": "same rule, other note"},
              {"scope": "import", "match": r"^import mock$", "replace": "from unittest import mock", "note": "m"}],
    "queries": ["import mock", "import six"],
}


def _write(root: Path, data: dict[str, Any]) -> Path:
    p = root / f"{data['id']}.json"
    p.write_text(json.dumps(data))
    return p


def _inputs(tmp_path: Path, *specs: dict[str, Any]) -> list[sm.Input]:
    return sm.load_inputs([_write(tmp_path, s) for s in specs])


def test_merge_dedupes_pairs_rules_and_queries(tmp_path: Path) -> None:
    spec, m = sm.merge(_inputs(tmp_path, SIX, MOCK), new_id="py3", title=None, prefer=None)
    assert spec["source_api"] == ["six.text_type", "six.moves.range", "mock.patch"]
    assert spec["target_api"] == ["builtins.str", "builtins.range", "unittest.mock.patch"]
    assert m.deduped == {"pairs": 1, "rules": 1, "queries": 1}
    assert len(spec["rules"]) == 3 and spec["rules"][0]["note"] == "[six-mini] text_type"
    assert spec["queries"] == ["six.text_type", "import six", "import mock"]
    assert m.pair_from["six.moves.range"] == ["six-mini", "mock-mini"]
    assert m.rule_from[0] == ["six-mini", "mock-mini"]
    assert spec["title"] == "Composite: Drop six + Use unittest.mock"


def test_description_keeps_provenance_and_every_input(tmp_path: Path) -> None:
    spec, _ = sm.merge(_inputs(tmp_path, SIX, MOCK), new_id="py3", title="T", prefer=None)
    desc = spec["description"]
    assert "six-mini (Drop six, six-mini.json)" in desc and "mock-mini (Use unittest.mock" in desc
    assert "[six-mini] Remove six shims. Review text_type uses." in desc
    assert "[mock-mini] Replace the mock backport." in desc


def test_pair_conflict_unresolved_then_prefer(tmp_path: Path) -> None:
    other = {**MOCK, "id": "mock-other", "target_api": ["unittest.mock.patch", "range"]}
    inputs = _inputs(tmp_path, SIX, other)
    _, m = sm.merge(inputs, new_id="py3", title=None, prefer=None)
    assert [c["kind"] for c in m.conflicts] == ["pair"] and m.conflicts[0]["winner"] is None
    first, _ = sm.merge(inputs, new_id="py3", title=None, prefer="first")
    last, ml = sm.merge(inputs, new_id="py3", title=None, prefer="last")
    assert first["target_api"][1] == "builtins.range"
    assert last["target_api"][1] == "range" and ml.conflicts[0]["winner"] == "mock-other"


def test_rule_conflict_same_match_other_replace(tmp_path: Path) -> None:
    other = {**MOCK, "id": "mock-rule", "rules": [{"scope": "line", "match": r"\bsix\.text_type\b",
                                                   "replace": "builtins.str", "note": "qualified"}]}
    inputs = _inputs(tmp_path, SIX, other)
    _, m = sm.merge(inputs, new_id="x", title=None, prefer=None)
    assert m.conflicts[0]["kind"] == "rule" and m.conflicts[0]["key"]["match"] == r"\bsix\.text_type\b"
    last, _ = sm.merge(inputs, new_id="x", title=None, prefer="last")
    assert last["rules"][0]["replace"] == "builtins.str" and last["rules"][0]["note"] == "[mock-rule] qualified"


def test_bad_inputs_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least two"):
        sm.load_inputs([_write(tmp_path, SIX)])
    with pytest.raises(ValueError, match="more than once"):
        sm.load_inputs([_write(tmp_path, SIX), _write(tmp_path, SIX)])
    lopsided = {**MOCK, "id": "lop", "target_api": ["unittest.mock.patch"]}
    with pytest.raises(ValueError, match="index-aligned"):
        sm.load_inputs([_write(tmp_path, SIX), _write(tmp_path, lopsided)])
    inputs = _inputs(tmp_path, SIX, MOCK)
    with pytest.raises(ValueError, match="equals an input id"):
        sm.merge(inputs, new_id="six-mini", title=None, prefer=None)
    with pytest.raises(ValueError, match="must match"):
        sm.merge(inputs, new_id="../evil", title=None, prefer=None)


def test_default_id_fits_the_id_pattern(tmp_path: Path) -> None:
    long_a = {**SIX, "id": "a" * 40}
    long_b = {**MOCK, "id": "b" * 40}
    new_id = sm.default_id(_inputs(tmp_path, long_a, long_b))
    assert len(new_id) <= 64 and new_id.startswith("merged-aaa") and not new_id.endswith("-")


def test_cli_writes_loadable_spec(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out" / "py3.json"
    rc = cli.main(["spec-merge", str(_write(tmp_path, SIX)), str(_write(tmp_path, MOCK)), "--out", str(out),
                   "--id", "py3-cleanup"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["written"] == str(out) and report["n_pairs"] == 3
    spec = load_spec(out)
    assert spec.id == "py3-cleanup" and len(spec.rules) == 3
    assert report["provenance"]["rules"][0]["specs"] == ["six-mini", "mock-mini"]
    assert cli.main(["spec-lint", str(out)]) == 0


def test_cli_refuses_overwrite_without_force(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "merged.json"
    out.write_text("{}")
    args = ["spec-merge", str(_write(tmp_path, SIX)), str(_write(tmp_path, MOCK)), "--out", str(out)]
    assert cli.main(args) == 2
    assert "--force" in capsys.readouterr().err and out.read_text() == "{}"
    assert cli.main(args + ["--force"]) == 0
    assert load_spec(out).id == "merged-six-mini-mock-mini"


def test_cli_conflict_exit_1_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    other = {**MOCK, "id": "mock-other", "target_api": ["unittest.mock.patch", "range"]}
    out = tmp_path / "merged.json"
    rc = cli.main(["spec-merge", str(_write(tmp_path, SIX)), str(_write(tmp_path, other)), "--out", str(out)])
    assert rc == 1 and not out.exists()
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["n_unresolved"] == 1 and report["written"] is None
    assert cli.main(["spec-merge", str(_write(tmp_path, SIX)), str(_write(tmp_path, other)), "--out", str(out),
                     "--prefer", "first"]) == 0
    assert load_spec(out).target_api[1] == "builtins.range"


def test_merge_real_specs_from_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = Path(__file__).resolve().parents[1] / "specs"
    out = tmp_path / "real.json"
    rc = cli.main(["spec-merge", str(root / "six-removal.json"), str(root / "mock-to-unittest-mock.json"),
                   "--out", str(out)])
    assert rc == 0, capsys.readouterr().out
    spec = load_spec(out)
    assert len(spec.source_api) == len(spec.target_api) and len(set(spec.source_api)) == len(spec.source_api)


def test_write_spec_leaves_existing_out_alone_when_spec_does_not_load(tmp_path: Path) -> None:
    # Regression: the merged spec was written first and validated afterwards, so --force replaced a
    # good file with one that load_spec rejects.
    out = tmp_path / "merged.json"
    out.write_text('{"keep": true}\n')
    with pytest.raises(Exception):
        sm.write_spec({"id": "bad id!", "title": "t", "description": "d", "source_api": ["a"],
                       "target_api": ["b"]}, out, force=True)
    assert out.read_text() == '{"keep": true}\n' and [p.name for p in tmp_path.iterdir()] == ["merged.json"]
