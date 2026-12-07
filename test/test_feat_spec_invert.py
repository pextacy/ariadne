"""Tests for spec-invert: reverse spec generation (pairs, rule inversion, ambiguity reporting)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_invert as si
from ariadne.features._spec_invert_regex import Ambiguous, invert, template_parts, tokenize
from ariadne.features._spec_stats_cover import load_spec_file
from ariadne.pipeline import load_spec

BASE: dict[str, Any] = {
    "id": "a-to-b",
    "title": "Move from a to b",
    "description": "Replace a with b. The b API raises on errors. Review every call site by hand.",
    "source_api": ["a.get", "a.post", "a.Session", "a.session", "a.lonely"],
    "target_api": ["b.get", "b.post", "b.Client", "b.Client"],
    "rules": [
        {"scope": "keep", "file_match": "import legacy", "note": "legacy stays on a"},
        {"scope": "line", "match": r"\ba\.(get|post)\(", "replace": r"b.\1(", "note": "verbs"},
        {"scope": "line", "match": r"\ba\.[Ss]ession\b", "replace": "b.Client", "note": "session"},
        {"scope": "import", "match": r"^(\s*)import\s+a\b(?!\.)", "replace": r"\1import b", "note": "import"},
        {"scope": "line", "match": r"\ba\.Old\b", "replace": "b.New", "note": "old"},
        {"scope": "line", "match": r"\ba\.Older\b", "replace": "b.New", "note": "older"},
        {"scope": "file", "file_match": "tests?/", "match": r"@a\.fixture\b", "replace": "@b.fixture", "note": "fx"},
        {"scope": "line", "match": r"\ba\.dup\b", "replace": "b.dup\nb.extra", "note": "multi"},
    ],
    "queries": ["a.get call with params", "import a"],
}


@pytest.fixture()
def spec_path(tmp_path: Path) -> Path:
    p = tmp_path / "a-to-b.json"
    p.write_text(json.dumps(BASE))
    return p


@pytest.fixture()
def built(spec_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    return si.build_inverse(load_spec_file(spec_path)[0])


def _apply(rule_list: list[dict[str, Any]], text: str) -> str:
    for r in rule_list:
        if r.get("scope") != "keep":
            text = re.sub(r["match"], r["replace"], text, flags=re.MULTILINE)
    return text


def test_tokenize_literals_groups_and_edges() -> None:
    toks = tokenize(r"\ba\.(get|post)\(")
    assert [t.kind for t in toks] == ["zw", "lit", "group", "lit"] and toks[1].text == "a." and toks[2].number == 1


def test_template_parts_refs_and_escapes() -> None:
    assert template_parts(r"x\1y\g<2>\\", {}) == [("lit", "x"), ("ref", 1), ("lit", "y"), ("ref", 2), ("lit", "\\")]
    assert template_parts(r"\g<name>", {"name": 3}) == [("ref", 3)]


def test_invert_alternation_group_round_trips() -> None:
    inv = invert(r"\ba\.(get|post)\(", r"b.\1(")
    assert inv.match == r"\bb\.(get|post)\(" and inv.verified is True
    assert re.sub(inv.match, inv.replace, "b.post(x)") == "a.post(x)"


def test_invert_whitespace_is_normalized() -> None:
    inv = invert(r"^(\s*)import\s+a\b(?!\.)", r"\1import b")
    assert inv.verified and any("whitespace" in n for n in inv.notes)
    assert re.sub(inv.match, inv.replace, "    import b", flags=re.M) == "    import a"


@pytest.mark.parametrize("match,replace,why", [
    (r"\ba\.[Ss]ession\b", "b.Client", "character class"),
    (r"\ba\.(?:x\.)?Y\b", "b.Y", "optional"),
    (r"\ba\.dup\b", "b.dup\nb.extra", "several lines"),
    (r"\ba\.(\w+)\((\w+)\)", r"b.\1()", "dropped"),
    (r"\ba\.(\w+)\b", r"\1.\1", "more than once"),
    (r"(['\"])a\1", "b", "backreference"),
    (r"\bsix\.text_type\b", "str", "existed before"),
    (r"(?<![\w.])a\.a\.(?=[A-Za-z_])", "a.", "pre-exists"),
    (r"\ba\.u\(('[^']*')\)", r"\1", "too generic"),
    (r"x|y", "z", "alternation"),
    (r"\ba\.remove\(\)", "", "empty"),
    (r"\A(?![\s\S]*import zz)foo\b", "barbaz", "context lookaround"),
])
def test_ambiguous_constructs(match: str, replace: str, why: str) -> None:
    with pytest.raises(Ambiguous, match=why):
        invert(match, replace)


def test_pairs_swapped_many_to_one_and_unpaired(built: tuple[dict[str, Any], dict[str, Any]]) -> None:
    inv, rep = built
    assert inv["source_api"] == ["b.get", "b.post", "b.Client"]
    assert inv["target_api"] == ["a.get", "a.post", "a.Session"]
    assert rep["pairs"]["many_to_one"] == [{"target": "b.Client", "sources": ["a.Session", "a.session"],
                                            "chosen": "a.Session"}]
    assert rep["pairs"]["unpaired"] == [{"index": 4, "source": "a.lonely", "target": None}]
    assert rep["complete"] is False


def test_rules_inverted_reversed_and_reported(built: tuple[dict[str, Any], dict[str, Any]]) -> None:
    inv, rep = built
    rules = inv["rules"]
    assert rules[0]["scope"] == "keep" and rules[0]["note"].startswith("kept from a-to-b")
    notes = [r["note"] for r in rules[1:]]
    assert notes == ["inverse of a-to-b rules[6]: fx", "inverse of a-to-b rules[3]: import",
                     "inverse of a-to-b rules[1]: verbs"]
    assert rules[1]["file_match"] == "tests?/"
    failed = {f["rule"]: f["reason"] for f in rep["rules"]["not_invertible"]}
    assert set(failed) == {2, 4, 5, 7}
    assert "many-to-one" in failed[4] and "many-to-one" in failed[5] and "several lines" in failed[7]


def test_inverse_rules_undo_forward_rewrites(built: tuple[dict[str, Any], dict[str, Any]]) -> None:
    inv, _ = built
    original = "import a\nr = a.get(u)\nq = a.post(u)\n"
    forward = _apply(BASE["rules"], original)
    assert forward == "import b\nr = b.get(u)\nq = b.post(u)\n"
    assert _apply(inv["rules"], forward) == original


def test_metadata_and_queries(built: tuple[dict[str, Any], dict[str, Any]]) -> None:
    inv, rep = built
    assert inv["id"] == "a-to-b-inverse" == rep["inverse_id"] and inv["title"].startswith("Rollback:")
    assert "b call with params" not in inv["queries"][0] and inv["queries"][0] == "b.get call with params"
    assert "import b" in inv["queries"] and "Forward description: Replace a with b." in inv["description"]
    si.validate(inv)


def test_inverse_id_too_long() -> None:
    with pytest.raises(ValueError):
        si.inverse_id("x" * 60)


def test_cli_stdout_spec_loads(spec_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-invert", str(spec_path)]) == 0
    out = tmp_path / "check.json"
    out.write_text(capsys.readouterr().out)
    assert load_spec(out).id == "a-to-b-inverse"


def test_cli_report_and_md(spec_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-invert", str(spec_path), "--format", "report"]) == 0
    assert json.loads(capsys.readouterr().out)["rules"]["inverted"] == 3
    assert cli.main(["spec-invert", str(spec_path), "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert "### Many-to-one pairs" in md and "### Rules not inverted" in md


def test_cli_out_force_and_input_protection(spec_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out" / "inv.json"
    assert cli.main(["spec-invert", str(spec_path), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["out"] == str(out.resolve())
    assert load_spec(out).source_api[0] == "b.get"
    assert cli.main(["spec-invert", str(spec_path), "--out", str(out)]) == 2
    assert cli.main(["spec-invert", str(spec_path), "--out", str(out), "--force"]) == 0
    assert cli.main(["spec-invert", str(spec_path), "--out", str(spec_path), "--force"]) == 2
    assert json.loads(spec_path.read_text())["id"] == "a-to-b"


def test_cli_strict(spec_path: Path, tmp_path: Path) -> None:
    assert cli.main(["spec-invert", str(spec_path), "--strict", "--format", "report"]) == 1
    clean = {**BASE, "source_api": ["a.get"], "target_api": ["b.get"], "rules": [BASE["rules"][1]]}
    p = tmp_path / "clean.json"
    p.write_text(json.dumps(clean))
    assert cli.main(["spec-invert", str(p), "--strict", "--format", "report"]) == 0


def test_cli_bad_input(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("[]")
    assert cli.main(["spec-invert", str(bad)]) == 2
    assert cli.main(["spec-invert", str(tmp_path / "missing.json")]) == 2
