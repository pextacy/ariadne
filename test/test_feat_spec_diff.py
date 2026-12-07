"""Tests for spec-diff: semantic comparison of two MigrationSpec files."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_diff as sd

BASE: dict[str, Any] = {
    "id": "a-to-b",
    "title": "Move from a to b",
    "description": "Replace a with b. The b API raises on errors. Review every call site by hand.",
    "source_api": ["a.get", "a.post", "a.Session"],
    "target_api": ["b.get", "b.post", "b.Client"],
    "rules": [
        {"scope": "line", "match": r"\ba\.(get|post)\(", "replace": r"b.\1(", "note": "verbs"},
        {"scope": "line", "match": r"\ba\.Session\b", "replace": "b.Client", "note": "session"},
        {"scope": "import", "match": r"^import a$", "replace": "import b", "note": "import"},
    ],
    "queries": ["a.get(url)", "import a"],
}


def _write(tmp_path: Path, name: str, data: dict[str, Any]) -> Path:
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(data))
    return p


def _variant(**changes: Any) -> dict[str, Any]:
    d = copy.deepcopy(BASE)
    d.update(changes)
    return d


def test_identical_specs_have_no_changes() -> None:
    d = sd.diff_specs(BASE, copy.deepcopy(BASE))
    assert d["identical"] is True and d["n_changes"] == 0
    assert d["rules"]["reordered"] is False


def test_pairs_added_removed_and_changed() -> None:
    new = _variant(source_api=["a.get", "a.Session", "a.put"], target_api=["b.get", "b.AsyncClient", "b.put"])
    p = sd.diff_specs(BASE, new)["pairs"]
    assert p["added"] == [{"source": "a.put", "target": "b.put"}]
    assert p["removed"] == [{"source": "a.post", "target": "b.post"}]
    assert p["changed"] == [{"source": "a.Session", "old": ["b.Client"], "new": ["b.AsyncClient"]}]
    assert p["unpaired"] == {}


def test_reordering_pairs_is_not_a_change_but_misalignment_is() -> None:
    reordered = _variant(source_api=list(reversed(BASE["source_api"])), target_api=list(reversed(BASE["target_api"])))
    assert sd.diff_specs(BASE, reordered)["identical"]
    lopsided = _variant(target_api=BASE["target_api"] + ["b.extra"])
    p = sd.diff_specs(BASE, lopsided)["pairs"]
    assert p["unpaired"]["new"]["target_api"] == ["b.extra"]
    assert not sd.diff_specs(BASE, lopsided)["identical"]


def test_rules_changed_added_removed_and_reordered() -> None:
    rules = copy.deepcopy(BASE["rules"])
    rules[0]["note"] = "verbs renamed"
    rules[0]["replace"] = r"bb.\1("
    rules = [rules[1], rules[0]] + [{"scope": "file", "file_match": r"\.py$", "match": "x", "replace": "y"}]
    r = sd.diff_specs(BASE, _variant(rules=rules))["rules"]
    assert [x["rule"]["scope"] for x in r["added"]] == ["file"]
    assert [x["rule"]["note"] for x in r["removed"]] == ["import"]
    assert len(r["changed"]) == 1
    assert set(r["changed"][0]["fields"]) == {"note", "replace"}
    assert r["reordered"] is True


def test_duplicate_rules_are_paired_in_order() -> None:
    dup = copy.deepcopy(BASE["rules"][1])
    one = _variant(rules=BASE["rules"] + [dup])
    r = sd.diff_rules(BASE["rules"], one["rules"])
    assert len(r["added"]) == 1 and not r["removed"] and not r["changed"]
    r_back = sd.diff_rules(one["rules"], BASE["rules"])
    assert len(r_back["removed"]) == 1 and r_back["removed"][0]["index"] == 3


def test_description_rewrap_ignored_and_sentence_diff_shown() -> None:
    rewrapped = _variant(description=BASE["description"].replace(" ", "\n  ", 3))
    assert sd.diff_specs(BASE, rewrapped)["description"]["changed"] is False
    edited = _variant(description=BASE["description"].replace("raises on errors", "never raises"))
    desc = sd.diff_specs(BASE, edited)["description"]
    assert desc["changed"] is True
    assert "-The b API raises on errors." in desc["diff"]
    assert "+The b API never raises." in desc["diff"]


def test_sentences_keep_abbreviations_together() -> None:
    assert sd.sentences("Use a column (e.g. SQLAlchemy) here. Then (2) check it.") == [
        "Use a column (e.g. SQLAlchemy) here.", "Then (2) check it."]


def test_queries_and_metadata() -> None:
    new = _variant(title="New title", queries=["import a", "a.Session()"], owner="team-x")
    d = sd.diff_specs(BASE, new)
    assert d["queries"]["added"] == ["a.Session()"] and d["queries"]["removed"] == ["a.get(url)"]
    assert d["metadata"]["title"] == {"old": "Move from a to b", "new": "New title"}
    assert d["metadata"]["owner"] == {"old": None, "new": "team-x"}


def test_cli_json_and_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = _write(tmp_path, "a", BASE)
    b = _write(tmp_path, "b", _variant(queries=["import a"]))
    assert cli.main(["spec-diff", str(a), str(b)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["queries"]["removed"] == ["a.get(url)"] and out["n_changes"] == 1
    assert cli.main(["spec-diff", str(a), str(b), "--exit-code"]) == 1
    capsys.readouterr()
    assert cli.main(["spec-diff", str(a), str(a), "--exit-code"]) == 0


def test_cli_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = _write(tmp_path, "a", BASE)
    b = _write(tmp_path, "b", _variant(source_api=["a.get", "a.post", "a.Session"],
                                       target_api=["b.get", "b.post", "b.AsyncClient"]))
    assert cli.main(["spec-diff", str(a), str(b), "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("# Spec diff: a-to-b -> a-to-b")
    assert "| changed | `a.Session` | `b.Client` | `b.AsyncClient` |" in md
    assert cli.main(["spec-diff", str(a), str(a), "--format", "md"]) == 0
    assert "semantically identical" in capsys.readouterr().out


def test_cli_bad_spec_is_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = _write(tmp_path, "a", BASE)
    broken = _write(tmp_path, "broken", {"id": "x"})
    assert cli.main(["spec-diff", str(a), str(broken)]) == 2
    assert "missing required field" in capsys.readouterr().err
    assert cli.main(["spec-diff", str(a), str(tmp_path / "nope.json")]) == 2


def test_secret_in_description_is_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    key = "AKIA" + "ABCDEFGHIJ234567"
    a = _write(tmp_path, "a", BASE)
    b = _write(tmp_path, "b", _variant(description=BASE["description"] + f" Use key {key} in staging."))
    assert cli.main(["spec-diff", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert key not in out and "[REDACTED]" in out
