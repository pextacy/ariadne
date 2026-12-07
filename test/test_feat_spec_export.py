"""Tests for spec-export: semgrep YAML, ruff/flake8 banned-api and grep pattern exports of a spec."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_export as se
from ariadne.features._spec_stats_cover import load_spec_file

BASE: dict[str, Any] = {
    "id": "a-to-b",
    "title": "Move from a to b",
    "description": "Replace a with b. The b API raises on errors. Review every call site by hand.",
    "source_api": ["a.get", "a.Session", "a.session", "a.weird", "a.text_type", "a.iteritems", "amod"],
    "target_api": ["b.get", "b.Client", "b.Client", "b.odd", "builtins.str", "builtins.dict.items", "bmod"],
    "rules": [
        {"scope": "line", "match": r"\ba\.get\(", "replace": "b.get(", "note": "a.get( -> b.get("},
        {"scope": "line", "match": r"\ba\.[Ss]ession\b", "replace": "b.Client", "note": "session"},
        {"scope": "line", "match": r"\ba\.text_type\b", "replace": "str", "note": "text"},
        {"scope": "line", "match": r"\ba\.iteritems\((\w+)\)", "replace": r"\1.items()", "note": "items"},
    ],
    "queries": ["a.get(url)"],
}


@pytest.fixture()
def spec_path(tmp_path: Path) -> Path:
    p = tmp_path / "a-to-b.json"
    p.write_text(json.dumps(BASE))
    return p


@pytest.fixture()
def spec(spec_path: Path) -> Any:
    return load_spec_file(spec_path)[0]


def _by_symbol(spec: Any) -> dict[str, dict[str, Any]]:
    return {e["symbol"]: e for e in se.entries(spec)}


def test_fix_only_for_one_to_one_covered_mappings(spec: Any) -> None:
    e = _by_symbol(spec)
    assert e["a.get"]["fix"] == "b.get"
    assert e["a.Session"]["fix"] == "b.Client"
    assert e["a.text_type"]["fix"] == "str"            # builtins.X -> X
    assert e["a.iteritems"]["fix"] is None              # builtins.dict.items is a method
    assert e["a.weird"]["fix"] is None and "review by hand" in e["a.weird"]["message"]
    assert e["amod"]["fix"] is None                     # bare module


def test_fix_text_rules() -> None:
    assert se.fix_text("a.x", ["b.x", "c.x"], True) is None
    assert se.fix_text("a.x", ["a.x"], True) is None
    assert se.fix_text("a.x", ["b.x"], False) is None
    assert se.fix_text("a.x", ["b.x"], True) == "b.x"


def test_symbol_targets_dedupes(spec: Any) -> None:
    t = se.symbol_targets(spec)
    assert list(t)[:3] == ["a.get", "a.Session", "a.session"] and t["a.Session"] == ["b.Client"]


def test_semgrep_yaml_structure(spec: Any) -> None:
    text, stats = se.export(spec, "semgrep")
    assert text.count("  - id: ") == 7 and "pattern: a.get\n" in text and "fix: b.get\n" in text
    assert "pattern-either:" in text and "pattern: import amod" in text and "amod.$ATTR" in text
    assert stats["with_fix"] == 4 and stats["manual_only"] == 2
    yaml = pytest.importorskip("yaml")
    rules = yaml.safe_load(text)["rules"]
    assert {r["id"] for r in rules} >= {"a-to-b.a-get", "a-to-b.a-session"}
    assert all(r["languages"] == ["python"] and r["severity"] == "WARNING" for r in rules)


def test_semgrep_severity(spec: Any) -> None:
    text, _ = se.export(spec, "semgrep", severity="ERROR")
    assert "severity: ERROR" in text and "severity: WARNING" not in text


def test_ruff_pyproject_is_valid_toml(spec: Any) -> None:
    text, _ = se.export(spec, "ruff-banned")
    data = tomllib.loads(text)
    banned = data["tool"]["ruff"]["lint"]["flake8-tidy-imports"]["banned-api"]
    assert banned["a.get"]["msg"].startswith("a.get is replaced by b.get") and "amod" in banned


def test_ruff_toml_flavor(spec: Any) -> None:
    text, _ = se.export(spec, "ruff-banned", flavor="ruff-toml")
    assert "a.Session" in tomllib.loads(text)["lint"]["flake8-tidy-imports"]["banned-api"]


def test_flake8_flavor(spec: Any) -> None:
    text, _ = se.export(spec, "ruff-banned", flavor="flake8")
    assert "[flake8]" in text and "banned-modules =" in text and "    a.get = a.get is replaced" in text


def test_grep_patterns_match_python_lines(spec: Any) -> None:
    pats = se.grep_patterns(se.entries(spec))
    assert len(pats) == len(set(pats))
    # POSIX classes -> Python equivalents to check the logic without grep
    py = [re.compile(p.replace("[:alnum:]", "a-zA-Z0-9").replace("[:space:]", r"\s")) for p in pats]

    def hit(line: str) -> bool:
        return any(rx.search(line) for rx in py)

    assert hit("r = a.get(url)") and hit("import amod") and hit("from a import get, Session")
    assert hit("  from amod import x") and not hit("r = b.get(url)") and not hit("x.a.getter()")
    assert not hit("aa.get(1)")


@pytest.mark.skipif(not Path("/usr/bin/grep").exists() and not shutil.which("grep"), reason="no grep")
def test_grep_file_works_with_real_grep(spec: Any, tmp_path: Path) -> None:
    text, _ = se.export(spec, "grep")
    pat = tmp_path / "p.grep"
    pat.write_text(text)
    src = tmp_path / "code.py"
    src.write_text("import amod\nr = a.get(u)\nx = b.get(u)\nfrom a import Session\n")
    grep = "/usr/bin/grep" if Path("/usr/bin/grep").exists() else shutil.which("grep")
    out = subprocess.run([str(grep), "-nE", "-f", str(pat), str(src)], capture_output=True, text=True, timeout=10)
    assert [ln.split(":", 1)[0] for ln in out.stdout.splitlines()] == ["1", "2", "4"]


def test_cli_stdout(spec_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-export", str(spec_path), "--format", "grep"]) == 0
    assert "a\\.get" in capsys.readouterr().out


def test_cli_out_receipt_and_force(spec_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "x" / "rules.yml"
    assert cli.main(["spec-export", str(spec_path), "--format", "semgrep", "--out", str(out)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["symbols"] == 7 and out.read_text().startswith("# semgrep rules")
    assert cli.main(["spec-export", str(spec_path), "--format", "semgrep", "--out", str(out)]) == 2
    assert cli.main(["spec-export", str(spec_path), "--format", "semgrep", "--out", str(out), "--force"]) == 0


def test_cli_refuses_overwriting_spec(spec_path: Path) -> None:
    assert cli.main(["spec-export", str(spec_path), "--format", "grep", "--out", str(spec_path), "--force"]) == 2
    assert json.loads(spec_path.read_text())["id"] == "a-to-b"


def test_cli_bad_spec(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert cli.main(["spec-export", str(bad), "--format", "grep"]) == 2
    assert cli.main(["spec-export", str(tmp_path / "missing.json"), "--format", "grep"]) == 2


def test_cli_config_flavor(spec_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-export", str(spec_path), "--format", "ruff-banned",
                     "--set", 'features.spec-export.flavor="flake8"']) == 0
    assert "[flake8]" in capsys.readouterr().out
    assert cli.main(["spec-export", str(spec_path), "--format", "ruff-banned",
                     "--set", 'features.spec-export.flavor="nope"']) == 2


def test_multiline_title_stays_in_the_comment(tmp_path: Path) -> None:
    # Regression: a title with a newline ended the "# title" comment and injected live YAML.
    p = tmp_path / "a-to-b.json"
    p.write_text(json.dumps({**BASE, "title": "Move\nrules: []\nx"}))
    text, _ = se.export(load_spec_file(p)[0], "semgrep")
    assert "\nrules: []" not in text and text.count("\nrules:") == 1
