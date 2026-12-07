"""Tests for the ``redos`` feature (ariadne/features/redos_audit.py + _redos_analyze.py)."""
from __future__ import annotations

import json
import re

import pytest

from ariadne.cli import main
from ariadne.features import _redos_analyze as ra
from ariadne.features import redos_audit as rd

from _support import make_repo_dir as make_repo


def kinds(pattern: str, flags: int = 0) -> list[str]:
    return [i.kind for i in ra.analyze(pattern, flags)]


@pytest.mark.parametrize("pattern", [r"(a+)+$", r"(\w+\s?)+$", r"^(\w+\s?)*$", r"([a-z]+-?)*\.com", r"(x+x+)+y",
                                     r"(\d+|\w+)*x", r"(?:a*)*b", r"((ab)*)+c"])
def test_nested_quantifier(pattern: str) -> None:
    assert "nested-quantifier" in kinds(pattern)


@pytest.mark.parametrize("pattern", [r"(a|aa)*b", r"(?:x|x)*y", r"(\w|\d\d)*y", r"(aa?)*b"])
def test_overlapping_alternation(pattern: str) -> None:
    assert kinds(pattern) == ["overlapping-alternation"]


@pytest.mark.parametrize("pattern", [r"\d+\d+x", r"\s*.*\s*=", r"\s+\s+$", r"[\w.]*\w*\("])
def test_polynomial(pattern: str) -> None:
    assert kinds(pattern) == ["polynomial"]


@pytest.mark.parametrize("pattern", [
    r"(\w+,)+x", r"(ab|ac)*", r"(a|ab)*c", r"(\w|\d)+$", r"^(?:\.[A-Za-z_]\w*|\[\d+\])*$",
    r"(?:\s*,\s*\w+)*\)", r"\brequests\.(get|post)\(", r"(?>a+)+", r"(a++)+", r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$",
    r"import\s+[^\n]+", r"\d+\d+", r"(?:[^\"\\]|\\.)*", r"[a-z]{1,8}(?:-[a-z]{1,8})*",
])
def test_safe_patterns(pattern: str) -> None:
    assert kinds(pattern) == []


def test_flags_change_character_sets() -> None:
    # without DOTALL '.' cannot match '\n', so the separator makes it safe
    assert kinds(r"(?:.+\n)+x") == []
    assert "nested-quantifier" in kinds(r"(?:.+\n)+x", re.DOTALL)
    assert kinds(r"(?:[a-z]+A)+!") == []
    assert "nested-quantifier" in kinds(r"(?:[a-z]+A)+!", re.IGNORECASE)


def test_bytes_and_invalid() -> None:
    assert kinds(rb"(a+)+$") == ["nested-quantifier"]
    with pytest.raises(re.error):
        ra.analyze("(unclosed")


def test_example_and_fail_char() -> None:
    parsed = ra.P.parse(r"ab[0-9]+c?(x|yz)")
    assert ra.example(parsed.data) == "ab0x"
    assert ra.fail_char(r"[^!]+") == "!"
    assert ra.fail_char(r"[!a-z]+") == "\x00"
    assert ra.fail_char(r"a+") == "!"


def test_issue_prefix_reaches_repeat() -> None:
    issue = ra.analyze(r"^key=(\w+\s?)+$")[0]
    assert issue.prefix == "key=" and issue.pump.isalnum()


def test_probe_confirms_exponential() -> None:
    issue = ra.analyze(r"^(a+)+$")[0]
    result = ra.probe(r"^(a+)+$", 0, issue, timeout_s=10.0, stop_s=0.05)
    assert result["confirmed"] is True
    assert result["timings"] and result["timings"][0][0] == 10


def test_probe_is_bounded_by_timeout() -> None:
    issue = ra.Issue("nested-quantifier", "exponential", "x", "a")
    result = ra.probe(r"(a+)+$", 0, issue, timeout_s=0.5, stop_s=100.0)
    assert result["status"] in ("timeout", "ok") and result["confirmed"] is True


def test_probe_safe_pattern_not_confirmed() -> None:
    issue = ra.Issue("polynomial", "polynomial", "x", "a")
    # anchored: unanchored ``a+b`` is itself quadratic under search() and sat right at stop_s (flaky)
    result = ra.probe(r"^a+b", 0, issue, timeout_s=10.0)
    assert result["confirmed"] is False and result["status"] == "ok"


SRC = '''\
import re
import re as regexp
from re import compile as rc

WORD = r"(\\w+\\s?)+$"
ok = re.compile(r"\\d+")
bad = re.compile(WORD)
alt = regexp.search(r"(a|aa)*b", text)
poly = rc(r"\\s*.*\\s*=", re.I)
sub = re.sub("(x+x+)+y", "", s)  # redos: ignore
dyn = re.compile(pattern)
broken = re.compile("(oops")
joined = re.match(r"(a+" + r")+$", s, flags=re.M | re.S)
'''


def test_python_patterns_extraction() -> None:
    items = rd.python_patterns(SRC, "m.py")
    assert [(i["line"], i["call"]) for i in items] == [
        (6, "re.compile"), (7, "re.compile"), (8, "re.search"), (9, "re.compile"), (10, "re.sub"),
        (12, "re.compile"), (13, "re.match")]
    assert items[3]["flags"] == re.I
    assert items[6]["pattern"] == "(a+)+$" and items[6]["flags"] == re.M | re.S


def test_cli_scans_repo(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"pkg/m.py": SRC, "pkg/broken.py": "def (:\n"})
    rc = main(["redos", "--repo", str(repo), "--min-severity", "info"])
    rep = json.loads(capsys.readouterr().out)
    got = sorted((f["line"], f["rule"]) for f in rep["findings"])
    assert got == [(7, "nested-quantifier"), (8, "overlapping-alternation"), (9, "polynomial"),
                   (12, "invalid-regex"), (13, "nested-quantifier")]
    assert rc == 1 and rep["suppressed"] == 2 and rep["patterns_checked"] == 7
    assert rep["errors"][0]["path"] == "pkg/broken.py"
    assert rep["findings"][0]["call"] == "re.compile" and rep["findings"][0]["source"] == "python"


def test_cli_specs_only(tmp_path, capsys) -> None:
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"id": "x", "rules": [{"scope": "line", "match": r"\bfoo\(", "replace": "bar("},
                                                     {"scope": "keep", "file_match": r"^(\w+\s?)+$"}]}, indent=1))
    rc = main(["redos", "--specs", str(spec)])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1 and rep["root"] is None and rep["patterns_checked"] == 2
    [f] = rep["findings"]
    assert f["call"] == "rules[1].file_match" and f["source"] == "spec" and f["line"] > 1


def test_cli_probe_raises_severity(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"m.py": "import re\nre.compile(r'^(\\w|\\d\\d)*y$')\n"})
    main(["redos", "--repo", str(repo), "--probe", "--probe-timeout", "10"])
    rep = json.loads(capsys.readouterr().out)
    [f] = rep["findings"]
    assert "probe" in f and rep["probed"] == 1
    assert (f["severity"] == "high") == f["probe"]["confirmed"]


def test_cli_max_probes_zero(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"m.py": "import re\nre.compile(r'(a+)+$')\n"})
    main(["redos", "--repo", str(repo), "--probe", "--max-probes", "0"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["probed"] == 0 and "probe" not in rep["findings"][0]


def test_bad_probe_timeout(tmp_path) -> None:
    repo = make_repo(tmp_path, {"m.py": "x = 1\n"})
    assert main(["redos", "--repo", str(repo), "--probe-timeout", "0"]) == 2


def test_skip_tests_and_text_format(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"tests/test_x.py": "import re\nre.compile(r'(a+)+$')\n"})
    assert main(["redos", "--repo", str(repo), "--skip-tests"]) == 0
    capsys.readouterr()
    main(["redos", "--repo", str(repo), "--format", "text"])
    out = capsys.readouterr().out
    assert "tests/test_x.py:2: high [nested-quantifier]" in out and "patterns checked: 1" in out


def test_no_execution_without_probe(tmp_path, monkeypatch) -> None:
    import subprocess

    def boom(*a, **k):  # pragma: no cover - must not be called
        raise AssertionError("subprocess used without --probe")

    monkeypatch.setattr(subprocess, "run", boom)
    repo = make_repo(tmp_path, {"m.py": "import re\nre.compile(r'(a+)+$')\n"})
    assert main(["redos", "--repo", str(repo)]) == 1


def test_fail_char_honours_inline_flags() -> None:
    # (?i) makes [a-z] consume "Z", so "Z" cannot be the failing character
    assert ra.fail_char("(?i)[a-z0-9!#~ @é\x00\n]+") != "Z"


def test_probe_timings_survive_a_cut_last_line() -> None:
    assert ra._last_timings("[[10, 0.1]]\n[[10, 0.1], [14,") == [[10, 0.1]]


def test_nan_probe_timeout_is_rejected(tmp_path) -> None:
    repo = make_repo(tmp_path, {"m.py": "x = 1\n"})
    assert main(["redos", "--repo", str(repo), "--probe-timeout", "nan"]) == 2


def test_debug_flag_does_not_pollute_json(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"m.py": "import re\nre.compile(r'(a+)+$', re.DEBUG)\n"})
    assert main(["redos", "--repo", str(repo)]) == 1
    assert json.loads(capsys.readouterr().out)["findings"][0]["rule"] == "nested-quantifier"


def test_suppression_uses_ast_line_numbers(tmp_path, capsys) -> None:
    # a form feed is a line break for str.splitlines but not for ast
    repo = make_repo(tmp_path, {"m.py": "import re\nx = 1  # \x0c\nre.compile(r'(a+)+$')  # redos: ignore\n"})
    assert main(["redos", "--repo", str(repo)]) == 0
    assert json.loads(capsys.readouterr().out)["suppressed"] == 1


def test_spec_with_non_list_rules_and_unicode_line(tmp_path, capsys) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"id": "x", "rules": 5}))
    assert main(["redos", "--specs", str(bad)]) == 0
    capsys.readouterr()
    spec = tmp_path / "u.json"
    spec.write_text(json.dumps({"id": "x", "description": "x",
                                "rules": [{"scope": "line", "match": "é(a+)+$", "replace": ""}]},
                               indent=1, ensure_ascii=False), encoding="utf-8")
    main(["redos", "--specs", str(spec)])
    [f] = json.loads(capsys.readouterr().out)["findings"]
    assert f["line"] == 7
