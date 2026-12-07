"""Tests for spec-test: before/after cases run through the offline planner's rule engine."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.core.types import MigrationSpec
from ariadne.features import spec_test as st

SPEC: dict[str, Any] = {
    "id": "req-mini",
    "title": "requests to httpx (mini)",
    "description": "Replace requests with httpx for module-level calls.",
    "source_api": ["requests.get", "requests.Session"],
    "target_api": ["httpx.get", "httpx.Client"],
    "rules": [
        {"scope": "keep", "file_match": r"^import zeep", "note": "zeep needs requests"},
        {"scope": "line", "match": r"\brequests\.get\(", "replace": "httpx.get(", "note": "get"},
        {"scope": "line", "match": r"\brequests\.Session\b", "replace": "httpx.Client", "note": "session"},
        {"scope": "line", "match": r"\ballow_redirects=", "replace": "follow_redirects=", "note": "redirects"},
        {"scope": "import", "match": r"^(\s*)import requests$", "replace": r"\1import httpx", "note": "import"},
        {"scope": "file", "file_match": r"(^|/)test_[^/]*\.py$", "match": r"^import responses$",
         "replace": "import respx", "note": "mocks"},
    ],
    "queries": ["requests.get("],
}

MD_CASES = '''
# Cases for req-mini

## module call
```python before path=app/client.py
import requests


def fetch(url):
    return requests.get(url, allow_redirects=False)
```
```python after
import httpx


def fetch(url):
    return httpx.get(url, follow_redirects=False)
```

## session in a test file
```before path=tests/test_client.py
import requests
import responses

s = requests.Session()
```
```after
import httpx
import respx

s = httpx.Client()
```

## zeep file stays
```before
import zeep
import requests

c = requests.get(u)
```
```after
import zeep
import requests

c = requests.get(u)
```
'''


def _spec(tmp_path: Path, data: dict[str, Any] | None = None) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(data or SPEC))
    return p


def _cases(tmp_path: Path, text: str, name: str = "cases.md") -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def test_markdown_parsing_names_paths_and_dedent() -> None:
    cases = st.parse_markdown_cases(MD_CASES)
    assert [c.name for c in cases] == ["module call", "session in a test file", "zeep file stays"]
    assert [c.path for c in cases] == ["app/client.py", "tests/test_client.py", "case.py"]
    assert cases[0].before.startswith("import requests") and cases[0].after.endswith("follow_redirects=False)")


@pytest.mark.parametrize("text,msg", [
    ("```before\nx\n```\n", "no 'after'"),
    ("```after\nx\n```\n", "without a preceding"),
    ("```before\nx\n```\n```before\ny\n```\n```after\nz\n```\n", "no 'after'"),
])
def test_markdown_unpaired_blocks_rejected(text: str, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        st.parse_markdown_cases(text)


def test_json_cases_and_validation() -> None:
    cases = st.parse_json_cases({"cases": [{"before": "  x = 1\n", "after": "  x = 2\n", "name": "n"}]})
    assert cases[0].before == "x = 1" and cases[0].name == "n" and cases[0].path == "case.py"
    with pytest.raises(ValueError, match="must be strings"):
        st.parse_json_cases([{"before": "x"}])
    with pytest.raises(ValueError, match="stay inside"):
        st.parse_json_cases([{"before": "x", "after": "x", "path": "../escape.py"}])
    with pytest.raises(ValueError, match="list of"):
        st.parse_json_cases("nope")


@pytest.mark.parametrize("engine", st.ENGINES)
def test_all_markdown_cases_pass_with_both_engines(engine: str) -> None:
    spec = MigrationSpec.from_dict(SPEC)
    report = st.run_cases(spec, st.parse_markdown_cases(MD_CASES), engine)
    assert report["n_failed"] == 0, report["results"]
    kept = {r["name"]: r["kept"] for r in report["results"]}
    assert kept == {"module call": False, "session in a test file": False, "zeep file stays": True}


def test_rules_engine_tracks_fired_rules_and_coverage() -> None:
    spec = MigrationSpec.from_dict(SPEC)
    report = st.run_cases(spec, st.parse_markdown_cases(MD_CASES)[:1], "rules")
    assert report["results"][0]["rules_fired"] == [1, 3, 4]
    unmatched = {u["index"] for u in report["coverage"]["unmatched"]}
    assert unmatched == {0, 2, 5}


def test_planner_engine_adds_target_import_like_a_real_run() -> None:
    spec = MigrationSpec.from_dict(SPEC)
    case = st.Case("no import rewrite", "from requests import Session\n\nr = requests.get(u)",
                   "from requests import Session\nimport httpx\n\nr = httpx.get(u)")
    planner = st.run_cases(spec, [case], "planner")["results"][0]
    rules = st.run_cases(spec, [case], "rules")["results"][0]
    assert planner["passed"] is True
    assert rules["passed"] is False and "+r = httpx.get(u)" not in rules["diff"]  # rules alone add no import


def test_failing_case_reports_diff(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cases = _cases(tmp_path, json.dumps([{"name": "wrong", "before": "requests.get(u)", "after": "requests.get(u)"}]),
                   "cases.json")
    assert cli.main(["spec-test", str(_spec(tmp_path)), str(cases)]) == 1
    out = json.loads(capsys.readouterr().out)
    res = out["results"][0]
    assert out["ok"] is False and res["passed"] is False and res["negative"] is True
    assert "-requests.get(u)" in res["diff"] and "+httpx.get(u)" in res["diff"]


def test_cli_pass_and_self_coverage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec, cases = _spec(tmp_path), _cases(tmp_path, MD_CASES)
    assert cli.main(["spec-test", str(spec), str(cases)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["n_passed"] == 3 and out["coverage"]["n_matched"] == 6
    assert cli.main(["spec-test", str(spec), str(cases), "--self"]) == 0
    capsys.readouterr()
    uncovered = {**SPEC, "rules": SPEC["rules"] + [{"scope": "line", "match": r"\bnever_used\(", "replace": "x(",
                                                   "note": "dead rule"}]}
    assert cli.main(["spec-test", str(_spec(tmp_path, uncovered)), str(cases), "--self", "--format", "text"]) == 1
    text = capsys.readouterr().out
    assert "3/3 case(s) passed" in text and "rule #6 [line] matched no case: dead rule" in text


def test_cli_bad_inputs_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = _spec(tmp_path)
    assert cli.main(["spec-test", str(spec), str(tmp_path / "missing.md")]) == 2
    assert cli.main(["spec-test", str(spec), str(_cases(tmp_path, "no fences here"))]) == 2
    bad_rule = {**SPEC, "rules": [{"scope": "line", "match": "(", "replace": "x"}]}
    assert cli.main(["spec-test", str(_spec(tmp_path, bad_rule)), str(_cases(tmp_path, MD_CASES))]) == 2
    assert "invalid regex" in capsys.readouterr().err


def test_real_pack_spec_with_markdown_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = Path(__file__).resolve().parents[1] / "specs"
    cases = _cases(tmp_path, '''
## utcnow
```python before
from datetime import datetime

x = datetime.utcnow()
```
```python after
from datetime import datetime, timezone

x = datetime.now(timezone.utc)
```
''')
    assert cli.main(["spec-test", str(root / "datetime-utcnow.json"), str(cases)]) == 0
    assert json.loads(capsys.readouterr().out)["n_passed"] == 1
