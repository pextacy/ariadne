"""Tests for the typing-audit feature (ariadne/features/typing_audit.py + _typing_audit_common.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

from ariadne.cli import main
from ariadne.core.types import MigrationSpec
from ariadne.features import typing_audit as ta
from ariadne.features._typing_audit_common import target_map

from _support import run_cli_json as _run

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.Session", "requests.Response"],
        "target_api": ["httpx.get", "httpx.Client", "httpx.Response"]}

API = '''import requests
from typing import Optional


def typed(url: str, timeout: float = 1.0) -> requests.Response:
    return requests.get(url, timeout=timeout)


def untyped(url, session):
    return session.get(url)


class Client:
    session: "requests.Session"

    def __init__(self, session: Optional[requests.Session] = None):
        self.session = session

    def fetch(self, url: str, *args, **kwargs):
        return requests.get(url, *args, **kwargs)

    @staticmethod
    def build(x):
        return x
'''


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "api.py").write_text(API)
    (repo / "pkg" / "full.py").write_text("def f(a: int) -> int:\n    return a\n")
    (repo / "tests" / "test_x.py").write_text("def test_a(x):\n    pass\n")
    return repo


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    return p


def _func(src: str) -> ast.FunctionDef:
    return ast.parse(src).body[0]  # type: ignore[return-value]


def test_measure_function_counts_slots():
    m = ta.measure_function(_func("def f(a: int, b, *c, d: str = '', **e) -> None: pass"), False)
    assert (m["params"], m["params_annotated"], m["missing_params"]) == (5, 2, ["b", "c", "e"])
    assert m["return_annotated"] and not m["missing_return"]
    m = ta.measure_function(_func("def __init__(self, a: int): pass"), True)
    assert m["params"] == 1 and not m["needs_return"] and not m["missing_return"]
    m = ta.measure_function(_func("@staticmethod\ndef s(x): pass"), True)
    assert m["params"] == 1 and m["missing_return"]


def test_pct_edge_cases():
    assert ta.pct(0, 0) == 100.0
    assert ta.pct(1, 3) == 33.3


def test_target_map_pairs_and_rule_fallback():
    spec = MigrationSpec(id="x", title="t", description="d", source_api=["a.Foo", "a.Bar"], target_api=["b.Foo"],
                         rules=[{"scope": "line", "match": r"\ba\.Foo\b", "replace": "b.NewFoo"}])
    assert target_map(spec) == {"a.Foo": "b.NewFoo", "a.Bar": None}
    assert target_map(MigrationSpec.from_dict(SPEC))["requests.Session"] == "httpx.Client"


def test_report_summary_and_ordering(tmp_path, capsys):
    rc, rep = _run(["typing-audit", "--repo", str(_repo(tmp_path))], capsys)
    assert rc == 0
    assert rep["summary"]["functions"] == 6
    assert rep["files_scanned"] == 2                     # test file skipped by default
    assert rep["modules"][0]["path"] == "pkg/api.py"     # least covered first
    names = [f["function"] for f in rep["functions"]]
    assert names[0] == "untyped"                         # most missing slots first
    assert "typed" not in names and "f" not in names
    assert rep["source_types"] == [] and rep["site_functions"] is None


def test_source_types_with_targets(tmp_path, capsys):
    _, rep = _run(["typing-audit", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path))], capsys)
    found = {(t["owner"], t["position"], t["source"], t["target"]) for t in rep["source_types"]}
    assert ("typed", "return", "requests.Response", "httpx.Response") in found
    assert ("Client.__init__", "param:session", "requests.Session", "httpx.Client") in found
    assert ("<variable>", "variable:session", "requests.Session", "httpx.Client") in found   # string annotation
    assert rep["source_types_by_symbol"]["requests.Session"]["count"] == 2


def test_site_functions_listed_first(tmp_path, capsys):
    repo = _repo(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps([{"id": "s", "path": "pkg/api.py", "line": 20, "snippet": "x"}]))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    _, rep = _run(["typing-audit", "--run", str(run)], capsys)
    assert [p["function"] for p in rep["priority"]] == ["Client.fetch"]
    assert rep["functions"][0]["function"] == "Client.fetch"
    assert rep["functions"][0]["site_lines"] == [20]
    assert rep["site_functions"]["lacking_hints"] == 1
    assert rep["spec"] == "requests-to-httpx"


def test_fail_under_and_include_tests(tmp_path, capsys):
    repo = _repo(tmp_path)
    rc, rep = _run(["typing-audit", "--repo", str(repo), "--fail-under", "95"], capsys)
    assert rc == 1 and not rep["ok"]
    rc, rep = _run(["typing-audit", "--repo", str(repo), "--fail-under", "10", "--include-tests"], capsys)
    assert rc == 0 and rep["files_scanned"] == 3


def test_out_file_and_bad_input(tmp_path, capsys):
    repo = _repo(tmp_path)
    out = tmp_path / "o" / "r.json"
    rc, rep = _run(["typing-audit", "--repo", str(repo), "--out", str(out)], capsys)
    assert rc == 0 and json.loads(out.read_text())["summary"] == rep["summary"]
    assert main(["typing-audit", "--repo", str(tmp_path / "nope")]) == 2
    assert main(["typing-audit", "--repo", str(repo), "--spec", str(tmp_path / "nope.json")]) == 2
    assert main(["typing-audit", "--repo", str(repo), "--max-items", "0"]) == 2
