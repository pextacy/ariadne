"""Tests for the residue feature (ariadne/features/residue_scan.py + _residue_scan_ast.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import MigrationSpec
from ariadne.features import residue_scan as rs
from ariadne.features._residue_scan_ast import is_test_path, scan_source, string_path_entry

ENTRIES = sorted(["requests.get", "requests.post", "requests.Session", "requests.Response",
                  "requests.exceptions.Timeout", "requests.Timeout", "requests.exceptions.RequestException"])

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d", "source_api": ENTRIES,
        "target_api": ["httpx.get"]}

API = '''"""Client module; wraps requests.Session for pooling."""
import requests
from typing import Optional


def fetch(url: str, session: Optional[requests.Session] = None) -> requests.Response:
    # retry around requests.get when needed
    try:
        return requests.get(url)
    except requests.exceptions.Timeout:
        return (session or requests).post(url)
'''

TEST = '''from unittest.mock import patch
import requests


def test_fetch():
    with patch("pkg.api.requests.get") as m:
        requests.Session()
'''


def _kinds(refs) -> set[tuple[int, str]]:
    return {(r.line, r.kind) for r in refs}


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "api.py").write_text(API)
    (repo / "pkg" / "clean.py").write_text("import httpx\nhttpx.get('x')\n")
    (repo / "tests" / "test_api.py").write_text(TEST)
    (repo / ".venv").mkdir()
    (repo / ".venv" / "junk.py").write_text("import requests\nrequests.get('x')\n")
    return repo


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    return p


def _run(tmp_path: Path, sites: list[dict], repo: Path | None = None, spec: bool = False) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    if repo is not None:
        (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    if spec:
        (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": [], "planner": "offline-rules"}))
    return run


def _site(path: str, line: int, status: str, snippet: str = "", reason: str = "") -> dict:
    return {"id": f"{path}#{line}", "path": path, "line": line, "snippet": snippet, "status": status,
            "skip_reason": reason}


def test_scan_source_finds_every_reference_kind():
    refs = scan_source(API, "pkg/api.py", ENTRIES)
    kinds = _kinds(refs)
    assert (1, "docstring") in kinds
    assert (2, "import") in kinds
    assert (6, "annotation") in kinds
    assert (7, "comment") in kinds
    assert (9, "call") in kinds
    assert (10, "except") in kinds
    assert (11, "module-ref") in kinds
    by_line = {(r.line, r.kind): r for r in refs}
    assert by_line[(10, "except")].symbol == "requests.exceptions.Timeout"
    assert by_line[(9, "call")].category == "code"
    assert by_line[(7, "comment")].category == "comment"
    assert by_line[(1, "docstring")].category == "comment"


def test_scan_source_aliases_from_imports_and_string_annotations():
    src = ('import requests as rq\nfrom requests import Session as S, Timeout\n'
           'from requests.adapters import HTTPAdapter\n'
           'def f(x: "rq.Response") -> None:\n    S()\n    rq.get("u")\n    HTTPAdapter()\n'
           '    try:\n        pass\n    except (Timeout, ValueError):\n        pass\n')
    refs = scan_source(src, "pkg/m.py", ENTRIES)
    kinds = _kinds(refs)
    assert {(1, "import-alias"), (2, "import-alias"), (4, "annotation"), (5, "call"), (6, "call"),
            (10, "except")} <= kinds
    assert not any(r.line in (3, 7) for r in refs)  # requests.adapters is not in source_api


def test_scan_source_mock_patch_targets_and_strings_in_test_files():
    refs = scan_source(TEST, "tests/test_api.py", ENTRIES)
    by_kind = {r.kind: r for r in refs}
    assert by_kind["mock-patch-target"].symbol == "requests.get"
    assert by_kind["mock-patch-target"].category == "string"
    assert by_kind["call"].category == "test"
    obj = scan_source('import requests\nfrom unittest import mock\nmock.patch.object(requests, "post")\n'
                      'x = "see requests.get docs"\ny = "requests.Session"\n', "pkg/x.py", ENTRIES)
    assert {(3, "mock-patch-target"), (4, "string-mention"), (5, "string-path")} <= _kinds(obj)


def test_scan_source_ignores_unrelated_and_relative_imports():
    src = "from . import requests\nrequests.get('x')\nimport httpx\nhttpx.get('y')\n"
    assert scan_source(src, "pkg/m.py", ENTRIES) == []


def test_string_path_entry_and_test_path_helpers():
    roots = {"requests"}
    assert string_path_entry("pkg.api.requests.Session", ENTRIES, roots, patch=True) == "requests.Session"
    assert string_path_entry("pkg.api.requests", ENTRIES, roots, patch=True) == "requests"
    assert string_path_entry("pkg.api.requests", ENTRIES, roots, patch=False) is None
    assert string_path_entry("not a path", ENTRIES, roots, patch=True) is None
    assert is_test_path("tests/test_x.py") and is_test_path("pkg/x_test.py") and not is_test_path("pkg/x.py")


def test_build_report_separates_expected_from_unexpected(tmp_path):
    repo = _repo(tmp_path)
    sites = [
        _site("pkg/api.py", 2, "skipped", "import requests", "kept by rule"),
        _site("pkg/api.py", 9, "rolled_back", "requests.get(url)"),
        _site("pkg/api.py", 10, "applied", "except requests.exceptions.Timeout:"),
        _site("pkg/api.py", 40, "skipped", "        x = requests.get(other)"),  # no longer present
        _site("pyproject.toml", 3, "skipped", '"requests>=2"'),
    ]
    run = _run(tmp_path, sites)
    spec = MigrationSpec.from_dict(SPEC)
    rep = rs.build_report(repo.resolve(), spec, run, dict(rs.DEFAULTS))
    expected = {(r["line"], r["kind"]) for r in rep["expected"] if r["path"] == "pkg/api.py"}
    assert {(2, "import"), (9, "call")} <= expected
    unexpected = {(r["path"], r["line"], r["kind"]): r for r in rep["unexpected"]}
    applied = unexpected[("pkg/api.py", 10, "except")]
    assert "applied" in applied["reason"] and applied["fails"]
    assert unexpected[("pkg/api.py", 11, "module-ref")]["reason"].startswith("no site")
    assert not unexpected[("pkg/api.py", 7, "comment")]["fails"]
    assert [a["line"] for a in rep["absent_expected"]] == [40]   # the .toml site is not a python site
    assert not any(r["path"].startswith(".venv") for r in rep["unexpected"])
    assert rep["files_scanned"] == 3 and rep["ok"] is False
    assert rep["counts"]["by_category"]["test"] >= 1


def test_match_by_snippet_when_lines_shifted(tmp_path):
    repo = _repo(tmp_path)
    run = _run(tmp_path, [_site("pkg/api.py", 99, "skipped", "        return requests.get(url)")])
    rep = rs.build_report(repo.resolve(), MigrationSpec.from_dict(SPEC), run, dict(rs.DEFAULTS))
    hit = [r for r in rep["expected"] if r["line"] == 9]
    assert hit and hit[0]["match"] == "snippet" and hit[0]["site_line"] == 99


def test_clean_repo_is_ok_and_fail_on_filters(tmp_path):
    repo = tmp_path / "clean"
    repo.mkdir()
    (repo / "m.py").write_text('"""Uses httpx; formerly requests.get."""\nimport httpx\n')
    spec = MigrationSpec.from_dict(SPEC)
    rep = rs.build_report(repo, spec, None, dict(rs.DEFAULTS))
    assert rep["ok"] and rep["counts"]["unexpected"] == 1 and rep["unexpected"][0]["reason"] == "no run given"
    strict = rs.build_report(repo, spec, None, {**rs.DEFAULTS, "fail_on": ["comment"]})
    assert not strict["ok"]


def test_parse_errors_are_reported_not_raised(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "bad.py").write_text("def (:\n")
    (repo / "ok.py").write_text("import requests\nrequests.post('x')\n")
    rep = rs.build_report(repo, MigrationSpec.from_dict(SPEC), None, dict(rs.DEFAULTS))
    assert rep["parse_errors"][0]["path"] == "bad.py"
    assert rep["counts"]["unexpected_failing"] == 2


def test_secrets_in_source_lines_are_redacted(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    token = "sk-ant-api03-" + "A1b2C3d4E5f6G7h8I9j0" * 3
    (repo / "m.py").write_text(f"import requests\nrequests.get('u', headers={{'x': '{token}'}})\n")
    rep = rs.build_report(repo, MigrationSpec.from_dict(SPEC), None, dict(rs.DEFAULTS))
    assert token not in json.dumps(rep)


def test_cli_uses_run_for_repo_and_spec_and_exits_1(tmp_path, capsys):
    repo = _repo(tmp_path)
    run = _run(tmp_path, [_site("pkg/api.py", 2, "skipped", "import requests")], repo=repo, spec=True)
    out = tmp_path / "o" / "residue.json"
    code = main(["residue", "--run", str(run), "--out", str(out), "--max-items", "2"])
    printed = json.loads(capsys.readouterr().out)
    assert code == 1
    assert printed["spec"] == "requests-to-httpx" and printed["repo"] == str(repo.resolve())
    assert len(printed["unexpected"]) == 2 and printed["truncated"]
    assert json.loads(out.read_text())["counts"] == printed["counts"]


def test_cli_ok_when_all_residue_expected(tmp_path, capsys):
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "m.py").write_text("import requests\nrequests.get('u')\n")
    run = _run(tmp_path, [_site("m.py", 1, "skipped", "import requests"),
                          _site("m.py", 2, "failed", "requests.get('u')")])
    code = main(["residue", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--run", str(run)])
    rep = json.loads(capsys.readouterr().out)
    assert code == 0 and rep["ok"] and rep["counts"]["expected"] == 2
    code = main(["residue", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--run", str(run),
                 "--expect-status", "skipped"])
    assert code == 1 and json.loads(capsys.readouterr().out)["counts"]["unexpected"] == 1


@pytest.mark.parametrize("argv_tail, message", [
    (["--run", "nope"], "run dir not found"),
    ([], "no spec"),
])
def test_cli_bad_input_exits_2(tmp_path, capsys, argv_tail, message):
    argv = ["residue", "--repo", str(tmp_path)] + [str(tmp_path / a) if a == "nope" else a for a in argv_tail]
    assert main(argv) == 2
    assert message in capsys.readouterr().err


def test_cli_rejects_unknown_fail_on_category(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["residue", "--repo", str(tmp_path), "--spec", str(_spec(tmp_path)), "--fail-on", "code,bogus"])
    assert exc.value.code == 2


def test_cli_out_refuses_run_dir_and_tolerates_list_json(tmp_path):
    # regression: --out could overwrite RUN/sites.json; a report.json holding a list crashed
    repo = _repo(tmp_path)
    run = _run(tmp_path, [_site("pkg/api.py", 2, "skipped", "import requests")], repo=repo, spec=True)
    before = (run / "sites.json").read_text()
    assert main(["residue", "--run", str(run), "--out", str(run / "sites.json")]) == 2
    assert (run / "sites.json").read_text() == before
    (run / "sites.json").unlink()
    (run / "report.json").write_text("[1]")
    assert main(["residue", "--run", str(run)]) == 2
