"""Tests for the usage feature (ariadne/features/api_usage.py + _api_usage_scan.py)."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from ariadne.cli import main
from ariadne.features import api_usage as au
from ariadne.features._api_usage_scan import scan_usage

ENTRIES = sorted(["requests.get", "requests.Session", "requests.Response", "requests.exceptions.Timeout",
                  "requests.HTTPError", "requests.delete"])

SRC = '''import requests
from requests import Session as S
from requests.exceptions import Timeout


class MySession(requests.Session):
    pass


def fetch(url: str) -> requests.Response:
    s = S()
    try:
        r = requests.get(url) or requests.get(url + "/b")
    except (Timeout, requests.HTTPError):
        raise
    if isinstance(r, (requests.Response, int)):
        return r
    callback = requests.get
    return s.get(url)
'''


def _kinds(uses) -> dict[tuple[str, str], int]:
    out: dict[tuple[str, str], int] = {}
    for u in uses:
        out[(u.symbol, u.kind)] = out.get((u.symbol, u.kind), 0) + 1
    return out


def test_scan_classifies_kinds():
    k = _kinds(scan_usage(SRC, "pkg/m.py", ENTRIES))
    assert k[("requests.Session", "import")] == 1 and k[("requests.exceptions.Timeout", "import")] == 1
    assert k[("requests.Session", "subclass")] == 1
    assert k[("requests.Response", "annotation")] == 1
    assert k[("requests.Session", "call")] == 1          # S() through the alias
    assert k[("requests.get", "call")] == 2              # two calls on one line
    assert k[("requests.exceptions.Timeout", "except")] == 1 and k[("requests.HTTPError", "except")] == 1
    assert k[("requests.Response", "isinstance")] == 1
    assert k[("requests.get", "attribute")] == 1         # passed as a value
    assert ("requests.delete", "call") not in k


def test_scan_ignores_unrelated_and_relative():
    src = "from . import requests\nimport httpx\nhttpx.get('u')\nrequests.get('u')\n"
    assert scan_usage(src, "a.py", ENTRIES) == []


def test_shadowed_isinstance_is_a_plain_call():
    src = "from requests import get as isinstance\nisinstance(1, 2)\n"
    k = _kinds(scan_usage(src, "a.py", ENTRIES))
    assert k[("requests.get", "call")] == 1 and ("requests.get", "isinstance") not in k


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "m.py").write_text(SRC)
    (repo / "tests" / "test_m.py").write_text("import requests\n\ndef test_x():\n    requests.get('u')\n")
    (repo / "setup.py").write_text("import requests\nrequests.get('x')\n")
    (repo / "pkg" / "broken.py").write_text("def (:\n")
    return repo


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps({"id": "req", "title": "t", "description": "d", "source_api": ENTRIES,
                             "target_api": ["httpx.get"]}))
    return p


def test_summary_packages_top_files_never_used(tmp_path):
    from ariadne.pipeline import load_spec

    report = au.build_report(_repo(tmp_path), load_spec(_spec(tmp_path)), dict(au.DEFAULTS))
    assert report["never_used"] == ["requests.delete"]
    assert set(report["packages"]) == {"pkg", "tests", au.ROOT_PACKAGE}
    get = next(s for s in report["symbols"] if s["symbol"] == "requests.get")
    assert get["total"] == 5 and get["packages"] == {"<root>": 1, "pkg": 3, "tests": 1} and get["n_files"] == 3
    assert report["top_files"][0]["path"] == "pkg/m.py" and report["top_files"][0]["n_symbols"] == 5
    assert report["parse_errors"][0]["path"] == "pkg/broken.py"
    assert report["n_used_symbols"] == len(ENTRIES) - 1


def test_import_only_symbols(tmp_path):
    from ariadne.core.types import MigrationSpec

    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "a.py").write_text("from requests import Session\n")
    spec = MigrationSpec(id="x", title="t", description="d", source_api=["requests.Session"], target_api=[])
    report = au.build_report(repo, spec, dict(au.DEFAULTS))
    assert report["import_only"] == ["requests.Session"] and report["never_used"] == []


def test_cli_json(tmp_path, capsys):
    assert main(["usage", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path)), "--top", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["spec"] == "req" and len(out["top_files"]) == 1 and out["by_kind"]["call"] >= 4


def test_cli_csv_symbols_and_files(tmp_path, capsys):
    repo, spec = _repo(tmp_path), _spec(tmp_path)
    assert main(["usage", "--repo", str(repo), "--spec", str(spec), "--format", "csv"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert {r["symbol"] for r in rows} == set(ENTRIES)
    assert next(r for r in rows if r["symbol"] == "requests.delete")["total"] == "0"
    out_file = tmp_path / "o" / "u.csv"
    assert main(["usage", "--repo", str(repo), "--spec", str(spec), "--format", "csv", "--csv-rows", "files",
                 "--out", str(out_file)]) == 0
    text = capsys.readouterr().out
    rows = list(csv.DictReader(io.StringIO(text)))
    assert ("requests.get", "tests/test_m.py", "tests") in {(r["symbol"], r["path"], r["package"]) for r in rows}
    assert out_file.read_text() == text


def test_cli_markdown_from_run(tmp_path, capsys):
    repo = _repo(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    spec = json.loads(_spec(tmp_path).read_text())
    (run / "plan.json").write_text(json.dumps({"spec": spec, "batches": []}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    assert main(["usage", "--run", str(run), "--format", "md"]) == 0
    text = capsys.readouterr().out
    assert "# source_api usage: req" in text and "## Never used" in text and "`requests.delete`" in text


def test_cli_bad_input(tmp_path, capsys):
    assert main(["usage", "--repo", str(tmp_path)]) == 2
    assert "no spec" in capsys.readouterr().err
    assert main(["usage", "--repo", str(tmp_path / "missing"), "--spec", str(_spec(tmp_path))]) == 2
    assert main(["usage", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path)), "--top", "-1"]) == 2
