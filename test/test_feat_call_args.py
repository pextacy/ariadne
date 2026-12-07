"""Tests for the call-args feature (ariadne/features/call_args.py)."""
from __future__ import annotations

import json
from pathlib import Path

from ariadne.cli import main
from ariadne.features import call_args as ca

from _support import run_cli_json as _run

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.post", "requests.request", "requests.Session"],
        "target_api": ["httpx.get", "httpx.post", "httpx.request", "httpx.Client"]}

API = '''import requests
import requests as rq
from requests import post


def a(url, session=None, **kw):
    requests.get(url, timeout=5, allow_redirects=False)
    rq.get(url, params={"a": 1}, timeout=None)
    post(url, json={}, timeout=5)
    (session or requests).get(url, allow_redirects=True, verify=False)
    requests.get(url, **kw)
    requests.request("GET", url, *kw)
    s = requests.Session()
    s.get(url)
'''


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "api.py").write_text(API)
    (repo / "tests" / "test_api.py").write_text("import requests\nrequests.get('u', hooks={})\n")
    return repo


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    return p


def _kmap(tmp_path: Path, data: object) -> Path:
    p = tmp_path / "kmap.json"
    p.write_text(json.dumps(data))
    return p


def test_stats_per_symbol(tmp_path, capsys):
    rc, rep = _run(["call-args", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path))], capsys)
    assert rc == 0 and rep["ok"]
    get = rep["symbols"]["requests.get"]
    assert get["calls"] == 5 and get["files"] == 2                      # alias, (x or requests), test file
    assert get["kwargs"] == {"timeout": 2, "allow_redirects": 2, "params": 1, "verify": 1, "hooks": 1}
    assert get["literal_values"]["allow_redirects"] == {"False": 1, "True": 1}
    assert get["literal_values"]["timeout"] == {"5": 1, "None": 1}
    assert get["double_star_kwargs"] == 1 and get["positional_arity"] == {"1": 5}
    assert rep["symbols"]["requests.post"]["kwargs"] == {"json": 1, "timeout": 1}
    req = rep["symbols"]["requests.request"]
    assert req["star_args"] == 1 and req["positional_arity"] == {"2": 1}
    assert rep["symbols"]["requests.Session"]["calls"] == 1             # s.get is not a source_api call


def test_symbols_never_called_and_filter(tmp_path, capsys):
    _, rep = _run(["call-args", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path)),
                   "--symbol", "requests.post"], capsys)
    assert list(rep["symbols"]) == ["requests.post"] and rep["n_calls"] == 1
    assert rep["symbols_never_called"] == []


def test_no_tests_flag(tmp_path, capsys):
    _, rep = _run(["call-args", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path)), "--no-tests"],
                  capsys)
    assert rep["symbols"]["requests.get"]["calls"] == 4 and "hooks" not in rep["symbols"]["requests.get"]["kwargs"]


def test_kwarg_map_findings(tmp_path, capsys):
    kmap = _kmap(tmp_path, {"*": {"allow_redirects": "follow_redirects"}, "requests.get": {"hooks": None}})
    rc, rep = _run(["call-args", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path)),
                    "--kwarg-map", str(kmap)], capsys)
    assert rc == 1 and not rep["ok"]
    assert rep["findings_by_action"] == {"rename": 2, "unchecked-splat": 1, "unsupported": 1}
    renames = [f for f in rep["findings"] if f["action"] == "rename"]
    assert {(f["path"], f["line"], f["new"]) for f in renames} == {("pkg/api.py", 7, "follow_redirects"),
                                                                    ("pkg/api.py", 10, "follow_redirects")}
    unsupported = next(f for f in rep["findings"] if f["action"] == "unsupported")
    assert unsupported["path"] == "tests/test_api.py" and unsupported["kwarg"] == "hooks"


def test_check_kwargs_ignores_unmapped_symbols():
    use = ca.CallUse("p.py", 1, "requests.post", 1, False, {"allow_redirects": "False"}, True, "x")
    assert ca.check_kwargs([use], {"requests.get": {"allow_redirects": "follow_redirects"}}) == []


def test_load_kwarg_map_validation(tmp_path):
    for bad in ([1, 2], {"requests.get": {"a": 1}}, {"requests.get": "x"}):
        try:
            ca.load_kwarg_map(_kmap(tmp_path, bad))
        except ValueError as e:
            assert "kwarg map" in str(e)
        else:
            raise AssertionError(f"accepted {bad!r}")
    (tmp_path / "broken.json").write_text("{")
    assert main(["call-args", "--repo", str(tmp_path), "--spec", str(_spec(tmp_path)),
                 "--kwarg-map", str(tmp_path / "broken.json")]) == 2


def test_secrets_in_literals_are_redacted(tmp_path, capsys):
    repo = tmp_path / "r"
    repo.mkdir()
    token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    (repo / "m.py").write_text(f"import requests\nrequests.get('u', headers='{token}')\n")
    _, rep = _run(["call-args", "--repo", str(repo), "--spec", str(_spec(tmp_path))], capsys)
    assert token not in json.dumps(rep)


def test_bad_input(tmp_path):
    repo = _repo(tmp_path)
    assert main(["call-args", "--repo", str(repo)]) == 2
    assert main(["call-args", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--symbol", "requests.nope"]) == 2
    assert main(["call-args", "--repo", str(repo), "--spec", str(_spec(tmp_path)),
                 "--kwarg-map", str(tmp_path / "missing.json")]) == 2


def test_call_text_matches_ast_line_despite_form_feed(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.py").write_text("import requests\x0c\nX = 'a b'\nrequests.get('u', timeout=1)\n", encoding="utf-8")
    rc, rep = _run(["call-args", "--repo", str(repo), "--spec", str(_spec(tmp_path))], capsys)
    assert rc == 0 and rep["calls"][0]["line"] == 3
    assert rep["calls"][0]["text"] == "requests.get('u', timeout=1)"
