"""Tests for the exceptions feature (ariadne/features/exception_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

from ariadne.cli import main

SOURCE = ["requests.get", "requests.Timeout", "requests.exceptions.Timeout", "requests.ConnectionError",
          "requests.HTTPError", "requests.exceptions.SSLError"]
TARGET = ["httpx.get", "httpx.TimeoutException", "httpx.TimeoutException", "httpx.ConnectError",
          "httpx.HTTPStatusError", ""]
SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d", "source_api": SOURCE, "target_api": TARGET}

API = '''import requests
from requests.exceptions import SSLError
import httpx


def fetch(url):
    try:
        return requests.get(url)
    except (requests.Timeout, requests.exceptions.Timeout):
        raise
    except requests.exceptions.Timeout:
        return None
    except SSLError:
        return None


def mixed(url):
    try:
        return requests.get(url)
    except (httpx.TimeoutException, requests.Timeout):
        return None


def swallow(url):
    try:
        requests.get(url)
    except Exception:
        pass


def bare(url):
    try:
        requests.get(url)
    except:
        return None


def unrelated():
    try:
        int("x")
    except Exception:
        pass
    try:
        int("y")
    except:
        pass


def check(e):
    if isinstance(e, (requests.ConnectionError, requests.HTTPError)):
        raise requests.HTTPError("boom")
    return isinstance(e, requests.Session)
'''

TEST = '''import pytest
import requests


def test_timeout():
    with pytest.raises(requests.Timeout):
        pass
'''


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "api.py").write_text(API)
    (repo / "tests" / "test_api.py").write_text(TEST)
    return repo


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    return p


def _audit(tmp_path: Path, capsys, *extra: str) -> tuple[int, dict]:
    rc = main(["exceptions", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path)), *extra])
    return rc, json.loads(capsys.readouterr().out)


def _issues(rep: dict, kind: str) -> list[dict]:
    return [i for i in rep["issues"] if i["kind"] == kind]


def test_uses_are_mapped_to_targets(tmp_path, capsys):
    rc, rep = _audit(tmp_path, capsys)
    assert rc == 1
    assert rep["mapping"]["requests.Timeout"]["target"] == "httpx.TimeoutException"
    assert rep["mapping"]["requests.Timeout"]["kinds"] == {"except": 2, "pytest.raises": 1}
    assert rep["mapping"]["requests.HTTPError"]["kinds"] == {"isinstance": 1, "raise": 1}
    assert rep["counts"]["by_kind"]["except"] == 5
    assert "requests.Session" not in rep["mapping"]          # not an exception, not in spec


def test_unmapped_exception(tmp_path, capsys):
    _, rep = _audit(tmp_path, capsys)
    unmapped = _issues(rep, "unmapped")
    assert [(i["source"], i["line"], i["severity"]) for i in unmapped] == [("requests.exceptions.SSLError", 13, "high")]
    assert rep["issues"][0]["severity"] == "high"            # most severe first


def test_duplicate_tuple_after_migration(tmp_path, capsys):
    _, rep = _audit(tmp_path, capsys)
    dups = _issues(rep, "duplicate-after-migration")
    assert {(i["line"], i["target"]) for i in dups} == {(9, "httpx.TimeoutException"), (20, "httpx.TimeoutException")}
    assert dups[0]["members"] == ["requests.Timeout", "requests.exceptions.Timeout"]


def test_shadowed_handler_after_migration(tmp_path, capsys):
    _, rep = _audit(tmp_path, capsys)
    shadowed = _issues(rep, "shadowed-after-migration")
    assert [(i["line"], i["source"]) for i in shadowed] == [(11, "requests.exceptions.Timeout")]
    assert "line 9" in shadowed[0]["message"]


def test_bare_and_swallowing_handlers(tmp_path, capsys):
    _, rep = _audit(tmp_path, capsys)
    assert [(i["line"], i["severity"]) for i in _issues(rep, "broad-swallow")] == [(27, "medium")]
    bare = {i["line"]: i["severity"] for i in _issues(rep, "bare-except")}
    assert bare == {34: "high", 45: "low"}                   # around a source call vs elsewhere


def test_run_sites_count_as_source_calls(tmp_path, capsys):
    repo = tmp_path / "r2"
    repo.mkdir()
    (repo / "m.py").write_text("def f(c):\n    try:\n        c.go()\n    except Exception:\n        pass\n")
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps([{"id": "s", "path": "m.py", "line": 3, "snippet": "c.go()"}]))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    rc = main(["exceptions", "--run", str(run)])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1 and [i["kind"] for i in rep["issues"]] == ["broad-swallow"]


def test_fail_on_threshold(tmp_path, capsys):
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "m.py").write_text("def f():\n    try:\n        pass\n    except:\n        pass\n")
    rc = main(["exceptions", "--repo", str(clean), "--spec", str(_spec(tmp_path))])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and rep["ok"] and rep["counts"]["issues"] == 1     # low bare-except below medium
    rc = main(["exceptions", "--repo", str(clean), "--spec", str(_spec(tmp_path)), "--fail-on", "low"])
    capsys.readouterr()
    assert rc == 1


def test_bad_input(tmp_path):
    repo = _repo(tmp_path)
    assert main(["exceptions", "--repo", str(repo)]) == 2                       # no spec
    assert main(["exceptions", "--repo", str(repo), "--spec", str(tmp_path / "x.json")]) == 2
    assert main(["exceptions", "--repo", str(repo), "--spec", str(_spec(tmp_path)),
                 "--set", 'features.exceptions.fail_on="nope"']) == 2
