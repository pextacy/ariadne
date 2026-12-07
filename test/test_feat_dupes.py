"""Tests for the dupes feature (ariadne/features/dupes.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ariadne.cli import main
from ariadne.features import dupes as dp

from _support import run_cli_json as _run

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d",
        "source_api": ["requests.get"], "target_api": ["httpx.get"]}

A = '''import requests


def fetch_user(user_id, session=None):
    """Fetch a user."""
    url = f"https://api.example.com/users/{user_id}"
    resp = requests.get(url, timeout=10, headers={"Accept": "application/json"})
    if resp.status_code != 200:
        raise RuntimeError("bad status %s" % resp.status_code)
    data = resp.json()
    return {"id": data["id"], "name": data.get("name"), "email": data.get("email")}


def unrelated(xs):
    total = 0
    for x in xs:
        if x % 2:
            total += x * 3
        else:
            total -= x
    return sorted(set(xs))[: total or 1]
'''

B = '''import requests


class Client:
    def fetch_account(self, account_id):
        endpoint = f"https://api.example.com/accounts/{account_id}"
        response = requests.get(endpoint, timeout=30, headers={"Accept": "text/json"})
        if response.status_code != 200:
            raise RuntimeError("unexpected %s" % response.status_code)
        payload = response.json()
        return {"id": payload["id"], "name": payload.get("name"), "email": payload.get("email")}
'''


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "a.py").write_text(A)
    (repo / "pkg" / "b.py").write_text(B)
    (repo / "tests" / "test_a.py").write_text(A.replace("fetch_user", "test_fetch"))
    return repo


def test_normalized_tokens_abstract_locals_and_literals():
    toks = dp.normalized_tokens("def f(a):\n    b = a + 1\n    return g(b, 'x', f'{a}')\n", {"a", "b"})
    assert toks == ["def", "f", "(", "V", ")", ":", "V", "=", "V", "+", "NUM", "return", "g", "(", "V", ",",
                    "STR", ",", "STR", ")"]


def test_shingles_and_jaccard():
    s1, s2 = dp.shingles(list("abcdef"), 3), dp.shingles(list("abcdeg"), 3)
    assert len(s1) == 4 and dp.jaccard(s1, s2) == 0.6
    assert dp.shingles(["a"], 3) and dp.shingles([], 3) == set()
    assert dp.jaccard(set(), set()) == 0.0


def test_minhash_estimates_similarity():
    a = set(range(1000))
    b = set(range(100, 1100))
    sig = dp.minhash([a, b, set()], 256, seed=1)
    assert sig.shape == (3, 256) and sig.dtype == np.uint64
    est = float((sig[0] == sig[1]).mean())
    assert abs(est - dp.jaccard(a, b)) < 0.1
    assert dp.lsh_pairs(sig, 32) >= {(0, 1)}


def test_finds_renamed_copy(tmp_path, capsys):
    rc, rep = _run(["dupes", "--repo", str(_repo(tmp_path)), "--threshold", "0.6", "--min-tokens", "20"], capsys)
    assert rc == 0 and rep["n_groups"] == 1
    g = rep["groups"][0]
    assert {m["function"] for m in g["members"]} == {"fetch_user", "Client.fetch_account"}
    assert g["similarity_min"] >= 0.6 and "shared helper" in g["suggestion"]
    assert g["members"][0]["start_line"] > 0 and rep["files_scanned"] == 2   # test file skipped


def test_include_tests_and_spec_apis(tmp_path, capsys):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    _, rep = _run(["dupes", "--repo", str(_repo(tmp_path)), "--spec", str(spec), "--threshold", "0.6",
                   "--min-tokens", "20", "--include-tests"], capsys)
    g = rep["groups"][0]
    assert g["size"] == 3 and g["source_api"] == ["requests.get"]
    assert all(m["source_api"] == ["requests.get"] for m in g["members"])


def test_focus_sites(tmp_path, capsys):
    repo = _repo(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps([{"id": "s", "path": "pkg/a.py", "line": 7, "snippet": "x"}]))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC}))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    _, rep = _run(["dupes", "--run", str(run), "--focus-sites", "--threshold", "0.6", "--min-tokens", "20"], capsys)
    assert rep["groups_with_sites"] == 1 and rep["groups"][0]["contains_sites"]
    member = next(m for m in rep["groups"][0]["members"] if m["function"] == "fetch_user")
    assert member["site_lines"] == [7] and "1 run sites" in rep["groups"][0]["suggestion"]
    run2 = tmp_path / "run2"
    run2.mkdir()
    (run2 / "sites.json").write_text(json.dumps([{"id": "s", "path": "pkg/a.py", "line": 18, "snippet": "x"}]))
    (run2 / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    _, rep = _run(["dupes", "--run", str(run2), "--focus-sites", "--threshold", "0.6", "--min-tokens", "20"], capsys)
    assert rep["n_groups"] == 0                              # the site is in `unrelated`, which has no twin


def test_high_threshold_and_min_tokens(tmp_path, capsys):
    repo = _repo(tmp_path)
    _, rep = _run(["dupes", "--repo", str(repo), "--threshold", "0.99", "--min-tokens", "20"], capsys)
    assert rep["n_groups"] == 0
    _, rep = _run(["dupes", "--repo", str(repo), "--min-tokens", "5000"], capsys)
    assert rep["functions_compared"] == 0 and rep["groups"] == []


def test_bad_input(tmp_path):
    repo = _repo(tmp_path)
    assert main(["dupes", "--repo", str(repo), "--threshold", "1.5"]) == 2
    assert main(["dupes", "--repo", str(repo), "--num-perm", "100", "--bands", "32"]) == 2
    assert main(["dupes", "--repo", str(repo), "--focus-sites"]) == 2
    assert main(["dupes", "--repo", str(tmp_path / "missing")]) == 2
