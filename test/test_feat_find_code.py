"""Tests for the ``find`` feature: free-form semantic search over a tiny fake repo, offline SIE."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import Chunk
from ariadne.features import find_code as fc

HTTP_PY = '''"""HTTP helpers."""
import requests

DEFAULT_TIMEOUT = 30


def fetch_json(url, timeout=DEFAULT_TIMEOUT):
    """GET a URL with a request timeout and decode JSON."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


class RetryPolicy:
    """Exponential backoff between retries."""

    def delay(self, attempt):
        return min(60, 2 ** attempt)
'''

# Built at run time so the source holds no key-shaped literal (GitHub push protection).
FAKE_KEY = "sk_" + "live_abcdefghijklmnopqrstuvwx1234"
BILLING_PY = '''def charge_card(amount, card):
    """Charge a customer credit card."""
    token = "FAKE_STRIPE_KEY"
    return {"amount": amount, "card": card, "token": token}
'''.replace("FAKE_STRIPE_KEY", FAKE_KEY)

TEST_PY = '''def test_fetch():
    assert fetch_json is not None  # timeout
'''


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "app").mkdir(parents=True)
    (r / "tests").mkdir()
    (r / "app" / "http.py").write_text(HTTP_PY)
    (r / "app" / "billing.py").write_text(BILLING_PY)
    (r / "tests" / "test_http.py").write_text(TEST_PY)
    return r


def run_find(capsys: pytest.CaptureFixture[str], repo: Path, tmp_path: Path, *extra: str) -> tuple[int, str]:
    rc = main(["find", *extra, "--repo", str(repo), "--offline", "--index-dir", str(tmp_path / "idx")])
    return rc, capsys.readouterr().out


def test_happy_path_json(capsys, repo, tmp_path):
    rc, out = run_find(capsys, repo, tmp_path, "where do we set request timeouts?")
    assert rc == 0
    data = json.loads(out)
    assert data["sie_mode"] == "offline" and data["rerank"] is True
    assert data["n_hits"] >= 1
    top = data["hits"][0]
    assert top["path"] == "app/http.py" and top["symbol"] == "fetch_json"
    assert top["location"] == f"app/http.py:{top['start_line']}-{top['end_line']}"
    assert "timeout" in top["snippet"]
    assert set(top["scores"]) == {"fused", "dense", "sparse", "rerank"}
    assert [h["rank"] for h in data["hits"]] == list(range(1, data["n_hits"] + 1))
    scores = [h["score"] for h in data["hits"]]
    assert scores == sorted(scores, reverse=True)
    assert (tmp_path / "idx").is_dir() and not (repo / ".index").exists()


def test_kind_filter(capsys, repo, tmp_path):
    rc, out = run_find(capsys, repo, tmp_path, "retry backoff delay", "--kind", "class")
    data = json.loads(out)
    assert rc == 0 and data["hits"]
    assert {h["kind"] for h in data["hits"]} == {"class"}
    assert data["hits"][0]["symbol"] == "RetryPolicy"


def test_path_and_exclude_globs(capsys, repo, tmp_path):
    rc, out = run_find(capsys, repo, tmp_path, "request timeout", "--exclude-glob", "tests/", "--no-rerank")
    data = json.loads(out)
    assert rc == 0 and data["rerank"] is False
    assert all(not h["path"].startswith("tests/") for h in data["hits"])
    assert all(h["scores"]["rerank"] is None and h["score"] == h["scores"]["fused"] for h in data["hits"])
    rc, out = run_find(capsys, repo, tmp_path, "timeout", "--path-glob", "test_*.py")
    assert {h["path"] for h in json.loads(out)["hits"]} == {"tests/test_http.py"}


def test_no_hits_exit_1(capsys, repo, tmp_path):
    rc, out = run_find(capsys, repo, tmp_path, "anything", "--path-glob", "nope/**")
    data = json.loads(out)
    assert rc == 1 and data["n_hits"] == 0 and data["n_filtered"] == 0


def test_text_format_and_top(capsys, repo, tmp_path):
    rc, out = run_find(capsys, repo, tmp_path, "request timeout", "--format", "text", "--top", "1")
    assert rc == 0
    assert out.startswith('# 1 hit(s) for "request timeout"')
    assert " 1. app/http.py:" in out and "fetch_json  [function]" in out
    assert " | " in out


def test_out_file_and_redaction(capsys, repo, tmp_path):
    target = tmp_path / "o" / "hits.json"
    rc, out = run_find(capsys, repo, tmp_path, "charge credit card token", "--out", str(target))
    assert rc == 0 and json.loads(out)["out"] == str(target.resolve())
    text = target.read_text()
    assert "charge_card" in text
    assert FAKE_KEY not in text


@pytest.mark.parametrize("argv", [["--kind", "lambda"], ["--top", "0"]])
def test_bad_input_exit_2(capsys, repo, tmp_path, argv):
    rc = main(["find", "x", *argv, "--repo", str(repo), "--offline", "--index-dir", str(tmp_path / "idx")])
    assert "error" in capsys.readouterr().err
    assert rc == 2


def test_missing_repo_exit_2(tmp_path):
    rc = main(["find", "x", "--repo", str(tmp_path / "missing"), "--offline", "--index-dir", str(tmp_path / "i")])
    assert rc == 2


def test_glob_match_rules():
    assert fc.glob_match("app/http.py", "app/**")
    assert fc.glob_match("app/http.py", "**/http.py")
    assert fc.glob_match("http.py", "**/http.py")
    assert fc.glob_match("a/b/test_x.py", "test_*.py")
    assert fc.glob_match("pkg/tests/t.py", "tests/")
    assert fc.glob_match("tests/t.py", "tests/")
    assert not fc.glob_match("pkg/mytests/t.py", "tests/")
    assert not fc.glob_match("app/http.py", "  ")


def test_parse_kinds_and_search_text():
    assert fc.parse_kinds(["function,method", "function"]) == ("function", "method")
    assert fc.parse_kinds(None) == ()
    with pytest.raises(ValueError):
        fc.parse_kinds(["nope"])
    assert fc.search_text("where do we set request timeouts?") == "request timeouts? timeout"
    assert fc.search_text("where is the code") == "where is the code"  # all filler: keep the query
    assert fc.search_text("retries classes status") == "retries classes status retry class"


def test_snippet_window_centres_on_query_terms():
    body = "\n".join([f"x{i} = {i}" for i in range(20)] + ["timeout = 5"] + [f"y{i} = 0" for i in range(20)])
    c = Chunk(id="m.py::<module>::1", path="m.py", language="python", kind="module", symbol="<module>",
              start_line=1, end_line=41, text=body)
    first, text = fc.snippet(c, "timeout", 3)
    assert "timeout = 5" in text and len(text.splitlines()) == 3
    assert first <= 21 < first + 3


def test_rrf_respects_filter_and_recounts_ranks():
    fused = fc._rrf([[("a", 0.9), ("b", 0.8)], [("b", 3.0), ("c", 1.0)]], {"b", "c"}, 60)
    assert set(fused) == {"b", "c"}
    assert fused["b"] == pytest.approx(2 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_feature_listed(capsys):
    assert main(["features"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert any(f["module"] == "find_code" and f["commands"] == ["find"] for f in data["features"])
    assert "find_code" not in data["errors"]
