"""Tests for the ``endpoints`` feature (ariadne/features/endpoints.py)."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import endpoints as ep

from _support import make_repo_files as make_repo

CODE = '''\
import requests
import httpx as hx
import urllib.request
from urllib.request import urlopen, Request
import aiohttp

API = "https://api.acme.io/v2"

def users(uid):
    return requests.get(f"{API}/users/{uid}")

def create(payload):
    return requests.request("POST", API + "/users", json=payload)

def items(item_id):
    url = "https://shop.acme.io/items/{}".format(item_id)
    return requests.put(url)

class Client:
    def __init__(self, session=None):
        self.session = session or requests.Session()
        self.http = hx.Client(base_url="https://billing.acme.io")

    def invoices(self, n):
        self.http.get(f"/invoices/{n}")
        return self.session.delete("https://api.acme.io/v2/users/%s" % n)

def legacy():
    urlopen("http://old.acme.io/ping")
    urllib.request.urlopen(Request("https://old.acme.io/data", data=b"x"))

async def fetch(u):
    async with aiohttp.ClientSession() as s:
        await s.post("https://events.acme.io/e")
        await s.get(u)

def leak():
    requests.get("https://admin:s3cr3tpw@internal.acme.io/x?api_key=abcd1234&page=2")
'''


def _by_line() -> dict[int, ep.Endpoint]:
    return {e.line: e for e in ep.scan_source(CODE, "c.py")}


def test_module_calls_patterns_and_methods() -> None:
    by = _by_line()
    assert (by[10].method, by[10].url, by[10].host, by[10].path_template) == \
        ("GET", "https://api.acme.io/v2/users/{uid}", "api.acme.io", "/v2/users/{uid}")
    assert by[10].url_kind == "pattern"
    assert (by[13].method, by[13].url) == ("POST", "https://api.acme.io/v2/users")
    assert by[13].url_kind == "literal"


def test_local_variable_and_format_resolution() -> None:
    e = _by_line()[17]
    assert (e.method, e.url, e.path_template) == ("PUT", "https://shop.acme.io/items/{}", "/items/{param}")


def test_session_dataflow_and_base_url() -> None:
    by = _by_line()
    assert (by[25].library, by[25].via, by[25].url, by[25].host) == \
        ("httpx", "session", "https://billing.acme.io/invoices/{n}", "billing.acme.io")
    assert (by[26].method, by[26].via, by[26].url) == ("DELETE", "session", "https://api.acme.io/v2/users/{}")


def test_urllib_and_request_objects() -> None:
    by = _by_line()
    assert (by[29].library, by[29].method, by[29].host) == ("urllib", "GET", "old.acme.io")
    assert (by[30].call, by[30].method) == ("urllib.request.Request", "POST")
    assert sum(e.line == 30 for e in ep.scan_source(CODE, "c.py")) == 1  # urlopen(Request(...)) counted once


def test_aiohttp_session_and_dynamic_url() -> None:
    by = _by_line()
    assert (by[34].library, by[34].method, by[34].host) == ("aiohttp", "POST", "events.acme.io")
    assert (by[35].url_kind, by[35].host, by[35].url) == ("dynamic", "(dynamic)", "{u}")


def test_credentials_redacted() -> None:
    e = _by_line()[38]
    assert "s3cr3tpw" not in e.url and "abcd1234" not in e.url
    assert e.url == "https://admin:***@internal.acme.io/x?api_key=***&page=2"
    assert e.credentials == ["userinfo-password", "query-api_key"]
    assert e.host == "internal.acme.io"


def test_find_credentials_ignores_placeholders() -> None:
    assert ep.find_credentials("https://{user}:{pw}@h.io/x?token={t}") == ("https://{user}:{pw}@h.io/x?token={t}", [])
    assert ep.find_credentials("https://ghp_abc@h.io/")[1] == ["userinfo-token"]


def test_split_url_variants() -> None:
    assert ep.split_url("{base}/a/{b.id}") == ("(dynamic)", "/a/{id}")
    assert ep.split_url("/relative/{x}") == ("(relative)", "/relative/{x}")
    assert ep.split_url("https://{tenant}.acme.io/x") == ("(dynamic)", "/x")
    assert ep.split_url("https://Acme.IO") == ("acme.io", "/")


def test_annotated_session_parameter() -> None:
    src = "import requests\ndef call(session: requests.Session, url):\n    return session.request('PATCH', url)\n"
    (e,) = ep.scan_source(src, "u.py")
    assert (e.method, e.via, e.library) == ("PATCH", "session", "requests")


def test_lookalikes_not_reported() -> None:
    src = "import json\nimport mylib as requests\nrequests.get('https://x.io')\nd = {}\nd.get('k')\n"
    assert ep.scan_source(src, "u.py") == []


def test_cli_json_grouping_and_exit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"pkg/c.py": CODE})
    assert main(["endpoints", "--repo", str(repo)]) == 1  # credentials found
    out = capsys.readouterr().out
    inv = json.loads(out)
    assert "s3cr3tpw" not in out
    hosts = {h["host"]: h for h in inv["hosts"]}
    assert hosts["api.acme.io"]["calls"] == 3 and inv["counts"]["credentials"] == 1
    assert {"method": "GET", "path": "/v2/users/{uid}", "calls": 1} in hosts["api.acme.io"]["routes"]


def test_cli_clean_repo_exit_zero_and_host_filter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": "import requests\nrequests.get('https://a.io/x')\nrequests.get('https://b.io/y')\n"})
    assert main(["endpoints", "--repo", str(repo), "--host", "b.*"]) == 0
    inv = json.loads(capsys.readouterr().out)
    assert [e["host"] for e in inv["endpoints"]] == ["b.io"]


def test_cli_csv_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"c.py": CODE})
    main(["endpoints", "--repo", str(repo), "--format", "csv"])
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert rows and set(ep.CSV_FIELDS) == set(rows[0])
    assert any(r["credentials"] == "userinfo-password;query-api_key" for r in rows)
    main(["endpoints", "--repo", str(repo), "--format", "md"])
    md = capsys.readouterr().out
    assert "## `api.acme.io`" in md and "Credentials in URLs" in md and "s3cr3tpw" not in md


def test_cli_include_exclude_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"src/a.py": "import httpx\nhttpx.get('https://a.io')\n",
                                      "tests/test_a.py": "import httpx\nhttpx.get('https://t.io')\n"})
    out = tmp_path / "e.csv"
    assert main(["endpoints", "--repo", str(repo), "--exclude", "tests/*", "--format", "csv", "--out", str(out)]) == 0
    assert "a.io" in out.read_text() and "t.io" not in out.read_text()
    assert json.loads(capsys.readouterr().out)["calls"] == 1


def test_bad_input(tmp_path: Path) -> None:
    assert main(["endpoints", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["endpoints", str(tmp_path / "nope.py")]) == 2


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["endpoints", "--help"])
    assert e.value.code == 0 and "credentials" in capsys.readouterr().out
