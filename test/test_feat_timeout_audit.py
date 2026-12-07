"""Tests for ``ariadne timeout-audit`` (ariadne/features/timeout_audit.py)."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features._timeout_audit_check import scan_source
from ariadne.features.timeout_audit import DEFAULTS, audit_repo, render_markdown, resolve_options


def _opts(**over) -> dict:
    opts = resolve_options({})
    opts.update(over)
    return opts


def _scan(src: str, path: str = "pkg/mod.py", **over) -> list:
    findings, _ = scan_source(textwrap.dedent(src), path, _opts(**over))
    return findings


def _rules(findings) -> list[tuple[int, str, str]]:
    return [(f.line, f.rule, f.severity) for f in findings]


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    for rel, src in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src))
    return repo


def test_requests_missing_timeout_and_redirect_change():
    found = _scan("""\
        import requests
        r = requests.get(url)
        r = requests.get(url, timeout=5)
        r = requests.head(url)
    """)
    assert _rules(found) == [
        (2, "missing-timeout", "high"),
        (2, "redirect-default-change", "medium"),
        (3, "redirect-default-change", "medium"),
        (4, "missing-timeout", "high"),
    ]
    miss = found[0]
    assert "httpx" in miss.behaviour_change and "5 s" in miss.behaviour_change
    assert miss.extra["suggestion"] == "requests.get(url, timeout=10.0)"


def test_aliases_from_imports_and_positional_timeouts():
    found = _scan("""\
        import requests as rq
        from requests import post
        from urllib.request import urlopen
        import http.client
        rq.put(u, timeout=3, allow_redirects=False)
        post(u, data=d, timeout=3)
        urlopen(u, None, 10)
        urlopen(u)
        http.client.HTTPSConnection("h", 443, 5)
        http.client.HTTPConnection("h")
    """)
    assert _rules(found) == [
        (5, "rename-redirect-kwarg", "info"),
        (6, "redirect-default-change", "medium"),
        (8, "missing-timeout", "high"),
        (10, "constructor-without-timeout", "medium"),
    ]


def test_session_instances_are_tracked():
    found = _scan("""\
        import requests
        from typing import Optional

        class Api:
            def __init__(self, session: Optional[requests.Session] = None):
                self.session = session or requests.Session()

            def call(self, method, url, **kw):
                return self.session.request(method, url, **kw)

            def fetch(self):
                return self.session.request("HEAD", "u", None, None, None, None, None, None, 4)

        def login(session: Optional[requests.Session] = None):
            return (session or requests).post("u", timeout=None)

        with requests.Session() as s:
            s.get("u", timeout=2, follow_redirects=True)
    """)
    rules = _rules(found)
    assert (6, "constructor-without-timeout", "low") in rules
    assert (9, "missing-timeout", "medium") in rules            # downgraded: **kw may carry it
    assert (9, "redirect-default-change", "low") in rules
    assert not [r for r in rules if r[0] == 12]                 # positional timeout + HEAD
    assert (15, "timeout-none", "medium") in rules
    assert (18, "wrong-redirect-kwarg", "high") in rules
    via = next(f for f in found if f.line == 9 and f.rule == "missing-timeout")
    assert via.via_kwargs and via.extra["suggestion"].endswith("timeout=10.0, **kw)")


def test_httpx_rules():
    found = _scan("""\
        import httpx
        httpx.get(u)
        httpx.get(u, timeout=(3, 10), follow_redirects=True)
        httpx.post(u, allow_redirects=True, timeout=1)
        c = httpx.Client(timeout=None, follow_redirects=True)
        c.get(u)
        httpx.head(u, timeout=1)
        with httpx.Client() as client:
            client.get(u)
    """)
    rules = _rules(found)
    assert (2, "implicit-default-timeout", "info") in rules
    assert (2, "implicit-no-follow-redirects", "low") in rules
    assert (3, "invalid-timeout-shape", "high") in rules
    assert (4, "wrong-redirect-kwarg", "high") in rules
    assert (5, "timeout-none", "medium") in rules
    assert not [r for r in rules if r[0] in (6, 7)]
    assert (8, "constructor-without-timeout", "info") in rules
    assert (9, "implicit-no-follow-redirects", "low") in rules
    shape = next(f for f in found if f.rule == "invalid-timeout-shape")
    assert "httpx.Timeout(10, connect=3)" in shape.extra["suggestion"]
    assert not [f for f in _scan("import httpx\nhttpx.get(u)\n", report_httpx_redirects=False)
                if f.rule == "implicit-no-follow-redirects"]


def test_urllib3_and_aiohttp():
    found = _scan("""\
        import urllib3, aiohttp
        pool = urllib3.PoolManager()
        pool.request("GET", u)
        good = urllib3.PoolManager(timeout=3.0)
        good.request("GET", u)
        urllib3.request("GET", u)
        async def f():
            async with aiohttp.ClientSession() as s:
                await s.get(u, timeout=5)
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=9)) as s2:
                await s2.get(u)
    """)
    assert _rules(found) == [
        (2, "constructor-without-timeout", "medium"),
        (3, "missing-timeout", "high"),
        (6, "missing-timeout", "high"),
        (8, "constructor-without-timeout", "low"),
        (9, "invalid-timeout-shape", "low"),
    ]


def test_unrelated_code_and_suppression_and_disabled_rules():
    assert _scan("import json\nrequests = object()\nrequests.get(1)\n") == []
    assert _scan("import mylib\nmylib.get(u)\n") == []
    findings, hidden = scan_source("import requests\nrequests.get(u)  # timeout-audit: ignore\n", "m.py", _opts())
    assert findings == [] and hidden == 2
    found = _scan("import requests\nrequests.get(u)\n", disabled_rules=["redirect-default-change"])
    assert [f.rule for f in found] == ["missing-timeout"]


def test_secret_in_code_is_redacted():
    key = "sk-ant-" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6"
    found = _scan(f'import requests\nrequests.get(u, headers={{"x-api-key": "{key}"}})\n')
    assert found
    assert key not in json.dumps([f.to_dict() for f in found])


def test_audit_repo_report_and_markdown(tmp_path):
    repo = _repo(tmp_path, {
        "app/client.py": "import requests\nrequests.get(u)\n",
        "tests/test_client.py": "import requests\ns = requests.Session()\n",
        "app/broken.py": "def (:\n",
        ".venv/lib/x.py": "import requests\nrequests.get(u)\n",
    })
    report = audit_repo(repo, _opts())
    assert report["files_scanned"] == 3
    assert [e["path"] for e in report["parse_errors"]] == ["app/broken.py"]
    assert report["counts"]["by_severity"]["high"] == 1
    assert report["counts"]["in_tests"] == 1
    assert report["ok"] is False and report["failing"] == 1
    assert report["findings"][0]["severity"] == "high"
    skipped = audit_repo(repo, _opts(skip_tests=True, min_severity="medium", max_findings=1))
    assert skipped["counts"]["in_tests"] == 0 and skipped["truncated"] is True
    md = render_markdown(report)
    assert md.startswith("# HTTP timeout audit") and "`missing-timeout`" in md and "**FAIL**" in md


def test_resolve_options_validation():
    assert resolve_options({"features": {"timeout-audit": {"suggested_timeout": 30}}})["suggested_timeout"] == 30.0
    for bad in ({"fail_on": "urgent"}, {"suggested_timeout": 0}, {"disabled_rules": ["nope"]},
                {"suggested_timeout": "x"}):
        with pytest.raises(ValueError):
            resolve_options({"features": {"timeout-audit": bad}})
    assert DEFAULTS["fail_on"] == "high"


def test_cli_json_md_and_exit_codes(tmp_path, capsys):
    repo = _repo(tmp_path, {"m.py": "import requests\nrequests.get(u, timeout=3)\n"})
    assert main(["timeout-audit", "--repo", str(repo)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["counts"]["by_rule"] == {"redirect-default-change": 1} and out["ok"]

    assert main(["timeout-audit", "--repo", str(repo), "--fail-on", "medium"]) == 1
    capsys.readouterr()

    assert main(["timeout-audit", "--repo", str(repo), "--format", "md"]) == 0
    assert capsys.readouterr().out.startswith("# HTTP timeout audit")

    dest = tmp_path / "out" / "audit.md"
    assert main(["timeout-audit", "--repo", str(repo), "--format", "md", "--out", str(dest)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["out"] == str(dest) and dest.read_text().startswith("# HTTP timeout audit")

    assert main(["timeout-audit", "--repo", str(tmp_path / "missing")]) == 2
    capsys.readouterr()
    assert main(["timeout-audit", "--repo", str(repo), "--suggested-timeout", "-1"]) == 2
