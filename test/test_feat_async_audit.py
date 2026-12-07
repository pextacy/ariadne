"""Tests for the async-audit feature (blocking calls inside async def bodies)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ariadne.cli import main
from ariadne.features import async_audit as aa
from ariadne.features._async_audit_scan import scan_source

SPEC = {
    "id": "requests-to-httpx",
    "title": "t",
    "description": "d",
    "source_api": ["requests.get", "requests.Session", "requests.HTTPError"],
    "target_api": ["httpx.get", "httpx.Client", "httpx.HTTPStatusError"],
}


def _rules(**cfg):
    return aa.build_rules({**aa.DEFAULTS, **cfg}, None)


def _scan(src: str, **cfg):
    findings, n_async = scan_source(src, "m.py", _rules(**cfg))
    return [(f.line, f.call, f.kind) for f in findings], n_async


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return repo


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(SPEC))
    return p


def test_catalog_calls_inside_async_def_are_found_with_suggestions():
    src = (
        "import time, subprocess\n"
        "from urllib.request import urlopen\n"
        "async def go(u):\n"
        "    time.sleep(1)\n"
        "    urlopen(u)\n"
        "    subprocess.run(['ls'])\n"
        "    open('f')\n"
    )
    findings, n_async = scan_source(src, "m.py", _rules())
    assert n_async == 1
    calls = {f.call: f for f in findings}
    assert set(calls) == {"time.sleep", "urllib.request.urlopen", "subprocess.run", "open"}
    assert calls["time.sleep"].suggestion == "await asyncio.sleep(...)"
    assert calls["open"].severity == "low"
    assert "create_subprocess_exec" in calls["subprocess.run"].suggestion


def test_sync_code_and_nested_sync_defs_and_lambdas_are_ignored():
    src = (
        "import time, asyncio\n"
        "def sync():\n    time.sleep(1)\n"
        "async def go():\n"
        "    def inner():\n        time.sleep(2)\n"
        "    f = lambda: time.sleep(3)\n"
        "    await asyncio.to_thread(time.sleep, 4)\n"
    )
    assert _scan(src) == ([], 1)


def test_nested_async_def_and_methods_get_qualified_names():
    src = (
        "import requests\n"
        "class K:\n"
        "    async def m(self):\n"
        "        async def deeper():\n            requests.get('u')\n"
        "def outer():\n"
        "    async def cb():\n        requests.post('u')\n"
    )
    findings, n_async = scan_source(src, "m.py", _rules())
    assert n_async == 3
    assert [(f.function, f.call) for f in findings] == [
        ("K.m.<locals>.deeper", "requests.get"), ("outer.<locals>.cb", "requests.post")]


def test_import_aliases_resolve_and_unimported_names_do_not_match():
    src = (
        "import requests as rq\n"
        "from time import sleep\n"
        "async def go(time):\n"
        "    rq.get('u')\n"
        "    sleep(1)\n"
        "    time.sleep(1)\n"   # a parameter named time, not the module
        "    get('u')\n"
    )
    found, _ = _scan(src)
    assert found == [(4, "requests.get", "blocking-call"), (5, "time.sleep", "blocking-call")]


def test_sync_clients_and_their_method_calls_are_tracked():
    src = (
        "import requests, httpx\n"
        "async def go(u):\n"
        "    s = requests.Session()\n"
        "    s.get(u)\n"
        "    with httpx.Client() as c:\n"
        "        c.post(u)\n"
        "    s = object()\n"
        "    s.get(u)\n"
        "    self.x = requests.session()\n"
        "    self.x.put(u)\n"
    )
    found, _ = _scan(src)
    assert found == [
        (3, "requests.Session", "sync-client"), (4, "s.get", "sync-client-call"),
        (5, "httpx.Client", "sync-client"), (6, "c.post", "sync-client-call"),
        (9, "requests.session", "sync-client"), (10, "self.x.put", "sync-client-call"),
    ]


def test_exception_types_are_not_blocking_and_noqa_suppresses():
    src = (
        "import requests, time\n"
        "async def go():\n"
        "    raise requests.HTTPError('x')\n"
        "    time.sleep(1)  # noqa: async-audit\n"
        "    time.sleep(2)  # async-audit: ignore\n"
    )
    assert _scan(src) == ([], 1)


def test_noqa_lookup_uses_ast_line_numbers_despite_form_feeds():
    # a form feed / U+2028 inside a line must not shift the source line used for "# noqa"
    src = (
        "import time\x0c\n"
        "X = 'a\u2028b'\n"
        "async def go():\n"
        "    time.sleep(1)  # noqa: async-audit\n"
    )
    assert _scan(src) == ([], 1)


def test_spec_rules_use_async_target_and_skip_exceptions():
    spec = SimpleNamespace(**SPEC)
    rules = aa.build_rules(dict(aa.DEFAULTS), spec)
    spec_rules = {r.pattern: r for r in rules if r.source == "spec"}
    assert set(spec_rules) == {"requests.get", "requests.Session"}
    assert spec_rules["requests.Session"].client and spec_rules["requests.Session"].suggestion == "httpx.AsyncClient"
    assert spec_rules["requests.get"].suggestion == "await client.get(...) on an httpx.AsyncClient"
    assert aa.async_suggestion("aiofoo.bar").startswith("an async variant of aiofoo.bar")


def test_config_extra_rules_ignore_calls_and_check_open():
    src = "import mylib, time\nasync def go():\n    mylib.fetch()\n    time.sleep(1)\n    open('f')\n"
    cfg = {"blocking_calls": {"mylib.fetch": {"category": "custom", "severity": "medium", "suggestion": "mylib.afetch"}},
           "ignore_calls": ["time.sleep"], "check_open": False}
    findings, _ = scan_source(src, "m.py", _rules(**cfg))
    assert [(f.call, f.source, f.suggestion) for f in findings] == [("mylib.fetch", "config", "mylib.afetch")]
    with pytest.raises(ValueError):
        _rules(blocking_calls={"x.y": {"severity": "extreme"}})


def test_audit_repo_counts_parse_errors_tests_and_severity(tmp_path):
    repo = _repo(tmp_path, {
        "pkg/a.py": "import time\nasync def go():\n    time.sleep(1)\n    open('f')\n",
        "pkg/broken.py": "async def (:\n",
        "tests/test_a.py": "import time\nasync def t():\n    time.sleep(1)\n",
        ".venv/x.py": "import time\nasync def t():\n    time.sleep(1)\n",
    })
    report = aa.audit(repo, None, dict(aa.DEFAULTS), "low")
    assert report["files_scanned"] == 3 and report["n_findings"] == 3
    assert report["parse_errors"][0]["path"] == "pkg/broken.py"
    high = aa.audit(repo, None, {**aa.DEFAULTS, "include_tests": False}, "medium")
    assert [f["path"] for f in high["findings"]] == ["pkg/a.py"]
    with pytest.raises(ValueError):
        aa.filter_severity([], "critical")


def test_secrets_in_source_lines_are_redacted(tmp_path):
    token = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    repo = _repo(tmp_path, {"a.py": f"import requests\nasync def go():\n    requests.get('u', headers={{'t': '{token}'}})\n"})
    report = aa.audit(repo, None, dict(aa.DEFAULTS), "low")
    assert report["n_findings"] == 1
    assert token not in json.dumps(report)


def test_cli_strict_exit_codes_and_out_file(tmp_path, capsys):
    repo = _repo(tmp_path, {"a.py": "import requests\nasync def go(u):\n    return requests.get(u)\n"})
    out = tmp_path / "o" / "audit.json"
    rc = main(["async-audit", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--strict", "--out", str(out)])
    printed = json.loads(capsys.readouterr().out)
    assert rc == 1 and printed["status"] == "fail" and printed["spec"] == "requests-to-httpx"
    assert printed["findings"][0]["source"] == "spec"
    assert json.loads(out.read_text())["n_findings"] == 1
    assert main(["async-audit", "--repo", str(repo)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "findings"


def test_cli_clean_repo_and_bad_input(tmp_path, capsys):
    repo = _repo(tmp_path, {"a.py": "import asyncio\nasync def go():\n    await asyncio.sleep(1)\n"})
    assert main(["async-audit", "--repo", str(repo), "--strict", "--no-open", "--skip-tests"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "clean"
    assert main(["async-audit", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["async-audit", "--repo", str(repo), "--spec", str(tmp_path / "nope.json")]) == 2


def test_wildcard_patterns_skip_classes_but_explicit_ones_match():
    src = (
        "import subprocess, requests\n"
        "async def go():\n"
        "    subprocess.CompletedProcess([], 0)\n"
        "    requests.Request('GET', 'u')\n"
        "    subprocess.Popen(['ls'])\n"
    )
    assert _scan(src)[0] == [(5, "subprocess.Popen", "blocking-call")]
