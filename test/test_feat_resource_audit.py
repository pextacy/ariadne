"""Tests for the ``resource-audit`` feature (ariadne/features/resource_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import resource_audit as ra

from _support import make_repo_files as make_repo

HEADER = "import json, sqlite3, subprocess, socket, tempfile\nimport requests, httpx, aiohttp\n" \
         "from contextlib import closing, ExitStack\n"


def _scan(body: str, **kw):
    return ra.scan_source(HEADER + body, "pkg/m.py", **kw)


def _found(body: str, **kw) -> list[tuple[str, str]]:
    return [(f.rule, f.severity) for f in _scan(body, **kw)]


def test_with_blocks_are_fine() -> None:
    body = ("def f(p, db):\n    with open(p) as fh, sqlite3.connect(db) as c:\n        pass\n"
            "    with closing(sqlite3.connect(db)) as c:\n        pass\n"
            "    with ExitStack() as st:\n        st.enter_context(open(p))\n")
    assert _found(body) == []


async_body = "async def f(u):\n    async with httpx.AsyncClient() as c:\n        await c.get(u)\n"


def test_async_with_is_fine() -> None:
    assert _found(async_body) == []


def test_never_closed_write_file_is_medium() -> None:
    f = _scan("def f(p):\n    fh = open(p, 'w')\n    json.dump({}, fh)\n")[0]
    assert (f.rule, f.severity) == ("never-closed", "medium") and "buffered writes" in f.message
    assert f.suggestion == "with open(...) as fh: ..." and f.scope == "f"


def test_never_closed_read_file_is_low() -> None:
    assert _found("def f(p):\n    fh = open(p)\n    return fh.read()\n") == [("never-closed", "low")]


def test_http_client_never_closed_has_httpx_note() -> None:
    f = _scan("def f(u):\n    s = requests.Session()\n    return s.get(u).json()\n")[0]
    assert (f.rule, f.severity) == ("never-closed", "medium") and "httpx.Client" in f.message


def test_close_in_finally_and_right_after_are_fine() -> None:
    body = ("def f(db):\n    c = sqlite3.connect(db)\n    try:\n        c.execute('x')\n    finally:\n        c.close()\n"
            "def g(p):\n    fh = open(p); fh.close()\n")
    assert _found(body) == []


def test_close_not_in_finally() -> None:
    f = _scan("def f(p):\n    fh = open(p)\n    data = fh.read()\n    fh.close()\n    return data\n")[0]
    assert (f.rule, f.severity) == ("close-not-in-finally", "low") and "line 7" in f.message


def test_inline_uses() -> None:
    body = ("def a(p):\n    return json.load(open(p))\ndef b(p):\n    return open(p).read()\n"
            "def c(u):\n    return requests.Session().get(u)\ndef d(p):\n    return open(p).close()\n")
    found = [(f.line, f.rule, f.severity) for f in _scan(body)]
    assert found == [(5, "inline-unclosed", "low"), (7, "inline-unclosed", "low"), (9, "inline-unclosed", "medium")]
    tips = [f.suggestion for f in _scan(body)]
    assert tips[0] == "with open(...) as f: json.load(f)" and tips[1].startswith("pathlib.Path(p).read_text()")


def test_discarded_popen() -> None:
    f = _scan("def f(cmd):\n    subprocess.Popen(cmd)\n")[0]
    assert (f.rule, f.severity) == ("discarded", "medium") and "subprocess.run" in f.suggestion


def test_popen_waited_is_fine() -> None:
    body = "def f(cmd):\n    p = subprocess.Popen(cmd)\n    p.wait()\n"
    assert _found(body) == []


def test_handover_patterns_are_not_leaks() -> None:
    body = ("def a():\n    s = requests.Session()\n    return s\n"
            "def b(reg):\n    fh = open('x')\n    reg.append(fh)\n"
            "def c(self):\n    c = httpx.Client()\n    self.c = c\n"
            "def d():\n    return Wrapper(open('x'))\n"
            "def e(atexit):\n    s = requests.Session()\n    atexit.register(s.close)\n"
            "def g():\n    yield sqlite3.connect('x')\n")
    assert _found(body) == []


def test_wrong_close_on_async_client() -> None:
    body = "async def f(u):\n    c = httpx.AsyncClient()\n    await c.get(u)\n    c.close()\n"
    f = _scan(body)
    assert [(x.rule, x.severity) for x in f] == [("wrong-close", "medium")]
    assert "aclose" in f[0].suggestion


def test_async_client_never_closed_suggests_async_with() -> None:
    f = _scan("async def f(u):\n    c = httpx.AsyncClient()\n    await c.get(u)\n")[0]
    assert f.rule == "never-closed" and f.suggestion.startswith("async with httpx.AsyncClient(")


def test_attribute_never_closed() -> None:
    body = ("class K:\n    def __init__(self):\n        self.client = httpx.Client()\n"
            "class L:\n    def __init__(self):\n        self.client = httpx.Client()\n    def close(self):\n"
            "        self.client.close()\n"
            "class M:\n    def __init__(self):\n        self.s = requests.Session()\n    def close(self):\n        pass\n")
    found = [(f.line, f.rule, f.severity) for f in _scan(body)]
    assert found == [(6, "attr-never-closed", "medium"), (14, "attr-never-closed", "low")]
    assert "def close(self): self.client.close()" in _scan(body)[0].suggestion


def test_module_global() -> None:
    body = "SESSION = requests.Session()\nLOG = open('x.log', 'a')\n"
    assert _found(body) == [("module-global", "info"), ("module-global", "low")]
    assert _found("SESSION = requests.Session()\nimport atexit\natexit.register(SESSION.close)\n") == []


def test_tempfiles_and_sockets() -> None:
    body = ("def f():\n    d = tempfile.TemporaryDirectory()\n    s = socket.socket()\n"
            "    t = tempfile.TemporaryDirectory()\n    t.cleanup()\n")
    assert _found(body) == [("never-closed", "low"), ("never-closed", "medium")]


def test_alias_resolution_and_lookalikes() -> None:
    body = "import requests as rq\ndef f(self):\n    s = rq.Session()\n    self.open('x')\n"
    assert [x for x, _ in _found(body)] == ["never-closed"]


def test_tests_downgraded() -> None:
    f = ra.scan_source(HEADER + "def f(u):\n    s = requests.Session()\n    s.get(u)\n", "tests/test_x.py", in_test=True)
    assert f[0].severity == "low"


def test_cli_stats_and_exit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": HEADER + "def f(p):\n    fh = open(p, 'w')\n    fh.write('x')\n",
                                      "b.py": HEADER + "def g(p):\n    with open(p) as fh:\n        return fh.read()\n"})
    assert main(["resource-audit", "--repo", str(repo)]) == 0
    report = json.loads(capsys.readouterr().out)
    s = report["stats"]
    assert s["resources"] == 2 and s["with_managed"] == 1 and s["leaked"] == 1 and s["leak_rate"] == 0.5
    assert s["created_file"] == 2
    assert main(["resource-audit", "--repo", str(repo), "--fail-on", "medium"]) == 1


def test_cli_text_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": HEADER + "def f(cmd):\n    subprocess.Popen(cmd)\n"})
    main(["resource-audit", "--repo", str(repo), "--format", "text"])
    text = capsys.readouterr().out
    assert "a.py:5:5: medium [discarded]" in text and "resources: 1 created" in text
    main(["resource-audit", "--repo", str(repo), "--format", "md"])
    md = capsys.readouterr().out
    assert md.startswith("# Resource leak audit") and "| leaked | 1 |" in md and "By category: process 1" in md


def test_cli_out_guard(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": "x = 1\n"})
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan.json").write_text("{}")
    assert main(["resource-audit", "--repo", str(repo), "--out", str(run / "x.json")]) == 2
    assert main(["resource-audit", "--repo", str(repo), "--out", str(tmp_path / "plan.json")]) == 2
    assert not (run / "x.json").exists()


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["resource-audit", "--help"])
    assert e.value.code == 0 and "never-closed" in capsys.readouterr().out
