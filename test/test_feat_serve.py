"""Tests for ariadne.features.serve (read-only run browser). Offline, tmp_path only.

Each server binds 127.0.0.1 on port 0 in a daemon thread and is fetched with urllib.
The browser app's pure logic (``_serve_web/logic.js``) is exercised with Node when it is
installed; those tests are skipped otherwise.
"""
from __future__ import annotations

import http.client
import json
import shutil
import socketserver
import subprocess
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import serve

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"
DIFF = """diff --git a/pkg/api.py b/pkg/api.py
--- a/pkg/api.py
+++ b/pkg/api.py
@@ -1,2 +1,2 @@
-import requests
+import httpx
 x = 1
"""


def _make_run(root: Path, name: str = "demo-run", *, n_sites: int = 2) -> Path:
    run = root / name
    (run / "snapshots" / "s001").mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({
        "spec": "requests-to-httpx", "dry_run": False, "sie_mode": "offline", "planner": "offline-rules",
        "n_candidates": 3, "n_sites": n_sites, "n_batches": 1, "timings": {"index": 0.1, "act": 2.5},
        "batches": {"kept": 1, "rolled_back": 0, "skipped": 0}, "total_s": 2.6,
        "eval": {"sites": {"recall": 1.0}, "retrieval": {"recall": 0.5}}, "branch": "ariadne/demo"}))
    (run / "plan.json").write_text(json.dumps({"planner": "offline-rules", "notes": "", "batches": [
        {"id": "b01", "risk": "low", "site_ids": ["s1"], "status": "kept",
         "edits": [{"path": "pkg/api.py", "old_text": "import requests", "new_text": "import httpx"}],
         "test_result": {"gate": "green", "summary": "3 passed", "duration_s": 1.5}}]}))
    sites = [{"id": f"s{i}", "path": "pkg/api.py", "line": i, "risk": "low", "risk_score": 0.2,
              "tags": ["pure-refactor"], "status": "applied", "skip_reason": "",
              "snippet": f"<script>alert({i})</script> token={FAKE_KEY}"} for i in range(n_sites)]
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "diff.patch").write_text(DIFF)
    (run / "events.jsonl").write_text(json.dumps({"ts": 1.8e9, "event": "pipeline.start", "spec": "x"}) + "\n")
    (run / "snapshots" / "s001" / "manifest.json").write_text(json.dumps({"key": FAKE_KEY}))
    (run / "blob.bin").write_bytes(b"\xff\xfe\x00binary")
    return run


@contextmanager
def _server(root: Path, limits: serve.Limits | None = None) -> Iterator[str]:
    srv = serve.make_server(root, 0, limits, quiet=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def _get(url: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _raw(base: str, method: str, path: str, host: str | None = None) -> tuple[int, bytes]:
    """Send a request with an exact (unnormalised) path and optional Host header."""
    port = int(base.rsplit(":", 1)[1])
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest(method, path, skip_host=host is not None)
        if host is not None:
            conn.putheader("Host", host)
        conn.endheaders()
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def test_index_and_api_runs(tmp_path: Path) -> None:
    _make_run(tmp_path, "run-a")
    _make_run(tmp_path, "run-b")
    (tmp_path / "not-a-run").mkdir()
    with _server(tmp_path) as base:
        status, headers, body = _get(base + "/")
        assert status == 200 and headers["Content-Type"].startswith("text/html")
        assert "script-src 'self'" in headers["Content-Security-Policy"]
        assert "unsafe-inline" not in headers["Content-Security-Policy"]
        assert headers["X-Content-Type-Options"] == "nosniff"
        html = body.decode()
        assert 'src="/assets/app.js"' in html and 'href="/assets/app.css"' in html
        assert "run-a" not in html  # the shell holds no run data; the app reads the API
        status, _, body = _get(base + "/api/runs")
        data = json.loads(body)
        assert status == 200 and data["n_runs"] == 2
        assert {r["name"] for r in data["runs"]} == {"run-a", "run-b"}
        assert all(r["status"] == "ok" and r["recall"] == 1.0 for r in data["runs"])


def test_run_page_is_the_shell_and_api_redacts(tmp_path: Path) -> None:
    _make_run(tmp_path)
    with _server(tmp_path) as base:
        status, headers, page = _get(base + "/runs/demo-run/")
        _, _, shell = _get(base + "/")
        status_api, _, body = _get(base + "/api/runs/demo-run")
    assert status == 200 and headers["Content-Type"].startswith("text/html") and page == shell
    text = body.decode()
    assert status_api == 200 and FAKE_KEY not in text and "[REDACTED]" in text
    d = json.loads(body)
    assert d["plan"]["batches"][0]["test_result"]["summary"] == "3 passed"
    assert d["summary"]["branch"] == "ariadne/demo" and d["summary"]["timings"]["act"] == 2.5
    assert d["limits"] == {"max_diff_lines": 5000, "max_file_bytes": 20 * 1024 * 1024}
    assert {"diff.patch", "events.jsonl", "snapshots/s001/manifest.json"} <= {f["path"] for f in d["files"]}


def test_assets_are_served_and_confined(tmp_path: Path) -> None:
    with _server(tmp_path) as base:
        for name, ctype in (("app.js", "text/javascript"), ("logic.js", "text/javascript"),
                            ("app.css", "text/css"), ("icon.svg", "image/svg+xml")):
            status, headers, body = _get(f"{base}/assets/{name}")
            assert status == 200 and headers["Content-Type"].startswith(ctype) and body, name
        for path in ("/assets/index.html", "/assets/nope.js", "/assets/..%2fserve.py", "/assets/../serve.py",
                     "/assets/a/app.js", "/assets/.hidden.js"):
            assert _raw(base, "GET", path)[0] == 404, path
        assert _raw(base, "GET", "/favicon.ico")[0] == 301


def test_run_without_slash_redirects(tmp_path: Path) -> None:
    _make_run(tmp_path)
    with _server(tmp_path) as base:
        status, body = _raw(base, "GET", "/runs/demo-run")
        assert status == 301
        status, _, body = _get(base + "/runs/demo-run")  # urllib follows the redirect
        assert status == 200 and b"/assets/app.js" in body


def test_api_run_detail(tmp_path: Path) -> None:
    _make_run(tmp_path, n_sites=5)
    with _server(tmp_path, serve.Limits(max_sites=3)) as base:
        status, _, body = _get(base + "/api/runs/demo-run")
    d = json.loads(body)
    assert status == 200 and d["name"] == "demo-run"
    assert d["row"]["status"] == "ok" and d["summary"]["n_candidates"] == 3
    assert d["n_sites"] == 5 and len(d["sites"]) == 3 and d["sites_truncated"] is True
    assert d["sites"][0]["snippet"].startswith("<script>")  # raw data; the app renders it as text
    assert d["plan"]["batches"][0]["edits"][0]["path"] == "pkg/api.py" and d["eval"] is None
    assert FAKE_KEY not in body.decode()
    assert {f["path"] for f in d["files"]} >= {"summary.json", "diff.patch", "snapshots/s001/manifest.json"}


def test_raw_files_text_binary_download(tmp_path: Path) -> None:
    _make_run(tmp_path)
    with _server(tmp_path) as base:
        status, headers, body = _get(base + "/runs/demo-run/files/diff.patch")
        assert status == 200 and headers["Content-Type"] == "text/plain; charset=utf-8"
        assert body.decode() == DIFF and headers["Content-Disposition"].startswith("inline")
        status, headers, body = _get(base + "/runs/demo-run/files/snapshots/s001/manifest.json?download=1")
        assert status == 200 and headers["Content-Type"].startswith("application/json")
        assert headers["Content-Disposition"].startswith("attachment") and FAKE_KEY.encode() not in body
        status, headers, body = _get(base + "/runs/demo-run/files/blob.bin")
        assert status == 200 and headers["Content-Type"] == "application/octet-stream"
        assert body == b"\xff\xfe\x00binary"


def test_path_traversal_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    run = _make_run(root)
    (tmp_path / "secret.txt").write_text("top secret")
    (run / "escape.txt").symlink_to(tmp_path / "secret.txt")
    with _server(root) as base:
        for path in ("/runs/demo-run/files/../../secret.txt", "/runs/demo-run/files/%2e%2e/%2e%2e/secret.txt",
                     "/runs/demo-run/files/..%2f..%2fsecret.txt", "/runs/demo-run/files/escape.txt",
                     "/runs/demo-run/files//etc/passwd", "/runs/demo-run/files/", "/runs/demo-run/files/snapshots",
                     "/runs/..%2fsecret.txt/", "/runs/%2e%2e/", "/api/runs/..", "/runs/demo-run/files/nope.txt"):
            status, body = _raw(base, "GET", path)
            assert status == 404, path
            assert b"top secret" not in body


def test_host_header_and_methods(tmp_path: Path) -> None:
    _make_run(tmp_path)
    with _server(tmp_path) as base:
        port = base.rsplit(":", 1)[1]
        assert _raw(base, "GET", "/", host="evil.example.com")[0] == 403
        assert _raw(base, "GET", "/", host=f"evil.example.com:{port}")[0] == 403
        assert _raw(base, "GET", "/", host=f"localhost:{port}")[0] == 200
        assert _raw(base, "POST", "/api/runs")[0] == 405
        assert _raw(base, "DELETE", "/runs/demo-run/")[0] == 405
        status, body = _raw(base, "HEAD", "/api/runs")
        assert status == 200 and body == b""
        status, body = _raw(base, "GET", "/api/runs/missing")
        assert status == 404 and json.loads(body)["error"] == "no such run"
    assert serve._host_allowed("127.0.0.1:8765") and not serve._host_allowed("127.0.0.1:x")
    assert not serve._host_allowed(None) and not serve._host_allowed("[::1]:80")


def test_file_size_limit_and_broken_artifacts(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    (run / "plan.json").write_text("{not json")
    (run / "sites.json").write_text(json.dumps({"unexpected": "shape"}))
    with _server(tmp_path, serve.Limits(max_file_bytes=10)) as base:
        assert _get(base + "/runs/demo-run/files/summary.json")[0] == 413
        assert _get(base + "/runs/demo-run/")[0] == 200
        d = json.loads(_get(base + "/api/runs/demo-run")[2])
        assert d["plan"] is None and d["sites"] == [] and d["n_sites"] == 0


def test_empty_root_and_bad_arguments(tmp_path: Path) -> None:
    with _server(tmp_path) as base:
        assert _get(base + "/")[0] == 200
        assert _get(base + "/runs/missing/")[0] == 404
        assert json.loads(_get(base + "/api/runs")[2])["n_runs"] == 0
    with pytest.raises(ValueError, match="refusing to bind"):
        serve.make_server(tmp_path, 0, host="0.0.0.0")
    with pytest.raises(ValueError, match="port"):
        serve.make_server(tmp_path, 70000)
    with pytest.raises(OSError, match="does not exist"):
        serve.make_server(tmp_path / "missing", 0)
    with pytest.raises(ValueError, match="max_sites"):
        serve.Limits.from_config({**serve.DEFAULTS, "max_sites": 0})


def test_safe_file_and_resolve_run_units(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    assert serve.safe_file(run, "summary.json") == (run / "summary.json").resolve()
    assert serve.safe_file(run, "./snapshots/s001/manifest.json") is not None
    for bad in ("", "/etc/passwd", "C:/x", "a\x00b", "../demo-run/summary.json", "snapshots"):
        assert serve.safe_file(run, bad) is None, bad
    assert serve.resolve_run(tmp_path, "demo-run") == run.resolve()
    for bad in ("..", ".", ".hidden", "a/b", "missing"):
        assert serve.resolve_run(tmp_path, bad) is None, bad


def test_cli_entry_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["serve", "--runs-dir", str(tmp_path / "missing"), "--port", "0", "--quiet"]) == 2
    assert "does not exist" in capsys.readouterr().err
    assert main(["serve", "--runs-dir", str(tmp_path), "--host", "0.0.0.0", "--port", "0"]) == 2
    assert "refusing to bind" in capsys.readouterr().err


def test_cli_entry_starts_and_prints_url(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    _make_run(tmp_path)
    seen: dict[str, int] = {}

    real_serve_forever = socketserver.BaseServer.serve_forever

    def fake_serve_forever(self: socketserver.BaseServer, poll_interval: float = 0.05) -> None:
        port = self.server_address[1]  # type: ignore[attr-defined]

        def client() -> None:
            seen["port"] = port
            seen["status"] = _get(f"http://127.0.0.1:{port}/api/runs")[0]
            self.shutdown()

        threading.Thread(target=client, daemon=True).start()
        real_serve_forever(self, poll_interval)

    monkeypatch.setattr("socketserver.BaseServer.serve_forever", fake_serve_forever)
    assert main(["serve", "--runs-dir", str(tmp_path), "--port", "0", "--quiet"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["port"] == seen["port"] and out["url"] == f"http://127.0.0.1:{seen['port']}/"
    assert out["runs_dir"] == str(tmp_path.resolve()) and out["read_only"] is True
    assert seen["status"] == 200


def test_run_detail_ignores_escaping_symlinks(tmp_path: Path) -> None:
    # Regression: artifacts symlinked outside the run dir must not reach the API or the file route.
    run = _make_run(tmp_path / "runs")
    outside = tmp_path / "secret.json"
    outside.write_text(json.dumps({"spec": "TOPSECRET"}))
    (run / "plan.json").unlink()
    (run / "plan.json").symlink_to(outside)
    with _server(tmp_path / "runs") as base:
        status, _, body = _get(base + "/api/runs/demo-run")
        assert status == 200 and b"TOPSECRET" not in body and json.loads(body)["plan"] is None
        assert _raw(base, "GET", "/runs/demo-run/files/plan.json")[0] == 404


WEB = Path(serve.__file__).with_name("_serve_web")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _logic(expr: str) -> object:
    """Evaluate ``expr`` with ``L`` bound to logic.js in Node; return its JSON value."""
    script = f"const L = require({json.dumps(str(WEB / 'logic.js'))}); process.stdout.write(JSON.stringify({expr}));"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=True)
    return json.loads(out.stdout)


def _stats(diff: str) -> dict[str, object]:
    d = _logic(f"L.parseDiff({json.dumps(diff)})")
    assert isinstance(d, dict)
    return {"files": [f["path"] for f in d["files"]], "n_files": d["n_files"], "added": d["added"],
            "removed": d["removed"]}


@needs_node
def test_logic_diff_counts_hunk_lines_that_look_like_headers() -> None:
    # Regression (ported from the former Python diff_stats): a removed "--i;" line ("---i;") and an
    # added "++x" line ("+++x") must be counted, and plain (non-git) multi-file diffs list every file.
    text = ("--- a/one.c\n+++ b/one.c\n@@ -1 +1 @@\n---i;\n+++x\n"
            "--- a/two.c\n+++ b/two.c\n@@ -1 +1 @@\n-a\n+b\n\\ No newline at end of file\n")
    assert _stats(text) == {"files": ["one.c", "two.c"], "n_files": 2, "added": 2, "removed": 2}
    assert _stats(DIFF) == {"files": ["pkg/api.py"], "n_files": 1, "added": 1, "removed": 1}


@needs_node
def test_logic_diff_line_numbers() -> None:
    d = _logic(f"L.parseDiff({json.dumps(DIFF)}).files[0].hunks[0].lines")
    assert d == [{"type": "del", "text": "import requests", "oldNo": 1, "newNo": None},
                 {"type": "add", "text": "import httpx", "oldNo": None, "newNo": 1},
                 {"type": "ctx", "text": "x = 1", "oldNo": 2, "newNo": 2}]


@needs_node
def test_logic_normalizes_odd_shapes() -> None:
    # Former Python _batch_row/_site_row behaviour, now in the app: odd types never crash.
    b = _logic('L.normalizeBatch({id: "b1", site_ids: 3, edits: [{path: ["x"]}, {path: "a.py"}], test_result: 7})')
    assert b["site_ids"] == [] and b["paths"] == ["a.py"] and b["gate"] == "" and b["status"] == "pending"
    site = _logic('L.normalizeSite({id: "s1", tags: 5, snippet: 7, line: "x"})')
    assert site["tags"] == [] and site["snippet"] == "" and site["line"] is None
    assert _logic('[L.normalizeBatch(null), L.normalizeSite("x"), L.batches({plan: {batches: 4}})]') == [None, None, []]


@needs_node
def test_logic_events_formatting_and_sorting() -> None:
    events = "\n".join([json.dumps({"ts": 10.0, "event": "pipeline.start"}), "{bad", "[1]",
                         json.dumps({"ts": 12.5, "event": "act.batch.rolled_back", "id": "b1"})])
    e = _logic(f"L.parseEvents({json.dumps(events)})")
    assert e["bad"] == 2 and [x["rel"] for x in e["events"]] == [0, 2.5]
    assert e["events"][1]["data"] == {"id": "b1"}
    assert _logic('[L.eventCategory("act.batch.kept"), L.eventTone("act.batch.rolled_back"), L.eventTone("act.batch.kept")]') \
        == ["act", "warn", "good"]
    assert _logic('[L.fmtPct(0.9899), L.fmtPct(1), L.fmtDuration(561.58), L.fmtDuration(0.2), L.fmtBytes(2048)]') \
        == ["99%", "100%", "9m 22s", "200 ms", "2.0 KB"]
    assert _logic('L.sortBy([{v: 2}, {v: null}, {v: 10}, {v: 1}], "v", "desc").map(r => r.v)') == [10, 2, 1, None]
    assert _logic('[L.matches("httpx pkg", "pkg/api.py", "import httpx"), L.matches("nope", "a")]') == [True, False]
