"""Tests for ``ariadne redact`` (ariadne/features/redact_run.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import redact_run as rr

ANTHROPIC = "sk-ant-api03-" + "Zq8xY2vB7nM4kL1pR6tW9sD3fG5hJ0aQ"
GITHUB = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
PASSWORD = "hunter2pass"


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture()
def run(tmp_path: Path) -> Path:
    home = str(Path.home())
    repo = tmp_path / "repo"
    repo.mkdir()
    run = tmp_path / "runs" / "r1"
    (run / "snapshots" / "s001" / "files" / "pkg").mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({
        "spec": "x", "repo": str(repo), "run_dir": str(run), "n_sites": 3,
        "settings": {"api_key": PASSWORD, "input_tokens": 12, "token_method": "chars/4"},
    }, indent=2) + "\n")
    events = [
        {"event": "pipeline.start", "repo": str(repo), "run_dir": str(run)},
        {"event": "cmd", "argv": f"{home}/venv/bin/python -m pytest", "note": f"key {ANTHROPIC}"},
        {"event": "plain", "n": 1},
    ]
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events) + "not json Authorization: Bearer "
                                      + "abcDEF123456ghiJKL789mno\n")
    (run / "plan.json").write_text(json.dumps({"batches": [{"id": "b01"}]}))
    (run / "report.md").write_text(f"# Report\n\ntoken = {GITHUB}\nrepo at {repo}/pkg/api.py\n"
                                   "other user /home/alice/project\n")
    (run / "diff.patch").write_text("--- a/pkg/api.py\n+++ b/pkg/api.py\n@@ -1 +1 @@\n-import requests\n+import httpx\n")
    (run / "snapshots" / "s001" / "manifest.json").write_text(json.dumps({"existing": ["pkg/api.py"]}))
    (run / "snapshots" / "s001" / "files" / "pkg" / "api.py").write_text(f'API_KEY = "{ANTHROPIC}"\n')
    (run / "blob.bin").write_bytes(b"\x00\x01\x02secret")
    return run


def test_redacts_text_json_and_jsonl_without_touching_source(run: Path, tmp_path: Path) -> None:
    before = _files(run)
    out = tmp_path / "share"
    m = rr.redact_run(rr.Options(run, out, False, [], [], False, 10**6), [], [], False)
    assert _files(run) == before
    blob = "\n".join(p.read_text() for p in out.rglob("*") if p.is_file())
    for secret in (ANTHROPIC, GITHUB, PASSWORD, "abcDEF123456ghiJKL789mno"):
        assert secret not in blob
    summary = json.loads((out / "summary.json").read_text())
    assert summary["settings"] == {"api_key": "[REDACTED]", "input_tokens": 12, "token_method": "chars/4"}
    assert m["totals"]["fields"] == 1 and m["totals"]["secrets"] >= 4
    assert m["rescan"]["clean"] is True
    # unchanged files are copied byte for byte; json layout kept
    assert (out / "plan.json").read_bytes() == (run / "plan.json").read_bytes()
    assert (out / "summary.json").read_text().startswith("{\n  ")
    # events.jsonl: untouched lines verbatim, invalid line text-redacted
    lines = (out / "events.jsonl").read_text().splitlines()
    assert lines[2] == json.dumps({"event": "plain", "n": 1})
    assert lines[3].startswith("not json Authorization: Bearer [REDACTED]")


def test_manifest_lists_every_file_and_never_values(run: Path, tmp_path: Path) -> None:
    out = tmp_path / "share"
    rr.redact_run(rr.Options(run, out, False, [], [], False, 10**6), [], [], False)
    manifest_text = (out / "manifest.json").read_text()
    manifest = json.loads(manifest_text)
    assert manifest["tool"] == rr.TOOL
    by_path = {f["path"]: f for f in manifest["files"]}
    assert set(by_path) == set(_files(run))
    assert by_path["blob.bin"]["action"] == "dropped" and by_path["blob.bin"]["kind"] == "binary"
    assert by_path["plan.json"]["action"] == "copied"
    assert by_path["report.md"]["secrets"] == {"github-token": 1}
    assert not (out / "blob.bin").exists()
    assert ANTHROPIC not in manifest_text and PASSWORD not in manifest_text and str(run) not in manifest_text


def test_anonymize_paths(run: Path, tmp_path: Path) -> None:
    out = tmp_path / "share"
    m = rr.redact_run(rr.Options(run, out, True, [], [], False, 10**6), [], [], False)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["repo"] == "<REPO>" and summary["run_dir"] == "<RUN>"
    report = (out / "report.md").read_text()
    assert "<REPO>/pkg/api.py" in report and "/home/<USER>/project" in report
    events = (out / "events.jsonl").read_text()
    assert str(Path.home()) not in events and "<HOME>/venv/bin/python" in events
    assert m["totals"]["paths"] >= 5 and m["rescan"]["clean"]
    assert "<REPO>" in m["placeholders"]


def test_path_rule_respects_boundaries() -> None:
    red = rr.Redactor(rr.path_rules({"/x/proj/repo": "<REPO>"}), [])
    rep = rr.FileReport("f", "copied")
    assert red.text("/x/proj/repo/a.py /x/proj/repo2/b.py /x/proj/repo", rep) == \
        "<REPO>/a.py /x/proj/repo2/b.py <REPO>"
    assert rep.paths == 2


def test_drop_and_exclude(run: Path, tmp_path: Path) -> None:
    out = tmp_path / "share"
    m = rr.redact_run(rr.Options(run, out, False, ["snapshots", "events"], ["*.md"], True, 10**6), [], [], False)
    assert not (out / "snapshots").exists() and not (out / "events.jsonl").exists()
    assert not (out / "report.md").exists()
    assert (out / "blob.bin").read_bytes() == (run / "blob.bin").read_bytes()  # --keep-binary
    reasons = {f["path"]: f.get("reason") for f in m["files"]}
    assert reasons["events.jsonl"] == "--drop events" and reasons["report.md"] == "--exclude *.md"


def test_secret_key_detection() -> None:
    red = rr.Redactor([], ["my_custom"])
    for key in ("api_key", "apiKey", "ANTHROPIC_API_KEY", "password", "Authorization", "refresh_token",
                "client-secret", "my_custom"):
        assert red.is_secret_key(key), key
    for key in ("input_tokens", "token_method", "touches-auth", "author", "spec",
                "simple_salesforce/login.py::token_login::299#306"):
        assert not red.is_secret_key(key), key
    rep = rr.FileReport("f", "copied")
    assert red.json({"token": "[redacted]", "nested": [{"password": "abc"}]}, rep) == \
        {"token": "[redacted]", "nested": [{"password": "[REDACTED]"}]}
    assert rep.fields == 1


def test_bad_inputs(run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["redact", "--run-dir", str(tmp_path / "nope"), "--out", str(tmp_path / "o")]) == 2
    assert main(["redact", "--run-dir", str(run), "--out", str(run / "inside")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["redact", "--run-dir", str(empty), "--out", str(tmp_path / "o")]) == 2
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("precious")
    assert main(["redact", "--run-dir", str(run), "--out", str(other), "--force"]) == 2
    assert (other / "keep.txt").read_text() == "precious"
    err = capsys.readouterr().err
    assert "run dir not found" in err and "outside the run dir" in err and "not an earlier" in err


def test_cli_entry_and_force_replace(run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "share"
    argv = ["redact", "--run-dir", str(run), "--out", str(out), "--anonymize-paths", "--drop", "snapshots"]
    assert main(argv) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["out"] == str(out.resolve()) and res["rescan"]["clean"]
    assert res["totals"]["dropped"] == 3  # 2 snapshot files + binary
    assert main(argv) == 2  # exists, no --force
    capsys.readouterr()
    assert main(argv + ["--force"]) == 0
    assert not list(out.parent.glob(".share.redact-*"))  # temp dir cleaned up


def test_rescan_flags_residual_secrets(tmp_path: Path) -> None:
    out = tmp_path / "copy"
    out.mkdir()
    (out / "a.txt").write_text(f"leftover {GITHUB}\n")
    (out / "manifest.json").write_text("{}")
    res = rr.rescan(out, anonymize=False)
    assert res == {"clean": False, "findings": {"github-token": 1}, "files": ["a.txt"]}


def test_symlinks_are_not_followed(run: Path, tmp_path: Path) -> None:
    secret_file = tmp_path / "outside.txt"
    secret_file.write_text("outside")
    (run / "link.txt").symlink_to(secret_file)
    out = tmp_path / "share"
    m = rr.redact_run(rr.Options(run, out, False, [], [], False, 10**6), [], [], False)
    assert not (out / "link.txt").exists()
    assert {"path": "link.txt", "action": "skipped", "kind": "symlink",
            "reason": "symlinks are not copied"} in m["files"]


def test_fifo_is_skipped_not_read(run: Path, tmp_path: Path) -> None:
    # regression: read_bytes() on a FIFO blocked forever
    import os
    os.mkfifo(run / "pipe")
    out = tmp_path / "share"
    m = rr.redact_run(rr.Options(run, out, False, [], [], False, 10**6), [], [], False)
    assert not (out / "pipe").exists()
    assert {"path": "pipe", "action": "skipped", "kind": "special", "reason": "not a regular file"} in m["files"]
