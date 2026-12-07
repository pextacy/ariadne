"""Tests for the scan-secrets feature (ariadne/features/secret_scan.py)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import secret_scan
from ariadne.features._secret_scan_detect import detect, mask

# Fake secrets are assembled at runtime so this file itself does not trip scanners.
AWS_ID = "AKIA" + "Q7XJ2M4N6P8R0T3V"
AWS_SECRET = "wJalrXUtnFEMI/K7MDENG/" + "bPxRfiCY9a8b7c6d5e"
GH_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
SLACK_TOKEN = "xoxb-" + "123456789012-1234567890123-AbCdEfGhIjKlMnOpQrStUvWx"
SLACK_HOOK = "https://hooks.slack.com/services/" + "T0123ABCD/B0456EFGH/aZ9yX8wV7uT6sR5qP4oN3mL2"
JWT = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0." + "dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"
URL_PW = "S3cr3tPassw0rd9"
API_KEY_VALUE = "Zx9" + "Qw8Er7Ty6Ui5Op4As3Df2"
PEM = ("-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEpAIBAAKCAQEAyn8YtjBWYz+uFd3GhpfAmIhy\n" * 3
       + "-----END RSA PRIVATE KEY-----\n")


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = main(["scan-secrets", *argv])
    return code, capsys.readouterr().out


def _json(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict]:
    code, out = _run(capsys, *argv)
    return code, json.loads(out)


def _kinds(report: dict) -> list[str]:
    return sorted(f["kind"] for f in report["findings"])


def test_detects_tokens_and_never_prints_values(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "settings.py"
    src.write_text(
        "import os\n"
        f"AWS_ID = '{AWS_ID}'\n"
        f"aws_secret_access_key = '{AWS_SECRET}'\n"
        f"GH = '{GH_TOKEN}'\n"
        f"SLACK = '{SLACK_TOKEN}'\n"
        f"HOOK = '{SLACK_HOOK}'\n"
        f"session = '{JWT}'\n"
        f"DB = 'postgres://admin:{URL_PW}@db.internal:5432/app'\n"
    )
    code, out = _run(capsys, str(src))
    assert code == 1
    for secret in (AWS_ID, AWS_SECRET, GH_TOKEN, SLACK_TOKEN, SLACK_HOOK, JWT, URL_PW):
        assert secret not in out
    report = json.loads(out)
    assert _kinds(report) == sorted(["aws-access-key-id", "aws-secret-access-key", "github-token", "slack-token",
                                     "slack-webhook-url", "jwt", "url-credentials"])
    by_kind = {f["kind"]: f for f in report["findings"]}
    assert by_kind["aws-access-key-id"]["line"] == 2
    assert by_kind["aws-access-key-id"]["column"] == 11
    assert by_kind["github-token"]["masked"].startswith("ghp_")
    assert by_kind["url-credentials"]["masked"] == "********"
    assert by_kind["github-token"]["fingerprint"] == hashlib.sha256(GH_TOKEN.encode()).hexdigest()
    assert "[REDACTED]" in by_kind["jwt"]["context"]


def test_private_key_block_is_one_multiline_finding(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "key.pem").write_text("# deploy key\n" + PEM)
    code, report = _json(capsys, str(tmp_path))
    assert code == 1
    [finding] = report["findings"]
    assert finding["kind"] == "private-key-block"
    assert finding["line"] == 2
    assert finding["length"] == len(PEM.rstrip("\n"))
    assert finding["masked"] == "-----BEGIN RSA PRIVATE KEY-----********"


def test_quoted_assignments_and_false_positives(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "conf.json").write_text(json.dumps({
        "api_key": API_KEY_VALUE,
        "token": hashlib.sha256(b"x").hexdigest(),       # a digest, not a secret
        "password": "changeme",                          # placeholder
        "url": "https://user:${DB_PASSWORD}@example.org/x",  # templated password
        "module": "ariadne.features.secret_scan",
    }, indent=2))
    code, report = _json(capsys, str(tmp_path))
    assert code == 1
    assert [(f["kind"], f["line"]) for f in report["findings"]] == [("high-entropy-assignment", 2)]


def test_overlapping_detectors_report_once_with_specific_kind() -> None:
    text = f'aws_access_key_id = "{AWS_ID}"\nheaders = {{"Authorization": "Bearer {GH_TOKEN}"}}\n'
    spans = detect(text)
    assert [s.kind for s in spans] == ["aws-access-key-id", "github-token"]
    assert text[spans[1].start:spans[1].end] == GH_TOKEN
    assert mask("short") == "********"


def test_run_dir_scan_skips_binary_and_ignored_dirs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = tmp_path / "run"
    (run / "snapshots" / "s001" / "files").mkdir(parents=True)
    (run / ".git").mkdir()
    (run / "events.jsonl").write_text(json.dumps({"event": "x", "msg": f"auth with {SLACK_TOKEN}"}) + "\n")
    (run / "diff.patch").write_text(f"--- a/c.py\n+++ b/c.py\n@@ -1 +1 @@\n-x = 1\n+KEY = '{AWS_ID}'\n")
    (run / "snapshots" / "s001" / "files" / "blob.bin").write_bytes(b"\0\1" + GH_TOKEN.encode())
    (run / ".git" / "config").write_text(f"token = {GH_TOKEN}\n")
    (run / "summary.json").write_text('{"ok": true}\n')
    code, report = _json(capsys, "--run-dir", str(run))
    assert code == 1
    assert report["n_files_scanned"] == 3
    assert {(Path(f["file"]).name, f["kind"]) for f in report["findings"]} == {
        ("events.jsonl", "slack-token"), ("diff.patch", "aws-access-key-id")}
    assert report["skipped"] == [{"file": str(run / "snapshots" / "s001" / "files" / "blob.bin"), "reason": "binary"}]


def test_baseline_roundtrip_and_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "a.env"
    target.write_text(f"GITHUB_TOKEN={GH_TOKEN}\nAWS={AWS_ID}\n")
    code, full = _json(capsys, str(target))
    assert code == 1 and len(full["findings"]) == 2
    base = tmp_path / "out" / "baseline.json"
    code, report = _json(capsys, str(target), "--write-baseline", str(base))
    assert code == 0 and report["baseline_written"]["n_fingerprints"] == 2
    assert GH_TOKEN not in base.read_text()

    code, report = _json(capsys, str(target), "--baseline", str(base))
    assert code == 0 and report["n_findings"] == 0 and report["n_baselined"] == 2

    txt = tmp_path / "baseline.txt"
    txt.write_text(f"# known\n{hashlib.sha256(GH_TOKEN.encode()).hexdigest()}  # test token\n")
    code, report = _json(capsys, str(target), "--baseline", str(txt))
    assert code == 1 and _kinds(report) == ["aws-access-key-id"]

    prev = tmp_path / "prev.json"
    prev.write_text(json.dumps(full))  # a previous report is a valid baseline
    assert _json(capsys, str(target), "--baseline", str(prev))[0] == 0


def test_inline_allow_marker_and_disable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "fixture.py"
    f.write_text(f"TOKEN = '{GH_TOKEN}'  # pragma: allowlist secret\nJWT = '{JWT}'\n")
    code, report = _json(capsys, str(f), "--disable", "jwt")
    assert code == 0
    assert report["n_allowed_inline"] == 1 and report["findings"] == []


def test_text_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "x.txt"
    f.write_text(f"\n\nkey {AWS_ID}\n")
    code, out = _run(capsys, str(f), "--format", "text")
    assert code == 1
    lines = out.strip().splitlines()
    assert lines[0].startswith(f"{f}:3:5: aws-access-key-id AKIA********")
    assert lines[-1].startswith("1 finding(s) in 1 file(s)")
    assert AWS_ID not in out


def test_clean_tree_exits_zero_and_writes_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "ok.py").write_text("def f(token):\n    return token.strip()\n")
    out = tmp_path / "report.json"
    code, report = _json(capsys, str(tmp_path / "src"), "--out", str(out))
    assert code == 0 and report["n_findings"] == 0 and report["n_files_scanned"] == 1
    assert json.loads(out.read_text())["n_findings"] == 0


@pytest.mark.parametrize("argv", [[], ["does-not-exist-xyz"], ["--run-dir", "missing-run-dir-xyz"]])
def test_bad_input_exits_2(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["scan-secrets", *argv]) == 2
    assert "error" in capsys.readouterr().err


def test_invalid_baseline_exits_2(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("nothing here\n")
    bad = tmp_path / "bad.json"
    bad.write_text('["not-a-hash"]')
    assert main(["scan-secrets", str(tmp_path / "a.txt"), "--baseline", str(bad)]) == 2
    assert main(["scan-secrets", str(tmp_path / "a.txt"), "--baseline", str(tmp_path / "nope.json")]) == 2


def test_load_baseline_rejects_wrong_shape(tmp_path: Path) -> None:
    p = tmp_path / "b.json"
    p.write_text('{"something": 1}')
    with pytest.raises(ValueError):
        secret_scan.load_baseline(p)


def test_symlinked_and_unreadable_dirs_are_listed_as_skipped(tmp_path: Path) -> None:
    # Regression: symlinked sub-directories and unreadable directories vanished from the
    # scan without a trace, so a clean report could hide files that were never read.
    import os

    root = tmp_path / "tree"
    (root / "locked").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    (root / "link").symlink_to(tmp_path / "elsewhere")
    opts = {**secret_scan.DEFAULTS}
    os.chmod(root / "locked", 0)
    try:
        report = secret_scan.scan_paths([root], opts, set())
    finally:
        os.chmod(root / "locked", 0o755)
    reasons = {Path(s["file"]).name: s["reason"] for s in report["skipped"]}
    assert reasons["link"] == "symlink"
    if os.geteuid() != 0:
        assert reasons["locked"].startswith("unreadable")
