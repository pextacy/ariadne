"""Tests for the ``email`` feature (ariadne/features/email_report.py)."""
from __future__ import annotations

import json
from email import message_from_bytes, policy
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import email_report as er
from ariadne.features._run_digest_data import load_view

SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_run(root: Path, *, reason: str = "tests failed after batch: new failures: test_x <b>") -> Path:
    run = root / "run1"
    run.mkdir(parents=True)
    sites = [
        {"id": "pkg/a.py::f::1#3", "path": "pkg/a.py", "line": 3, "risk": "low", "risk_score": 0.1,
         "tags": ["pure-refactor"], "status": "applied", "skip_reason": ""},
        {"id": "pkg/pay.py::g::1#9", "path": "pkg/pay.py", "line": 9, "risk": "high", "risk_score": 0.9,
         "tags": ["touches-money"], "status": "skipped", "skip_reason": "needs a human"},
        {"id": "pkg/b.py::h::1#4", "path": "pkg/b.py", "line": 4, "risk": "medium", "risk_score": 0.5,
         "tags": [], "status": "rolled_back", "skip_reason": reason},
    ]
    plan = {"spec": {"id": "a-to-b", "title": "Move from a to b"}, "planner": "offline-rules", "batches": [
        {"id": "b01", "risk": "low", "site_ids": [sites[0]["id"]], "edits": [], "status": "kept",
         "test_result": {"passed": True, "summary": "10 passed in 0.5s"}},
        {"id": "b02", "risk": "medium", "site_ids": [sites[2]["id"]], "edits": [], "status": "rolled_back",
         "test_result": {"passed": False, "summary": "1 failed, 9 passed"}}]}
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"spec": "a-to-b", "dry_run": False, "sie_mode": "offline",
                                                  "eval": {"sites": {"recall": 0.75}}}))
    (run / "events.jsonl").write_text(json.dumps({"ts": 1, "event": "act.batch.rolled_back", "batch": "b02",
                                                  "reason": reason}) + "\n")
    (run / "diff.patch").write_text(f"--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+token = '{SECRET}'\n")
    return run


def _build(run: Path, **kw):
    base = dict(sender="ariadne@example.invalid", to=["dev@example.org"])
    return er.build_message(load_view(run), **{**base, **kw})


def test_message_structure_and_headers(tmp_path: Path) -> None:
    msg, parts = _build(make_run(tmp_path), cc=["lead@example.org"], date="Thu, 01 Jan 2026 00:00:00 +0000")
    assert msg.get_content_type() == "multipart/alternative"
    kinds = [p.get_content_type() for p in msg.iter_parts()]
    assert kinds == ["text/plain", "text/html"]
    h = er.headers(msg)
    assert h["To"] == "dev@example.org" and h["Cc"] == "lead@example.org"
    assert h["Date"] == "Thu, 01 Jan 2026 00:00:00 +0000"
    assert h["Message-ID"].endswith("@ariadne.invalid>") and h["X-Ariadne-Run"] == "run1"
    assert h["X-Ariadne-Spec"] == "a-to-b"
    assert parts["subject"].startswith("[Ariadne] a-to-b: 1/3 sites migrated, 1 kept, 1 rolled back")


def test_text_body_content(tmp_path: Path) -> None:
    _, parts = _build(make_run(tmp_path))
    text = parts["text"]
    assert "1 of 3 sites migrated, 2 left" in text and "tests green" in text
    assert "Rolled-back batches:" in text and "b02 (medium)" in text
    assert "pkg/pay.py:9 [high, skipped] tags: touches-money - needs a human" in text
    assert "Recall:" in text and "sites 75.0%" in text
    assert text.rstrip().endswith(er.FOOTER)


def test_html_alternative_is_escaped(tmp_path: Path) -> None:
    _, parts = _build(make_run(tmp_path), links={"report": "https://ci.example/run/1", "pr": "{PR_URL}"})
    page = parts["html"]
    assert page.startswith("<!DOCTYPE html>") and "test_x &lt;b&gt;" in page and "<b>" not in page
    assert '<a href="https://ci.example/run/1">' in page and "<li>pr: {PR_URL}</li>" in page


def test_roundtrip_parse_eml(tmp_path: Path) -> None:
    msg, parts = _build(make_run(tmp_path))
    data = er.to_bytes(msg, crlf=True)
    assert b"\r\n" in data and b"\n\n" not in data.replace(b"\r\n", b"")
    back = message_from_bytes(data, policy=policy.default)
    assert back["Subject"] == parts["subject"]
    assert back.get_body(("plain",)).get_content().replace("\r\n", "\n") == parts["text"]
    assert "<table>" in back.get_body(("html",)).get_content()


def test_attachment_redacted(tmp_path: Path) -> None:
    msg, parts = _build(make_run(tmp_path), attach=["diff", "report-md"])
    assert msg.get_content_type() == "multipart/mixed"
    atts = list(msg.iter_attachments())
    assert [a.get_filename() for a in atts] == ["diff.patch"]
    body = atts[0].get_content()
    body = body.decode() if isinstance(body, bytes) else body
    assert SECRET not in body and "[REDACTED]" in body
    status = {a["name"]: a["attached"] for a in parts["attachments"]}
    assert status == {"diff": True, "report-md": False}


def test_unknown_attachment_and_no_recipient(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    with pytest.raises(ValueError):
        _build(run, attach=["nope"])
    with pytest.raises(ValueError):
        _build(run, to=[])
    with pytest.raises(ValueError):
        _build(run, top=-1)


def test_secret_in_run_text_is_redacted(tmp_path: Path) -> None:
    _, parts = _build(make_run(tmp_path, reason=f"failed with {SECRET}"))
    assert SECRET not in parts["text"] and SECRET not in parts["html"]


@pytest.mark.parametrize("value,expected", [
    ("a@b.org", ["a@b.org"]),
    ("Dev Team <dev@example.org>, qa@example.org", ["Dev Team <dev@example.org>", "qa@example.org"]),
    (["x@y.io", "z@w.io"], ["x@y.io", "z@w.io"]),
])
def test_parse_addresses_ok(value, expected) -> None:
    assert er.parse_addresses(value, "--to") == expected


@pytest.mark.parametrize("value", ["not-an-address", "a@b.org\r\nBcc: evil@x.org", "@nohost", "a@"])
def test_parse_addresses_rejects(value) -> None:
    with pytest.raises(ValueError):
        er.parse_addresses(value, "--to")


def test_subject_header_injection_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _build(make_run(tmp_path), subject="hi\nBcc: x@y.org")


def test_cli_stdout_eml(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    assert main(["email", "--run", str(run), "--to", "dev@example.org", "--subject", "Status"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("From: Ariadne <ariadne@example.invalid>") and "Subject: Status" in out
    assert "Content-Type: multipart/alternative" in out and "\r\n" not in out


def test_cli_default_placeholders_and_json(tmp_path: Path, capsys) -> None:
    assert main(["email", "--run", str(make_run(tmp_path)), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["allowed"] is True and data["sent"] is False
    assert data["headers"]["To"] == "reviewers@example.invalid"
    assert "example.invalid" in data["headers"]["From"] and "<!DOCTYPE html>" in data["html"]


def test_cli_out_file(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    out = tmp_path / "mail" / "r.eml"
    assert main(["email", "--run", str(run), "--out", str(out), "--attach", "diff"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["written"] == str(out.resolve()) and info["bytes"] == out.stat().st_size
    assert message_from_bytes(out.read_bytes(), policy=policy.default)["X-Ariadne-Run"] == "run1"


def test_cli_refuses_run_artifact_and_bad_input(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    assert main(["email", "--run", str(run), "--out", str(run / "plan.json")]) == 2
    assert main(["email", "--run", str(run), "--out", str(tmp_path)]) == 2
    assert main(["email", "--run", str(tmp_path / "missing")]) == 2
    assert main(["email", "--run", str(run), "--from", "a@b.org, c@d.org"]) == 2
    capsys.readouterr()
    assert json.loads((run / "plan.json").read_text())["spec"]["id"] == "a-to-b"


def test_cli_guard_block_exits_1(tmp_path: Path, capsys, monkeypatch) -> None:
    import ariadne.features.pr_body as pb

    monkeypatch.setattr(pb, "screen", lambda cfg, text: {"allowed": False, "reasons": ["blocked"], "subject": text})
    out = tmp_path / "x.eml"
    assert main(["email", "--run", str(make_run(tmp_path)), "--out", str(out)]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["allowed"] is False and "subject" not in data["guard"] and not out.exists()


def test_never_sends() -> None:
    src = Path(er.__file__).read_text()
    assert "smtplib" not in src and "socket" not in src and "urllib" not in src


def test_display_name_with_comma_stays_one_recipient(tmp_path: Path) -> None:
    # An unquoted "Doe, Jane <j@x.org>" in the To: header parses as two recipients ("Doe" and Jane).
    to = er.parse_addresses('"Doe, Jane" <jane@example.org>', "--to")
    assert to == ['"Doe, Jane" <jane@example.org>']
    msg, _ = _build(make_run(tmp_path), to=to)
    parsed = message_from_bytes(er.to_bytes(msg), policy=policy.default)
    assert [(a.display_name, a.addr_spec) for a in parsed["To"].addresses] == [("Doe, Jane", "jane@example.org")]
