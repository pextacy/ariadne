"""Tests for ``ariadne preview`` (ariadne/features/preview_rewrite.py): in-memory rule previews."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import preview_rewrite as PR
from ariadne.pipeline import load_spec

SOURCE = "import requests\n\n\ndef fetch(url):\n    return requests.get(url, allow_redirects=False)\n"
CFG: dict = {"planner": {"mode": "offline-rules"}}


def _spec(tmp_path: Path, rules: list[dict] | None = None) -> Path:
    data = {
        "id": "req-to-httpx", "title": "requests to httpx", "description": "swap the client",
        "source_api": ["requests.get", "requests.Session"], "target_api": ["httpx.get", "httpx.Client"],
        "rules": rules if rules is not None else [
            {"scope": "keep", "file_match": r"^\s*import\s+zeep\b", "note": "zeep needs requests"},
            {"scope": "line", "match": r"\brequests\.get\(", "replace": "httpx.get(", "note": "get"},
            {"scope": "line", "match": r"\ballow_redirects=", "replace": "follow_redirects=", "note": "redirects"},
            {"scope": "line", "match": r"\brequests\.Session\b", "replace": "httpx.Client", "note": "session"},
        ],
    }
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(data))
    return p


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def test_preview_rewrites_call_and_import(tmp_path: Path) -> None:
    spec = load_spec(_spec(tmp_path))
    [fp] = PR.preview_texts({"m.py": SOURCE}, spec, CFG)
    assert fp.changed and fp.parses is True
    assert "return httpx.get(url, follow_redirects=False)" in fp.result
    assert "import httpx" in fp.result and "import requests" not in fp.result
    assert fp.edits and all("offline-rules" in e["rationale"] for e in fp.edits)


def test_rule_hits_count_matching_lines(tmp_path: Path) -> None:
    spec = load_spec(_spec(tmp_path))
    text = SOURCE + "s = requests.Session()\nt = requests.Session()\n"
    hits = {h["note"]: h["hits"] for h in PR.rule_hits("m.py", text, spec)}
    assert hits == {"zeep needs requests": 0, "get": 1, "redirects": 1, "session": 2}


def test_keep_rule_leaves_file_unchanged(tmp_path: Path) -> None:
    spec = load_spec(_spec(tmp_path))
    [fp] = PR.preview_texts({"m.py": "import zeep\n" + SOURCE}, spec, CFG)
    assert not fp.changed and fp.kept == "zeep needs requests" and fp.edits == []


def test_no_match_gives_empty_diff(tmp_path: Path) -> None:
    spec = load_spec(_spec(tmp_path))
    previews = PR.preview_texts({"m.py": "x = 1\n"}, spec, CFG)
    assert not previews[0].changed
    assert PR.unified_diff(previews, 3) == ""


def test_non_python_file_gets_line_rules_only(tmp_path: Path) -> None:
    spec = load_spec(_spec(tmp_path))
    [fp] = PR.preview_texts({"README.md": "call requests.get(url)\nimport requests\n"}, spec, CFG)
    assert fp.result == "call httpx.get(url)\nimport requests\n"
    assert fp.parses is None


def test_cli_diff_never_writes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = _write(tmp_path, "m.py", SOURCE)
    assert main(["preview", "--spec", str(_spec(tmp_path)), str(f)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("--- a/") and "+    return httpx.get(url, follow_redirects=False)" in out
    assert f.read_text() == SOURCE


def test_cli_stdin_json(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(SOURCE))
    assert main(["preview", "--spec", str(_spec(tmp_path)), "--stdin", "--name", "snip.py", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n_changed"] == 1 and data["broken"] == []
    assert data["files"][0]["path"] == "snip.py"
    assert {r["note"]: r["hits"] for r in data["rule_totals"]}["get"] == 1
    assert "b/snip.py" in data["diff"]


def test_cli_check_exit_codes(tmp_path: Path) -> None:
    spec = str(_spec(tmp_path))
    changed = _write(tmp_path, "a.py", SOURCE)
    clean = _write(tmp_path, "b.py", "x = 1\n")
    assert main(["preview", "--spec", spec, str(changed), "--check"]) == 1
    assert main(["preview", "--spec", spec, str(clean), "--check"]) == 0


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = str(_spec(tmp_path))
    assert main(["preview", "--spec", spec]) == 2
    assert main(["preview", "--spec", spec, str(tmp_path / "missing.py")]) == 2
    f = _write(tmp_path, "a.py", SOURCE)
    assert main(["preview", "--spec", spec, str(f), "--stdin"]) == 2
    assert "error" in capsys.readouterr().err


def test_invalid_rule_regex_is_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = _spec(tmp_path, [{"scope": "line", "match": "(", "replace": "x"}])
    f = _write(tmp_path, "a.py", SOURCE)
    assert main(["preview", "--spec", str(spec), str(f)]) == 2
    assert "invalid regex" in capsys.readouterr().err
