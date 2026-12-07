"""Tests for ariadne.features.man_pages (``ariadne man``). Offline, tmp_path only."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _shell_completion_model as model
from ariadne.features import man_pages as mp


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = main(["man", *argv])
    return rc, capsys.readouterr().out


def _toy_root() -> model.Command:
    p = argparse.ArgumentParser(prog="ariadne", description="Toy CLI.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("index", help="core index")
    c.add_argument("--repo", type=Path, required=True, help="repo path")
    f = sub.add_parser("timeline", help="feature cmd", description="Multi\n\n    indented example\n")
    f.add_argument("--format", choices=("json", "text"), default="json", help="format")
    f.add_argument("--only", action="append", help="pick one")
    f.add_argument("target", help="what to show")
    g = sub.add_parser("config", help="config tools")
    gs = g.add_subparsers(dest="action")
    gs.add_parser("show", help="show it").add_argument("key", help="dotted key")
    return model.build_command(p)


def _ctx(root: model.Command, owner: dict | None = None) -> dict:
    return {"section": "1", "date": "2026-01-02", "manual": "Ariadne Manual", "version": "9.9",
            "owner": owner or {}, "names": {c.path[-1] for c in root.children}}


def test_escape_backslash_and_hyphen() -> None:
    assert mp.roff_escape("a\\b") == "a\\eb"
    assert mp.roff_escape("--repo") == "\\-\\-repo"


def test_escape_leading_dot_and_quote_on_every_line() -> None:
    out = mp.roff_escape(".TH evil\n'br\nok .mid")
    assert out.split("\n") == ["\\&.TH evil", "\\&'br", "ok .mid"]


def test_escape_non_ascii_becomes_ascii_glyphs() -> None:
    out = mp.roff_escape("a — b → c é")
    assert "\\(em" in out and "\\(->" in out and "\\[u00E9]" in out
    assert out.isascii()


def test_escape_drops_control_characters() -> None:
    assert mp.roff_escape("a\x00b\x1bc") == "abc"


def test_escape_backslash_before_hyphen_order() -> None:
    # the backslash must be escaped first, or \- would become \e-
    assert mp.roff_escape("\\-") == "\\e\\-"


def test_quote_arg_doubles_quotes() -> None:
    assert mp._quote_arg('say "hi"') == '"say ""hi"""'


def test_prose_paragraphs_bullets_and_blocks() -> None:
    lines = mp.prose("Intro ``code`` here.\n\nUsage::\n\n    ariadne x --y\n\n* item one\n  continued\n- item two\n")
    text = "\n".join(lines)
    assert "\\fBcode\\fR" in text
    assert ".nf" in lines and ".fi" in lines and "ariadne x \\-\\-y" in lines
    assert text.count(".IP \\(bu 2") == 2
    assert "item one continued" in text
    assert "Usage:" in text and "Usage::" not in text


def test_prose_redacts_secrets() -> None:
    text = "\n".join(mp.prose("key sk-ant-api03-" + "A" * 40))
    assert "AAAAAAAAAAAAAAAAAAAA" not in text


def test_page_name() -> None:
    assert mp.page_name(None) == "ariadne"
    assert mp.page_name("config show") == "ariadne-config-show"


def test_command_page_sections_and_options() -> None:
    root = _toy_root()
    page = mp.command_page(root.children[1], _ctx(root))
    assert page.startswith('.TH "ARIADNE\\-TIMELINE" 1 "2026-01-02" "ariadne 9.9" "Ariadne Manual"')
    for sec in (".SH NAME", ".SH SYNOPSIS", ".SH DESCRIPTION", ".SH ARGUMENTS", ".SH OPTIONS", ".SH SEE ALSO"):
        assert sec in page
    assert "\\fB\\-\\-format\\fR \\fIFORMAT\\fR" in page
    assert "choices: json, text" in page and "default: json" in page and "repeatable" in page
    assert "\\fItarget\\fR" in page
    assert "\\-h" not in page.split(".SH OPTIONS")[1]  # help option omitted


def test_required_option_marked() -> None:
    root = _toy_root()
    page = mp.command_page(root.children[0], _ctx(root))
    assert "required" in page
    assert "A core command" in page


def test_nested_subcommands_section() -> None:
    root = _toy_root()
    page = mp.command_page(root.children[2], _ctx(root))
    assert ".SH SUBCOMMANDS" in page and '.SS "ariadne config show"' in page
    assert "\\fIkey\\fR" in page


def test_feature_page_has_details_and_see_also() -> None:
    root = _toy_root()
    owner = {"timeline": {"name": "timeline", "module": "timeline", "summary": "events", "doc": "Doc ``x``.",
                          "commands": ["timeline", "index"]}}
    page = mp.command_page(root.children[1], _ctx(root, owner))
    assert ".SH DETAILS" in page and "\\fBx\\fR" in page
    assert ".SH FEATURE" in page and "ariadne/features/timeline.py" in page
    assert "\\fBariadne\\-index\\fR(1)" in page


def test_overview_lists_core_and_feature_commands() -> None:
    root = _toy_root()
    owner = {"timeline": {"name": "t", "module": "t", "summary": "", "doc": "", "commands": ["timeline"]}}
    page = mp.overview_page(root, _ctx(root, owner))
    assert '.SS "Core commands"' in page and '.SS "Feature commands"' in page
    assert page.index("\\fBindex\\fR") < page.index('.SS "Feature commands"') < page.index("\\fBtimeline\\fR")
    assert ".SH FILES" in page


def test_find_command_accepts_page_names_and_suggests() -> None:
    root = _toy_root()
    assert mp.find_command(root, "ariadne-index.1").name == "index"
    with pytest.raises(ValueError, match="did you mean timeline"):
        mp.find_command(root, "timelin")


def test_header_date_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    assert mp.header_date("2020-01-01") == "2020-01-01"
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    assert mp.header_date(None) == "1970-01-01"
    monkeypatch.delenv("SOURCE_DATE_EPOCH")
    assert len(mp.header_date(None)) == 10


def test_cli_overview_on_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--date", "2026-12-07")
    assert rc == 0
    assert out.startswith('.TH "ARIADNE" 1 "2026-12-07"')
    assert "\\fBman\\fR" in out and "\\fBdoctor\\fR" in out
    assert out.isascii()


def test_cli_single_page(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "doctor", "--date", "2026-12-07")
    assert rc == 0 and '"ARIADNE\\-DOCTOR"' in out and ".SH DETAILS" in out


def test_cli_unknown_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["man", "doctr"]) == 2
    assert "did you mean doctor" in capsys.readouterr().err


def test_cli_list(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--list")
    data = json.loads(out)
    assert rc == 0 and data["pages"][0] == "ariadne.1" and "ariadne-man.1" in data["pages"]
    assert data["n_pages"] == len(data["pages"])


def test_cli_out_writes_all_pages_deterministically(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--out", str(tmp_path / "a"), "--date", "2026-12-07")
    summary = json.loads(out)
    files = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert rc == 0 and files == summary["pages"] and "ariadne.1" in files and "ariadne-config.1" in files
    _run(capsys, "--out", str(tmp_path / "b"), "--date", "2026-12-07")
    for name in files:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_cli_out_single_page_and_section(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "runs", "--out", str(tmp_path), "--section", "1p")
    assert rc == 0 and json.loads(out)["pages"] == ["ariadne-runs.1p"]
    assert ' 1p "' in (tmp_path / "ariadne-runs.1p").read_text()


def test_cli_out_must_be_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "file"
    f.write_text("x")
    assert main(["man", "--out", str(f)]) == 2
    assert "must be a directory" in capsys.readouterr().err


def test_cli_bad_section() -> None:
    assert main(["man", "--section", "x;rm"]) == 2


def test_every_generated_page_is_ascii_and_has_no_unescaped_macro_lines(tmp_path: Path,
                                                                         capsys: pytest.CaptureFixture[str]) -> None:
    _run(capsys, "--out", str(tmp_path), "--date", "2026-12-07")
    known = (".TH", ".SH", ".SS", ".TP", ".PP", ".IP", ".RS", ".RE", ".nf", ".fi", ".B ", ".br", '.\\"')
    for page in tmp_path.iterdir():
        text = page.read_text(encoding="ascii")
        for line in text.splitlines():
            if line.startswith((".", "'")):
                assert line.startswith(known), (page.name, line)


@pytest.mark.skipif(shutil.which("mandoc") is None, reason="mandoc not installed")
def test_mandoc_lint_clean(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run(capsys, "--out", str(tmp_path), "--date", "2026-12-07")
    pages = sorted(str(p) for p in tmp_path.iterdir())
    proc = subprocess.run(["mandoc", "-T", "lint", "-W", "warning", *pages], capture_output=True, text=True,
                          timeout=120)
    assert proc.stdout.strip() == "" and proc.stderr.strip() == ""


def test_zero_default_is_shown() -> None:
    p = argparse.ArgumentParser(prog="ariadne")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("x", help="x").add_argument("--top", type=int, default=0, help="how many")
    root = model.build_command(p)
    assert "default: 0" in mp.command_page(root.children[0], _ctx(root))


def test_header_date_survives_out_of_range_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "9" * 30)
    assert len(mp.header_date(None)) == 10


def test_cli_out_refuses_symlinked_page(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    out = tmp_path / "man1"
    out.mkdir()
    (out / "ariadne.1").symlink_to(victim)
    rc, _ = _run(capsys, "--out", str(out))
    assert rc == 2 and victim.read_text() == "keep"
