"""Tests for ariadne.features.cli_docs (``ariadne cli-docs``). Offline, tmp_path only."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pytest

from ariadne.cli import build_parser, main
from ariadne.features import _shell_completion_model as model
from ariadne.features import cli_docs as cd


def _toy_root() -> model.Command:
    p = argparse.ArgumentParser(prog="ariadne", description="Toy CLI.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("index", help="core index")
    c.add_argument("--repo", type=Path, required=True, help="repo | with pipe")
    f = sub.add_parser("timeline", help="feature cmd <b>")
    f.add_argument("--format", choices=("json", "text"), default="json", help="format (default: %(default)s)")
    f.add_argument("--top", type=int, default=10, help="rows")
    f.add_argument("--check", action="store_true", help="exit 1 on problems")
    g = sub.add_parser("config", help="config tools", description="Line one.\nLine two.")
    gs = g.add_subparsers(dest="action")
    gs.add_parser("show", help="show it").add_argument("key", help="dotted key")
    return model.build_command(p)


CATALOG = {"features": [
    {"module": "timeline", "name": "timeline", "summary": "analyse events & time", "commands": ["timeline"]},
    {"module": "config_tools", "name": "config", "summary": "config tools", "commands": ["config"]},
    {"module": "spec_pack_x", "name": "spec-pack-x", "summary": "a spec pack", "commands": []},
], "errors": {"broken": "ImportError: nope"}}


def test_reference_groups_core_and_feature_commands() -> None:
    ref = cd.build_reference(_toy_root(), CATALOG)
    assert [d["name"] for d in ref["core"]] == ["index"]
    assert [(f["name"], [d["name"] for d in f["commands"]]) for f in ref["features"]] == \
        [("timeline", ["timeline"]), ("config", ["config"])]
    assert ref["n_commands"] == 4  # index, timeline, config, config show
    assert ref["no_command_features"] == [{"name": "spec-pack-x", "summary": "a spec pack"}]
    assert ref["errors"] == {"broken": "ImportError: nope"}


def test_argument_rows_have_defaults_choices_and_expanded_help() -> None:
    ref = cd.build_reference(_toy_root(), CATALOG)
    rows = {r["argument"]: r for r in ref["features"][0]["commands"][0]["arguments"]}
    assert "-h, --help" not in rows
    assert rows["--format FORMAT"]["default"] == "json" and rows["--format FORMAT"]["choices"] == "json, text"
    assert rows["--format FORMAT"]["help"] == "format (default: json)"
    assert rows["--top TOP"]["default"] == "10"
    assert rows["--check"]["default"] == ""
    core = {r["argument"]: r for r in ref["core"][0]["arguments"]}
    assert core["--repo REPO"]["required"] == "yes"


def test_markdown_toc_links_resolve_and_tables_escape_pipes() -> None:
    md = cd.render_markdown(cd.build_reference(_toy_root(), CATALOG))
    links = set(re.findall(r"\]\(#([\w-]+)\)", md))
    anchors = set(re.findall(r'<a id="([\w-]+)"></a>', md))
    assert links and links <= anchors
    assert {"cmd-index", "cmd-timeline", "cmd-config", "cmd-config-show"} <= anchors
    assert "repo \\| with pipe" in md
    assert "### Feature `timeline`" in md and "##### `ariadne config show`" in md
    assert "```text\nLine one.\nLine two.\n```" in md  # multi-line description kept verbatim
    assert "## Plug-ins without commands" in md and "## Plug-ins that failed to load" in md


def test_html_is_escaped_and_complete() -> None:
    page = cd.render_html(cd.build_reference(_toy_root(), CATALOG))
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")
    assert "feature cmd &lt;b&gt;" in page and "<b>" not in page
    assert "analyse events &amp; time" in page
    assert 'id="cmd-config-show"' in page and 'href="#cmd-config-show"' in page
    assert page.count("<section") == page.count("</section>") == 4


def test_only_filters_and_rejects_unknown_commands() -> None:
    ref = cd.build_reference(_toy_root(), CATALOG, only=["timeline"])
    assert ref["core"] == [] and [f["name"] for f in ref["features"]] == ["timeline"]
    assert ref["no_command_features"] == [] and ref["errors"] == {}
    with pytest.raises(ValueError, match="unknown command"):
        cd.build_reference(_toy_root(), CATALOG, only=["nope"])


def test_real_cli_reference_covers_every_command() -> None:
    text, ref = cd.generate("md")
    parser = build_parser()
    names = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices
    for name in names:
        assert f"`ariadne {name}`" in text, name
    assert {d["name"] for d in ref["core"]} == {"index", "search", "plan", "migrate", "eval", "guard-check",
                                                "features"}
    assert any(f["name"] == "cli-docs" for f in ref["features"])
    with pytest.raises(ValueError):
        cd.generate("pdf")


def test_cli_markdown_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["cli-docs", "--only", "index", "--only", "cli-docs"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# ariadne CLI reference")
    assert "`ariadne index`" in out and "`ariadne cli-docs`" in out and "`ariadne search`" not in out


def test_cli_html_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "docs" / "cli.html"
    assert main(["cli-docs", "--format", "html", "--out", str(target)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["format"] == "html" and summary["n_core"] == 7 and summary["n_commands"] > 50
    assert target.read_text().startswith("<!DOCTYPE html>")


def test_cli_rejects_bad_input(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["cli-docs", "--only", "does-not-exist"]) == 2
    assert "unknown command" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["cli-docs", "--format", "pdf"])
