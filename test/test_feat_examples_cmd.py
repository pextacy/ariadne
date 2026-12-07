"""Tests for the ``examples`` feature (ariadne/features/examples_cmd.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import examples_cmd as ex

DOC = '''Thing: does things.

ariadne prose-line at column zero is not an example

Usage::

    ariadne thing --run runs/x                 # JSON on stdout
    ariadne thing --grep "a # b" --format md   # quoted hash stays
    $ ariadne thing --long \\
        --continued yes                        # joined
    python -m ariadne other show --x 1
    ariadne ghost --flag                       # no such command
    ariadne thing --run runs/x                 # duplicate
'''
TREE = {"thing": set(), "other": {"show", "list"}}


def test_split_comment() -> None:
    assert ex.split_comment("thing --x 1   # note") == ("thing --x 1", "note")
    assert ex.split_comment("thing --grep 'a # b'") == ("thing --grep 'a # b'", "")
    assert ex.split_comment('thing "x # y" # real') == ('thing "x # y"', "real")
    assert ex.split_comment("thing --color=#fff") == ("thing --color=#fff", "")
    assert ex.split_comment("thing a\\ #b") == ("thing a\\ #b", "")


def test_extract_rules() -> None:
    found = ex.extract(DOC)
    argvs = [f["argv"] for f in found]
    assert "prose-line at column zero is not an example" not in argvs
    assert argvs[0] == "thing --run runs/x" and found[0]["comment"] == "JSON on stdout"
    assert argvs[1] == 'thing --grep "a # b" --format md'
    assert "thing --long --continued yes" in argvs
    assert "other show --x 1" in argvs and len(argvs) == 6


def test_extract_custom_prefix() -> None:
    text = "  ari thing --x\n  ariadne thing\n"
    assert [f["argv"] for f in ex.extract(text)] == ["thing"]
    assert len(ex.extract(text, ex.BASE_PREFIXES + ("ari ",))) == 2


def test_attribute() -> None:
    assert ex.attribute("other show --x", TREE) == ("other", "show")
    assert ex.attribute("other --x", TREE) == ("other", None)
    assert ex.attribute("thing show", TREE) == ("thing", None)


def test_build_catalog_dedupes_and_flags_stale() -> None:
    cat = ex.build_catalog([("a.py", DOC), ("thing description", "  ariadne thing --run runs/x\n")], TREE)
    runs = [e for e in cat if e["example"] == "ariadne thing --run runs/x"]
    assert len(runs) == 1 and runs[0]["sources"] == ["a.py", "thing description"]
    assert runs[0]["comment"] == "JSON on stdout"
    stale = [e for e in cat if e["stale"]]
    assert [e["command"] for e in stale] == ["ghost"] and cat[-1]["stale"]
    other = next(e for e in cat if e["command"] == "other")
    assert other["subcommand"] == "show"


def test_filter_catalog() -> None:
    cat = ex.build_catalog([("a.py", DOC)], TREE)
    assert {e["command"] for e in ex.filter_catalog(cat, commands=["other"], grep=None, tree=TREE)} == {"other"}
    assert len(ex.filter_catalog(cat, commands=["other list"], grep=None, tree=TREE)) == 0
    assert len(ex.filter_catalog(cat, commands=["other show"], grep=None, tree=TREE)) == 1
    hits = ex.filter_catalog(cat, commands=None, grep="JSON ON", tree=TREE)
    assert [e["comment"] for e in hits] == ["JSON on stdout"]
    with pytest.raises(ValueError):
        ex.filter_catalog(cat, commands=["nope"], grep=None, tree=TREE)
    with pytest.raises(ValueError):
        ex.filter_catalog(cat, commands=None, grep="(", tree=TREE)


def test_redaction() -> None:
    key = "sk-ant-" + "P0o9I8u7Y6t5R4e3"
    cat = ex.build_catalog([("a.py", f"    ariadne thing --key {key}   # token {key}\n")], TREE)
    assert key not in json.dumps(cat)


def test_render_md_and_sh() -> None:
    cat = ex.build_catalog([("a.py", DOC)], TREE)
    md = ex.render_md(cat, {"thing": "does 100%% of things"})
    assert md.startswith("# Ariadne examples") and "## `thing`" in md and "does 100% of things" in md
    assert "- `ariadne thing --run runs/x` - JSON on stdout" in md and "stale" in md
    sh = ex.render_sh(cat)
    assert sh.startswith("#!/bin/sh") and "\nexit 0\n" in sh
    body = [ln for ln in sh.splitlines()[1:] if ln.strip() and ln != "exit 0"]
    assert all(ln.startswith("#") for ln in body)  # nothing executable
    assert "# ariadne thing --run runs/x" in sh


def test_gather_sources_real_parser() -> None:
    sources, tree, helps = ex.gather_sources()
    assert "diffstat" in tree and "examples" in tree and helps["diffstat"]
    assert any(label == "ariadne/features/diffstat.py" for label, _ in sources)
    assert any(tree[c] for c in tree)  # nested subcommands exist


def test_real_catalog_covers_most_commands_and_has_no_stale() -> None:
    sources, tree, _ = ex.gather_sources()
    cat = ex.build_catalog(sources, tree)
    assert len(cat) > 100
    assert {e["command"] for e in cat if not e["stale"]} >= {"diffstat", "examples", "profile", "selftest"}


def test_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["examples", "--command", "diffstat", "--missing"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n_examples"] >= 3 and all(e["command"] == "diffstat" for e in data["examples"])
    assert "commands_without_examples" in data and data["n_total"] >= data["n_examples"]


def test_cli_md_sh_grep(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["examples", "--command", "examples", "--format", "md"]) == 0
    assert "## `examples`" in capsys.readouterr().out
    assert main(["examples", "--grep", "pstats", "--format", "sh"]) == 0
    out = capsys.readouterr().out
    assert "# ariadne profile --out" in out and "\nariadne " not in out
    assert main(["examples", "--grep", "zz-no-such-thing-zz"]) == 0
    assert json.loads(capsys.readouterr().out)["n_examples"] == 0


def test_cli_errors(tmp_path: Path) -> None:
    assert main(["examples", "--command", "no-such-command"]) == 2
    assert main(["examples", "--grep", "[unclosed"]) == 2
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"features": {"examples": {"prefixes": "notalist"}}}))
    assert main(["examples", "--config", str(cfg)]) == 2


def test_cli_config_prefixes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"features": {"examples": {"prefixes": ["uv run ariadne"]}}}))
    assert main(["examples", "--config", str(cfg), "--command", "diffstat"]) == 0
    assert json.loads(capsys.readouterr().out)["n_examples"] >= 3


def test_filter_catalog_blank_command_is_bad_input() -> None:
    # --command "" raised IndexError (an uncaught crash) instead of a ValueError (exit 2).
    cat = ex.build_catalog([("a.py", DOC)], TREE)
    with pytest.raises(ValueError, match="needs a command name"):
        ex.filter_catalog(cat, commands=["  "], grep=None, tree=TREE)
