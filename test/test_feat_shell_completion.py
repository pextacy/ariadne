"""Tests for ariadne.features.shell_completion (+ its argparse model). Offline, tmp_path only."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ariadne.cli import build_parser, main
from ariadne.features import _shell_completion_model as model
from ariadne.features import shell_completion as sc


@pytest.fixture(scope="module")
def root() -> model.Command:
    return model.ariadne_model()


@pytest.fixture(scope="module")
def scripts(root: model.Command) -> dict[str, str]:
    return {sh: sc.generate(sh, "ariadne", root) for sh in sc.SHELLS}


def _toy_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="toy")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("alpha", aliases=["al"], help="alpha things")
    a.add_argument("target", type=Path, help="file to read")
    a.add_argument("--level", choices=("low", "high", "$(touch pwned)"), default="low",
                   help="level (default: %(default)s)")
    a.add_argument("--tag", action="append", help="repeatable tag")
    a.add_argument("--quiet", action="store_true", help="say less")
    g = sub.add_parser("group", help="nested")
    gsub = g.add_subparsers(dest="action")
    gsub.add_parser("inner", help="inner cmd").add_argument("--out", type=Path)
    return p


def _top_level_names() -> list[str]:
    parser = build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return list(action.choices)


def test_model_reads_options_choices_paths_and_dedupes_aliases() -> None:
    cmd = model.build_command(_toy_parser())
    assert [c.name for c in cmd.walk()] == ["", "alpha", "group", "group inner"]
    alpha = cmd.children[0]
    opts = {o.dest: o for o in alpha.options}
    assert opts["target"].positional and opts["target"].is_path
    assert opts["level"].choices[:2] == ["low", "high"] and opts["level"].help == "level (default: low)"
    assert opts["tag"].repeatable and opts["tag"].takes_value
    assert not opts["quiet"].takes_value and not opts["quiet"].repeatable
    assert opts["help"].is_help
    assert alpha.help == "alpha things"
    assert cmd.children[1].children[0].flags[-1].is_path


def test_model_covers_every_ariadne_subcommand(root: model.Command) -> None:
    names = [c.path[0] for c in root.children]
    assert names == _top_level_names()
    assert {"completion", "index", "migrate", "features"} <= set(names)
    config = next(c for c in root.children if c.name == "config")
    assert {c.path[-1] for c in config.children} >= {"show", "get", "validate", "diff"}


@pytest.mark.parametrize("shell", sc.SHELLS)
def test_every_subcommand_appears_in_each_script(shell: str, scripts: dict[str, str]) -> None:
    text = scripts[shell]
    for name in _top_level_names():
        assert name in text, f"{name} missing from the {shell} script"
    assert "show" in text and "validate" in text  # nested `config` subcommands


def test_path_and_choice_options_complete_files_and_values(scripts: dict[str, str]) -> None:
    bash, zsh, fish = scripts["bash"], scripts["zsh"], scripts["fish"]
    assert '"index|--repo") COMPREPLY=( $(compgen -f -- "$cur") )' in bash
    assert '"index|--mode") COMPREPLY=( $(compgen -W "auto live offline" -- "$cur") )' in bash
    assert "'--repo[path to the target repository clone]:repo:_files'" in zsh
    assert ":mode:(auto live offline)" in zsh
    assert "-l repo -r -F" in fish and "-l mode -x -a 'auto live offline'" in fish


def test_bash_script_syntax() -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not installed")
    script = sc.generate("bash")
    proc = subprocess.run([bash, "-n"], input=script, text=True, capture_output=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


def test_zsh_script_syntax() -> None:
    zsh = shutil.which("zsh")
    if zsh is None:
        pytest.skip("zsh not installed")
    proc = subprocess.run([zsh, "-n"], input=sc.generate("zsh"), text=True, capture_output=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


def test_bash_completion_behaviour(tmp_path: Path) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not installed")
    script = tmp_path / "ariadne.bash"
    script.write_text(sc.generate("bash"))
    (tmp_path / "data.json").write_text("{}")
    driver = f"""
source {script}
t() {{ COMP_WORDS=("$@"); COMP_CWORD=$(( ${{#COMP_WORDS[@]}} - 1 )); COMPREPLY=(); _ariadne_complete;
      echo "${{COMPREPLY[*]}}"; }}
t ariadne time
t ariadne index --mode ""
t ariadne config ""
t ariadne config show --fl
t ariadne completion ""
t ariadne explain --run {tmp_path}/da
"""
    out = subprocess.run([bash, "-c", driver], text=True, capture_output=True, timeout=30)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert lines[0].split() == ["timeline", "timeout-audit"]
    assert lines[1].split() == ["auto", "live", "offline"]
    assert lines[2].split() == ["show", "get", "validate", "diff"]
    assert lines[3] == "--flat"
    assert lines[4].split() == ["bash", "fish", "zsh"]
    assert lines[5] == f"{tmp_path}/data.json"


def test_unsafe_tokens_are_never_spliced_into_scripts() -> None:
    cmd = model.build_command(_toy_parser())
    for shell in sc.SHELLS:
        text = sc.generate(shell, "toy", cmd)
        assert "touch pwned" not in text
        assert "low high" in text
    assert '"") echo "alpha group" ;;' in sc.generate("bash", "toy", cmd)  # the alias "al" is not listed


def test_bad_prog_and_shell_are_input_errors(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError):
        sc.generate("tcsh")
    assert main(["completion", "bash", "--prog", "ari; rm -rf /"]) == 2
    assert "--prog" in capsys.readouterr().err


def test_cli_stdout_and_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["completion", "fish"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# fish completion for ariadne") and "complete -c ariadne -f" in out
    target = tmp_path / "sub" / "_ari"
    assert main(["completion", "zsh", "--prog", "ari", "--out", str(target)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["shell"] == "zsh" and summary["n_top_level"] == len(_top_level_names())
    assert target.read_text().startswith("#compdef ari") and "compdef _ari ari" in target.read_text()


def test_path_returning_converter_counts_as_path_option() -> None:
    # Regression: `type=_path` (a function returning Path) was not seen as a path option, so
    # `--repo` completed nothing after cli.py switched from `type=Path`.
    def conv(text: str) -> Path:
        return Path(text)

    p = argparse.ArgumentParser()
    assert model._is_path(p.add_argument("--a", type=conv)) and not model._is_path(p.add_argument("--b", type=int))
