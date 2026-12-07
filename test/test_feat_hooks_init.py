"""Tests for the ``hooks-init`` feature (ariadne/features/hooks_init.py). Offline, tmp_path only, no git."""
from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from ariadne.cli import main
from ariadne.features import hooks_init as hi

SPEC = "specs/requests-to-httpx.json"


def cli(capsys, *argv: str) -> tuple[int, str]:
    rc = main(["hooks-init", *argv])
    return rc, capsys.readouterr().out


def hooks_of(text: str) -> list[dict]:
    return yaml.safe_load(text)["repos"][0]["hooks"]


def test_default_prints_precommit_yaml_with_all_hooks(capsys) -> None:
    rc, out = cli(capsys, "--spec", SPEC)
    assert rc == 0
    doc = yaml.safe_load(out)
    assert doc["repos"][0]["repo"] == "local"
    hooks = hooks_of(out)
    assert [h["id"] for h in hooks] == ["ariadne-spec-lint", "ariadne-scan-secrets", "ariadne-residue"]
    assert all(h["language"] == "system" for h in hooks)
    res = hooks[2]
    assert shlex.split(res["entry"]) == ["python", "-m", "ariadne", "residue", "--repo", ".", "--spec", SPEC,
                                         "--offline"]
    assert res["pass_filenames"] is False and res["files"] == r"\.py$"
    assert hooks[0]["files"] == r"^specs/.*\.json$" and hooks[1]["types"] == ["text"]


def test_residue_left_out_without_spec(capsys) -> None:
    rc, out = cli(capsys)
    assert rc == 0
    assert [h["id"] for h in hooks_of(out)] == ["ariadne-spec-lint", "ariadne-scan-secrets"]
    assert "# note: residue hook left out" in out


def test_explicit_residue_without_spec_is_an_error() -> None:
    assert main(["hooks-init", "--hooks", "residue"]) == 2


def test_hook_selection_and_order(capsys) -> None:
    rc, out = cli(capsys, "--hooks", "scan-secrets,spec-lint")
    assert rc == 0 and [h["id"] for h in hooks_of(out)] == ["ariadne-spec-lint", "ariadne-scan-secrets"]


def test_python_and_specs_dir_and_quoting(capsys) -> None:
    rc, out = cli(capsys, "--python", ".venv/bin/python", "--specs-dir", "migrations/specs", "--spec",
                  "migrations/my spec.json")
    assert rc == 0
    hooks = hooks_of(out)
    assert all(shlex.split(h["entry"])[0] == ".venv/bin/python" for h in hooks)
    assert hooks[0]["files"] == r"^migrations/specs/.*\.json$"
    assert shlex.split(hooks[2]["entry"])[7] == "migrations/my spec.json"


def test_generated_yaml_regex_matches_expected_paths(capsys) -> None:
    import re
    _, out = cli(capsys, "--spec", SPEC)
    files = hooks_of(out)[0]["files"]
    assert re.search(files, "specs/x.json") and not re.search(files, "other/specs/x.json")
    assert not re.search(files, "specs/x.yaml")


def test_validate_precommit_detects_problems() -> None:
    assert hi.validate_precommit("repos: []\n", ["spec-lint"])
    text, _ = hi.render_precommit(["spec-lint"], python="python", spec=None, specs_dir="specs")
    assert hi.validate_precommit(text, ["spec-lint"]) == []
    assert hi.validate_precommit(text.replace("language: system", "language: python"), ["spec-lint"])
    assert hi.validate_precommit(text, ["spec-lint", "scan-secrets"])


def test_all_named_commands_exist() -> None:
    files = hi.generate("both", list(hi.HOOKS), python="python", spec=SPEC, specs_dir="specs")
    assert hi.unknown_commands("".join(files.values())) == []
    assert hi.unknown_commands("python -m ariadne no-such-command") == ["no-such-command"]


def test_script_content(capsys) -> None:
    rc, out = cli(capsys, "--kind", "script", "--spec", SPEC)
    assert rc == 0 and out.startswith("#!/bin/sh\n")
    assert 'PY="${ARIADNE_PYTHON:-python}"' in out
    assert "git diff --cached --name-only -z --diff-filter=ACMR" in out
    assert "xargs -0 \"$PY\" -m ariadne spec-lint" in out and "-m ariadne scan-secrets" in out
    assert f"SPEC={SPEC}\n" in out and 'residue --repo . --spec "$SPEC" --offline' in out
    assert out.rstrip().endswith('exit "$status"')
    for forbidden in ("git commit", "git push", "git reset", "git add", "git checkout", "git stash"):
        assert forbidden not in out


def test_script_quotes_spec_with_spaces(capsys) -> None:
    _, out = cli(capsys, "--kind", "script", "--spec", "specs/my spec.json")
    assert "SPEC='specs/my spec.json'\n" in out


@pytest.mark.skipif(shutil.which("sh") is None, reason="no sh")
@pytest.mark.parametrize("spec", [SPEC, "specs/it's a spec.json"])
def test_script_is_valid_sh(tmp_path: Path, capsys, spec: str) -> None:
    _, out = cli(capsys, "--kind", "script", "--spec", spec)
    f = tmp_path / "hook.sh"
    f.write_text(out)
    proc = subprocess.run(["sh", "-n", str(f)], capture_output=True, text=True)   # syntax check only
    assert proc.returncode == 0, proc.stderr


def test_both_printed_with_headers(capsys) -> None:
    rc, out = cli(capsys, "--kind", "both", "--spec", SPEC)
    assert rc == 0
    assert "# ==> .pre-commit-config.yaml <==" in out and "# ==> ariadne-pre-commit.sh <==" in out


def test_write_file_and_refuse_overwrite(tmp_path: Path, capsys) -> None:
    out = tmp_path / ".pre-commit-config.yaml"
    rc, summary = cli(capsys, "--spec", SPEC, "--out", str(out))
    data = json.loads(summary)
    assert rc == 0 and data["written"] == [str(out.resolve())] and data["installed"] is False
    assert yaml.safe_load(out.read_text())["repos"][0]["repo"] == "local"
    out.write_text("mine\n")
    assert main(["hooks-init", "--spec", SPEC, "--out", str(out)]) == 2
    assert out.read_text() == "mine\n"
    assert main(["hooks-init", "--spec", SPEC, "--out", str(out), "--force"]) == 0
    assert out.read_text() != "mine\n"


def test_write_into_directory_uses_default_name(tmp_path: Path, capsys) -> None:
    rc, _ = cli(capsys, "--kind", "script", "--out", str(tmp_path))
    f = tmp_path / "ariadne-pre-commit.sh"
    assert rc == 0 and f.is_file() and f.stat().st_mode & 0o111


def test_write_both_into_directory(tmp_path: Path, capsys) -> None:
    out = tmp_path / "hooks"
    rc, summary = cli(capsys, "--kind", "both", "--spec", SPEC, "--out", str(out))
    assert rc == 0 and len(json.loads(summary)["written"]) == 2
    assert (out / ".pre-commit-config.yaml").is_file() and (out / "ariadne-pre-commit.sh").is_file()
    assert main(["hooks-init", "--kind", "both", "--spec", SPEC, "--out", str(out)]) == 2


def test_both_refuses_file_out(tmp_path: Path) -> None:
    f = tmp_path / "file"
    f.write_text("x")
    assert main(["hooks-init", "--kind", "both", "--out", str(f)]) == 2


@pytest.mark.parametrize("rel", [".git/hooks/pre-commit", "repo/.git/hooks", "repo/.git"])
def test_never_writes_into_git_dir(tmp_path: Path, rel: str) -> None:
    target = tmp_path / rel
    assert main(["hooks-init", "--kind", "script", "--out", str(target), "--force"]) == 2
    assert not any(p.name == ".git" for p in tmp_path.rglob("*"))


@pytest.mark.parametrize("argv", [
    ["--hooks", "lint"],
    ["--hooks", ""],
    ["--spec", "/abs/spec.json"],
    ["--spec", "../spec.json"],
    ["--python", "python; rm -x"],
    ["--python", "my python"],
    ["--specs-dir", "../specs"],
])
def test_bad_input(argv: list[str]) -> None:
    assert main(["hooks-init", *argv]) == 2


def test_config_defaults(tmp_path: Path, capsys) -> None:
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"features": {"hooks-init": {"python": "python3.12", "hooks": ["scan-secrets"]}}}))
    rc, out = cli(capsys, "--config", str(cfg))
    hooks = hooks_of(out)
    assert rc == 0 and [h["id"] for h in hooks] == ["ariadne-scan-secrets"]
    assert hooks[0]["entry"].startswith("python3.12 -m ariadne")


def test_deterministic(capsys) -> None:
    assert cli(capsys, "--kind", "both", "--spec", SPEC) == cli(capsys, "--kind", "both", "--spec", SPEC)


def test_feature_registered() -> None:
    from ariadne.features import catalog

    cat = catalog()
    assert any(f["name"] == "hooks-init" for f in cat["features"]) and "hooks_init" not in cat["errors"]


def test_never_writes_through_a_dangling_symlink_into_git(tmp_path: Path) -> None:
    hooks = tmp_path / "repo" / ".git" / "hooks"
    hooks.mkdir(parents=True)
    out = tmp_path / "out"
    out.mkdir()
    (out / hi.FILES["script"]).symlink_to(hooks / "pre-commit")
    rc = main(["hooks-init", "--kind", "both", "--spec", SPEC, "--out", str(out), "--force"])
    assert rc == 2 and not (hooks / "pre-commit").exists()


def test_specs_dir_dot_regex_matches_root_json() -> None:
    import re

    rx = re.compile(hi._regex_dir("."))
    assert rx.match("a.json") and rx.match("sub/b.json")
