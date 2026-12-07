"""Tests for the ``env-usage`` feature (ariadne/features/env_usage.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import env_usage as eu

from _support import make_repo_files as make_repo

CODE = '''\
import os
import os as _os
from os import environ, getenv

TOKEN_VAR = "SERVICE_TOKEN"

DEBUG = os.environ.get("APP_DEBUG", "0")
HOST = os.getenv("APP_HOST", "localhost")
DB = os.environ["DATABASE_URL"]
PW = getenv("DB_PASSWORD", "hunter2")
TOKEN = _os.getenv(TOKEN_VAR)
if "FEATURE_X" in environ:
    pass
environ.setdefault("APP_MODE", "prod")
os.environ["WRITTEN_ONLY"] = "1"
name = os.environ.get(prefix + "_URL")
'''


def _inv(repo: Path, **opts) -> dict:
    base = {**eu.DEFAULTS, "include": [], "exclude": [], "exclude_dirs": [], **opts}
    return eu.build_inventory(repo, [repo], base)


def test_scan_source_kinds_and_constants() -> None:
    uses, dynamic = eu.scan_source(CODE, "a.py")
    kinds = {(u["name"], u["kind"]) for u in uses}
    assert ("APP_DEBUG", "get") in kinds and ("APP_HOST", "getenv") in kinds
    assert ("DATABASE_URL", "subscript") in kinds and ("DB_PASSWORD", "getenv") in kinds
    assert ("SERVICE_TOKEN", "getenv") in kinds  # resolved through the module constant
    assert ("FEATURE_X", "membership") in kinds and ("APP_MODE", "setdefault") in kinds
    assert ("WRITTEN_ONLY", "write") in kinds
    assert len(dynamic) == 1 and dynamic[0]["expr"] == 'prefix + "_URL"'


def test_unrelated_environ_lookalikes_ignored() -> None:
    uses, _ = eu.scan_source("environ = {}\nenviron['X']\nconfig.get('Y')\n", "a.py")
    assert uses == []


def test_secret_heuristic() -> None:
    for n in ("API_KEY", "GITHUB_TOKEN", "DB_PASSWORD", "AWS_SECRET_ACCESS_KEY", "SENTRY_DSN", "PRIVATE_KEY_PATH"):
        assert eu.is_secret_name(n), n
    for n in ("APP_HOST", "KEYBOARD_LAYOUT", "DEBUG", "MONKEY_MODE"):
        assert not eu.is_secret_name(n), n
    assert eu.is_secret_name("APP_PIN", ["PIN"])


def test_dotenv_name_classification() -> None:
    assert eu.is_real_dotenv(".env") and eu.is_real_dotenv(".env.local") and eu.is_real_dotenv("prod.env")
    assert not eu.is_real_dotenv(".env.example") and not eu.is_real_dotenv("README.md")


def test_declared_names() -> None:
    assert eu.declared_names("A_ONE=1\n# B_TWO=\nexport C_THREE=x\n", template=True) == {"A_ONE", "B_TWO", "C_THREE"}
    prose = "Set `export API_TOKEN=...`, use ${DB_URL:-x} and $HOME and $CACHE_DIR. NOTE_ONLY is prose."
    assert eu.declared_names(prose, template=False) == {"API_TOKEN", "DB_URL", "CACHE_DIR"}


def test_inventory_documentation(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "r", {
        "app/settings.py": CODE,
        "README.md": "Configure `APP_HOST` and `DATABASE_URL`.\n\n    export OLD_SETTING=1\n",
        ".env.example": "APP_DEBUG=0\nUNUSED_VAR=\n",
        "docs/config.rst": "SERVICE_TOKEN is the API token.\n",
        ".env": "DB_PASSWORD=real-secret-value\n",
    })
    inv = _inv(repo)
    by = {v["name"]: v for v in inv["variables"]}
    assert by["APP_HOST"]["documented_in"] == ["README.md"]
    assert by["APP_DEBUG"]["documented_in"] == [".env.example"]
    assert by["SERVICE_TOKEN"]["documented"] and by["SERVICE_TOKEN"]["secret"]
    assert set(inv["undocumented"]) == {"DB_PASSWORD", "FEATURE_X", "APP_MODE"}
    assert {u["name"] for u in inv["unused_documented"]} == {"UNUSED_VAR", "OLD_SETTING"}
    assert ".env" not in inv["doc_files"]
    assert by["WRITTEN_ONLY"]["read"] is False and "WRITTEN_ONLY" not in inv["undocumented"]


def test_required_defaults_and_secret_masking(tmp_path: Path) -> None:
    inv = _inv(make_repo(tmp_path / "r", {"a.py": CODE}))
    by = {v["name"]: v for v in inv["variables"]}
    assert by["DATABASE_URL"]["required"] and not by["APP_HOST"]["required"]
    assert by["APP_HOST"]["defaults"] == ["'localhost'"]
    assert by["DB_PASSWORD"]["defaults"] == ["***"] and by["DB_PASSWORD"]["secret_literal_default"]
    assert inv["counts"]["secret_literal_defaults"] == 1


def test_cli_json_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": CODE, "README.md": "APP_HOST\n"})
    assert main(["env-usage", "--repo", str(repo)]) == 0
    out = capsys.readouterr().out
    inv = json.loads(out)
    assert inv["counts"]["variables"] == 8 and "hunter2" not in out
    assert main(["env-usage", "--repo", str(repo), "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("# Environment variables") and "`DATABASE_URL`" in md and "**no**" in md


def test_cli_dotenv_example(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": CODE})
    assert main(["env-usage", "--repo", str(repo), "--format", "dotenv-example"]) == 0
    text = capsys.readouterr().out
    lines = text.splitlines()
    assert "APP_HOST=localhost" in lines and "DB_PASSWORD=" in lines and "DATABASE_URL=" in lines
    assert "hunter2" not in text and "WRITTEN_ONLY" not in text
    assert any(line.startswith("# required") for line in lines)
    assert not (repo / ".env").exists() and not (repo / ".env.example").exists()


def test_cli_refuses_real_dotenv_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": CODE})
    assert main(["env-usage", "--repo", str(repo), "--format", "dotenv-example", "--out", str(tmp_path / ".env")]) == 2
    assert not (tmp_path / ".env").exists()
    out = tmp_path / "o" / ".env.example"
    assert main(["env-usage", "--repo", str(repo), "--format", "dotenv-example", "--out", str(out)]) == 0
    assert "APP_HOST=localhost" in out.read_text()
    assert json.loads(capsys.readouterr().out)["variables"] == 8


def test_cli_fail_on_undocumented(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": "import os\nos.getenv('ONLY_ONE')\n"})
    assert main(["env-usage", "--repo", str(repo), "--fail-on-undocumented"]) == 1
    (repo / "README.md").write_text("Set ONLY_ONE.\n")
    capsys.readouterr()
    assert main(["env-usage", "--repo", str(repo), "--fail-on-undocumented"]) == 0


def test_cli_exclude_and_skipped_dirs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": "import os\nos.getenv('KEEP_ME')\n",
                                      "scripts/b.py": "import os\nos.getenv('DROP_ME')\n",
                                      "build/c.py": "import os\nos.getenv('BUILD_VAR')\n"})
    main(["env-usage", "--repo", str(repo), "--exclude", "scripts/*"])
    names = {v["name"] for v in json.loads(capsys.readouterr().out)["variables"]}
    assert names == {"KEEP_ME"}


def test_secret_default_redacted_by_guard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    key = "sk-ant-" + "Z9y8X7w6" * 6
    repo = make_repo(tmp_path / "r", {"a.py": f"import os\nos.getenv('SOME_URL', '{key}')\n"})
    main(["env-usage", "--repo", str(repo)])
    assert key not in capsys.readouterr().out


def test_bad_input(tmp_path: Path) -> None:
    assert main(["env-usage", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["env-usage", "--repo", str(tmp_path), "--set", "features.env-usage.doc_globs=5"]) == 2


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["env-usage", "--help"])
    assert e.value.code == 0 and "dotenv-example" in capsys.readouterr().out
