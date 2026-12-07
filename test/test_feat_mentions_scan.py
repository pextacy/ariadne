"""Tests for the mentions feature (ariadne/features/mentions_scan.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.core.types import MigrationSpec
from ariadne.features import _mentions_scan_core as core
from ariadne.features import mentions_scan as ms

SPEC: dict[str, Any] = {
    "id": "requests-to-httpx",
    "title": "Migrate requests to httpx",
    "description": "Replace requests with httpx across the repository.",
    "source_api": ["requests.get", "requests.Session", "requests.exceptions.Timeout", "requests.Timeout"],
    "target_api": ["httpx.get", "httpx.Client", "httpx.TimeoutException", "httpx.TimeoutException"],
    "rules": [
        {"scope": "line", "match": r"\brequests\.[Ss]ession\b", "replace": "httpx.Client", "note": "s"},
        {"scope": "import", "match": r"^(\s*)import\s+requests\b(?!\.)", "replace": r"\1import httpx", "note": "i"},
        {"scope": "line", "match": "([", "replace": "x", "note": "broken regex is skipped"},
        {"scope": "file", "file_match": r"\.py$", "match": "requests", "replace": "httpx", "note": "file"},
    ],
    "queries": ["requests call"],
}


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    _write(repo, "README.md", "# Demo\n\nWe handle HTTP requests quickly.\n\nUse `requests.Session` for pooling.\n\n"
                              "```python\nimport requests\nr = requests.get(url)\n```\n\nPull requests welcome.\n")
    _write(repo, "docs/guide.rst", "Guide\n~~~~~\n\nExample::\n\n    s = requests.Session()\n    requests\n\n"
                                   "Back to prose about requests.\n")
    _write(repo, "requirements.txt", "Requests>=2.22\nrequests-toolbelt==1.0\n")
    _write(repo, "pyproject.toml", '[project]\ndependencies = [\n  "requests>=2.22.0",\n]\n')
    _write(repo, "Dockerfile", "FROM python:3.12\nRUN pip install requests\n")
    _write(repo, "scripts/setup.sh", "#!/bin/sh\necho checking requests module\n")
    _write(repo, "Makefile", "deps:\n\tpip install requests==2.31\n")
    _write(repo, ".github/workflows/ci.yml", "steps:\n  - run: python -c 'import requests'\n")
    _write(repo, "tools/run", "#!/usr/bin/env bash\ncurl x | requests\n")
    _write(repo, "app.py", "import requests\nrequests.get('x')\n")  # Python: never scanned
    nb = {"cells": [{"cell_type": "code", "source": ["import requests\n"]},
                    {"cell_type": "markdown", "source": ["Call `requests.get` here\n", "and catch requests.Timeout\n"]}]}
    _write(repo, "nb/demo.ipynb", json.dumps(nb))
    _write(repo, "build/notes.md", "requests.get in an excluded dir\n")
    _write(repo, "vendor/notes.md", "requests.get in a config-excluded dir\n")
    return repo


def _spec() -> MigrationSpec:
    return MigrationSpec.from_dict(SPEC)


def _scan(repo: Path, **kw: Any) -> dict[str, Any]:
    cfg = {"index": {"exclude_dirs": [".git", "build", "vendor"]}}
    return ms.scan_repo(repo, _spec(), cfg, **kw)


def _at(report: dict[str, Any], path: str) -> list[dict[str, Any]]:
    return [m for m in report["mentions"] if m["path"] == path]


@pytest.mark.parametrize("rel,kind", [
    ("README.md", "docs"), ("docs/x.rst", "docs"), ("CHANGES", "docs"), ("requirements-dev.txt", "requirements"),
    ("setup.cfg", "config"), ("tox.ini", "config"), ("conf/app.yaml", "config"), (".github/workflows/t.yml", "ci"),
    (".gitlab-ci.yml", "ci"), ("Dockerfile", "dockerfile"), ("docker/api.Dockerfile", "dockerfile"),
    ("bin/x.sh", "shell"), ("Makefile", "makefile"), ("rules.mk", "makefile"), ("a.ipynb", "notebook"),
    ("setup.py", None), ("pkg/mod.py", None), ("package-lock.json", None), ("logo.png", None),
])
def test_file_kind(rel: str, kind: str | None) -> None:
    from pathlib import PurePosixPath

    assert core.file_kind(PurePosixPath(rel)) == kind


def test_scan_covers_every_kind_and_skips_python_and_excluded(tmp_path: Path) -> None:
    report = _scan(_repo(tmp_path), min_confidence="low")
    paths = {m["path"] for m in report["mentions"]}
    assert {"README.md", "docs/guide.rst", "requirements.txt", "pyproject.toml", "Dockerfile", "scripts/setup.sh",
            "Makefile", ".github/workflows/ci.yml", "tools/run", "nb/demo.ipynb"} <= paths
    assert not {"app.py", "build/notes.md", "vendor/notes.md"} & paths
    assert report["files_by_kind"]["shell"] == 2  # .sh plus the extensionless shebang script
    assert report["n_mentions"] == len(report["mentions"])


def test_symbols_win_over_package_and_carry_targets(tmp_path: Path) -> None:
    readme = _at(_scan(_repo(tmp_path), min_confidence="low"), "README.md")
    session = next(m for m in readme if m["line"] == 5)
    assert (session["symbol"], session["match_type"], session["confidence"]) == ("requests.Session", "symbol", "high")
    assert session["suggested_target"] == "httpx.Client"
    assert session["suggested_line"] == "Use `httpx.Client` for pooling."
    assert len([m for m in readme if m["line"] == 5]) == 1  # no duplicate package hit inside the symbol
    get = next(m for m in readme if m["line"] == 9)
    assert get["symbol"] == "requests.get" and get["column"] == 5


def test_confidence_heuristics(tmp_path: Path) -> None:
    report = _scan(_repo(tmp_path), min_confidence="low")
    readme = {m["line"]: m for m in _at(report, "README.md")}
    assert readme[3]["confidence"] == "low"                                    # "HTTP requests" prose
    assert readme[8]["confidence"] == "high" and readme[8]["reason"] == "import statement"
    assert readme[8]["suggested_line"] == "import httpx"
    assert readme[12]["reason"] == "common English phrase"                     # "Pull requests"
    rst = {m["line"]: m for m in _at(report, "docs/guide.rst")}
    assert rst[7]["reason"] == "code example"                                  # inside the rst literal block
    assert rst[9]["confidence"] == "low"                                       # prose after the block
    assert _at(report, "Dockerfile")[0]["reason"] == "package install command"
    assert _at(report, "pyproject.toml")[0]["reason"] == "dependency pin"
    assert _at(report, "scripts/setup.sh")[0]["confidence"] == "medium"


def test_requirements_case_insensitive_and_word_boundaries(tmp_path: Path) -> None:
    reqs = _at(_scan(_repo(tmp_path), min_confidence="low"), "requirements.txt")
    assert [(m["line"], m["confidence"], m["suggested_target"]) for m in reqs] == [(1, "high", "httpx")]


def test_notebook_markdown_cells_only(tmp_path: Path) -> None:
    nb = _at(_scan(_repo(tmp_path)), "nb/demo.ipynb")
    assert {(m["cell"], m["line"], m["symbol"]) for m in nb} == {(1, 1, "requests.get"), (1, 2, "requests.Timeout")}
    assert all(m["suggested_target"] for m in nb)


def test_min_confidence_and_kind_filters(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    full = _scan(repo, min_confidence="low")
    default = _scan(repo)
    assert default["min_confidence"] == "medium"
    assert default["n_mentions"] + default["n_hidden_below_confidence"] == full["n_mentions"]
    assert all(m["confidence"] != "low" for m in default["mentions"])
    only = _scan(repo, kinds=["dockerfile", "makefile"], min_confidence="low")
    assert {m["kind"] for m in only["mentions"]} == {"dockerfile", "makefile"}
    with pytest.raises(ValueError):
        _scan(repo, kinds=["nope"])
    with pytest.raises(ValueError):
        _scan(repo, min_confidence="extreme")


def test_secrets_are_redacted_and_long_lines_trimmed(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    key = "AKIA" + "ABCDEFGHIJKLMNOP"
    _write(repo, "deploy.yml", f"aws_key: {key} # used by requests.get\n")
    _write(repo, "long.md", "x " * 300 + "requests.get" + " y" * 300 + "\n")
    report = _scan(repo)
    blob = json.dumps(report)
    assert key not in blob
    long = _at(report, "long.md")[0]
    assert "requests.get" in long["context"] and len(long["context"]) <= 250 and long["context"].startswith("...")


def test_edge_cases_binary_unpaired_targets_missing_repo(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "blob.txt").write_bytes(b"requests.get\0\x01\x02")
    _write(repo, "broken.ipynb", "{not json")
    spec = MigrationSpec.from_dict({**SPEC, "target_api": ["httpx.get"]})  # unpaired lists
    _write(repo, "a.md", "see requests.Session\n")
    report = ms.scan_repo(repo, spec, {})
    assert report["skipped_files"] == ["docs/blob.txt"]
    assert report["mentions"][0]["suggested_target"] is None
    with pytest.raises(NotADirectoryError):
        ms.scan_repo(tmp_path / "missing", spec, {})


def test_max_mentions_truncates(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    _write(repo, "a.md", "requests.get\n" * 10)
    report = ms.scan_repo(repo, _spec(), {"features": {"mentions": {"max_mentions": 3}}})
    assert report["n_mentions"] == 10 and len(report["mentions"]) == 3 and report["truncated"] is True


def test_cli_json_text_out_and_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    spec_path = _write(repo, "specs/spec.json", json.dumps(SPEC))  # the spec file itself is never reported
    base = ["mentions", "--repo", str(repo), "--spec", str(spec_path), "--set", 'index.exclude_dirs=["build","vendor"]']
    assert main(base) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["spec"] == "requests-to-httpx" and report["n_mentions"] > 0
    assert all(m["path"] != "specs/spec.json" for m in report["mentions"])

    assert main(base + ["--format", "text", "--check", "--kind", "docs"]) == 1
    text = capsys.readouterr().out
    assert "README.md:5:6: [docs/high] requests.Session -> httpx.Client" in text
    assert "suggest: Use `httpx.Client` for pooling." in text

    out = tmp_path / "out" / "m.json"
    assert main(base + ["--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["out"] == str(out)
    assert json.loads(out.read_text())["n_mentions"] == report["n_mentions"]


def test_cli_bad_input_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec_path = _write(tmp_path, "spec.json", json.dumps(SPEC))
    assert main(["mentions", "--repo", str(tmp_path / "nope"), "--spec", str(spec_path)]) == 2
    assert main(["mentions", "--repo", str(tmp_path), "--spec", str(tmp_path / "missing.json")]) == 2
    assert "error" in capsys.readouterr().err


def test_context_ellipsis_only_where_text_was_cut() -> None:
    scanner = core.LineScanner([], [], context_chars=20)
    line = "x" * 30 + " requests.get"
    assert scanner._context(line, 33) == "..." + line[23:]            # tail fully shown: no trailing "..."
    assert scanner._context("a" * 50, 0) == "a" * 20 + "..."


def test_package_targets_strip_whitespace() -> None:
    assert core.package_targets([" requests.get "], [" httpx.get"]) == {"requests": "httpx"}


def test_cli_out_inside_repo_is_not_rescanned(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    out = repo / "mentions.txt"
    argv = ["mentions", "--repo", str(repo), "--spec", str(spec), "--format", "text", "--out", str(out)]
    assert main(argv) == 0
    first = json.loads(capsys.readouterr().out)["n_mentions"]
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["n_mentions"] == first
