"""Tests for ``ariadne todos`` (ariadne/features/todo_markers.py): markers for left-behind sites."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import todo_markers as T

API = ('import requests\n'
       '\n'
       '\n'
       'class Client:\n'
       '    @property\n'
       '    def session(self):\n'
       '        return requests.Session()\n'
       '\n'
       '    def get(self, url):\n'
       '        doc = """\n'
       '        requests.get is documented here\n'
       '        """\n'
       '        return requests.get(\n'
       '            url,\n'
       '            timeout=requests.TIMEOUT,\n'
       '        )\n')


def _site(path: str, line: int, snippet: str, status: str = "skipped", reason: str = "no rule") -> dict:
    return {"id": f"{path}#{line}", "path": path, "line": line, "snippet": snippet, "status": status,
            "skip_reason": reason}


def _setup(tmp_path: Path, sites: list[dict], files: dict[str, str] | None = None) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    for rel, text in (files or {"pkg/api.py": API}).items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(text.encode())
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run, repo


def test_statement_anchor_skips_strings_and_uses_innermost() -> None:
    tree = ast.parse(API)
    assert T.statement_anchor(tree, 14) == 12   # timeout= continuation line -> the return statement
    assert T.statement_anchor(tree, 6) == 6     # return inside a method
    assert T.statement_anchor(tree, 0) == 0


def test_locate_follows_drift() -> None:
    lines = ["x = 1\n", "y = requests.get(u)\n", "z = 3\n"]
    assert T.locate(lines, 2, "y = requests.get(u)", 10) == 1
    assert T.locate(["new\n"] + lines, 2, "y = requests.get(u)", 10) == 2
    assert T.locate(lines, 2, "gone()", 10) is None


def test_clean_reason_redacts_and_truncates() -> None:
    reason = T.clean_reason("token sk-ant-api03-" + "A" * 40 + "\n second line " + "x" * 300, 60)
    assert "sk-ant-api03" not in reason and "\n" not in reason and len(reason) <= 60


def test_dry_run_plans_markers_without_writing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sites = [_site("pkg/api.py", 15, "timeout=requests.TIMEOUT,", "rolled_back", "tests failed"),
             _site("pkg/api.py", 13, "return requests.get(", "skipped", "no rule"),
             _site("pkg/api.py", 7, "return requests.Session()", "applied", "")]
    run, repo = _setup(tmp_path, sites)
    assert main(["todos", "--run", str(run)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n_sites"] == 2 and data["n_markers"] == 1 and data["dry_run"]
    assert "+        # TODO(ariadne): no rule; tests failed\n" in data["diff"] or \
           "+        # TODO(ariadne): tests failed; no rule\n" in data["diff"]
    assert (repo / "pkg/api.py").read_text() == API


def test_write_is_idempotent_and_valid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sites = [_site("pkg/api.py", 7, "return requests.Session()"), _site("pkg/api.py", 13, "return requests.get(")]
    run, repo = _setup(tmp_path, sites)
    assert main(["todos", "--run", str(run), "--write"]) == 0
    text = (repo / "pkg/api.py").read_text()
    ast.parse(text)
    assert text.count("# TODO(ariadne): no rule") == 2
    assert "        # TODO(ariadne): no rule\n        return requests.Session()" in text
    capsys.readouterr()
    assert main(["todos", "--run", str(run), "--write"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n_markers"] == 0 and data["by_state"] == {"already-marked": 2}
    assert (repo / "pkg/api.py").read_text() == text


def test_crlf_and_toml_and_unsupported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    files = {"a.py": "import requests\r\nr = requests.get(u)\r\n", "pyproject.toml": 'deps = [\n  "requests>=2",\n]\n',
             "README.md": "use requests\n"}
    sites = [_site("a.py", 2, "r = requests.get(u)"), _site("pyproject.toml", 2, '"requests>=2",'),
             _site("README.md", 1, "use requests"), _site("gone.py", 1, "x")]
    run, repo = _setup(tmp_path, sites, files)
    assert main(["todos", "--run", str(run), "--write"]) == 0
    data = json.loads(capsys.readouterr().out)
    states = {s["path"]: s["state"] for s in data["sites"]}
    assert states == {"a.py": "pending", "pyproject.toml": "pending", "README.md": "unsupported",
                      "gone.py": "unreadable"}
    assert (repo / "a.py").read_bytes() == b"import requests\r\n# TODO(ariadne): no rule\r\nr = requests.get(u)\r\n"
    assert (repo / "pyproject.toml").read_text() == 'deps = [\n  # TODO(ariadne): no rule\n  "requests>=2",\n]\n'


def test_list_and_remove(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    marked = "import requests\n    # TODO(ariadne): later\nx = 1  # TODO(ariadne): trailing stays\n"
    run, repo = _setup(tmp_path, [], {"m.py": marked})
    assert main(["todos", "--list", "--repo", str(repo)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["markers"] == [{"path": "m.py", "line": 2, "reason": "later"}]
    assert main(["todos", "--remove", "--repo", str(repo)]) == 0
    assert (repo / "m.py").read_text() == marked  # dry run
    capsys.readouterr()
    assert main(["todos", "--remove", "--repo", str(repo), "--write", "--format", "diff"]) == 0
    assert "-    # TODO(ariadne): later" in capsys.readouterr().out
    assert (repo / "m.py").read_text() == "import requests\nx = 1  # TODO(ariadne): trailing stays\n"


def test_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run, repo = _setup(tmp_path, [])
    assert main(["todos", "--repo", str(repo)]) == 2                       # no --run
    assert main(["todos", "--list", "--remove", "--repo", str(repo)]) == 2
    assert main(["todos", "--run", str(tmp_path / "nope"), "--repo", str(repo)]) == 2
    assert main(["todos", "--list"]) == 2                                  # no repo at all
    assert "error" in capsys.readouterr().err


def test_write_keeps_the_executable_bit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run, repo = _setup(tmp_path, [_site("run.sh", 2, "curl http://x")],
                       {"run.sh": "#!/bin/sh\ncurl http://x\n"})
    (repo / "run.sh").chmod(0o755)
    assert main(["todos", "--run", str(run), "--write"]) == 0
    capsys.readouterr()
    assert "TODO(ariadne)" in (repo / "run.sh").read_text()
    assert (repo / "run.sh").stat().st_mode & 0o111


def test_symlinked_files_are_neither_marked_nor_listed(tmp_path: Path) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("# TODO(ariadne): old\nimport requests\n")
    run, repo = _setup(tmp_path, [_site("link.py", 2, "import requests")])
    (repo / "link.py").symlink_to(outside)
    targets, edits = T.plan_markers(repo.resolve(), json.loads((run / "sites.json").read_text()), dict(T.DEFAULTS))
    assert targets[0].state == "unreadable" and not edits
    assert T.find_markers(repo.resolve(), list(T.DEFAULTS["skip_dirs"])) == []
    assert T.removal_edits(repo.resolve(), list(T.DEFAULTS["skip_dirs"])) == {}
