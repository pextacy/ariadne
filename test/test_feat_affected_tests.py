"""Tests for the ``affected-tests`` feature (import-graph test selection)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import affected_tests as at
from ariadne.features._affected_tests_graph import build_graph, parse_imports, reverse_reach


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    _write(root, {
        "pkg/__init__.py": "from .core import Client\n",
        "pkg/core.py": "from . import util\nclass Client: pass\n",
        "pkg/util.py": "def helper(): return 1\n",
        "pkg/sub/__init__.py": "",
        "pkg/sub/deep.py": "from ..util import helper\n",
        "pkg/plugin.py": "X = 1\n",
        "lonely.py": "Y = 2\n",
        "tests/conftest.py": "pytest_plugins = ['pkg.plugin']\n",
        "tests/helpers.py": "import pkg.sub.deep\n",
        "tests/test_client.py": "from pkg import Client\n",
        "tests/test_deep.py": "import helpers\n",
        "tests/test_dyn.py": "import importlib\nm = importlib.import_module('pkg.util')\n",
        "other/test_plain.py": "def test_x(): pass\n",
        "pyproject.toml": "[project]\nname='x'\n",
    })
    return root


def _run(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, str]:
    rc = main(["affected-tests", *argv])
    return rc, capsys.readouterr().out


def _paths(out: dict) -> list[str]:
    return sorted(t["path"] for t in out["affected_tests"])


def test_parse_imports_covers_forms() -> None:
    src = ("import a.b\nfrom .x import y\nfrom . import z\nimport importlib\n"
           "importlib.import_module('m.n')\n__import__('q')\npytest_plugins = ('p1', 'p2')\n"
           "def f():\n    import inner\n")
    mods = {(i.module, i.level) for i in parse_imports(src)}
    assert {("a.b", 0), ("x", 1), ("", 1), ("m.n", 0), ("q", 0), ("p1", 0), ("p2", 0), ("inner", 0)} <= mods


def test_init_reexport_makes_core_change_reach_test(repo: Path) -> None:
    out = at.select(repo, ["pkg/core.py"], dict(at.DEFAULTS), max_depth=None, ignore_global=False)
    assert "tests/test_client.py" in _paths(out)
    via = next(t["via"] for t in out["affected_tests"] if t["path"] == "tests/test_client.py")
    assert via == ["tests/test_client.py", "pkg/__init__.py", "pkg/core.py"]


def test_transitive_relative_and_basedir_imports(repo: Path) -> None:
    out = at.select(repo, ["pkg/util.py"], dict(at.DEFAULTS), max_depth=None, ignore_global=False)
    # deep.py (relative ..util) <- helpers (import pkg.sub.deep) <- test_deep (import helpers via basedir)
    assert {"tests/test_deep.py", "tests/test_client.py", "tests/test_dyn.py"} <= set(_paths(out))
    assert "other/test_plain.py" not in _paths(out)
    assert out["untested_changes"] == []


def test_conftest_plugin_change_affects_tests_in_scope_only(repo: Path) -> None:
    out = at.select(repo, ["pkg/plugin.py"], dict(at.DEFAULTS), max_depth=None, ignore_global=False)
    assert _paths(out) == ["tests/test_client.py", "tests/test_deep.py", "tests/test_dyn.py"]


def test_max_depth_limits_hops(repo: Path) -> None:
    out = at.select(repo, ["pkg/util.py"], dict(at.DEFAULTS), max_depth=1, ignore_global=False)
    assert _paths(out) == ["tests/test_dyn.py"]


def test_untested_and_global_changes(repo: Path) -> None:
    out = at.select(repo, ["lonely.py", "pyproject.toml"], dict(at.DEFAULTS), max_depth=None, ignore_global=False)
    assert out["untested_changes"] == ["lonely.py"]
    assert out["global_changes"] == ["pyproject.toml"] and out["run_all"] is True
    out2 = at.select(repo, ["pyproject.toml"], dict(at.DEFAULTS), max_depth=None, ignore_global=True)
    assert out2["run_all"] is False


def test_changed_test_file_selects_itself_and_deleted_module_resolves(repo: Path) -> None:
    (repo / "pkg/util.py").unlink()
    out = at.select(repo, ["pkg/util.py", "other/test_plain.py"], dict(at.DEFAULTS), max_depth=None,
                    ignore_global=False)
    assert "other/test_plain.py" in _paths(out)
    assert "tests/test_dyn.py" in _paths(out)
    assert out["deleted_python"] == ["pkg/util.py"]


def test_syntax_error_is_reported_not_fatal(repo: Path) -> None:
    (repo / "pkg/broken.py").write_text("def (:\n")
    graph = build_graph(repo, source_roots=[], exclude_dirs=[], test_patterns=["test_*.py"])
    assert graph.parse_errors == ["pkg/broken.py: SyntaxError"]
    assert reverse_reach(graph, ["pkg/broken.py"])["pkg/broken.py"].depth == 0


def test_parse_patch_paths_ignores_hunk_lines() -> None:
    patch = ("diff --git a/x.py b/y.py\n--- a/x.py\n+++ b/y.py\n@@ -1 +1 @@\n--- not a header\n"
             "+ok\n--- /dev/null\n+++ b/new.py\n")
    assert at.parse_patch_paths(patch) == ["x.py", "y.py", "new.py"]


def test_parse_patch_paths_unquotes_git_quoted_names() -> None:
    # git quotes non-ASCII paths ("a/caf\303\251.py") unless core.quotePath=false
    patch = ('diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n'
             '--- "a/caf\\303\\251.py"\n+++ "b/caf\\303\\251.py"\n@@ -1 +1 @@\n-x\n+y\n'
             "--- a/with space.py\t2024-01-01\n+++ b/with space.py\t2024-01-01\n")
    assert at.parse_patch_paths(patch) == ["café.py", "with space.py"]
    assert at.unquote_git_path('"tab\\there\\"q.py"') == 'tab\there"q.py'


def test_cli_files_json_and_pytest_argv(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, text = _run(capsys, ["--repo", str(repo), "--files", "pkg/core.py",
                             "--set", 'act.test_command=["pytest","-q"]'])
    out = json.loads(text)
    assert rc == 0 and out["sources"] == ["files"]
    assert out["pytest_argv"][:2] == ["pytest", "-q"]
    assert "tests/test_client.py" in out["pytest_argv"]


def test_cli_run_dir_uses_summary_repo_and_argv_format(repo: Path, tmp_path: Path,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    (run / "diff.patch").write_text("diff --git a/pkg/util.py b/pkg/util.py\n--- a/pkg/util.py\n+++ b/pkg/util.py\n")
    rc, text = _run(capsys, ["--run", str(run), "--format", "argv", "--set", 'act.test_command=["pytest"]'])
    assert rc == 0 and text.startswith("pytest ") and "tests/test_deep.py" in text


def test_cli_strict_stdin_and_outside(repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(f"lonely.py\n{tmp_path / 'elsewhere.py'}\n"))
    outfile = tmp_path / "o" / "out.json"
    rc, text = _run(capsys, ["--repo", str(repo), "--files", "-", "--strict", "--out", str(outfile)])
    out = json.loads(text)
    assert rc == 1 and out["untested_changes"] == ["lonely.py"] and out["pytest_argv"] is None
    assert len(out["outside_repo"]) == 1 and json.loads(outfile.read_text()) == out


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["affected-tests", "--files", "a.py"]) == 2
    assert main(["affected-tests", "--run", str(tmp_path)]) == 2
    assert main(["affected-tests", "--repo", str(tmp_path / "nope"), "--files", "a.py"]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_git_source_through_guard(repo: Path) -> None:
    # Not a git repo: the guarded `git diff` fails and is reported as bad input (exit 2).
    assert main(["affected-tests", "--repo", str(repo), "--git"]) == 2
    assert main(["affected-tests", "--repo", str(repo), "--git", "--base=--output=x"]) == 2
