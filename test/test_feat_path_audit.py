"""Tests for the ``path-audit`` feature (ariadne/features/path_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import path_audit as pa

from _support import make_repo_files as make_repo

FRAGILE = r'''"""Docstring mentioning /Users/bob/x is ignored."""
import os
from pathlib import Path

A = "/Users/alice/projects/data.csv"
B = "/tmp/cache"
C = "C:\\data\\in.csv"
D = "data\\in.csv"
E = r"\d+\.\w+"
F = "/api/v1/users"
G = "/etc/app/conf.yml"

def load(base, name):
    p = os.path.join(base, "sub/x.txt")
    if os.path.exists(p):
        open(base + "/" + name)
    open(f"{base}/{name}.json")
    open(os.path.join(base, name))
    Path(base).read_text()
'''


def _scan(source: str, **kw):
    return pa.scan_source(source, "pkg/m.py", **kw)


def _rules(source: str, **kw) -> list[str]:
    return [f.rule for f in _scan(source, **kw)]


def test_literal_rules_and_false_positive_guards() -> None:
    by_line = {f.line: f.rule for f in _scan(FRAGILE) if f.rule != "os-path-call"}
    assert by_line == {5: "home-dir-path", 6: "absolute-path", 7: "windows-path", 8: "windows-path",
                       11: "absolute-path", 14: "separator-in-join", 16: "open-concat-path", 17: "open-concat-path"}


def test_home_dir_is_masked() -> None:
    f = next(f for f in _scan(FRAGILE) if f.rule == "home-dir-path")
    assert "alice" not in f.code and "/Users/<user>/projects" in f.code and f.severity == "medium"


def test_tmp_suggests_tempfile() -> None:
    f = next(f for f in _scan(FRAGILE) if f.line == 6)
    assert "tempfile" in f.suggestion


def test_os_path_suggestions_use_arguments() -> None:
    tips = {f.line: f.suggestion for f in _scan(FRAGILE) if f.rule == "os-path-call"}
    assert tips[14] == "Path(base) / 'sub/x.txt'" and tips[15] == "Path(p).exists()"
    assert tips[18] == "Path(base) / name"


def test_os_and_glob_calls_mapped() -> None:
    src = "import os, glob\nos.getcwd()\nos.listdir(d)\nos.makedirs(d, exist_ok=True)\nglob.glob('*.py')\n"
    tips = [f.suggestion for f in _scan(src)]
    assert tips[0] == "Path.cwd()" and tips[1] == "Path(d).iterdir()"
    assert "mkdir(parents=True" in tips[2] and "glob" in tips[3]


def test_from_import_alias_resolved() -> None:
    src = "from os.path import join as pj, basename\npj(a, b)\nbasename(p)\n"
    assert _rules(src) == ["os-path-call", "os-path-call"]


def test_separator_in_join_split_suggestion() -> None:
    f = next(f for f in _scan("import os\nos.path.join(b, 'a/b/c.txt')\n") if f.rule == "separator-in-join")
    assert f.suggestion == "os.path.join(b, 'a', 'b', 'c.txt') or Path(b).joinpath('a', 'b', 'c.txt')"


def test_windows_backslash_relative_suggestion() -> None:
    f = next(f for f in _scan('D = "data\\\\in.csv"\n'))
    assert f.rule == "windows-path" and f.suggestion.endswith("Path('data', 'in.csv')")


def test_regex_and_sentences_not_paths() -> None:
    src = 'R = r"\\w+\\.\\d"\nS = "see /tmp for details and more"\nT = "/dev/null"\nU = "/proc/1/status"\n'
    assert _scan(src) == []


def test_fstring_home_dir() -> None:
    assert _rules('def f(n):\n    return f"/home/carol/{n}"\n') == ["home-dir-path"]


def test_open_without_separator_not_flagged() -> None:
    assert _rules("def f(a, b):\n    open(a + b)\n    open(f'{a}')\n") == []


def test_tests_downgrade_and_custom_roots() -> None:
    sev = {f.rule: f.severity for f in pa.scan_source(FRAGILE, "tests/test_x.py", in_test=True)}
    assert sev["home-dir-path"] == "low" and sev["absolute-path"] == "info"
    assert _rules('X = "/srv/app/x"\n', opts={"system_roots": ["tmp"]}) == []


def test_ignore_marker() -> None:
    assert _scan('A = "/Users/x/y"  # path-audit: ignore\n') == []


def test_concrete_helper_falls_back_for_keywords() -> None:
    import ast

    call = ast.parse("os.makedirs(d, exist_ok=True)").body[0].value
    assert pa.concrete("os.makedirs", call) == pa.PATHLIB["os.makedirs"]


def test_cli_file_styles(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {
        "old.py": "import os\nos.path.join(a, b)\nos.path.exists(c)\n",
        "new.py": "from pathlib import Path\nPath('x').read_text()\n",
        "mix.py": FRAGILE, "none.py": "x = 1\n"})
    assert main(["path-audit", "--repo", str(repo)]) == 0
    report = json.loads(capsys.readouterr().out)
    styles = {f["path"]: f["style"] for f in report["files"]}
    assert styles == {"old.py": "os.path", "new.py": "pathlib", "mix.py": "mixed"}
    assert report["stats"]["styles"] == {"pathlib": 1, "os.path": 1, "mixed": 1}
    assert report["files"][0]["path"] == "mix.py"  # most os.path calls first
    assert 0 < report["stats"]["pathlib_share"] < 1


def test_cli_min_severity_hides_inventory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"m.py": FRAGILE})
    main(["path-audit", "--repo", str(repo), "--min-severity", "low"])
    report = json.loads(capsys.readouterr().out)
    assert "os-path-call" not in report["counts"]["by_rule"] and report["counts"]["total"] == 8


def test_cli_fail_on_medium(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"m.py": FRAGILE})
    assert main(["path-audit", "--repo", str(repo), "--fail-on", "medium"]) == 1
    assert json.loads(capsys.readouterr().out)["failing"] == 5
    clean = make_repo(tmp_path / "c", {"m.py": "from pathlib import Path\nPath.home()\n"})
    assert main(["path-audit", "--repo", str(clean), "--fail-on", "info"]) == 0


def test_cli_text_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"m.py": FRAGILE})
    main(["path-audit", "--repo", str(repo), "--format", "text"])
    text = capsys.readouterr().out
    assert "usage: os.path calls 3" in text and "mixed" in text and "alice" not in text
    main(["path-audit", "--repo", str(repo), "--format", "md"])
    md = capsys.readouterr().out
    assert md.startswith("# Path audit") and "## os.path vs pathlib" in md and "| `m.py` | mixed |" in md


def test_cli_bad_config(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "r", {"m.py": "x = 1\n"})
    assert main(["path-audit", "--repo", str(repo), "--set", 'features.path-audit.system_roots="tmp"']) == 2
    assert main(["path-audit", "--repo", str(repo), "--set", "features.path-audit.max_findings=-1"]) == 2


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["path-audit", "--help"])
    assert e.value.code == 0 and "open-concat-path" in capsys.readouterr().out


def test_md_escapes_file_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path, {"a|b.py": "import os\nos.path.join('a', 'b')\n"})
    main(["path-audit", "--repo", str(repo), "--format", "md"])
    md = capsys.readouterr().out
    assert "| `a\\|b.py` | os.path |" in md
