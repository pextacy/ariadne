"""Tests for the ``shadowing`` feature (ariadne/features/shadowing.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import shadowing as sh
from ariadne.features._docstring_audit_files import collect

CODE = '''\
from __future__ import annotations

import os
import json
from io import open
from builtins import str

try:
    import simplejson
except ImportError:
    simplejson = None

list = [1, 2]
os = "not a module"


def handler(id, type, data):
    input = data
    return id, input


def uses_list(x):
    dict = {}
    return dict(x)


def param_import(json):
    return json


def loops(rows, cols):
    total = 0
    for i in rows:
        for i in cols:
            total += i
    item = "first"
    for rows in cols:
        pass
    for item in cols:
        pass
    return item, total


class Model:
    id = 1
    type = "x"

    def format(self):
        return "m"
'''


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "mod.py").write_text(CODE)
    (repo / "json.py").write_text("X = 1\n")
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "logging.py").write_text("Y = 2\n")
    (repo / "test").mkdir()
    (repo / "test" / "__init__.py").write_text("")
    return repo


def audit(repo: Path, **over) -> dict:
    return sh.audit(collect(repo), {**sh.DEFAULTS, **over})


def find(rep: dict, kind: str, name: str) -> list[dict]:
    return [f for f in rep["findings"] if f["kind"] == kind and f["name"] == name]


def test_builtin_module_level_high(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    (f,) = find(rep, "builtin", "list")
    assert f["severity"] == "high" and f["scope"] == "module"


def test_builtin_import_low_and_compat_skipped(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    (f,) = find(rep, "builtin", "open")
    assert f["severity"] == "low" and f["binding"] == "import"
    assert find(rep, "builtin", "str") == []                 # from builtins import str
    assert find(rep, "builtin", "annotations") == []


def test_builtin_params_and_locals(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    assert find(rep, "builtin", "id")[0]["severity"] == "low"
    assert find(rep, "builtin", "type")[0]["severity"] == "medium"
    assert find(rep, "builtin", "input")[0]["severity"] == "low"


def test_shadowed_then_called_is_high(tmp_path: Path) -> None:
    (f,) = find(audit(make_repo(tmp_path)), "builtin", "dict")
    assert f["severity"] == "high" and "called" in f["message"]


def test_class_attributes_not_reported(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    lines = {f["line"] for f in rep["findings"] if f["kind"] == "builtin"}
    model_line = CODE.splitlines().index("class Model:") + 1
    assert not any(ln > model_line for ln in lines)


def test_import_overwritten_and_fallback(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    (f,) = find(rep, "import-overwritten", "os")
    assert f["severity"] == "medium" and f["import_line"] == 3
    assert find(rep, "import-overwritten", "simplejson") == []


def test_param_shadows_import(tmp_path: Path) -> None:
    (f,) = find(audit(make_repo(tmp_path)), "param-shadows-import", "json")
    assert f["severity"] == "medium" and f["function"] == "param_import"


def test_loop_vars(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    assert find(rep, "loop-var", "i")[0]["severity"] == "high"
    assert "parameter" in find(rep, "loop-var", "rows")[0]["message"]
    assert "read again" in find(rep, "loop-var", "item")[0]["message"]
    assert find(rep, "loop-var", "total") == []


def test_loop_default_right_above_is_fine(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "a.py").write_text("def f(xs):\n    j = 0\n    for j in xs:\n        pass\n    return j\n"
                               "def g(xs):\n    y = 1\n    for y in xs:\n        pass\n    return [y for y in xs]\n")
    assert audit(repo)["findings"] == []


def test_stdlib_modules(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path))
    (top,) = find(rep, "stdlib-module", "json")
    assert top["severity"] == "high" and top["imports_of_name"] == 1
    assert find(rep, "stdlib-module", "logging")[0]["severity"] == "low"
    assert find(rep, "stdlib-module", "test") == []           # not a stdlib module name
    rep2 = audit(make_repo(tmp_path / "b"), ignore_modules=["json"])
    assert find(rep2, "stdlib-module", "json") == [] and find(rep2, "stdlib-module", "logging")


def test_min_severity_and_ignore_kinds(tmp_path: Path) -> None:
    rep = audit(make_repo(tmp_path), min_severity="medium", ignore_kinds=["loop-var"])
    assert all(f["severity"] != "low" for f in rep["findings"])
    assert all(f["kind"] != "loop-var" for f in rep["findings"]) and "loop-var" not in rep["counts"]["by_kind"]


def test_cli_exit_codes(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    assert main(["shadowing", "--repo", str(repo)]) == 1        # high findings, fail_on high
    capsys.readouterr()
    assert main(["shadowing", "--repo", str(repo), "--fail-on", "none"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] and data["counts"]["failing"] == 0


def test_cli_allow_and_md(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    main(["shadowing", "--repo", str(repo), "--allow", "list", "--format", "md", "--fail-on", "none"])
    out = capsys.readouterr().out
    assert out.startswith("## Shadowing") and "`list`" not in out and "| stdlib-module |" in out


def test_cli_include_exclude(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    main(["shadowing", "--repo", str(repo), "--exclude", "mod.py", "--fail-on", "none"])
    data = json.loads(capsys.readouterr().out)
    assert {f["kind"] for f in data["findings"]} == {"stdlib-module"}
    main(["shadowing", "--repo", str(repo), "--include", "pkg/*", "--fail-on", "none"])
    data = json.loads(capsys.readouterr().out)
    assert data["files_scanned"] == 2


def test_cli_bad_input(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["shadowing", "--repo", str(repo), "--ignore-kind", "bogus"]) == 2
    assert main(["shadowing", "--repo", str(repo), "--set", "features.shadowing.fail_on=\"x\""]) == 2
    assert main(["shadowing", str(tmp_path / "nope")]) == 2


def test_cli_out(tmp_path: Path, capsys) -> None:
    out = tmp_path / "s.md"
    main(["shadowing", "--repo", str(make_repo(tmp_path)), "--format", "md", "--out", str(out), "--fail-on", "none"])
    assert out.read_text().startswith("## Shadowing")
    assert json.loads(capsys.readouterr().out)["format"] == "md"


def test_help_renders(capsys) -> None:
    with pytest.raises(SystemExit) as e:
        main(["shadowing", "--help"])
    assert e.value.code == 0 and "stdlib-module" in capsys.readouterr().out


def test_min_severity_does_not_hide_failures(tmp_path: Path) -> None:
    # Regression: failing was counted after --min-severity filtered findings, so
    # `--min-severity high --fail-on medium` passed despite medium findings.
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "m.py").write_text("import os\n\n\ndef f(os):\n    return os\n")
    rep = audit(repo, min_severity="high", fail_on="medium")
    assert rep["findings"] == [] and rep["counts"]["failing"] == 1 and not rep["ok"]


def test_loop_rebinding_varargs_is_reported(tmp_path: Path) -> None:
    # Regression: loop-var only looked at positional/keyword params, not *args/**kwargs.
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "m.py").write_text("def f(*args):\n    for args in range(3):\n        pass\n")
    assert find(audit(repo), "loop-var", "args")
