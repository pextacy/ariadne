"""Tests for the ``docstrings`` feature (ariadne/features/docstring_audit.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import docstring_audit as da
from ariadne.features._docstring_audit_files import collect

PKG = '''\
"""Package API."""


class Client:
    """A client."""

    def __init__(self, url):
        self.url = url

    def get(self, path, timeout=None):
        """Fetch.

        Args:
            path (str): where.
            retries: gone parameter.
        """
        return path

    def _helper(self):
        return 1

    def __repr__(self):
        return "Client"

    @property
    def name(self):
        """Name."""
        return "n"

    @name.setter
    def name(self, value):
        pass


def public_fn(a, b):
    x = 1
    y = 2
    return a + b + x + y


def _private_fn():
    pass


def numpy_style(x, y):
    """Do.

    Parameters
    ----------
    x : int
        The x.
    z : str
        Not a parameter.

    Returns
    -------
    int
    """
    return x
'''


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text('"""Pkg."""\n')
    (repo / "pkg" / "api.py").write_text(PKG)
    (repo / "pkg" / "bare.py").write_text("def f():\n    return 1\n")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "junk.py").write_text("def nope(): pass\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_x.py").write_text("def test_a():\n    assert True\n")
    return repo


def run_cli(capsys, *argv: str) -> tuple[int, str]:
    code = main(["docstrings", *argv])
    return code, capsys.readouterr().out


def test_documented_params_styles() -> None:
    assert da.documented_params(":param int x: X\n:param y: Y\n:type x: int") == ("sphinx", ["x", "y"])
    assert da.documented_params("Do.\n\n    Args:\n        a (int): A\n            cont: line\n        *args: rest\n")\
        == ("google", ["a", "*args"])
    style, names = da.documented_params(ast.get_docstring(ast.parse(PKG).body[-1], clean=False))
    assert style == "numpy" and names == ["x", "z"]
    assert da.documented_params("Just a summary.") == (None, [])


def test_param_mismatch_stale_and_undocumented() -> None:
    m = da.param_mismatch(":param a: A\n:param gone: G\n", ["a", "b"])
    assert m == {"style": "sphinx", "stale": ["gone"], "undocumented": ["b"]}
    assert da.param_mismatch(":param a: A\n:param **kw: K\n", ["a", "kw"]) is None
    assert da.param_mismatch("No params documented.", ["a"]) is None


def test_signature_params_skip_self_but_not_staticmethod() -> None:
    tree = ast.parse("class A:\n  def m(self, a, *r, k, **kw): pass\n  @staticmethod\n  def s(a, b): pass\n")
    m, s = tree.body[0].body
    assert da.signature_params(m, True) == ["a", "k", "r", "kw"]
    assert da.signature_params(s, True) == ["a", "b"]


def test_scan_file_classification(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    src = next(s for s in collect(repo).files if s.rel == "pkg/api.py")
    items = {i.qualname: i for i in da.scan_file(src, dict(da.DEFAULTS))}
    assert items["pkg.api"].kind == "module" and items["pkg.api"].documented
    assert items["Client.__init__"].documented          # class docstring covers __init__
    assert items["Client.__repr__"].visibility == "magic"
    assert items["Client._helper"].visibility == "private"
    assert not items["public_fn"].documented and items["public_fn"].visibility == "public"
    setters = [i for i in da.scan_file(src, dict(da.DEFAULTS)) if i.qualname == "Client.name" and not i.counted]
    assert len(setters) == 1
    assert items["Client.get"].mismatch == {"style": "google", "stale": ["retries"], "undocumented": ["timeout"]}


def test_init_in_class_can_be_disabled(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    src = next(s for s in collect(repo).files if s.rel == "pkg/api.py")
    items = {i.qualname: i for i in da.scan_file(src, {**da.DEFAULTS, "init_in_class": False})}
    assert not items["Client.__init__"].documented


def test_audit_coverage_public_only(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    rep = da.audit(collect(repo), {**da.DEFAULTS, "private": False, "magic": False})
    assert rep["files_scanned"] == 4                     # .venv skipped, tests included
    t = rep["totals"]
    assert t["total"] > t["documented"] > 0
    missing = {m["qualname"] for m in rep["missing"]}
    assert "public_fn" in missing and "_private_fn" not in missing and "pkg.bare" in missing
    assert rep["n_mismatches"] == 2


def test_audit_private_increases_total(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    pub = da.audit(collect(repo), {**da.DEFAULTS})["totals"]["total"]
    priv = da.audit(collect(repo), {**da.DEFAULTS, "private": True, "magic": True})["totals"]["total"]
    assert priv > pub


def test_sites_rank_first(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    rep = da.audit(collect(repo), {**da.DEFAULTS}, {"pkg/bare.py": {2}})
    assert rep["missing"][0]["qualname"] == "f" and rep["missing"][0]["sites"] == 1


def test_cli_json_default(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    code, out = run_cli(capsys, "--repo", str(repo))
    data = json.loads(out)
    assert code == 0 and data["ok"] and data["totals"]["total"] > 0


def test_cli_min_gate_fails(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    code, out = run_cli(capsys, "--repo", str(repo), "--min", "99.5")
    assert code == 1 and json.loads(out)["ok"] is False


def test_cli_min_from_config_set(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    code, _ = run_cli(capsys, "--repo", str(repo), "--set", "features.docstrings.min_coverage=100")
    assert code == 1


def test_cli_md_and_text(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    _, md = run_cli(capsys, "--repo", str(repo), "--format", "md")
    assert md.startswith("## Docstring coverage") and "Param-doc mismatches" in md and "`retries`" not in md
    _, text = run_cli(capsys, "--repo", str(repo), "--format", "text")
    assert "docstring coverage:" in text and "stale: retries" in text


def test_cli_explicit_path_and_globs(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    _, out = run_cli(capsys, "--repo", str(repo), "pkg/bare.py")
    assert json.loads(out)["files_scanned"] == 1
    _, out = run_cli(capsys, "--repo", str(repo), "--exclude", "tests/*", "--include", "*.py")
    assert json.loads(out)["files_scanned"] == 3
    _, out = run_cli(capsys, "--repo", str(repo), "--no-tests")
    assert json.loads(out)["files_scanned"] == 3


def test_cli_run_uses_sites_and_repo(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps([{"path": "pkg/bare.py", "line": 2}]))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    code, out = run_cli(capsys, "--run", str(run))
    data = json.loads(out)
    assert code == 0 and data["sites_used"] and data["missing"][0]["sites"] == 1


def test_cli_out_writes_and_refuses_run_artifacts(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    out = tmp_path / "o" / "doc.md"
    code, printed = run_cli(capsys, "--repo", str(repo), "--format", "md", "--out", str(out))
    assert code == 0 and out.read_text().startswith("## Docstring") and json.loads(printed)["out"] == str(out)
    assert main(["docstrings", "--repo", str(repo), "--out", str(tmp_path / "plan.json")]) == 2


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["docstrings"]) == 2
    assert main(["docstrings", "--repo", str(tmp_path / "missing")]) == 2
    repo = make_repo(tmp_path)
    assert main(["docstrings", "--repo", str(repo), "--min", "150"]) == 2
    assert main(["docstrings", "--repo", str(repo), "nope.py"]) == 2


def test_parse_errors_reported(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    (repo / "pkg" / "broken.py").write_text("def (:\n")
    _, out = run_cli(capsys, "--repo", str(repo))
    assert [e["path"] for e in json.loads(out)["parse_errors"]] == ["pkg/broken.py"]


def test_help_renders(capsys) -> None:
    with pytest.raises(SystemExit) as e:
        main(["docstrings", "--help"])
    assert e.value.code == 0 and "--min" in capsys.readouterr().out


def test_source_lines_ignore_form_feed() -> None:
    from ariadne.features._docstring_audit_files import Source
    text = "a = 1\f\nb = 2\n"
    src = Source("m.py", Path("m.py"), text, ast.parse(text), False)
    assert src.lines == ["a = 1\f", "b = 2"]
