"""Tests for the deprecations feature (``ariadne deprecations``)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import deprecations_scan as ds

from _support import write_file as _write

OLD = '''"""Old helpers."""
import warnings
from warnings import warn as _w
from typing_extensions import deprecated


class MyDep(DeprecationWarning):
    pass


class MyDep2(MyDep):
    pass


def legacy(x, flag=None):
    """Do it.

    .. deprecated:: 1.2
       Use ``modern`` instead; removed in 2.0.
    """
    warnings.warn("legacy() is deprecated since 1.2, use modern instead", DeprecationWarning, stacklevel=2)
    return modern(x)


def modern(x, old_arg=None):
    if old_arg is not None:
        _w("old_arg is deprecated", category=FutureWarning)
    return x


@deprecated("Use NewThing")
class OldThing:
    def run(self):
        return 1


class NewThing:
    def __init__(self):
        pass

    def old_method(self):
        warnings.warn(MyDep2("old_method goes away"))
        return self.helper()

    def helper(self):
        return self.old_method()


class Gone:
    def __init__(self):
        warnings.warn("Gone is deprecated", PendingDeprecationWarning)


def plain_warning():
    warnings.warn("just a UserWarning")
    warnings.warn("runtime", RuntimeWarning)


def mentions():
    """Handles deprecated APIs of other libraries."""


def docs_only():
    """This function is deprecated."""


def uses():
    legacy(1)
    t = NewThing()
    t.old_method()
    return OldThing().run()
'''

USER = '''from pkg import old
from pkg.old import legacy as L
from .old import OldThing
import pkg.old

def f():
    s = "legacy(1) in a string"
    old.legacy(2)
    L(3)
    pkg.old.legacy(4)
    return OldThing
'''


def _repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    _write(r, "pkg/__init__.py", "from .old import legacy, NewThing\n")
    _write(r, "pkg/old.py", OLD)
    _write(r, "pkg/user.py", USER)
    _write(r, "pkg/legacy_mod.py", 'import warnings\nwarnings.warn("pkg.legacy_mod is deprecated", DeprecationWarning)\n'
                                   "def f():\n    return 1\n")
    _write(r, "pkg/consumer.py", "from pkg.legacy_mod import f\nimport pkg.legacy_mod as lm\n")
    _write(r, "tests/test_old.py", "from pkg.old import legacy\n\ndef test_it():\n    legacy(0)\n")
    _write(r, "pkg/broken.py", "def x(:\n")
    return r


def _scan(r: Path, **kw: object) -> dict:
    return ds.scan(r, [r], {**ds.DEFAULTS, **kw})


def _decl(rep: dict, name: str) -> dict:
    return next(d for d in rep["declarations"] if d["name"] == name)


def _names(rep: dict) -> set[str]:
    return {d["name"] for d in rep["declarations"]}


def test_declarations_found(tmp_path: Path) -> None:
    names = _names(_scan(_repo(tmp_path)))
    assert {"pkg.old.legacy", "pkg.old.modern", "pkg.old.OldThing", "pkg.old.NewThing.old_method",
            "pkg.old.Gone", "pkg.old.docs_only", "pkg.legacy_mod"} == names


def test_non_deprecation_warnings_ignored(tmp_path: Path) -> None:
    names = _names(_scan(_repo(tmp_path)))
    assert "pkg.old.plain_warning" not in names and "pkg.old.mentions" not in names


def test_warn_evidence_and_metadata(tmp_path: Path) -> None:
    d = _decl(_scan(_repo(tmp_path)), "pkg.old.legacy")
    assert d["kind"] == "function" and d["strength"] == "strong"
    assert {e["kind"] for e in d["evidence"]} == {"warn", "docstring"}
    assert d["categories"] == ["DeprecationWarning"]
    assert d["since"] == "1.2" and d["removal"] == "2.0" and d["replacement"] == "modern"
    assert d["message"].startswith("legacy() is deprecated")


def test_conditional_warn_alias_and_category_kw(tmp_path: Path) -> None:
    d = _decl(_scan(_repo(tmp_path)), "pkg.old.modern")
    assert d["conditional"] is True and d["categories"] == ["FutureWarning"]


def test_decorator_evidence(tmp_path: Path) -> None:
    d = _decl(_scan(_repo(tmp_path)), "pkg.old.OldThing")
    assert d["kind"] == "class" and d["evidence"][0]["kind"] == "decorator" and d["message"] == "Use NewThing"


def test_custom_category_subclass_chain(tmp_path: Path) -> None:
    rep = _scan(_repo(tmp_path))
    d = _decl(rep, "pkg.old.NewThing.old_method")
    assert d["kind"] == "method" and d["categories"] == ["MyDep2"]
    assert "pkg.old.MyDep2" in rep["custom_categories"]


def test_class_deprecated_via_init(tmp_path: Path) -> None:
    rep = _scan(_repo(tmp_path))
    assert _decl(rep, "pkg.old.Gone")["categories"] == ["PendingDeprecationWarning"]
    assert "pkg.old.Gone.__init__" not in _names(rep)


def test_module_level_warn(tmp_path: Path) -> None:
    d = _decl(_scan(_repo(tmp_path)), "pkg.legacy_mod")
    assert d["kind"] == "module"
    assert {(s["path"], s["line"]) for s in d["sites"]} == {("pkg/consumer.py", 1), ("pkg/consumer.py", 2)}


def test_call_sites_resolved_through_imports(tmp_path: Path) -> None:
    d = _decl(_scan(_repo(tmp_path)), "pkg.old.legacy")
    sites = {(s["path"], s["line"], s["confidence"]) for s in d["sites"]}
    assert ("pkg/user.py", 8, "exact") in sites        # old.legacy
    assert ("pkg/user.py", 9, "exact") in sites        # alias L
    assert ("pkg/user.py", 10, "exact") in sites       # pkg.old.legacy
    assert ("pkg/user.py", 2, "import") in sites
    assert ("pkg/__init__.py", 1, "import") in sites   # relative import
    assert not any(s[1] == 7 and s[0] == "pkg/user.py" for s in sites)  # string literal


def test_relative_import_of_class(tmp_path: Path) -> None:
    d = _decl(_scan(_repo(tmp_path)), "pkg.old.OldThing")
    assert ("pkg/user.py", 3) in {(s["path"], s["line"]) for s in d["sites"]}


def test_self_and_name_only_sites(tmp_path: Path) -> None:
    d = _decl(_scan(_repo(tmp_path)), "pkg.old.NewThing.old_method")
    conf = {(s["line"], s["confidence"]) for s in d["sites"]}
    assert any(c == "self" for _, c in conf) and any(c == "name-only" for _, c in conf)


def test_name_only_can_be_disabled(tmp_path: Path) -> None:
    d = _decl(_scan(_repo(tmp_path), name_only=False), "pkg.old.NewThing.old_method")
    assert all(s["confidence"] != "name-only" for s in d["sites"])


def test_no_self_reference_inside_declaration(tmp_path: Path) -> None:
    r = tmp_path / "r"
    _write(r, "m.py", "import warnings\ndef f(n):\n    warnings.warn('x', DeprecationWarning)\n    return f(n - 1)\n")
    assert _decl(_scan(r), "m.f")["sites"] == []


def test_tests_marked_and_skippable(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    d = _decl(_scan(r), "pkg.old.legacy")
    assert any(s["in_test"] for s in d["sites"])
    assert d["n_runtime_sites"] < d["n_sites"]
    d2 = _decl(_scan(r, skip_tests=True), "pkg.old.legacy")
    assert not any(s["in_test"] for s in d2["sites"])


def test_docstring_modes(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    assert "pkg.old.docs_only" in _names(_scan(r))
    assert "pkg.old.mentions" in _names(_scan(r, docstring_mode="any"))
    no_docs = _names(_scan(r, docstrings=False))
    assert "pkg.old.docs_only" not in no_docs and "pkg.old.legacy" in no_docs


def test_weak_docstring_strength(tmp_path: Path) -> None:
    assert _decl(_scan(_repo(tmp_path)), "pkg.old.docs_only")["strength"] == "weak"


def test_parse_errors_listed(tmp_path: Path) -> None:
    assert [e["path"] for e in _scan(_repo(tmp_path))["parse_errors"]] == ["pkg/broken.py"]


def test_summary_counts(tmp_path: Path) -> None:
    s = _scan(_repo(tmp_path))["summary"]
    assert s["n_declarations"] == 7
    assert s["n_sites"] >= 10 and s["n_runtime_sites"] < s["n_sites"]
    assert s["by_kind"]["module"] == 1 and s["n_unused"] >= 1


def test_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["deprecations", "--repo", str(_repo(tmp_path))])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and rep["summary"]["n_declarations"] == 7


def test_cli_text_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = _repo(tmp_path)
    main(["deprecations", "--repo", str(r), "--format", "text"])
    text = capsys.readouterr().out
    assert "pkg/old.py:15: function pkg.old.legacy" in text and "<- pkg/user.py:9 [exact]" in text
    main(["deprecations", "--repo", str(r), "--format", "md"])
    md = capsys.readouterr().out
    assert md.startswith("# Deprecations") and "## Call sites" in md


def test_cli_fail_on_sites(tmp_path: Path) -> None:
    assert main(["deprecations", "--repo", str(_repo(tmp_path)), "--fail-on-sites"]) == 1
    clean = tmp_path / "clean"
    _write(clean, "a.py", "x = 1\n")
    assert main(["deprecations", "--repo", str(clean), "--fail-on-sites"]) == 0


def test_cli_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["deprecations", "--repo", str(_repo(tmp_path)), "--no-docstrings", "--no-name-only", "--skip-tests"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["options"] == {"docstrings": False, "docstring_mode": "strict", "name_only": False, "skip_tests": True}


def test_cli_exclude(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["deprecations", "--repo", str(_repo(tmp_path)), "--exclude", "pkg/user.py"])
    rep = json.loads(capsys.readouterr().out)
    assert all(s["path"] != "pkg/user.py" for d in rep["declarations"] for s in d["sites"])


def test_cli_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dest = tmp_path / "o" / "dep.md"
    rc = main(["deprecations", "--repo", str(_repo(tmp_path)), "--format", "md", "--out", str(dest)])
    summary = json.loads(capsys.readouterr().out)
    assert rc == 0 and dest.read_text(encoding="utf-8").startswith("# Deprecations")
    assert summary["n_declarations"] == 7


def test_max_sites_truncates(tmp_path: Path) -> None:
    rep = _scan(_repo(tmp_path), max_sites=2)
    assert sum(len(d["sites"]) for d in rep["declarations"]) == 2 and rep["summary"]["truncated"]


def test_bad_inputs(tmp_path: Path) -> None:
    assert main(["deprecations"]) == 2
    assert main(["deprecations", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["deprecations", "--repo", str(_repo(tmp_path)), "--set", "features.deprecations.max_sites=0"]) == 2


def test_secrets_redacted_in_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = tmp_path / "r"
    _write(r, "m.py", "import warnings\ndef old():\n    warnings.warn('x', DeprecationWarning)\n")
    _write(r, "n.py", "from m import old\nold(token='ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8" + "')\n")
    main(["deprecations", "--repo", str(r)])
    out = capsys.readouterr().out
    assert "a1B2c3D4e5F6g7H8i9J0" not in out


def test_site_code_uses_ast_line_numbers_and_redacts_long_lines(tmp_path: Path) -> None:
    r = tmp_path / "repo"
    _write(r, "pkg/__init__.py", "")
    _write(r, "pkg/old.py", 'import warnings\n\ndef legacy():\n    warnings.warn("x", DeprecationWarning)\n')
    token = "ghp_" + "Zq8rT2" * 7
    # a form feed inside a string would shift str.splitlines() numbering by one
    _write(r, "pkg/user.py", 'from pkg.old import legacy\nS = "a\x0cb"\nlegacy()\n'
                             f'K = "{"x" * 150} {token}" if legacy() else 0\n')
    sites = {s["line"]: s["code"] for s in _decl(_scan(r), "pkg.old.legacy")["sites"]}
    assert sites[3] == "legacy()"
    assert "ghp_" not in sites[4]


def test_short_msg_redacts_before_truncating() -> None:
    token = "ghp_" + "Zq8rT2" * 7
    assert "ghp_" not in ds._short_msg("y" * 170 + " " + token)
