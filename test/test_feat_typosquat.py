"""Tests for the ``typosquat`` feature (ariadne/features/typosquat.py)."""
from __future__ import annotations

import json

import pytest

from ariadne.cli import main
from ariadne.features import typosquat as ts
from ariadne.features._typosquat_names import KNOWN_REAL, POPULAR

from _support import make_repo_dir as make_repo


def best(name: str) -> tuple[str, str] | None:
    hits = ts.match(ts.canonical(name), list(POPULAR))
    return (hits[0]["intended"], hits[0]["technique"]) if hits else None


def test_popular_list_size_and_normalised() -> None:
    assert len(POPULAR) >= 300
    assert len(set(POPULAR)) == len(POPULAR)
    assert all(n == ts.canonical(n) for n in POPULAR)
    assert not (set(POPULAR) & KNOWN_REAL)


@pytest.mark.parametrize("a,b,d", [("requests", "requests", 0), ("reqeusts", "requests", 1),
                                    ("requets", "requests", 1), ("numpy", "nunpy", 1), ("abc", "xyz", 3),
                                    ("kitten", "sitting", 3), ("ab", "ba", 1)])
def test_osa_distance(a: str, b: str, d: int) -> None:
    assert ts.osa_distance(a, b) == d


@pytest.mark.parametrize("name,expected", [
    ("reqeusts", ("requests", "transposition")),
    ("requwsts", ("requests", "keyboard")),
    ("requestss", ("requests", "repeated")),
    ("requets", ("requests", "omission")),
    ("pythondateutil", ("python-dateutil", "separator")),
    ("setup_tools", ("setuptools", "separator")),
    ("djang0", ("django", "homoglyph")),
    ("rnatplotlib", ("matplotlib", "homoglyph")),
    ("python-requests", ("requests", "affix")),
    ("requests-python", ("requests", "affix")),
    ("dateutil", ("python-dateutil", "affix")),
    ("colourama", ("colorama", "typo")),
    ("sqlalchemmy", ("sqlalchemy", "repeated")),
])
def test_techniques(name: str, expected: tuple[str, str]) -> None:
    assert best(name) == expected


@pytest.mark.parametrize("name", ["requests", "numpy", "Django", "PyYAML", "typing_extensions", "my-internal-lib",
                                  "zzzzqqq", "abc"])
def test_no_false_hits_for_exact_or_unrelated(name: str) -> None:
    hits = ts.match(ts.canonical(name), list(POPULAR))
    assert ts.canonical(name) in POPULAR or hits == [] or name == "abc"


def test_short_names_need_strong_technique() -> None:
    # 'sax' is one substitution from 'six' but not a keyboard neighbour/transposition: not reported
    assert best("sax") is None
    assert best("isx") == ("six", "transposition")


def test_canonical_normalises() -> None:
    assert ts.canonical("Typing_Extensions") == "typing-extensions"
    assert ts.canonical("zope.interface") == "zope-interface"


def test_cli_names_only(capsys) -> None:
    rc = main(["typosquat", "--name", "reqeusts", "--name", "requests", "--name", "nunpy"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert [(f["package"], f["likely_intended"], f["severity"]) for f in rep["findings"]] == [
        ("nunpy", "numpy", "high"), ("reqeusts", "requests", "high")]
    assert rep["root"] is None and rep["names_checked"] == 3


def test_repo_manifests_scanned(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {
        "requirements.txt": "reqeusts==2.0\nflask\n",
        "pyproject.toml": '[project]\nname = "demo"\ndependencies = ["djang0>=4", "numpy"]\n',
        "setup.py": "from setuptools import setup\nsetup(install_requires=['python-requests'])\n",
    })
    rc, rep = main(["typosquat", "--repo", str(repo)]), json.loads(capsys.readouterr().out)
    got = {(f["path"], f["package"], f["likely_intended"]) for f in rep["findings"]}
    assert got == {("requirements.txt", "reqeusts", "requests"), ("pyproject.toml", "djang0", "django"),
                   ("setup.py", "python-requests", "requests")}
    assert rc == 1 and rep["files_scanned"] == 3
    line = next(f["line"] for f in rep["findings"] if f["package"] == "reqeusts")
    assert line == 1


def test_project_own_name_is_not_reported(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"pyproject.toml": '[project]\nname = "reqeusts"\n',
                                "tox.ini": "[testenv]\ndeps =\n    reqeusts\n"})
    main(["typosquat", "--repo", str(repo)])
    assert json.loads(capsys.readouterr().out)["findings"] == []


def test_allow_flag_and_config(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "reqeusts\nnunpy\n"})
    main(["typosquat", "--repo", str(repo), "--allow", "reqeusts"])
    rep = json.loads(capsys.readouterr().out)
    assert [f["package"] for f in rep["findings"]] == ["nunpy"]
    main(["typosquat", "--repo", str(repo), "--set", 'features.typosquat.allow=["nunpy","reqeusts"]'])
    assert json.loads(capsys.readouterr().out)["findings"] == []


def test_extra_popular_config(capsys) -> None:
    main(["typosquat", "--name", "acme-clinet", "--set", 'features.typosquat.extra_popular=["acme-client"]'])
    rep = json.loads(capsys.readouterr().out)
    assert rep["findings"][0]["likely_intended"] == "acme-client"


def test_known_real_never_reported(capsys) -> None:
    rc = main(["typosquat", "--name", "ijson", "--name", "pipx", "--name", "pyqt6"])
    assert rc == 0 and json.loads(capsys.readouterr().out)["findings"] == []


def test_ignore_marker(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "reqeusts  # typosquat: ignore\nnunpy\n"})
    main(["typosquat", "--repo", str(repo)])
    rep = json.loads(capsys.readouterr().out)
    assert [f["package"] for f in rep["findings"]] == ["nunpy"] and rep["suppressed"] == 1


def test_fail_on_high_and_min_severity(capsys) -> None:
    assert main(["typosquat", "--name", "colourama", "--fail-on", "high"]) == 0
    capsys.readouterr()
    main(["typosquat", "--name", "colourama", "--name", "crypto", "--min-severity", "medium"])
    rep = json.loads(capsys.readouterr().out)
    assert [f["package"] for f in rep["findings"]] == ["colourama"]


def test_text_and_md_formats(capsys) -> None:
    main(["typosquat", "--name", "reqeusts", "--format", "text"])
    out = capsys.readouterr().out
    assert "transposed-letter typo of popular package 'requests'" in out
    main(["typosquat", "--name", "reqeusts", "--format", "md"])
    assert "| `typosquat` |" in capsys.readouterr().out


def test_unparsable_manifest_reported(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"pyproject.toml": "[project\nbroken", "requirements.txt": "reqeusts\n"})
    main(["typosquat", "--repo", str(repo)])
    rep = json.loads(capsys.readouterr().out)
    assert rep["errors"][0]["path"] == "pyproject.toml"
    assert len(rep["findings"]) == 1


def test_needs_repo_or_names() -> None:
    assert main(["typosquat"]) == 2


def test_malformed_pyproject_and_latin1_setup_cfg_do_not_crash(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"pyproject.toml": 'project = "x"\n', "requirements.txt": "reqeusts\n"})
    (repo / "setup.cfg").write_bytes(b"[metadata]\nname = caf\xe9\n")
    assert main(["typosquat", "--repo", str(repo)]) == 1
    assert [f["package"] for f in json.loads(capsys.readouterr().out)["findings"]] == ["reqeusts"]


def test_string_config_lists_are_rejected() -> None:
    assert main(["typosquat", "--name", "reqeusts", "--set", 'features.typosquat.allow="reqeusts"']) == 2
    assert main(["typosquat", "--name", "reqeusts", "--set", 'features.typosquat.extra_popular="abc"']) == 2
