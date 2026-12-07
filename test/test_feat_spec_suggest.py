"""Tests for spec-suggest: rank specs by the source_api symbols a repo uses (AST) and declares."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_suggest as ss
from ariadne.features._spec_suggest_manifests import (
    declared,
    dist_for_module,
    parse_pyproject,
    parse_requirements_txt,
    parse_setup_cfg,
    parse_setup_py,
)


def _spec(sid: str, src: list[str], dst: list[str], rules: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"id": sid, "title": f"{sid} title", "description": "A migration used by the spec-suggest tests here.",
            "source_api": src, "target_api": dst, "rules": rules or [], "queries": ["q"]}


SPECS = {
    "http": _spec("http", ["requests.get", "requests.Session", "requests.post"], ["httpx.get", "httpx.Client", "httpx.post"],
                  [{"scope": "line", "match": r"\brequests\.get\(", "replace": "httpx.get(", "note": "get"}]),
    "tz": _spec("tz", ["pytz.timezone", "pytz.utc"], ["zoneinfo.ZoneInfo", "zoneinfo.ZoneInfo"]),
    "six": _spec("six", ["six.text_type"], ["builtins.str"]),
    "opt": _spec("opt", ["optparse.OptionParser"], ["argparse.ArgumentParser"]),
}


@pytest.fixture()
def specs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "specs"
    d.mkdir()
    for name, data in SPECS.items():
        (d / f"{name}.json").write_text(json.dumps(data))
    return d


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "pkg").mkdir(parents=True)
    (r / "pkg" / "a.py").write_text(
        "import requests\nfrom requests import Session\n\n"
        "def f(u):\n    s = Session()\n    return requests.get(u), requests.get(u + '1')\n")
    (r / "pkg" / "b.py").write_text("import requests as rq\n\nclass S(rq.Session):\n    pass\n")
    (r / "pkg" / "c.py").write_text("from optparse import OptionParser\np = OptionParser()\n")
    (r / "pkg" / "broken.py").write_text("def (:\n")
    (r / "requirements.txt").write_text("requests>=2.0  # http\nsix==1.16\n-r other.txt\n")
    (r / "pyproject.toml").write_text('[project]\nname = "x"\ndependencies = ["pytz>=2020", "attrs"]\n')
    return r


def test_manifest_parsers() -> None:
    reqs = parse_requirements_txt("requests[socks]>=2 # c\n\n-e .\ngit+https://x\nSix\n", "requirements.txt")
    assert [(r.name, r.line) for r in reqs] == [("requests", 1), ("six", 5)]
    py = parse_pyproject('[project]\ndependencies = ["pytz>=1"]\n[project.optional-dependencies]\nt = ["mock"]\n'
                         '[tool.poetry.dependencies]\npython = "^3.9"\nsimplejson = "*"\n', "pyproject.toml")
    assert {r.name for r in py} == {"pytz", "mock", "simplejson"}
    assert next(r for r in py if r.name == "pytz").line == 2
    cfg = parse_setup_cfg("[options]\ninstall_requires =\n    nose\n    six>=1\n", "setup.cfg")
    assert {r.name for r in cfg} == {"nose", "six"}
    sp = parse_setup_py("setup(install_requires=['requests>=2'], extras_require={'t': ['mock']})\n", "setup.py")
    assert {r.name for r in sp} == {"requests", "mock"}


def test_dist_for_module_aliases() -> None:
    assert dist_for_module("pkg_resources") == "setuptools" and dist_for_module("Simple_Json") == "simple-json"


def test_declared_walks_manifests(repo: Path) -> None:
    reqs, errors = declared(repo)
    assert {r.name for r in reqs} >= {"requests", "six", "pytz", "attrs"} and errors == []


def test_rank_order_and_numbers(repo: Path, specs_dir: Path) -> None:
    specs, errs = ss.load_specs(specs_dir)
    rep = ss.suggest(repo, specs, dict(ss.DEFAULTS))
    assert errs == [] and rep["applicable"] == ["http", "opt"]
    http = rep["suggestions"][0]
    assert http["id"] == "http" and http["files"] == 2 and http["symbols_used"] == 2
    assert {s["symbol"] for s in http["symbols"]} == {"requests.get", "requests.Session"}
    assert http["sites"] == 4  # a.py: from-import, Session(), the get line; b.py: the subclass base
    assert http["rewritable_sites"] == 1 and any("declares requests>=2.0" in w for w in http["why"])
    assert rep["files_scanned"] == 4 and len(rep["parse_errors"]) == 1


def test_declared_but_unused_and_stdlib(repo: Path, specs_dir: Path) -> None:
    specs, _ = ss.load_specs(specs_dir)
    rep = ss.suggest(repo, specs, dict(ss.DEFAULTS))
    na = {r["id"]: r["why"] for r in rep["not_applicable"]}
    assert na["tz"] == ["declares pytz>=2020 in pyproject.toml:3", "declared but never imported or used"]
    assert na["six"][-1] == "declared but never imported or used"
    opt = next(r for r in rep["suggestions"] if r["id"] == "opt")
    assert opt["declared"] == [{"module": "optparse", "stdlib": True}]


def test_symbol_details_have_kinds_and_examples(repo: Path, specs_dir: Path) -> None:
    specs, _ = ss.load_specs(specs_dir)
    http = ss.suggest(repo, specs, dict(ss.DEFAULTS))["suggestions"][0]
    sess = next(s for s in http["symbols"] if s["symbol"] == "requests.Session")
    assert sess["kinds"].get("subclass") == 1 and sess["kinds"].get("call") == 1 and not sess["rewrite_rule"]
    assert all(":" in e for e in sess["examples"])


def test_top_and_min_sites(repo: Path, specs_dir: Path) -> None:
    specs, _ = ss.load_specs(specs_dir)
    rep = ss.suggest(repo, specs, {**ss.DEFAULTS, "top": 1})
    assert [r["id"] for r in rep["suggestions"]] == ["http"] and rep["applicable"] == ["http", "opt"]
    rep = ss.suggest(repo, specs, {**ss.DEFAULTS, "min_sites": 3})
    assert rep["applicable"] == ["http"]


def test_exclude_dirs(repo: Path, specs_dir: Path) -> None:
    specs, _ = ss.load_specs(specs_dir)
    rep = ss.suggest(repo, specs, {**ss.DEFAULTS, "exclude_dirs": ["pkg"]})
    assert rep["applicable"] == [] and rep["files_scanned"] == 0


def test_parent_entry_claims_deeper_uses() -> None:
    assert ss._belongs("a.b.c", {"a.b"}) and not ss._belongs("a.bc", {"a.b"})


def test_broken_spec_reported(repo: Path, specs_dir: Path) -> None:
    (specs_dir / "zz.json").write_text("{}")
    specs, errs = ss.load_specs(specs_dir)
    assert len(specs) == 4 and errs and errs[0]["file"] == "zz.json"


def test_cli_json(repo: Path, specs_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-suggest", "--repo", str(repo), "--specs-dir", str(specs_dir)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["applicable"][0] == "http" and rep["spec_errors"] == []


def test_cli_md(repo: Path, specs_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-suggest", "--repo", str(repo), "--specs-dir", str(specs_dir), "--format", "md"]) == 0
    out = capsys.readouterr().out
    assert "| 1 | `http` |" in out and "### Not applicable" in out and "uses requests.get 2x" in out


def test_cli_md_nothing_applies(tmp_path: Path, specs_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["spec-suggest", "--repo", str(empty), "--specs-dir", str(specs_dir), "--format", "md"]) == 0
    assert "No spec applies" in capsys.readouterr().out


def test_cli_out(repo: Path, specs_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "rep" / "s.md"
    assert cli.main(["spec-suggest", "--repo", str(repo), "--specs-dir", str(specs_dir), "--format", "md",
                     "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["applicable"] == ["http", "opt"] and out.is_file()
    assert cli.main(["spec-suggest", "--repo", str(repo), "--specs-dir", str(specs_dir),
                     "--out", str(specs_dir / "x.json")]) == 2


def test_cli_bad_input(tmp_path: Path, specs_dir: Path) -> None:
    assert cli.main(["spec-suggest", "--repo", str(tmp_path / "nope"), "--specs-dir", str(specs_dir)]) == 2
    assert cli.main(["spec-suggest", "--repo", str(tmp_path), "--specs-dir", str(tmp_path / "nope")]) == 2
    assert cli.main(["spec-suggest", "--repo", str(tmp_path), "--specs-dir", str(specs_dir), "--top", "-1"]) == 2


def test_malformed_pyproject_tables_are_manifest_errors(tmp_path: Path) -> None:
    # Regression: `project = "x"` / a non-table poetry group raised AttributeError and aborted the scan.
    (tmp_path / "pyproject.toml").write_text('project = "x"\n')
    (tmp_path / "requirements.txt").write_text("requests==2.0\n")
    reqs, errors = declared(tmp_path)
    assert [r.name for r in reqs] == ["requests"] and errors[0]["path"] == "pyproject.toml"
