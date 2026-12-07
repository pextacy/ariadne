"""Tests for the impact feature (ariadne/features/impact_analysis.py); offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import impact_analysis as ia
from ariadne.features._impact_analysis_graph import build_call_graph, is_test_path, module_name

SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"

CORE = '''import requests


def _fetch(url):
    return requests.get(url)


class Client:
    def __init__(self):
        self.http = Transport()

    def get(self, url):
        return self._go(url)

    def _go(self, url):
        return _fetch(url)

    def send(self, url):
        return self.http.post(url)


class Transport:
    def post(self, url):
        return requests.post(url)


class Child(Client):
    def get(self, url):
        return super().get(url)
'''

API = '''from .core import Client


def public_get(url):
    c = Client()
    return c.get(url)


def orphan():
    def inner():
        return 1
    return inner()
'''

TEST = '''from pkg.api import public_get
from pkg.core import Client


def helper():
    return public_get("u")


def test_public():
    assert helper() is None


def test_send():
    Client().send("u")
'''

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.post"], "target_api": ["httpx.get", "httpx.post"]}


def _repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "core.py").write_text(CORE)
    (repo / "pkg" / "api.py").write_text(API)
    (repo / "pkg" / "broken.py").write_text("def x(:\n")
    (repo / "tests" / "test_api.py").write_text(TEST)
    (repo / "setup.cfg").write_text("[x]\nrequests = 1\n")
    return repo


def _site(path: str, line: int, snippet: str, risk: str = "medium") -> dict[str, Any]:
    return {"id": f"{path}#{line}", "chunk_id": path, "path": path, "line": line, "snippet": snippet,
            "risk": risk, "status": "pending"}


def _run(root: Path, repo: Path, sites: list[dict[str, Any]] | None = None) -> Path:
    run = root / "run"
    run.mkdir()
    sites = sites if sites is not None else [
        _site("pkg/core.py", 5, "    return requests.get(url)", "high"),
        _site("pkg/core.py", 23, "        return requests.post(url)"),
        _site("setup.cfg", 2, "requests = 1", "low"),
    ]
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def _cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any]]:
    rc = main(["impact", *argv])
    out = capsys.readouterr().out
    return rc, json.loads(out) if out.strip() else {}


def test_graph_resolves_self_import_class_attr_and_super(tmp_path: Path) -> None:
    g = build_call_graph(_repo(tmp_path))
    callers = lambda nid: g.callers.get(nid, {})  # noqa: E731
    assert callers("pkg.core:_fetch") == {"pkg.core:Client._go": "module"}
    assert callers("pkg.core:Client._go")["pkg.core:Client.get"] == "self"
    assert callers("pkg.core:Client.get")["pkg.api:public_get"] == "class"     # c = Client(); c.get()
    assert callers("pkg.core:Client.get")["pkg.core:Child.get"] == "self"      # super().get()
    assert callers("pkg.core:Transport.post")["pkg.core:Client.send"] == "class"  # self.http = Transport()
    assert callers("pkg.core:Client.__init__")["pkg.api:public_get"] == "import"
    assert callers("pkg.api:orphan.inner") == {"pkg.api:orphan": "local"}
    assert callers("pkg.api:public_get")["tests.test_api:helper"] == "import"
    stats = g.stats()
    assert stats["n_tests"] == 2 and stats["parse_errors"][0]["path"] == "pkg/broken.py"


def test_enclosing_picks_innermost_and_module_fallback(tmp_path: Path) -> None:
    g = build_call_graph(_repo(tmp_path))
    assert g.enclosing("pkg/api.py", 11).id == "pkg.api:orphan.inner"
    assert g.enclosing("pkg/core.py", 1).id == "pkg.core:<module>"
    assert g.enclosing("missing.py", 1) is None


def test_path_helpers() -> None:
    assert module_name("pkg/__init__.py") == "pkg" and module_name("a/b.py") == "a.b"
    assert is_test_path("tests/x.py") and is_test_path("pkg/test_a.py") and not is_test_path("pkg/a.py")


def test_by_name_heuristic_respects_ambiguity(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "m.py").write_text("class A:\n    def run(self):\n        pass\n\n"
                               "class B:\n    def run(self):\n        pass\n\n"
                               "def go(x):\n    x.run()\n")
    assert "m:go" not in build_call_graph(repo).callers.get("m:A.run", {})
    g = build_call_graph(repo, max_ambiguous=2)
    assert g.callers["m:A.run"]["m:go"] == "name" and g.callers["m:B.run"]["m:go"] == "name"


def test_analyze_reach_entry_points_tests_and_ordering(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    sites, _ = ia.load_run_sites(_run(tmp_path, repo))
    report = ia.analyze(repo, sites, dict(ia.DEFAULTS))
    by_path = {(s["path"], s["line"]): s for s in report["sites"]}
    fetch = by_path[("pkg/core.py", 5)]
    assert fetch["function"] == "pkg.core:_fetch" and fetch["located"] == "exact"
    callers = {c["symbol"]: c["depth"] for c in fetch["callers"]}
    assert callers["pkg.core:Client._go"] == 1 and callers["pkg.api:public_get"] == 3
    assert "pkg.core:Child.get" in callers and "tests.test_api:helper" not in callers
    assert {e["symbol"] for e in fetch["entry_points"]} >= {"pkg.core:Client.get", "pkg.api:public_get"}
    assert [t["symbol"] for t in fetch["tests"]] == ["tests.test_api:test_public"]
    cfg_site = by_path[("setup.cfg", 2)]
    assert cfg_site["function"] is None and cfg_site["located"] == "non-python"
    scores = [s["score"] for s in report["sites"]]
    assert scores == sorted(scores, reverse=True) and report["sites"][0] is fetch
    assert [f["path"] for f in report["files"]][0] == "pkg/core.py"
    assert report["summary"]["sites_without_function"] == 1


def test_depth_limits_callers_but_not_tests(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    sites, _ = ia.load_run_sites(_run(tmp_path, repo))
    report = ia.analyze(repo, sites[:1], {**ia.DEFAULTS, "depth": 1})
    site = report["sites"][0]
    assert [c["symbol"] for c in site["callers"]] == ["pkg.core:Client._go"]
    assert site["n_tests"] == 1


def test_locate_exact_shifted_stale_and_unchecked() -> None:
    lines = ["a", "b", "  target()", "c"]
    assert ia.locate({"line": 3, "snippet": "target()"}, lines, 5) == (3, "exact")
    assert ia.locate({"line": 1, "snippet": "target()"}, lines, 5) == (3, "shifted")
    assert ia.locate({"line": 1, "snippet": "target()"}, lines, 1) == (1, "stale")
    assert ia.locate({"line": 1, "snippet": ""}, lines, 5) == (1, "unchecked")


def test_score_components_monotonic() -> None:
    opts = dict(ia.DEFAULTS)
    low, _ = ia.score_site(0, 0, 0, 1, "low", False, opts)
    wide, _ = ia.score_site(10, 3, 2, 1, "low", False, opts)
    risky, _ = ia.score_site(10, 3, 2, 1, "high", False, opts)
    untested, parts = ia.score_site(10, 3, 2, 0, "high", False, opts)
    in_test, _ = ia.score_site(10, 3, 2, 0, "high", True, opts)
    assert low < wide < risky < untested and in_test < untested
    assert parts["untested_factor"] == opts["untested_factor"] and parts["reach"] == 18.0


def test_cli_run_mode_with_out_top_and_redaction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    run = _run(tmp_path, repo, [_site("pkg/core.py", 5, f"    return requests.get(url)  # {SECRET}")])
    out = tmp_path / "o" / "impact.json"
    rc, doc = _cli(capsys, "--run", str(run), "--out", str(out), "--top", "1", "--offline")
    assert rc == 0 and doc["n_sites"] == 1 and len(doc["sites"]) == 1
    assert json.loads(out.read_text())["sites"][0]["function"] == "pkg.core:_fetch"
    assert SECRET not in out.read_text()
    assert doc["sites"][0]["located"] == "stale"  # snippet (with comment) differs from the file line


def test_cli_spec_mode_path_filter_and_fail_above(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    rc, doc = _cli(capsys, "--spec", str(spec), "--repo", str(repo), "--path", "pkg/core.py",
                   "--fail-above", "1", "--top", "0")
    assert rc == 1 and doc["n_sites"] >= 2 and doc["sites"] == []
    assert doc["check"]["n_over"] == doc["n_sites"]
    apis = {s["api"] for s in ia.spec_sites(repo, spec)}
    assert {"requests.get", "requests.post"} <= apis
    rc, doc = _cli(capsys, "--spec", str(spec), "--repo", str(repo), "--fail-above", "1000")
    assert rc == 0 and doc["check"]["n_over"] == 0


@pytest.mark.parametrize("argv", [
    [],                                         # neither --run nor --spec
    ["--spec", "x.json"],                       # --spec without --repo
    ["--run", "missing-run-dir"],
    ["--run", "RUN", "--depth", "-1"],
    ["--run", "RUN", "--top", "-2"],
])
def test_cli_bad_input_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]) -> None:
    run = _run(tmp_path, _repo(tmp_path))
    argv = [str(run) if a == "RUN" else str(tmp_path / a) if a == "missing-run-dir" else a for a in argv]
    assert main(["impact", *argv]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_run_without_repo_and_bad_sites(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps([_site("a.py", 1, "x")]))
    assert main(["impact", "--run", str(run)]) == 2
    (run / "sites.json").write_text("{not json")
    assert main(["impact", "--run", str(run), "--repo", str(tmp_path)]) == 2
    (run / "sites.json").write_text(json.dumps({"a": 1}))
    assert main(["impact", "--run", str(run), "--repo", str(tmp_path)]) == 2
    assert capsys.readouterr().out == ""


def test_feature_listed(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["features"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "impact_analysis" not in doc["errors"]
    assert any(f["name"] == "impact-analysis" and f["commands"] == ["impact"] for f in doc["features"])


def test_path_filter_keeps_leading_dot_dirs_and_site_paths_stay_in_repo(tmp_path: Path) -> None:
    assert ia._norm_rel("./.github/x.py") == ".github/x.py"
    assert ia._norm_rel("././pkg/a.py") == "pkg/a.py"
    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "outside.py").write_text("x = 1\n")
    assert not ia._inside(repo, "../outside.py") and ia._inside(repo, "pkg/a.py")
