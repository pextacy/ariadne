"""Tests for the import-graph feature (``ariadne graph``)."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

import pytest

from ariadne.cli import main
from ariadne.features import import_graph as ig
from ariadne.features import _import_graph_scan as scan

from _support import write_file as _write


def _spec(tmp_path: Path) -> Path:
    spec = {"id": "requests-to-httpx", "title": "requests -> httpx", "description": "d",
            "source_api": ["requests.get", "requests.Session", "requests.exceptions.Timeout"],
            "target_api": ["httpx.get", "httpx.Client", "httpx.TimeoutException"]}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec), encoding="utf-8")
    return p


def _repo(tmp_path: Path) -> Path:
    """pkg.client uses requests; pkg.service imports it; pkg.cli imports service; pkg.util is unrelated."""
    repo = tmp_path / "repo"
    _write(repo, "src/pkg/__init__.py", "from .service import run\n")
    _write(repo, "src/pkg/client.py",
           "import requests as r\nfrom requests.exceptions import Timeout\nimport json\n\n"
           "def fetch(u):\n    try:\n        return r.get(u)\n    except Timeout:\n        return None\n")
    _write(repo, "src/pkg/service.py", "from . import client\nfrom .util import helper\n\n"
                                       "def run():\n    return client.fetch(helper())\n")
    _write(repo, "src/pkg/cli.py", "from pkg.service import run\nimport numpy\n")
    _write(repo, "src/pkg/util.py", "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                                    "    from pkg import cli\n\ndef helper():\n    from pkg import service\n"
                                    "    return 'x'\n")
    _write(repo, "tests/test_client.py", "from pkg.client import fetch\n")
    _write(repo, "tests/test_util.py", "from pkg.util import helper\n")
    _write(repo, "src/pkg/broken.py", "def oops(:\n")
    _write(repo, ".venv/lib/skip.py", "import requests\n")
    return repo


def _doc(repo: Path, spec: Path | None, depth: int | None = None) -> dict:
    return ig.build(repo, {}, spec, depth, 20)[1]


def _node(doc: dict, name: str) -> dict:
    return next(n for n in doc["nodes"] if n["id"] == name)


def test_module_names_follow_packages_and_src_layout() -> None:
    rels = [PurePosixPath(p) for p in ("src/pkg/__init__.py", "src/pkg/a.py", "scripts/conf.py", "docs/conf.py")]
    names = scan.module_names(rels)
    assert names[rels[0]] == "pkg" and names[rels[1]] == "pkg.a"
    assert names[rels[2]] == "scripts.conf" and names[rels[3]] == "docs.conf"   # clash -> full path


def test_scan_resolves_relative_imports_aliases_and_flags(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    api = frozenset({"requests.get", "requests.exceptions.Timeout"})
    info = scan.scan_module(repo / "src/pkg/client.py", PurePosixPath("src/pkg/client.py"), "pkg.client", api)
    assert ("requests.get", 7) in info.source_hits
    assert ("requests.exceptions.Timeout", 2) in info.source_hits and ("requests.exceptions.Timeout", 8) in info.source_hits
    util = scan.scan_module(repo / "src/pkg/util.py", PurePosixPath("src/pkg/util.py"), "pkg.util", api)
    by_target = {r.target: r for r in util.imports}
    assert by_target["pkg.cli"].type_only and not by_target["pkg.cli"].lazy
    assert by_target["pkg.service"].lazy
    svc = scan.scan_module(repo / "src/pkg/service.py", PurePosixPath("src/pkg/service.py"), "pkg.service", api)
    assert {r.target for r in svc.imports} == {"pkg.client", "pkg.util.helper"}


def test_direct_transitive_metrics_and_impacted_tests(tmp_path: Path) -> None:
    doc = _doc(_repo(tmp_path), _spec(tmp_path))
    s = doc["summary"]
    assert s["direct"] == ["pkg.client"]
    # pkg.util imports pkg.service lazily, so it (and test_util) are affected as well
    assert set(s["transitive"]) == {"pkg", "pkg.service", "pkg.cli", "pkg.util", "test_client", "test_util"}
    assert _node(doc, "pkg.cli")["distance"] == 2 and _node(doc, "test_util")["distance"] == 3
    assert _node(doc, "pkg.broken")["role"] == "other"
    assert s["impacted_tests"] == ["tests/test_client.py", "tests/test_util.py"]
    client = _node(doc, "pkg.client")
    assert client["fan_in"] == 2 and client["fan_out"] == 0 and client["source_hits"] == 3
    assert client["external_imports"] == ["requests"]                      # json is stdlib
    assert _node(doc, "pkg.cli")["external_imports"] == ["numpy"]
    assert _node(doc, "test_client")["is_test"] and not _node(doc, "pkg.cli")["is_test"]
    assert not any(n["path"].startswith(".venv") for n in doc["nodes"])


def test_depth_limits_transitive_marking(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path), _spec(tmp_path)
    assert _doc(repo, spec, depth=0)["summary"]["transitive"] == []
    assert set(_doc(repo, spec, depth=1)["summary"]["transitive"]) == {"pkg.service", "test_client"}


def test_edges_flags_cycles_and_parse_errors(tmp_path: Path) -> None:
    doc = _doc(_repo(tmp_path), _spec(tmp_path))
    edges = {(e["src"], e["dst"]): e for e in doc["edges"]}
    assert edges[("pkg.util", "pkg.cli")]["type_only"]
    assert edges[("pkg.util", "pkg.service")]["lazy"]
    assert not edges[("pkg.service", "pkg.client")]["lazy"]
    assert ["pkg.cli", "pkg.service", "pkg.util"] in doc["cycles"]
    assert doc["parse_errors"][0]["path"] == "src/pkg/broken.py"
    assert "SyntaxError" in doc["parse_errors"][0]["error"]


def test_without_spec_everything_is_other(tmp_path: Path) -> None:
    doc = _doc(_repo(tmp_path), None)
    assert doc["spec"] is None and doc["summary"]["n_direct"] == 0
    assert {n["role"] for n in doc["nodes"]} == {"other"}


def test_cli_json_default(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["graph", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path))])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["source_roots"] == ["requests"] and doc["summary"]["n_direct"] == 1


def test_cli_mermaid_focus_hides_unrelated_and_tests(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["graph", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path)),
               "--format", "mermaid", "--no-tests", "--depth", "1", "--fence"])
    out = capsys.readouterr().out
    assert rc == 0 and out.startswith("```mermaid\nflowchart LR")
    assert "pkg.client" in out and "pkg.service" in out and "requests<br/>external" in out
    assert "pkg.cli<br/>" not in out and "test_client" not in out and "pkg.broken" not in out


def test_cli_dot_to_file_prints_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "out" / "g.dot"
    rc = main(["graph", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path)),
               "--format", "dot", "--all", "--out", str(out_file)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    dot = out_file.read_text(encoding="utf-8")
    assert dot.startswith('digraph "requests-to-httpx"') and dot.rstrip().endswith("}")
    assert '"pkg.util" -> "pkg.cli" [style=dotted];' in dot
    assert '"test_util"' in dot                          # --all draws unrelated modules too
    assert summary["summary"]["drawn"]["nodes"] == summary["summary"]["n_modules"] + 1


def test_max_nodes_keeps_direct_first(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "g.mmd"
    main(["graph", "--repo", str(_repo(tmp_path)), "--spec", str(_spec(tmp_path)), "--format", "mermaid",
          "--all", "--max-nodes", "1", "--out", str(out_file)])
    summary = json.loads(capsys.readouterr().out)
    assert "pkg.client" in out_file.read_text(encoding="utf-8")
    assert summary["notes"] and "max_nodes=1" in summary["notes"][0]


def test_cli_bad_input_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["graph", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["graph", "--repo", str(_repo(tmp_path)), "--spec", str(tmp_path / "nope.json")]) == 2
    assert main(["graph", "--repo", str(_repo(tmp_path)), "--depth", "-1"]) == 2
    assert "error" in capsys.readouterr().err


def test_mermaid_and_dot_escape_labels() -> None:
    from ariadne.features._import_graph_render import to_dot, to_mermaid

    node = {"id": 'we"ird<m>', "kind": "module", "role": "other", "fan_in": 0, "fan_out": 0,
            "source_hits": 0, "distance": None, "is_test": False}
    view = {"nodes": [node], "edges": []}
    assert "#quot;" in to_mermaid(view) and "&lt;m&gt;" in to_mermaid(view)
    assert '"we\\"ird<m>"' in to_dot(view)
