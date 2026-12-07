"""Tests for ``ariadne sbom`` (ariadne/features/sbom_gen.py). Offline, tmp_path only."""
from __future__ import annotations

import json
import sys
import venv
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import sbom_gen as S

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"
PYPROJECT = """[build-system]
requires = ["setuptools>=61"]

[project]
name = "demo-app"
version = "1.2.3"
dependencies = [
    "requests>=2.22",
    "Typing_Extensions",
    "demo-app[test]",
]

[project.optional-dependencies]
test = ["pytest==8.0.0"]
"""
SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d",
        "source_api": ["requests.get"], "target_api": ["httpx.get"]}
DIFF = """diff --git a/pyproject.toml b/pyproject.toml
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -8,3 +8,3 @@
 dependencies = [
-    "requests>=2.22",
+    "httpx>=0.27",
     "Typing_Extensions",
diff --git a/pkg/api.py b/pkg/api.py
--- a/pkg/api.py
+++ b/pkg/api.py
@@ -1 +1 @@
-import requests
+import httpx
"""


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(PYPROJECT)
    (repo / "requirements.txt").write_text(f"requests==2.31.0\nzeep @ https://u:{FAKE_KEY}@example.com/z.whl\n")
    (repo / "docs" / "requirements.txt").write_text("sphinx>=5\n")
    (repo / "Pipfile").write_text('[packages]\nattrs = "==23.1.0"\n\n[dev-packages]\nblack = "*"\n')
    (repo / "setup.cfg").write_text("[options]\ninstall_requires =\n    six>=1.0\n")
    (repo / "tox.ini").write_text("[testenv]\ndeps =\n    mock\n")
    return repo


def _components(bom: dict) -> dict[str, dict]:
    return {c["name"]: c for c in bom["components"]}


def _props(comp: dict, name: str) -> list[str]:
    return [p["value"] for p in comp["properties"] if p["name"] == name]


def test_purl_and_pins() -> None:
    assert S.purl("Typing_Extensions", "4.0") == "pkg:pypi/typing-extensions@4.0"
    assert S.purl("zope.interface", None) == "pkg:pypi/zope-interface"


def test_sbom_structure_and_scopes(tmp_path: Path) -> None:
    bom, summary = S.build_sbom(_repo(tmp_path))
    assert bom["bomFormat"] == "CycloneDX" and bom["specVersion"] == "1.5" and bom["version"] == 1
    assert bom["serialNumber"].startswith("urn:uuid:")
    assert bom["metadata"]["component"] == {"type": "application", "bom-ref": "root:demo-app", "name": "demo-app",
                                            "version": "1.2.3"}
    comps = _components(bom)
    assert set(comps) == {"attrs", "black", "pytest", "requests", "setuptools", "six", "sphinx",
                          "Typing_Extensions", "zeep"}  # tox.ini and the self-reference are left out
    assert comps["requests"]["scope"] == "required" and comps["pytest"]["scope"] == "optional"
    assert comps["sphinx"]["scope"] == "optional"     # docs/requirements.txt
    assert comps["black"]["scope"] == "optional" and comps["attrs"]["scope"] == "required"
    assert comps["pytest"]["version"] == "8.0.0" and comps["pytest"]["purl"] == "pkg:pypi/pytest@8.0.0"
    assert comps["attrs"]["version"] == "23.1.0"
    assert comps["requests"]["purl"] == "pkg:pypi/requests@2.31.0"  # the one exact pin wins over the range
    assert _props(comps["requests"], "ariadne:version-source") == ["pinned"]
    assert "version" not in comps["six"] and comps["six"]["purl"] == "pkg:pypi/six"
    assert len(_props(comps["requests"], "ariadne:declared")) == 2
    refs = [c["bom-ref"] for c in bom["components"]]
    assert len(set(refs)) == len(refs)
    assert bom["dependencies"][0] == {"ref": "root:demo-app", "dependsOn": sorted(refs)}
    assert summary["components"] == 9 and summary["errors"] == []


def test_include_tox(tmp_path: Path) -> None:
    bom, _ = S.build_sbom(_repo(tmp_path), include_tox=True)
    assert "mock" in _components(bom)


def test_deterministic_and_random_serial(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    a, _ = S.build_sbom(repo)
    b, _ = S.build_sbom(repo)
    assert json.dumps(a) == json.dumps(b)
    c, _ = S.build_sbom(repo, random_serial=True)
    assert c["serialNumber"] != a["serialNumber"]
    (repo / "setup.cfg").write_text("[options]\ninstall_requires =\n    six>=2.0\n")
    d, _ = S.build_sbom(repo)
    assert d["serialNumber"] != a["serialNumber"]
    t, _ = S.build_sbom(repo, timestamp=True)
    assert t["serialNumber"] == d["serialNumber"] and t["metadata"]["timestamp"].endswith("Z")


def test_secrets_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sbom", "--repo", str(_repo(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert FAKE_KEY not in out and "[REDACTED]" in out
    assert json.loads(out)["bomFormat"] == "CycloneDX"


def test_run_annotations(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": [], "planner": "offline-rules"}))
    (run / "diff.patch").write_text(DIFF)
    bom, summary = S.build_sbom(repo, run_dir=run)
    req = _components(bom)["requests"]
    assert _props(req, "ariadne:migration:role") == ["source"]
    assert _props(req, "ariadne:migration:change") == ["removed-by-run"]
    meta = {p["name"]: p["value"] for p in bom["metadata"]["properties"]}
    assert meta["ariadne:migration:added-not-declared"] == "httpx"
    assert meta["ariadne:migration:removed-still-declared"] == "requests"
    assert meta["ariadne:spec"] == "requests-to-httpx" and meta["ariadne:run"] == "run"
    assert summary["migration"] == {"roles": {"requests": "source", "httpx": "target"}, "added": ["httpx"],
                                    "removed": ["requests"]}


def test_python_resolves_versions_and_licenses(tmp_path: Path) -> None:
    root = tmp_path / "venv"
    venv.create(root, with_pip=False, symlinks=sys.platform != "win32")
    site = next(root.glob("lib/python*/site-packages"))
    meta_dir = site / "six-1.16.0.dist-info"
    meta_dir.mkdir()
    (meta_dir / "METADATA").write_text("Metadata-Version: 2.4\nName: six\nVersion: 1.16.0\nLicense-Expression: MIT\n")
    bom, summary = S.build_sbom(_repo(tmp_path), python=root / "bin" / "python")
    six = _components(bom)["six"]
    assert six["version"] == "1.16.0" and six["purl"] == "pkg:pypi/six@1.16.0"
    assert six["licenses"] == [{"license": {"id": "MIT"}}]
    assert _props(six, "ariadne:version-source") == ["installed"]
    assert _props(_components(bom)["sphinx"], "ariadne:version-source") == ["unresolved"]


def test_out_file_and_bad_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    (repo / "Pipfile").write_text("[packages\nbroken")
    out = tmp_path / "out" / "sbom.json"
    assert main(["sbom", "--repo", str(repo), "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["out"] == str(out.resolve()) and summary["errors"][0].startswith("Pipfile:")
    assert json.loads(out.read_text())["serialNumber"] == summary["serialNumber"]


@pytest.mark.parametrize("case", ["no-repo", "bad-run", "bad-python"])
def test_bad_input_exits_2(tmp_path: Path, case: str, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    argv = {"no-repo": ["sbom", "--repo", str(tmp_path / "nope")],
            "bad-run": ["sbom", "--repo", str(repo), "--run", str(tmp_path)],
            "bad-python": ["sbom", "--repo", str(repo), "--python", str(tmp_path / "py")]}[case]
    assert main(argv) == 2
    assert "error" in capsys.readouterr().err
