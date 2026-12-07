"""Tests for ``ariadne licenses`` (ariadne/features/license_check.py). Offline, tmp_path only.

A throwaway venv (no pip) with hand-written ``*.dist-info/METADATA`` files stands in for an
installed environment, so the real subprocess probe runs against known metadata.
"""
from __future__ import annotations

import json
import sys
import venv
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _license_check_probe as P
from ariadne.features import license_check as L

SPEC = {
    "id": "oldhttp-to-newhttp", "title": "t", "description": "d",
    "source_api": ["oldhttp.get", "oldhttp.Session"], "target_api": ["newhttp.get", "newhttp.Client"],
}


def _dist(site: Path, name: str, version: str, *, expr: str = "", license: str = "",
          classifiers: tuple[str, ...] = ()) -> None:
    d = site / f"{name.replace('-', '_')}-{version}.dist-info"
    d.mkdir(parents=True)
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}"]
    if expr:
        lines.append(f"License-Expression: {expr}")
    if license:
        lines.append(f"License: {license}")
    lines += [f"Classifier: {c}" for c in classifiers]
    (d / "METADATA").write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Path to a venv python with oldhttp (MIT), newhttp (GPL), lesser (LGPL classifier), plain (License text)."""
    root = tmp_path_factory.mktemp("venv")
    venv.create(root, with_pip=False, symlinks=sys.platform != "win32")
    site = next(root.glob("lib/python*/site-packages"))
    _dist(site, "oldhttp", "1.0", expr="MIT")
    _dist(site, "newhttp", "2.0", expr="GPL-3.0-or-later")
    _dist(site, "permhttp", "3.0", classifiers=("License :: OSI Approved :: Apache Software License",))
    _dist(site, "lesser", "0.1", classifiers=("License :: OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)",))
    _dist(site, "plain", "5", license="Permission is hereby granted, free of charge, to any person obtaining a copy")
    return root / "bin" / "python"


def _spec(tmp_path: Path) -> Path:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(SPEC))
    return path


@pytest.mark.parametrize("text,expected", [
    ("MIT", ("MIT", "permissive")),
    ("Apache-2.0 OR GPL-3.0-only", ("Apache", "permissive")),
    ("MIT AND GPL-2.0-only", ("GPL", "strong-copyleft")),
    ("(Apache-2.0 OR BSD-3-Clause) AND MPL-2.0", ("MPL", "weak-copyleft")),
    ("GPL-2.0-only WITH Classpath-exception-2.0", ("GPL", "strong-copyleft")),
    ("AGPL-3.0-or-later", ("AGPL", "strong-copyleft")),
    ("LGPL-2.1-or-later", ("LGPL", "weak-copyleft")),
    ("MIT AND Proprietary-Thing", ("", "unknown")),
    ("Mozilla Public License 2.0 (MPL 2.0)", ("MPL", "weak-copyleft")),
    ("BSD or GPL", ("BSD", "permissive")),
    ("Custom", ("", "unknown")),
])
def test_classify_text(text: str, expected: tuple[str, str]) -> None:
    assert P.classify_text(text) == expected


def test_classify_metadata_priority() -> None:
    meta = {"found": True, "license_expression": "MIT", "license": "GPL",
            "classifiers": ["License :: OSI Approved :: GNU General Public License (GPL)"]}
    assert P.classify(meta)["evidence"] == "License-Expression"
    meta.pop("license_expression")
    assert P.classify(meta) == {"license": "GNU General Public License (GPL)", "family": "GPL",
                                    "category": "strong-copyleft", "evidence": "classifier"}
    assert P.classify({"found": True, "license": "UNKNOWN", "classifiers": []})["category"] == "unknown"
    assert P.classify({"found": False})["evidence"] == "not installed"


def _row(name: str, category: str) -> dict[str, str]:
    return {"name": name, "category": category}


def test_migration_verdict() -> None:
    assert L.migration_verdict(_row("a", "permissive"), _row("b", "strong-copyleft"))["verdict"] == "more-restrictive"
    assert L.migration_verdict(_row("a", "weak-copyleft"), _row("b", "permissive"))["verdict"] == "ok"
    assert L.migration_verdict(_row("a", "permissive"), _row("b", "unknown"))["verdict"] == "unknown"


def test_probe_real_subprocess(env: Path) -> None:
    meta = P.probe(env, ["oldhttp", "newhttp", "missing-pkg"], timeout=30)
    assert meta["oldhttp"]["version"] == "1.0" and meta["oldhttp"]["license_expression"] == "MIT"
    assert meta["missing-pkg"] == {"found": False}


def test_spec_migration_flags_more_restrictive(env: Path, tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["licenses", "--spec", str(_spec(tmp_path)), "--python", str(env)]
    assert main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["migration"] == {"from": "oldhttp", "to": "newhttp", "from_category": "permissive",
                                   "to_category": "strong-copyleft", "verdict": "more-restrictive"}
    assert [p["role"] for p in report["packages"]] == ["source", "target"]
    assert main(argv + ["--fail-on", "restrictive"]) == 1
    assert "more restrictive" in json.loads(capsys.readouterr().out)["failures"][0]
    assert main(argv + ["--fail-on", "copyleft"]) == 1


def test_permissive_migration_passes(env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["licenses", "--from-pkg", "oldhttp", "--to-pkg", "permhttp", "--python", str(env),
                 "--fail-on", "copyleft"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["migration"]["verdict"] == "ok" and report["failures"] == []


def test_all_reads_manifests(env: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "requirements.txt").write_text("oldhttp==1.0\nlesser>=0.1\nplain\nghost-pkg\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0.1"\n'
                                         'dependencies = ["oldhttp>=1", "demo[extra]"]\n')
    code = main(["licenses", "--spec", str(_spec(tmp_path)), "--repo", str(repo), "--all",
                 "--python", str(env), "--fail-on", "unknown"])
    report = json.loads(capsys.readouterr().out)
    rows = {p["name"]: p for p in report["packages"]}
    assert set(rows) == {"oldhttp", "newhttp", "lesser", "plain", "ghost-pkg"}
    assert rows["lesser"]["category"] == "weak-copyleft" and rows["lesser"]["role"] == "dependency"
    assert rows["plain"]["family"] == "MIT" and rows["plain"]["evidence"] == "License"
    assert rows["ghost-pkg"]["installed"] is False
    assert code == 1 and report["failures"] == ["ghost-pkg is unknown (not installed)"]
    assert report["counts"] == {"permissive": 2, "strong-copyleft": 1, "unknown": 1, "weak-copyleft": 1}


@pytest.mark.parametrize("extra", [
    [],                                         # nothing to check
    ["--all"],                                  # --all without --repo
    ["--from-pkg", "same", "--to-pkg", "same"],
    ["--from-pkg", "a", "--to-pkg", "b", "--python", "{tmp}/no-python"],
    ["--spec", "{tmp}/missing.json"],
])
def test_bad_input_exits_2(tmp_path: Path, extra: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["licenses"] + [a.replace("{tmp}", str(tmp_path)) for a in extra]
    assert main(argv) == 2
    assert "error" in capsys.readouterr().err
