"""Tests for the stdlib spec pack: every spec loads, and an offline plan finds every usage."""
from __future__ import annotations

import ast
import json
import re
import textwrap
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_pack_stdlib as pack
from ariadne.pipeline import load_spec

from _support import planned_texts as _planned_files, sites_by_line as _sites

DATETIME_FILES = {
    "app/clock.py": '''
        """Clock helpers."""
        from datetime import datetime
        from dataclasses import dataclass, field


        def now():
            return datetime.utcnow()


        def from_epoch(ts):
            return datetime.utcfromtimestamp(int(ts))


        @dataclass
        class Event:
            name: str
            at: datetime = field(default_factory=datetime.utcnow)
        ''',
    "app/legacy.py": '''
        import datetime as dt


        def stamp():
            return dt.datetime.utcnow().isoformat()


        def conv(ts):
            return dt.datetime.utcfromtimestamp(ts)
        ''',
    "app/only_import.py": '''
        from datetime import datetime


        def parse(s):
            return datetime.fromisoformat(s)
        ''',
    "app/unrelated.py": '''
        from datetime import date


        def today():
            return date.today()
        ''',
}

PKG_FILES = {
    "plug/__init__.py": '''
        import pkg_resources

        try:
            __version__ = pkg_resources.get_distribution("plug").version
        except pkg_resources.DistributionNotFound:
            __version__ = "0.0.0"


        def plugins():
            return [ep.load() for ep in pkg_resources.iter_entry_points("plug.plugins")]


        def one(name):
            return list(pkg_resources.iter_entry_points(group="plug.plugins", name=name))


        def data_path():
            return pkg_resources.resource_filename("plug", "data/schema.json")


        def data_bytes():
            return pkg_resources.resource_string("plug", "data/schema.json")
        ''',
    "plug/meta.py": '''
        from pkg_resources import get_distribution, DistributionNotFound, require


        def version(name):
            try:
                return get_distribution(name).version
            except DistributionNotFound:
                return None


        def check():
            return require("plug>=1.0")
        ''',
    "plug/files.py": '''
        from pkg_resources import resource_stream, resource_listdir, resource_isdir


        def open_schema():
            return resource_stream("plug", "data/schema.json")


        def names():
            return resource_listdir("plug", "data")


        def is_dir():
            return resource_isdir("plug", "data")
        ''',
}

DISTUTILS_FILES = {
    "tools/build.py": '''
        import os
        from distutils.util import strtobool
        from distutils.version import LooseVersion, StrictVersion as SV
        from distutils.spawn import find_executable
        from distutils.dir_util import copy_tree


        def debug():
            return bool(strtobool(os.environ.get("DEBUG", "0")))


        def new_enough(v):
            return LooseVersion(v) >= LooseVersion("1.2") and SV(v) > SV("0.1")


        def git():
            return find_executable("git")


        def stage(src, dst):
            copy_tree(src, dst)
        ''',
    "tools/legacy.py": '''
        import distutils.spawn
        import distutils.version


        def cc():
            return distutils.spawn.find_executable("cc")


        def parse(v):
            return distutils.version.LooseVersion(v)
        ''',
}

# (path, line) of every usage the pipeline must report, import statements included.
EXPECTED: dict[str, set[tuple[str, int]]] = {
    "datetime-utcnow": {("app/clock.py", 2), ("app/clock.py", 7), ("app/clock.py", 11), ("app/clock.py", 17),
                        ("app/legacy.py", 1), ("app/legacy.py", 5), ("app/legacy.py", 9),
                        ("app/only_import.py", 1)},
    "pkg-resources-to-importlib": {("plug/__init__.py", n) for n in (1, 4, 5, 10, 14, 18, 22)}
    | {("plug/meta.py", n) for n in (1, 6, 7, 12)} | {("plug/files.py", n) for n in (1, 5, 9, 13)},
    "distutils-removal": {("tools/build.py", n) for n in (2, 3, 4, 5, 9, 13, 17, 21)}
    | {("tools/legacy.py", n) for n in (1, 2, 6, 10)},
}


def _make_repo(root: Path, files: dict[str, str]) -> Path:
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(body).lstrip("\n"))
    for pkg in {Path(rel).parent for rel in files}:
        init = root / pkg / "__init__.py"
        if not init.exists():
            init.write_text("")
    return root


def _plan(tmp_path: Path, spec_name: str, files: dict[str, str], capsys: pytest.CaptureFixture[str]) -> Path:
    repo = _make_repo(tmp_path / "repo", files)
    run_dir = tmp_path / "run"
    rc = cli.main(["plan", "--repo", str(repo), "--spec", str(pack.spec_dir() / spec_name), "--offline",
                   "--run-dir", str(run_dir), "--set", f"report.out_dir={tmp_path / 'out'}"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert isinstance(summary, dict)
    return run_dir


def _exec(text: str, monkeypatch: pytest.MonkeyPatch, name: str) -> dict[str, Any]:
    """Run planned module text as a registered module (dataclasses look their module up)."""
    import sys
    import types

    mod = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, mod)
    exec(compile(text, f"<planned {name}>", "exec"), mod.__dict__)  # noqa: S102 - our own fixture code
    return mod.__dict__


def test_feature_contract_and_spec_files_load() -> None:
    assert pack.FEATURE["commands"] == []
    assert pack.FEATURE["name"] == "spec-pack-stdlib"
    pack.register(object())  # no-op: must not touch the sub-parsers object
    specs = pack.load_pack()
    assert [s.id + ".json" for s in specs] == pack.SPECS
    for path, spec in zip(pack.spec_paths(), specs, strict=True):
        assert path.is_file()
        assert load_spec(path).id == spec.id


@pytest.mark.parametrize("name", pack.SPECS)
def test_spec_shape_and_rules_compile(name: str) -> None:
    spec = load_spec(pack.spec_dir() / name)
    assert len(spec.source_api) == len(spec.target_api)
    assert all(s != t for s, t in zip(spec.source_api, spec.target_api, strict=True))
    assert len(set(spec.source_api)) == len(spec.source_api)
    assert len(spec.queries) >= 5
    assert "SEMANTIC DIFFERENCES" in spec.description
    for rule in spec.rules:
        assert rule["scope"] in ("line", "import", "file") and rule["note"]
        re.compile(rule["match"], re.MULTILINE)
        if rule["scope"] == "file":
            re.compile(rule["file_match"])


@pytest.mark.parametrize("name", pack.SPECS)
def test_spec_lint_is_clean(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["spec-lint", str(pack.spec_dir() / name)])
    out = capsys.readouterr().out
    assert rc == 0, out


def test_features_command_lists_the_pack(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert "spec_pack_stdlib" not in cat["errors"]
    names = {f["module"]: f for f in cat["features"]}
    assert names["spec_pack_stdlib"]["commands"] == []


@pytest.mark.parametrize(("spec_name", "files"), [
    ("datetime-utcnow.json", DATETIME_FILES),
    ("pkg-resources-to-importlib.json", PKG_FILES),
    ("distutils-removal.json", DISTUTILS_FILES),
])
def test_offline_plan_finds_every_usage(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                        spec_name: str, files: dict[str, str]) -> None:
    run_dir = _plan(tmp_path, spec_name, files, capsys)
    spec_id = spec_name.removesuffix(".json")
    assert set(_sites(run_dir)) == EXPECTED[spec_id]
    ev = json.loads((run_dir / "eval.json").read_text())
    assert ev["ground_truth"]["n_sites"] == len(EXPECTED[spec_id])
    assert ev["retrieval"]["recall"] == 1.0
    assert ev["sites"]["recall"] == 1.0
    assert ev["sites"]["missed"] == []


def test_datetime_plan_rewrites_to_aware_utc(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = _plan(tmp_path, "datetime-utcnow.json", DATETIME_FILES, capsys)
    planned = _planned_files(run_dir, tmp_path / "repo")
    assert "app/only_import.py" not in planned  # no utcnow usage: its import is left alone
    clock, legacy = planned["app/clock.py"], planned["app/legacy.py"]
    assert "from datetime import datetime, timezone" in clock
    assert "utcnow" not in clock and "utcfromtimestamp" not in clock
    assert "dt.datetime.now(dt.timezone.utc)" in legacy
    clock_ns = _exec(clock, monkeypatch, "fixture_clock")
    assert clock_ns["now"]().tzinfo is not None
    assert clock_ns["from_epoch"](0).isoformat() == "1970-01-01T00:00:00+00:00"
    assert _exec(legacy, monkeypatch, "fixture_legacy")["stamp"]().endswith("+00:00")
    assert clock_ns["Event"]("x").at.tzinfo is not None


def test_datetime_does_not_duplicate_existing_timezone_import(tmp_path: Path,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    files = {"m.py": '''
        from datetime import datetime, timezone


        def now():
            return datetime.utcnow()
        '''}
    run_dir = _plan(tmp_path, "datetime-utcnow.json", files, capsys)
    text = _planned_files(run_dir, tmp_path / "repo")["m.py"]
    assert text.count("timezone") == 2 and "datetime.now(timezone.utc)" in text
    ast.parse(text)


def test_pkg_resources_plan_rewrites_and_keeps_unmigrated(tmp_path: Path,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = _plan(tmp_path, "pkg-resources-to-importlib.json", PKG_FILES, capsys)
    planned = _planned_files(run_dir, tmp_path / "repo")
    init = planned["plug/__init__.py"]
    assert "pkg_resources" not in init
    assert 'importlib.metadata.version("plug")' in init
    assert 'importlib.metadata.entry_points(group="plug.plugins", name=name)' in init
    assert 'str(importlib.resources.files("plug").joinpath("data/schema.json"))' in init
    assert "import importlib.metadata" in init
    meta = planned["plug/meta.py"]
    assert "from pkg_resources import" in meta  # require() has no mechanical rule: old import stays
    assert "except importlib.metadata.PackageNotFoundError:" in meta
    for text in planned.values():
        ast.parse(text)
    skipped = {k for k, s in _sites(run_dir).items() if s["status"] == "skipped"}
    assert ("plug/meta.py", 12) in skipped


def test_pkg_resources_rewritten_resources_work(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = _plan(tmp_path, "pkg-resources-to-importlib.json", PKG_FILES, capsys)
    repo = tmp_path / "repo"
    planned = _planned_files(run_dir, repo)
    pkg = tmp_path / "site" / "plug"
    (pkg / "data").mkdir(parents=True)
    (pkg / "data" / "schema.json").write_text("{}")
    (pkg / "__init__.py").write_text("")
    (pkg / "files.py").write_text(planned["plug/files.py"])
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    import importlib
    import sys

    monkeypatch.delitem(sys.modules, "plug", raising=False)
    monkeypatch.delitem(sys.modules, "plug.files", raising=False)
    files = importlib.import_module("plug.files")
    with files.open_schema() as fh:
        assert fh.read() == b"{}"
    assert files.names() == ["schema.json"]
    assert files.is_dir() is True


def test_distutils_plan_rewrites_imports_and_calls(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = _plan(tmp_path, "distutils-removal.json", DISTUTILS_FILES, capsys)
    planned = _planned_files(run_dir, tmp_path / "repo")
    build, legacy = planned["tools/build.py"], planned["tools/legacy.py"]
    assert "from packaging.version import Version as LooseVersion, Version as SV" in build
    assert "from shutil import which as find_executable" in build
    assert "shutil.copytree(src, dst, dirs_exist_ok=True)" in build
    assert "from distutils.util import strtobool" in build  # no safe mechanical rule
    assert "shutil.which(\"cc\")" in legacy and "packaging.version.Version(v)" in legacy
    assert "distutils" not in legacy
    sites = _sites(run_dir)
    assert sites[("tools/build.py", 9)]["status"] == "skipped"

    ns = _exec(legacy, monkeypatch, "fixture_du_legacy")
    assert ns["parse"]("1.10") > ns["parse"]("1.9")
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "f.txt").write_text("x")
    dst.mkdir()
    no_strtobool = build.replace("from distutils.util import strtobool\n", "")
    ns = _exec(no_strtobool, monkeypatch, "fixture_du_build")
    ns["stage"](str(src), str(dst))
    ns["stage"](str(src), str(dst))  # dirs_exist_ok: a second copy over an existing tree works
    assert (dst / "sub" / "f.txt").read_text() == "x"
    assert ns["new_enough"]("1.3") is True
