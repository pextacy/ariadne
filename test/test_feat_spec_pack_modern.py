"""Tests for the modern spec pack: every spec loads and lints, offline plans find every usage,
and the rewritten code behaves like the original."""
from __future__ import annotations

import asyncio
import json
import re
import textwrap
import warnings
import zoneinfo
from datetime import datetime
from pathlib import Path

import pytest

from ariadne import cli
from ariadne.core.types import MigrationSpec
from ariadne.features import spec_pack_modern as pack
from ariadne.features.spec_test import Case, run_cases
from ariadne.pipeline import load_spec

from _support import exec_module as _exec, make_package_repo as _make_repo, planned_texts as _planned, sites_by_line as _sites

PYTZ_FILES = {
    "app/zones.py": '''
        """Zone helpers."""
        import pytz
        from datetime import datetime

        BERLIN = pytz.timezone("Europe/Berlin")


        def now_utc():
            return datetime.now(pytz.utc)


        def stamp(dt):
            return pytz.utc.localize(dt).isoformat()


        def lookup(name):
            try:
                return pytz.timezone(name)
            except pytz.UnknownTimeZoneError:
                return None


        def lookup2(name):
            try:
                return pytz.timezone(name)
            except (TypeError, pytz.exceptions.UnknownTimeZoneError):
                return None


        def names():
            return pytz.all_timezones


        def is_utc(dt):
            return dt.tzinfo is pytz.UTC
        ''',
    "app/legacy.py": '''
        import pytz


        def local(dt, name):
            return pytz.timezone(name).localize(dt)
        ''',
}

OPTPARSE_FILES = {
    "cli/main.py": '''
        """Command line."""
        import optparse


        def build():
            parser = optparse.OptionParser(usage="%prog [options] FILE", description="demo tool")
            parser.add_option("-v", "--verbose", action="store_true", dest="verbose", default=False,
                              help="talk more")
            parser.add_option("-n", "--count", type="int", default=3, help="repeat N times [default: %default]")
            parser.add_option("--mode", type="choice", choices=["a", "b"], default="a", help="mode")
            parser.add_option("--name", type="string", help="a name")
            return parser


        def main(argv=None):
            parser = build()
            (options, args) = parser.parse_args(argv)
            return options, args
        ''',
    "cli/old.py": '''
        from optparse import OptionParser


        def cb(option, opt, value, parser):
            parser.values.seen = True


        def build():
            p = OptionParser()
            p.add_option("--x", action="callback", callback=cb)
            return p
        ''',
    "cli/short.py": '''
        from optparse import OptionParser


        def parse(argv):
            p = OptionParser(prog="short")
            p.add_option("-q", action="store_true", dest="quiet", default=False)
            opts, rest = p.parse_args(argv)
            return opts.quiet, rest
        ''',
}

ASYNCIO_FILES = {
    "jobs/run.py": '''
        import asyncio


        async def fetch(n):
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, pow, n, 2)


        async def main():
            return await fetch(3)


        if __name__ == "__main__":
            loop = asyncio.get_event_loop()
            result = loop.run_until_complete(main())
            loop.close()
            print(result)
        ''',
    "jobs/script.py": '''
        import asyncio


        async def square(n):
            await asyncio.sleep(0)
            return n * n


        def entry(n):
            ev = asyncio.get_event_loop()
            value = ev.run_until_complete(square(n))
            ev.close()
            return value
        ''',
    "jobs/oneliner.py": '''
        import asyncio


        async def work():
            await asyncio.sleep(0)
            return 7


        def cli():
            return asyncio.get_event_loop().run_until_complete(work())
        ''',
    "jobs/server.py": '''
        import asyncio


        def serve():
            loop = asyncio.get_event_loop()
            loop.run_until_complete(asyncio.gather(asyncio.sleep(0)))
            loop.run_forever()
        ''',
    "jobs/inline.py": '''
        import asyncio


        async def offload(fn):
            return await asyncio.get_event_loop().run_in_executor(None, fn)
        ''',
}

EXPECTED: dict[str, set[tuple[str, int]]] = {
    "pytz-to-zoneinfo": {("app/legacy.py", 1), ("app/legacy.py", 5)}
    | {("app/zones.py", n) for n in (2, 5, 9, 13, 18, 19, 25, 26, 31, 35)},
    "optparse-to-argparse": {("cli/main.py", 2), ("cli/main.py", 6), ("cli/old.py", 1), ("cli/old.py", 9),
                             ("cli/short.py", 1), ("cli/short.py", 5)},
    "asyncio-get-event-loop": {("jobs/run.py", n) for n in (1, 5, 14)} | {("jobs/script.py", n) for n in (1, 10)}
    | {("jobs/oneliner.py", 1), ("jobs/oneliner.py", 10), ("jobs/server.py", 1), ("jobs/server.py", 5),
       ("jobs/inline.py", 1), ("jobs/inline.py", 5)},
}


def _plan(tmp_path: Path, spec_name: str, files: dict[str, str], capsys: pytest.CaptureFixture[str]) -> Path:
    repo = _make_repo(tmp_path / "repo", files)
    run_dir = tmp_path / "run"
    rc = cli.main(["plan", "--repo", str(repo), "--spec", str(pack.spec_dir() / spec_name), "--offline",
                   "--run-dir", str(run_dir), "--set", f"report.out_dir={tmp_path / 'out'}"])
    assert rc == 0
    capsys.readouterr()
    return run_dir


def test_feature_contract_and_spec_files_load() -> None:
    assert pack.FEATURE["name"] == "spec-pack-modern" and pack.FEATURE["commands"] == []
    pack.register(object())
    specs = pack.load_pack()
    assert [s.id + ".json" for s in specs] == pack.SPECS
    assert all(p.is_file() for p in pack.spec_paths())


@pytest.mark.parametrize("name", pack.SPECS)
def test_spec_shape_and_rules_compile(name: str) -> None:
    spec = load_spec(pack.spec_dir() / name)
    assert len(spec.source_api) == len(spec.target_api)
    assert all(s != t for s, t in zip(spec.source_api, spec.target_api, strict=True))
    assert len(set(spec.source_api)) == len(spec.source_api)
    assert len(spec.queries) >= 5 and "SEMANTIC DIFFERENCES" in spec.description
    for rule in spec.rules:
        assert rule["scope"] in ("line", "import", "file", "keep") and rule["note"]
        re.compile(rule.get("match") or rule["file_match"], re.MULTILINE)


@pytest.mark.parametrize("name", pack.SPECS)
def test_spec_lint_is_clean(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-lint", str(pack.spec_dir() / name), "--strict"]) == 0, capsys.readouterr().out


def test_specs_validate_accepts_the_pack(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["specs", "validate"])
    report = json.loads(capsys.readouterr().out)
    mine = {r["id"]: r for r in report["results"] if r["id"] in {n.removesuffix(".json") for n in pack.SPECS}}
    assert set(mine) == {n.removesuffix(".json") for n in pack.SPECS}
    assert all(r["ok"] and not r["errors"] and not r["warnings"] for r in mine.values())


def test_features_command_lists_the_pack(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert "spec_pack_modern" not in cat["errors"]
    assert {f["module"]: f for f in cat["features"]}["spec_pack_modern"]["commands"] == []


@pytest.mark.parametrize(("spec_name", "files"), [
    ("pytz-to-zoneinfo.json", PYTZ_FILES),
    ("optparse-to-argparse.json", OPTPARSE_FILES),
    ("asyncio-get-event-loop.json", ASYNCIO_FILES),
])
def test_offline_plan_finds_every_usage(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                        spec_name: str, files: dict[str, str]) -> None:
    run_dir = _plan(tmp_path, spec_name, files, capsys)
    spec_id = spec_name.removesuffix(".json")
    assert set(_sites(run_dir)) == EXPECTED[spec_id]
    ev = json.loads((run_dir / "eval.json").read_text())
    assert ev["retrieval"]["recall"] == 1.0 and ev["sites"]["recall"] == 1.0


def test_pytz_plan_rewrites_and_behaves(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = _plan(tmp_path, "pytz-to-zoneinfo.json", PYTZ_FILES, capsys)
    planned = _planned(run_dir, tmp_path / "repo")
    assert "app/legacy.py" not in planned  # tz.localize: kept on pytz by the keep rule
    assert {s["status"] for k, s in _sites(run_dir).items() if k[0] == "app/legacy.py"} == {"skipped"}
    zones = planned["app/zones.py"]
    assert "pytz" not in zones and "import zoneinfo" in zones
    assert "except (zoneinfo.ZoneInfoNotFoundError, ValueError):" in zones
    assert "except (TypeError, zoneinfo.ZoneInfoNotFoundError, ValueError):" in zones
    ns = _exec(zones, monkeypatch, "fixture_zones")
    assert ns["BERLIN"].key == "Europe/Berlin"
    assert ns["now_utc"]().utcoffset().total_seconds() == 0
    assert ns["stamp"](datetime(2024, 1, 2, 3, 4)) == "2024-01-02T03:04:00+00:00"
    assert ns["lookup"]("Nope/Zone") is None and ns["lookup"]("") is None and ns["lookup2"]("../x") is None
    assert "Europe/Berlin" in ns["names"]() and ns["names"]() == sorted(ns["names"]())
    assert ns["is_utc"](datetime.now(zoneinfo.ZoneInfo("UTC"))) is True


def test_optparse_plan_rewrites_and_parses_like_before(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = _plan(tmp_path, "optparse-to-argparse.json", OPTPARSE_FILES, capsys)
    planned = _planned(run_dir, tmp_path / "repo")
    assert "cli/old.py" not in planned  # callback option: kept on optparse
    main = planned["cli/main.py"]
    assert "optparse" not in main and "add_option" not in main
    assert 'usage="%(prog)s [options] FILE"' in main and "type=int" in main and "[default: %(default)s]" in main
    assert "(options, args) = parser.parse_known_args(argv)" in main
    argv = ["-v", "-n", "5", "--mode", "b", "--name", "x", "file.txt"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # optparse itself, for the reference run
        before = _exec(textwrap.dedent(OPTPARSE_FILES["cli/main.py"]), monkeypatch, "fixture_opt_old")["main"](argv)
    after = _exec(main, monkeypatch, "fixture_opt_new")["main"](argv)
    fields = ("verbose", "count", "mode", "name")
    assert [getattr(after[0], f) for f in fields] == [getattr(before[0], f) for f in fields] == [True, 5, "b", "x"]
    assert after[1] == before[1] == ["file.txt"]
    defaults = _exec(main, monkeypatch, "fixture_opt_new2")["main"]([])
    assert (defaults[0].count, defaults[0].mode, defaults[1]) == (3, "a", [])
    help_text = _exec(main, monkeypatch, "fixture_opt_new3")["build"]().format_help()
    assert "[default: 3]" in help_text
    short = _exec(planned["cli/short.py"], monkeypatch, "fixture_opt_short")
    assert "from argparse import ArgumentParser" in planned["cli/short.py"]
    assert short["parse"](["-q", "a", "b"]) == (True, ["a", "b"])


def test_asyncio_plan_rewrites_safe_shapes_only(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = _plan(tmp_path, "asyncio-get-event-loop.json", ASYNCIO_FILES, capsys)
    planned = _planned(run_dir, tmp_path / "repo")
    assert "jobs/server.py" not in planned  # gather() is a future, and the loop is kept for run_forever
    run = planned["jobs/run.py"]
    assert "    loop = asyncio.get_running_loop()" in run
    assert "    loop = asyncio.get_event_loop()" in run  # `loop` is reused in fetch(): entry block left for review
    script = planned["jobs/script.py"]
    assert "    value = asyncio.run(square(n))" in script and "get_event_loop" not in script and "ev." not in script
    assert "asyncio.run(work())" in planned["jobs/oneliner.py"]
    assert "await asyncio.get_running_loop().run_in_executor(None, fn)" in planned["jobs/inline.py"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert _exec(script, monkeypatch, "fixture_aio_script")["entry"](4) == 16
        assert _exec(planned["jobs/oneliner.py"], monkeypatch, "fixture_aio_one")["cli"]() == 7
        ns = _exec(run, monkeypatch, "fixture_aio_run")
        assert asyncio.run(ns["main"]()) == 9
        inline = _exec(planned["jobs/inline.py"], monkeypatch, "fixture_aio_inline")
        assert asyncio.run(inline["offload"](lambda: 42)) == 42


CASES: dict[str, list[tuple[str, str]]] = {
    "pytz-to-zoneinfo": [
        ("import pytz\nx = pytz.utc.localize(make())", "import zoneinfo\nx = make().replace(tzinfo=zoneinfo.ZoneInfo(\"UTC\"))"),
        ("import pytz\nraise pytz.UnknownTimeZoneError(n)", "import zoneinfo\nraise zoneinfo.ZoneInfoNotFoundError(n)"),
        ("import pytz\ns = pytz.all_timezones_set", "import zoneinfo\ns = zoneinfo.available_timezones()"),
        ("import pytz\ntz = pytz.timezone(n)\nd = tz.normalize(d)", "import pytz\ntz = pytz.timezone(n)\nd = tz.normalize(d)"),
        ("import pytz\nz = pytz.timezone(n).zone", "import pytz\nz = pytz.timezone(n).zone"),
    ],
    "optparse-to-argparse": [
        ("import optparse\np = optparse.OptionParser('usage')", "import optparse\np = optparse.OptionParser('usage')"),
        ("import optparse\np = optparse.OptionParser(version='1')", "import optparse\np = optparse.OptionParser(version='1')"),
        ("import optparse\np = optparse.OptionParser()\np.add_option('-x', nargs=2)",
         "import optparse\np = optparse.OptionParser()\np.add_option('-x', nargs=2)"),
        ("import optparse\np = optparse.OptionParser(add_help_option=False)\nopts = p.parse_args()[0]",
         "import argparse\np = argparse.ArgumentParser(add_help=False)\nopts = p.parse_known_args()[0]"),
    ],
    "asyncio-get-event-loop": [
        ("import asyncio\nasyncio.get_event_loop().run_until_complete(asyncio.gather(a(), b()))",
         "import asyncio\nasyncio.get_event_loop().run_until_complete(asyncio.gather(a(), b()))"),
        ("import asyncio\nloop = asyncio.get_event_loop()\nloop.run_until_complete(main())\nloop.run_forever()",
         "import asyncio\nloop = asyncio.get_event_loop()\nloop.run_until_complete(main())\nloop.run_forever()"),
        ("import asyncio\n\nasync def f():\n    def cb():\n        return asyncio.get_event_loop()\n    return cb",
         "import asyncio\n\nasync def f():\n    def cb():\n        return asyncio.get_event_loop()\n    return cb"),
        ("import asyncio\n\nasync def f():\n    async with lock(asyncio.get_event_loop()):\n        pass",
         "import asyncio\n\nasync def f():\n    async with lock(asyncio.get_running_loop()):\n        pass"),
    ],
}


@pytest.mark.parametrize("spec_id", sorted(CASES))
def test_rule_cases_through_the_offline_planner(spec_id: str) -> None:
    spec: MigrationSpec = load_spec(pack.spec_dir() / f"{spec_id}.json")
    cases = [Case(f"{spec_id}-{i}", b, a) for i, (b, a) in enumerate(CASES[spec_id])]
    report = run_cases(spec, cases, "planner")
    assert report["n_failed"] == 0, [r for r in report["results"] if not r["passed"]]
