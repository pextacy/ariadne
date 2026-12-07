"""Tests for the Python 2 leftovers spec pack: every spec loads, and an offline plan on a tiny
fixture repo finds every usage, rewrites the mechanical ones and runs after the rewrite."""
from __future__ import annotations

import ast
import json
import re
import sys
import textwrap
import types
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_pack_py2 as pack
from ariadne.pipeline import load_spec

from _support import exec_module as _exec, planned_texts as _planned_files, sites_by_line as _sites

SIX_FILES = {
    "lib/compat.py": '''
        import six
        from six.moves.urllib.parse import urlencode, quote
        from six.moves import range, xrange
        from six import string_types


        class Meta(type):
            pass


        class Base(six.with_metaclass(Meta, object)):
            pass


        class Bare(six.with_metaclass(Meta)):
            pass


        def norm(value):
            if isinstance(value, six.text_type):
                return "text"
            if isinstance(value, six.binary_type):
                return "bytes"
            if isinstance(value, string_types):
                return "str"
            return six.u("other")


        def pairs(d):
            out = sorted(k for k, _ in six.iteritems(d))
            out += sorted(six.itervalues(d))
            out += [i for i in range(2)] + [i for i in xrange(1)]
            if six.PY2:
                return None
            return out, urlencode({"a": quote("b c")}), six.b("raw")
        ''',
    "lib/moves.py": '''
        from six.moves import configparser
        from six.moves import cPickle
        from six.moves import urllib


        def parser():
            return configparser.ConfigParser()


        def dump(obj):
            return cPickle.dumps(obj)


        def join(base, path):
            return urllib.parse.urljoin(base, path)
        ''',
    "lib/manual.py": '''
        import six


        def boom(exc, tb):
            six.reraise(type(exc), exc, tb)
        ''',
    "lib/unrelated.py": '''
        import json


        def six_items(d):
            return list(d.items())
        ''',
}

SIMPLEJSON_FILES = {
    "svc/codec.py": '''
        import decimal
        import simplejson


        def encode(obj):
            return simplejson.dumps(obj, sort_keys=True)


        def decode(text):
            try:
                return simplejson.loads(text, use_decimal=True)
            except simplejson.JSONDecodeError:
                return None


        def money(text):
            return simplejson.loads(text, parse_float=simplejson.Decimal)
        ''',
    "svc/alias.py": '''
        import simplejson as json


        def roundtrip(obj):
            return json.loads(json.dumps(obj))
        ''',
    "svc/errors.py": '''
        from simplejson.errors import JSONDecodeError
        from simplejson import loads


        def safe(text):
            try:
                return loads(text)
            except JSONDecodeError:
                return {}
        ''',
    "svc/special.py": '''
        import simplejson


        def tuples(obj):
            return simplejson.dumps(obj, namedtuple_as_object=True)
        ''',
}

IMP_FILES = {
    "plug/loader.py": '''
        import imp


        def load(path):
            plugin = imp.load_source("ariadne_test_plugin", path)
            return plugin


        def has(name):
            try:
                imp.find_module(name)
            except ImportError:
                return False
            return True


        def has_in(name, where):
            try:
                imp.find_module(name, where)
            except ImportError:
                return False
            return True


        def again(mod):
            return imp.reload(mod)


        def blank():
            return imp.new_module("blank")


        def cached(path):
            return imp.cache_from_source(path)


        def magic():
            return imp.get_magic(), imp.get_tag()
        ''',
    "plug/reloader.py": '''
        from imp import reload


        def fresh(mod):
            return reload(mod)
        ''',
    "plug/legacy.py": '''
        import imp


        def locate(name):
            fh, pathname, desc = imp.find_module(name)
            return pathname
        ''',
}


def _make_repo(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text).lstrip("\n"))
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_smoke.py").write_text("def test_ok():\n    assert True\n")
    return root


def _plan(tmp_path: Path, spec_name: str, files: dict[str, str],
          capsys: pytest.CaptureFixture[str]) -> tuple[Path, Path, dict[str, Any]]:
    repo = _make_repo(tmp_path / "repo", files)
    run_dir = tmp_path / "run"
    rc = cli.main(["plan", "--repo", str(repo), "--spec", str(pack.spec_dir() / spec_name), "--offline",
                   "--run-dir", str(run_dir), "--set", f"report.out_dir={tmp_path / 'out'}",
                   "--set", f"index.cache_dir={tmp_path / 'index'}"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["planner"] == "offline-rules" and summary["dry_run"] is True
    return repo, run_dir, summary


def _stub(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """An empty stand-in for a py2-era module that is not installed (a kept ``import six``)."""
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))


def test_feature_contract_and_spec_files_load() -> None:
    assert pack.FEATURE["name"] == "spec-pack-py2" and pack.FEATURE["commands"] == []
    assert pack.register(object()) is None
    specs = pack.load_pack()
    assert [s.id for s in specs] == ["six-removal", "simplejson-to-json", "imp-to-importlib"]
    assert [p.name for p in pack.spec_paths()] == pack.SPECS
    assert all(p.is_file() for p in pack.spec_paths())


@pytest.mark.parametrize("name", pack.SPECS)
def test_spec_shape_and_rules_compile(name: str) -> None:
    spec = load_spec(pack.spec_dir() / name)
    assert spec.id == Path(name).stem
    assert len(spec.source_api) == len(spec.target_api) == len(set(spec.source_api))
    assert spec.queries and len(spec.description) > 200
    for rule in spec.rules:
        assert rule["scope"] in ("line", "import") and rule["note"]
        rx = re.compile(rule["match"], re.MULTILINE)
        rx.sub(rule["replace"], "")  # the template references only groups the regex defines
        assert all(int(g) <= rx.groups for g in re.findall(r"\\(\d)", rule["replace"]))


@pytest.mark.parametrize("name", pack.SPECS)
def test_spec_lint_reports_no_errors_or_warnings(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["spec-lint", str(pack.spec_dir() / name), "--no-info"])
    out = capsys.readouterr().out
    assert rc == 0, out


def test_features_command_lists_the_pack(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    mine = [f for f in cat["features"] if f["module"] == "spec_pack_py2"]
    assert mine and mine[0]["name"] == "spec-pack-py2" and mine[0]["commands"] == []
    assert "spec_pack_py2" not in cat["errors"]


def test_six_plan_finds_every_usage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, run_dir, summary = _plan(tmp_path, "six-removal.json", SIX_FILES, capsys)
    sites = _sites(run_dir)
    assert summary["eval"]["sites"]["recall"] == 1.0
    assert not any(path == "lib/unrelated.py" for path, _ in sites)
    for key in [("lib/compat.py", 1), ("lib/compat.py", 11), ("lib/compat.py", 15), ("lib/compat.py", 20),
                ("lib/compat.py", 24), ("lib/compat.py", 30), ("lib/compat.py", 33),
                ("lib/moves.py", 15), ("lib/manual.py", 5)]:
        assert key in sites, key
    assert sites[("lib/manual.py", 5)]["status"] == "skipped"
    assert "no spec rule matches" in sites[("lib/manual.py", 5)]["skip_reason"]


def test_six_plan_rewrites_to_builtins_and_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    repo, run_dir, _ = _plan(tmp_path, "six-removal.json", SIX_FILES, capsys)
    planned = _planned_files(run_dir, repo)
    compat = planned["lib/compat.py"]
    for expected in ("from urllib.parse import urlencode, quote", "from builtins import range, range as xrange",
                     "from builtins import str as string_types", "class Base(object, metaclass=Meta):",
                     "class Bare(metaclass=Meta):", "isinstance(value, str)", "isinstance(value, bytes)",
                     "d.items()", "d.values()", "if False:", 'return "other"', 'b"raw"'):
        assert expected in compat, expected
    assert "six." not in compat
    _stub(monkeypatch, "six")  # the bare `import six` line stays for review
    ns = _exec(compat, monkeypatch, "planned_compat")
    assert type(ns["Base"]) is ns["Meta"] and type(ns["Bare"]) is ns["Meta"]
    assert [ns["norm"](v) for v in ("a", b"b", 3)] == ["text", "bytes", "other"]
    out, query, raw = ns["pairs"]({"x": 1, "y": 2})
    assert out == ["x", "y", 1, 2, 0, 1, 0] and query == "a=b%2520c" and raw == b"raw"

    moves = planned["lib/moves.py"]
    assert "import configparser" in moves and "import pickle as cPickle" in moves
    assert "import urllib.error, urllib.parse, urllib.request" in moves and "six" not in moves
    ns = _exec(moves, monkeypatch, "planned_moves")
    assert ns["join"]("http://h/a/", "b") == "http://h/a/b" and ns["dump"]([1])[:1] == b"\x80"


def test_simplejson_plan_rewrites_and_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    repo, run_dir, summary = _plan(tmp_path, "simplejson-to-json.json", SIMPLEJSON_FILES, capsys)
    assert summary["eval"]["sites"]["recall"] == 1.0
    sites = _sites(run_dir)
    planned = _planned_files(run_dir, repo)

    codec = planned["svc/codec.py"]
    assert "simplejson" not in codec
    assert "json.loads(text, parse_float=decimal.Decimal)" in codec and "except json.JSONDecodeError:" in codec
    ns = _exec(codec, monkeypatch, "planned_codec")
    assert ns["encode"]({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'
    assert str(ns["decode"]("1.10")) == "1.10" and ns["decode"]("{") is None
    assert isinstance(ns["money"]("2.5"), __import__("decimal").Decimal)

    assert planned["svc/alias.py"].startswith("import json\n")
    assert _exec(planned["svc/alias.py"], monkeypatch, "planned_alias")["roundtrip"]([1]) == [1]
    errors = planned["svc/errors.py"]
    assert "from json import JSONDecodeError" in errors and "from json import loads" in errors
    assert _exec(errors, monkeypatch, "planned_errors")["safe"]("nope") == {}

    special = sites[("svc/special.py", 5)]
    assert special["status"] == "skipped" and "svc/special.py" not in planned


def test_imp_plan_rewrites_to_importlib_and_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    repo, run_dir, summary = _plan(tmp_path, "imp-to-importlib.json", IMP_FILES, capsys)
    assert summary["eval"]["sites"]["recall"] == 1.0
    planned = _planned_files(run_dir, repo)
    loader = planned["plug/loader.py"]
    assert "imp." not in loader and "import imp\n" not in loader
    ast.parse(loader)
    for expected in ("import importlib.util", "importlib.util.spec_from_file_location(", "sys.modules[",
                     "importlib.util.find_spec(name) is None", "importlib.machinery.PathFinder.find_spec(name, where)",
                     "importlib.reload(mod)", 'types.ModuleType("blank")', "importlib.util.MAGIC_NUMBER",
                     "sys.implementation.cache_tag"):
        assert expected in loader, expected

    plugin = tmp_path / "plugin_src.py"
    plugin.write_text("VALUE = 42\n")
    monkeypatch.delitem(sys.modules, "ariadne_test_plugin", raising=False)
    ns = _exec(loader, monkeypatch, "planned_loader")
    mod = ns["load"](str(plugin))
    assert mod.VALUE == 42 and sys.modules["ariadne_test_plugin"] is mod
    monkeypatch.delitem(sys.modules, "ariadne_test_plugin")
    assert ns["has"]("json") is True and ns["has"]("no_such_module_xyz") is False
    assert ns["has_in"]("plugin_src", [str(tmp_path)]) is True
    assert ns["has_in"]("plugin_src", [str(tmp_path / "nowhere")]) is False
    assert ns["blank"]().__name__ == "blank" and ns["cached"]("/x/a.py").endswith(".pyc")

    assert "from importlib import reload" in planned["plug/reloader.py"]
    legacy = _sites(run_dir)[("plug/legacy.py", 5)]
    assert legacy["status"] == "skipped" and "plug/legacy.py" not in planned


def test_pack_finds_nothing_in_a_clean_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean = {"app/main.py": "import json\nimport importlib\n\n\ndef f(d):\n    return json.dumps(list(d.items()))\n"}
    for i, name in enumerate(pack.SPECS):
        _, run_dir, summary = _plan(tmp_path / str(i), name, clean, capsys)
        assert summary["n_sites"] == 0 and summary["n_batches"] == 0
        assert json.loads((run_dir / "sites.json").read_text()) == []
