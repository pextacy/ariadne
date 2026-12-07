"""Tests for the misc stdlib spec pack (removed functions, legacy method names): the specs load
and lint, every rule is exercised by before/after cases through the offline planner, and planned
code runs on the current Python with deprecation warnings turned into errors."""
from __future__ import annotations

import array
import json
import re
import warnings
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_pack_misc as pack
from ariadne.features.spec_test import Case, compile_indexed, run_cases
from ariadne.pipeline import load_spec

from _support import dedent as _d, exec_module_isolated as _exec, make_package_repo as _make_repo


FUNCTION_CASES: dict[str, tuple[str, str]] = {
    "cgi-escape-replaces-import": ('''
        import cgi
        s = cgi.escape(text)
        ''', '''
        import html
        s = html.escape(text, quote=False)
        '''),
    "cgi-still-used-keeps-import": ('''
        import cgi
        form = cgi.FieldStorage()
        s = cgi.escape(text)
        ''', '''
        import cgi
        import html
        form = cgi.FieldStorage()
        s = html.escape(text, quote=False)
        '''),
    "cgi-escape-with-quote-left": ('''
        import cgi
        s = cgi.escape(text, True)
        ''', '''
        import cgi
        s = cgi.escape(text, True)
        '''),
    "getargspec": ('''
        import inspect
        names = inspect.getargspec(fn).args
        first = inspect.getargspec(fn)[0]
        kw = inspect.getargspec(fn).keywords
        args, varargs, keywords, defaults = inspect.getargspec(fn)
        ''', '''
        import inspect
        names = inspect.getfullargspec(fn).args
        first = inspect.getfullargspec(fn)[0]
        kw = inspect.getfullargspec(fn).varkw
        args, varargs, keywords, defaults = inspect.getargspec(fn)
        '''),
    "base64-logging-threading-locale": ('''
        import base64
        import locale
        import logging
        import threading
        a = base64.encodestring(b"x")
        b = base64.decodestring(a)
        logging.warn("careful")
        t = threading.currentThread()
        n = threading.activeCount()
        s = locale.format("%d", 1000, grouping=True)
        ''', '''
        import base64
        import locale
        import logging
        import threading
        a = base64.encodebytes(b"x")
        b = base64.decodebytes(a)
        logging.warning("careful")
        t = threading.current_thread()
        n = threading.active_count()
        s = locale.format_string("%d", 1000, grouping=True)
        '''),
    "pipes-quote": ('''
        import pipes
        cmd = "ls " + pipes.quote(path)
        ''', '''
        import shlex
        cmd = "ls " + shlex.quote(path)
        '''),
    "pipes-from-import": ('''
        from pipes import quote
        cmd = quote(path)
        ''', '''
        from shlex import quote
        cmd = quote(path)
        '''),
    "safe-config-parser": ('''
        import configparser
        p = configparser.SafeConfigParser()
        ''', '''
        import configparser
        p = configparser.ConfigParser()
        '''),
    "safe-config-parser-from-import": ('''
        from configparser import SafeConfigParser
        p = SafeConfigParser()
        ''', '''
        from configparser import ConfigParser as SafeConfigParser
        p = SafeConfigParser()
        '''),
    "safe-config-parser-from-import-as": ('''
        from configparser import SafeConfigParser as Parser
        p = Parser()
        ''', '''
        from configparser import ConfigParser as Parser
        p = Parser()
        '''),
    "celementtree-import": ('''
        import xml.etree.cElementTree as ET
        root = ET.fromstring(data)
        ''', '''
        import xml.etree.ElementTree as ET
        root = ET.fromstring(data)
        '''),
    "celementtree-from-package": ('''
        from xml.etree import cElementTree as ET
        root = ET.fromstring(data)
        ''', '''
        from xml.etree import ElementTree as ET
        root = ET.fromstring(data)
        '''),
    "celementtree-from-module": ('''
        from xml.etree.cElementTree import fromstring
        root = fromstring(data)
        ''', '''
        from xml.etree.ElementTree import fromstring
        root = fromstring(data)
        '''),
    "left-for-review": ('''
        import platform
        import ssl
        import time
        d = platform.linux_distribution()
        s = ssl.wrap_socket(sock)
        t = time.clock()
        ''', '''
        import platform
        import ssl
        import time
        d = platform.linux_distribution()
        s = ssl.wrap_socket(sock)
        t = time.clock()
        '''),
}

METHOD_CASES: dict[str, tuple[str, str]] = {
    "logger-warn": ('''
        import logging
        import warnings
        log = logging.getLogger(__name__)
        log.warn("a")
        self.logger.warn("b")
        LOGGER.warn("c")
        app_log.warn("d")
        warnings.warn("e")
        self.dialog.warn("f")
        ''', '''
        import logging
        import warnings
        log = logging.getLogger(__name__)
        log.warning("a")
        self.logger.warning("b")
        LOGGER.warning("c")
        app_log.warning("d")
        warnings.warn("e")
        self.dialog.warn("f")
        '''),
    "thread-methods": ('''
        import threading
        t = threading.Thread(target=work)
        t.setDaemon(True)
        worker_thread.setName("w1")
        if t.isAlive() and t.isDaemon():
            name = threading.current_thread().getName() + worker_thread.getName()
        other = job.getName()
        ''', '''
        import threading
        t = threading.Thread(target=work)
        t.daemon = True
        worker_thread.name = "w1"
        if t.is_alive() and t.daemon:
            name = threading.current_thread().name + worker_thread.name
        other = job.getName()
        '''),
    "element-tree-methods": ('''
        import xml.etree.ElementTree as ET
        root = ET.fromstring(data)
        kids = root.getchildren()
        items = root.getiterator("item")
        every = tree.getiterator()
        raw = ET.tostring(root)
        ''', '''
        import xml.etree.ElementTree as ET
        root = ET.fromstring(data)
        kids = list(root)
        items = list(root.iter("item"))
        every = list(tree.iter())
        raw = ET.tostring(root)
        '''),
    "array-and-configparser": ('''
        import array
        import configparser
        payload = array.array("i", [1, 2]).tostring()
        cfg = configparser.ConfigParser()
        cfg.readfp(fh)
        ''', '''
        import array
        import configparser
        payload = array.array("i", [1, 2]).tobytes()
        cfg = configparser.ConfigParser()
        cfg.read_file(fh)
        '''),
    "html-parser-unescape": ('''
        from html.parser import HTMLParser
        text = HTMLParser().unescape(raw)
        ''', '''
        from html.parser import HTMLParser
        import html
        text = html.unescape(raw)
        '''),
    "keep-file-defining-old-name": ('''
        import logging

        class Shim:
            def warn(self, msg):
                logging.getLogger().warning(msg)

        logger.warn("x")
        ''', '''
        import logging

        class Shim:
            def warn(self, msg):
                logging.getLogger().warning(msg)

        logger.warn("x")
        '''),
}

CASES = {"stdlib-removed-functions": FUNCTION_CASES, "stdlib-method-aliases": METHOD_CASES}
ALL = [(spec_id, name) for spec_id, cases in CASES.items() for name in sorted(cases)]


def _case(spec_id: str, name: str) -> Case:
    before, after = CASES[spec_id][name]
    return Case(name, _d(before), _d(after))


def _spec(spec_id: str) -> Any:
    return load_spec(pack.spec_dir() / f"{spec_id}.json")


REPO_FILES = {
    "tools/legacy.py": '''
        """Helpers written for Python 3.6."""
        import base64
        import cgi
        import inspect
        import logging
        import pipes
        import threading

        log = logging.getLogger("legacy")


        def b64(data):
            return base64.encodestring(data)


        def unb64(text):
            return base64.decodestring(text)


        def esc(text):
            return cgi.escape(text)


        def arg_names(fn):
            return inspect.getargspec(fn).args


        def shell(path):
            return "cat " + pipes.quote(path)


        def notify(msg):
            logging.warn(msg)
            log.warn(msg)


        def run_in_thread(fn):
            t = threading.Thread(target=fn)
            t.setDaemon(True)
            t.start()
            t.join()
            return t.isAlive(), t.isDaemon()
        ''',
    "tools/xmlish.py": '''
        import array
        import configparser
        import io
        import xml.etree.cElementTree as ET


        def children(text):
            root = ET.fromstring(text)
            return [c.tag for c in root.getchildren()], len(root.getiterator("b"))


        def raw(values):
            return array.array("b", values).tostring()


        def read_ini(text):
            parser = configparser.SafeConfigParser()
            parser.readfp(io.StringIO(text))
            return parser.get("s", "k")
        ''',
}


def _plan(tmp_path: Path, spec_id: str, repo: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    run_dir = tmp_path / f"run-{spec_id}"
    rc = cli.main(["plan", "--repo", str(repo), "--spec", str(pack.spec_dir() / f"{spec_id}.json"), "--offline",
                   "--run-dir", str(run_dir), "--set", f"report.out_dir={tmp_path / 'out'}"])
    assert rc == 0
    capsys.readouterr()
    return run_dir


def _apply_plan(run_dir: Path, repo: Path) -> dict[str, str]:
    """Write the plan's edits into ``repo`` (like ``migrate`` would) and return the new texts."""
    by_path: dict[str, list[dict[str, Any]]] = {}
    for batch in json.loads((run_dir / "plan.json").read_text())["batches"]:
        for edit in batch["edits"]:
            by_path.setdefault(edit["path"], []).append(edit)
    out: dict[str, str] = {}
    for rel, edits in by_path.items():
        lines = (repo / rel).read_text().split("\n")
        for e in sorted(edits, key=lambda e: e["start_line"], reverse=True):
            assert "\n".join(lines[e["start_line"] - 1 : e["end_line"]]) == e["old_text"]
            lines[e["start_line"] - 1 : e["end_line"]] = e["new_text"].split("\n")
        out[rel] = "\n".join(lines)
        (repo / rel).write_text(out[rel])
    return out


def test_feature_contract_and_specs_load() -> None:
    assert pack.FEATURE["name"] == "spec-pack-misc" and pack.FEATURE["commands"] == []
    pack.register(object())
    specs = pack.load_pack()
    assert [s.id + ".json" for s in specs] == pack.SPECS == ["stdlib-removed-functions.json",
                                                             "stdlib-method-aliases.json"]
    assert all(p.is_file() for p in pack.spec_paths())


@pytest.mark.parametrize("spec_id", sorted(CASES))
def test_spec_shape_and_rules_compile(spec_id: str) -> None:
    spec = _spec(spec_id)
    assert len(spec.source_api) == len(spec.target_api) == len(set(spec.source_api))
    assert all(s != t for s, t in zip(spec.source_api, spec.target_api, strict=True))
    assert len(spec.queries) >= 5 and "SEMANTIC DIFFERENCES" in spec.description
    for rule in spec.rules:
        assert rule["scope"] in ("line", "import", "file", "keep") and rule["note"]
        re.compile(rule.get("match") or rule["file_match"], re.MULTILINE)
    assert len(compile_indexed(spec)) == len(spec.rules)


def test_no_overlap_with_the_existing_packs() -> None:
    from ariadne.features import spec_pack_modern, spec_pack_py2, spec_pack_stdlib, spec_pack_testing

    mine = {s for spec in pack.load_pack() for s in spec.source_api}
    others: set[str] = set()
    for other in (spec_pack_modern, spec_pack_stdlib, spec_pack_py2):
        others |= {s for spec in other.load_pack() for s in spec.source_api}
    others |= {s for spec in spec_pack_testing.load_specs().values() for s in spec.source_api}
    assert not mine & others


def test_targets_exist_on_this_python() -> None:
    import base64
    import configparser
    import html
    import inspect
    import locale
    import logging
    import shlex
    import threading

    for obj, name in ((html, "escape"), (inspect, "getfullargspec"), (base64, "encodebytes"),
                      (base64, "decodebytes"), (logging, "warning"), (threading, "current_thread"),
                      (threading, "active_count"), (locale, "format_string"), (shlex, "quote"),
                      (configparser, "ConfigParser"), (html, "unescape"), (array.array, "tobytes"),
                      (configparser.RawConfigParser, "read_file"), (threading.Thread, "is_alive")):
        assert hasattr(obj, name), name
    for obj, name in ((base64, "encodestring"), (inspect, "getargspec"), (array.array, "tostring"),
                      (threading.Thread, "isAlive"), (configparser, "SafeConfigParser")):
        assert not hasattr(obj, name), name  # really removed, so the rewrite is required


@pytest.mark.parametrize("spec_id", sorted(CASES))
def test_spec_lint_strict_is_clean(spec_id: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-lint", str(pack.spec_dir() / f"{spec_id}.json"), "--strict"]) == 0, \
        capsys.readouterr().out


def test_specs_validate_and_features_list_the_pack(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["specs", "validate"])
    report = json.loads(capsys.readouterr().out)
    mine = {r["id"]: r for r in report["results"] if r["id"] in CASES}
    assert set(mine) == set(CASES) and all(r["ok"] and not r["warnings"] for r in mine.values())
    assert cli.main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert {f["module"]: f for f in cat["features"]}["spec_pack_misc"]["commands"] == []


@pytest.mark.parametrize(("spec_id", "name"), ALL)
def test_rule_case_through_the_offline_planner(spec_id: str, name: str) -> None:
    report = run_cases(_spec(spec_id), [_case(spec_id, name)], "planner")
    assert report["n_failed"] == 0, report["results"][0]["diff"]


@pytest.mark.parametrize("spec_id", sorted(CASES))
def test_every_rule_is_covered(spec_id: str) -> None:
    report = run_cases(_spec(spec_id), [_case(spec_id, n) for n in sorted(CASES[spec_id])], "rules")
    assert report["coverage"]["unmatched"] == [], report["coverage"]["unmatched"]


def test_file_defining_an_old_method_name_is_kept() -> None:
    report = run_cases(_spec("stdlib-method-aliases"), [_case("stdlib-method-aliases", "keep-file-defining-old-name")])
    assert report["results"][0]["kept"]


def test_both_specs_planned_in_turn_produce_runnable_code(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _make_repo(tmp_path / "repo", REPO_FILES)
    run_funcs = _plan(tmp_path, "stdlib-removed-functions", repo, capsys)
    funcs_sites = {(s["path"], s["line"]) for s in json.loads((run_funcs / "sites.json").read_text())}
    assert {line for path, line in funcs_sites if path == "tools/legacy.py"} >= {13, 17, 21, 25, 29, 33}
    assert ("tools/xmlish.py", 4) in funcs_sites and ("tools/xmlish.py", 17) in funcs_sites
    first = _apply_plan(run_funcs, repo)
    assert "import html" in first["tools/legacy.py"] and "import cgi\n" not in first["tools/legacy.py"]
    assert "import xml.etree.ElementTree as ET" in first["tools/xmlish.py"]
    run_methods = _plan(tmp_path, "stdlib-method-aliases", repo, capsys)
    second = _apply_plan(run_methods, repo)
    legacy, xmlish = second["tools/legacy.py"], second["tools/xmlish.py"]
    assert "log.warning(msg)" in legacy and "t.daemon = True" in legacy and "t.is_alive(), t.daemon" in legacy
    assert "list(root)" in xmlish and ".tobytes()" in xmlish and "parser.read_file(" in xmlish
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ns = _exec(legacy, monkeypatch, "fixture_misc_legacy")
        assert ns["unb64"](ns["b64"](b"hi")) == b"hi"
        assert ns["esc"]('<a href="x">') == '&lt;a href="x"&gt;'  # quote=False, like cgi.escape
        assert ns["arg_names"](lambda a, b=1: None) == ["a", "b"]
        assert ns["shell"]("a b") == "cat 'a b'"
        ns["notify"]("hello")
        assert ns["run_in_thread"](lambda: None) == (False, True)
        xml_ns = _exec(xmlish, monkeypatch, "fixture_misc_xml")
        assert xml_ns["children"]("<a><b/><c><b/></c></a>") == (["b", "c"], 2)
        assert xml_ns["raw"]([1, 2]) == b"\x01\x02"
        assert xml_ns["read_ini"]("[s]\nk = v\n") == "v"
