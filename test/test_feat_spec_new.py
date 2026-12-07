"""Tests for ``ariadne spec-new`` (ariadne/features/spec_new.py and its helpers)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _spec_new_build as b
from ariadne.features._spec_new_introspect import ModuleInfo, Symbol, check_module_name, introspect

OLDLIB = {
    "__init__.py": (
        "from oldlib.api import get, post, session\n"
        "from oldlib.sessions import Session\n"
        "from oldlib.exceptions import OldError, Timeout, RequestException, Gone\n"
        "from typing import Any  # foreign re-export: must not be listed\n"
        "from oldlib import exceptions\n"
        "VERSION_TUPLE = (1, 0)\n"
        "__version__ = '1.0'\n"
        "def _private():\n    pass\n"
        "print('noise at import time')\n"
    ),
    "api.py": (
        "def get(url, params=None, allow_redirects=True, **kw):\n    return url\n"
        "def post(url, data=None, **kw):\n    return url\n"
        "def session():\n    return None\n"
    ),
    "sessions.py": "class Session:\n    def __init__(self, auth=None):\n        self.auth = auth\n",
    "exceptions.py": (
        "class OldError(Exception):\n    pass\n"
        "class Timeout(OldError):\n    pass\n"
        "class RequestException(OldError):\n    pass\n"
        "class Gone(OldError):\n    pass\n"
    ),
}

NEWLIB = {
    "__init__.py": (
        "def get(url, params=None, follow_redirects=False):\n    return url\n"
        "def post(url, data=None):\n    return url\n"
        "class Session:\n    pass\n"
        "class OLDERROR(Exception):\n    pass\n"
        "class TimeoutException(OLDERROR):\n    pass\n"
        "class RequestError(OLDERROR):\n    pass\n"
        "class Client:\n    pass\n"
        "__version__ = '2.0'\n"
    ),
}


def _write_pkg(root: Path, name: str, files: dict[str, str]) -> None:
    pkg = root / name
    pkg.mkdir(parents=True)
    for fname, text in files.items():
        (pkg / fname).write_text(text)


@pytest.fixture()
def libs(tmp_path: Path) -> Path:
    root = tmp_path / "site"
    _write_pkg(root, "oldlib", OLDLIB)
    _write_pkg(root, "newlib", NEWLIB)
    return root


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    rc = main(["spec-new", *argv])
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def _sym(name: str, kind: str = "function", path: str | None = None, **kw: object) -> Symbol:
    return Symbol(name=name, path=path or f"m.{name}", kind=kind, **kw)  # type: ignore[arg-type]


def test_introspect_lists_public_symbols_with_aliases(libs: Path) -> None:
    info = introspect(["oldlib"], python=sys.executable, paths=[libs], timeout=30)
    mod = info.modules["oldlib"]
    by_name = {s.name: s for s in mod.symbols}
    assert mod.version == "1.0"
    assert {"get", "post", "session", "Session", "OldError", "Timeout", "RequestException", "Gone"} <= set(by_name)
    assert "Any" not in by_name and "_private" not in by_name and "VERSION_TUPLE" not in by_name
    assert by_name["Timeout"].kind == "exception" and by_name["Session"].kind == "class"
    assert by_name["Timeout"].path == "oldlib.Timeout"
    assert "oldlib.exceptions.Timeout" in by_name["Timeout"].aliases
    assert by_name["Timeout"].bases == ("OldError",)
    assert by_name["get"].params == ("url", "params", "allow_redirects")


def test_introspect_stdlib_and_errors(tmp_path: Path) -> None:
    info = introspect(["json"], python=sys.executable, timeout=30)
    names = {s.name for s in info.modules["json"].symbols}
    assert {"dumps", "loads", "JSONDecodeError", "JSONDecoder"} <= names
    with pytest.raises(RuntimeError, match="cannot import"):
        introspect(["no_such_module_xyz"], python=sys.executable, timeout=30)
    with pytest.raises(OSError, match="not found"):
        introspect(["json"], python=str(tmp_path / "nope" / "python"), timeout=30)
    with pytest.raises(ValueError):
        check_module_name("os; import shutil")


def test_introspect_timeout(tmp_path: Path) -> None:
    _write_pkg(tmp_path, "slowlib", {"__init__.py": "import time\ntime.sleep(5)\n"})
    with pytest.raises(RuntimeError, match="timed out"):
        introspect(["slowlib"], python=sys.executable, paths=[tmp_path], timeout=0.5)


def test_pairing_tiers_and_kinds() -> None:
    src = ModuleInfo("m", symbols=[_sym("get"), _sym("session"), _sym("Timeout", "exception"),
                                   _sym("RequestException", "exception"), _sym("Thing", "class"),
                                   _sym("Gone", "exception"), _sym("Error", "exception")])
    dst = ModuleInfo("n", symbols=[_sym("get", path="n.get"), _sym("Session", "class", path="n.Session"),
                                   _sym("TimeoutException", "exception", path="n.TimeoutException"),
                                   _sym("RequestError", "exception", path="n.RequestError"),
                                   _sym("thing", "exception", path="n.thing"),
                                   _sym("Err", "exception", path="n.Err")])
    res = b.pair_symbols(src, dst, manual=[], suffixes=["Exception", "Error", "Err"])
    how = {p.source.name: (p.target.name, p.how) for p in res.pairs}
    assert how["get"] == ("get", "exact")
    assert how["session"] == ("Session", "case")
    assert how["Timeout"] == ("TimeoutException", "suffix")
    assert how["RequestException"] == ("RequestError", "suffix")
    # a class never pairs with an exception; a bare suffix is not stripped to nothing
    assert {s.name for s in res.unmatched_source} == {"Thing", "Gone", "Error"}


def test_pairing_ambiguous_and_manual() -> None:
    src = ModuleInfo("m", symbols=[_sym("Fail", "exception")])
    dst = ModuleInfo("n", symbols=[_sym("FailError", "exception", path="n.FailError"),
                                   _sym("FailException", "exception", path="n.FailException")])
    res = b.pair_symbols(src, dst, manual=[], suffixes=["Exception", "Error"])
    assert not res.pairs and res.ambiguous[0][0].name == "Fail" and len(res.ambiguous[0][1]) == 2
    forced = b.pair_symbols(src, dst, manual=[("Fail", "n.FailError")], suffixes=["Exception", "Error"])
    assert [(p.target.path, p.how) for p in forced.pairs] == [("n.FailError", "manual")]
    with pytest.raises(ValueError, match="not a public symbol"):
        b.pair_symbols(src, dst, manual=[("Nope", "FailError")], suffixes=[])


def test_generated_rules_rewrite_code() -> None:
    src = _sym("Timeout", "exception", path="old.Timeout", aliases=("old.exceptions.Timeout",))
    pairs = [b.Pair(src, _sym("TimeoutException", "exception", path="new.TimeoutException"), "suffix"),
             b.Pair(_sym("get", path="old.get"), _sym("get", path="new.get"), "exact")]
    line = "except old.exceptions.Timeout: r = old.get(u); x = bold.get(u)"
    for rule in b.line_rules(pairs):
        line = re.sub(rule["match"], rule["replace"], line)
    assert line == "except new.TimeoutException: r = new.get(u); x = bold.get(u)"
    imp = "from old.exceptions import Timeout, Other\nimport old\n"
    for rule in b.import_rules(pairs, "old", "new"):
        imp = re.compile(rule["match"], re.MULTILINE).sub(rule["replace"], imp)
    assert imp == "from new import TimeoutException as Timeout, Other\nimport new\n"


def test_cli_writes_loadable_spec(libs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out" / "spec.json"
    rc, stdout, _ = _run(capsys, "--from", "oldlib", "--to", "newlib", "--path", str(libs),
                         "--map", "Session=Client", "--out", str(out))
    assert rc == 0
    summary = json.loads(stdout)
    assert summary["id"] == "oldlib-to-newlib" and summary["out"] == str(out)
    assert summary["matches"]["manual"] == 1 and summary["n_unmatched_source"] >= 1

    from ariadne.pipeline import load_spec
    from ariadne.plan.planner import _compile_rules

    spec = load_spec(out)
    _compile_rules(spec)
    data = json.loads(out.read_text())
    aligned = dict(zip(data["source_api"], data["target_api"]))
    assert aligned["oldlib.Session"] == "newlib.Client"
    assert aligned["oldlib.exceptions.Timeout"] == "newlib.TimeoutException"
    assert aligned["oldlib.session"] == "newlib.Session"
    assert "oldlib.Gone" in data["source_api"][len(data["target_api"]):]  # unmatched trails source_api
    notes = data["notes"]
    assert {"path": "oldlib.Gone", "kind": "exception", "aliases": ["oldlib.exceptions.Gone"]} in notes["unmatched_source"]
    get_note = next(p for p in notes["pairs"] if p["source"] == "oldlib.get")
    assert get_note["params_removed"] == ["allow_redirects"] and get_note["params_added"] == ["follow_redirects"]
    assert notes["source"]["version"] == "1.0" and "TODO" in data["description"]
    assert data["queries"][0] == "import oldlib" and data["queries"][-1].startswith("oldlib listed as a dependency")


def test_cli_stdout_and_overwrite_guard(libs: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, stdout, _ = _run(capsys, "--from", "oldlib", "--to", "newlib", "--path", str(libs), "--id", "x",
                         "--title", "T")
    spec = json.loads(stdout)
    assert rc == 0 and spec["id"] == "x" and spec["title"] == "T" and spec["rules"]

    out = tmp_path / "spec.json"
    out.write_text("keep me")
    rc, _, err = _run(capsys, "--from", "oldlib", "--to", "newlib", "--path", str(libs), "--out", str(out))
    assert rc == 2 and "--force" in err and out.read_text() == "keep me"
    rc, _, _ = _run(capsys, "--from", "oldlib", "--to", "newlib", "--path", str(libs), "--out", str(out), "--force")
    assert rc == 0 and json.loads(out.read_text())["id"] == "oldlib-to-newlib"


def test_cli_fail_on_unmatched_and_bad_input(libs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, _, _ = _run(capsys, "--from", "oldlib", "--to", "newlib", "--path", str(libs), "--fail-on-unmatched")
    assert rc == 1
    for argv, needle in ((["--from", "json", "--to", "json"], "same module"),
                         (["--from", "json", "--to", "os path"], "valid module name"),
                         (["--from", "json", "--to", "pickle", "--id", "bad id!"], "spec id"),
                         (["--from", "json", "--to", "pickle", "--map", "loads"], "OLD=NEW"),
                         (["--from", "json", "--to", "no_such_mod_zz"], "cannot import")):
        rc, _, err = _run(capsys, *argv)
        assert rc == 2 and needle in err, (argv, err)


def test_cli_stdlib_pair(capsys: pytest.CaptureFixture[str]) -> None:
    rc, stdout, _ = _run(capsys, "--from", "json", "--to", "pickle", "--depth", "0")
    spec = json.loads(stdout)
    pairs = {p["source"]: p["target"] for p in spec["notes"]["pairs"]}
    assert rc == 0 and pairs["json.dumps"] == "pickle.dumps" and pairs["json.loads"] == "pickle.loads"
    assert spec["notes"]["python"]["version"].startswith(f"{sys.version_info.major}.")
