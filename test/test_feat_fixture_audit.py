"""Tests for the ``fixture-audit`` feature (ariadne/features/fixture_audit.py)."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _test_inventory_common as tc
from ariadne.features import fixture_audit as fa

ROOT_CONFTEST = '''
import pytest

@pytest.fixture(scope="session")
def db():
    conn = {"open": True}
    yield conn
    conn["open"] = False

@pytest.fixture
def client(db):
    return {"db": db}

@pytest.fixture(scope="session")
def settings(client):
    return {}

@pytest.fixture(params=[1, 2, 3], ids=["one", "two", "three"])
def number(request):
    return request.param

@pytest.fixture(params=make_params())
def dynamic(request):
    return request.param

@pytest.fixture(autouse=True)
def _reset():
    pass

@pytest.fixture
def unused_one():
    return 1

@pytest.fixture
def cleanup(request):
    request.addfinalizer(lambda: None)
    return 1

@pytest.fixture
def tmp_path():
    return "mine"

@pytest.fixture
def dup():
    return 1

@pytest.fixture
def dup():
    return 2

@pytest.fixture(name="alias")
def _make_alias():
    return "a"

@pytest.fixture
def dyn_target():
    return 1
'''

SUB_CONFTEST = '''
import pytest

@pytest.fixture(scope="session")
def db(db):
    db["sub"] = True
    return db

@pytest.fixture
def client():
    return "sub-client"
'''

TEST_SUB = '''
from unittest import mock
import pytest

pytestmark = pytest.mark.usefixtures("cleanup")

def test_one(db, client):
    assert db

@mock.patch("os.getcwd")
def test_patched(mock_cwd, number):
    assert number

@pytest.mark.parametrize("dup", [1, 2])
def test_param_not_fixture(dup, alias):
    assert dup

class TestK:
    @pytest.fixture
    def local(self):
        return 1

    def test_k(self, local, missing_thing, mocker):
        assert local
'''

TEST_TOP = '''
import pytest

@pytest.mark.usefixtures("settings")
def test_top(client, tmp_path, request):
    request.getfixturevalue("dyn_target")

def test_dup(dup):
    assert dup
'''


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "tests" / "sub").mkdir(parents=True)
    (repo / "tests" / "conftest.py").write_text(ROOT_CONFTEST)
    (repo / "tests" / "sub" / "conftest.py").write_text(SUB_CONFTEST)
    (repo / "tests" / "sub" / "test_a.py").write_text(TEST_SUB)
    (repo / "tests" / "test_b.py").write_text(TEST_TOP)
    return repo


@pytest.fixture
def rep(tmp_path: Path) -> dict:
    return fa.audit(tc.discover(_repo(tmp_path)), dict(fa.DEFAULTS))


def _fx(rep: dict, name: str, file_part: str = "") -> dict:
    return next(f for f in rep["fixtures"] if f["name"] == name and file_part in f["file"])


def test_feature_registered():
    assert fa.FEATURE["commands"] == ["fixture-audit"]


def test_fixture_attributes(rep):
    db = _fx(rep, "db", "tests/conftest.py")
    assert (db["scope"], db["kind"], db["teardown"], db["autouse"]) == ("session", "yield", True, False)
    assert _fx(rep, "client", "tests/conftest.py")["kind"] == "return"
    assert _fx(rep, "_reset")["autouse"] is True and _fx(rep, "_reset")["kind"] == "none"
    assert _fx(rep, "cleanup")["teardown"] is True and _fx(rep, "cleanup")["kind"] == "return"
    num = _fx(rep, "number")
    assert num["params"] == 3 and num["ids"] == ["one", "two", "three"] and num["requests"] == ["request"]
    assert _fx(rep, "dynamic")["params"] == -1
    assert _fx(rep, "alias")["function"] == "_make_alias"
    assert _fx(rep, "local")["class"] == "TestK"


def test_totals(rep):
    t = rep["totals"]
    assert t["fixtures"] == 16 and t["tests"] == 6 and t["conftests"] == 2
    assert t["autouse"] == 1 and t["yield"] == 1 and t["parametrized"] == 2
    assert t["by_scope"]["session"] == 3


def test_usage_resolves_nearest_conftest(rep):
    # test_one in tests/sub gets the sub conftest's client; test_top gets the root one
    assert _fx(rep, "client", "sub/conftest.py")["uses"] == 1
    root_client = _fx(rep, "client", "tests/conftest.py")
    assert root_client["uses"] == 2  # test_top + settings fixture
    assert _fx(rep, "db", "sub/conftest.py")["uses"] == 1


def test_extend_idiom_resolves_outer(rep):
    root_db = _fx(rep, "db", "tests/conftest.py")
    # requested by root client and by the sub db (which extends it)
    assert any("fixture db" in u for u in root_db["used_by"])


def test_usefixtures_getfixturevalue_alias_and_mock_patch(rep):
    assert _fx(rep, "settings")["uses"] == 1
    assert _fx(rep, "dyn_target")["uses"] == 1
    assert _fx(rep, "cleanup")["uses"] == 1  # module pytestmark usefixtures
    assert _fx(rep, "alias")["uses"] == 1
    assert _fx(rep, "number")["uses"] == 1  # mock_cwd skipped as a patch argument


def test_parametrize_args_are_not_fixture_requests(rep):
    dups = [f for f in rep["fixtures"] if f["name"] == "dup"]
    assert sum(f["uses"] for f in dups) == 1  # only test_dup


def test_unused(rep):
    names = {u["name"] for u in rep["unused"]}
    assert "unused_one" in names and "dynamic" in names
    assert "_reset" not in names  # autouse never counts as unused
    assert "dup" in names  # the overridden first definition


def test_shadowed(rep):
    by_name = {s["name"]: s for s in rep["shadowed"]}
    assert by_name["client"]["outer"].startswith("tests/conftest.py")
    assert by_name["client"]["inner"].startswith("tests/sub/conftest.py")
    assert by_name["client"]["extends"] is False
    assert by_name["db"]["extends"] is True


def test_collisions(rep):
    kinds = {(c["name"], c["kind"]) for c in rep["collisions"]}
    assert ("dup", "duplicate_in_scope") in kinds
    assert ("tmp_path", "shadows_builtin") in kinds
    dup = next(c for c in rep["collisions"] if c["name"] == "dup")
    assert dup["winner"] == dup["at"][-1]


def test_duplicate_later_definition_wins(rep):
    dups = sorted((f for f in rep["fixtures"] if f["name"] == "dup"), key=lambda f: f["line"])
    assert dups[0]["uses"] == 0 and dups[1]["uses"] == 1


def test_scope_errors(rep):
    errs = rep["scope_errors"]
    assert any(e["fixture"] == "settings" and e["requests"] == "client" and e["requested_scope"] == "function"
               for e in errs)


def test_unresolved_and_builtins(rep):
    assert [u["name"] for u in rep["unresolved"]] == ["missing_thing"]
    assert "mocker" in rep["builtin_or_plugin_used"]
    # tmp_path is defined locally, so it resolves to the local fixture, not the builtin
    assert _fx(rep, "tmp_path")["uses"] == 1


def test_class_fixture_visible_only_in_class(tmp_path):
    repo = tmp_path / "r"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_c.py").write_text(textwrap.dedent('''
        import pytest
        class TestA:
            @pytest.fixture
            def thing(self):
                return 1
            def test_a(self, thing):
                pass
        def test_outside(thing):
            pass
    '''))
    rep = fa.audit(tc.discover(repo), dict(fa.DEFAULTS))
    assert rep["fixtures"][0]["uses"] == 1
    assert [u["name"] for u in rep["unresolved"]] == ["thing"]


def test_cli_json(tmp_path, capsys):
    repo = _repo(tmp_path)
    assert main(["fixture-audit", "--repo", str(repo)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["totals"]["fixtures"] == 16 and data["check"]["passed"] is True


def test_cli_fail_on(tmp_path, capsys):
    repo = _repo(tmp_path)
    assert main(["fixture-audit", "--repo", str(repo), "--fail-on", "unused,scope"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["check"]["failing"] == ["unused", "scope"]


def test_cli_fail_on_clean_repo_passes(tmp_path):
    repo = tmp_path / "clean"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "conftest.py").write_text("import pytest\n@pytest.fixture\ndef a():\n    return 1\n")
    (repo / "tests" / "test_x.py").write_text("def test_x(a):\n    assert a\n")
    assert main(["fixture-audit", "--repo", str(repo), "--fail-on",
                 "unused,shadowed,collisions,scope,unresolved"]) == 0


def test_cli_bad_fail_on(tmp_path, capsys):
    assert main(["fixture-audit", "--repo", str(_repo(tmp_path)), "--fail-on", "bogus"]) == 2
    assert "unknown category" in capsys.readouterr().err


def test_cli_md_out(tmp_path, capsys):
    repo = _repo(tmp_path)
    out = tmp_path / "out" / "fx.md"
    assert main(["fixture-audit", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["out"] == str(out.resolve())
    md = out.read_text()
    for heading in ("# Fixture audit", "## Fixtures", "## Unused", "## Shadowed", "## Collisions",
                    "## Scope mismatches", "## Unresolved"):
        assert heading in md


def test_cli_tests_subset(tmp_path, capsys):
    repo = _repo(tmp_path)
    assert main(["fixture-audit", "--repo", str(repo), "--tests", "tests/sub"]) == 0
    data = json.loads(capsys.readouterr().out)
    # the root conftest still applies to tests/sub
    assert data["totals"]["conftests"] == 2 and data["totals"]["tests"] == 4


def test_cli_bad_repo(tmp_path):
    assert main(["fixture-audit", "--repo", str(tmp_path / "nope")]) == 2


def test_parse_error_reported(tmp_path, capsys):
    repo = _repo(tmp_path)
    (repo / "tests" / "test_broken.py").write_text("def test_(:\n")
    assert main(["fixture-audit", "--repo", str(repo)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert "tests/test_broken.py" in data["parse_errors"]


def test_arg_names_and_patch_args():
    import ast

    fn = ast.parse("@mock.patch('a')\n@mock.patch.object(X, 'b')\n@mock.patch('c', new=1)\n"
                   "def t(self, m1, m2, fx, d=1, *, kw, kw2=2):\n    pass\n").body[0]
    assert fa.arg_names(fn) == ["m1", "m2", "fx", "kw"]
    assert fa.patch_args(fn) == 2


def test_md_escapes_scope_from_source(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "conftest.py").write_text(
        "import pytest\n\n@pytest.fixture(scope='x | y')\ndef wide():\n    return 1\n")
    (repo / "tests" / "test_w.py").write_text("def test_w(wide):\n    pass\n")
    md = fa.render_md(fa.audit(tc.discover(repo), dict(fa.DEFAULTS)))
    row = next(line for line in md.splitlines() if line.startswith("| `wide`"))
    assert "x \\| y" in row and row.count(" | ") == 6
