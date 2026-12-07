"""Tests for the ``test-inventory`` feature (ariadne/features/test_inventory.py)."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _test_inventory_common as tc
from ariadne.features import test_inventory as ti

CONFTEST = """
import pytest

@pytest.fixture
def db():
    return {}

@pytest.fixture(name="client_alias")
def make_client(db):
    return db

@pytest.fixture(autouse=True)
def _reset():
    yield

@pytest.fixture
def never_used():
    return 1
"""

TEST_A = """
import unittest
from unittest import mock
import pytest

pytestmark = pytest.mark.slow

@pytest.fixture
def local_fx(tmp_path):
    return tmp_path

def test_plain(db, local_fx):
    assert db == {}

@pytest.mark.parametrize("x,y", [(1, 2), (3, 4), pytest.param(5, 6, id="p")])
@pytest.mark.parametrize("z", [True, False])
def test_param(x, y, z, client_alias):
    assert x < y

@pytest.mark.parametrize("v", make_values())
def test_dynamic(v):
    assert v

@pytest.mark.parametrize("db", [1, 2], indirect=True)
def test_indirect(db):
    assert db

@mock.patch("os.getcwd")
def test_patched(m_getcwd, mocker, unknown_fx):
    assert m_getcwd

async def test_async():
    assert True

class TestGroup:
    @pytest.fixture
    def cls_fx(self):
        return 2

    def test_one(self, cls_fx):
        assert cls_fx == 2

    @pytest.mark.custom_mark
    def test_two(self):
        pass

    class TestNested:
        def test_inner(self):
            pass

class TestWithInit:
    def __init__(self):
        pass

    def test_not_collected(self):
        pass

class Helper:
    def test_ignored(self):
        pass

class TestDisabled:
    __test__ = False

    def test_off(self):
        pass

class Base(unittest.TestCase):
    pass

class MyCase(Base):
    def test_ut(self):
        self.assertTrue(1)

    def helper(self):
        pass

    @unittest.skip("nope")
    def test_ut_skip(self):
        pass

def helper_not_test():
    pass
"""


def make_repo(root: Path, extra: dict[str, str] | None = None) -> Path:
    repo = root / "repo"
    (repo / "tests" / "sub").mkdir(parents=True)
    (repo / "pkg").mkdir()
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "tests" / "conftest.py").write_text(CONFTEST)
    (repo / "tests" / "test_a.py").write_text(textwrap.dedent(TEST_A))
    (repo / "tests" / "sub" / "b_test.py").write_text("def test_b(db):\n    assert db is not None\n")
    (repo / "tests" / "helpers.py").write_text("def test_like():\n    pass\n")
    (repo / "pyproject.toml").write_text('[tool.pytest.ini_options]\nmarkers = ["slow: slow tests"]\n')
    for name, text in (extra or {}).items():
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return repo


def inventory(repo: Path, tests: list[Path] | None = None) -> dict:
    return ti.build_inventory(tc.discover(repo, tests), dict(ti.DEFAULTS))


def by_name(inv: dict) -> dict[str, dict]:
    return {t["name"]: t for t in inv["tests"]}


def test_discovery_auto_detects_tests_dir_and_patterns(tmp_path: Path) -> None:
    suite = tc.discover(make_repo(tmp_path))
    assert [suite.rel(p) for p in suite.test_files] == ["tests/sub/b_test.py", "tests/test_a.py"]
    assert [suite.rel(p) for p in suite.conftests] == ["tests/conftest.py"]
    assert suite.auto_detected


def test_collects_like_pytest(tmp_path: Path) -> None:
    names = set(by_name(inventory(make_repo(tmp_path))))
    assert {"test_plain", "test_param", "TestGroup::test_one", "TestGroup.TestNested::test_inner",
            "MyCase::test_ut", "MyCase::test_ut_skip", "test_b", "test_async"} <= names
    assert not any("not_collected" in n or "ignored" in n or "test_off" in n or "helper" in n for n in names)


def test_parametrize_cases_multiply_and_dynamic(tmp_path: Path) -> None:
    tests = by_name(inventory(make_repo(tmp_path)))
    assert tests["test_param"]["cases"] == 6
    assert tests["test_dynamic"]["cases"] is None and tests["test_dynamic"]["dynamic"]
    assert tests["test_plain"]["cases"] == 1


def test_totals_and_file_rows(tmp_path: Path) -> None:
    inv = inventory(make_repo(tmp_path))
    tot = inv["totals"]
    assert tot["tests"] == len(inv["tests"]) == 12
    assert tot["cases"] == 12 + 5 + 1  # test_param counts 6, test_indirect counts 2
    assert tot["unittest_tests"] == 2 and tot["async_tests"] == 1 and tot["dynamic_parametrize"] == 1
    row = next(f for f in inv["files"] if f["path"] == "tests/test_a.py")
    assert {c["name"] for c in row["classes"]} == {"TestGroup", "TestGroup.TestNested", "MyCase"}


def test_markers_module_level_and_unregistered(tmp_path: Path) -> None:
    inv = inventory(make_repo(tmp_path))
    assert inv["markers"]["slow"] == 11  # every test in test_a.py
    assert inv["markers"]["parametrize"] == 3
    assert inv["unregistered_markers"] == ["custom_mark"]
    assert "unittest_skip" in by_name(inv)["MyCase::test_ut_skip"]["markers"]


def test_fixture_resolution_conftest_class_and_alias(tmp_path: Path) -> None:
    inv = inventory(make_repo(tmp_path))
    defined = {d["name"]: d for d in inv["fixtures"]["defined"]}
    assert defined["db"]["uses"] == 4  # test_plain, test_b, make_client, test_indirect (indirect param)
    assert defined["client_alias"]["uses"] == 1
    assert defined["cls_fx"]["uses"] == 1 and defined["local_fx"]["uses"] == 1
    assert {u["name"] for u in inv["fixtures"]["unused"]} == {"never_used"}  # _reset is autouse


def test_mock_patch_args_are_not_fixtures_and_unresolved(tmp_path: Path) -> None:
    inv = inventory(make_repo(tmp_path))
    assert by_name(inv)["test_patched"]["fixtures"] == ["mocker", "unknown_fx"]
    assert [u["name"] for u in inv["fixtures"]["unresolved"]] == ["unknown_fx"]
    assert inv["fixtures"]["builtin_or_plugin_used"]["mocker"] == 1


def test_parametrize_argnames_not_fixtures(tmp_path: Path) -> None:
    tests = by_name(inventory(make_repo(tmp_path)))
    assert tests["test_param"]["fixtures"] == ["client_alias"]
    assert tests["test_indirect"]["fixtures"] == ["db"]


def test_conftest_scope_does_not_leak_to_siblings(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, {"tests/other/conftest.py": "import pytest\n@pytest.fixture\ndef only_other():\n    pass\n",
                                "tests/sub/test_c.py": "def test_c(only_other):\n    pass\n"})
    inv = inventory(repo)
    assert [u["name"] for u in inv["fixtures"]["unresolved"]] == ["only_other", "unknown_fx"]


def test_tests_override_and_missing_path(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    inv = inventory(repo, [Path("tests/sub")])
    assert [t["name"] for t in inv["tests"]] == ["test_b"]
    assert inv["fixtures"]["unresolved"] == []  # conftest above the root still applies
    with pytest.raises(ValueError):
        tc.discover(repo, [Path("nope")])


def test_parse_error_recorded(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, {"tests/test_bad.py": "def test_x(:\n"})
    inv = inventory(repo)
    assert "tests/test_bad.py" in inv["parse_errors"]


def test_render_tree_and_md(tmp_path: Path) -> None:
    inv = inventory(make_repo(tmp_path))
    tree = ti.render_tree(inv)
    assert "tests/test_a.py (11 tests, 17 cases)" in tree and "tests/sub/b_test.py (1 tests" in tree
    assert "  TestGroup (2)" in tree and "test_param [x6]" in tree and "test_dynamic [x?]" in tree
    assert "MyCase [unittest] (2)" in tree
    md = ti.render_md(inv)
    assert md.startswith("## Test inventory") and "| `never_used`" not in md.split("Unused")[0][-5:]
    assert "Unregistered custom markers: `custom_mark`" in md


def test_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["test-inventory", "--repo", str(repo)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["totals"]["tests"] == 12 and out["auto_detected"] is True


def test_cli_strict_exit_1(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["test-inventory", "--repo", str(repo), "--strict", "--format", "tree"]) == 1
    clean = tmp_path / "clean"
    (clean / "tests").mkdir(parents=True)
    (clean / "tests" / "test_ok.py").write_text("def test_ok(tmp_path):\n    assert tmp_path\n")
    assert main(["test-inventory", "--repo", str(clean), "--strict"]) == 0


def test_cli_out_and_protected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    out = tmp_path / "o" / "inv.md"
    assert main(["test-inventory", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    assert out.read_text().startswith("## Test inventory")
    assert json.loads(capsys.readouterr().out)["out"] == str(out.resolve())
    assert main(["test-inventory", "--repo", str(repo), "--out", str(tmp_path / "plan.json")]) == 2


def test_cli_bad_repo_and_config_patterns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["test-inventory", "--repo", str(tmp_path / "missing")]) == 2
    repo = make_repo(tmp_path)
    assert main(["test-inventory", "--repo", str(repo), "--set",
                 'features.test-inventory.test_patterns=["*_test.py"]']) == 0
    out = json.loads(capsys.readouterr().out)
    assert [t["name"] for t in out["tests"]] == ["test_b"]


def test_help_works(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["test-inventory", "--help"])
    assert e.value.code == 0
    assert "Usage" in capsys.readouterr().out


def test_mock_patch_args_are_sliced_before_parametrize_names(tmp_path: Path) -> None:
    # pytest drops the leading mock.patch arguments first, then the parametrized names
    repo = tmp_path / "r"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_p.py").write_text(
        "import pytest\nfrom unittest import mock\n\n"
        "@pytest.mark.parametrize('x', [1, 2])\n@mock.patch('os.getcwd')\n"
        "def test_a(x, real_fixture):\n    pass\n")
    test = inventory(repo)["tests"][0]
    assert test["fixtures"] == ["real_fixture"]


def test_discover_stops_at_max_files_across_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "r"
    for d in ("a", "b"):
        (repo / d).mkdir(parents=True)
        for i in range(3):
            (repo / d / f"test_{i}.py").write_text("def test_x():\n    pass\n")
    monkeypatch.setattr(tc, "MAX_FILES", 2)
    assert len(tc.discover(repo, [Path("a"), Path("b")]).test_files) == 2
