"""Tests for the ``test-smells`` feature (ariadne/features/test_smells.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _test_inventory_common as tc
from ariadne.features import test_smells as ts

TESTS = '''
import random
import time
from time import sleep
from unittest import mock
import numpy as np
import requests
import httpx
import pytest

CACHE = {}
SEEN = []
COUNT = 0
CONST = "x"

def test_sleep():
    time.sleep(0.5)
    sleep(1)
    time.sleep(0)

def test_print():
    print("debug")

def test_excepts():
    try:
        pass
    except:
        pass
    try:
        pass
    except Exception:
        raise
    try:
        pass
    except ValueError:
        pass
    try:
        pass
    except KeyError as e:
        raise e

def test_network():
    requests.get("https://api.github.com/x")
    requests.get("http://localhost:8000/ok")
    httpx.post(url="http://127.0.0.1/x")
    requests.request("GET", "https://example.net/a")

def test_network_dynamic(url):
    requests.get(url)

def test_session():
    s = requests.Session()
    s.get("https://real.example.net")
    with httpx.Client() as c:
        c.post("https://other.net")

@mock.patch("pkg.api.requests")
def test_network_mocked(m):
    requests.get("https://api.github.com/x")

def test_network_mocker(mocker):
    requests.get("https://api.github.com/x")

def test_global_state():
    global COUNT
    COUNT += 1
    CACHE["k"] = 1
    SEEN.append(1)
    local = []
    local.append(1)

def test_random():
    random.randint(1, 3)
    np.random.rand(3)
    np.random.default_rng()
    np.random.default_rng(42)
    random.Random(1)

def test_random_seeded():
    random.seed(0)
    random.random()

def test_paths():
    open("/home/alice/data.csv")
    open("/tmp/out.txt")
    p = "C:\\\\Users\\\\bob\\\\x.txt"
    url = "/api/v1/users"

def test_conditional(x=1):
    if x:
        assert x
    while False:
        pass
    for i in range(2):
        assert i >= 0

def test_long():
''' + "    x = 1\n" * 60 + '''

def helper_not_test():
    time.sleep(10)
'''


def make_repo(root: Path, text: str = TESTS, conftest: str | None = None) -> Path:
    repo = root / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_s.py").write_text(text)
    if conftest is not None:
        (repo / "tests" / "conftest.py").write_text(conftest)
    return repo


def scan(repo: Path, enabled: set[str] | None = None, **conf) -> dict:
    return ts.scan(tc.discover(repo), {**ts.DEFAULTS, **conf}, enabled or set(ts.SMELLS))


def hits(rep: dict, smell: str, test: str | None = None) -> list[dict]:
    return [f for f in rep["findings"] if f["smell"] == smell and (test is None or f["test"] == test)]


def test_sleep(tmp_path: Path) -> None:
    rep = scan(make_repo(tmp_path))
    assert [f["detail"] for f in hits(rep, "sleep")] == ["time.sleep(0.5)", "sleep(1)"]  # helper ignored, 0 ok


def test_print(tmp_path: Path) -> None:
    assert len(hits(scan(make_repo(tmp_path)), "print", "test_print")) == 1


def test_broad_except(tmp_path: Path) -> None:
    details = [f["detail"] for f in hits(scan(make_repo(tmp_path)), "broad_except")]
    assert details == ["bare except:", "except Exception", "except ValueError: pass"]


def test_network_unmocked_only(tmp_path: Path) -> None:
    rep = scan(make_repo(tmp_path))
    net = hits(rep, "network")
    assert {f["test"] for f in net} == {"test_network", "test_network_dynamic", "test_session"}
    assert len(hits(rep, "network", "test_network")) == 2  # localhost + 127.0.0.1 are fine
    assert len(hits(rep, "network", "test_session")) == 2  # session and client variables


def test_global_state(tmp_path: Path) -> None:
    details = [f["detail"] for f in hits(scan(make_repo(tmp_path)), "global_state")]
    assert details == ["assigns global COUNT", "mutates module-level CACHE", "SEEN.append(...) on a module-level container"]


def test_unseeded_random(tmp_path: Path) -> None:
    rep = scan(make_repo(tmp_path))
    assert [f["detail"] for f in hits(rep, "unseeded_random")] == ["random.randint(...)", "np.random.rand(...)",
                                                                    "np.random.default_rng(...)"]


def test_random_seeded_by_conftest_or_module(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, conftest="import random\nimport pytest\n@pytest.fixture(autouse=True)\n"
                                        "def seed():\n    random.seed(0)\n")
    assert not hits(scan(repo), "unseeded_random")
    repo2 = make_repo(tmp_path / "b", "import random\nrandom.seed(1)\ndef test_r():\n    random.random()\n")
    assert not hits(scan(repo2), "unseeded_random")


def test_absolute_paths(tmp_path: Path) -> None:
    details = [f["detail"] for f in hits(scan(make_repo(tmp_path)), "absolute_path")]
    assert len(details) == 3 and "'/home/alice/data.csv'" in details[0]
    assert not any("/api/v1" in d for d in details)


def test_conditional_logic_and_long(tmp_path: Path) -> None:
    rep = scan(make_repo(tmp_path))
    cond = hits(rep, "conditional_logic", "test_conditional")
    assert [f["detail"].split()[0] for f in cond] == ["if", "while"]
    long = hits(rep, "long_test")
    assert [f["test"] for f in long] == ["test_long"]
    assert not hits(scan(make_repo(tmp_path / "b"), max_test_lines=100), "long_test")


def test_enabled_subset_and_totals(tmp_path: Path) -> None:
    rep = scan(make_repo(tmp_path), {"sleep", "print"})
    assert set(rep["totals"]["by_smell"]) == {"sleep", "print"}
    assert rep["totals"]["smells"] == 3 and rep["totals"]["smelly_tests"] == 2
    assert rep["by_file"][0] == {"file": "tests/test_s.py", "total": 3, "sleep": 2, "print": 1}


def test_unittest_methods_are_scanned(tmp_path: Path) -> None:
    text = "import unittest, time\nclass T(unittest.TestCase):\n    def test_x(self):\n        time.sleep(2)\n"
    rep = scan(make_repo(tmp_path, text))
    assert hits(rep, "sleep")[0]["test"] == "T::test_x"


def test_render_md(tmp_path: Path) -> None:
    md = ts.render_md(scan(make_repo(tmp_path)))
    assert md.startswith("## Test smells") and "### network (" in md and "| sleep | 2 |" in md


def test_cli_json_and_filters(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["test-smells", "--repo", str(repo)]) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["totals"]["by_smell"]["network"] == 5
    assert main(["test-smells", "--repo", str(repo), "--only", "sleep,print", "--skip", "print"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["enabled"] == ["sleep"] and out["totals"]["smells"] == 2


def test_cli_gates(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["test-smells", "--repo", str(repo), "--fail-on", "network"]) == 1
    assert main(["test-smells", "--repo", str(repo), "--max-smells", "0"]) == 1
    assert main(["test-smells", "--repo", str(repo), "--max-smells", "1000"]) == 0
    clean = make_repo(tmp_path / "c", "def test_ok():\n    assert 1\n")
    assert main(["test-smells", "--repo", str(clean), "--fail-on", "network,sleep", "--max-smells", "0"]) == 0


def test_cli_bad_inputs(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert main(["test-smells", "--repo", str(repo), "--only", "bogus"]) == 2
    assert main(["test-smells", "--repo", str(repo), "--fail-on", "nope"]) == 2
    assert main(["test-smells", "--repo", str(repo), "--max-test-lines", "0"]) == 2


def test_cli_config_disabled_and_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    out = tmp_path / "smells.md"
    assert main(["test-smells", "--repo", str(repo), "--set", 'features.test-smells.disabled=["long_test"]',
                 "--format", "md", "--out", str(out)]) == 0
    text = out.read_text()
    assert "long_test" not in text and "### sleep" in text
    assert json.loads(capsys.readouterr().out)["format"] == "md"


def test_secret_in_detail_redacted(tmp_path: Path) -> None:
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    repo = make_repo(tmp_path, f'import requests\ndef test_n():\n    requests.get("https://x.net/?t={secret}")\n')
    assert secret not in json.dumps(scan(repo))


def test_help_works(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["test-smells", "--help"])
    assert e.value.code == 0 and "--fail-on" in capsys.readouterr().out


def test_fail_on_a_smell_that_is_not_checked_is_bad_input(tmp_path: Path) -> None:
    # --fail-on network with --only sleep used to pass the gate silently (network never scanned)
    repo = make_repo(tmp_path)
    assert main(["test-smells", "--repo", str(repo), "--only", "sleep", "--fail-on", "network"]) == 2
    assert main(["test-smells", "--repo", str(repo), "--skip", "network", "--fail-on", "network"]) == 2
