"""Tests for the ``globals-audit`` feature (ariadne/features/globals_audit.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import globals_audit as ga

SRC = '''import os, sys, logging, requests, subprocess
from collections import defaultdict
CACHE = {}
REGISTRY = []
counts = defaultdict(int)
DEFAULTS = {"a": 1}
_instance = None
log = logging.getLogger(__name__)
PATTERN = __import__("re").compile("x")
os.environ["X"] = "1"
sys.path.insert(0, "lib")
logging.basicConfig(level=logging.INFO)
CONFIG = open("config.ini").read()
resp = requests.get("http://example")
subprocess.run(["true"])
print("loaded")
handler = lambda: open("never-at-import")


class Svc:
    pass


svc = Svc()


def register(f):
    REGISTRY.append(f)
    CACHE[f.__name__] = f
    return f


def reset():
    global counts
    counts = defaultdict(int)


def shadow(CACHE):
    CACHE["x"] = 1


def get():
    global _instance
    if _instance is None:
        _instance = Svc()
    return _instance


def outer():
    n = 0

    def inner():
        nonlocal n
        n += 1
    return inner


if __name__ == "__main__":
    print("main only")
'''


def audit(src: str = SRC) -> dict:
    return ga.audit_module(ast.parse(src), src)


def test_mutable_globals_and_mutations() -> None:
    g = {x["name"]: x for x in audit()["globals"]}
    assert set(g) == {"CACHE", "REGISTRY", "counts", "DEFAULTS", "svc"}
    assert {m["how"] for m in g["REGISTRY"]["mutations"]} == {".append()"}
    assert [m["function"] for m in g["CACHE"]["mutations"]] == ["register"]      # shadow() param not counted
    assert g["counts"]["mutations"][0]["how"] == "global rebind"
    assert g["DEFAULTS"]["mutations"] == [] and g["DEFAULTS"]["constant_name"]
    assert g["svc"]["kind"] == "object" and g["svc"]["singleton"]


def test_global_and_nonlocal_statements() -> None:
    st = audit()["statements"]
    kinds = {(s["kind"], s["function"]) for s in st}
    assert ("global", "get") in kinds and ("global", "reset") in kinds
    assert ("nonlocal", "outer.<locals>.inner") in kinds
    assert next(s for s in st if s["function"] == "get")["rebinds"] == ["_instance"]


def test_side_effect_categories() -> None:
    eff = {e["category"]: e for e in audit()["side_effects"]}
    assert set(eff) == {"env-write", "sys-path", "logging-config", "file-io", "network", "subprocess", "print"}
    assert eff["network"]["call"] == "requests.get"
    assert eff["file-io"]["line"] == 13
    assert all("main only" not in e["text"] and "never-at-import" not in e["text"] for e in audit()["side_effects"])


def test_benign_module_level_calls_ignored() -> None:
    src = ("import re, logging\nfrom typing import TypeVar\nT = TypeVar('T')\nRX = re.compile('a')\n"
           "log = logging.getLogger(__name__)\nNAMES = frozenset({'a'})\n")
    rec = audit(src)
    assert rec["side_effects"] == [] and rec["globals"] == []


def test_singletons() -> None:
    s = {(x["name"], x["kind"]) for x in audit()["singletons"]}
    assert ("_instance", "lazy global getter") in s and ("svc", "module-level instance") in s
    src = "class One:\n    _instance = None\n    def __new__(cls):\n        return super().__new__(cls)\n"
    assert audit(src)["singletons"][0]["kind"] == "__new__ singleton class"


def test_top_level_blocks_are_scanned() -> None:
    src = "import os\ntry:\n    os.makedirs('x')\nexcept OSError:\n    pass\nif True:\n    os.system('ls')\n" \
          "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    print('no')\n"
    cats = sorted(e["category"] for e in audit(src)["side_effects"])
    assert cats == ["file-io", "subprocess"]


def test_unknown_expression_call_is_generic() -> None:
    eff = audit("setup_everything()\nx = compute()\n")["side_effects"]
    assert [(e["category"], e["call"]) for e in eff] == [("call", "setup_everything")]


def test_score_and_weights() -> None:
    rec = audit()
    total, parts = ga.score(rec, ga.WEIGHTS)
    assert parts["mutated_global"] == 9 and parts["network"] == 5 and total > 30
    total2, _ = ga.score(rec, {**ga.WEIGHTS, "network": 0})
    assert total2 == total - 5


def make_repo(root: Path) -> Path:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "noisy.py").write_text(SRC)
    (root / "pkg" / "quiet.py").write_text("def f():\n    return 1\n")
    (root / "pkg" / "mild.py").write_text("ITEMS = []\n")
    (root / "tests").mkdir()
    (root / "tests" / "test_x.py").write_text("STATE = {}\ndef test():\n    STATE['a'] = 1\n")
    return root


def test_cli_ranking_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["globals-audit", "--repo", str(repo)]) == 0
    rep = json.loads(capsys.readouterr().out)
    paths = [m["path"] for m in rep["modules"]]
    assert paths[0] == "pkg/noisy.py" and "pkg/quiet.py" not in paths and "tests/test_x.py" in paths
    assert rep["totals"]["side_effects"]["network"] == 1 and rep["n_files"] == 4


def test_cli_exclude_tests_config_and_top(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["globals-audit", "--repo", str(repo), "--set", "features.globals-audit.include_tests=false",
                 "--top", "1"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert [m["path"] for m in rep["modules"]] == ["pkg/noisy.py"] and rep["n_modules_flagged"] == 2


def test_cli_fail_over_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["globals-audit", "--repo", str(repo), "--fail-over", "10", "--format", "md"]) == 1
    out = capsys.readouterr().out
    assert "## Globals audit" in out and "`pkg/noisy.py`" in out and "import-time network" in out
    assert main(["globals-audit", "--repo", str(repo), "--fail-over", "1000"]) == 0


def test_cli_custom_weights_and_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["globals-audit", "--repo", str(repo), "--set", 'features.globals-audit.weights={"network": 50}']) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["modules"][0]["breakdown"]["network"] == 50
    assert main(["globals-audit", "--repo", str(repo), "--top", "0"]) == 2
    assert main(["globals-audit", "--repo", str(repo), "--set", "features.globals-audit.weights=3"]) == 2
