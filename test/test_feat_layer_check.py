"""Tests for the layers feature (``ariadne layers``)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import layer_check as lc

from _support import write_file as _write


def _repo(tmp_path: Path) -> Path:
    """app.cli -> app.api -> app.core; app.core.db imports requests and (badly) app.api."""
    r = tmp_path / "repo"
    _write(r, "app/__init__.py", "")
    _write(r, "app/cli.py", "from app import api\nfrom app.core import models\n")
    _write(r, "app/api.py", "from .core import models\n")
    _write(r, "app/core/__init__.py", "")
    _write(r, "app/core/models.py", "import json\n")
    _write(r, "app/core/db.py", "import requests\nfrom app.api import handler\n"
                                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from app.cli import X\n"
                                "def f():\n    from app import cli\n")
    _write(r, "app/core/http.py", "import requests.adapters\n")
    _write(r, "tests/__init__.py", "")
    _write(r, "tests/test_api.py", "from app import api\n")
    _write(r, "tests/conftest.py", "import app.cli\n")
    return r


def _contract(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = main(["layers", *argv])
    return rc, capsys.readouterr().out


def _check(r: Path, contract: dict, **opts: object) -> list[dict]:
    from ariadne.features._import_graph_scan import scan_repo

    mods = scan_repo(r, frozenset(), frozenset())
    return lc.check(mods, lc.normalize_contract(contract), {**lc.DEFAULTS, **opts})


LAYERS = {"layers": ["app.cli", "app.api", "app.core"], "rules": []}


def test_matches_submodules_and_tests() -> None:
    assert lc.matches("app.core.db", "app.core")
    assert lc.matches("app.core", "app.core")
    assert not lc.matches("app.corex", "app.core")
    assert lc.matches("a.b.c", "a.*")
    assert lc.matches("tests.x", ":tests", is_test=True) and not lc.matches("tests.x", ":tests")


def test_layer_of_most_specific() -> None:
    layers = [["app"], ["app.core"]]
    assert lc.layer_of("app.core.db", layers) == (1, "app.core")
    assert lc.layer_of("app.cli", layers) == (0, "app")
    assert lc.layer_of("other", layers) is None


def test_layer_violation_upward_import(tmp_path: Path) -> None:
    v = _check(_repo(tmp_path), LAYERS)
    ups = [x for x in v if x["kind"] == "layer"]
    targets = {(x["src"], x["dst"], x["line"]) for x in ups}
    assert ("app.core.db", "app.api", 2) in targets
    assert ("app.core.db", "app.cli", 5) in targets   # TYPE_CHECKING counts by default
    assert ("app.core.db", "app.cli", 7) in targets   # lazy counts by default
    assert all(x["path"] == "app/core/db.py" for x in ups)


def test_downward_imports_allowed(tmp_path: Path) -> None:
    v = _check(_repo(tmp_path), LAYERS)
    assert not any(x["src"] in ("app.cli", "app.api") for x in v)


def test_ignore_type_checking_and_lazy(tmp_path: Path) -> None:
    v = _check(_repo(tmp_path), LAYERS, ignore_type_checking=True, ignore_lazy=True)
    assert [(x["dst"], x["line"]) for x in v] == [("app.api", 2)]


def test_sibling_layer_entry(tmp_path: Path) -> None:
    v = _check(_repo(tmp_path), {"layers": ["app.cli", ["app.api", "app.core"]], "rules": []})
    assert [x["dst"] for x in v if x["kind"] == "layer"] == ["app.cli", "app.cli"]


def test_rule_forbids_external(tmp_path: Path) -> None:
    rule = {"name": "core-no-http", "from": "app.core", "forbid": ["requests"], "reason": "pure core"}
    v = _check(_repo(tmp_path), {"rules": [rule]})
    assert [(x["path"], x["line"], x["target"]) for x in v] == [
        ("app/core/db.py", 1, "requests"), ("app/core/http.py", 1, "requests.adapters")]
    assert "pure core" in v[0]["message"] and v[0]["contract"] == "core-no-http"


def test_rule_allow_exempts(tmp_path: Path) -> None:
    rule = {"from": "app.core", "forbid": ["requests"], "allow": ["requests.adapters"]}
    v = _check(_repo(tmp_path), {"rules": [rule]})
    assert [x["path"] for x in v] == ["app/core/db.py"]


def test_rule_exclude_source(tmp_path: Path) -> None:
    rule = {"from": "app.core", "exclude": ["app.core.http"], "forbid": ["requests"]}
    assert [x["path"] for x in _check(_repo(tmp_path), {"rules": [rule]})] == ["app/core/db.py"]


def test_default_rules_tests_not_imported_by_runtime(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    _write(r, "app/leak.py", "from tests.test_api import thing\n")
    v = _check(r, {})
    assert [(x["contract"], x["path"]) for x in v] == [("no-tests-in-runtime", "app/leak.py")]


def test_default_rules_main_imports(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    _write(r, "app/__main__.py", "from app import cli\n")
    _write(r, "app/bad.py", "import app.__main__\n")
    v = _check(r, {})
    assert [x["contract"] for x in v] == ["no-main-imports"]


def test_tests_may_import_tests(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    _write(r, "tests/test_b.py", "from tests import conftest\n")
    assert _check(r, {}) == []


def test_rules_empty_list_disables_defaults(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    _write(r, "app/leak.py", "from tests.test_api import thing\n")
    assert _check(r, {"rules": []}) == []


@pytest.mark.parametrize("bad", [
    {"layers": "app"}, {"layers": [3]}, {"rules": {}}, {"rules": [{"from": "a"}]},
    {"rules": [{"from": "a", "forbid": ["b"], "typo": 1}]}, {"rules": [{"from": "", "forbid": ["b"]}]},
])
def test_bad_contract_rejected(bad: dict) -> None:
    with pytest.raises(ValueError):
        lc.normalize_contract(bad)


def test_cli_check_with_contract_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = _contract(tmp_path / "c.json", LAYERS)
    rc, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--contract", str(c))
    doc = json.loads(out)
    assert rc == 1
    assert doc["summary"]["ok"] is False and doc["summary"]["by_kind"] == {"layer": 3}
    assert [lay["n_modules"] for lay in doc["assignment"]["layers"]] == [1, 1, 4]


def test_cli_contract_as_full_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = _contract(tmp_path / "cfg.json", {"features": {"layers": LAYERS}})
    rc, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--contract", str(c), "--ignore-type-checking",
                   "--ignore-lazy", "--format", "text")
    assert rc == 1
    assert "app/core/db.py:2: [layer:layer 2 -> 1]" in out


def test_cli_no_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = _contract(tmp_path / "c.json", LAYERS)
    rc, _ = _run(capsys, "--repo", str(_repo(tmp_path)), "--contract", str(c), "--no-fail")
    assert rc == 0


def test_cli_defaults_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--format", "text")
    assert rc == 0 and ": OK" in out


def test_cli_set_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--set",
                   'features.layers.rules=[{"from":"app.core","forbid":["requests"]}]')
    assert rc == 1 and json.loads(out)["summary"]["n_violations"] == 2


def test_md_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c = _contract(tmp_path / "c.json", LAYERS)
    _, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--contract", str(c), "--format", "md")
    assert out.startswith("# Layer contracts") and "**FAIL**" in out
    assert "| Layer | Patterns | Modules |" in out and "`app/core/db.py:2`" in out


def test_init_infers_satisfied_contract(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = tmp_path / "clean"
    _write(r, "app/__init__.py", "")
    _write(r, "app/cli.py", "from app import api\n")
    _write(r, "app/api.py", "from app import core\n")
    _write(r, "app/core.py", "import json\n")
    _write(r, "app/util.py", "")
    rc, out = _run(capsys, "--repo", str(r), "--init")
    starter = json.loads(out)
    layers = starter["features"]["layers"]["layers"]
    assert rc == 0
    assert layers.index("app.cli") < layers.index("app.api")
    flat = [x for e in layers for x in (e if isinstance(e, list) else [e])]
    assert flat.index("app.api") < flat.index("app.core")
    c = _contract(tmp_path / "starter.json", starter)
    rc, out = _run(capsys, "--repo", str(r), "--contract", str(c))
    assert rc == 0 and json.loads(out)["summary"]["ok"] is True


def test_init_merges_cyclic_groups(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = tmp_path / "cyc"
    _write(r, "p/__init__.py", "")
    _write(r, "p/a.py", "from p import b\n")
    _write(r, "p/b.py", "from p import a\n")
    _write(r, "p/top.py", "from p import a\n")
    _, out = _run(capsys, "--repo", str(r), "--init")
    layers = json.loads(out)["features"]["layers"]["layers"]
    assert any(isinstance(e, list) and {"p.a", "p.b"} <= set(e) for e in layers)
    assert layers[0] == "p.top"
    c = _contract(tmp_path / "s.json", json.loads(out))
    assert main(["layers", "--repo", str(r), "--contract", str(c)]) == 0


def test_init_on_real_layout_ignores_tests(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--init")
    flat = json.dumps(json.loads(out)["features"]["layers"]["layers"])
    assert "tests" not in flat


def test_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dest = tmp_path / "out" / "layers.txt"
    rc, out = _run(capsys, "--repo", str(_repo(tmp_path)), "--format", "text", "--out", str(dest))
    assert rc == 0 and dest.exists() and json.loads(out)["ok"] is True


def test_bad_contract_file_is_input_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    assert main(["layers", "--repo", str(_repo(tmp_path)), "--contract", str(bad)]) == 2


def test_bad_repo(tmp_path: Path) -> None:
    assert main(["layers", "--repo", str(tmp_path / "nope")]) == 2


@pytest.mark.parametrize("data", [{"features": ["x"]}, {"features": {"layers": ["app.cli"]}}])
def test_malformed_config_contract_is_input_error(tmp_path: Path, data: dict) -> None:
    c = _contract(tmp_path / "c.json", data)
    assert main(["layers", "--repo", str(_repo(tmp_path)), "--contract", str(c)]) == 2
