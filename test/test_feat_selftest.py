"""Tests for the ``selftest`` feature (ariadne/features/selftest.py)."""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import selftest as st


def fake_module(name: str, feature: Any, commands: list[str] | None = None, *, doc: str = "Fake.\n",
                help_text: str = "fine", raises: bool = False) -> types.ModuleType:
    mod = types.ModuleType(f"ariadne.features.{name}", doc)
    mod.__file__ = None  # type: ignore[assignment]
    mod.FEATURE = feature  # type: ignore[attr-defined]

    def register(sub: Any) -> None:
        if raises:
            raise RuntimeError("register exploded")
        for c in commands or []:
            p = sub.add_parser(c, help=help_text)
            p.add_argument("--x", help=help_text)

    mod.register = register  # type: ignore[attr-defined]
    return mod


@pytest.fixture()
def inject(monkeypatch: pytest.MonkeyPatch):
    def _inject(mod: types.ModuleType) -> str:
        name = mod.__name__.rsplit(".", 1)[1]
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
        real = st.feature_modules
        monkeypatch.setattr(st, "feature_modules", lambda: sorted([*real(), name]))
        return name
    return _inject


def test_feature_modules_and_walk_commands() -> None:
    names = st.feature_modules()
    assert "diffstat" in names and "selftest" in names and not any(n.startswith("_") for n in names)
    from ariadne.cli import build_parser

    paths = st.walk_commands(build_parser())
    assert ("diffstat",) in paths and ("selftest",) in paths
    assert any(len(p) == 2 for p in paths)  # nested subcommands (config show, ...)


def test_validate_feature() -> None:
    ok = fake_module("zz_ok", {"name": "zz-ok", "summary": "s", "commands": ["zz-ok"]}, ["zz-ok"])
    assert st.validate_feature(ok) == []
    bad = fake_module("zz_bad", {"name": "Bad_Name", "summary": " ", "commands": ["a", "a"]})
    problems = st.validate_feature(bad)
    assert len(problems) == 3 and any("kebab" in p for p in problems)
    assert st.validate_feature(types.ModuleType("m")) == ["FEATURE is missing or not a dict"]
    nocmd = fake_module("zz_n", {"name": "n", "summary": "s", "commands": "x"})
    assert any("list of non-empty strings" in p for p in st.validate_feature(nocmd))


def test_registered_commands() -> None:
    from ariadne.features import diffstat

    assert st.registered_commands(diffstat) == ["diffstat"]
    assert st.registered_commands(fake_module("zz", {}, ["a", "b"])) == ["a", "b"]


def test_core_commands_excludes_features() -> None:
    core = st.core_commands()
    assert {"index", "plan", "migrate", "guard-check", "features"} <= set(core)
    assert "diffstat" not in core
    from ariadne.cli import build_parser

    assert "diffstat" in st._subparsers(build_parser())  # patch was undone


def test_render_help_ok_and_broken() -> None:
    parser = argparse.ArgumentParser(prog="ariadne")
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("good")
    p.add_argument("--x", help="fine")
    p = sub.add_parser("bad")
    p.add_argument("--y", help="100% broken")
    ok, problem, size = st.render_help(parser, ("good",))
    assert ok and size > 0 and problem == ""
    ok, problem, _ = st.render_help(parser, ("bad",))
    assert not ok and "ValueError" in problem


def test_time_import_cached_reexec_keeps_identity() -> None:
    from ariadne.features import diffstat

    before = sys.modules["ariadne.features.diffstat"]
    t = st.time_import("diffstat")
    assert t["cached"] and t["reexec_ms"] is not None and t["reexec_ms"] >= 0
    assert sys.modules["ariadne.features.diffstat"] is before is diffstat
    assert not any(k.startswith(st._PROBE_PREFIX) for k in sys.modules)


def test_time_import_cold(monkeypatch: pytest.MonkeyPatch) -> None:
    import ariadne.features as pkg

    monkeypatch.delitem(sys.modules, "ariadne.features.badges", raising=False)
    monkeypatch.delattr(pkg, "badges", raising=False)  # both restored after the test
    t = st.time_import("badges")
    assert t == {"cached": False, "cold_ms": t["cold_ms"], "reexec_ms": None} and t["cold_ms"] > 0


def test_whole_repo_passes() -> None:
    rep = st.run_selftest(import_time=False)
    assert rep["ok"], rep["failures"]
    assert rep["by_group"]["help"]["ok"] > 100 and rep["by_group"]["import"]["ok"] == rep["n_modules"]
    assert rep["import_times"] == []


def test_only_limits_and_unknown_module() -> None:
    rep = st.run_selftest(only=["diffstat"], import_time=True)
    assert rep["n_modules"] == 1 and rep["ok"]
    assert [c["target"] for c in rep["checks"] if c["group"] == "help"] == ["diffstat"]
    assert rep["import_times"][0]["module"] == "diffstat"
    with pytest.raises(ValueError):
        st.run_selftest(only=["no_such_module"])


def test_detects_declared_vs_registered_mismatch(inject) -> None:
    name = inject(fake_module("zz_mismatch", {"name": "zz-mismatch", "summary": "s", "commands": ["zz-a"]},
                              ["zz-b"]))
    rep = st.run_selftest(only=[name], import_time=False)
    assert not rep["ok"] and any(f["group"] == "register" and "zz-a" in f["detail"] for f in rep["failures"])


def test_detects_duplicate_command_and_register_crash(inject) -> None:
    dup = inject(fake_module("zz_dup", {"name": "zz-dup", "summary": "s", "commands": ["diffstat"]}, ["diffstat"]))
    rep = st.run_selftest(only=[dup, "diffstat"], import_time=False)
    assert any(f["group"] == "commands" and f["target"] == "diffstat" for f in rep["failures"])
    crash = inject(fake_module("zz_crash", {"name": "zz-crash", "summary": "s", "commands": ["c"]}, raises=True))
    rep = st.run_selftest(only=[crash], import_time=False)
    assert any("register raised RuntimeError" in f["detail"] for f in rep["failures"])


def test_detects_bad_feature_and_missing_docstring(inject) -> None:
    bad = inject(fake_module("zz_badfeat", {"name": "BAD", "summary": "", "commands": []}))
    nodoc = inject(fake_module("zz_nodoc", {"name": "zz-nodoc", "summary": "s", "commands": []}, doc=""))
    rep = st.run_selftest(only=[bad, nodoc], import_time=False)
    assert any(f["target"] == bad and f["group"] == "feature" for f in rep["failures"])
    assert any(w["target"] == nodoc for w in rep["warnings"])


def test_import_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    real = st.feature_modules
    monkeypatch.setattr(st, "feature_modules", lambda: sorted([*real(), "zz_missing_module"]))
    rep = st.run_selftest(only=["zz_missing_module"], import_time=False)
    assert not rep["ok"] and rep["failures"][0]["group"] == "import"


def test_render_text() -> None:
    rep = st.summarise([st._check("help", "x", "fail", "boom"), st._check("import", "y", "ok", "imported")],
                       [{"module": "y", "cached": True, "cold_ms": None, "reexec_ms": 1.5}], n_modules=1)
    text = st.render_text(rep)
    assert "[FAIL] help" in text and "selftest FAILED" in text and "y 1.5ms (re-exec)" in text
    assert "[OK  ]" in st.render_text(rep, verbose=True)


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["selftest", "--only", "diffstat", "--format", "text"]) == 0
    assert "selftest PASSED" in capsys.readouterr().out
    assert main(["selftest", "--only", "diffstat"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] and isinstance(data["checks"], int)
    assert main(["selftest", "--only", "diffstat", "--slow-ms", "0.000001", "--strict"]) == 1
    capsys.readouterr()
    assert main(["selftest", "--slow-ms", "0"]) == 2
    assert main(["selftest", "--only", "nope"]) == 2


def test_cli_config_slow_ms(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"features": {"selftest": {"slow_ms": 1e-6}}}))
    assert main(["selftest", "--only", "diffstat", "--config", str(cfg)]) == 0
    assert json.loads(capsys.readouterr().out)["warnings"][0]["group"] == "import-time"
