"""Tests for the ``profile`` feature (ariadne/features/profile_cmd.py)."""
from __future__ import annotations

import json
import pstats
import sys
import sysconfig
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.config import ROOT
from ariadne.features import profile_cmd as pc

PATCH = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-import requests\n+import httpx\n"


@pytest.fixture()
def patch(tmp_path: Path) -> Path:
    p = tmp_path / "p.diff"
    p.write_text(PATCH)
    return p


def test_validate_argv() -> None:
    assert pc.validate_argv(["--", "features"]) == ["features"]
    assert pc.validate_argv(["diffstat", "--run", "x"]) == ["diffstat", "--run", "x"]
    for bad in ([], ["--"], ["profile", "--", "features"], ["--", "profile"], ["--top", "3"]):
        with pytest.raises(ValueError):
            pc.validate_argv(bad)


def test_classify() -> None:
    assert pc.classify("~") == ("builtin", None)
    assert pc.classify("<frozen importlib._bootstrap>") == ("stdlib", None)
    assert pc.classify("<string>") == ("other", None)
    assert pc.classify(str(ROOT / "ariadne" / "features" / "diffstat.py")) == ("feature", "diffstat")
    assert pc.classify(str(ROOT / "ariadne" / "cli.py")) == ("core", None)
    assert pc.classify(str(Path(sysconfig.get_paths()["stdlib"]) / "json" / "__init__.py")) == ("stdlib", None)
    assert pc.classify("/x/lib/python3.12/site-packages/numpy/core.py")[0] == "third-party"


def test_run_profiled_captures_output_separately(patch: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res = pc.run_profiled(["diffstat", "--patch", str(patch)])
    assert res["exit_code"] == 0 and res["error"] is None
    assert json.loads(res["stdout"])["totals"]["files"] == 1
    assert capsys.readouterr().out == ""  # nothing leaked to the real stdout
    assert res["wall_s"] > 0


def test_run_profiled_argparse_error_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    res = pc.run_profiled(["diffstat", "--no-such-flag"])
    assert res["exit_code"] == 2 and "usage:" in res["stderr"]
    res = pc.run_profiled(["diffstat", "--help"])
    assert res["exit_code"] == 0 and "usage:" in res["stdout"]
    assert capsys.readouterr().out == ""


def test_run_profiled_input_error_maps_to_2(tmp_path: Path) -> None:
    res = pc.run_profiled(["diffstat", "--patch", str(tmp_path / "missing.diff")])
    assert res["exit_code"] == 2 and "error" in res["stderr"]


def test_run_profiled_crash_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import ariadne.cli as cli

    def boom(argv):  # noqa: ANN001
        raise KeyError("kaboom")

    monkeypatch.setattr(cli, "main", boom)
    res = pc.run_profiled(["features"])
    assert res["exit_code"] == 1 and "KeyError" in res["error"]


def test_analyse_top_split_and_sorting(patch: Path) -> None:
    res = pc.run_profiled(["diffstat", "--patch", str(patch)])
    rep = pc.analyse(res["profiler"], top=5, sort="cumulative")
    assert len(rep["top"]) == 5 and rep["function_calls"] > 0
    cums = [r["cumtime_s"] for r in rep["top"]]
    assert cums == sorted(cums, reverse=True)
    assert set(rep["split"]) == set(pc.GROUPS)
    assert abs(sum(v["share"] for v in rep["split"].values()) - 1) < 0.01
    assert rep["split"]["core"]["seconds"] >= 0 and any(f["module"] == "diffstat" for f in rep["features"])
    tot = pc.analyse(res["profiler"], top=3, sort="tottime")["top"]
    assert [r["tottime_s"] for r in tot] == sorted((r["tottime_s"] for r in tot), reverse=True)
    with pytest.raises(ValueError):
        pc.analyse(res["profiler"], top=3, sort="calls")


def test_output_info_redacts_and_truncates() -> None:
    key = "sk-ant-" + "Q1w2E3r4T5y6U7i8"
    info = pc._output_info(f"line1\n{key}\n" + "x" * 1000, 50)
    assert key not in info["preview"] and info["preview"].endswith("...") and info["lines"] == 3


def test_cli_json(patch: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profile", "--top", "4", "--", "diffstat", "--patch", str(patch)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["command"].startswith("diffstat --patch") and data["exit_code"] == 0
    assert len(data["profile"]["top"]) == 4 and data["stdout"]["chars"] > 0
    assert data["profile"]["top"][0]["where"].startswith("ariadne/")


def test_cli_text_and_exit_code_passthrough(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["profile", "--format", "text", "--", "diffstat", "--patch", str(tmp_path / "nope")]) == 2
    out = capsys.readouterr().out
    assert out.startswith("profile: ariadne diffstat") and "exit 2" in out and "split (own time)" in out


def test_cli_writes_pstats_and_stdout(patch: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "o" / "x.pstats"
    so = tmp_path / "o" / "stdout.json"
    assert main(["profile", "--out", str(out), "--stdout-out", str(so), "--", "diffstat", "--patch", str(patch)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["pstats"] == str(out.resolve()) and pstats.Stats(str(out)).total_calls > 0
    assert json.loads(so.read_text())["totals"]["files"] == 1


def test_cli_refuses_bad_input(patch: Path, tmp_path: Path) -> None:
    assert main(["profile", "--", "profile", "--", "features"]) == 2
    assert main(["profile"]) == 2
    assert main(["profile", "--top", "0", "--", "features"]) == 2
    existing = tmp_path / "e.pstats"
    existing.write_text("x")
    assert main(["profile", "--out", str(existing), "--", "features"]) == 2
    assert main(["profile", "--out", str(tmp_path / "x.txt"), "--", "features"]) == 2
    assert main(["profile", "--stdout-out", str(tmp_path / "plan.json"), "--", "features"]) == 2
    assert existing.read_text() == "x"


def test_profile_does_not_leave_a_profiler_active(patch: Path) -> None:
    pc.run_profiled(["diffstat", "--patch", str(patch)])
    assert sys.getprofile() is None


def test_sys_exit_with_message_maps_to_1(monkeypatch: pytest.MonkeyPatch) -> None:
    # regression: SystemExit("msg") was reported as exit 2; Python exits 1 for it
    import ariadne.cli as cli

    def bail(argv):  # noqa: ANN001
        raise SystemExit("fatal")

    monkeypatch.setattr(cli, "main", bail)
    assert pc.run_profiled(["features"])["exit_code"] == 1


def test_out_and_stdout_out_must_differ(tmp_path: Path) -> None:
    same = tmp_path / "x.pstats"
    assert main(["profile", "--out", str(same), "--stdout-out", str(same), "--", "features"]) == 2
    assert not same.exists()
