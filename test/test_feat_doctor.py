"""Tests for the ``ariadne doctor`` feature (all probes monkeypatched; offline, tmp only)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.core.config import load_config
from ariadne.features import _doctor_checks as dc
from ariadne.features import _doctor_repo as dr
from ariadne.features import doctor

SECRET = "sk-ant-api03-" + "Zq9xT4mW7vK2pL8nR5sB3cY6hJ1dF0gA"


@pytest.fixture
def cfg_file(tmp_path: Path) -> Path:
    cfg = load_config()
    cfg["report"] = {"out_dir": str(tmp_path / "runs")}
    cfg["act"]["test_command"] = [sys.executable, "-m", "pytest", "-q"]
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return p


@pytest.fixture
def healthy(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Every external probe answers as on a fully working machine."""
    cfg = load_config()
    states = {name: {"state": "ready", "error": "", "outputs": ["dense", "sparse"]}
              for name in cfg["sie"]["models"].values()}
    calls: dict[str, Any] = {"probe": []}

    def fake_probe(url: str, timeout: float) -> bool:
        calls["probe"].append((url, timeout))
        return True

    monkeypatch.setattr(dc, "sie_probe", fake_probe)
    monkeypatch.setattr(dc, "sie_model_states", lambda url, timeout: states)
    monkeypatch.setattr(dc, "credential_source", lambda: "ANTHROPIC_API_KEY in environment")
    monkeypatch.setattr(dc, "git_version", lambda timeout: "git version 2.99.0")
    calls["states"] = states
    return calls


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any]:
    rc = main(["doctor", *argv])
    out = capsys.readouterr().out
    try:
        return rc, json.loads(out)
    except json.JSONDecodeError:
        return rc, out


def _by_name(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["name"]: c for c in report["checks"]}


def _git_repo(path: Path, test_file: bool = True) -> Path:
    path.mkdir()
    (path / "mod.py").write_text("x = 1\n")
    if test_file:
        (path / "test_mod.py").write_text("def test_x():\n    assert True\n")
    env = {"GIT_CONFIG_NOSYSTEM": "1", "HOME": str(path.parent), "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    for argv in (["git", "init", "-q"], ["git", "add", "."],
                 ["git", "-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q", "-m", "init"]):
        subprocess.run(argv, cwd=path, check=True, capture_output=True, env=env)
    return path


def test_all_healthy_exit_zero(capsys, cfg_file, healthy, tmp_path):
    rc, report = _run(capsys, "--config", str(cfg_file), "--timeout", "0.5")
    assert rc == 0 and report["ok"] is True
    checks = _by_name(report)
    assert checks["python"]["status"] == "ok"
    assert checks["package:numpy"]["data"]["version"]
    assert checks["sie"]["status"] == "ok" and checks["sie:models"]["status"] == "ok"
    assert checks["anthropic"]["status"] == "ok" and "value not shown" in checks["anthropic"]["detail"]
    assert checks["runs-dir"]["status"] == "ok" and not (tmp_path / "runs").exists()
    assert checks["repo"]["status"] == "skip"
    assert healthy["probe"] == [("http://localhost:8080", 0.5)]


def test_sie_down_warns_in_auto_and_fails_in_live(capsys, cfg_file, healthy, monkeypatch):
    monkeypatch.setattr(dc, "sie_probe", lambda url, timeout: False)
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "sie")
    assert rc == 0 and _by_name(report)["sie"]["status"] == "warn"
    rc, _ = _run(capsys, "--config", str(cfg_file), "--only", "sie", "--strict")
    assert rc == 1
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "sie", "--mode", "live")
    assert rc == 1 and _by_name(report)["sie"]["status"] == "fail" and report["checks"][0]["hint"]


def test_offline_skips_network_checks(capsys, cfg_file, monkeypatch):
    def boom(*a: Any) -> Any:
        raise AssertionError("must not be called offline")

    monkeypatch.setattr(dc, "sie_probe", boom)
    monkeypatch.setattr(dc, "credential_source", boom)
    rc, report = _run(capsys, "--config", str(cfg_file), "--offline", "--only", "sie", "--only", "anthropic")
    assert rc == 0
    assert [c["status"] for c in report["checks"]] == ["skip", "skip"]


def test_model_states_failed_and_missing(capsys, cfg_file, healthy):
    cfg = load_config()
    states = healthy["states"]
    states[cfg["sie"]["models"]["guard"]] = {"state": "failed", "error": "OOM", "outputs": []}
    states.pop(cfg["sie"]["models"]["extract"])
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "sie")
    models = _by_name(report)["sie:models"]
    assert rc == 0 and models["status"] == "warn"
    assert "failed: guard=" in models["detail"] and "not served: extract=" in models["detail"]
    assert models["data"]["models"]["guard"]["error"] == "OOM"


def test_model_states_loading_and_unlisted(cfg_file, healthy, monkeypatch):
    cfg = load_config(cfg_file)
    for st in healthy["states"].values():
        st["state"] = "loading"
    checks = dc.check_sie(cfg, None, 1.0)
    assert checks[1].status == "warn" and "not ready yet" in checks[1].detail
    monkeypatch.setattr(dc, "sie_model_states", lambda url, timeout: {})
    assert dc.check_sie(cfg, None, 1.0)[1].detail.startswith("SIE did not list")


def test_credential_missing_and_never_leaked(capsys, cfg_file, healthy, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    monkeypatch.setattr(dc, "credential_source", lambda: None)
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "anthropic")
    assert rc == 0 and report["checks"][0]["status"] == "warn"
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "anthropic",
                      "--set", "planner.mode=claude")
    assert rc == 1 and report["checks"][0]["status"] == "fail"
    assert SECRET not in json.dumps(report)


def test_real_credential_source_reports_env_name_only(capsys, cfg_file, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    rc, out = _run(capsys, "--config", str(cfg_file), "--only", "anthropic", "--format", "text")
    assert rc == 0 and "ANTHROPIC_API_KEY in environment" in out and SECRET not in out


def test_bad_config_is_a_failed_check(capsys, tmp_path, healthy):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    rc, report = _run(capsys, "--config", str(bad), "--only", "config", "--only", "python")
    checks = _by_name(report)
    assert rc == 1 and checks["config"]["status"] == "fail" and checks["python"]["status"] == "ok"


def test_config_sections_and_values():
    assert dc.check_config({"sie": {}, "act": {}, "guard": {}}, None, "x").status == "warn"
    c = dc.check_config({"sie": {"mode": "turbo"}, "act": {"test_command": "pytest"},
                         "guard": {"deny_patterns": ["("]}}, None, "x")
    assert c.status == "fail"
    assert len(c.data["problems"]) == 3
    missing = dc.check_config({"planner": {}}, None, "x")
    assert missing.status == "fail" and missing.data["missing_required"] == ["sie", "act", "guard"]


def test_missing_packages(monkeypatch):
    def fake(name: str) -> tuple[bool, str | None, str]:
        return (False, None, "ModuleNotFoundError") if name in ("numpy", "anthropic") else (True, "1.0", "")

    monkeypatch.setattr(dc, "import_package", fake)
    by = {c.name: c for c in dc.check_packages()}
    assert by["package:numpy"].status == "fail" and "pip install numpy" in by["package:numpy"].hint
    assert by["package:anthropic"].status == "warn"
    assert by["package:sie_sdk"].status == "ok"


def test_python_too_old():
    assert dc.check_python((99, 0)).status == "fail"
    assert dc.check_python((3, 0)).status == "ok"


def test_runs_dir_not_writable_or_file(tmp_path):
    f = tmp_path / "runs"
    f.write_text("x")
    assert dc.check_runs_dir({"report": {"out_dir": str(f)}}).status == "fail"
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        assert dc.check_runs_dir({"report": {"out_dir": str(ro / "runs")}}).status == "fail"
    finally:
        ro.chmod(0o700)


def test_git_missing_is_warning(capsys, cfg_file, monkeypatch):
    monkeypatch.setattr(dc, "git_version", lambda timeout: None)
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "git")
    assert rc == 0 and report["checks"][0]["status"] == "warn"


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_repo_clean_git_with_tests(capsys, cfg_file, healthy, tmp_path):
    repo = _git_repo(tmp_path / "target")
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "repo", "--repo", str(repo))
    checks = _by_name(report)
    assert rc == 0, report
    assert checks["repo:git"]["status"] == "ok"
    assert checks["repo:tests"]["status"] == "ok" and checks["repo:tests"]["data"]["n_test_files"] == 1
    (repo / "mod.py").write_text("x = 2\n")
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "repo", "--repo", str(repo))
    assert rc == 0 and _by_name(report)["repo:git"]["data"]["dirty"] == ["mod.py"]


def test_repo_not_git_no_tests(capsys, cfg_file, healthy, tmp_path):
    repo = tmp_path / "plain"
    repo.mkdir()
    (repo / "a.py").write_text("pass\n")
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "repo", "--repo", str(repo))
    checks = _by_name(report)
    assert rc == 0
    assert checks["repo:git"]["status"] == "warn" and checks["repo:tests"]["status"] == "warn"


def test_repo_missing_and_git_needed(capsys, cfg_file, healthy, tmp_path):
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "repo", "--repo", str(tmp_path / "nope"))
    assert rc == 1 and [c["name"] for c in report["checks"]] == ["repo"]
    repo = tmp_path / "fakegit"
    (repo / ".git").mkdir(parents=True)
    c = dr.check_repo_git(load_config(cfg_file), repo, git_ok=False, timeout_s=1)
    assert c.status == "fail"


def test_git_status_failure_redacted(cfg_file, tmp_path, monkeypatch):
    repo = tmp_path / "r"
    (repo / ".git").mkdir(parents=True)
    proc = subprocess.CompletedProcess([], 128, "", f"fatal: token={SECRET}")
    monkeypatch.setattr(dr, "git_status", lambda guard, repo, timeout: proc)
    c = dr.check_repo_git(load_config(cfg_file), repo, git_ok=True, timeout_s=1)
    assert c.status == "fail" and SECRET not in c.detail


def test_test_command_unresolvable_and_guard_refused(cfg_file, tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    cfg = load_config(cfg_file)
    cfg["act"]["test_command"] = ["definitely-not-a-program-xyz", "-q"]
    c = dr.check_test_command(cfg, repo)
    assert c.status == "fail" and "not found" in c.detail
    cfg["act"]["test_command"] = ["/bin/sh", "-c", "true"]
    c = dr.check_test_command(cfg, repo)
    assert c.status == "fail" and "guard refuses" in c.detail


def test_crashing_check_is_reported(capsys, cfg_file, monkeypatch):
    def broken(timeout: float) -> Any:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(dc, "check_git", broken)
    rc, report = _run(capsys, "--config", str(cfg_file), "--only", "git")
    assert rc == 1 and "kaboom" in report["checks"][0]["detail"]


def test_bad_cli_input(cfg_file):
    assert main(["doctor", "--config", str(cfg_file), "--timeout", "0"]) == 2
    with pytest.raises(SystemExit):
        main(["doctor", "--only", "nonsense"])


def test_text_render_and_feature_listed(capsys):
    report = doctor.summarize([dc.Check("x", "fail", "broken", "do y")], strict=False)
    text = doctor.render_text(report)
    assert "[FAIL] x" in text and "hint: do y" in text and "problems found" in text
    assert main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert any(f["name"] == "doctor" for f in cat["features"]) and "doctor" not in cat["errors"]


def test_sie_probe_error_and_url_credentials_redacted(monkeypatch):
    # The probe exception text and a user:password@ base_url went into the report verbatim.
    def boom(url, timeout):
        assert url == "http://bob:pw-hunter2@sie.local:8080"   # the real URL is still used to connect
        raise RuntimeError(f"connect failed, token {SECRET}")
    monkeypatch.setattr(dc, "sie_probe", boom)
    cfg = {"sie": {"mode": "auto", "base_url": "http://bob:pw-hunter2@sie.local:8080"}}
    check = dc.check_sie(cfg, None, 1.0)[0]
    text = json.dumps([check.detail, check.data])
    assert check.status == "warn" and SECRET not in text and "pw-hunter2" not in text
    assert "***@sie.local:8080" in check.detail
