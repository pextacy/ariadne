"""Tests for ariadne.features.bug_report (``ariadne bug-report``). Offline, tmp_path only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import bug_report as br

SECRET = "sk-ant-api03-" + "Zq8" * 15


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = main(["bug-report", *argv])
    return rc, capsys.readouterr().out


def _make_run(root: Path, name: str = "r1", n_events: int = 30, ts: float = 1000.0) -> Path:
    d = root / name
    d.mkdir(parents=True)
    home = str(Path.home())
    evs = [{"ts": ts, "event": "pipeline.start", "repo": f"{home}/clones/target", "spec": "s1", "dry_run": False}]
    evs += [{"ts": ts + i, "event": "act.tests", "i": i, "note": f"key {SECRET}" if i == 5 else "x" * 500}
            for i in range(1, n_events)]
    (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs) + "not json\n")
    (d / "summary.json").write_text(json.dumps({"spec": "s1", "repo": f"{home}/clones/target", "dry_run": False,
                                                "n_sites": 3, "batches": {"kept": 1, "rolled_back": 1}}))
    return d


def _scrub(**kw: object) -> br.Scrubber:
    return br.Scrubber(root=Path("/opt/ariadne"), home=Path("/Users/alice"), user="alice", **kw)  # type: ignore[arg-type]


def test_scrub_install_home_and_other_users() -> None:
    s = _scrub()
    assert s.text("/opt/ariadne/runs/x") == "<ARIADNE>/runs/x"
    assert s.text("/Users/alice/work/repo") == "~/work/repo"
    assert s.text("see /Users/bob/x and /home/carol/y") == "see /Users/<USER>/x and /home/<USER>/y"
    assert s.text(r"C:\Users\dave\proj") == r"C:\Users\<USER>\proj"


def test_scrub_home_prefix_is_not_a_partial_match() -> None:
    s = br.Scrubber(root=Path("/opt/ariadne"), home=Path("/data/al"), user="")
    assert s.text("/data/al/x") == "~/x" and s.text("/data/alpha/x") == "/data/alpha/x"


def test_scrub_login_name_word_only() -> None:
    s = _scrub()
    assert s.text("user alice ran it") == "user <USER> ran it"
    assert s.text("malice aforethought") == "malice aforethought"
    assert br.Scrubber(root=Path("/o"), home=Path("/h"), user="ab").user == ""  # too short to scrub safely


def test_scrub_secrets_and_truncation() -> None:
    s = _scrub(value_chars=40)
    out = s.text(f"token {SECRET} " + "y" * 100)
    assert SECRET not in out and out.endswith("...") and len(out) == 40


def test_scrub_obj_recurses_keys_and_values() -> None:
    s = _scrub()
    out = s.obj({"/Users/alice/k": ["/opt/ariadne/a", 3, None, {"t": True}]})
    assert out == {"~/k": ["<ARIADNE>/a", 3, None, {"t": True}]}


def test_leftovers_counts() -> None:
    s = _scrub()
    assert s.leftovers("clean text") == {"secrets": 0, "home_paths": 0}
    left = s.leftovers(f"/Users/alice/x alice {SECRET}")
    assert left["secrets"] >= 1 and left["home_paths"] >= 2


def test_package_versions_known_and_missing() -> None:
    v = br.package_versions(["pytest", "definitely-not-installed-pkg-xyz"])
    assert v["pytest"] and v["definitely-not-installed-pkg-xyz"] is None


def test_env_names_never_values() -> None:
    env = {"ANTHROPIC_API_KEY": SECRET, "SIE_URL": "x", "PATH": "/bin", "VIRTUAL_ENV": "/v", "OTHER": "1"}
    assert br.env_names(["ANTHROPIC_", "SIE_"], env) == ["ANTHROPIC_API_KEY", "SIE_URL", "VIRTUAL_ENV"]


def test_last_events_tail_and_bad_lines(tmp_path: Path) -> None:
    d = _make_run(tmp_path)
    evs = br.last_events(d / "events.jsonl", 3)
    assert len(evs) == 3 and evs[-1]["event"] == "<unparsable line>" and evs[0]["i"] == 28
    assert br.last_events(d / "events.jsonl", 0) == [] and br.last_events(tmp_path / "nope", 5) == []


def test_run_section_latest_and_explicit(tmp_path: Path) -> None:
    _make_run(tmp_path, "old", ts=10)
    _make_run(tmp_path, "new", ts=5000)
    sec = br.run_section(None, tmp_path, 2)
    assert sec is not None and sec["name"] == "new" and len(sec["last_events"]) == 2
    assert "summary.json" in sec["files"] and sec["summary"]["spec"] == "s1"
    assert br.run_section(tmp_path / "old", tmp_path, 1)["name"] == "old"
    with pytest.raises(ValueError):
        br.run_section(tmp_path / "missing", tmp_path, 1)


def test_run_section_no_runs(tmp_path: Path) -> None:
    assert br.run_section(None, tmp_path / "nothing", 5) is None
    (tmp_path / "empty").mkdir()
    assert br.run_section(None, tmp_path / "empty", 5) is None


def test_config_section_masks_and_reports_errors(tmp_path: Path) -> None:
    ns = argparse.Namespace(config=None, set=[f"planner.api_key={SECRET}"])
    part, cfg = br.config_section(ns)
    assert cfg is not None and part["effective"]["planner"]["api_key"] == "[MASKED]"
    assert "planner.api_key" in part["masked_keys"]
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    part, cfg = br.config_section(argparse.Namespace(config=bad, set=None))
    assert cfg is None and "error" in part


def test_doctor_section_is_offline() -> None:
    d = br.doctor_section(argparse.Namespace(config=None, set=None, repo=None))
    names = {c["name"]: c["status"] for c in d["checks"]}
    assert names.get("sie") == "skip" and names.get("anthropic") == "skip"


def test_cli_json_with_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make_run(tmp_path / "runs")
    rc, out = _run(capsys, "--runs-dir", str(tmp_path / "runs"), "--events", "8", "--no-doctor",
                   "--note", f"it broke in {Path.home()}/clones with {SECRET}")
    data = json.loads(out)
    assert rc == 0 and data["run"]["name"] == "r1" and len(data["run"]["last_events"]) == 8
    assert data["redaction"] == {"secrets": 0, "home_paths": 0}
    assert SECRET not in out and str(Path.home()) not in out and "~/clones" in data["note"]
    assert "doctor" not in data and data["ariadne"]["version"]
    assert all(len(json.dumps(e)) < 2000 for e in data["run"]["last_events"])  # long values truncated


def test_cli_secret_in_run_events_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path / "runs", n_events=30)
    rc, out = _run(capsys, "--run", str(run), "--events", "30", "--no-doctor")
    assert rc == 0 and SECRET not in out and "[REDACTED]" in out


def test_cli_md_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make_run(tmp_path / "runs")
    dest = tmp_path / "out" / "bug.md"
    rc, out = _run(capsys, "--format", "md", "--out", str(dest), "--runs-dir", str(tmp_path / "runs"))
    summary = json.loads(out)
    text = dest.read_text()
    assert rc == 0 and summary["sent"] is False and summary["redaction"] == {"secrets": 0, "home_paths": 0}
    for heading in ("# Ariadne bug report", "## Environment", "### Packages", "## Config", "## Doctor (offline)",
                    "## Latest run", "### Last 20 event(s)", "## Redaction"):
        assert heading in text
    assert str(Path.home()) not in text


def test_cli_out_refuses_overwrite(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dest = tmp_path / "bug.json"
    dest.write_text("old")
    assert main(["bug-report", "--out", str(dest), "--no-run", "--no-doctor"]) == 2
    rc, _ = _run(capsys, "--out", str(dest), "--no-run", "--no-doctor", "--force")
    assert rc == 0 and json.loads(dest.read_text())["generated_by"] == "ariadne bug-report"


def test_cli_no_run_section(capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--no-run", "--no-doctor")
    data = json.loads(out)
    assert rc == 0 and "run" not in data and "packages" in data and "environment" in data


def test_cli_empty_runs_dir_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, out = _run(capsys, "--format", "md", "--runs-dir", str(tmp_path), "--no-doctor")
    assert rc == 0 and "No run directories found." in out


def test_cli_bad_events(tmp_path: Path) -> None:
    assert main(["bug-report", "--events", "-1", "--no-doctor", "--runs-dir", str(tmp_path)]) == 2


def test_cli_broken_config_still_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{oops")
    rc, out = _run(capsys, "--config", str(bad), "--no-run")
    data = json.loads(out)
    assert rc == 0 and "error" in data["config"] and data["doctor"]["ok"] is False


def test_doctor_crash_is_contained(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def boom(args: argparse.Namespace) -> dict:
        raise RuntimeError("doctor exploded")

    monkeypatch.setattr(br, "doctor_section", boom)
    rc, out = _run(capsys, "--no-run")
    assert rc == 0 and "doctor exploded" in json.loads(out)["doctor"]["error"]


def test_cli_out_refuses_run_directory_even_with_force(tmp_path: Path) -> None:
    run = _make_run(tmp_path / "runs")
    summary = run / "summary.json"
    before = summary.read_text()
    assert main(["bug-report", "--out", str(summary), "--no-run", "--no-doctor", "--force"]) == 2
    assert main(["bug-report", "--out", str(run / "bug.md"), "--no-run", "--no-doctor", "--force"]) == 2
    assert summary.read_text() == before and not (run / "bug.md").exists()


def test_truncation_never_grows_tiny_limits() -> None:
    assert len(_scrub(value_chars=2).text("abcdefghij")) <= 3


def test_md_event_fence_survives_backticks() -> None:
    rep = {"notice": "n", "ariadne": {"version": "1", "n_features": 0, "feature_errors": {}},
           "python": {"version": "3", "implementation": "C", "executable": "py", "prefix_is_venv": False},
           "platform": {"platform": "p", "machine": "m"}, "packages": {}, "environment": {"set_variables": []},
           "config": {"source": "c", "error": "e"}, "redaction": {"secrets": 0, "home_paths": 0},
           "run": {"name": "r", "path": "/p", "summary": {}, "files": [],
                   "last_events": [{"event": "x", "text": "```\n# injected"}]}}
    md = br.render_md(rep)
    assert "````jsonl" in md and md.count("````") == 2
