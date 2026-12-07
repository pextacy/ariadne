"""Tests for the ``plan-check`` feature (ariadne/features/plan_validate.py). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import plan_validate
from ariadne.features._plan_validate_edits import load_snapshot_overlay

CLIENT = "import requests\n\n\ndef fetch(u):\n    return requests.get(u)\n"
SETUP = 'deps = [\n    "requests",\n]\n'


def _site(sid: str, path: str, line: int, risk: str = "low") -> dict[str, Any]:
    return {"id": sid, "chunk_id": f"{path}::f::1", "path": path, "line": line, "snippet": "", "risk": risk}


def _edit(path: str, start: int, end: int, old: str, new: str, sites: list[str] | None = None) -> dict[str, Any]:
    return {"path": path, "start_line": start, "end_line": end, "old_text": old, "new_text": new,
            "site_ids": sites if sites is not None else []}


def _batch(bid: str, risk: str, site_ids: list[str], edits: list[dict[str, Any]], status: str = "pending") -> dict[str, Any]:
    return {"id": bid, "risk": risk, "site_ids": site_ids, "edits": edits, "status": status, "test_result": {}, "notes": ""}


def _repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "client.py").write_text(CLIENT)
    (repo / "setup.cfg").write_text(SETUP)
    return repo


SITES = [_site("s-imp", "pkg/client.py", 1), _site("s-get", "pkg/client.py", 5, "medium"),
         _site("s-dep", "setup.cfg", 2)]


def _good_batches() -> list[dict[str, Any]]:
    return [
        _batch("b01", "low", ["s-dep"], [_edit("setup.cfg", 2, 2, '    "requests",', '    "requests",\n    "httpx",', ["s-dep"])]),
        _batch("b02", "medium", ["s-imp", "s-get"], [
            _edit("pkg/client.py", 1, 1, "import requests", "import httpx", ["s-imp"]),
            _edit("pkg/client.py", 5, 5, "    return requests.get(u)", "    return httpx.get(u)", ["s-get"]),
        ]),
    ]


def _run_dir(tmp: Path, repo: Path, batches: list[dict[str, Any]], sites: list[dict[str, Any]] | None = None) -> Path:
    run = tmp / "run"
    run.mkdir()
    plan = {"spec": {"id": "x", "title": "t", "description": "", "source_api": [], "target_api": []},
            "batches": batches, "planner": "test", "notes": ""}
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "sites.json").write_text(json.dumps(SITES if sites is None else sites))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def _check(repo: Path, batches: list[dict[str, Any]], sites: list[dict[str, Any]] | None = SITES, **kw: Any) -> dict[str, Any]:
    by_id = None if sites is None else {s["id"]: s for s in sites}
    return plan_validate.validate({"batches": batches}, repo, sites=by_id, **kw)


def _codes(report: dict[str, Any], severity: str | None = None) -> set[str]:
    return {f["code"] for f in report["findings"] if severity is None or f["severity"] == severity}


def test_clean_plan_has_no_errors(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    report = _check(repo, _good_batches())
    assert report["ok"] is True
    assert report["counts"]["error"] == 0 and report["counts"]["warning"] == 0
    assert report["line_model"] == "base"
    assert report["n_files"] == 2 and all(b["landed"] for b in report["batches"])
    assert (repo / "pkg" / "client.py").read_text() == CLIENT  # never writes


def test_old_text_drift_reports_where_text_moved(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    batches = [_batch("b01", "low", ["s-get"], [_edit("pkg/client.py", 4, 4, "    return requests.get(u)", "x", ["s-get"])])]
    report = _check(repo, batches)
    [f] = [f for f in report["findings"] if f["code"] == "old-text-mismatch"]
    assert f["severity"] == "error" and f["found_at"] == ["5-5"] and f["batch"] == "b01" and f["edit"] == 0
    assert f["found"] == "def fetch(u):"
    assert report["ok"] is False


def test_overlap_bad_range_and_noop(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    batches = [_batch("b01", "low", ["s-imp"], [
        _edit("pkg/client.py", 1, 1, "import requests", "import httpx", ["s-imp"]),
        _edit("./pkg/client.py", 1, 2, "import requests\n", "import httpx\n", ["s-imp"]),
        _edit("setup.cfg", 9, 9, "x", "y", ["s-imp"]),
        _edit("pkg/client.py", 5, 5, "    return requests.get(u)", "    return requests.get(u)", ["s-imp"]),
    ])]
    report = _check(repo, batches)
    assert {"overlap", "bad-range"} <= _codes(report, "error")
    assert "noop-edit" in _codes(report, "warning")
    assert "edit-site-outside-batch" not in _codes(report)


def test_paths_outside_repo_and_missing_files(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (tmp_path / "outside.py").write_text("x = 1\n")
    batches = [_batch("b01", "low", ["s-imp"], [
        _edit("../outside.py", 1, 1, "x = 1", "x = 2", ["s-imp"]),
        _edit(str(tmp_path / "outside.py"), 1, 1, "x = 1", "x = 2", ["s-imp"]),
        _edit(".git/config", 1, 0, "", "evil", ["s-imp"]),
        _edit("pkg/gone.py", 1, 1, "a", "b", ["s-imp"]),
        _edit("pkg/new.py", 1, 0, "", "import httpx\n", ["s-imp"]),  # creation is fine
    ])]
    report = _check(repo, batches)
    outside = [f for f in report["findings"] if f["code"] == "edit-outside-repo"]
    assert len(outside) == 3
    missing = [f for f in report["findings"] if f["code"] == "missing-file"]
    assert [f["path"] for f in missing] == ["pkg/gone.py"]


def test_python_syntax_error_and_preexisting(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "pkg" / "broken.py").write_text("def f(:\n    pass\n")
    batches = [_batch("b01", "low", ["s-imp"], [
        _edit("pkg/client.py", 5, 5, "    return requests.get(u)", "    return httpx.get(u", ["s-imp"]),
        _edit("pkg/broken.py", 2, 2, "    pass", "    return 1", ["s-imp"]),
    ])]
    report = _check(repo, batches)
    [err] = [f for f in report["findings"] if f["code"] == "syntax-error"]
    assert err["path"] == "pkg/client.py" and err["severity"] == "error"
    assert "syntax-preexisting" in _codes(report, "warning")


def test_sites_empty_batches_and_risk_order(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    sites = SITES + [_site("s-far", "pkg/client.py", 99), _site("s-nofile", "pkg/nope.py", 1)]
    batches = [
        _batch("b01", "high", ["s-get"], []),
        _batch("b02", "low", ["ghost", "s-far", "s-nofile"], [_edit("pkg/client.py", 1, 1, "import requests", "import httpx", ["ghost2"])]),
        _batch("b03", "low", [], []),
        _batch("b02", "medium", ["s-get"], [], status="weird"),
    ]
    report = _check(repo, batches, sites)
    errors, warnings = _codes(report, "error"), _codes(report, "warning")
    assert {"unknown-site", "empty-batch", "duplicate-site", "duplicate-batch-id", "invalid-status",
            "site-file-missing"} <= errors
    assert {"risk-order", "site-line-out-of-range"} <= warnings
    unknown = {f["site"] for f in report["findings"] if f["code"] == "unknown-site"}
    assert unknown == {"ghost", "ghost2"}
    strict = _check(repo, batches, sites, options={"risk_order_severity": "error"})
    assert "risk-order" in _codes(strict, "error")


def test_risk_understated_and_invalid_risk(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    batches = _good_batches()
    batches[1]["risk"] = "low"
    batches.append(_batch("b03", "critical", ["s-dep"], []))
    report = _check(repo, batches)
    assert "batch-risk-understated" in _codes(report, "warning")
    assert "invalid-risk" in _codes(report, "error")


def test_sequential_vs_base_line_model(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    # b02 is planned against the file as b01 (kept) left it: the import moved to line 2.
    batches = [
        _batch("b01", "low", ["s-imp"], [_edit("pkg/client.py", 1, 0, "", "# header", ["s-imp"])], status="kept"),
        _batch("b02", "low", ["s-get"], [_edit("pkg/client.py", 2, 2, "import requests", "import httpx", ["s-get"])],
               status="kept"),
    ]
    seq = _check(repo, batches)
    assert seq["line_model"] == "sequential" and seq["ok"] is True
    base = _check(repo, batches, line_model="base")
    assert "old-text-mismatch" in _codes(base, "error")
    # rolled-back batches do not land: the next batch is checked against the old content
    batches[0]["status"] = "rolled_back"
    rolled = _check(repo, batches)
    assert "old-text-mismatch" in _codes(rolled, "error")
    assert rolled["batches"][0]["landed"] is False


def test_cross_batch_overlap_is_info_in_base_model(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "m.py").write_text("x = 1\ny = 2\n")
    batches = [
        _batch("b01", "low", ["s1"], [_edit("m.py", 2, 2, "y = 2", "y = 3", ["s1"])]),
        _batch("b02", "low", ["s2"], [_edit("m.py", 2, 2, "y = 2", "y = 4", ["s2"])]),
    ]
    report = _check(repo, batches, sites=None, line_model="base")
    assert report["ok"] is True
    [f] = [f for f in report["findings"] if f["code"] == "cross-batch-overlap"]
    assert f["severity"] == "info" and f["batch"] == "b02" and f["other_batch"] == "b01"


def test_combined_break_is_reported_as_cumulative(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "m.py").write_text("def f(): pass\n")
    batches = [  # each alone parses; together the decorator lands on an assignment
        _batch("b01", "low", ["s1"], [_edit("m.py", 1, 0, "", "@dec", ["s1"])]),
        _batch("b02", "low", ["s2"], [_edit("m.py", 1, 1, "def f(): pass", "x = 1", ["s2"])]),
    ]
    report = _check(repo, batches, sites=None, line_model="base")
    assert _codes(report, "error") == {"cumulative-syntax-error"}


def test_malformed_edits_and_bad_plan(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    batches = [_batch("b01", "low", ["s-imp"], [{"path": "pkg/client.py", "start_line": "1"}, "nope"])]
    report = _check(repo, batches)
    assert [f["edit"] for f in report["findings"] if f["code"] == "malformed-edit"] == [0, 1]
    with pytest.raises(ValueError):
        plan_validate.validate({"no": "batches"}, repo)
    with pytest.raises(ValueError):
        plan_validate.validate({"batches": []}, repo, options={"risk_order_severity": "fatal"})


def test_crlf_and_non_utf8_files(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "w.py").write_bytes(b"import requests\r\nx = 1\r\n")
    (repo / "bin.py").write_bytes(b"\xff\xfe\x00junk\n")
    batches = [_batch("b01", "low", ["s"], [_edit("w.py", 1, 1, "import requests", "import httpx", ["s"]),
                                            _edit("bin.py", 1, 1, "junk", "x", ["s"])])]
    report = _check(repo, batches, sites=None)
    assert _codes(report, "error") == {"not-utf8"}


def test_secrets_in_snippets_are_redacted(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    token = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    (repo / "conf.py").write_text(f'TOKEN = "{token}"\n')
    batches = [_batch("b01", "low", ["s"], [_edit("conf.py", 1, 1, "TOKEN = 'other'", "x = 1", ["s"])])]
    report = _check(repo, batches, sites=None)
    assert "old-text-mismatch" in _codes(report)
    assert token not in json.dumps(report)


def test_snapshot_overlay_uses_earliest_copy(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    run = _run_dir(tmp_path, repo, _good_batches())
    for name, content in (("s001", "import requests\n"), ("s002", "import httpx\n")):
        files = run / "snapshots" / name / "files" / "pkg"
        files.mkdir(parents=True)
        (files / "client.py").write_text(content)
        (run / "snapshots" / name / "manifest.json").write_text(
            json.dumps({"existing": ["pkg/client.py"], "missing": ["pkg/new.py"], "new_dirs": []}))
    overlay = load_snapshot_overlay(run)
    assert overlay["pkg/client.py"] == run / "snapshots" / "s001" / "files" / "pkg" / "client.py"
    assert overlay["pkg/new.py"] is None
    assert load_snapshot_overlay(tmp_path / "nowhere") == {}


def test_cli_run_dir_ok_and_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    run = _run_dir(tmp_path, repo, _good_batches())
    out = tmp_path / "out" / "check.json"
    assert main(["plan-check", "--run", str(run), "--out", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True and report["repo"] == str(repo.resolve())
    assert json.loads(out.read_text())["counts"] == report["counts"]


def test_cli_errors_exit_1_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    batches = _good_batches()
    batches[1]["edits"][0]["old_text"] = "import urllib"
    run = _run_dir(tmp_path, repo, batches)
    assert main(["plan-check", "--plan", str(run / "plan.json"), "--sites", str(run / "sites.json"),
                 "--repo", str(repo), "--max-findings", "1"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["counts"]["error"] == 1 and len(report["findings"]) == 1
    batches = _good_batches()
    batches.append(_batch("b03", "low", ["s-extra"], []))  # risk-order warning + pending batch without edits
    (run / "plan.json").write_text(json.dumps({"batches": batches}))
    (run / "sites.json").write_text(json.dumps(SITES + [_site("s-extra", "setup.cfg", 1)]))
    assert main(["plan-check", "--run", str(run)]) == 0
    capsys.readouterr()
    assert main(["plan-check", "--run", str(run), "--strict"]) == 1


def test_cli_bad_input_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan-check", "--run", str(tmp_path / "missing")]) == 2
    assert main(["plan-check", "--plan", str(tmp_path / "p.json"), "--repo", str(tmp_path)]) == 2
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan.json").write_text("{not json")
    assert main(["plan-check", "--run", str(run), "--repo", str(tmp_path)]) == 2
    (run / "plan.json").write_text(json.dumps({"batches": []}))
    assert main(["plan-check", "--run", str(run)]) == 2  # no repo known
    err = capsys.readouterr().err
    assert "plan-check: error" in err


def test_snapshot_overlay_ignores_paths_escaping_the_snapshot(tmp_path: Path) -> None:
    # regression: a crafted manifest could point the overlay at any file via ".." or an absolute path
    snap = tmp_path / "run" / "snapshots" / "s001"
    (snap / "files").mkdir(parents=True)
    (snap / "manifest.json").write_text(json.dumps({"existing": ["../../../../etc/passwd", "/etc/hosts", "ok.py"]}))
    assert list(load_snapshot_overlay(tmp_path / "run")) == ["ok.py"]


def test_cli_out_refuses_to_overwrite_the_plan(tmp_path: Path) -> None:
    # regression: --out RUN/plan.json replaced the plan being checked with the report
    repo = _repo(tmp_path)
    run = _run_dir(tmp_path, repo, _good_batches())
    before = (run / "plan.json").read_text()
    assert main(["plan-check", "--run", str(run), "--out", str(run / "plan.json")]) == 2
    assert main(["plan-check", "--run", str(run), "--out", str(run / "report.json")]) == 2
    assert (run / "plan.json").read_text() == before and not (run / "report.json").exists()


def test_non_object_summary_is_bad_input(tmp_path: Path) -> None:
    # regression: a summary.json holding a list crashed with AttributeError instead of exit 2
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps({"batches": []}))
    (run / "summary.json").write_text("[]")
    assert main(["plan-check", "--run", str(run)]) == 2
