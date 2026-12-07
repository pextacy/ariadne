"""Tests for the export-csv feature (ariadne/features/csv_export.py); offline, tmp_path only."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import csv_export as ce

SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def _site(sid: str, path: str, line: int, *, risk: str = "low", status: str = "applied",
          snippet: str = "requests.get(url)") -> dict[str, Any]:
    return {"id": sid, "chunk_id": sid.split("#")[0], "path": path, "line": line, "snippet": snippet,
            "facts": {"usage_kind": "call", "owners": ["@team"]}, "confirmed_by": ["ast", "lexical"],
            "risk": risk, "risk_score": 0.25, "tags": ["pure-refactor", "touches-io"],
            "risk_source": "offline-heuristic", "status": status, "skip_reason": ""}


def _make_run(root: Path, *, plan: bool = True, report: bool = False) -> Path:
    run = root / "run"
    run.mkdir()
    sites = [
        _site("a.py::f::1#3", "a.py", 3),
        _site("b.py::g::1#7", "b.py", 7, risk="high", status="rolled_back",
              snippet=f'token = "{SECRET}"; requests.post(u)'),
        _site("c.py::<module>::1#1", "c.py", 1, risk="medium", status="skipped", snippet="=HYPERLINK(1)"),
    ]
    (run / "sites.json").write_text(json.dumps(sites))
    batches = [
        {"id": "b01", "risk": "low", "site_ids": ["a.py::f::1#3"], "status": "kept",
         "test_result": {"passed": True, "returncode": 0, "duration_s": 1.5, "summary": "3 passed",
                         "gate": "green", "gate_passed": True, "n_passed": 3, "n_failed": 0, "n_errors": 0,
                         "new_failures": []},
         "edits": [{"path": "a.py", "start_line": 3, "end_line": 3, "old_text": "requests.get(url)",
                    "new_text": "httpx.get(url)", "site_ids": ["a.py::f::1#3"], "rationale": "verb, swap"}],
         "notes": ""},
        {"id": "b02", "risk": "high", "site_ids": ["b.py::g::1#7"], "status": "rolled_back",
         "test_result": {"passed": False, "returncode": 1, "summary": "1 failed", "new_failures": ["t::x", "t::y"]},
         "edits": [{"path": "b.py", "start_line": 7, "end_line": 7, "old_text": f'token = "{SECRET}"\nx',
                    "new_text": "line1\nline2\nline3", "site_ids": ["b.py::g::1#7"], "rationale": "multi"}],
         "notes": "tests failed"},
        {"id": "b03", "risk": "medium", "site_ids": ["c.py::<module>::1#1"], "status": "skipped",
         "test_result": {}, "edits": [], "notes": "no edits"},
    ]
    doc = {"spec": {"id": "x"}, "batches": batches, "planner": "offline-rules"}
    if plan:
        (run / "plan.json").write_text(json.dumps(doc))
    if report:
        (run / "report.json").write_text(json.dumps(doc))
    return run


def _read(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter=delimiter))


def test_export_writes_three_tables_with_stable_columns(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    out = ce.export(run, tmp_path / "out")
    assert set(out["files"]) == {"sites", "batches", "edits"}
    for table in ce.TABLES:
        path = Path(out["files"][table]["path"])
        header = path.read_text().splitlines()[0].split(",")
        assert tuple(header) == ce.COLUMNS[table]
    sites = _read(tmp_path / "out" / "sites.csv")
    assert [s["batch_id"] for s in sites] == ["b01", "b02", "b03"]
    assert sites[0]["tags"] == "pure-refactor;touches-io"
    assert sites[0]["owners"] == "'@team" and sites[0]["usage_kind"] == "call"
    batches = _read(tmp_path / "out" / "batches.csv")
    assert batches[0]["tests_passed"] == "true" and batches[1]["tests_passed"] == "false"
    assert batches[2]["tests_passed"] == "" and batches[1]["new_failures"] == "t::x;t::y"
    assert out["files"]["edits"]["rows"] == 2


def test_multiline_and_quotes_roundtrip(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    ce.export(run, tmp_path / "out")
    edits = _read(tmp_path / "out" / "edits.csv")
    assert edits[1]["new_text"] == "line1\nline2\nline3"
    assert edits[1]["old_lines"] == "2" and edits[1]["new_lines"] == "3"
    assert edits[0]["rationale"] == "verb, swap"
    raw = (tmp_path / "out" / "edits.csv").read_bytes()
    assert b"\r\n" in raw  # RFC 4180 line endings for CSV


def test_secrets_are_redacted(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    ce.export(run, tmp_path / "out")
    for name in ("sites.csv", "edits.csv"):
        text = (tmp_path / "out" / name).read_text()
        assert SECRET not in text
        assert "[REDACTED]" in text


def test_formula_cells_are_neutralised(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    ce.export(run, tmp_path / "out")
    sites = _read(tmp_path / "out" / "sites.csv")
    assert sites[2]["snippet"] == "'=HYPERLINK(1)"
    off = ce.export(run, tmp_path / "raw", opts={"max_text": 0, "sanitize_formulas": False})
    assert _read(Path(off["files"]["sites"]["path"]))[2]["snippet"] == "=HYPERLINK(1)"


def test_filters_by_risk_and_status(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    risks, statuses = ce.parse_filters(["high,medium"], None)
    out = ce.export(run, tmp_path / "r", risks=risks, statuses=statuses)
    assert out["files"]["sites"]["rows"] == 2 and out["files"]["batches"]["rows"] == 2
    assert out["files"]["edits"]["rows"] == 1
    # "applied" is a site-only status: sites filtered, batches untouched
    risks, statuses = ce.parse_filters(None, ["applied"])
    out = ce.export(run, tmp_path / "s", risks=risks, statuses=statuses)
    assert out["files"]["sites"]["rows"] == 1 and out["files"]["batches"]["rows"] == 3
    # "rolled-back" matches both vocabularies (dash normalised)
    risks, statuses = ce.parse_filters(None, ["rolled-back"])
    out = ce.export(run, tmp_path / "t", risks=risks, statuses=statuses)
    assert out["files"]["sites"]["rows"] == 1 and out["files"]["batches"]["rows"] == 1
    assert out["filters"]["status"] == ["rolled_back"]


def test_bad_filter_values_rejected() -> None:
    with pytest.raises(ValueError, match="unknown risk"):
        ce.parse_filters(["critical"], None)
    with pytest.raises(ValueError, match="unknown status"):
        ce.parse_filters(None, ["done"])


def test_tsv_format_and_table_subset(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    out = ce.export(run, tmp_path / "out", fmt="tsv", tables=["sites"])
    assert list(out["files"]) == ["sites"]
    path = tmp_path / "out" / "sites.tsv"
    assert path.read_text().splitlines()[0].split("\t") == list(ce.COLUMNS["sites"])
    assert len(_read(path, "\t")) == 3
    with pytest.raises(ValueError, match="unknown format"):
        ce.export(run, tmp_path / "x", fmt="xlsx")


def test_truncation(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    ce.export(run, tmp_path / "out", opts={"max_text": 5, "sanitize_formulas": True})
    edits = _read(tmp_path / "out" / "edits.csv")
    assert edits[0]["old_text"].startswith("reque") and "[truncated" in edits[0]["old_text"]
    assert edits[0]["path"] == "a.py"  # non-text columns are never truncated


def test_report_json_fallback_and_missing_inputs(tmp_path: Path) -> None:
    run = _make_run(tmp_path, plan=False, report=True)
    out = ce.export(run, tmp_path / "out")
    assert out["files"]["batches"]["rows"] == 3
    assert any("report.json" in n for n in out["notes"])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="not an Ariadne run"):
        ce.load_run(empty)
    with pytest.raises(ValueError, match="not found"):
        ce.load_run(tmp_path / "nope")
    (empty / "sites.json").write_text("{bad")
    with pytest.raises(ValueError, match="not valid JSON"):
        ce.load_run(empty)


def test_sites_only_run(tmp_path: Path) -> None:
    run = _make_run(tmp_path, plan=False)
    out = ce.export(run, tmp_path / "out")
    assert out["files"]["sites"]["rows"] == 3 and out["files"]["edits"]["rows"] == 0
    assert _read(tmp_path / "out" / "sites.csv")[0]["batch_id"] == ""


def test_cli_writes_files_and_prints_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    rc = main(["export-csv", "--run", str(run), "--out-dir", str(tmp_path / "o"), "--filter-risk", "low"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["files"]["sites"]["rows"] == 1 and out["filters"]["risk"] == ["low"]
    assert (tmp_path / "o" / "batches.csv").is_file()


def test_cli_default_out_dir_and_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    assert main(["export-csv", "--run", str(run), "--tables", "edits"]) == 0
    capsys.readouterr()
    assert (run / "export" / "edits.csv").is_file() and not (run / "export" / "sites.csv").exists()
    assert main(["export-csv", "--run", str(run), "--stdout", "batches", "--format", "tsv"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out), delimiter="\t"))
    assert [r["id"] for r in rows] == ["b01", "b02", "b03"]


def test_cli_bad_input_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["export-csv", "--run", str(tmp_path / "missing")]) == 2
    run = _make_run(tmp_path)
    assert main(["export-csv", "--run", str(run), "--filter-status", "bogus"]) == 2
    assert main(["export-csv", "--run", str(run), "--tables", "people"]) == 2
    assert "error" in capsys.readouterr().err


def test_export_refuses_to_write_through_a_symlink(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    out, victim = tmp_path / "out", tmp_path / "victim.txt"
    out.mkdir()
    victim.write_text("keep")
    (out / "sites.csv").symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        ce.export(run, out)
    assert victim.read_text() == "keep"
