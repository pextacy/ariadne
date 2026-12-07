"""Tests for the ``gh-annotations`` command (ariadne/features/gh_annotations.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import gh_annotations as gh
from ariadne.features._codequality_export_findings import Finding

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "Replace requests with httpx.",
        "source_api": ["requests.get"], "target_api": ["httpx.get"]}


def _site(path: str, line: int, risk: str, snippet: str = "requests.get(u)") -> dict[str, Any]:
    return {"id": f"{path}::f::1#{line}", "chunk_id": f"{path}::f::1", "path": path, "line": line,
            "snippet": snippet, "facts": {"api": "requests.get", "usage_kind": "call"}, "confirmed_by": ["ast"],
            "risk": risk, "risk_score": 0.5, "tags": [], "risk_source": "offline-heuristic",
            "status": "skipped", "skip_reason": ""}


def _run(tmp_path: Path, sites: list[dict[str, Any]]) -> Path:
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": [], "planner": "offline-rules"}))
    return run


def _finding(path: str = "a.py", line: int = 1, risk: str = "medium", message: str = "m") -> Finding:
    return Finding(path, line, "requests.get", "requests.get(u)", risk, "call", "skipped", message,
                   "ariadne/requests.get", "sites")


def test_escaping_of_data_and_properties() -> None:
    assert gh.escape_data("50% done\r\nnext") == "50%25 done%0D%0Anext"
    assert gh.escape_property("a:b,c%\n") == "a%3Ab%2Cc%25%0A"
    line = gh.command("warning", "x::y\nz", file="dir,1/a:b.py", line=3, title="T: 1, 2")
    assert line == "::warning file=dir%2C1/a%3Ab.py,line=3,title=T%3A 1%2C 2::x::y%0Az"


def test_command_without_properties_and_bad_level() -> None:
    assert gh.command("notice", "hi") == "::notice::hi"
    with pytest.raises(ValueError):
        gh.command("fatal", "x")


def test_levels_from_risk_and_ordering() -> None:
    fs = [_finding("b.py", 2, "low"), _finding("a.py", 9, "high"), _finding("a.py", 3, "medium")]
    kept, omitted = gh.build_annotations(fs, dict(gh.DEFAULTS), limit=10)
    assert [a["level"] for a in kept] == ["error", "warning", "notice"]
    assert omitted == {}
    assert kept[0]["title"] == "Ariadne: requests.get (high risk)"


def test_limit_per_level_counts_omitted() -> None:
    fs = [_finding(line=i, risk="high") for i in range(1, 6)] + [_finding(line=1, risk="low")]
    kept, omitted = gh.build_annotations(fs, dict(gh.DEFAULTS), limit=2)
    assert sum(a["level"] == "error" for a in kept) == 2
    assert omitted == {"error": 3}
    unlimited, none = gh.build_annotations(fs, dict(gh.DEFAULTS), limit=0)
    assert len(unlimited) == 6 and none == {}
    with pytest.raises(ValueError):
        gh.build_annotations(fs, dict(gh.DEFAULTS), limit=-1)


def test_injection_attempt_stays_in_one_command() -> None:
    fs = [_finding(message="bad\n::error file=x.py::pwned")]
    lines = gh.render_commands(gh.build_annotations(fs, dict(gh.DEFAULTS), limit=10)[0])
    assert len(lines) == 1 and "\n" not in lines[0]
    assert lines[0].count("::warning") == 1


def test_summary_markdown_table() -> None:
    fs = [_finding("a|b.py", 3, "high", "msg | with pipe"), _finding("c.py", 1, "low")]
    kept, omitted = gh.build_annotations(fs, dict(gh.DEFAULTS), limit=1)
    md = gh.render_summary(kept, {"error": 1}, {"source": "sites", "spec": "s1"}, 50)
    assert md.startswith("### Ariadne migration sites: `s1`")
    assert "| error | 1 | 1 |" in md
    assert "a\\|b.py:3" in md and "msg \\| with pipe" in md
    assert "Omitted by the per-level limit: 1 error." in md
    assert "No findings." in gh.render_summary([], {}, {"source": "residue"}, 50)


def test_cli_prints_commands_and_appends_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run(tmp_path, [_site("pkg/a.py", 4, "high"), _site("pkg/b.py", 2, "low")])
    summary = tmp_path / "step_summary.md"
    summary.write_text("previous\n")
    assert main(["gh-annotations", "--run", str(run), "--summary", str(summary)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("::error file=pkg/a.py,line=4,title=Ariadne%3A requests.get (high risk)::")
    assert out[1].startswith("::notice file=pkg/b.py,line=2,")
    text = summary.read_text()
    assert text.startswith("previous\n### Ariadne migration sites")


def test_cli_check_limit_and_prefix(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run(tmp_path, [_site("a.py", i, "high") for i in range(1, 4)])
    assert main(["gh-annotations", "--run", str(run), "--limit", "1", "--check", "--path-prefix", "sub/"]) == 1
    captured = capsys.readouterr()
    assert captured.out.count("::error") == 1 and "file=sub/a.py" in captured.out
    assert "omitted" in captured.err
    clean = _run(tmp_path / "x", [_site("a.py", 1, "low")])
    assert main(["gh-annotations", "--run", str(clean), "--check"]) == 0


def test_cli_residue_source_and_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "m.py").write_text("import requests\nrequests.get('u')\n")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    assert main(["gh-annotations", "--repo", str(repo), "--spec", str(spec), "--limit", "0"]) == 0
    out = capsys.readouterr().out
    assert "file=m.py,line=2,title=Ariadne%3A requests.get (high risk)" in out
    assert "residue" in out
    assert main(["gh-annotations"]) == 2
    assert main(["gh-annotations", "--run", str(tmp_path / "missing")]) == 2
