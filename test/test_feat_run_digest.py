"""Tests for the ``digest`` feature (ariadne/features/run_digest.py) and its shared run loader."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_digest as rd
from ariadne.features._run_digest_data import load_view, metrics, parse_test_counts


def _site(i: int, *, risk: str = "low", status: str = "skipped", tags: list[str] | None = None,
          reason: str = "") -> dict:
    return {"id": f"pkg/m{i}.py::f::1#{i}", "chunk_id": f"pkg/m{i}.py::f::1", "path": f"pkg/m{i}.py", "line": i,
            "snippet": "requests.get(url)", "risk": risk, "risk_score": 0.1 * i, "tags": tags or [],
            "status": status, "skip_reason": reason}


def make_run(root: Path, *, sites: list[dict] | None = None, dry_run: bool = False, rolled_back: bool = True,
             reason: str = "tests failed after batch: new failures: test_x") -> Path:
    run = root / "run1"
    run.mkdir(parents=True)
    sites = sites if sites is not None else [
        _site(1, status="applied"), _site(2, risk="high", tags=["touches-auth"], reason="needs review"),
        _site(3, risk="medium", status="rolled_back")]
    batches = [{"id": "b01", "risk": "low", "site_ids": [sites[0]["id"]], "edits": [], "status": "kept",
                "test_result": {"passed": True, "summary": "10 passed, 1 skipped in 0.5s"}}]
    if rolled_back:
        batches.append({"id": "b02", "risk": "medium", "site_ids": [sites[-1]["id"]], "edits": [],
                        "status": "rolled_back", "test_result": {"passed": False, "summary": "1 failed, 9 passed"}})
    plan = {"spec": {"id": "a-to-b", "title": "Move from a to b", "description": "", "source_api": ["a.get"],
                     "target_api": ["b.get"]}, "batches": batches, "planner": "offline-rules"}
    (run / "plan.json").write_text(json.dumps(plan))
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({
        "spec": "a-to-b", "dry_run": dry_run, "planner": "offline-rules", "sie_mode": "offline", "total_s": 3.2,
        "eval": {"sites": {"recall": 0.9}, "retrieval": {"recall": 0.95}}}))
    events = [{"ts": 1.0, "event": "pipeline.start", "dry_run": dry_run},
              {"ts": 2.0, "event": "act.tests", "passed": True, "summary": "10 passed"},
              {"ts": 3.0, "event": "act.tests", "passed": False, "summary": "1 failed, 9 passed"},
              {"ts": 3.1, "event": "act.batch.rolled_back", "batch": "b02", "reason": reason}]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\nnot json\n")
    return run


def test_metrics_from_fake_run(tmp_path: Path) -> None:
    m = metrics(load_view(make_run(tmp_path)), top=2)
    assert m["sites"]["total"] == 3 and m["sites"]["migrated"] == 1 and m["sites"]["residue"] == 2
    assert m["batches"] == {"kept": 1, "rolled_back": 1, "skipped": 0, "pending": 0}
    assert m["recall"] == {"sites": 0.9, "retrieval": 0.95}
    assert m["tests"]["final"]["source"] == "batch b01" and m["tests"]["final"]["passed"] is True
    assert m["tests"]["runs"] == 2 and m["tests"]["failed"] == 1
    assert m["rollbacks"][0]["reason"].startswith("tests failed")
    assert m["top_risks"][0]["risk"] == "high" and len(m["top_risks"]) == 2


def test_parse_test_counts() -> None:
    assert parse_test_counts("1 failed, 199 passed, 24 skipped, 2 errors in 3s") == \
        {"failed": 1, "passed": 199, "skipped": 24, "errors": 2}
    assert parse_test_counts("") == {}


@pytest.mark.parametrize("style,bold,bullet", [("plain", "Sites:", "  - "), ("slack", "*Sites*:", "• "),
                                               ("markdown", "**Sites**:", "- ")])
def test_styles(tmp_path: Path, style: str, bold: str, bullet: str) -> None:
    out = rd.build(load_view(make_run(tmp_path)), style=style, top=3, max_chars=4000, links={"report": "{R}"})
    text = out["text"]
    assert bold in text and f"\n{bullet}" in text
    assert "1/3 sites migrated" in text and "tests green" in text
    assert "report: {R}" in text and not out["truncated"]


def test_slack_escapes_and_links(tmp_path: Path) -> None:
    run = make_run(tmp_path, reason="a <b> & c")
    text = rd.build(load_view(run), style="slack", top=3, max_chars=4000,
                    links={"pr": "https://git.example/pr/1"})["text"]
    assert "a &lt;b&gt; &amp; c" in text and "<https://git.example/pr/1|pr>" in text
    md = rd.build(load_view(run), style="markdown", top=3, max_chars=4000,
                  links={"pr": "https://git.example/pr/1"})["text"]
    assert "[pr](https://git.example/pr/1)" in md


def test_max_chars_trims_then_cuts(tmp_path: Path) -> None:
    view = load_view(make_run(tmp_path))
    full = rd.build(view, style="plain", top=3, max_chars=4000, links={})
    small = rd.build(view, style="plain", top=3, max_chars=200, links={})
    assert small["chars"] <= 200 and small["truncated"] and len(full["text"]) > 200
    assert small["text"].startswith("Ariadne: Move from a to b")
    tiny = rd.build(view, style="plain", top=3, max_chars=80, links={})
    assert tiny["chars"] <= 80 and tiny["text"].endswith("...\n")
    with pytest.raises(ValueError):
        rd.build(view, style="plain", top=3, max_chars=10, links={})


def test_dry_run_headline_and_no_rollbacks(tmp_path: Path) -> None:
    sites = [_site(1, status="pending"), _site(2, status="pending")]
    text = rd.build(load_view(make_run(tmp_path, sites=sites, dry_run=True, rolled_back=False)),
                    style="plain", top=3, max_chars=4000, links={})["text"]
    assert "plan only (dry run)" in text and "Rollbacks" not in text


def test_parse_links_validation() -> None:
    links = rd.parse_links({"report": "{REPORT_URL}"}, ["pr=https://x.example/1"])
    assert links == {"report": "{REPORT_URL}", "pr": "https://x.example/1"}
    for bad in ("pr", "pr=ftp://x", "pr=https://x y", "=https://x"):
        with pytest.raises(ValueError):
            rd.parse_links({}, [bad])


def test_load_view_rejects_non_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_view(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        load_view(tmp_path / "empty")


def test_cli_text_json_and_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert main(["digest", "--run", str(run), "--style", "slack"]) == 0
    assert capsys.readouterr().out.startswith("*Ariadne: Move from a to b*")
    assert main(["digest", "--run", str(run), "--json", "--link", "report=https://ci.example/1"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["allowed"] is True and "https://ci.example/1" in data["text"] and data["metrics"]["spec"] == "a-to-b"
    out = tmp_path / "o" / "digest.txt"
    assert main(["digest", "--run", str(run), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == str(out.resolve()) and out.read_text()
    assert main(["digest", "--run", str(run), "--out", str(run / "plan.json")]) == 2


def test_cli_secret_is_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    run = make_run(tmp_path, reason=f"token {secret} leaked")
    assert main(["digest", "--run", str(run)]) == 0
    out = capsys.readouterr().out
    assert secret not in out and "[REDACTED]" in out


def test_cli_guard_block_exits_1_without_text(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    import ariadne.features.pr_body as pr_body

    monkeypatch.setattr(pr_body, "screen", lambda cfg, text: {"allowed": False, "subject": text,
                                                             "reasons": ["flagged"], "policy": "offline"})
    out_file = tmp_path / "d.txt"
    assert main(["digest", "--run", str(make_run(tmp_path)), "--out", str(out_file)]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["allowed"] is False and "subject" not in data["guard"] and not out_file.exists()


def test_malformed_counts_tags_and_non_finite_numbers(tmp_path: Path) -> None:
    run = tmp_path / "run1"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({
        "site_status": {"applied": "3", "skipped": "lots", "failed": float("nan"), "pending": 2.0},
        "batches": {"kept": "x", "rolled_back": float("inf"), "skipped": 1},
        "total_s": float("nan"), "eval": {"sites": {"recall": float("inf")}}}))
    m = metrics(load_view(run))
    assert m["sites"]["status"] == {"applied": 3, "rolled_back": 0, "skipped": 0, "failed": 0, "pending": 2}
    assert m["batches"] == {"kept": 0, "rolled_back": 0, "skipped": 1, "pending": 0}
    assert m["total_s"] is None and m["recall"]["sites"] is None
    sites = [_site(1, risk="high"), _site(2, risk="medium"), _site(3)]
    sites[0]["tags"], sites[1]["tags"], sites[2]["tags"] = "touches-auth", 7, ["a", 1]
    sites[0]["risk_score"] = float("nan")
    top = metrics(load_view(make_run(tmp_path / "other", sites=sites)), top=3)["top_risks"]
    assert [t["tags"] for t in top] == [["touches-auth"], [], ["a", "1"]] and top[0]["score"] is None
