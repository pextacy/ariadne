"""Tests for ariadne.features.run_compare (``ariadne compare``). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import run_compare as rc
from ariadne.features._run_compare_load import load_run, parse_diff

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"
OPTS = dict(rc.DEFAULTS)

DIFF_A = """diff --git a/pyproject.toml b/pyproject.toml
index f7c5273..607e5e3 100644
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -12,6 +12,7 @@
 dependencies = [
     "requests>=2.22.0",
+    "httpx>=0.27",
 ]
diff --git a/pkg/api.py b/pkg/api.py
index 1111111..2222222 100644
--- a/pkg/api.py
+++ b/pkg/api.py
@@ -1,2 +1,2 @@
-import requests
+import httpx
"""

DIFF_B = """diff --git a/pyproject.toml b/pyproject.toml
index aaaaaaa..bbbbbbb 100644
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -12,6 +12,7 @@
 dependencies = [
     "requests>=2.22.0",
+    "httpx>=0.27",
 ]
diff --git a/pkg/api.py b/pkg/api.py
index 1111111..3333333 100644
--- a/pkg/api.py
+++ b/pkg/api.py
@@ -1,3 +1,3 @@
-import requests
-s = requests.Session()
+import httpx
+s = httpx.Client()
diff --git a/pkg/new.py b/pkg/new.py
new file mode 100644
index 0000000..4444444
--- /dev/null
+++ b/pkg/new.py
@@ -0,0 +1 @@
+x = 1
"""


def _site(sid: str, *, status: str = "skipped", risk: str = "medium", reason: str = "") -> dict[str, Any]:
    path, line = sid.split("#")
    return {"id": sid, "chunk_id": path, "path": path.split("::")[0], "line": int(line), "snippet": "x",
            "risk": risk, "tags": ["pure-refactor"], "status": status, "skip_reason": reason}


def _batch(bid: str, status: str, sites: list[str], passed: bool | None = None) -> dict[str, Any]:
    tr = {} if passed is None else {"passed": passed, "n_failed": 0 if passed else 2}
    return {"id": bid, "risk": "low", "site_ids": sites, "edits": [], "status": status, "test_result": tr}


def _make_run(root: Path, name: str, *, recall: float, precision: float, batches: list[dict[str, Any]],
              sites: list[dict[str, Any]], timings: dict[str, float], sie_mode: str = "offline",
              planner: str = "offline-rules", diff: str | None = None, dry_run: bool = False,
              summary: bool = True) -> Path:
    run = root / name
    run.mkdir()
    ev = {"retrieval": {"recall": recall, "precision": precision},
          "sites": {"recall": recall, "precision": precision}, "ground_truth": {"n_sites": 3}}
    (run / "eval.json").write_text(json.dumps(ev))
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "plan.json").write_text(json.dumps({"spec": {"id": "demo"}, "batches": batches, "planner": planner}))
    if summary:
        (run / "summary.json").write_text(json.dumps({
            "spec": "demo", "repo": "/repo", "dry_run": dry_run, "sie_mode": sie_mode, "planner": planner,
            "timings": timings, "total_s": sum(timings.values()),
            "sie_usage": {"encode": {"mode": sie_mode}, "classify": {"mode": "unused"}},
            "planner_usage": {"model": planner}}))
    events = [{"ts": 1.0, "event": "pipeline.start", "spec": "demo", "repo": "/repo", "dry_run": dry_run},
              {"ts": 1.0, "event": "sie.mode", "mode": sie_mode}]
    events += [{"ts": 2.0, "event": "pipeline.stage", "stage": k, "seconds": v} for k, v in timings.items()]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\nnot json\n")
    if diff is not None:
        (run / "diff.patch").write_text(diff)
    return run


S1, S2, S3, S4 = "a.py::f::1#2", "a.py::g::5#6", "b.py::h::1#3", "c.py::k::1#1"


def _pair(tmp_path: Path, **b_overrides: Any) -> tuple[Path, Path]:
    a = _make_run(tmp_path, "A", recall=1.0, precision=0.9,
                  batches=[_batch("b01", "kept", [S1], True), _batch("b02", "rolled_back", [S2], False),
                           _batch("b03", "skipped", [S3])],
                  sites=[_site(S1, status="applied", risk="low"), _site(S2, status="rolled_back"), _site(S3)],
                  timings={"index": 1.0, "act": 10.0}, diff=DIFF_A)
    b_kwargs: dict[str, Any] = dict(
        recall=0.9, precision=0.95,
        batches=[_batch("b01", "kept", [S1], True), _batch("b02", "rolled_back", [S2, S4], False),
                 _batch("b03", "rolled_back", [S3], False)],
        sites=[_site(S1, status="applied", risk="low"), _site(S2, status="rolled_back", risk="high"),
               _site(S4, reason=f"token {FAKE_KEY} leaked")],
        timings={"index": 2.0, "act": 5.0, "report": 0.5}, sie_mode="live", diff=DIFF_B)
    b_kwargs.update(b_overrides)
    return a, _make_run(tmp_path, "B", **b_kwargs)


def test_parse_diff_file_level() -> None:
    files = parse_diff(DIFF_B)
    assert list(files) == ["pyproject.toml", "pkg/api.py", "pkg/new.py"]
    assert files["pkg/api.py"]["added"] == 2 and files["pkg/api.py"]["removed"] == 2
    assert files["pkg/new.py"]["status"] == "added" and files["pkg/new.py"]["hunks"] == 1
    # same edit in both runs -> same digest, even though the index (blob) line differs
    assert parse_diff(DIFF_A)["pyproject.toml"]["digest"] == files["pyproject.toml"]["digest"]
    assert parse_diff("") == {}


def test_full_comparison_sections(tmp_path: Path) -> None:
    a, b = _pair(tmp_path)
    r = rc.compare_runs(a, b, OPTS)
    assert r["verdict"] == "regressed"
    assert any("retrieval recall dropped" in x for x in r["regressions"])
    assert any("rolled-back batches 1 -> 2" in x for x in r["regressions"])
    assert any("precision rose" in x for x in r["improvements"])
    assert r["metrics"]["groups"]["sites"]["recall"] == {"a": 1.0, "b": 0.9, "delta": -0.1}
    assert {"sie_mode", "sie.encode"} <= set(r["modes"]["differences"])
    s = r["sites"]
    assert (s["n_added"], s["n_removed"], s["n_changed"], s["n_unchanged"]) == (1, 1, 1, 1)
    assert s["changed"][0]["changes"] == {"risk": ["medium", "high"]}
    assert s["by_status"]["skipped"] == {"a": 1, "b": 1, "delta": 0}
    bt = r["batches"]
    assert bt["outcomes"]["rolled_back"]["delta"] == 1 and bt["outcomes"]["skipped"]["delta"] == -1
    changed = {c["id"]: c["changes"] for c in bt["changed"]}
    assert changed["b02"] == {"sites": {"added": 1, "removed": 0}}
    assert changed["b03"]["status"] == ["skipped", "rolled_back"]
    t = r["timings"]
    assert t["stages"]["index"] == {"a": 1.0, "b": 2.0, "delta": 1.0, "ratio": 2.0}
    assert t["stages"]["report"]["a"] is None and t["total_s"]["delta"] == -3.5
    assert t["slower_stages"] == ["index"]
    d = r["diff"]
    assert [x["path"] for x in d["only_b"]] == ["pkg/new.py"]
    assert [x["path"] for x in d["changed"]] == ["pkg/api.py"] and d["n_identical"] == 1
    assert r["a"]["bad_event_lines"] == 1 and r["a"]["complete"] is True


def test_secrets_are_redacted(tmp_path: Path) -> None:
    a, b = _pair(tmp_path)
    r = rc.compare_runs(a, b, OPTS)
    text = json.dumps(r) + rc.render_markdown(r)
    assert FAKE_KEY not in text
    assert not any(FAKE_KEY in json.dumps(x) for x in r["sites"]["added"])


def test_identical_runs_no_change(tmp_path: Path) -> None:
    a, _ = _pair(tmp_path)
    import shutil
    b = tmp_path / "copy"
    shutil.copytree(a, b)
    r = rc.compare_runs(a, b, OPTS)
    assert r["verdict"] == "no-change"
    assert r["regressions"] == r["warnings"] == r["improvements"] == []
    assert r["sites"]["n_changed"] == 0 and r["diff"]["n_identical"] == 2 and r["modes"]["differences"] == []


def test_recall_tolerance_and_max_items(tmp_path: Path) -> None:
    a, b = _pair(tmp_path, batches=[_batch("b01", "kept", [S1], True), _batch("b02", "rolled_back", [S2], False),
                                    _batch("b03", "skipped", [S3])])
    r = rc.compare_runs(a, b, {**OPTS, "recall_tolerance": 0.2, "max_items": 1})
    assert r["regressions"] == []
    assert len(r["diff"]["only_b"]) <= 1 and len(r["sites"]["added"]) == 1


def test_incomplete_run_skips_batch_judgement(tmp_path: Path) -> None:
    a, b = _pair(tmp_path, summary=False, recall=1.0,
                 batches=[_batch("b01", "pending", [S1]), _batch("b02", "pending", [S2])])
    r = rc.compare_runs(a, b, OPTS)
    assert r["b"]["complete"] is False
    assert r["regressions"] == []
    assert any("did not finish" in w for w in r["warnings"])
    # timings fall back to pipeline.stage events; modes to the event log
    assert r["timings"]["stages"]["act"]["b"] == 5.0
    assert r["modes"]["fields"]["sie_mode"]["b"] == "live"
    assert r["modes"]["sie_capabilities"]["encode"]["same"] is None


def test_missing_artifacts_reported_unavailable(tmp_path: Path) -> None:
    a = tmp_path / "A"
    a.mkdir()
    (a / "summary.json").write_text(json.dumps({"timings": {"index": 1.0}, "eval": {"retrieval": {"recall": 0.5}},
                                                "batches": {"kept": 2, "rolled_back": 0}}))
    b = tmp_path / "B"
    b.mkdir()
    (b / "events.jsonl").write_text(json.dumps({"ts": 1, "event": "act.batch.rolled_back"}) + "\n"
                                    + json.dumps({"ts": 2, "event": "pipeline.done", "total_s": 3}) + "\n")
    r = rc.compare_runs(a, b, OPTS)
    assert r["sites"]["available"] == {"a": False, "b": False}
    assert r["diff"]["available"] == {"a": False, "b": False}
    assert r["batches"]["outcomes"]["rolled_back"] == {"a": 0, "b": 1, "delta": 1}
    assert any("rolled-back" in x for x in r["regressions"])
    md = rc.render_markdown(r)
    assert "_Not available in run A and B._" in md


def test_load_run_rejects_bad_input(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        load_run(tmp_path / "nope")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="not an Ariadne run"):
        load_run(empty)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "sites.json").write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_run(bad)
    (bad / "sites.json").write_text("{}")
    with pytest.raises(ValueError, match="expected a JSON list"):
        load_run(bad)


def test_markdown_render(tmp_path: Path) -> None:
    a, b = _pair(tmp_path)
    md = rc.render_markdown(rc.compare_runs(a, b, OPTS))
    assert md.startswith("# Run comparison: regressed")
    for heading in ("## Regressions", "## Modes", "## Eval metrics", "## Batches", "## Sites",
                    "## Timings (s)", "## diff.patch files"):
        assert heading in md
    assert "| sie_mode | offline | live | **differs** |" in md
    assert "| pkg/new.py | only B | – | +1/-0 |" in md


def test_cli_json_and_fail_on_regression(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = _pair(tmp_path)
    assert main(["compare", str(a), str(b)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "regressed"
    assert main(["compare", str(a), str(b), "--fail-on-regression"]) == 1
    capsys.readouterr()
    assert main(["compare", str(a), str(b), "--fail-on-regression", "--recall-tolerance", "0.5"]) == 1  # rollbacks
    capsys.readouterr()
    assert main(["compare", str(b), str(a), "--fail-on-regression"]) == 0  # reversed: improvement


def test_cli_markdown_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = _pair(tmp_path)
    out_path = tmp_path / "out" / "cmp.md"
    assert main(["compare", str(a), str(b), "--format", "md", "--out", str(out_path)]) == 0
    note = json.loads(capsys.readouterr().out)
    assert note["out"] == str(out_path.resolve()) and note["n_regressions"] == 3
    assert out_path.read_text().startswith("# Run comparison")


def test_cli_bad_input_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, _ = _pair(tmp_path)
    assert main(["compare", str(a), str(tmp_path / "missing")]) == 2
    assert main(["compare", str(a), str(a)]) == 2
    assert main(["compare", str(a), str(tmp_path / "B"), "--max-items", "-1"]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_out_refuses_run_artifacts_and_non_object_fields(tmp_path: Path,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    # regression: --out A/summary.json overwrote the baseline; a list-valued test_result crashed batches()
    a, b = _pair(tmp_path)
    before = (a / "summary.json").read_text()
    assert main(["compare", str(a), str(b), "--out", str(a / "summary.json")]) == 2
    assert (a / "summary.json").read_text() == before
    plan = json.loads((b / "plan.json").read_text())
    plan["batches"][0]["test_result"] = ["x"]
    (b / "plan.json").write_text(json.dumps(plan))
    capsys.readouterr()
    assert main(["compare", str(a), str(b)]) == 0
