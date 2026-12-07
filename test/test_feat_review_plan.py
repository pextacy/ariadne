"""Tests for the ``review`` feature (ariadne/features/review_plan.py). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import Batch, Edit, MigrationSpec, Plan, Site
from ariadne.features import review_plan as rv

FAKE_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"

S_DEP = "pyproject.toml::project::1#3"
S_GET = "pkg/client.py::fetch::1#4"
S_POST = "pkg/client.py::send::8#9"
S_AUTH = "pkg/auth.py::login::1#2"
S_SHARED = "pkg/auth.py::login::1#3"
S_OUT = "pkg/other.py::f::1#1"


def _site(sid: str, snippet: str = "requests.get(u)", status: str = "applied") -> Site:
    chunk, _, line = sid.rpartition("#")
    return Site(id=sid, chunk_id=chunk, path=chunk.split("::")[0], line=int(line), snippet=snippet,
                risk="low", tags=["pure-refactor"], status=status)


def _edit(path: str, line: int, sites: list[str], old: str = "requests.get(u)", new: str = "httpx.get(u)") -> Edit:
    return Edit(path=path, start_line=line, end_line=line, old_text=old, new_text=new, site_ids=sites,
                rationale="offline-rules: swap")


def _make_run(tmp: Path, *, with_sites: bool = True) -> Path:
    run = tmp / "run"
    run.mkdir()
    spec = MigrationSpec(id="req-httpx", title="t", description="d", source_api=["requests"], target_api=["httpx"])
    batches = [
        Batch(id="b01", risk="low", site_ids=[S_DEP], status="kept", test_result={"passed": True},
              edits=[_edit("pyproject.toml", 3, [S_DEP], '"requests"', '"requests",\n"httpx"')]),
        Batch(id="b02", risk="medium", site_ids=[S_GET, S_POST],
              edits=[_edit("pkg/client.py", 4, [S_GET]), _edit("pkg/client.py", 9, [S_POST])]),
        Batch(id="b03", risk="high", site_ids=[S_AUTH, S_SHARED],
              edits=[Edit(path="pkg/auth.py", start_line=2, end_line=3, old_text=f"t = '{FAKE_TOKEN}'\nx",
                          new_text="y", site_ids=[S_AUTH, S_SHARED])]),
    ]
    plan = Plan(spec=spec, batches=batches, planner="offline-rules", notes="n")
    (run / "plan.json").write_text(json.dumps(plan.to_dict()))
    if with_sites:
        sites = [_site(S_DEP, '"requests"'), _site(S_GET), _site(S_POST), _site(S_AUTH, f"tok = '{FAKE_TOKEN}'"),
                 _site(S_SHARED), _site(S_OUT, status="skipped")]
        (run / "sites.json").write_text(json.dumps([s.to_dict() for s in sites]))
    return run


def _cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["review", *argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_resolve_ids_batches_sites_and_globs(tmp_path: Path) -> None:
    rp = rv.load_run(_make_run(tmp_path))
    assert rv.resolve_ids(["b02"], rp) == [S_GET, S_POST]
    assert rv.resolve_ids([S_AUTH, "b01"], rp) == [S_DEP, S_AUTH]
    assert rv.resolve_ids(["pkg/client.py*"], rp) == [S_GET, S_POST]
    assert rv.resolve_ids(["pkg/other.py*"], rp) == [S_OUT]  # unbatched sites are addressable
    with pytest.raises(ValueError, match="nope"):
        rv.resolve_ids(["b01", "nope"], rp)
    assert rv.split_ids(["b01, b02", "b01", ""]) == ["b01", "b02"]


def test_latest_decision_wins_and_clear(tmp_path: Path) -> None:
    rp = rv.load_run(_make_run(tmp_path))
    doc = rv.load_review(tmp_path / "missing.json")
    rv.record(doc, rp, "approve", ["b02"])
    rv.record(doc, rp, "reject", [S_GET], reason="manual")
    rv.record(doc, rp, "clear", [S_POST])
    state = rv.decisions(doc)
    assert state == {S_GET: {"decision": "rejected", "reason": "manual", "ts": doc["history"][1]["ts"],
                             "reviewer": ""}}
    assert len(doc["history"]) == 3
    with pytest.raises(ValueError, match="--reason"):
        rv.record(doc, rp, "reject", ["b01"], reason="  ")


def test_cli_decisions_append_history(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    code, out, _ = _cli(capsys, "--run", str(run), "--approve", "b01", "--reviewer", "qa")
    assert code == 0 and json.loads(out)["counts"] == {"approved": 1, "rejected": 0, "pending": 4}
    code, out, _ = _cli(capsys, "--run", str(run), "--reject", "b03", "--reason", "auth needs a human")
    view = json.loads(out)
    assert code == 0 and view["counts"]["rejected"] == 2
    assert {b["id"]: b["decision"] for b in view["batches"]} == {"b01": "approved", "b02": "pending", "b03": "rejected"}
    doc = json.loads((run / "review.json").read_text())
    assert [e["action"] for e in doc["history"]] == ["approve", "reject"]
    assert doc["history"][0]["reviewer"] == "qa" and doc["history"][1]["ts"].endswith("+00:00")
    assert doc["history"][1]["site_ids"] == [S_AUTH, S_SHARED]


def test_cli_bad_input_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    assert _cli(capsys, "--run", str(run), "--reject", "b01")[0] == 2  # no --reason
    assert _cli(capsys, "--run", str(run), "--approve", "zz")[0] == 2
    assert _cli(capsys, "--run", str(run), "--approve", "b02", "--reject", S_GET, "--reason", "x")[0] == 2
    assert _cli(capsys, "--run", str(run), "--list", "--approve", "b01")[0] == 2
    assert _cli(capsys, "--run", str(tmp_path / "nope"))[0] == 2
    (run / "plan.json").write_text("{not json")
    code, _, err = _cli(capsys, "--run", str(run))
    assert code == 2 and "not valid JSON" in err
    assert not (run / "review.json").exists()


def test_list_json_previews_are_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    code, out, _ = _cli(capsys, "--run", str(run), "--list")
    assert code == 0 and FAKE_TOKEN not in out
    view = json.loads(out)
    assert [b["id"] for b in view["batches"]] == ["b01", "b02", "b03"]
    assert view["batches"][1]["edits"][0]["preview"] == ["@@ line 4 @@", "-requests.get(u)", "+httpx.get(u)"]
    assert [s["id"] for s in view["unbatched_sites"]] == [S_OUT]
    assert "[REDACTED]" in view["batches"][2]["sites"][0]["snippet"]


def test_list_filters_and_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    _cli(capsys, "--run", str(run), "--approve", "b01,b03")
    code, out, _ = _cli(capsys, "--run", str(run), "--list", "--undecided")
    assert code == 0 and [b["id"] for b in json.loads(out)["batches"]] == ["b02"]
    code, out, _ = _cli(capsys, "--run", str(run), "--list", "--batch", "b03", "--text")
    assert code == 0 and "[b03] risk=high" in out and "approved" in out and FAKE_TOKEN not in out
    assert _cli(capsys, "--run", str(run), "--list", "--batch", "b09")[0] == 2


def test_export_removes_rejected_and_drops_empty_batches(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    _cli(capsys, "--run", str(run), "--reject", f"b01,{S_POST}", "--reason", "not now")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    code, out, _ = _cli(capsys, "--run", str(run), "--export", str(out_dir))
    assert code == 0 and json.loads(out)["export"]["n_batches_dropped"] == 1
    reviewed = json.loads((out_dir / "plan.reviewed.json").read_text())
    plan = Plan.from_dict(reviewed)  # consumable by `ariadne apply --plan`
    assert [b.id for b in plan.batches] == ["b02", "b03"]
    b02 = plan.batches[0]
    assert b02.site_ids == [S_GET] and [e.start_line for e in b02.edits] == [4]
    assert all(b.status == "pending" and b.test_result == {} for b in plan.batches)
    sites = {s["id"]: s for s in reviewed["sites"]}
    assert sites[S_POST]["status"] == "skipped" and sites[S_POST]["skip_reason"] == "rejected in review: not now"
    assert sites[S_DEP]["status"] == "skipped" and sites[S_GET]["status"] == "pending"
    assert sites[S_OUT]["status"] == "skipped"  # unplanned site keeps its original state
    assert reviewed["review"]["n_removed_sites"] == 2 and "reviewed:" in plan.notes


def test_export_cascades_shared_edits(tmp_path: Path) -> None:
    rp = rv.load_run(_make_run(tmp_path))
    doc = rv.load_review(tmp_path / "r.json")
    rv.record(doc, rp, "reject", [S_AUTH], reason="risky")
    reviewed = rv.build_reviewed_plan(rp, doc, tmp_path / "r.json")
    assert [b["id"] for b in reviewed["batches"]] == ["b01", "b02"]
    removed = reviewed["review"]["removed"]
    assert removed[S_AUTH] == "rejected in review: risky"
    assert removed[S_SHARED].startswith("skipped in review: shares an edit with dropped site")


def test_export_approved_only_and_require_decided(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    _cli(capsys, "--run", str(run), "--approve", "b02")
    target = tmp_path / "p.json"
    code, out, _ = _cli(capsys, "--run", str(run), "--export", str(target), "--require-decided")
    assert code == 1 and not target.exists() and json.loads(out)["export"]["exported"] is False
    code, _, _ = _cli(capsys, "--run", str(run), "--export", str(target), "--approved-only")
    reviewed = json.loads(target.read_text())
    assert code == 0 and [b["id"] for b in reviewed["batches"]] == ["b02"]
    assert "not approved" in reviewed["review"]["removed"][S_DEP]
    assert _cli(capsys, "--run", str(run), "--approved-only")[0] == 2  # needs --export


def test_plan_changed_and_missing_sites_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path, with_sites=False)
    rp = rv.load_run(run)
    assert rp.sites[S_GET]["path"] == "pkg/client.py" and rp.sites[S_GET]["line"] == 4
    _cli(capsys, "--run", str(run), "--approve", "b01")
    plan = json.loads((run / "plan.json").read_text())
    plan["notes"] = "replanned"
    (run / "plan.json").write_text(json.dumps(plan))
    code, out, _ = _cli(capsys, "--run", str(run))
    assert code == 0 and json.loads(out)["plan_changed"] is True


def test_review_file_override_and_reject_and_export_in_one_call(tmp_path: Path,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path)
    rf = tmp_path / "decisions" / "rv.json"
    out = tmp_path / "final.json"
    code, text, _ = _cli(capsys, "--run", str(run), "--review-file", str(rf), "--reject", "b02",
                         "--reason", f"leaks {FAKE_TOKEN}", "--export", str(out))
    assert code == 0 and rf.exists() and not (run / "review.json").exists()
    assert FAKE_TOKEN not in text and FAKE_TOKEN not in rf.read_text()
    assert json.loads(out.read_text())["sites"][1]["skip_reason"] == "rejected in review: leaks [REDACTED]"
    assert [b["id"] for b in json.loads(out.read_text())["batches"]] == ["b01", "b03"]


def test_export_refuses_to_overwrite_the_plan_or_review_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # regression: --export RUN/plan.json replaced the plan under review with the reviewed copy
    run = _make_run(tmp_path)
    before = (run / "plan.json").read_text()
    assert _cli(capsys, "--run", str(run), "--export", str(run / "plan.json"))[0] == 2
    assert _cli(capsys, "--run", str(run), "--export", str(run / "sites.json"))[0] == 2
    assert (run / "plan.json").read_text() == before
    assert _cli(capsys, "--run", str(run), "--set", "features.review.review_file=../escape.json",
                "--approve", "b01")[0] == 2
    assert not (tmp_path / "escape.json").exists()
