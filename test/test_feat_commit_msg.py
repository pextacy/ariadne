"""Tests for the ``commit-msg`` feature (ariadne/features/commit_msg.py). Offline, tmp_path only, no git."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import Batch, Edit, MigrationSpec, Plan, Site
from ariadne.features import commit_msg as cm

from _support import run_cli_text as cli

FAKE_GH_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"


def _site(path: str, line: int, risk: str = "low", tags: list[str] | None = None, status: str = "applied") -> Site:
    return Site(id=f"{path}#{line}", chunk_id=f"{path}::f::1", path=path, line=line, snippet="requests.get(u)",
                risk=risk, tags=tags or ["pure-refactor"], status=status)


def make_run(tmp: Path, *, notes: str = "", many_sites: int = 0, long_path: bool = False) -> Path:
    run = tmp / "my-run"
    run.mkdir()
    deep = "pkg/" + "very_long_directory_name/" * 3 + "client.py" if long_path else "pkg/client.py"
    sites = [_site("pyproject.toml", 14), _site(deep, 3, "high", ["touches-auth", "touches-io"]),
             _site(deep, 9, "medium"), _site("tests/test_client.py", 5, "low"),
             *[_site("pkg/extra.py", 100 + i, "medium", status="skipped") for i in range(many_sites)]]
    spec = MigrationSpec(id="requests-to-httpx", title="Move to httpx", description="d",
                         source_api=["requests.get"], target_api=["httpx.get"])
    batches = [
        Batch(id="b01", risk="low", site_ids=[sites[0].id], status="kept",
              edits=[Edit(path="pyproject.toml", start_line=14, end_line=14, old_text='  "requests",',
                          new_text='  "requests",\n  "httpx",')],
              test_result={"passed": True, "gate": "green", "gate_passed": True, "summary": "10 passed"}),
        Batch(id="b02", risk="high", site_ids=[sites[1].id, sites[2].id], status="kept",
              edits=[Edit(path=deep, start_line=3, end_line=3, old_text="import requests", new_text="import httpx"),
                     Edit(path=deep, start_line=9, end_line=10, old_text="a = requests.get(u)\nb = 1",
                          new_text="a = httpx.get(u)\nb = 1\nc = 2")],
              test_result={"passed": True, "gate": "green", "gate_passed": True, "summary": "10 passed"},
              notes=notes),
        Batch(id="b03", risk="low", site_ids=[sites[3].id], status="kept",
              edits=[Edit(path="tests/test_client.py", start_line=5, end_line=5, old_text="responses",
                          new_text="respx")]),
        Batch(id="b04", risk="medium", site_ids=[s.id for s in sites[4:]], status="rolled_back",
              test_result={"passed": False, "gate": "green", "gate_passed": False, "summary": "1 failed"}),
        Batch(id="b05", risk="low", site_ids=[], status="skipped"),
    ]
    (run / "plan.json").write_text(json.dumps(Plan(spec=spec, batches=batches, planner="offline-rules").to_dict()))
    (run / "sites.json").write_text(json.dumps([s.to_dict() for s in sites]))
    (run / "summary.json").write_text(json.dumps({"repo": str(tmp)}))
    return run


def messages(capsys, *argv: str) -> list[dict]:
    rc, out = cli(capsys, "commit-msg", *argv)
    assert rc == 0, out
    return json.loads(out)["messages"]


@pytest.mark.parametrize("files, t, scope", [
    (["pyproject.toml"], "build", "deps"),
    (["requirements-dev.txt", "setup.py"], "build", "deps"),
    (["tests/test_a.py", "pkg/tests/conftest.py"], "test", "tests"),
    (["pkg/client.py"], "refactor", "client"),
    (["pkg/a.py", "pkg/b.py"], "refactor", "pkg"),
    (["a.py", "pkg/b.py"], "refactor", None),
])
def test_infer_type_and_scope(files: list[str], t: str, scope: str | None) -> None:
    assert cm.infer_type(files) == t
    if t != "test":
        assert cm.infer_scope(files) == scope


def test_line_counts() -> None:
    assert cm.line_counts("a\nb", "a\nc\nd") == (2, 1)
    assert cm.line_counts("", "x") == (1, 0)
    assert cm.line_counts("same", "same") == (0, 0)


def test_subject_line_shortening() -> None:
    s = cm.subject_line("refactor", "client", "migrate requests to httpx", "(b01)")
    assert s == "refactor(client): migrate requests to httpx (b01)"
    long = cm.subject_line("refactor", "a-very-long-scope-name", "x" * 200, "(b01)")
    assert len(long) <= 72 and long.endswith("... (b01)") and long.startswith("refactor(a-very-long-scope-name)")
    assert len(cm.subject_line("refactor", "s" * 70, "y" * 10, "(b01)")) <= 72


def test_parse_trailers() -> None:
    assert cm.parse_trailers(["Reviewed-by=Ada", "Ticket=X-1"]) == [("Reviewed-by", "Ada"), ("Ticket", "X-1")]
    for bad in (["noequals"], ["bad key=x"], ["Key="]):
        with pytest.raises(ValueError):
            cm.parse_trailers(bad)


def test_default_one_message_per_kept_batch(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    msgs = messages(capsys, "--run", str(run))
    assert [m["batches"] for m in msgs] == [["b01"], ["b02"], ["b03"]]
    assert [m["type"] for m in msgs] == ["build", "refactor", "test"]
    assert msgs[0]["subject"] == "build(deps): migrate requests to httpx in pyproject.toml (b01)"
    assert msgs[1]["subject"] == "refactor(client): migrate requests to httpx in client.py (b02)"
    assert all(m["subject_length"] <= 72 and m["lint"] == [] for m in msgs)


def test_body_content_and_trailers(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    m = messages(capsys, "--run", str(run), "--batch", "b02", "--ref", "#12", "--ref", "JIRA-7",
                 "--trailer", "Reviewed-by=Ada")[0]
    text = m["message"]
    subject, blank, *rest = text.split("\n")
    assert blank == "" and subject == m["subject"]
    assert "2 site(s) in 1 file(s), +3/-2 line(s), batch b02." in " ".join(text.split())
    assert "Risk: high (1 medium" not in text and "Risk: high (1 high, 1 medium)" in text
    assert "- pkg/client.py:3 [high] touches-auth, touches-io" in text
    assert "- pkg/client.py (+3/-2)" in text
    assert "b02 green gate passed: 10 passed" in text
    trailers = text.rstrip("\n").split("\n\n")[-1].split("\n")
    assert trailers == ["Ariadne-Run: my-run", "Ariadne-Batch: b02", "Ariadne-Spec: requests-to-httpx",
                        "Refs: #12", "Refs: JIRA-7", "Reviewed-by: Ada"]
    assert all(len(ln) <= 72 for ln in text.split("\n"))
    assert cm.lint(m, 72) == []


def test_squash_single_message(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    msgs = messages(capsys, "--run", str(run), "--squash")
    assert len(msgs) == 1
    m = msgs[0]
    assert m["batches"] == ["b01", "b02", "b03"] and m["subject"].endswith("(3 batches)")
    assert m["message"].count("Ariadne-Batch:") == 3
    assert m["risk"] == "high"


def test_status_selection_and_failed_tests(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path, many_sites=20)
    m = messages(capsys, "--run", str(run), "--status", "rolled_back")[0]
    assert m["batches"] == ["b04"]
    assert "Batch status: rolled_back" in m["message"]
    assert "b04 green gate failed: 1 failed" in m["message"]
    assert "- ... and 5 more" in m["message"]          # 20 sites, 15 listed


def test_batch_without_edits_uses_site_files(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path, many_sites=2)
    m = messages(capsys, "--run", str(run), "--batch", "b04")[0]
    assert m["files"] == ["pkg/extra.py"] and m["insertions"] == 0


def test_type_scope_overrides(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    m = messages(capsys, "--run", str(run), "--batch", "b02", "--type", "fix", "--scope", "http")[0]
    assert m["subject"].startswith("fix(http): ")
    m = messages(capsys, "--run", str(run), "--batch", "b02", "--no-scope")[0]
    assert m["subject"].startswith("refactor: ")


def test_long_paths_keep_subject_short(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path, long_path=True)
    for m in messages(capsys, "--run", str(run)):
        assert len(m["subject"]) <= 72 and not m["lint"]


def test_text_format_and_out(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    rc, text = cli(capsys, "commit-msg", "--run", str(run), "--batch", "b01", "--format", "text")
    assert rc == 0 and text.startswith("build(deps): ") and not text.startswith("{")
    rc, text = cli(capsys, "commit-msg", "--run", str(run), "--format", "text", "--out", str(tmp_path / "m.txt"))
    assert rc == 0 and text.count("# commit ") == 3
    assert (tmp_path / "m.txt").read_text().rstrip("\n") == text.rstrip("\n")


def test_secrets_are_redacted(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path, notes=f"token {FAKE_GH_TOKEN} leaked")
    rc, out = cli(capsys, "commit-msg", "--run", str(run), "--batch", "b02")
    assert rc == 0 and FAKE_GH_TOKEN not in out and "[REDACTED]" in out


def test_guard_blocks_dangerous_ref(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    rc, out = cli(capsys, "commit-msg", "--run", str(run), "--ref", "then git push --force")
    assert rc == 1 and json.loads(out)["blocked"] is True


def test_deterministic(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    assert cli(capsys, "commit-msg", "--run", str(run)) == cli(capsys, "commit-msg", "--run", str(run))


def test_never_writes_into_run(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    cli(capsys, "commit-msg", "--run", str(run), "--squash")
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before
    assert main(["commit-msg", "--run", str(run), "--out", str(run / "msg.txt")]) == 2


@pytest.mark.parametrize("argv", [
    ["--batch", "b99"],
    ["--status", "skipped", "--batch", "b01"],
    ["--scope", "Bad Scope"],
    ["--trailer", "x"],
    ["--ref", " "],
])
def test_bad_input(tmp_path: Path, argv: list[str]) -> None:
    run = make_run(tmp_path)
    assert main(["commit-msg", "--run", str(run), *argv]) == 2


def test_no_matching_batches_and_missing_run(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    assert main(["commit-msg", "--run", str(run), "--status", "pending"]) == 2
    assert main(["commit-msg", "--run", str(tmp_path / "nope")]) == 2


def test_feature_registered() -> None:
    from ariadne.features import catalog

    cat = catalog()
    assert any(f["name"] == "commit-msg" for f in cat["features"]) and "commit_msg" not in cat["errors"]


def _patch_plan(run: Path, fn) -> None:
    doc = json.loads((run / "plan.json").read_text())
    fn(doc)
    (run / "plan.json").write_text(json.dumps(doc))


def test_malformed_batch_fields_are_bad_input(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    _patch_plan(run, lambda d: d["batches"][0].update(test_result=["not", "a", "dict"]))
    assert main(["commit-msg", "--run", str(run)]) == 2
    assert "malformed" in capsys.readouterr().err


def test_gate_name_cannot_inject_body_lines(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    _patch_plan(run, lambda d: d["batches"][0]["test_result"].update(gate="green\n\nSigned-off-by: Mallory"))
    msgs = messages(capsys, "--run", str(run), "--batch", "b01")
    assert not any(ln.startswith("Signed-off-by") for ln in msgs[0]["message"].splitlines())
