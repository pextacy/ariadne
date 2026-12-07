"""Tests for the ``pr-stack`` feature (ariadne/features/pr_stack.py). Offline, tmp_path only, no git."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.core.types import Batch, Edit, MigrationSpec, Plan, Site
from ariadne.features import pr_stack as st

FAKE_GH_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
CODEOWNERS = "* @org/core\n/pkg/api/ @alice\n/pkg/db/ @bob @carol\n/pkg/db/legacy.py\n"


def _site(path: str, line: int, risk: str = "low") -> Site:
    return Site(id=f"{path}#{line}", chunk_id=f"{path}::f::1", path=path, line=line, snippet="x",
                risk=risk, tags=["pure-refactor"], status="applied")


def _edit(path: str, n_lines: int) -> Edit:
    old = "\n".join(f"old {i}" for i in range(n_lines))
    new = "\n".join(f"new {i}" for i in range(n_lines))
    return Edit(path=path, start_line=1, end_line=n_lines, old_text=old, new_text=new)


# batch id, risk, status, file -> changed lines (old == new count, so lines = 2 * n)
BATCHES = [
    ("b01", "low", "kept", {"pyproject.toml": 1}),
    ("b02", "medium", "kept", {"pkg/api/client.py": 20, "pkg/api/auth.py": 5}),
    ("b03", "medium", "kept", {"pkg/db/session.py": 10}),
    ("b04", "high", "kept", {"pkg/api/retry.py": 150}),
    ("b05", "medium", "rolled_back", {"pkg/db/legacy.py": 3}),
    ("b06", "low", "skipped", {}),
]


def make_run(tmp: Path, *, codeowners: bool = True, notes_secret: bool = False) -> Path:
    repo = tmp / "repo"
    repo.mkdir()
    if codeowners:
        (repo / ".github").mkdir()
        (repo / ".github" / "CODEOWNERS").write_text(CODEOWNERS)
    run = tmp / "run-1"
    run.mkdir()
    sites, batches = [], []
    for bid, risk, status, files in BATCHES:
        bsites = [_site(p, 1, risk) for p in files]
        sites += bsites
        batches.append(Batch(id=bid, risk=risk, site_ids=[s.id for s in bsites], status=status,
                             edits=[_edit(p, n) for p, n in files.items()],
                             test_result={"passed": status == "kept", "gate": "green",
                                          "gate_passed": status == "kept",
                                          "summary": f"t {FAKE_GH_TOKEN}" if notes_secret else "5 passed"}))
    spec = MigrationSpec(id="requests-to-httpx", title="Move to httpx", description="d",
                         source_api=["requests.get"], target_api=["httpx.get"])
    (run / "plan.json").write_text(json.dumps(Plan(spec=spec, batches=batches, planner="offline-rules").to_dict()))
    (run / "sites.json").write_text(json.dumps([s.to_dict() for s in sites]))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def stack(capsys, *argv: str) -> dict:
    rc = main(["pr-stack", *argv])
    out = capsys.readouterr().out
    assert rc == 0, out
    return json.loads(out)


@pytest.mark.parametrize("name, ok", [
    ("ariadne/stack/x/01-b01", True), ("main", True), ("a..b", False), ("a b", False), ("a/.hidden", False),
    ("x.lock", False), ("a//b", False), ("-x", False), ("x/", False), ("a@{b", False), ("a~1", False), ("", False),
])
def test_valid_ref(name: str, ok: bool) -> None:
    assert st.valid_ref(name) is ok


def test_slug() -> None:
    assert st.slug("B02 pkg/API Client!") == "b02-pkg-api-client"
    assert st.slug("...") == "x"
    assert st.slug("a..b") == "a.b"


def test_by_batch_default_kept_only(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    s = stack(capsys, "--run", str(run))
    assert s["n_prs"] == 4 and [p["batches"] for p in s["prs"]] == [["b01"], ["b02"], ["b03"], ["b04"]]
    branches = [p["branch"] for p in s["prs"]]
    assert branches[0] == "ariadne/stack/requests-to-httpx/01-b01-pyproject"
    assert [p["base"] for p in s["prs"]] == ["main", *branches[:-1]]
    assert s["merge_order"] == branches
    assert all(st.valid_ref(b) for b in branches)
    assert s["prs"][1]["lines"] == 50 and s["prs"][1]["files"][0] == {"path": "pkg/api/auth.py", "added": 5,
                                                                       "removed": 5}
    assert s["prs"][0]["title"] == "[Ariadne] requests-to-httpx (1/4): b01 pyproject"
    assert s["prs"][3]["labels"] == ["ariadne", "risk:high", "stack:4/4"]


def test_by_lines_packs_and_flags_oversize(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    s = stack(capsys, "--run", str(run), "--by", "lines", "--max-lines", "60")
    assert [p["batches"] for p in s["prs"]] == [["b01", "b02"], ["b03"], ["b04"]]
    assert [p["lines"] for p in s["prs"]] == [52, 20, 300]
    assert [p["oversize"] for p in s["prs"]] == [False, False, True]
    assert s["prs"][0]["branch"].endswith("/01-b01-b02")
    assert any("exceed 60" in n for n in s["notes"])
    assert "Larger than the 60-line target" in s["prs"][2]["body"]


def test_by_owner_uses_codeowners_last_match(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    s = stack(capsys, "--run", str(run), "--by", "owner", "--status", "kept", "--status", "rolled_back")
    groups = {tuple(p["owners"]): p["batches"] for p in s["prs"]}
    assert groups == {("@org/core",): ["b01"], ("@alice",): ["b02", "b04"], ("@bob", "@carol"): ["b03"],
                      ("(unowned)",): ["b05"]}                         # legacy.py: rule without owners
    assert [p["batches"][0] for p in s["prs"]] == ["b01", "b02", "b03", "b05"]   # ordered by first batch
    assert s["codeowners"].endswith("CODEOWNERS")
    alice = next(p for p in s["prs"] if p["owners"] == ["@alice"])
    assert "Suggested from CODEOWNERS: @alice" in alice["body"] and "-alice" in alice["branch"]


def test_by_owner_explicit_codeowners_file(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path, codeowners=False)
    co = tmp_path / "CO"
    co.write_text("* @team\n")
    s = stack(capsys, "--run", str(run), "--by", "owner", "--codeowners", str(co))
    assert s["n_prs"] == 1 and s["prs"][0]["owners"] == ["@team"]
    assert s["prs"][0]["title"].endswith("b01..b04 (4 batches)")


def test_by_owner_without_codeowners_notes_it(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path, codeowners=False)
    s = stack(capsys, "--run", str(run), "--by", "owner")
    assert s["n_prs"] == 1 and s["prs"][0]["owners"] == ["(unowned)"]
    assert any("no CODEOWNERS" in n for n in s["notes"])


def test_batch_and_status_selection(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    s = stack(capsys, "--run", str(run), "--batch", "b05", "--batch", "b03")
    assert [p["batches"] for p in s["prs"]] == [["b03"], ["b05"]]
    assert "rolled_back: the run did not keep these changes" in s["prs"][1]["body"]


def test_custom_base_and_prefix(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    s = stack(capsys, "--run", str(run), "--base", "develop", "--branch-prefix", "mig/")
    assert s["prs"][0]["base"] == "develop" and s["prs"][0]["branch"].startswith("mig/requests-to-httpx/01-")


def test_body_navigation_and_checklist(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    s = stack(capsys, "--run", str(run))
    body = s["prs"][1]["body"]
    assert "Part 2 of 4" in body
    assert body.count("**(this PR)**") == 1 and "2. `" + s["prs"][1]["branch"] in body
    assert f"Merge after `{s['prs'][0]['branch']}` (PR 1)" in body
    assert "| b02 | medium | kept | 2 | 2 | +25/-25 | passed: 5 passed |" in body
    assert "- `pkg/api/client.py` (+20/-20)" in body
    assert "<!-- ariadne-pr-stack run=run-1 part=2/4 -->" in body
    assert "First PR of the stack; targets `main`." in s["prs"][0]["body"]
    assert "High-risk sites reviewed" in s["prs"][3]["body"]


def test_markdown_format_and_out(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    out = tmp_path / "stack.md"
    rc = main(["pr-stack", "--run", str(run), "--format", "md", "--out", str(out)])
    md = capsys.readouterr().out
    assert rc == 0 and md.startswith("# PR stack for `requests-to-httpx` (4 PRs, by batch)")
    assert md.count("\n## ") >= 4 and out.read_text().rstrip("\n") == md.rstrip("\n")


def test_secrets_redacted(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path, notes_secret=True)
    rc = main(["pr-stack", "--run", str(run)])
    out = capsys.readouterr().out
    assert rc == 0 and FAKE_GH_TOKEN not in out and "[REDACTED]" in out


def test_deterministic_and_run_untouched(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    a = stack(capsys, "--run", str(run), "--by", "owner")
    b = stack(capsys, "--run", str(run), "--by", "owner")
    assert a == b
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before
    assert not (run.parent / "repo" / ".git").exists()


def test_note_says_nothing_is_created(tmp_path: Path, capsys) -> None:
    s = stack(capsys, "--run", str(make_run(tmp_path)))
    assert "no branch, push or pull request is created" in s["note"]


@pytest.mark.parametrize("argv", [
    ["--max-lines", "0"],
    ["--base", "bad base"],
    ["--branch-prefix", "../x/"],
    ["--batch", "b99"],
    ["--status", "pending"],
    ["--codeowners", "missing-file"],
])
def test_bad_input(tmp_path: Path, argv: list[str]) -> None:
    run = make_run(tmp_path)
    assert main(["pr-stack", "--run", str(run), *argv]) == 2


def test_out_into_run_dir_refused(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    assert main(["pr-stack", "--run", str(run), "--out", str(run / "stack.json")]) == 2
    assert not (run / "stack.json").exists()


def test_group_unit_level() -> None:
    units = [st.Unit(f"b{i}", "low", "kept", {"f.py": [n, n]}, [], None, ("@x",)) for i, n in enumerate([5, 5, 5])]
    prs = st.group(units, "lines", 20)
    assert [len(p.units) for p in prs] == [2, 1]
    with pytest.raises(ValueError):
        st.group(units, "nope", 10)


def test_feature_registered() -> None:
    from ariadne.features import catalog

    cat = catalog()
    assert any(f["name"] == "pr-stack" for f in cat["features"]) and "pr_stack" not in cat["errors"]


def test_out_into_run_subdir_or_other_run_refused(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    other = tmp_path / "other-run"
    other.mkdir()
    (other / "events.jsonl").write_text("")
    for target in (run / "sub" / "stack.json", other / "plan.json"):
        assert main(["pr-stack", "--run", str(run), "--out", str(target)]) == 2
        assert not target.exists()
    assert not (run / "sub").exists()


def test_body_table_escapes_risk_and_non_string_tags(tmp_path: Path, capsys) -> None:
    run = make_run(tmp_path)
    plan = json.loads((run / "plan.json").read_text())
    plan["batches"][0]["risk"] = "low|x"
    (run / "plan.json").write_text(json.dumps(plan))
    sites = json.loads((run / "sites.json").read_text())
    sites[0]["tags"] = ["a", 1]
    (run / "sites.json").write_text(json.dumps(sites))
    body = stack(capsys, "--run", str(run), "--batch", "b01")["prs"][0]["body"]
    assert "| b01 | low\\|x | kept |" in body and "a, 1" in body
