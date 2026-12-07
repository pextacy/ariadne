"""Tests for the ``gha-audit`` feature (ariadne/features/gha_audit.py)."""
from __future__ import annotations

import json

import pytest

from ariadne.cli import main
from ariadne.features import gha_audit as ga

from _support import make_repo_dir as make_repo

SHA = "0123456789abcdef0123456789abcdef01234567"
OWNERS = {"actions", "github"}

GOOD = f"""\
name: ci
on:
  push:
  pull_request:
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{SHA}
      - run: echo "${{{{ github.sha }}}}"
"""


def audit(text: str) -> list[tuple[str, int, str]]:
    found, _ = ga.audit_workflow("wf.yml", text, OWNERS)
    return [(f.rule, f.line, f.severity) for f in found]


def wf(steps: str, on: str = "push", extra: str = "permissions: {}\n", runs_on: str = "ubuntu-latest") -> str:
    return f"on: {on}\n{extra}jobs:\n  j:\n    runs-on: {runs_on}\n    steps:\n{steps}"


def test_good_workflow_clean() -> None:
    assert audit(GOOD) == []


def test_load_yaml_records_lines_and_on_key() -> None:
    data = ga.load_yaml("on: push\njobs:\n  a:\n    runs-on: x\n")
    assert ga.triggers(data) == ["push"]
    assert data.key_lines["jobs"] == 2 and data["jobs"]["a"].key_lines["runs-on"] == 4


@pytest.mark.parametrize("on,expected", [("push", ["push"]), ("[push, pull_request]", ["push", "pull_request"]),
                                         ("\n  issues:\n    types: [opened]", ["issues"])])
def test_triggers(on: str, expected: list[str]) -> None:
    assert ga.triggers(ga.load_yaml(f"on: {on}\n")) == expected


@pytest.mark.parametrize("uses,sev", [
    ("actions/checkout@v4", "low"), ("some/action@v1.2.3", "medium"), ("some/action@main", "high"),
    ("some/action", "high"), (f"some/action@{SHA}", None), ("./local/action", None),
    ("docker://alpine:3", "low"), ("docker://alpine@sha256:abc", None),
    ("org/repo/.github/workflows/r.yml@release/v1", "high"),
])
def test_check_uses(uses: str, sev: str | None) -> None:
    hit = ga._check_uses(uses, OWNERS)
    assert (hit[0] if hit else None) == sev


def test_unpinned_action_lines() -> None:
    got = audit(wf("      - uses: actions/checkout@v4\n      - uses: evil/act@main\n"))
    assert got == [("unpinned-action", 7, "low"), ("unpinned-action", 8, "high")]


def test_trusted_owner_option(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {".github/workflows/a.yml": wf("      - uses: myorg/act@v2\n")})
    main(["gha-audit", "--repo", str(repo)])
    assert json.loads(capsys.readouterr().out)["findings"][0]["severity"] == "medium"
    main(["gha-audit", "--repo", str(repo), "--trusted-owner", "myorg"])
    assert json.loads(capsys.readouterr().out)["findings"][0]["severity"] == "low"


def test_pull_request_target_checkout_head() -> None:
    steps = (f"      - uses: actions/checkout@{SHA}\n        with:\n"
             "          ref: ${{ github.event.pull_request.head.sha }}\n")
    got = audit(wf(steps, on="pull_request_target"))
    assert got == [("untrusted-checkout", 9, "high")]
    assert audit(wf(steps, on="pull_request")) == []
    plain = f"      - uses: actions/checkout@{SHA}\n"
    assert audit(wf(plain, on="pull_request_target")) == []


def test_workflow_run_checkout_head() -> None:
    steps = (f"      - uses: actions/checkout@{SHA}\n        with:\n"
             "          ref: ${{ github.event.workflow_run.head_sha }}\n")
    assert [r for r, _, _ in audit(wf(steps, on="workflow_run"))] == ["untrusted-checkout"]


def test_script_injection_levels_and_lines() -> None:
    steps = ("      - run: |\n"
             "          echo start\n"
             "          echo \"${{ github.event.issue.title }}\"\n"
             "          echo ${{ github.head_ref }}\n"
             "          echo ${{ github.event.label.name }}\n"
             "          echo ${{ inputs.name }}\n"
             "          echo ${{ github.event.pull_request.number }}\n")
    got = audit(wf(steps))
    assert got == [("script-injection", 9, "high"), ("script-injection", 10, "high"),
                   ("script-injection", 11, "medium"), ("script-injection", 12, "low")]


def test_github_script_injection() -> None:
    steps = (f"      - uses: actions/github-script@{SHA}\n        with:\n"
             "          script: console.log('${{ github.event.comment.body }}')\n")
    assert [r for r, _, s in audit(wf(steps)) if s == "high"] == ["script-injection"]


def test_env_indirection_is_safe() -> None:
    steps = ("      - env:\n          TITLE: ${{ github.event.issue.title }}\n        run: echo \"$TITLE\"\n")
    assert audit(wf(steps)) == []


def test_permissions_rules() -> None:
    no_perms = "on: push\njobs:\n  a:\n    runs-on: x\n    steps: []\n  b:\n    runs-on: x\n    permissions: {}\n"
    got = ga.audit_workflow("wf.yml", no_perms, OWNERS)[0]
    assert [(f.rule, f.line) for f in got] == [("missing-permissions", 2)]
    assert got[0].extra["jobs"] == ["a"]
    all_jobs = "on: push\njobs:\n  a:\n    runs-on: x\n    permissions: read-all\n"
    assert audit(all_jobs) == []
    assert audit("on: push\npermissions: write-all\njobs:\n  a:\n    runs-on: x\n") == [("write-all", 2, "high")]
    job_wa = "on: push\npermissions: {}\njobs:\n  a:\n    runs-on: x\n    permissions: write-all\n"
    assert audit(job_wa) == [("write-all", 6, "high")]


def test_secrets_echo() -> None:
    text = ("on: push\npermissions: {}\nenv:\n  TOK: ${{ secrets.T }}\njobs:\n  j:\n    runs-on: x\n    steps:\n"
            "      - run: |\n          echo ::add-mask::$TOK\n          echo $TOK\n          curl -H \"$TOK\" x\n"
            "      - run: printf '%s' \"${{ secrets.OTHER }}\"\n"
            "      - env:\n          ALL: ${{ toJSON(secrets) }}\n        run: true\n")
    got = sorted(audit(text))
    assert got == [("secrets-echo", 11, "high"), ("secrets-echo", 13, "high"), ("secrets-echo", 15, "high")]


def test_self_hosted_public() -> None:
    assert audit(wf("      - run: make\n", on="pull_request", runs_on="[self-hosted, linux]")) == \
        [("self-hosted-public", 5, "high")]
    assert audit(wf("      - run: make\n", on="push", runs_on="self-hosted")) == []
    grp = "on: issue_comment\npermissions: {}\njobs:\n  j:\n    runs-on:\n      group: big\n    steps: []\n"
    assert [r for r, _, _ in audit(grp)] == ["self-hosted-public"]


def test_ignore_marker() -> None:
    steps = "      - uses: evil/act@main  # gha-audit: ignore\n      - uses: evil/b@main # gha-audit: ignore[write-all]\n"
    found, info = ga.audit_workflow("wf.yml", wf(steps), OWNERS)
    assert [f.line for f in found] == [8] and info["suppressed"] == 1


def test_cli_discovers_only_workflows(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {".github/workflows/a.yml": wf("      - uses: x/y@main\n"),
                                ".github/workflows/b.yaml": GOOD, ".github/dependabot.yml": "version: 2\n",
                                "config.yml": "on: push\n"})
    rc = main(["gha-audit", "--repo", str(repo)])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1 and rep["files_scanned"] == 2
    assert [w["path"] for w in rep["workflows"]] == [".github/workflows/a.yml", ".github/workflows/b.yaml"]


def test_invalid_yaml_is_an_error_not_a_crash(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {".github/workflows/bad.yml": "on: [push\njobs: {", ".github/workflows/ok.yml": GOOD})
    rc = main(["gha-audit", "--repo", str(repo)])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and rep["errors"][0]["path"] == ".github/workflows/bad.yml"


def test_yaml_is_loaded_safely(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {".github/workflows/x.yml": "on: !!python/object/apply:os.system ['echo pwned']\n"})
    main(["gha-audit", "--repo", str(repo)])
    rep = json.loads(capsys.readouterr().out)
    assert rep["errors"] and "ConstructorError" in rep["errors"][0]["error"]


def test_formats(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {".github/workflows/a.yml": wf("      - uses: x/y@main\n")})
    main(["gha-audit", "--repo", str(repo), "--format", "md"])
    assert "| `unpinned-action` |" in capsys.readouterr().out
    out = tmp_path / "r.txt"
    main(["gha-audit", "--repo", str(repo), "--format", "text", "--out", str(out)])
    assert json.loads(capsys.readouterr().out)["total"] == 1
    assert "[unpinned-action]" in out.read_text()


@pytest.mark.parametrize("extra", ["permissions: 5\n", "permissions: [a, b]\n", "permissions: true\n"])
def test_odd_top_level_permissions_do_not_crash(extra: str) -> None:
    _, info = ga.audit_workflow("wf.yml", wf("      - run: echo hi\n", extra=extra), OWNERS)
    assert isinstance(info["top_level_permissions"], str)


def test_runs_on_dict_with_scalar_labels_does_not_crash() -> None:
    text = "on: push\npermissions: {}\njobs:\n  j:\n    runs-on:\n      labels: 5\n    steps:\n      - run: echo\n"
    assert audit(text) == []

