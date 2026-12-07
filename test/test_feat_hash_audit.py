"""Tests for the ``hash-audit`` feature (ariadne/features/hash_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import hash_audit as ha

H = "942c5a758f98d790eaed1a29cb6eefc7ffb0d1cf7af05c3d2791656dbd6ad1e1"


def make_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    repo.mkdir(exist_ok=True)
    return repo


def run(capsys, *argv: str) -> tuple[int, dict]:
    rc = main(["hash-audit", *argv])
    return rc, json.loads(capsys.readouterr().out)


def rules(report: dict) -> list[tuple[str, int, str]]:
    return [(f["rule"], f["line"], f["severity"]) for f in report["findings"]]


def test_logical_lines_join_continuations_and_strip_comments() -> None:
    text = "a==1 \\\n    --hash=sha256:x  # c\n# full comment\n\nb>=2\n"
    assert ha.logical_lines(text) == [(1, "a==1 --hash=sha256:x"), (5, "b>=2")]


def test_url_fragment_hash_is_not_a_comment() -> None:
    assert ha.logical_lines("https://x.org/p.whl#sha256=abc\n") == [(1, "https://x.org/p.whl#sha256=abc")]


@pytest.mark.parametrize("text,kind,pinned", [
    ("requests==2.31.0", "named", True),
    ("requests===2.31.0", "named", True),
    ("requests==2.*", "named", False),
    ("requests>=2,<3", "named", False),
    ("requests", "named", False),
    ("requests[socks]==2.0 ; python_version>'3'", "named", True),
    ("git+https://github.com/a/b.git@main#egg=b", "vcs", False),
    ("git+https://github.com/a/b.git@" + "a" * 40 + "#egg=b", "vcs", True),
    ("pkg @ https://x.org/pkg-1.0.whl", "url", True),
    ("./local/pkg", "path", False),
    ("file:///tmp/x", "path", False),
])
def test_classify(text: str, kind: str, pinned: bool) -> None:
    req = ha.classify(text, 1)
    assert req.kind == kind
    assert req.pinned is pinned


def test_classify_reads_hashes_and_egg_name() -> None:
    req = ha.classify(f"a==1 --hash=sha256:{H} --hash sha256:{H}", 3)
    assert req.hashes == [f"sha256:{H}", f"sha256:{H}"] and req.hashed
    assert ha.classify("git+https://h/x.git#egg=foo", 1).name == "foo"
    assert ha.classify("https://x/p.whl#sha256=" + H, 1).hashed


def test_unhashed_file_findings_are_soft(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "flask>=2\nrequests==2.31.0\nsix\n"})
    rc, rep = run(capsys, "--repo", str(repo))
    assert rules(rep) == [("unpinned", 3, "medium"), ("ranged", 1, "low"), ("missing-hash", 2, "low")]
    assert rc == 1  # unpinned is medium -> gate fails


def test_hash_mode_escalates_everything(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt":
                                f"a==1 --hash=sha256:{H}\nb==2\nc>=1\n-e ./x\ngit+https://h/r.git@main#egg=r\n./loc\n"})
    rc, rep = run(capsys, "--repo", str(repo))
    sev = {f["rule"]: f["severity"] for f in rep["findings"]}
    assert sev == {"missing-hash": "high", "ranged": "high", "editable": "high", "vcs-requirement": "high",
                   "local-path": "high"}
    assert rep["readiness"][0]["hash_mode"] is True and rep["readiness"][0]["ready"] is False
    assert rc == 1


def test_fully_hashed_file_is_ready_and_passes(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": f"--require-hashes\na==1 \\\n  --hash=sha256:{H}\n"})
    rc, rep = run(capsys, "--repo", str(repo))
    assert rc == 0 and rep["findings"] == []
    assert rep["readiness"] == [{"file": "requirements.txt", "hash_mode": True, "requirements": 1, "hashed": 1,
                                 "pinned": 1, "blockers": 0, "ready": True, "followed": []}]


def test_includes_followed_and_constraints_not_hashed(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {
        "requirements.txt": f"-r base/common.txt\n-c constraints.txt\na==1 --hash=sha256:{H}\n",
        "base/common.txt": "b==2\n",
        "constraints.txt": "urllib3<3\n",
    })
    rc, rep = run(capsys, "--repo", str(repo))
    by_path = {(f["path"], f["rule"]) for f in rep["findings"]}
    assert ("base/common.txt", "missing-hash") in by_path
    assert not any(p == "constraints.txt" for p, _ in by_path)
    roots = [r["file"] for r in rep["readiness"]]
    assert roots == ["requirements.txt"]
    assert set(rep["readiness"][0]["followed"]) == {"base/common.txt", "constraints.txt"}
    files = {f["path"]: f for f in rep["files"]}
    assert files["constraints.txt"]["constraint_only"] is True


def test_include_outside_repo_and_remote_not_followed(tmp_path, capsys) -> None:
    (tmp_path / "outside.txt").write_text("evil==1\n")
    repo = make_repo(tmp_path, {"requirements.txt": "-r ../outside.txt\n-r https://x.org/r.txt\n-r nope.txt\n"
                                                    "--requirement=/etc/passwd\n"})
    _, rep = run(capsys, "--repo", str(repo))
    assert sorted(r for r, _, _ in rules(rep)) == ["include-missing", "include-outside-repo",
                                                    "include-outside-repo", "include-remote"]
    assert all(f["path"] == "requirements.txt" for f in rep["findings"])
    assert rep["files_scanned"] == 1


def test_include_cycle_terminates(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "-r requirements-dev.txt\na==1\n",
                                "requirements-dev.txt": "-r requirements.txt\nb==1\n"})
    _, rep = run(capsys, "--repo", str(repo))
    assert rep["files_scanned"] == 2


def test_index_options(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "-i http://pypi.corp/simple\n--extra-index-url https://x/simple\n"
                                                    "--trusted-host x\n-f http://localhost/wheels\n"})
    _, rep = run(capsys, "--repo", str(repo))
    assert sorted(r for r, _, _ in rules(rep)) == ["extra-index-url", "insecure-url", "trusted-host"]


def test_bad_hashes(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "a==1 --hash=md5:abc\nb==1 --hash=sha256:zz\nc==1 --hash=x\n"})
    _, rep = run(capsys, "--repo", str(repo))
    assert sorted(r for r, _, _ in rules(rep)) == ["malformed-hash", "malformed-hash", "weak-hash"]


def test_http_direct_url_and_unhashed_url(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "p @ http://x.org/p.whl\nq @ https://x.org/q.whl#sha256=" + H + "\n"})
    _, rep = run(capsys, "--repo", str(repo))
    assert sorted(r for r, _, _ in rules(rep)) == ["direct-url", "insecure-url"]


def test_pip_tools_input_files_are_info(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.in": "flask\nrequests>=2\n"})
    _, rep = run(capsys, "--repo", str(repo), "--min-severity", "info")
    assert {f["severity"] for f in rep["findings"]} == {"info"}


def test_ignore_marker(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "six  # hash-audit: ignore\nflask  # hash-audit: ignore[ranged]\n"})
    _, rep = run(capsys, "--repo", str(repo))
    assert rules(rep) == [("unpinned", 2, "medium")] and rep["suppressed"] == 1


def test_disable_rule_and_min_severity(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "six\nflask>=1\n"})
    rc, rep = run(capsys, "--repo", str(repo), "--disable-rule", "unpinned")
    assert rules(rep) == [("ranged", 2, "low")] and rc == 0
    _, rep = run(capsys, "--repo", str(repo), "--min-severity", "medium")
    assert rules(rep) == [("unpinned", 1, "medium")]


def test_unknown_rule_is_bad_input(tmp_path) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "six\n"})
    assert main(["hash-audit", "--repo", str(repo), "--disable-rule", "nope"]) == 2


def test_explicit_nonstandard_path(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"deps/prod.lock": "six\n", "other.txt": "flask\n"})
    _, rep = run(capsys, "--repo", str(repo), "deps/prod.lock")
    assert [f["path"] for f in rep["findings"]] == ["deps/prod.lock"]


def test_text_md_sarif_and_out(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "six\n"})
    main(["hash-audit", "--repo", str(repo), "--format", "text"])
    out = capsys.readouterr().out
    assert "requirements.txt:1: medium [unpinned]" in out and "not ready" in out
    main(["hash-audit", "--repo", str(repo), "--format", "md"])
    assert "## Readiness" in capsys.readouterr().out
    target = tmp_path / "o.sarif"
    main(["hash-audit", "--repo", str(repo), "--format", "sarif", "--out", str(target)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["out"] == str(target)
    sarif = json.loads(target.read_text())
    assert sarif["runs"][0]["results"][0]["ruleId"] == "unpinned"


def test_repo_is_not_modified(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "six\n"})
    before = sorted(p.name for p in repo.rglob("*"))
    run(capsys, "--repo", str(repo))
    assert sorted(p.name for p in repo.rglob("*")) == before


def test_empty_repo(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {})
    rc, rep = run(capsys, "--repo", str(repo))
    assert rc == 0 and rep["files_scanned"] == 0 and rep["readiness"] == []


def test_make_redacts_before_truncating() -> None:
    from ariadne.features._hash_audit_common import make

    token = "ghp_" + "Zq8rT2" * 7
    f = make({"r": ("low", "", "d")}, "a.txt", 1, "r", "m", "x" * 170 + " " + token)
    assert "ghp_" not in f.code and len(f.code) <= 200


def test_includes_followed_when_scanned_through_a_symlinked_dir(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "-r base.txt\n", "base.txt": f"a==1 --hash=sha256:{H}\n"})
    link = tmp_path / "link"
    link.symlink_to(repo, target_is_directory=True)
    _, rep = run(capsys, str(link / "requirements.txt"))
    assert "include-outside-repo" not in [r for r, _, _ in rules(rep)]
    assert rep["files_scanned"] == 2


def test_url_credentials_redacted_in_messages(tmp_path, capsys) -> None:
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    repo = make_repo(tmp_path, {"requirements.txt": f"http://user:{secret}@example.org/pkg-1.0.tar.gz\n"})
    rc, rep = run(capsys, "--repo", str(repo))
    assert rc == 1 and rep["findings"]
    assert secret not in json.dumps(rep)


def test_line_numbers_ignore_form_feeds(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"requirements.txt": "# section\x0cheader\nrequests\n"})
    _, rep = run(capsys, "--repo", str(repo))
    assert ("unpinned", 2, "medium") in rules(rep)


def test_make_redacts_message_too() -> None:
    from ariadne.features._hash_audit_common import make

    token = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    f = make({"r": ("low", "", "d")}, "a.txt", 1, "r", f"credential {token} in URL", "x")
    assert token not in f.message and f.message.startswith("credential ") and "in URL" in f.message
