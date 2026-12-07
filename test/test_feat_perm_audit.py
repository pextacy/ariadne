"""Tests for the ``perm-audit`` feature (ariadne/features/perm_audit.py)."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import perm_audit as pa

OPTS = {**pa.DEFAULTS}
FILE = stat.S_IFREG
DIR = stat.S_IFDIR


def _rules(rel: str, mode: int, head: bytes = b"", size: int = 10, **kw) -> list[tuple[str, str]]:
    return [(f.rule, f.severity) for f in pa.check_entry(rel, kw.pop("kind", "file"), mode, size, head, OPTS, **kw)]


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "r"
    (repo / "scripts").mkdir(parents=True)
    (repo / "pkg").mkdir()
    files = {
        "scripts/run.sh": (b"#!/bin/sh\r\necho hi\r\n", 0o755),
        "scripts/tool": (b"#!/usr/bin/env python3\nprint(1)\n", 0o644),
        "notes.txt": (b"just text\n", 0o755),
        "pkg/__init__.py": (b"", 0o644),
        "pkg/cli.py": (b"#!/usr/bin/env python\n", 0o644),
        "open.cfg": (b"x=1\n", 0o666),
        "ok.sh": (b"#!/bin/bash\necho ok\n", 0o755),
    }
    for rel, (data, mode) in files.items():
        p = repo / rel
        p.write_bytes(data)
        os.chmod(p, mode)
    return repo


def test_world_writable_file_and_sticky_dir() -> None:
    assert _rules("a.txt", FILE | 0o646) == [("world-writable", "high")]
    assert _rules("tmp", DIR | 0o777, kind="dir") == [("world-writable", "high")]
    assert _rules("tmp", DIR | 0o1777, kind="dir") == [("world-writable", "medium")]


def test_setuid_setgid() -> None:
    rules = _rules("bin/x", FILE | 0o6755, head=b"\x7fELF....")
    assert ("setuid", "high") in rules and ("setgid", "high") in rules


def test_exec_bit_rules() -> None:
    assert _rules("README.md", FILE | 0o755, head=b"# Title\n") == [("exec-non-script", "low")]
    assert _rules("bin/tool", FILE | 0o755, head=b"\x7fELF\x02") == []
    assert _rules("bin/tool", FILE | 0o755, head=b"\xcf\xfa\xed\xfe") == []  # Mach-O
    assert _rules("do.sh", FILE | 0o755, head=b"echo hi\n") == []            # known executable suffix
    assert _rules("empty", FILE | 0o755, head=b"", size=0) == []


def test_shebang_without_exec() -> None:
    assert _rules("tool", FILE | 0o644, head=b"#!/bin/sh\n") == [("shebang-not-exec", "low")]
    assert _rules("pkg/m.py", FILE | 0o644, head=b"#!/usr/bin/env python\n", in_package=True) == \
        [("shebang-not-exec", "info")]
    assert _rules("tool", FILE | 0o700, head=b"#!/bin/sh\n") == []


def test_crlf_shell_detection() -> None:
    assert ("crlf-shell-script", "medium") in _rules("x.sh", FILE | 0o755, head=b"echo a\r\necho b\r\n")
    assert ("crlf-shell-script", "medium") in _rules("x", FILE | 0o755, head=b"#!/usr/bin/env bash\r\nls\r\n")
    assert _rules("x.py", FILE | 0o755, head=b"#!/usr/bin/env python\r\nprint()\r\n") == []
    assert _rules("x.bat", FILE | 0o644, head=b"echo a\r\n") == []


def test_large_file_threshold() -> None:
    assert _rules("big.bin", FILE | 0o644, size=6 * 1024 * 1024) == [("large-file", "low")]
    assert _rules("big.bin", FILE | 0o644, size=4 * 1024 * 1024) == []


def test_symlink_findings() -> None:
    assert _rules("l", stat.S_IFLNK | 0o777, kind="symlink", link_target="/etc/passwd", link_outside=True) == \
        [("symlink-outside-repo", "medium")]
    assert _rules("l", stat.S_IFLNK | 0o777, kind="symlink", link_target="gone", link_dangling=True) == \
        [("dangling-symlink", "low")]
    assert _rules("l", stat.S_IFLNK | 0o777, kind="symlink", link_target="a.txt") == []


def test_audit_real_tree(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "out_link").symlink_to(tmp_path)               # outside the repo
    (repo / "in_link").symlink_to(repo / "notes.txt")      # inside: fine
    (repo / "broken").symlink_to(repo / "nope")
    report = pa.audit(repo, [repo], {**OPTS, "include": [], "exclude": [], "exclude_dirs": []})
    got = {(f["path"], f["rule"]) for f in report["findings"]}
    assert {("scripts/run.sh", "crlf-shell-script"), ("scripts/tool", "shebang-not-exec"),
            ("notes.txt", "exec-non-script"), ("open.cfg", "world-writable"), ("out_link", "symlink-outside-repo"),
            ("broken", "dangling-symlink"), ("pkg/cli.py", "shebang-not-exec")} == got
    assert report["entries"]["symlinks"] == 3 and not report["ok"]


def test_skips_git_and_venv(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "hook").write_text("x")
    os.chmod(repo / ".git" / "hook", 0o777)
    (repo / "env1").mkdir()
    (repo / "env1" / "pyvenv.cfg").write_text("home=x")
    (repo / "env1" / "bad").write_text("x")
    os.chmod(repo / "env1" / "bad", 0o777)
    report = pa.audit(repo, [repo], {**OPTS, "include": [], "exclude": [], "exclude_dirs": []})
    assert report["findings"] == []


def test_cli_json_md_and_exit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    assert main(["perm-audit", "--repo", str(repo)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["counts"]["by_rule"]["world-writable"] == 1
    assert main(["perm-audit", "--repo", str(repo), "--exclude", "open.cfg", "--exclude", "scripts/",
                 "--format", "md"]) == 0
    md = capsys.readouterr().out
    assert md.startswith("# Permission audit") and "notes.txt" in md and "run.sh" not in md


def test_cli_fix_plan_never_executes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path)
    before = {p: p.stat().st_mode for p in repo.rglob("*") if not p.is_symlink()}
    main(["perm-audit", "--repo", str(repo), "--fix-plan"])
    plan = capsys.readouterr().out
    assert plan.startswith("#!/bin/sh")
    assert "chmod o-w open.cfg" in plan and "chmod a-x notes.txt" in plan and "chmod +x scripts/tool" in plan
    assert "# convert to LF" in plan
    assert before == {p: p.stat().st_mode for p in repo.rglob("*") if not p.is_symlink()}


def test_cli_quotes_odd_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    odd = repo / "a b;rm -rf x.txt"
    odd.write_text("t")
    os.chmod(odd, 0o666)
    main(["perm-audit", "--repo", str(repo), "--fix-plan"])
    assert "chmod o-w 'a b;rm -rf x.txt'" in capsys.readouterr().out


def test_cli_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "data.bin").write_bytes(b"\0" * 2048)
    assert main(["perm-audit", "--repo", str(repo), "--large-mb", "0.001", "--fail-on", "low"]) == 1
    assert json.loads(capsys.readouterr().out)["counts"]["by_rule"] == {"large-file": 1}
    assert main(["perm-audit", "--repo", str(repo), "--large-mb", "0"]) == 2
    assert main(["perm-audit", "--repo", str(tmp_path / "missing")]) == 2
    out = tmp_path / "perm.json"
    assert main(["perm-audit", "--repo", str(repo), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["ok"]


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["perm-audit", "--help"])
    assert e.value.code == 0 and "--fix-plan" in capsys.readouterr().out


def test_fix_plan_cannot_be_hijacked_by_file_names(tmp_path: Path) -> None:
    # regression: a newline in a file name ended the "# path" comment and turned the rest of the
    # name into a shell command; a leading "-" made the file name a chmod option
    repo = tmp_path / "r"
    repo.mkdir()
    evil = repo / "x\ntouch PWNED #"
    evil.write_bytes(b"data")
    os.chmod(evil, 0o666)
    dash = repo / "-R"
    dash.write_bytes(b"data")
    os.chmod(dash, 0o666)
    script = pa.render_fix_plan(pa.audit(repo, [repo], {**OPTS, "include": [], "exclude": [],
                                                        "exec_ok_suffixes": []}))
    commands = [ln for ln in script.splitlines() if ln and not ln.startswith("#")]
    assert all(ln.startswith(("cd ", "chmod ")) for ln in commands), commands
    assert "chmod o-w ./-R" in commands
