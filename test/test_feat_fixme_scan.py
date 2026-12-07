"""Tests for the fixmes feature (``ariadne fixmes``)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _fixme_scan_comments as fc
from ariadne.features import fixme_scan as fs

from _support import write_file as _write

PY = '''"""Module docstring with TODO: not a comment."""
x = "# FIXME inside a string"
# TODO(alice): refactor this, see JIRA-42
y = 1  # FIXME: broken on windows #123
# XXX
# HACK @bob: temporary 2024-01-31
# BUG(PROJ-7, carol): crashes
# not a DEBUG or TODOS marker
# see the TODO list
# todo: lower case
'''


def _repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    _write(r, "pkg/a.py", PY)
    _write(r, "web/app.js", "const s = '// TODO not me';\n// TODO: js line\n/* FIXME block\n * XXX second */\n"
                            "const t = `\n// TODO in template\n`;\n")
    _write(r, "conf/settings.yaml", "key: 'value # TODO not me'\n# TODO(dave): yaml comment\n")
    _write(r, "db/schema.sql", "SELECT 1; -- FIXME: slow query\n")
    _write(r, "docs/readme.md", "Text TODO not a comment\n<!-- TODO: md comment -->\n")
    _write(r, "docs/index.rst", ".. TODO: rst comment\n.. todo:: write docs\n.. note:: TODO not\n")
    _write(r, "Makefile", "all:\n\t# HACK: make\n")
    _write(r, "data.bin", "TODO")
    _write(r, ".venv/lib/x.py", "# TODO venv\n")
    return r


def _opts(**kw: object) -> dict:
    return {**fs.DEFAULTS, **kw}


def _scan(r: Path, **kw: object) -> list[fs.Item]:
    return fs.scan(r, [r], _opts(**kw))[0]


def _at(items: list[fs.Item], path: str) -> list[tuple[int, str]]:
    return [(i.line, i.tag) for i in items if i.path == path]


def test_python_only_comments(tmp_path: Path) -> None:
    items = _scan(_repo(tmp_path))
    assert _at(items, "pkg/a.py") == [(3, "TODO"), (4, "FIXME"), (5, "XXX"), (6, "HACK"), (7, "BUG")]


def test_author_and_ticket_parsing(tmp_path: Path) -> None:
    by_line = {i.line: i for i in _scan(_repo(tmp_path)) if i.path == "pkg/a.py"}
    assert by_line[3].author == "alice" and by_line[3].tickets == ["JIRA-42"]
    assert by_line[3].text == "refactor this, see JIRA-42"
    assert by_line[4].tickets == ["#123"] and by_line[4].author is None
    assert by_line[6].author == "bob" and by_line[6].date == "2024-01-31"
    assert by_line[7].author == "carol" and by_line[7].tickets == ["PROJ-7"]


def test_owner_and_tickets_unit() -> None:
    assert fs.owner_and_tickets("me, 2025-02-03", "see https://github.com/o/r/issues/9") == (
        "me", ["https://github.com/o/r/issues/9"], "2025-02-03")
    assert fs.owner_and_tickets(None, "@zed fix") == ("zed", [], None)


def test_ignore_case_and_anywhere(tmp_path: Path) -> None:
    r = _repo(tmp_path)
    assert (10, "TODO") in _at(_scan(r, ignore_case=True), "pkg/a.py")
    assert (9, "TODO") in _at(_scan(r, anywhere=True), "pkg/a.py")
    assert (8, "TODO") not in _at(_scan(r, anywhere=True, ignore_case=True), "pkg/a.py")


def test_js_comments_skip_strings_and_templates(tmp_path: Path) -> None:
    assert _at(_scan(_repo(tmp_path)), "web/app.js") == [(2, "TODO"), (3, "FIXME"), (4, "XXX")]


def test_hash_sql_markup_rst_makefile(tmp_path: Path) -> None:
    items = _scan(_repo(tmp_path))
    assert _at(items, "conf/settings.yaml") == [(2, "TODO")]
    assert _at(items, "db/schema.sql") == [(1, "FIXME")]
    assert _at(items, "docs/readme.md") == [(2, "TODO")]
    assert _at(items, "docs/index.rst") == [(1, "TODO"), (2, "TODO")]
    assert _at(items, "Makefile") == [(2, "HACK")]


def test_block_comment_text_trimmed(tmp_path: Path) -> None:
    items = [i for i in _scan(_repo(tmp_path)) if i.path in ("web/app.js", "docs/readme.md")]
    assert [i.text for i in items] == ["md comment", "js line", "block", "second"]


def test_skips_unknown_binary_and_venv(tmp_path: Path) -> None:
    paths = {i.path for i in _scan(_repo(tmp_path))}
    assert "data.bin" not in paths and not any(p.startswith(".venv") for p in paths)


def test_custom_tags(tmp_path: Path) -> None:
    r = tmp_path / "r"
    _write(r, "a.py", "# NOTE: x\n# TODO: y\n")
    assert [i.tag for i in _scan(r, tags=["NOTE"])] == ["NOTE"]


def test_syntax_for() -> None:
    assert fc.syntax_for("a/b.py") is fc.PYTHON
    assert fc.syntax_for("Dockerfile.dev") is fc.HASH
    assert fc.syntax_for("requirements-dev.txt") is fc.HASH
    assert fc.syntax_for("x.tsx") is fc.JS
    assert fc.syntax_for("notes.txt") is None


def test_python_fallback_on_tokenize_error() -> None:
    got = list(fc.python_comments('x = """unterminated\n# TODO inside\n'))
    assert isinstance(got, list)


def test_group_by(tmp_path: Path) -> None:
    items = [i.to_dict() for i in _scan(_repo(tmp_path))]
    tags = {g["key"]: g["count"] for g in fs.group(items, "tag")}
    assert tags["TODO"] >= 5 and tags["BUG"] == 1
    authors = {g["key"] for g in fs.group(items, "author")}
    assert {"alice", "bob", "carol", "dave", "(unassigned)"} <= authors
    tickets = {g["key"] for g in fs.group(items, "ticket")}
    assert {"JIRA-42", "#123", "PROJ-7", "(no ticket)"} <= tickets


def test_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["fixmes", "--repo", str(_repo(tmp_path)), "--group-by", "file"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert rep["summary"]["n_items"] == 14
    assert rep["summary"]["with_author"] == 4 and rep["group_by"] == "file"
    assert rep["blame"] == {"requested": False}


def test_cli_text_grouped(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["fixmes", "--repo", str(_repo(tmp_path)), "--format", "text", "--group-by", "tag"])
    out = capsys.readouterr().out
    assert "== TODO" in out and "pkg/a.py:3: TODO [@alice, JIRA-42] refactor this" in out


def test_cli_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["fixmes", "--repo", str(_repo(tmp_path)), "--format", "md", "--group-by", "author"])
    out = capsys.readouterr().out
    assert out.startswith("# TODO / FIXME markers") and "| Author | Count | Tags |" in out


def test_cli_tag_filter_and_fail_on(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = _repo(tmp_path)
    rc = main(["fixmes", "--repo", str(r), "--tag", "BUG", "--fail-on", "BUG"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1 and rep["summary"]["by_tag"] == {"BUG": 1}
    assert main(["fixmes", "--repo", str(r), "--tag", "BUG", "--fail-on", "FIXME"]) == 0


def test_cli_bad_tag(tmp_path: Path) -> None:
    assert main(["fixmes", "--repo", str(_repo(tmp_path)), "--tag", "not a tag"]) == 2


def test_min_age_requires_age(tmp_path: Path) -> None:
    assert main(["fixmes", "--repo", str(_repo(tmp_path)), "--min-age", "3"]) == 2


def test_bad_now(tmp_path: Path) -> None:
    assert main(["fixmes", "--repo", str(_repo(tmp_path)), "--now", "yesterday"]) == 2


def test_age_skipped_outside_git(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = _repo(tmp_path)
    rc = main(["fixmes", "--repo", str(r), "--age", "--set", "guard.allow=[]"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and rep["blame"]["available"] is False and rep["blame"]["reason"]
    assert all(i["blame"] is None for i in rep["items"])


def test_parse_blame() -> None:
    sha = "a" * 40
    out = (f"{sha} 3 7 1\nauthor Ann\nauthor-time 1700000000\nboundary\nfilename x.py\n\t# TODO x\n"
           f"{'0' * 40} 1 9 1\nauthor Not Committed Yet\nauthor-time 1800000000\n\t# FIXME\n")
    got = fs.parse_blame(out)
    assert got[7] == {"commit": sha, "author": "Ann", "time": 1700000000, "boundary": True}
    assert got[9]["commit"] == "0" * 40


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_age_with_git_blame(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = tmp_path / "g"
    _write(r, "a.py", "x = 1\n# TODO(ann): old one\n")
    env = {"GIT_AUTHOR_DATE": "2020-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2020-01-01T00:00:00Z",
           "GIT_AUTHOR_NAME": "Ann", "GIT_AUTHOR_EMAIL": "a@example.invalid",
           "GIT_COMMITTER_NAME": "Ann", "GIT_COMMITTER_EMAIL": "a@example.invalid",
           "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    for argv in (["git", "init", "-q"], ["git", "add", "a.py"], ["git", "commit", "-q", "-m", "init"]):
        subprocess.run(argv, cwd=r, check=True, env=env, capture_output=True)
    _write(r, "a.py", "x = 1\n# TODO(ann): old one\n# FIXME: new uncommitted\n")
    rc = main(["fixmes", "--repo", str(r), "--age", "--now", "2020-01-31"])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and rep["blame"]["available"] is True
    old, new = rep["items"]
    assert old["blame"]["age_days"] == 30 and old["blame"]["author"] == "Ann" and old["blame"]["date"] == "2020-01-01"
    assert new["blame"]["uncommitted"] is True and new["blame"]["age_days"] is None
    rc = main(["fixmes", "--repo", str(r), "--age", "--now", "2020-01-31", "--min-age", "10", "--format", "text"])
    out = capsys.readouterr().out
    assert "old one" in out and "new uncommitted" not in out and "[@ann, 30d]" in out


def test_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dest = tmp_path / "o" / "f.md"
    rc = main(["fixmes", "--repo", str(_repo(tmp_path)), "--format", "md", "--out", str(dest)])
    summary = json.loads(capsys.readouterr().out)
    assert rc == 0 and dest.exists() and summary["n_items"] == 14


def test_max_items(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["fixmes", "--repo", str(_repo(tmp_path)), "--set", "features.fixmes.max_items=2"])
    rep = json.loads(capsys.readouterr().out)
    assert len(rep["items"]) == 2 and rep["summary"]["truncated"] is True


def test_redacts_secrets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = tmp_path / "s"
    _write(r, "a.py", "# TODO: rotate ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8" + "\n")
    main(["fixmes", "--repo", str(r)])
    assert "a1B2c3D4e5F6g7H8i9J0" not in capsys.readouterr().out


def test_secret_straddling_the_200_char_cut_is_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = tmp_path / "s"
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    _write(r, "a.py", "# TODO: " + "x" * 185 + " " + secret + "\n")
    main(["fixmes", "--repo", str(r)])
    assert "ghp_a1B2" not in capsys.readouterr().out


def test_line_numbers_match_ast_with_form_feed_and_cr() -> None:
    assert [c[0] for c in fc.comments("x = 1\x0c\n# TODO a\n", fc.PYTHON)] == [2]
    assert [c[0] for c in fc.comments("a\x0c\n// TODO b\n", fc.C_LIKE)] == [2]
    assert [c[0] for c in fc.comments("x = 1\r# TODO c\r", fc.PYTHON)] == [2]
