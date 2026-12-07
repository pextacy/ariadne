"""Tests for the ``blame`` feature (ariadne/features/blame_sites.py + _blame_sites_git.py).

The git repository used here is written object by object in Python (zlib-compressed loose objects,
refs and HEAD), so the tests never run a git command that writes anything; the feature itself only
runs read-only git (rev-parse, blame --porcelain, log -1) through the guard.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zlib
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import blame_sites as bs
from ariadne.features import _blame_sites_git as bg

from _support import run_cli_text as run_cli

HAS_GIT = shutil.which("git") is not None
needs_git = pytest.mark.skipif(not HAS_GIT, reason="git is not installed")

DAY = 86400
T0 = 1_700_000_000           # 2023-11-14
T1 = T0 + 400 * DAY          # 400 days later
V1 = "import requests\n\n\ndef get(u):\n    return requests.get(u)\n"
V2 = "import requests\n\n\ndef get(u):\n    return requests.get(u, timeout=5)\n\n\ndef post(u):\n    return requests.post(u)\n"
README = "hello\n"


def _obj(gitdir: Path, kind: str, body: bytes) -> str:
    data = f"{kind} {len(body)}\0".encode() + body
    sha = hashlib.sha1(data).hexdigest()
    path = gitdir / "objects" / sha[:2] / sha[2:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zlib.compress(data))
    return sha


def _tree(gitdir: Path, entries: dict[str, object]) -> str:
    """entries: name -> bytes (blob) or dict (subtree)."""
    items = []
    for name, val in entries.items():
        if isinstance(val, dict):
            items.append((name + "/", b"40000 " + name.encode() + b"\0" + bytes.fromhex(_tree(gitdir, val))))
        else:
            sha = _obj(gitdir, "blob", val)  # type: ignore[arg-type]
            items.append((name, b"100644 " + name.encode() + b"\0" + bytes.fromhex(sha)))
    return _obj(gitdir, "tree", b"".join(i[1] for i in sorted(items)))


def _commit(gitdir: Path, tree: str, parent: str | None, who: str, mail: str, ts: int, msg: str) -> str:
    lines = [f"tree {tree}"] + ([f"parent {parent}"] if parent else [])
    lines += [f"author {who} <{mail}> {ts} +0000", f"committer {who} <{mail}> {ts} +0000", "", msg, ""]
    return _obj(gitdir, "commit", "\n".join(lines).encode())


def make_repo(root: Path) -> Path:
    """Two commits: Ada writes pkg/api.py (T0), Bob extends it (T1). Working tree = second commit."""
    repo = root / "repo"
    gitdir = repo / ".git"
    (gitdir / "refs" / "heads").mkdir(parents=True)
    (gitdir / "objects").mkdir(exist_ok=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/main\n")
    (gitdir / "config").write_text("[core]\n\trepositoryformatversion = 0\n\tbare = false\n")
    t1 = _tree(gitdir, {"pkg": {"api.py": V1.encode()}, "README": README.encode()})
    c1 = _commit(gitdir, t1, None, "Ada Lovelace", "ada@example.com", T0, "add api")
    t2 = _tree(gitdir, {"pkg": {"api.py": V2.encode()}, "README": README.encode()})
    c2 = _commit(gitdir, t2, c1, "Bob Builder", "bob@corp.example.org", T1, "timeouts and post")
    (gitdir / "refs" / "heads" / "main").write_text(c2 + "\n")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "api.py").write_text(V2)
    (repo / "README").write_text(README)
    return repo


def make_run(root: Path, repo: Path, sites: list[dict]) -> Path:
    run = root / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def site(path: str, line: int, snippet: str = "", risk: str = "medium", status: str = "skipped") -> dict:
    return {"id": f"{path}#{line}", "path": path, "line": line, "snippet": snippet, "risk": risk, "status": status}


SITES = [
    site("pkg/api.py", 1, "import requests", "low", "applied"),
    site("pkg/api.py", 5, "return requests.get(u, timeout=5)", "high"),
    site("pkg/api.py", 9, "return requests.post(u)"),
]


@pytest.mark.parametrize("mail, masked", [
    ("<jane.doe@example.com>", "j***@e***.com"),
    ("bob@corp.example.org", "b***@c***.org"),
    ("x@localhost", "x***@l***"),
    ("not-an-email", "***"),
    ("", ""),
])
def test_mask_email(mail: str, masked: str) -> None:
    assert bs.mask_email(mail) == masked


def test_author_key_stable_and_not_the_email() -> None:
    k = bs.author_key("Ada", "<Ada@Example.com>")
    assert k == bs.author_key("Someone", "ada@example.com")
    assert "example" not in k and len(k) == 10
    assert bs.author_key("Ada", "") == bs.author_key("ada", "")


def test_age_buckets() -> None:
    edges = [30, 90, 365]
    assert bs.bucket_labels(edges) == ["<30d", "30-90d", "90-365d", ">=365d"]
    assert bs.age_bucket(0, edges) == "<30d"
    assert bs.age_bucket(30, edges) == "30-90d"
    assert bs.age_bucket(400, edges) == ">=365d"
    assert bs.age_bucket(None, edges) == "uncommitted"


def test_parse_now() -> None:
    assert bs.parse_now("2023-11-14") == 1699920000
    assert bs.parse_now(None) is None
    with pytest.raises(ValueError):
        bs.parse_now("yesterday")


def test_parse_porcelain_multiple_ranges_and_reused_commit() -> None:
    a, b = "a" * 40, "b" * 40
    text = "\n".join([
        f"{a} 1 1 1", "author Ada", "author-mail <ada@x.org>", "author-time 100", "summary first", "boundary",
        "filename f.py", "\timport requests",
        f"{b} 5 5 1", "author Bob", "author-mail <bob@x.org>", "author-time 200", "summary second",
        "filename f.py", "\t    return 1",
        f"{a} 2 9 1", "filename f.py", "\tx = 2", ""])
    res = bs.parse_porcelain(text)
    assert sorted(res.lines) == [1, 5, 9]
    assert res.lines[9].sha == a and res.lines[9].content == "x = 2"
    assert res.commits[a]["author"] == "Ada" and res.commits[a]["boundary"] == "1"
    assert res.commits[b]["summary"] == "second"


def test_options_validation() -> None:
    assert bs.options({})["age_buckets_days"] == [30, 90, 180, 365, 730]
    for bad in ([], [90, 30], [0, 5], "x"):
        with pytest.raises(ValueError):
            bs.options({"features": {"blame": {"age_buckets_days": bad}}})


def test_readonly_argv_filter() -> None:
    assert bg.is_readonly(["git", "blame", "--porcelain", "-L", "1,1", "--", "f"])
    assert bg.is_readonly(["git", "apply", "--check", "x.patch"])
    assert not bg.is_readonly(["git", "apply", "x.patch"])
    assert not bg.is_readonly(["git", "apply", "--check", "--index", "x.patch"])
    assert not bg.is_readonly(["git", "commit", "-m", "x"])
    assert not bg.is_readonly(["git", "push"])
    assert not bg.is_readonly(["git", "blame", "f"])        # only the porcelain form


def test_run_git_refuses_writes_before_the_guard() -> None:
    class Boom:
        def run(self, *a, **k):  # pragma: no cover - must not be reached
            raise AssertionError("guard reached")
    with pytest.raises(bg.GitUnavailable, match="non read-only"):
        bg.run_git(Boom(), ["git", "reset", "--hard"], Path("."), 5)


def test_readonly_guard_only_adds_readonly_prefixes(tmp_path: Path) -> None:
    cfg = {"guard": {"allow": [["git", "status"]], "deny_patterns": [r"git\s+commit"]}}
    g = bg.readonly_guard(cfg, tmp_path)
    assert ["git", "blame", "--porcelain"] in g.allow and ["git", "status"] in g.allow
    assert cfg["guard"]["allow"] == [["git", "status"]]          # caller's config untouched
    assert not g.check_command(["git", "commit", "-m", "x"], tmp_path).allowed
    assert not g.check_command(["git", "blame", "--porcelain", "--output=x", "f"], tmp_path).allowed
    assert g.check_command(["git", "blame", "--porcelain", "-L", "1,1", "--", "f"], tmp_path).allowed


@needs_git
def test_blame_report_authors_ages_and_masking(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    run = make_run(tmp_path, repo, SITES)
    rep = bs.build_report({}, run, None, rev="HEAD", now=None, statuses=[], opts=bs.options({}))
    assert rep["git"]["available"] and rep["git"]["shallow"] is False
    assert rep["n_blamed"] == 3 and rep["n_errors"] == 0
    rows = {r["line"]: r for r in rep["sites"]}
    assert rows[1]["author"] == "Ada Lovelace" and rows[1]["age_days"] == 400
    assert rows[5]["author"] == "Bob Builder" and rows[5]["age_days"] == 0
    assert rows[9]["summary"] == "timeouts and post"
    assert rows[1]["email"] == "a***@e***.com"
    assert all(r["snippet_match"] for r in rep["sites"])
    dump = json.dumps(rep)
    assert "ada@example.com" not in dump and "bob@corp" not in dump
    authors = {a["author"]: a for a in rep["by_author"]}
    assert authors["Bob Builder"]["sites"] == 2 and authors["Ada Lovelace"]["sites"] == 1
    assert authors["Bob Builder"]["risk"] == {"high": 1, "medium": 1}
    buckets = {b["bucket"]: b["sites"] for b in rep["by_age"]}
    assert buckets["<30d"] == 2 and buckets["365-730d"] == 1
    assert rep["reference_date"] == "2024-12-18"
    assert [c["sites"] for c in rep["by_commit"]] == [2, 1]


@needs_git
def test_now_overrides_reference(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    run = make_run(tmp_path, repo, SITES)
    rep = bs.build_report({}, run, None, rev="HEAD", now=T1 + 10 * DAY, statuses=[], opts=bs.options({}))
    assert {r["line"]: r["age_days"] for r in rep["sites"]} == {1: 410, 5: 10, 9: 10}


@needs_git
def test_blame_older_rev_and_out_of_range_line(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    run = make_run(tmp_path, repo, SITES)
    rep = bs.build_report({}, run, None, rev="HEAD~1", now=None, statuses=[], opts=bs.options({}))
    rows = {r["line"]: r for r in rep["sites"]}
    assert rows[1]["blamed"] and rows[1]["author"] == "Ada Lovelace" and rows[1]["age_days"] == 0
    assert rows[5]["snippet_match"] is False          # line changed after HEAD~1
    assert not rows[9]["blamed"] and rows[9]["error"]  # file had 5 lines at HEAD~1
    assert rep["n_errors"] == 1
    assert any("no longer match" in n for n in rep["notes"])


@needs_git
def test_working_tree_uncommitted_line(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "pkg" / "api.py").write_text(V2.replace("requests.post(u)", "requests.post(u, json=1)"))
    run = make_run(tmp_path, repo, SITES)
    rep = bs.build_report({}, run, None, rev=None, now=T1, statuses=[], opts=bs.options({}))
    rows = {r["line"]: r for r in rep["sites"]}
    assert rows[9]["author"] == "(uncommitted)" and rows[9]["commit"] is None
    assert rows[9]["age_bucket"] == "uncommitted"
    assert any(b["bucket"] == "uncommitted" for b in rep["by_age"])


@needs_git
def test_status_filter_and_missing_file(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    run = make_run(tmp_path, repo, [*SITES, site("pkg/gone.py", 3), site("../escape.py", 1)])
    rep = bs.build_report({}, run, None, rev="HEAD", now=None, statuses=["skipped"], opts=bs.options({}))
    assert rep["n_sites"] == 4
    errs = {r["path"]: r["error"] for r in rep["sites"] if not r["blamed"]}
    assert set(errs) == {"pkg/gone.py", "../escape.py"}
    assert "unsafe path" in errs["../escape.py"]


@needs_git
def test_cli_json_md_text_anonymize_and_out(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    run = make_run(tmp_path, repo, SITES)
    rc, out = run_cli(capsys, "blame", "--run", str(run), "--anonymize")
    data = json.loads(out)
    assert rc == 0
    names = {a["author"] for a in data["by_author"]}
    assert names == {"author-1", "author-2"}
    assert data["by_author"][0]["author"] == "author-1" and data["by_author"][0]["sites"] == 2
    assert "Lovelace" not in out and "Builder" not in out
    assert all(r.get("email") is None for r in data["sites"])
    rc, md = run_cli(capsys, "blame", "--run", str(run), "--format", "md", "--out", str(tmp_path / "b.md"))
    assert rc == 0 and "## By author" in md and "| Bob Builder |" in md
    assert (tmp_path / "b.md").read_text().startswith("# Blame")
    rc, text = run_cli(capsys, "blame", "--run", str(run), "--format", "text", "--top", "1")
    assert rc == 0 and "pkg/api.py:9" in text and "Ada" not in text.split("age buckets")[0]


@needs_git
def test_deterministic_output(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    run = make_run(tmp_path, repo, SITES)
    _, a = run_cli(capsys, "blame", "--run", str(run))
    _, b = run_cli(capsys, "blame", "--run", str(run))
    assert a == b


@needs_git
def test_repo_is_not_modified(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    run = make_run(tmp_path, repo, SITES)
    before = sorted((p.relative_to(repo).as_posix(), p.stat().st_mtime_ns) for p in repo.rglob("*") if p.is_file())
    run_cli(capsys, "blame", "--run", str(run))
    after = sorted((p.relative_to(repo).as_posix(), p.stat().st_mtime_ns) for p in repo.rglob("*") if p.is_file())
    assert before == after


def test_not_a_git_repo_is_graceful(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "plain"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "api.py").write_text(V2)
    # make sure no parent directory is a git work tree either
    if HAS_GIT:
        try:
            bg.work_tree_root(bg.readonly_guard({}, repo), repo, 10)
            pytest.skip("tmp_path is inside a git work tree")
        except bg.GitUnavailable:
            pass
    run = make_run(tmp_path, repo, SITES)
    rc, out = run_cli(capsys, "blame", "--run", str(run))
    data = json.loads(out)
    assert rc == 0
    assert data["git"]["available"] is False and "not" in data["git"]["reason"]
    assert data["sites"] == [] and data["notes"]
    rc, text = run_cli(capsys, "blame", "--run", str(run), "--format", "text")
    assert rc == 0 and "git unavailable" in text


def test_guard_blocked_git_is_graceful(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    run = make_run(tmp_path, repo, SITES)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"guard": {"allow": [], "deny_patterns": [r"git\s+rev-parse"]}}))
    rc, out = run_cli(capsys, "blame", "--run", str(run), "--config", str(cfg))
    data = json.loads(out)
    assert rc == 0 and data["git"]["available"] is False and "guard blocked" in data["git"]["reason"]


@pytest.mark.parametrize("argv", [
    ["--rev=--output=x"],
    ["--rev", "HEAD;rm"],
    ["--now", "soon"],
    ["--top", "-1"],
])
def test_bad_input_exit_2(tmp_path: Path, argv: list[str]) -> None:
    run = make_run(tmp_path, tmp_path, SITES)
    assert main(["blame", "--run", str(run), *argv]) == 2


def test_missing_run_exit_2(tmp_path: Path) -> None:
    assert main(["blame", "--run", str(tmp_path / "nope")]) == 2


def test_feature_registered() -> None:
    from ariadne.features import catalog

    cat = catalog()
    assert any(f["name"] == "blame" and f["commands"] == ["blame"] for f in cat["features"])
    assert "blame_sites" not in cat["errors"]
