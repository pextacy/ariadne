"""Tests for ``ariadne drift`` (ariadne/features/drift_check.py): tiny tmp repos and run dirs."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import drift_check as D

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"
BASE_API = "import requests\n\n\ndef get(url):\n    return requests.get(url)\n"
POST_API = "import httpx\n\n\ndef get(url):\n    return httpx.get(url)\n"
BASE_UTIL = "def helper():\n    return 1\n"
NEW_FILE = "NEW = True\n"


def _diff(rel: str, before: str | None, after: str | None) -> str:
    a = f"a/{rel}" if before is not None else "/dev/null"
    b = f"b/{rel}" if after is not None else "/dev/null"
    lines = difflib.unified_diff((before or "").splitlines(True), (after or "").splitlines(True),
                                 fromfile=a, tofile=b)
    return "".join(ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n" for ln in lines)


def _snapshot(root: Path, files: dict[str, str | None]) -> None:
    snap = root / "s001"
    (snap / "files").mkdir(parents=True)
    for rel, text in files.items():
        if text is not None:
            (snap / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
            (snap / "files" / rel).write_text(text)
    (snap / "manifest.json").write_text(json.dumps({
        "existing": [r for r, t in files.items() if t is not None],
        "missing": [r for r, t in files.items() if t is None], "new_dirs": []}))


def _setup(tmp_path: Path, *, snapshots: bool = True, patch: bool = True) -> tuple[Path, Path]:
    """Repo in its post-run state: api.py migrated, new.py created, util.py snapshotted but unchanged."""
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "api.py").write_text(POST_API)
    (repo / "pkg" / "util.py").write_text(BASE_UTIL)
    (repo / "pkg" / "new.py").write_text(NEW_FILE)
    run = tmp_path / "run"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"repo": str(repo), "dry_run": False, "branch": "ariadne/x"}))
    if patch:
        (run / "diff.patch").write_text(_diff("pkg/api.py", BASE_API, POST_API) + _diff("pkg/new.py", None, NEW_FILE))
    if snapshots:
        _snapshot(run / "baseline" / "snapshots", {"pkg/api.py": BASE_API, "pkg/util.py": BASE_UTIL,
                                                   "pkg/new.py": None})
    return repo, run


def _states(report: dict) -> dict[str, str]:
    return {f["path"]: f["state"] for f in report["files"]}


def test_clean_repo_has_no_drift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, run = _setup(tmp_path)
    assert main(["drift", "--run-dir", str(run)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert _states(report) == {"pkg/api.py": "unchanged", "pkg/new.py": "unchanged", "pkg/util.py": "unchanged"}
    assert report["drift"] is False and report["counts"]["unchanged"] == 3
    api = next(f for f in report["files"] if f["path"] == "pkg/api.py")
    assert api["sha256"]["current"] == hashlib.sha256(POST_API.encode()).hexdigest()
    assert api["sha256"]["baseline"] == hashlib.sha256(BASE_API.encode()).hexdigest()
    assert api["in_diff"] is True and api["source"] == "snapshot baseline/s001"
    util = next(f for f in report["files"] if f["path"] == "pkg/util.py")
    assert util["in_diff"] is False


def test_modified_after_run_with_line_diff(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, run = _setup(tmp_path)
    (repo / "pkg" / "api.py").write_text(POST_API + f"TOKEN = '{FAKE_KEY}'\n")
    assert main(["drift", "--run-dir", str(run), "--diff"]) == 1
    out = capsys.readouterr().out
    report = json.loads(out)
    api = next(f for f in report["files"] if f["path"] == "pkg/api.py")
    assert api["state"] == "modified-after-run"
    assert api["vs_post_run"]["added"] == 1 and api["vs_post_run"]["removed"] == 0
    assert "+TOKEN = " in api["vs_post_run"]["diff"]
    assert FAKE_KEY not in out
    assert any("undo" in tip for tip in report["advice"])


def test_reverted_and_missing(tmp_path: Path) -> None:
    repo, run = _setup(tmp_path)
    (repo / "pkg" / "api.py").write_text(BASE_API)   # undone by hand
    (repo / "pkg" / "new.py").unlink()               # created by the run, now gone = baseline
    (repo / "pkg" / "util.py").unlink()              # untouched by the diff, but deleted since
    report = D.drift(run, None)
    assert _states(report) == {"pkg/api.py": "reverted-to-baseline", "pkg/new.py": "reverted-to-baseline",
                               "pkg/util.py": "missing"}
    assert report["n_drifted"] == 3


def test_missing_post_run_file(tmp_path: Path) -> None:
    repo, run = _setup(tmp_path)
    (repo / "pkg" / "api.py").unlink()
    assert _states(D.drift(run, None, only=["pkg/api.py"])) == {"pkg/api.py": "missing"}


def test_patch_only_run_without_snapshots(tmp_path: Path) -> None:
    repo, run = _setup(tmp_path, snapshots=False)
    report = D.drift(run, None)
    assert _states(report) == {"pkg/api.py": "unchanged", "pkg/new.py": "unchanged"}
    assert report["files"][0]["source"] == "patch"
    (repo / "pkg" / "api.py").write_text(BASE_API)
    assert _states(D.drift(run, None))["pkg/api.py"] == "reverted-to-baseline"
    (repo / "pkg" / "api.py").write_text("something else entirely\n")
    assert _states(D.drift(run, None))["pkg/api.py"] == "unverifiable"


def test_snapshots_without_patch_are_unverifiable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, run = _setup(tmp_path, patch=False)
    report = D.drift(run, None)
    assert report["has_patch"] is False
    assert _states(report)["pkg/api.py"] == "unverifiable"
    assert _states(report)["pkg/util.py"] == "reverted-to-baseline"  # equals its snapshot
    capsys.readouterr()
    assert main(["drift", "--run-dir", str(run), "--only", "pkg/api.py"]) == 0
    capsys.readouterr()
    assert main(["drift", "--run-dir", str(run), "--only", "pkg/api.py", "--strict"]) == 1


def test_classify_order() -> None:
    exp = D.Expected("a.py", b"base", b"post", "snapshot", True)
    assert D.classify(exp, b"post") == "unchanged"
    assert D.classify(exp, b"base") == "reverted-to-baseline"
    assert D.classify(exp, None) == "missing"
    assert D.classify(exp, b"other") == "modified-after-run"
    assert D.classify(D.Expected("a.py", None, b"post", "patch", True), None) == "reverted-to-baseline"
    assert D.classify(D.Expected("a.py", b"x", None, "patch", True), None) == "unchanged"


def test_repo_override_and_read_only(tmp_path: Path) -> None:
    repo, run = _setup(tmp_path)
    clone = tmp_path / "clone"
    (clone / "pkg").mkdir(parents=True)
    (clone / "pkg" / "api.py").write_text(POST_API)
    (clone / "pkg" / "util.py").write_text(BASE_UTIL)
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    report = D.drift(run, clone)
    assert report["repo"] == str(clone.resolve())
    assert _states(report) == {"pkg/api.py": "unchanged", "pkg/new.py": "reverted-to-baseline",
                              "pkg/util.py": "unchanged"}
    assert before == {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}


@pytest.mark.parametrize("case", ["missing-dir", "dry-run", "bad-only", "empty-run"])
def test_bad_input_exits_2(tmp_path: Path, case: str, capsys: pytest.CaptureFixture[str]) -> None:
    repo, run = _setup(tmp_path)
    argv = ["drift", "--run-dir", str(run)]
    if case == "missing-dir":
        argv = ["drift", "--run-dir", str(tmp_path / "nope")]
    elif case == "dry-run":
        (run / "summary.json").write_text(json.dumps({"repo": str(repo), "dry_run": True}))
    elif case == "bad-only":
        argv += ["--only", "pkg/other.py"]
    else:
        empty = tmp_path / "empty"
        empty.mkdir()
        argv = ["drift", "--run-dir", str(empty), "--repo", str(repo)]
    assert main(argv) == 2
    assert "error" in capsys.readouterr().err
