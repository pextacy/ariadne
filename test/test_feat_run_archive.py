"""Tests for ariadne.features.run_archive (archive / unarchive). Offline, tmp_path only."""
from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_archive as ra

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"


def _run(tmp_path: Path, name: str = "demo-run") -> Path:
    run = tmp_path / "runs" / name
    (run / "snapshots" / "s001" / "files").mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({
        "spec": "demo", "dry_run": False, "sie_mode": "offline", "planner": "offline-rules", "n_sites": 3,
        "batches": {"kept": 1, "rolled_back": 1}, "total_s": 1.5, "error": f"boom key={FAKE_KEY}",
        "eval": {"sites": {"recall": 1.0, "precision": 0.5}}}))
    (run / "events.jsonl").write_text('{"ts": 1, "event": "pipeline.start"}\n')
    (run / "diff.patch").write_text("--- a/x.py\n+++ b/x.py\n")
    (run / "snapshots" / "s001" / "files" / "x.py").write_bytes(b"print('hi')\n" * 50)
    return run


def _rewrite_tar(src: Path, dst: Path, mutate) -> None:
    """Copy tar ``src`` to ``dst`` letting ``mutate(tar_out, info, data)`` add/alter members."""
    with tarfile.open(src, "r:gz") as tin, tarfile.open(dst, "w:gz") as tout:
        for info in tin.getmembers():
            data = tin.extractfile(info).read() if info.isreg() else b""
            mutate(tout, info, data)


def _copy_member(tout: tarfile.TarFile, info: tarfile.TarInfo, data: bytes) -> None:
    info.size = len(data)
    tout.addfile(info, io.BytesIO(data))


def test_archive_roundtrip_targz(tmp_path: Path) -> None:
    run = _run(tmp_path)
    out = tmp_path / "out" / "demo.tar.gz"
    manifest = ra.create_archive(run, out, "tar.gz", [])
    assert manifest["n_files"] == 4
    assert {f["path"] for f in manifest["files"]} == {"summary.json", "events.jsonl", "diff.patch",
                                                      "snapshots/s001/files/x.py"}
    result = ra.unarchive(out, tmp_path / "dest", verify_only=False, max_bytes=10 ** 9)
    assert result["ok"] and result["extracted_to"] == str((tmp_path / "dest" / "demo-run").resolve())
    for f in manifest["files"]:
        assert (tmp_path / "dest" / "demo-run" / f["path"]).read_bytes() == (run / f["path"]).read_bytes()
    # no staging directories left behind
    assert [p.name for p in (tmp_path / "dest").iterdir()] == ["demo-run"]


def test_archive_zip_and_metadata_redacted(tmp_path: Path) -> None:
    run = _run(tmp_path)
    out = tmp_path / "demo.zip"
    manifest = ra.create_archive(run, out, "zip", [])
    assert zipfile.is_zipfile(out)
    meta = manifest["metadata"]
    assert meta["spec"] == "demo" and meta["sites_recall"] == 1.0 and meta["sites_precision"] == 0.5
    assert FAKE_KEY not in json.dumps(manifest)
    assert ra.unarchive(out, None, verify_only=True, max_bytes=10 ** 9)["ok"]


def test_archive_skips_symlinks_and_excludes(tmp_path: Path) -> None:
    run = _run(tmp_path)
    secret = tmp_path / "outside.txt"
    secret.write_text("outside data")
    (run / "link.txt").symlink_to(secret)
    (run / "linkdir").symlink_to(tmp_path)
    manifest = ra.create_archive(run, tmp_path / "a.tar.gz", "tar.gz", ["snapshots/*"])
    paths = {f["path"] for f in manifest["files"]}
    assert "link.txt" not in paths and not any(p.startswith("snapshots/") for p in paths)
    reasons = {s["path"]: s["reason"] for s in manifest["skipped"]}
    assert reasons["link.txt"] == "symlink" and reasons["linkdir"] == "symlink"
    assert reasons["snapshots/s001/files/x.py"] == "excluded"


def test_archive_refuses_output_inside_run_and_overwrite(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with pytest.raises(ValueError, match="inside the run directory"):
        ra.create_archive(run, run / "self.tar.gz", "tar.gz", [])
    out = tmp_path / "a.tar.gz"
    out.write_text("existing")
    with pytest.raises(ValueError, match="--force"):
        ra.create_archive(run, out, "tar.gz", [])
    ra.create_archive(run, out, "tar.gz", [], force=True)
    assert tarfile.is_tarfile(out)


def test_unarchive_detects_checksum_mismatch(tmp_path: Path) -> None:
    run = _run(tmp_path)
    good, bad = tmp_path / "good.tar.gz", tmp_path / "bad.tar.gz"
    ra.create_archive(run, good, "tar.gz", [])

    def tamper(tout, info, data):
        if info.name.endswith("diff.patch"):
            data = data.replace(b"x.py", b"y.py")  # same size, different bytes
        _copy_member(tout, info, data)

    _rewrite_tar(good, bad, tamper)
    result = ra.unarchive(bad, tmp_path / "dest", verify_only=False, max_bytes=10 ** 9)
    assert not result["ok"]
    assert result["mismatches"][0]["path"] == "diff.patch" and result["mismatches"][0]["problem"] == "sha256"
    assert not (tmp_path / "dest").exists()


@pytest.mark.parametrize("evil_name,needle", [
    ("demo-run/../../escape.txt", "traversal"),
    ("/etc/evil.txt", "absolute"),
    ("other/file.txt", "outside"),
    ("demo-run/extra.txt", "not listed"),
])
def test_unarchive_blocks_unsafe_member_names(tmp_path: Path, evil_name: str, needle: str) -> None:
    run = _run(tmp_path)
    good, bad = tmp_path / "good.tar.gz", tmp_path / "bad.tar.gz"
    ra.create_archive(run, good, "tar.gz", [])

    def add_evil(tout, info, data):
        _copy_member(tout, info, data)
        if info.name == ra.MANIFEST_NAME:
            evil = tarfile.TarInfo(evil_name)
            _copy_member(tout, evil, b"pwned")

    _rewrite_tar(good, bad, add_evil)
    result = ra.unarchive(bad, tmp_path / "dest", verify_only=False, max_bytes=10 ** 9)
    assert not result["ok"] and any(needle in p for p in result["unsafe"])
    assert not (tmp_path / "dest").exists() and not (tmp_path / "escape.txt").exists()


def test_unarchive_blocks_symlink_member(tmp_path: Path) -> None:
    run = _run(tmp_path)
    good, bad = tmp_path / "good.tar.gz", tmp_path / "bad.tar.gz"
    ra.create_archive(run, good, "tar.gz", [])

    def add_link(tout, info, data):
        _copy_member(tout, info, data)
        if info.name == ra.MANIFEST_NAME:
            link = tarfile.TarInfo("demo-run/passwd")
            link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tout.addfile(link)

    _rewrite_tar(good, bad, add_link)
    result = ra.unarchive(bad, None, verify_only=True, max_bytes=10 ** 9)
    assert not result["ok"] and any("symlink" in p for p in result["unsafe"])


def test_unarchive_missing_file_size_limit_and_existing_dest(tmp_path: Path) -> None:
    run = _run(tmp_path)
    good, bad = tmp_path / "good.tar.gz", tmp_path / "bad.tar.gz"
    ra.create_archive(run, good, "tar.gz", [])

    def drop(tout, info, data):
        if not info.name.endswith("events.jsonl"):
            _copy_member(tout, info, data)

    _rewrite_tar(good, bad, drop)
    assert any("missing" in p for p in ra.unarchive(bad, None, verify_only=True, max_bytes=10 ** 9)["unsafe"])
    assert any("max-bytes" in p for p in ra.unarchive(good, None, verify_only=True, max_bytes=10)["unsafe"])
    (tmp_path / "dest" / "demo-run").mkdir(parents=True)
    with pytest.raises(ValueError, match="already exists"):
        ra.unarchive(good, tmp_path / "dest", verify_only=False, max_bytes=10 ** 9)


def test_unarchive_rejects_non_archive(tmp_path: Path) -> None:
    junk = tmp_path / "junk.tar.gz"
    junk.write_text("not an archive")
    with pytest.raises(ValueError, match="neither a zip nor a tar"):
        ra.unarchive(junk, None, verify_only=True, max_bytes=10)
    plain = tmp_path / "plain.zip"
    with zipfile.ZipFile(plain, "w") as zf:
        zf.writestr("a.txt", "x")
    with pytest.raises(ValueError, match="no manifest.json"):
        ra.unarchive(plain, None, verify_only=True, max_bytes=10)


def test_cli_archive_and_unarchive(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run(tmp_path)
    out = tmp_path / "cli.zip"
    assert main(["archive", "--run", str(run), "--format", "zip", "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["format"] == "zip" and printed["n_files"] == 4 and out.is_file()
    assert main(["unarchive", "--archive", str(out), "--verify-only"]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    assert main(["unarchive", "--archive", str(out), "--dest", str(tmp_path / "x")]) == 0
    assert (tmp_path / "x" / "demo-run" / "summary.json").is_file()
    capsys.readouterr()
    assert main(["unarchive", "--archive", str(out)]) == 2  # --dest missing
    assert "--dest is required" in capsys.readouterr().err
    assert main(["archive", "--run", str(tmp_path / "nope")]) == 2


def test_cli_unarchive_exit_1_on_mismatch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run(tmp_path)
    good, bad = tmp_path / "good.tar.gz", tmp_path / "bad.tar.gz"
    ra.create_archive(run, good, "tar.gz", [])

    def tamper(tout, info, data):
        if info.name.endswith("events.jsonl"):
            data = data.replace(b"start", b"STARt")
        _copy_member(tout, info, data)

    _rewrite_tar(good, bad, tamper)
    assert main(["unarchive", "--archive", str(bad), "--verify-only"]) == 1
    assert json.loads(capsys.readouterr().out)["mismatches"][0]["path"] == "events.jsonl"
