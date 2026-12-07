"""Run archives: pack a run directory into one verifiable file, and unpack it safely.

Usage::

    ariadne archive --run runs/offline-migrate-final                    # -> ./offline-migrate-final.tar.gz
    ariadne archive --run runs/RUN --format zip --out /tmp/RUN.zip --force
    ariadne archive --run runs/RUN --exclude 'snapshots/*' --exclude 'baseline/*'
    ariadne unarchive --archive /tmp/RUN.tar.gz --dest /tmp/restored     # -> /tmp/restored/RUN/
    ariadne unarchive --archive /tmp/RUN.zip --verify-only               # checksums only, writes nothing

Archive layout (tar.gz or zip)::

    manifest.json        {"format": "ariadne-run-archive", "version": 1, "run": <name>,
                          "created": ISO time, "metadata": {spec, dry_run, sie_mode, planner,
                          n_sites, batches, recall, total_s, ...}, "n_files", "total_bytes",
                          "files": [{"path", "size", "sha256"}, ...], "skipped": [...]}
    <run>/...            every regular file of the run directory

``archive`` never follows symlinks: links (and other non-regular files) are left out and
listed under ``skipped``. The output must not live inside the run directory and an existing
file is only replaced with ``--force``. Metadata copied from ``summary.json`` is redacted.

``unarchive`` reads the whole archive first and refuses it (nothing written) when a member
is a symlink, hard link, device or FIFO, has an absolute path, a drive letter, a backslash or
a ``..`` component, lies outside ``<run>/``, is not in the manifest (or a manifest file is
missing), is bigger than the manifest says, or exceeds ``--max-bytes`` in total. It then
compares every file's sha256 with the manifest; any mismatch -> exit 1 and nothing is
extracted. Clean archives are extracted into a temporary directory next to ``--dest/<run>``
and moved into place in one rename; an existing ``<run>`` directory is never overwritten.

Exit codes: 0 ok, 1 checksum/size mismatch or unsafe members, 2 bad input.
Config (``features.archive``, optional): ``format`` (``tar.gz`` | ``zip``), ``exclude``
(glob list), ``max_bytes`` (unarchive limit, default 2 GiB).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import IO, Any

from ariadne.features._shared import resolve_run as _resolve_run

FEATURE = {
    "name": "archive",
    "summary": "archive / unarchive a run dir as tar.gz or zip with a sha256 manifest; safe, verified extraction",
    "commands": ["archive", "unarchive"],
}

DEFAULTS: dict[str, Any] = {"format": "tar.gz", "exclude": [], "max_bytes": 2 * 1024 ** 3}

FORMATS: tuple[str, ...] = ("tar.gz", "zip")
MANIFEST_NAME = "manifest.json"
ARCHIVE_FORMAT = "ariadne-run-archive"
ARCHIVE_VERSION = 1
_CHUNK = 1 << 16
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_META_KEYS: tuple[str, ...] = ("spec", "repo", "dry_run", "sie_mode", "planner", "n_candidates", "n_sites",
                               "n_batches", "batches", "site_status", "branch", "total_s", "error")


class UnsafeArchive(Exception):
    """The archive holds a member that must never be extracted (exit 1)."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _excluded(rel: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(rel.split("/")[0], p) for p in patterns)


def collect_files(run_dir: Path, exclude: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Regular files under ``run_dir`` (sorted, with size and sha256) and the entries left out."""
    files: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(run_dir, followlinks=False):
        base = Path(dirpath)
        for name in sorted(dirnames):
            if (base / name).is_symlink():
                skipped.append({"path": (base / name).relative_to(run_dir).as_posix(), "reason": "symlink"})
        dirnames[:] = sorted(d for d in dirnames if not (base / d).is_symlink())
        for name in sorted(filenames):
            path = base / name
            rel = path.relative_to(run_dir).as_posix()
            if _excluded(rel, exclude):
                skipped.append({"path": rel, "reason": "excluded"})
            elif path.is_symlink():
                skipped.append({"path": rel, "reason": "symlink"})
            elif not path.is_file():
                skipped.append({"path": rel, "reason": "not a regular file"})
            else:
                files.append({"path": rel, "size": path.stat().st_size, "sha256": _sha256_file(path)})
    files.sort(key=lambda f: f["path"])
    skipped.sort(key=lambda s: s["path"])
    return files, skipped


def run_metadata(run_dir: Path) -> dict[str, Any]:
    """Key facts from ``summary.json`` (redacted), plus the recall numbers; {} if unreadable."""
    from ariadne.guard.policy import redact

    try:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(summary, dict):
        return {}
    meta: dict[str, Any] = {k: summary[k] for k in _META_KEYS if k in summary}
    ev = summary.get("eval") if isinstance(summary.get("eval"), dict) else {}
    for key in ("sites", "retrieval"):
        part = ev.get(key)
        if isinstance(part, dict):
            meta[f"{key}_recall"] = part.get("recall")
            meta[f"{key}_precision"] = part.get("precision")
    return json.loads(redact(json.dumps(meta, default=str)))


def build_manifest(run_dir: Path, exclude: list[str]) -> dict[str, Any]:
    files, skipped = collect_files(run_dir, exclude)
    if not files:
        raise ValueError(f"{run_dir} has no regular files to archive")
    return {
        "format": ARCHIVE_FORMAT, "version": ARCHIVE_VERSION, "run": run_dir.name,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "metadata": run_metadata(run_dir), "n_files": len(files),
        "total_bytes": sum(f["size"] for f in files), "files": files, "skipped": skipped,
    }


def _check_output(run_dir: Path, out: Path, force: bool) -> None:
    if out == run_dir or run_dir in out.parents:
        raise ValueError(f"--out {out} is inside the run directory {run_dir}; write the archive elsewhere")
    if out.exists() and not force:
        raise ValueError(f"{out} already exists; pass --force to replace it")
    if out.exists() and not out.is_file():
        raise ValueError(f"{out} exists and is not a regular file")


def _write_tar(dest: Path, run_dir: Path, manifest: dict[str, Any], blob: bytes) -> None:
    import io

    with tarfile.open(dest, "w:gz") as tar:
        info = tarfile.TarInfo(MANIFEST_NAME)
        info.size, info.mtime, info.mode = len(blob), int(time.time()), 0o644
        tar.addfile(info, io.BytesIO(blob))
        for f in manifest["files"]:
            src = run_dir / f["path"]
            info = tarfile.TarInfo(f"{manifest['run']}/{f['path']}")
            info.size, info.mtime, info.mode = f["size"], int(src.stat().st_mtime), 0o644
            with src.open("rb") as fh:
                tar.addfile(info, fh)


def _write_zip(dest: Path, run_dir: Path, manifest: dict[str, Any], blob: bytes) -> None:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(MANIFEST_NAME, blob)
        for f in manifest["files"]:
            zf.write(run_dir / f["path"], f"{manifest['run']}/{f['path']}")


def create_archive(run_dir: Path, out: Path, fmt: str, exclude: list[str], *, force: bool = False) -> dict[str, Any]:
    """Write the archive of ``run_dir`` to ``out`` (atomically) and return its manifest."""
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}, got {fmt!r}")
    run_dir = run_dir.resolve()
    if not run_dir.is_dir():
        raise ValueError(f"run directory {run_dir} does not exist")
    if not _RUN_NAME.match(run_dir.name):
        raise ValueError(f"run directory name {run_dir.name!r} is not a safe archive folder name")
    out = out.expanduser().resolve()
    _check_output(run_dir, out, force)
    manifest = build_manifest(run_dir, exclude)
    blob = (json.dumps(manifest, indent=2) + "\n").encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", dir=out.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        (_write_zip if fmt == "zip" else _write_tar)(tmp, run_dir, manifest, blob)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return manifest


@dataclass
class Member:
    name: str
    size: int
    kind: str  # "file" | "dir" | "symlink" | "hardlink" | "special"


class _Reader:
    """Uniform read access to tar.gz and zip archives."""

    def __init__(self, path: Path):
        self.path = path
        if zipfile.is_zipfile(path):
            self.zip: zipfile.ZipFile | None = zipfile.ZipFile(path)
            self.tar: tarfile.TarFile | None = None
        else:
            try:
                self.tar = tarfile.open(path, "r:*")
            except tarfile.TarError as e:
                raise ValueError(f"{path} is neither a zip nor a tar archive: {e}") from e
            self.zip = None

    @property
    def fmt(self) -> str:
        return "zip" if self.zip is not None else "tar.gz"

    def members(self) -> Iterator[Member]:
        if self.zip is not None:
            for zi in self.zip.infolist():
                mode = (zi.external_attr >> 16) & 0o170000
                kind = "symlink" if mode == 0o120000 else "dir" if zi.is_dir() else "file"
                yield Member(zi.filename, zi.file_size, kind)
            return
        assert self.tar is not None
        for ti in self.tar.getmembers():
            kind = ("file" if ti.isreg() else "dir" if ti.isdir() else "symlink" if ti.issym()
                    else "hardlink" if ti.islnk() else "special")
            yield Member(ti.name, ti.size, kind)

    def open(self, name: str) -> IO[bytes]:
        if self.zip is not None:
            return self.zip.open(name)
        assert self.tar is not None
        fh = self.tar.extractfile(name)
        if fh is None:
            raise UnsafeArchive(f"{name}: not a regular file")
        return fh

    def close(self) -> None:
        (self.zip or self.tar).close()  # type: ignore[union-attr]


def unsafe_name(name: str) -> str:
    """Why a member name must not be extracted, or "" when it is a plain relative path."""
    if not name or "\x00" in name:
        return "empty name or NUL byte"
    if "\\" in name:
        return "backslash in path"
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        return "absolute path"
    parts = PurePosixPath(name).parts
    if any(p == ".." for p in parts):
        return "path traversal (..)"
    if not parts or any(p in ("", ".") for p in name.rstrip("/").split("/")):
        return "empty or '.' path component"
    return ""


def _read_manifest(reader: _Reader) -> dict[str, Any]:
    try:
        with reader.open(MANIFEST_NAME) as fh:
            raw = fh.read(64 * 1024 * 1024 + 1)
    except KeyError as e:
        raise ValueError(f"{reader.path} has no {MANIFEST_NAME}; not an Ariadne run archive") from e
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"{MANIFEST_NAME} in {reader.path} is not valid JSON: {e}") from e
    if not isinstance(manifest, dict) or manifest.get("format") != ARCHIVE_FORMAT:
        raise ValueError(f"{reader.path}: manifest format is not {ARCHIVE_FORMAT!r}")
    run, files = manifest.get("run"), manifest.get("files")
    if not isinstance(run, str) or not _RUN_NAME.match(run):
        raise UnsafeArchive(f"manifest run name {run!r} is not a safe folder name")
    if not isinstance(files, list) or not all(
            isinstance(f, dict) and isinstance(f.get("path"), str) and isinstance(f.get("sha256"), str)
            and isinstance(f.get("size"), int) for f in files):
        raise ValueError(f"{reader.path}: manifest 'files' must list {{path, size, sha256}} objects")
    return manifest


def _structural_problems(reader: _Reader, manifest: dict[str, Any], max_bytes: int) -> list[str]:
    """Unsafe or unexpected members, missing files and size overruns (no data read)."""
    run = manifest["run"]
    expected = {f["path"]: f for f in manifest["files"]}
    problems: list[str] = []
    for f in expected:
        why = unsafe_name(f)
        if why:
            problems.append(f"manifest entry {f!r}: {why}")
    seen: set[str] = set()
    total = 0
    for m in reader.members():
        if m.name == MANIFEST_NAME:
            continue
        why = unsafe_name(m.name)
        if why:
            problems.append(f"{m.name!r}: {why}")
            continue
        if m.kind in ("symlink", "hardlink", "special"):
            problems.append(f"{m.name!r}: {m.kind} members are never extracted")
            continue
        rel = m.name.rstrip("/")
        if rel == run or m.kind == "dir":
            if rel != run and not rel.startswith(run + "/"):
                problems.append(f"{m.name!r}: outside the {run}/ folder")
            continue
        if not rel.startswith(run + "/"):
            problems.append(f"{m.name!r}: outside the {run}/ folder")
            continue
        inner = rel[len(run) + 1:]
        if inner not in expected:
            problems.append(f"{m.name!r}: not listed in the manifest")
        elif inner in seen:
            problems.append(f"{m.name!r}: duplicate member")
        elif m.size != expected[inner]["size"]:
            problems.append(f"{m.name!r}: size {m.size} != manifest {expected[inner]['size']}")
        seen.add(inner)
        total += m.size
    problems += [f"{run}/{p}: listed in the manifest but missing" for p in sorted(set(expected) - seen)]
    if total > max_bytes:
        problems.append(f"archive expands to {total} bytes, over the --max-bytes limit {max_bytes}")
    return problems


def _hash_member(reader: _Reader, name: str, limit: int, sink: IO[bytes] | None = None) -> tuple[str, int]:
    """sha256 and byte count of member ``name`` (read at most ``limit + 1`` bytes)."""
    h = hashlib.sha256()
    n = 0
    with reader.open(name) as fh:
        while n <= limit:
            block = fh.read(min(_CHUNK, limit + 1 - n))
            if not block:
                break
            n += len(block)
            h.update(block)
            if sink is not None:
                sink.write(block)
    return h.hexdigest(), n


def verify(reader: _Reader, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Mismatched files: [{path, problem, expected, actual}] (empty when all checksums match)."""
    bad: list[dict[str, Any]] = []
    for f in manifest["files"]:
        digest, n = _hash_member(reader, f"{manifest['run']}/{f['path']}", f["size"])
        if n != f["size"]:
            bad.append({"path": f["path"], "problem": "size", "expected": f["size"], "actual": n})
        elif digest != f["sha256"]:
            bad.append({"path": f["path"], "problem": "sha256", "expected": f["sha256"], "actual": digest})
    return bad


def _extract(reader: _Reader, manifest: dict[str, Any], dest: Path) -> Path:
    """Write every manifest file into a temp dir under ``dest``, re-hashing as it goes, then rename."""
    target = dest / manifest["run"]
    if target.exists() or target.is_symlink():
        raise ValueError(f"{target} already exists; choose another --dest")
    dest.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{manifest['run']}.", dir=dest))
    try:
        for f in manifest["files"]:
            out = staging.joinpath(*PurePosixPath(f["path"]).parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as sink:
                digest, n = _hash_member(reader, f"{manifest['run']}/{f['path']}", f["size"], sink)
            if digest != f["sha256"] or n != f["size"]:
                raise UnsafeArchive(f"{f['path']} changed while extracting; extraction abandoned")
        os.rename(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def unarchive(archive: Path, dest: Path | None, *, verify_only: bool, max_bytes: int) -> dict[str, Any]:
    """Check (and unless ``verify_only`` extract) ``archive``; the result dict has ``ok``."""
    archive = archive.expanduser().resolve()
    if not archive.is_file():
        raise ValueError(f"archive {archive} does not exist")
    if max_bytes < 1:
        raise ValueError("--max-bytes must be >= 1")
    reader = _Reader(archive)
    try:
        manifest = _read_manifest(reader)
        out: dict[str, Any] = {"archive": str(archive), "format": reader.fmt, "run": manifest["run"],
                               "metadata": manifest.get("metadata", {}), "n_files": len(manifest["files"]),
                               "total_bytes": sum(f["size"] for f in manifest["files"])}
        problems = _structural_problems(reader, manifest, max_bytes)
        if problems:
            return {**out, "ok": False, "verified": False, "unsafe": problems, "mismatches": []}
        mismatches = verify(reader, manifest)
        out.update(ok=not mismatches, verified=not mismatches, unsafe=[], mismatches=mismatches)
        if mismatches or verify_only:
            return out
        if dest is None:
            raise ValueError("--dest is required unless --verify-only")
        out["extracted_to"] = str(_extract(reader, manifest, dest.expanduser().resolve()))
        return out
    finally:
        reader.close()


def cmd_archive(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    fc = feature_config(_config(args), "archive", DEFAULTS)
    fmt = args.format or str(fc["format"])
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}, got {fmt!r}")
    run_dir = _resolve_run(args.run)
    out = args.out or Path.cwd() / f"{run_dir.name}.{'zip' if fmt == 'zip' else 'tar.gz'}"
    exclude = [*fc.get("exclude", []), *(args.exclude or [])]
    manifest = create_archive(run_dir, out, fmt, exclude, force=args.force)
    out = out.expanduser().resolve()
    _emit({"archive": str(out), "format": fmt, "run": manifest["run"], "n_files": manifest["n_files"],
           "total_bytes": manifest["total_bytes"], "archive_bytes": out.stat().st_size,
           "skipped": manifest["skipped"], "metadata": manifest["metadata"]})
    return 0


def cmd_unarchive(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    fc = feature_config(_config(args), "archive", DEFAULTS)
    if not args.verify_only and args.dest is None:
        raise ValueError("--dest is required unless --verify-only")
    max_bytes = int(args.max_bytes if args.max_bytes is not None else fc["max_bytes"])
    try:
        result = unarchive(args.archive, args.dest, verify_only=args.verify_only, max_bytes=max_bytes)
    except UnsafeArchive as e:
        result = {"archive": str(args.archive), "ok": False, "verified": False, "unsafe": [str(e)], "mismatches": []}
    _emit(result)
    return 0 if result["ok"] else 1


def _config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")


def register(sub: Any) -> None:
    p = sub.add_parser("archive", help="pack a run dir into .tar.gz/.zip with a sha256 manifest.json")
    _config_args(p)
    p.add_argument("--run", type=Path, required=True, help="run directory to archive (read-only)")
    p.add_argument("--out", type=Path, default=None, help="archive path (default: ./<run>.tar.gz or .zip)")
    p.add_argument("--format", choices=FORMATS, default=None, help="archive format (default: tar.gz)")
    p.add_argument("--exclude", action="append", metavar="GLOB",
                   help="leave out run-relative paths matching GLOB, e.g. 'snapshots/*' (repeatable)")
    p.add_argument("--force", action="store_true", help="replace an existing --out file")
    p.set_defaults(func=cmd_archive)

    p = sub.add_parser("unarchive", help="verify a run archive's checksums and extract it safely (exit 1 on mismatch)")
    _config_args(p)
    p.add_argument("--archive", type=Path, required=True, help="archive made by `ariadne archive`")
    p.add_argument("--dest", type=Path, default=None, help="extract into DEST/<run> (must not exist yet)")
    p.add_argument("--verify-only", action="store_true", help="only check structure and checksums; write nothing")
    p.add_argument("--max-bytes", type=int, default=None, help="refuse archives expanding beyond N bytes (default 2 GiB)")
    p.set_defaults(func=cmd_unarchive)
