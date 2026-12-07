"""Read-only inspection of one vector-store cache directory (helper for ``index_info``).

Everything here reads the files ``ariadne.index.store.VectorStore.save`` writes
(``manifest.json``, ``chunks.json``, ``dense.npy``, ``sparse.json``) without loading
the store through ``VectorStore.load``: a damaged or foreign-format cache must still be
describable, so each problem is reported in ``problems`` instead of raising.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STORE_FILES: tuple[str, ...] = ("manifest.json", "chunks.json", "dense.npy", "sparse.json")
SIGNATURE_KEYS: tuple[str, ...] = ("mode", "dense_model", "sparse_model")


def human_size(n: int) -> str:
    """``1536`` -> ``"1.5 KiB"``."""
    if n < 1024:
        return f"{n} B"
    size = n / 1024
    for unit in ("KiB", "MiB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GiB"


def disk_usage(directory: Path) -> dict[str, Any]:
    """Total bytes under ``directory`` (symlinks not followed) plus per-file sizes of its top level."""
    total = 0
    n_files = 0
    files: dict[str, int] = {}
    for p in sorted(directory.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        size = p.stat().st_size
        total += size
        n_files += 1
        if p.parent == directory:
            files[p.name] = size
    return {"bytes": total, "human": human_size(total), "n_files": n_files, "files": files}


def iso_time(ts: Any) -> str | None:
    """Unix seconds -> ISO-8601 UTC, or None when not a number."""
    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="seconds")
    except (OverflowError, OSError, ValueError):
        return None


def read_manifest(directory: Path, problems: list[str]) -> dict[str, Any] | None:
    """Parsed ``manifest.json`` or None (with a problem recorded)."""
    path = directory / "manifest.json"
    if not path.is_file():
        problems.append("manifest.json missing (store incomplete or interrupted save)")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        problems.append(f"manifest.json unreadable: {e}")
        return None
    if not isinstance(data, dict):
        problems.append("manifest.json is not a JSON object")
        return None
    return data


def read_chunks(directory: Path, problems: list[str]) -> list[dict[str, Any]]:
    """Chunk dicts from ``chunks.json`` (entries that are not objects are skipped)."""
    path = directory / "chunks.json"
    if not path.is_file():
        problems.append("chunks.json missing")
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        problems.append(f"chunks.json unreadable: {e}")
        return []
    if not isinstance(data, list):
        problems.append("chunks.json is not a JSON list")
        return []
    rows = [c for c in data if isinstance(c, dict)]
    if len(rows) != len(data):
        problems.append(f"chunks.json has {len(data) - len(rows)} non-object entries")
    return rows


def dense_shape(directory: Path, problems: list[str]) -> list[int] | None:
    """Shape of ``dense.npy`` read through a memory map (the matrix is never loaded)."""
    path = directory / "dense.npy"
    if not path.is_file():
        problems.append("dense.npy missing")
        return None
    import numpy as np

    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as e:
        problems.append(f"dense.npy unreadable: {e}")
        return None
    shape = getattr(arr, "shape", None)
    if shape is None:  # e.g. an .npz archive saved under the .npy name
        problems.append("dense.npy is not a single NumPy array")
        return None
    return [int(x) for x in shape]


def sparse_terms(directory: Path, problems: list[str]) -> int | None:
    """Number of distinct sparse terms in ``sparse.json``."""
    path = directory / "sparse.json"
    if not path.is_file():
        problems.append("sparse.json missing")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        problems.append(f"sparse.json unreadable: {e}")
        return None
    if not isinstance(data, dict):
        problems.append("sparse.json is not a JSON object")
        return None
    return len(data)


def _chars(chunk: dict[str, Any]) -> int:
    text = chunk.get("text")
    return len(text) if isinstance(text, str) else 0


def _lines(chunk: dict[str, Any]) -> int:
    start, end = chunk.get("start_line"), chunk.get("end_line")
    if isinstance(start, int) and isinstance(end, int) and end >= start:
        return end - start + 1
    return 0


def chunk_stats(chunks: list[dict[str, Any]], top: int) -> dict[str, Any]:
    """Counts by kind / language, the files with most chunks, and the largest chunks."""
    sizes = [_chars(c) for c in chunks]
    by_file: dict[str, dict[str, int]] = defaultdict(lambda: {"chunks": 0, "chars": 0})
    for c, size in zip(chunks, sizes):
        entry = by_file[str(c.get("path", "?"))]
        entry["chunks"] += 1
        entry["chars"] += size
    files_ranked = sorted(by_file.items(), key=lambda kv: (-kv[1]["chunks"], -kv[1]["chars"], kv[0]))
    largest = sorted(chunks, key=lambda c: (-_chars(c), str(c.get("id", ""))))[:top]
    return {
        "n_chunks": len(chunks),
        "n_files": len(by_file),
        "by_kind": dict(Counter(str(c.get("kind", "?")) for c in chunks).most_common()),
        "by_language": dict(Counter(str(c.get("language", "?")) for c in chunks).most_common()),
        "chars": {
            "total": sum(sizes),
            "mean": round(statistics.fmean(sizes), 1) if sizes else 0,
            "median": statistics.median(sizes) if sizes else 0,
            "max": max(sizes, default=0),
        },
        "top_files": [{"path": p, **v} for p, v in files_ranked[:top]],
        "largest_chunks": [
            {"id": c.get("id"), "path": c.get("path"), "symbol": c.get("symbol"), "kind": c.get("kind"),
             "lines": f"{c.get('start_line')}-{c.get('end_line')}", "n_lines": _lines(c), "chars": _chars(c)}
            for c in largest
        ],
    }


def consistency(manifest: dict[str, Any] | None, chunks: list[dict[str, Any]],
                shape: list[int] | None, problems: list[str]) -> None:
    """Cross-check manifest, chunk list and dense matrix; append each mismatch to ``problems``."""
    n = len(chunks)
    if manifest is not None:
        declared = manifest.get("n_chunks")
        if isinstance(declared, int) and declared != n and (n or declared):
            problems.append(f"manifest n_chunks={declared} but chunks.json has {n}")
        dim = manifest.get("dim")
        if shape is not None and len(shape) == 2 and isinstance(dim, int) and n and shape[1] != dim:
            problems.append(f"manifest dim={dim} but dense.npy has {shape[1]} columns")
        hashed = set(file_hashes(manifest))
        chunk_paths = {str(c.get("path")) for c in chunks}
        if chunks and hashed != chunk_paths:
            problems.append(f"file_hashes covers {len(hashed)} files, chunks cover {len(chunk_paths)}")
    if shape is not None and n and (len(shape) != 2 or shape[0] != n):
        problems.append(f"dense.npy shape {shape} does not match {n} chunks")
    ids = [str(c.get("id")) for c in chunks]
    dupes = len(ids) - len(set(ids))
    if dupes:
        problems.append(f"chunks.json has {dupes} duplicate chunk ids")


def file_hashes(manifest: dict[str, Any] | None) -> dict[str, str]:
    """The manifest's ``file_hashes`` mapping ({} when absent or malformed)."""
    hashes = (manifest or {}).get("file_hashes")
    return hashes if isinstance(hashes, dict) else {}


def signature(manifest: dict[str, Any] | None) -> dict[str, str] | None:
    """The embedding signature (mode + model ids) recorded in the manifest."""
    if manifest is None:
        return None
    return {k: str(manifest.get(k, "")) for k in SIGNATURE_KEYS}


def compatibility(sig: dict[str, str] | None, cfg: dict[str, Any]) -> dict[str, bool]:
    """Whether the cached vectors can be reused by an offline run and by a live run under ``cfg``."""
    from ariadne.core.offline import MODEL_NAMES

    models = (cfg.get("sie") or {}).get("models") or {}
    offline = {"mode": "offline", "dense_model": MODEL_NAMES["dense"], "sparse_model": MODEL_NAMES["sparse"]}
    live = {"mode": "live", "dense_model": str(models.get("dense", "unknown")),
            "sparse_model": str(models.get("sparse", "unknown"))}
    return {"offline": sig == offline, "live": sig == live}


def summarize_dir(directory: Path) -> dict[str, Any]:
    """Cheap one-row summary of a cache dir for ``--list`` (manifest + disk usage only)."""
    problems: list[str] = []
    manifest = read_manifest(directory, problems)
    missing = [f for f in STORE_FILES[1:] if not (directory / f).is_file()]
    if missing:
        problems.append(f"missing: {', '.join(missing)}")
    usage = disk_usage(directory)
    sig = signature(manifest)
    return {
        "name": directory.name,
        "path": str(directory),
        "bytes": usage["bytes"],
        "size": usage["human"],
        "n_chunks": (manifest or {}).get("n_chunks"),
        "n_files": len(file_hashes(manifest)) if manifest else None,
        "dim": (manifest or {}).get("dim"),
        **(sig or {k: None for k in SIGNATURE_KEYS}),
        "saved_at": iso_time((manifest or {}).get("saved_at")),
        "status": "ok" if not problems else "broken",
        "problems": problems,
    }
