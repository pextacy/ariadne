"""Index cache inspection and maintenance: ``ariadne index-info``.

``ariadne index`` keeps one vector store per target repo under the cache root
(``index.cache_dir`` from the config, else ``<report.out_dir>/.index``), in a directory
named ``<repo name>-<sha1 of its absolute path>``. This command looks inside those caches
without touching them, and can delete one on request.

Usage::

    ariadne index-info --repo R              # stats for R's cache (JSON)
    ariadne index-info --repo R --check      # exit 1 if missing, broken or stale
    ariadne index-info --list                # every cache under the root, with sizes
    ariadne index-info --clear --repo R      # dry run: what would be deleted
    ariadne index-info --clear --repo R --yes
    ariadne index-info --clear --name simple-salesforce-0d389e8b69 --yes   # orphaned cache

``--repo`` reports: chunk counts by kind, language and file, the largest chunks, chunk
size statistics, the embedding signature (mode + dense/sparse model ids), dims, sparse
term count, whether the vectors are reusable by an offline run or by a live run with the
current config, the cache's size on disk, consistency problems between manifest, chunk
list and matrix, and staleness: files whose current chunk hash differs from the manifest
(``changed``), files the index lacks (``added``) and indexed files that are gone
(``removed``). Staleness re-chunks the repo with tree-sitter (no embedding, no SIE);
skip it with ``--no-stale``. Chunk text is never printed; paths and symbols are redacted.

``--clear`` only deletes a direct child of the cache root that contains nothing but
vector-store files; anything else is refused. Without ``--yes`` it is a dry run.
``--cache-root`` overrides the root for every mode.

Config (``features.index-info``, optional): ``top`` (rows in the ranked lists, default
10), ``max_paths`` (cap on listed stale paths, default 50).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from ariadne.features._index_info_store import STORE_FILES

FEATURE = {
    "name": "index-info",
    "summary": "inspect index caches (chunk stats, signature, size, staleness), list them, clear one",
    "commands": ["index-info"],
}

DEFAULTS: dict[str, Any] = {"top": 10, "max_paths": 50}

# A store directory may hold only these (plus the ``.tmp`` files of an interrupted save).
_CLEARABLE = frozenset(STORE_FILES) | {f + ".tmp" for f in STORE_FILES}


def cache_root(cfg: dict[str, Any], override: Path | None = None) -> Path:
    """The directory holding every per-repo cache, resolved like ``pipeline.index_dir``."""
    if override is not None:
        return Path(override).expanduser().resolve()
    from ariadne.pipeline import DEFAULT_INDEX_DIR, out_dir, resolve_path

    configured = (cfg.get("index") or {}).get("cache_dir")
    root = resolve_path(configured) if configured else out_dir(cfg) / DEFAULT_INDEX_DIR
    return root.resolve()


def repo_cache_dir(repo: Path, cfg: dict[str, Any], root: Path) -> Path:
    """``root / <name>-<hash>`` for ``repo`` (the name ``ariadne index`` uses)."""
    from ariadne.pipeline import index_dir

    return root / index_dir(Path(repo).expanduser(), cfg).name


def _safe_name(name: str) -> str:
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"--name must be a single cache directory name, got {name!r}")
    return name


def _redact(text: Any) -> Any:
    from ariadne.guard.policy import redact

    return redact(text) if isinstance(text, str) else text


def stale_files(repo: Path, cfg: dict[str, Any], indexed: dict[str, str], max_paths: int) -> dict[str, Any]:
    """Compare the manifest's per-file hashes with a fresh chunking of ``repo``."""
    from ariadne.index.chunker import chunk_repo
    from ariadne.index.store import file_hashes

    current = file_hashes(chunk_repo(repo, cfg))
    changed = sorted(p for p in current.keys() & indexed.keys() if current[p] != indexed[p])
    added = sorted(current.keys() - indexed.keys())
    removed = sorted(indexed.keys() - current.keys())

    def cap(paths: list[str]) -> list[str]:
        return [_redact(p) for p in paths[:max_paths]]

    return {
        "checked": True,
        "is_stale": bool(changed or added or removed),
        "n_current_files": len(current),
        "n_unchanged": len(current) - len(changed) - len(added),
        "n_changed": len(changed), "n_added": len(added), "n_removed": len(removed),
        "changed": cap(changed), "added": cap(added), "removed": cap(removed),
        "truncated": max(len(changed), len(added), len(removed)) > max_paths,
    }


def _redact_stats(stats: dict[str, Any]) -> dict[str, Any]:
    stats["top_files"] = [{**f, "path": _redact(f["path"])} for f in stats["top_files"]]
    stats["largest_chunks"] = [{**c, **{k: _redact(c[k]) for k in ("id", "path", "symbol")}}
                               for c in stats["largest_chunks"]]
    return stats


def inspect(directory: Path, cfg: dict[str, Any], *, repo: Path | None, top: int,
            max_paths: int) -> dict[str, Any]:
    """Full report for one cache directory; ``repo`` enables the staleness check."""
    from ariadne.features import _index_info_store as st

    out: dict[str, Any] = {"cache_dir": str(directory), "exists": directory.is_dir()}
    if not out["exists"]:
        out.update(status="missing", hint="run `ariadne index --repo <repo>` to build it")
        return out
    problems: list[str] = []
    manifest = st.read_manifest(directory, problems)
    chunks = st.read_chunks(directory, problems)
    shape = st.dense_shape(directory, problems)
    n_terms = st.sparse_terms(directory, problems)
    st.consistency(manifest, chunks, shape, problems)
    sig = st.signature(manifest)
    out.update(
        format_version=(manifest or {}).get("format_version"),
        saved_at=st.iso_time((manifest or {}).get("saved_at")),
        signature=sig,
        reusable_by=st.compatibility(sig, cfg) if sig else None,
        dim=(manifest or {}).get("dim"),
        dense_shape=shape,
        n_sparse_terms=n_terms,
        disk=st.disk_usage(directory),
        stats=_redact_stats(st.chunk_stats(chunks, top)),
    )
    if repo is not None and manifest is not None:
        out["stale"] = stale_files(repo, cfg, st.file_hashes(manifest), max_paths)
    else:
        out["stale"] = {"checked": False}
    out["problems"] = problems
    out["status"] = "broken" if problems else ("stale" if out["stale"].get("is_stale") else "ok")
    return out


def list_caches(root: Path) -> dict[str, Any]:
    """One summary row per cache directory under ``root``, largest first."""
    from ariadne.features import _index_info_store as st

    rows: list[dict[str, Any]] = []
    stray: list[str] = []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and not child.is_symlink():
                rows.append(st.summarize_dir(child))
            else:
                stray.append(child.name)
    rows.sort(key=lambda r: (-r["bytes"], r["name"]))
    total = sum(r["bytes"] for r in rows)
    return {"cache_root": str(root), "exists": root.is_dir(), "n_caches": len(rows),
            "n_broken": sum(r["status"] != "ok" for r in rows),
            "total_bytes": total, "total_size": st.human_size(total), "caches": rows,
            "stray_entries": stray}


def plan_clear(root: Path, target: Path) -> dict[str, Any]:
    """Validate that ``target`` is a deletable store dir directly inside ``root``; describe it."""
    from ariadne.features._index_info_store import disk_usage

    if target.is_symlink():
        raise ValueError(f"refusing to clear {target}: it is a symlink")
    resolved = target.resolve()
    if resolved.parent != root or resolved == root:
        raise ValueError(f"refusing to clear {target}: not a direct child of the cache root {root}")
    if not resolved.exists():
        return {"cache_dir": str(resolved), "exists": False, "files": [], "bytes": 0}
    if not resolved.is_dir():
        raise ValueError(f"refusing to clear {resolved}: not a directory")
    entries = sorted(resolved.iterdir())
    unexpected = [e.name for e in entries if e.name not in _CLEARABLE or not e.is_file() or e.is_symlink()]
    if unexpected:
        raise ValueError(f"refusing to clear {resolved}: not a vector-store cache "
                         f"(unexpected entries: {', '.join(unexpected[:10])})")
    usage = disk_usage(resolved)
    return {"cache_dir": str(resolved), "exists": True, "files": [e.name for e in entries],
            "bytes": usage["bytes"], "size": usage["human"]}


def clear(root: Path, target: Path, *, yes: bool) -> dict[str, Any]:
    """Delete ``target`` after ``plan_clear`` approves it; a dry run unless ``yes``."""
    info = plan_clear(root, target)
    deleted = False
    if yes and info["exists"]:
        shutil.rmtree(info["cache_dir"])
        deleted = True
    return {"dry_run": not yes, "deleted": deleted, **info}


def _positive(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def cmd_index_info(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    fcfg = feature_config(cfg, FEATURE["name"], DEFAULTS)
    root = cache_root(cfg, args.cache_root)
    if args.list and args.clear:
        raise ValueError("--list and --clear cannot be combined")
    if args.list:
        _emit(list_caches(root))
        return 0
    if args.clear:
        if bool(args.repo) == bool(args.name):
            raise ValueError("--clear needs exactly one of --repo or --name")
        target = root / _safe_name(args.name) if args.name else repo_cache_dir(args.repo, cfg, root)
        _emit(clear(root, target, yes=args.yes))
        return 0
    if args.name and not args.repo:
        target, repo = root / _safe_name(args.name), None
    elif args.repo:
        repo = Path(args.repo).expanduser().resolve()
        if not repo.is_dir():
            raise ValueError(f"--repo {repo} is not a directory")
        target = repo_cache_dir(repo, cfg, root)
    else:
        raise ValueError("give --repo R (or --name N) to inspect, --list, or --clear")
    report = inspect(target, cfg, repo=None if args.no_stale else repo,
                     top=args.top or int(fcfg["top"]), max_paths=int(fcfg["max_paths"]))
    if repo is not None:
        report = {"repo": _redact(str(repo)), **report}
    _emit(report)
    return 1 if args.check and report["status"] != "ok" else 0


def register(sub: Any) -> None:
    p = sub.add_parser("index-info", help="inspect, list or clear the per-repo index caches")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. --set index.cache_dir=/tmp/idx (repeatable)")
    p.add_argument("--repo", type=Path, default=None, help="target repo whose cache to inspect or clear")
    p.add_argument("--name", default=None, help="cache directory name (from --list) instead of --repo")
    p.add_argument("--cache-root", type=Path, default=None,
                   help="cache root (default: index.cache_dir, else <report.out_dir>/.index)")
    p.add_argument("--list", action="store_true", help="list every cache under the root with sizes")
    p.add_argument("--clear", action="store_true", help="delete one cache dir (dry run unless --yes)")
    p.add_argument("--yes", action="store_true", help="really delete with --clear")
    p.add_argument("--top", type=_positive, default=None, help="rows in ranked lists (default: config, 10)")
    p.add_argument("--no-stale", action="store_true", help="skip re-chunking the repo for the staleness check")
    p.add_argument("--check", action="store_true", help="exit 1 if the cache is missing, broken or stale")
    p.set_defaults(func=cmd_index_info)
