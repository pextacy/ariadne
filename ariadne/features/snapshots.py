"""Snapshots: inspect a run's pre-edit file snapshots (always read-only).

Usage::

    ariadne snapshots --run runs/offline-migrate-final                  # same as --list (JSON)
    ariadne snapshots --run RUN --list --format text                    # ids, files, sizes, batch
    ariadne snapshots --run RUN --show s002:simple_salesforce/api.py    # one snapshotted file
    ariadne snapshots --run RUN --diff s002                             # snapshot vs current repo files
    ariadne snapshots --run RUN --diff baseline/s001 --repo /path/to/clone --only pkg/api.py
    ariadne snapshots --run RUN --verify                                # sha256 / manifest consistency

A snapshot is ``<run>/snapshots/sNNN/`` (one per applied batch) or
``<run>/baseline/snapshots/sNNN/`` (taken before the first batch), each with a
``manifest.json`` (``existing`` files copied under ``files/``, ``missing`` files the batch might
create, ``new_dirs``). Ids are ``sNNN`` for run snapshots and ``baseline/sNNN`` for the
baseline ones.

* ``--list``    per snapshot: id, the batch it belongs to, files with size, sha256 and line
                count, missing files and total bytes. The batch comes from ``events.jsonl``
                (the ``act.workspace.snapshot`` event, by ``snapshot_id`` or by its file set,
                inside the ``act.batch.start`` it followed), else from ``plan.json`` (the
                applied batch whose edit paths equal the snapshot's files);
* ``--show``    ``ID:PATH`` prints one file of a snapshot (the path must be in its manifest);
* ``--diff``    unified diff of each snapshotted file against the current file in ``--repo``
                (default: the ``repo`` recorded in summary.json); a ``missing`` file that now
                exists shows as created, a snapshotted file that is gone as deleted;
* ``--verify``  manifest vs. files on disk (listed copies present, nothing unlisted, missing
                files really absent), unreadable copies, and the sha256 chain: when the same
                path is snapshotted again and no kept batch edited it in between, both copies
                must be byte-identical. Exit 1 if anything is inconsistent.

Nothing is ever written. Printed paths and file text pass through the guard's secret redactor.
Exit codes: 0 ok, 1 verify found problems (or ``--diff`` found differences with
``--exit-code``), 2 bad input. Config (``features.snapshots``, optional): ``max_show_bytes``.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "snapshots",
    "summary": "inspect a run's snapshots/: list (files, sizes, batch), show a file, diff against the repo, "
               "verify sha256/manifest consistency (read-only)",
    "commands": ["snapshots"],
}

DEFAULTS: dict[str, Any] = {"max_show_bytes": 2_000_000}
FORMATS: tuple[str, ...] = ("json", "text")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_manifest(snap: Path) -> tuple[dict[str, Any] | None, str | None]:
    path = snap / "manifest.json"
    if not path.is_file():
        return None, "no manifest.json"
    try:
        man = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return None, f"manifest.json does not parse: {e}"
    if not isinstance(man, dict) or not isinstance(man.get("existing", []), list):
        return None, "manifest.json has no 'existing' list"
    for key in ("missing", "new_dirs"):
        if not isinstance(man.get(key) or [], list):
            return None, f"manifest.json '{key}' is not a list"
    return man, None


def discover(run: Path) -> list[dict[str, Any]]:
    """Snapshots in creation order: baseline ones first, then the run's per-batch ones."""
    out = []
    for prefix, root in (("baseline/", run / "baseline" / "snapshots"), ("", run / "snapshots")):
        if not root.is_dir():
            continue
        for snap in sorted(d for d in root.iterdir() if d.is_dir()):
            man, err = _read_manifest(snap)
            out.append({"id": prefix + snap.name, "dir": snap, "baseline": bool(prefix), "manifest": man,
                        "error": err})
    return out


def _events(run: Path) -> list[dict[str, Any]]:
    path = run / "events.jsonl"
    out = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and isinstance(rec.get("event"), str):
                out.append(rec)
    return out


def _plan_batches(run: Path) -> list[dict[str, Any]]:
    try:
        plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    bs = plan.get("batches") if isinstance(plan, dict) else None
    return [b for b in bs if isinstance(b, dict)] if isinstance(bs, list) else []


def assign_batches(run: Path, snaps: list[dict[str, Any]]) -> None:
    """Set ``batch`` (+ ``batch_status``, ``batch_source``) on every snapshot."""
    batch: str | None = None
    taken: list[dict[str, Any]] = []
    for e in _events(run):
        if e["event"] == "act.batch.start":
            batch = e.get("batch")
        elif e["event"] in ("act.batch.kept", "act.batch.rolled_back", "act.batch.skipped", "act.done"):
            batch = None if e["event"] == "act.done" else batch
        elif e["event"] == "act.workspace.snapshot":
            files = frozenset(str(f) for key in ("files", "created_if_any")
                              if isinstance(e.get(key), list) for f in e[key])
            taken.append({"id": e.get("snapshot_id"), "files": files, "batch": batch, "used": False})
    plan = _plan_batches(run)
    status = {str(b.get("id")): b.get("status") for b in plan}
    for s in snaps:
        s.update(batch=None, batch_status=None, batch_source=None)
        man = s["manifest"]
        if man is None:
            continue
        files = frozenset(map(str, (man.get("existing") or []) + (man.get("missing") or [])))
        hit = next((t for t in taken if not t["used"] and not s["baseline"] and t["id"] == s["id"]), None) \
            or next((t for t in taken if not t["used"] and t["id"] in (None, "[redacted]", "[REDACTED]")
                     and t["files"] == files and (t["batch"] is None) == s["baseline"]), None)
        if hit:
            hit["used"] = True
            s.update(batch=hit["batch"] or ("(baseline)" if s["baseline"] else None), batch_source="events")
        if s["batch"] is None and not s["baseline"]:
            match = [b for b in plan if b.get("status") in ("kept", "rolled_back")
                     and frozenset(str(e.get("path")) for e in b.get("edits") or [] if isinstance(e, dict)) == files]
            if len(match) == 1:
                s.update(batch=str(match[0].get("id")), batch_source="plan")
        if s["batch"] is None and s["baseline"]:
            s.update(batch="(baseline)", batch_source="layout")
        s["batch_status"] = status.get(str(s["batch"]))


def describe(s: dict[str, Any]) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    man = s["manifest"] or {}
    files = []
    for rel in man.get("existing") or []:
        p = _inside(s["dir"] / "files", str(rel))
        if p is not None and p.is_file():
            data = p.read_bytes()
            files.append({"path": redact(str(rel)), "bytes": len(data), "sha256": _sha(data),
                          "lines": data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)})
        else:
            files.append({"path": redact(str(rel)), "bytes": None, "sha256": None, "lines": None})
    return {"id": s["id"], "batch": s.get("batch"), "batch_status": s.get("batch_status"),
            "batch_source": s.get("batch_source"), "error": s["error"], "files": files,
            "missing": [redact(str(m)) for m in man.get("missing") or []],
            "new_dirs": [redact(str(d)) for d in man.get("new_dirs") or []],
            "total_bytes": sum(f["bytes"] or 0 for f in files)}


def find(snaps: list[dict[str, Any]], sid: str) -> dict[str, Any]:
    for s in snaps:
        if s["id"] == sid:
            return s
    raise ValueError(f"unknown snapshot {sid!r}; have: {', '.join(s['id'] for s in snaps) or 'none'}")


def _inside(base: Path, rel: str) -> Path | None:
    """``base/rel`` resolved, or None when a manifest path (absolute, ``..``, symlink) escapes ``base``."""
    root = base.resolve()
    path = (root / rel).resolve()
    return path if root in path.parents else None


def _file(s: dict[str, Any], rel: str) -> Path:
    """The copy of ``rel`` inside snapshot ``s`` (must be listed in its manifest; no escaping files/)."""
    man = s["manifest"] or {}
    if rel not in [str(p) for p in man.get("existing") or []]:
        raise ValueError(f"{rel} is not a file of snapshot {s['id']}")
    path = _inside(s["dir"] / "files", rel)
    if path is None:
        raise ValueError(f"{rel} escapes the snapshot directory")
    if not path.is_file():
        raise ValueError(f"snapshot {s['id']} lists {rel} but the copy is missing")
    return path


def diff_snapshot(s: dict[str, Any], repo: Path, only: list[str] | None = None) -> list[dict[str, Any]]:
    from ariadne.guard.policy import redact

    if s["manifest"] is None:
        raise ValueError(f"snapshot {s['id']}: {s['error']}")
    man = s["manifest"]
    rows = []
    paths = [(str(p), True) for p in man.get("existing") or []] + [(str(p), False) for p in man.get("missing") or []]
    for rel, existed in paths:
        if only and rel not in only:
            continue
        cur = _inside(repo, rel)
        if cur is None:
            raise ValueError(f"snapshot {s['id']}: manifest path {rel} escapes the repo")
        old = _file(s, rel).read_bytes() if existed else None
        new = cur.read_bytes() if cur.is_file() else None
        if old == new:
            state = "unchanged" if existed else "still-absent"
        elif old is None:
            state = "created"
        elif new is None:
            state = "deleted"
        else:
            state = "modified"
        text = ""
        added = removed = 0
        if state in ("modified", "created", "deleted"):
            a = (old or b"").decode("utf-8", "replace").splitlines(keepends=True)
            b = (new or b"").decode("utf-8", "replace").splitlines(keepends=True)
            lines = list(difflib.unified_diff(a, b, f"a/{rel}" if old is not None else "/dev/null",
                                              f"b/{rel}" if new is not None else "/dev/null"))
            body = lines[2:]  # skip the ---/+++ header so "++x"/"--x" content lines are counted
            added = sum(1 for ln in body if ln.startswith("+"))
            removed = sum(1 for ln in body if ln.startswith("-"))
            text = redact("".join(ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n"
                                  for ln in lines))
        rows.append({"path": redact(rel), "state": state, "added": added, "removed": removed, "diff": text})
    return rows


def verify(run: Path, snaps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Consistency problems of the run's snapshots (empty list = consistent)."""
    from ariadne.guard.policy import redact

    problems: list[dict[str, Any]] = []

    def bad(sid: str, msg: str, path: str | None = None) -> None:
        problems.append({"snapshot": sid, "path": redact(path) if path else None, "problem": redact(msg)})

    kept_edits: dict[str, set[str]] = {str(b.get("id")): {str(e.get("path")) for e in b.get("edits") or []
                                                          if isinstance(e, dict)}
                                       for b in _plan_batches(run) if b.get("status") == "kept"}
    last: dict[str, tuple[str, str]] = {}  # path -> (snapshot id, sha)
    kept_since: dict[str, set[str]] = {}   # path -> kept batches seen since its last snapshot
    for s in snaps:
        if s["manifest"] is None:
            bad(s["id"], s["error"] or "unreadable manifest")
            continue
        man = s["manifest"]
        files_dir = s["dir"] / "files"
        present = {p.relative_to(files_dir).as_posix() for p in files_dir.rglob("*") if p.is_file()} \
            if files_dir.is_dir() else set()
        listed = [str(p) for p in man.get("existing") or []]
        if len(set(listed)) != len(listed):
            bad(s["id"], "manifest lists a file twice")
        for rel in sorted(set(listed) - present):
            bad(s["id"], "listed in manifest but the copy is missing", rel)
        for rel in sorted(present - set(listed)):
            bad(s["id"], "copy present but not listed in manifest", rel)
        for rel in man.get("missing") or []:
            if str(rel) in present:
                bad(s["id"], "recorded as missing before the batch, yet a copy exists", str(rel))
        for rel in sorted(set(listed) & present):
            try:
                sha = _sha((files_dir / rel).read_bytes())
            except OSError as e:
                bad(s["id"], f"copy unreadable: {e}", rel)
                continue
            if rel in last and not kept_since.get(rel):
                prev_id, prev_sha = last[rel]
                if prev_sha != sha:
                    bad(s["id"], f"differs from {prev_id} (sha256 {prev_sha[:12]} -> {sha[:12]}) although no kept "
                        "batch edited it in between", rel)
            last[rel] = (s["id"], sha)
            kept_since[rel] = set()
        if s.get("batch") in kept_edits:
            for rel in kept_edits[str(s["batch"])]:
                kept_since.setdefault(rel, set()).add(str(s["batch"]))
    return problems


def _repo(args: argparse.Namespace, run: Path) -> Path:
    if args.repo:
        repo = args.repo.expanduser()
    else:
        try:
            repo = Path(json.loads((run / "summary.json").read_text(encoding="utf-8"))["repo"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as e:
            raise ValueError("no --repo given and summary.json records no repo") from e
    if not repo.is_dir():
        raise ValueError(f"target repo not found: {repo}")
    return repo


def _text_list(items: list[dict[str, Any]]) -> str:
    out = []
    for d in items:
        out.append(f"{d['id']:<14} batch={d['batch'] or '?'} [{d['batch_status'] or '-'}]  "
                   f"{len(d['files'])} file(s), {d['total_bytes']} bytes" + (f"  ERROR: {d['error']}" if d['error'] else ""))
        for f in d["files"]:
            out.append(f"    {f['bytes'] if f['bytes'] is not None else '?':>9}  {(f['sha256'] or '?')[:12]}  {f['path']}")
        for m in d["missing"]:
            out.append(f"    {'(absent)':>9}  {'':12}  {m}")
    return "\n".join(out) + "\n"


def cmd_snapshots(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact

    conf = feature_config(_config(args), "snapshots", DEFAULTS)
    run = args.run.expanduser()
    if not run.is_dir():
        raise ValueError(f"run directory not found: {run}")
    actions = sum(bool(x) for x in (args.list, args.show, args.diff, args.verify))
    if actions > 1:
        raise ValueError("give at most one of --list, --show, --diff, --verify")
    snaps = discover(run)
    assign_batches(run, snaps)

    if args.show:
        sid, sep, rel = args.show.partition(":")
        if not sep or not rel:
            raise ValueError("--show expects ID:PATH, e.g. s002:pkg/api.py")
        path = _file(find(snaps, sid), rel)
        data = path.read_bytes()
        if len(data) > int(conf["max_show_bytes"]):
            raise ValueError(f"{rel} is {len(data)} bytes, above max_show_bytes")
        if b"\0" in data[:8192]:
            raise ValueError(f"{rel} looks binary; not printed")
        print(redact(data.decode("utf-8", "replace")), end="")
        return 0
    if args.diff:
        rows = diff_snapshot(find(snaps, args.diff), _repo(args, run), args.only)
        changed = [r for r in rows if r["state"] not in ("unchanged", "still-absent")]
        if args.format == "text":
            for r in rows:
                if r["diff"]:
                    print(r["diff"], end="")
            print(f"# {args.diff}: {len(changed)} of {len(rows)} file(s) differ from the repo")
        else:
            _emit({"snapshot": args.diff, "n_files": len(rows), "n_changed": len(changed), "files": rows})
        return 1 if args.exit_code and changed else 0
    if args.verify:
        problems = verify(run, snaps)
        if args.format == "text":
            for p in problems:
                print(f"{p['snapshot']}: {p['path'] + ': ' if p['path'] else ''}{p['problem']}")
            print(f"{len(snaps)} snapshot(s) checked, {len(problems)} problem(s)")
        else:
            _emit({"run": run.name, "n_snapshots": len(snaps), "ok": not problems, "problems": problems})
        return 1 if problems else 0
    items = [describe(s) for s in snaps]
    if args.format == "text":
        print(_text_list(items) if items else "no snapshots\n", end="")
    else:
        _emit({"run": run.name, "n_snapshots": len(items), "total_bytes": sum(i["total_bytes"] for i in items),
               "snapshots": items})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("snapshots", help="inspect a run's snapshots: list, show, diff vs repo, verify (read-only)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory, read-only")
    p.add_argument("--list", action="store_true", help="list snapshots (default action)")
    p.add_argument("--show", metavar="ID:PATH", default=None, help="print one snapshotted file")
    p.add_argument("--diff", metavar="ID", default=None, help="diff a snapshot against the current repo files")
    p.add_argument("--verify", action="store_true", help="check manifest/sha256 consistency (exit 1 on problems)")
    p.add_argument("--repo", type=Path, default=None, help="target repo for --diff (default: summary.json repo)")
    p.add_argument("--only", action="append", default=None, metavar="PATH", help="with --diff: only this file")
    p.add_argument("--exit-code", action="store_true", help="with --diff: exit 1 when a file differs")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_snapshots)
