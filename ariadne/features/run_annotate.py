"""Run annotations: attach notes and tags to run directories.

Usage::

    ariadne annotate --run runs/RUN --add-note "rolled back b02: shared session test"
    ariadne annotate --run runs/RUN --tag demo --tag needs-review
    ariadne annotate --run runs/RUN --untag needs-review --tag reviewed
    ariadne annotate --run runs/RUN --show                   # notes and tags of one run
    ariadne annotate --find-tag demo                         # runs under report.out_dir with tag "demo"
    ariadne annotate --find-tag demo --dir /path/to/runs

Annotations live in ``<run>/notes.json``::

    {"version": 1, "tags": ["demo", "reviewed"],
     "notes": [{"ts": "2026-12-05T10:00:00+01:00", "text": "..."}]}

Note text passes through the guard's secret redactor before it is stored, so a pasted key
never reaches disk; it is redacted again when shown. Tags are normalised to lower case and
must match ``[a-z0-9][a-z0-9._:-]{0,63}``. ``--add-note``, ``--tag`` and ``--untag`` are
repeatable and can be combined in one call; the file is rewritten atomically and only when
something changed. ``notes.json`` is the only file this command ever writes.

Prints JSON: the run's annotations (after the change), or for ``--find-tag`` the matching
runs with their tags and note count. Exit codes: 0 ok, 1 ``--find-tag`` found nothing,
2 bad input. Config (``features.annotate``, optional): ``max_note_chars`` (default 2000).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "annotate",
    "summary": "attach redacted notes and tags to runs (<run>/notes.json); show them, find runs by tag",
    "commands": ["annotate"],
}

DEFAULTS: dict[str, Any] = {"max_note_chars": 2000}

NOTES_FILE = "notes.json"
NOTES_VERSION = 1
_TAG = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,63}$")


def normalise_tag(tag: str) -> str:
    """Lower-cased, stripped tag; ValueError if it is not a valid tag."""
    t = tag.strip().lower()
    if not _TAG.match(t):
        raise ValueError(f"invalid tag {tag!r}: use 1-64 chars of a-z 0-9 . _ : - (starting with a letter or digit)")
    return t


def clean_note(text: str, max_chars: int) -> str:
    """Redacted, stripped note text; ValueError when empty or too long."""
    from ariadne.guard.policy import redact

    note = redact(text.strip())
    if not note:
        raise ValueError("a note must not be empty")
    if len(note) > max_chars:
        raise ValueError(f"note is {len(note)} chars; the limit is {max_chars}")
    return note


def empty() -> dict[str, Any]:
    return {"version": NOTES_VERSION, "tags": [], "notes": []}


def load(run_dir: Path) -> dict[str, Any]:
    """The run's annotations (empty when ``notes.json`` does not exist); ValueError if corrupt."""
    path = run_dir / NOTES_FILE
    if not path.exists():
        return empty()
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path} is not a regular file")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("tags", []), list) \
            or not isinstance(data.get("notes", []), list):
        raise ValueError(f"{path} must be an object with 'tags' and 'notes' lists")
    tags = [t for t in data.get("tags", []) if isinstance(t, str)]
    notes = [n for n in data.get("notes", []) if isinstance(n, dict) and isinstance(n.get("text"), str)]
    return {"version": NOTES_VERSION, "tags": tags, "notes": notes}


def save(run_dir: Path, data: dict[str, Any]) -> Path:
    """Write ``notes.json`` atomically (temp file in the run dir, then rename)."""
    path = run_dir / NOTES_FILE
    if path.is_symlink():
        raise ValueError(f"{path} is a symlink; refusing to write through it")
    fd, tmp = tempfile.mkstemp(prefix=".notes.", suffix=".json", dir=run_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


def apply_changes(data: dict[str, Any], *, notes: list[str], tags: list[str], untags: list[str],
                  max_chars: int, now: str | None = None) -> tuple[dict[str, Any], bool]:
    """New annotations after adding ``notes``/``tags`` and removing ``untags``; (data, changed)."""
    new_tags = [normalise_tag(t) for t in tags]
    drop = {normalise_tag(t) for t in untags}
    clash = drop & set(new_tags)
    if clash:
        raise ValueError(f"tag(s) both added and removed: {', '.join(sorted(clash))}")
    new_notes = [clean_note(n, max_chars) for n in notes]
    stamp = now or datetime.now().astimezone().isoformat(timespec="seconds")
    out = {"version": NOTES_VERSION,
           "tags": sorted({t for t in [*data["tags"], *new_tags] if t not in drop}),
           "notes": [*data["notes"], *({"ts": stamp, "text": n} for n in new_notes)]}
    changed = out["tags"] != sorted(set(data["tags"])) or len(out["notes"]) != len(data["notes"])
    return out, changed


def view(run_dir: Path, data: dict[str, Any]) -> dict[str, Any]:
    """Display form: notes re-redacted (a hand-edited file may hold secrets)."""
    from ariadne.guard.policy import redact

    return {"run": run_dir.name, "path": str(run_dir), "tags": data["tags"], "n_notes": len(data["notes"]),
            "notes": [{"ts": n.get("ts"), "text": redact(n["text"])} for n in data["notes"]]}


def find_tag(root: Path, tag: str) -> list[dict[str, Any]]:
    """Runs directly under ``root`` whose notes.json carries ``tag``; unreadable files are reported."""
    from ariadne.features.runs_list import is_run_dir

    if not root.is_dir():
        raise OSError(f"run directory root {root} does not exist or is not a directory")
    wanted = normalise_tag(tag)
    found: list[dict[str, Any]] = []
    for d in sorted(root.iterdir()):
        if not (d / NOTES_FILE).exists() or not is_run_dir(d):
            continue
        try:
            data = load(d)
        except ValueError as e:
            found.append({"run": d.name, "path": str(d), "error": str(e)})
            continue
        if wanted in data["tags"]:
            found.append({"run": d.name, "path": str(d), "tags": data["tags"], "n_notes": len(data["notes"])})
    return found


def _run_dir(p: Path) -> Path:
    from ariadne.features.runs_list import is_run_dir
    from ariadne.pipeline import resolve_path

    cand = p.expanduser()
    if not cand.exists():
        cand = resolve_path(p)
    cand = cand.resolve()
    if not is_run_dir(cand):
        raise ValueError(f"{p} is not a run directory (no summary.json / events.jsonl / plan.json ...)")
    return cand


def cmd_annotate(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    fc = feature_config(cfg, "annotate", DEFAULTS)
    if args.find_tag is not None:
        if args.run or args.add_note or args.tag or args.untag or args.show:
            raise ValueError("--find-tag cannot be combined with --run or the editing flags")
        root = (args.dir or out_dir(cfg)).expanduser().resolve()
        runs = find_tag(root, args.find_tag)
        _emit({"root": str(root), "tag": normalise_tag(args.find_tag), "n_runs": len(runs), "runs": runs})
        return 0 if runs else 1
    if args.run is None:
        raise ValueError("pass --run RUN (with --add-note/--tag/--untag/--show) or --find-tag TAG")
    if not (args.add_note or args.tag or args.untag or args.show):
        raise ValueError("nothing to do: pass --add-note, --tag, --untag or --show")
    run_dir = _run_dir(args.run)
    max_chars = int(fc["max_note_chars"])
    if max_chars < 1:
        raise ValueError("features.annotate.max_note_chars must be >= 1")
    data, changed = apply_changes(load(run_dir), notes=args.add_note or [], tags=args.tag or [],
                                  untags=args.untag or [], max_chars=max_chars)
    if changed:
        save(run_dir, data)
    _emit({**view(run_dir, data), "changed": changed})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("annotate", help="attach notes/tags to a run (<run>/notes.json), show them, find runs by tag")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--run", type=Path, default=None, help="run directory to annotate or show")
    p.add_argument("--add-note", action="append", metavar="TEXT", help="append a note (redacted; repeatable)")
    p.add_argument("--tag", action="append", metavar="T", help="add a tag (repeatable)")
    p.add_argument("--untag", action="append", metavar="T", help="remove a tag (repeatable)")
    p.add_argument("--show", action="store_true", help="print the run's notes and tags")
    p.add_argument("--find-tag", metavar="T", default=None, help="list runs carrying tag T (exit 1 if none)")
    p.add_argument("--dir", type=Path, default=None, help="run root for --find-tag (default: config report.out_dir)")
    p.set_defaults(func=cmd_annotate)
