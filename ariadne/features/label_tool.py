"""Ground-truth labelling: turn a run's sites into a hand-checked ``ground_truth.json``.

AST ground truth only sees what Python's ``ast`` can resolve. For a real evaluation a human
confirms each site the run found (true / false positive) and adds the sites it missed; this
command keeps those labels in a JSON file and exports them in the ground-truth format the
eval tools read (``truth`` like ``ariadne fixture`` plus the ``GroundTruth.to_dict()`` keys).

Usage::

    ariadne label --init --run runs/<run> --out labels.json          # seed: one unlabeled entry per site
    ariadne label --labels labels.json --mark L0003 --as false --note "docstring mention"
    ariadne label --labels labels.json --mark L0001 --mark L0002 --as true
    ariadne label --labels labels.json --mark unlabeled --as true    # every still-unlabeled entry
    ariadne label --labels labels.json --add simple_salesforce/api.py:120 --note "missed alias"
    ariadne label --labels labels.json --stats
    ariadne label --labels labels.json --export ground_truth.json    # needs every entry labelled

``--mark`` takes a label id (``L0001``), a site id from sites.json, ``path:line`` or the word
``unlabeled``. ``--add`` records a missed site (status true, source manual); its snippet and
statement span are read from the run's repo when available. ``--export`` refuses while entries
are still unlabeled unless ``--allow-unlabeled`` (those are then left out).

Writes: ``--init`` writes only ``--out`` (refuses to overwrite without ``--force``); ``--mark``
and ``--add`` rewrite the ``--labels`` file; ``--export`` writes only its target (``--force`` to
overwrite). The run and the repo are only read. Snippets pass through ``guard.policy.redact``.

Exit codes: 0 ok, 2 bad input (unknown id, malformed file, existing output).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne.features._shared import ratio as _ratio, utc_now_iso as _now

FEATURE = {
    "name": "label",
    "summary": "hand-label a run's sites as true/false positives, add missed sites, stats, export ground_truth.json",
    "commands": ["label"],
}

FORMAT = "ariadne-labels"
VERSION = 1
STATUSES = ("unlabeled", "true", "false")
SNIPPET_CHARS = 200


def load_labels(path: Path) -> dict[str, Any]:
    from ariadne.features._label_tool_truth import read_json

    doc = read_json(path, "labels file")
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or not isinstance(doc.get("labels"), list):
        raise ValueError(f"{path} is not an ariadne labels file (create one with `label --init`)")
    for lab in doc["labels"]:
        if not isinstance(lab, dict) or not {"id", "path", "line", "status"} <= set(lab):
            raise ValueError(f"{path}: malformed label entry {lab!r}")
        if lab["status"] not in STATUSES:
            raise ValueError(f"{path}: label {lab['id']} has unknown status {lab['status']!r}")
    return doc


def save_labels(path: Path, doc: dict[str, Any]) -> None:
    doc["updated_at"] = _now()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _check_new_output(path: Path, force: bool) -> Path:
    path = Path(path).expanduser().resolve()
    if path.exists() and (path.is_dir() or not force):
        raise ValueError(f"{path} already exists (use --force to overwrite a file)")
    if not path.parent.is_dir():
        raise OSError(f"output directory does not exist: {path.parent}")
    return path


def _snippet(repo: Path | None, path: str, line: int) -> str:
    from ariadne.guard.policy import redact

    if repo is None or not (repo / path).resolve().is_relative_to(repo.resolve()):
        return ""
    try:
        lines = (repo / path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return redact(lines[line - 1].strip())[:SNIPPET_CHARS] if 0 < line <= len(lines) else ""


def _repo_of(doc: dict[str, Any]) -> Path | None:
    raw = doc.get("repo")
    path = Path(raw) if raw else None
    return path if path and path.is_dir() else None


def init_labels(run_dir: Path, repo: Path | None = None) -> dict[str, Any]:
    """A fresh labels document with one ``unlabeled`` entry per distinct (path, line) site of the run."""
    from ariadne.features._label_tool_truth import run_files, run_repo_spec, run_sites
    from ariadne.guard.policy import redact

    run = run_files(run_dir)
    repo_path, spec = run_repo_spec(run, repo, None)
    labels: list[dict[str, Any]] = []
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    for site in sorted(run_sites(run["dir"]), key=lambda s: (str(s["path"]), int(s["line"]))):
        key = (str(site["path"]), int(site["line"]))
        if key in seen:
            seen[key]["site_ids"].append(str(site.get("id", "")))
            continue
        snippet = redact(str(site.get("snippet") or "").strip())[:SNIPPET_CHARS] or _snippet(repo_path, *key)
        lab = {"id": f"L{len(labels) + 1:04d}", "path": key[0], "line": key[1], "status": "unlabeled",
               "source": "run", "site_ids": [str(site.get("id", ""))], "snippet": snippet,
               "risk": site.get("risk"), "note": ""}
        seen[key] = lab
        labels.append(lab)
    return {"format": FORMAT, "version": VERSION, "created_at": _now(), "run": str(run["dir"]),
            "repo": str(repo_path) if repo_path else None, "spec": spec.id if spec else None, "labels": labels}


def _parse_loc(text: str) -> tuple[str, int]:
    path, sep, line = text.rpartition(":")
    if not sep or not path or not line.isdigit() or int(line) < 1:
        raise ValueError(f"expected path:line, got {text!r}")
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    if path.startswith("/") or ".." in path.split("/") or (len(path) > 1 and path[1] == ":"):
        raise ValueError(f"expected a repo-relative path, got {text!r}")
    return path, int(line)


def resolve_refs(doc: dict[str, Any], refs: list[str]) -> list[dict[str, Any]]:
    """Labels named by ids, site ids, ``path:line`` or ``unlabeled``; ValueError for an unknown ref."""
    out: dict[str, dict[str, Any]] = {}
    for ref in refs:
        if ref == "unlabeled":
            out.update({lab["id"]: lab for lab in doc["labels"] if lab["status"] == "unlabeled"})
            continue
        hits = [lab for lab in doc["labels"] if lab["id"] == ref or ref in lab.get("site_ids", [])]
        if not hits and ":" in ref:
            try:
                loc = _parse_loc(ref)
            except ValueError:
                loc = None
            hits = [lab for lab in doc["labels"] if (lab["path"], lab["line"]) == loc]
        if not hits:
            raise ValueError(f"no label matches {ref!r} (use a label id, a site id or path:line)")
        out.update({lab["id"]: lab for lab in hits})
    return list(out.values())


def mark(doc: dict[str, Any], refs: list[str], status: str, note: str | None) -> list[str]:
    """Set ``status`` (and ``note`` when given) on every referenced label; returns their ids."""
    if status not in ("true", "false", "unlabeled"):
        raise ValueError(f"--as must be true, false or unlabeled, got {status!r}")
    labs = resolve_refs(doc, refs)
    for lab in labs:
        lab["status"] = status
        lab["labelled_at"] = _now()
        if note is not None:
            lab["note"] = note
    return [lab["id"] for lab in labs]


def add(doc: dict[str, Any], loc: str, note: str | None) -> dict[str, Any]:
    """Record a site the run missed (status true, source manual)."""
    path, line = _parse_loc(loc)
    for lab in doc["labels"]:
        if (lab["path"], lab["line"]) == (path, line):
            raise ValueError(f"{path}:{line} is already label {lab['id']} ({lab['status']}); use --mark")
    repo = _repo_of(doc)
    if repo is not None and not (repo / path).is_file():
        raise ValueError(f"{path} does not exist in {repo}")
    n = max((int(str(lab["id"])[1:]) for lab in doc["labels"] if str(lab["id"])[1:].isdigit()), default=0) + 1
    lab = {"id": f"L{n:04d}", "path": path, "line": line, "status": "true", "source": "manual", "site_ids": [],
           "snippet": _snippet(repo, path, line), "risk": None, "note": note or "", "labelled_at": _now()}
    doc["labels"].append(lab)
    return lab


def stats(doc: dict[str, Any]) -> dict[str, Any]:
    """Progress and the run's measured precision/recall against the labels so far."""
    labels = doc["labels"]
    by_status = Counter(lab["status"] for lab in labels)
    run_labs = [lab for lab in labels if lab.get("source") == "run"]
    run_true = sum(lab["status"] == "true" for lab in run_labs)
    run_false = sum(lab["status"] == "false" for lab in run_labs)
    manual = sum(lab.get("source") == "manual" and lab["status"] == "true" for lab in labels)
    files: dict[str, Counter[str]] = {}
    for lab in labels:
        files.setdefault(lab["path"], Counter())[lab["status"]] += 1
    return {
        "run": doc.get("run"), "spec": doc.get("spec"), "n_labels": len(labels),
        "by_status": {s: by_status.get(s, 0) for s in STATUSES},
        "progress": _ratio(len(labels) - by_status.get("unlabeled", 0), len(labels)),
        "complete": by_status.get("unlabeled", 0) == 0,
        "run_sites": len(run_labs), "true_positives": run_true, "false_positives": run_false,
        "missed_added": manual,
        "precision": _ratio(run_true, run_true + run_false),
        "recall": _ratio(run_true, run_true + manual),
        "n_truth": run_true + manual,
        "files": {p: {s: c.get(s, 0) for s in STATUSES} for p, c in sorted(files.items())},
    }


def export(doc: dict[str, Any], allow_unlabeled: bool) -> dict[str, Any]:
    """Ground-truth document of every ``true`` label."""
    from ariadne.features._label_tool_truth import export_doc, statement_spans

    pending = [lab["id"] for lab in doc["labels"] if lab["status"] == "unlabeled"]
    if pending and not allow_unlabeled:
        shown = ", ".join(pending[:10]) + (" ..." if len(pending) > 10 else "")
        raise ValueError(f"{len(pending)} label(s) still unlabeled ({shown}); label them or pass --allow-unlabeled")
    pairs = sorted({(lab["path"], int(lab["line"])) for lab in doc["labels"] if lab["status"] == "true"})
    meta = {"spec": doc.get("spec"), "run": doc.get("run"), "labelled": True,
            "counts": {"sites": len(pairs), "excluded_unlabeled": len(pending),
                       "false_positives": sum(lab["status"] == "false" for lab in doc["labels"])}}
    return export_doc(pairs, statement_spans(_repo_of(doc), pairs), meta)


def _need(args: argparse.Namespace, *names: str) -> None:
    missing = [f"--{n.replace('_', '-')}" for n in names if getattr(args, n) in (None, [])]
    if missing:
        raise ValueError(f"this action needs {', '.join(missing)}")


def cmd_label(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit

    if args.init:
        _need(args, "run", "out")
        out = _check_new_output(args.out, args.force)
        doc = init_labels(args.run, args.repo)
        save_labels(out, doc)
        _emit({"action": "init", "labels": str(out), "n_labels": len(doc["labels"]), "spec": doc["spec"],
               "repo": doc["repo"]})
        return 0
    _need(args, "labels")
    path = Path(args.labels).expanduser().resolve()
    doc = load_labels(path)
    if args.mark:
        if args.as_ is None:
            raise ValueError("--mark needs --as true|false")
        ids = mark(doc, args.mark, args.as_, args.note)
        save_labels(path, doc)
        _emit({"action": "mark", "labels": str(path), "status": args.as_, "marked": ids,
               "remaining_unlabeled": sum(lab["status"] == "unlabeled" for lab in doc["labels"])})
    elif args.add:
        lab = add(doc, args.add, args.note)
        save_labels(path, doc)
        _emit({"action": "add", "labels": str(path), "label": lab})
    elif args.export:
        out = _check_new_output(args.export, args.force)
        truth = export(doc, args.allow_unlabeled)
        out.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
        _emit({"action": "export", "ground_truth": str(out), **truth["counts"]})
    else:
        _emit(stats(doc))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser(
        "label", help="manage hand-checked ground-truth labels for a run (init, mark, add, stats, export)",
        description="Seed labels from a run's sites, mark them true/false, add missed sites, "
                    "show precision/recall so far and export ground_truth.json.",
    )
    act = p.add_mutually_exclusive_group(required=True)
    act.add_argument("--init", action="store_true", help="create a labels file from --run's sites (writes --out)")
    act.add_argument("--mark", action="append", metavar="ID",
                     help="label id, site id, path:line or 'unlabeled' to set --as on (repeatable)")
    act.add_argument("--add", metavar="PATH:LINE", help="record a site the run missed (status true)")
    act.add_argument("--stats", action="store_true", help="progress and precision/recall so far")
    act.add_argument("--export", type=Path, metavar="FILE", help="write ground_truth.json from the true labels")
    p.add_argument("--run", type=Path, default=None, help="run directory to seed from (with --init)")
    p.add_argument("--repo", type=Path, default=None, help="target repo (default: the run's summary.json repo)")
    p.add_argument("--out", type=Path, default=None, help="labels file to create (with --init)")
    p.add_argument("--labels", type=Path, default=None, help="labels file to read/update")
    p.add_argument("--as", dest="as_", choices=("true", "false", "unlabeled"), default=None,
                   help="status for --mark")
    p.add_argument("--note", default=None, help="free-text note stored on the label (--mark/--add)")
    p.add_argument("--allow-unlabeled", action="store_true", help="--export even if some labels are unlabeled")
    p.add_argument("--force", action="store_true", help="overwrite an existing --out / --export file")
    p.set_defaults(func=cmd_label)
