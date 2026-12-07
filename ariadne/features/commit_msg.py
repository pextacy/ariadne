"""Commit messages: Conventional-Commit messages for a run's batches (printed only, never committed).

Usage::

    python -m ariadne commit-msg --run runs/<run>                       # JSON: one message per kept batch
    python -m ariadne commit-msg --run RUN --format text                # plain messages (for git commit -F)
    python -m ariadne commit-msg --run RUN --squash --ref "#123" --ref JIRA-42 --format text
    python -m ariadne commit-msg --run RUN --batch b02 --status rolled_back --type fix --scope http
    python -m ariadne commit-msg --run RUN --format text --out /tmp/msg.txt

Each message follows Conventional Commits 1.0::

    <type>(<scope>): <subject>          <= 72 characters (enforced)

    <body: what changed, sites, files with +/- lines, risk, test result; wrapped at 72>

    Ariadne-Run: <run name>
    Ariadne-Batch: b01                  (one per batch)
    Ariadne-Spec: <spec id>
    Refs: <each --ref>

The type is inferred per batch: ``build`` when every changed file is a dependency manifest
(pyproject.toml, requirements*.txt, setup.py...), ``test`` when every file is a test, else
``refactor``; ``--type`` overrides it. The scope is ``deps`` for manifests, else the single
module/file stem or common directory touched (``--scope`` overrides; ``--no-scope`` drops it).
By default one message is produced per **kept** batch; ``--status`` (repeatable) and ``--batch``
(repeatable) select others, ``--squash`` folds the selection into a single message.

All run text is passed through the guard's secret redaction and the final output is screened with
``Guard.check_message`` on the offline guard (blocked output is never printed; exit 1). This command
never runs git and never commits. Output: JSON (default) or ``--format text``; ``--out`` also writes
the rendered output to a file (the only write). Exit codes: 0 ok, 1 blocked by the guard, 2 bad input.

Config (``features.commit-msg``, optional): ``max_sites`` (15) and ``max_files`` (15) listed in a body,
``width`` (72), ``refs`` ([] default Refs trailers), ``statuses`` (["kept"]).
"""
from __future__ import annotations

import argparse
import difflib
import json
import posixpath
import re
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "commit-msg",
    "summary": "Conventional-Commit messages for a run (one per kept batch or --squash): subject <= 72, "
               "body with sites/files/risk/tests, Ariadne-Run/Refs trailers; prints only, never commits",
    "commands": ["commit-msg"],
}

DEFAULTS: dict[str, Any] = {"max_sites": 15, "max_files": 15, "width": 72, "refs": [], "statuses": ["kept"]}
SUBJECT_MAX = 72
TYPES = ("feat", "fix", "refactor", "build", "test", "chore", "perf", "style", "docs", "ci", "revert")
STATUSES = ("kept", "rolled_back", "skipped", "pending")
FORMATS = ("json", "text")
_SEPARATOR = "# ------------------------------------------------------------------------"
_MANIFEST_RE = re.compile(r"(^|/)(pyproject\.toml|setup\.py|setup\.cfg|requirements[^/]*\.(txt|in)|Pipfile(\.lock)?|"
                          r"poetry\.lock|uv\.lock|package(-lock)?\.json|go\.(mod|sum)|Cargo\.(toml|lock))$")
_TEST_RE = re.compile(r"(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.py$|conftest\.py$)")
_TRAILER_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*$")
_SCOPE_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*$")
_RISKS = ("high", "medium", "low")


def infer_type(files: list[str]) -> str:
    if files and all(_MANIFEST_RE.search(f) for f in files):
        return "build"
    if files and all(_TEST_RE.search(f) for f in files):
        return "test"
    return "refactor"


def infer_scope(files: list[str]) -> str | None:
    """``deps`` for manifests only; one file -> its module stem; else the deepest common directory."""
    if not files:
        return None
    if all(_MANIFEST_RE.search(f) for f in files):
        return "deps"
    if len(set(files)) == 1:
        stem = posixpath.splitext(posixpath.basename(files[0]))[0]
        return _clean_scope(stem)
    common = posixpath.commonpath([posixpath.dirname(f) or "." for f in files])
    return _clean_scope(posixpath.basename(common)) if common not in ("", ".") else None


def _clean_scope(text: str) -> str | None:
    s = re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-.")
    return s[:24] or None


def topic(spec: Any) -> str:
    """``requests-to-httpx`` -> ``requests to httpx``; else the lower-cased spec title."""
    sid = str(getattr(spec, "id", "") or "")
    if "-to-" in sid:
        a, _, b = sid.partition("-to-")
        return f"{a} to {b}"
    title = str(getattr(spec, "title", "") or sid or "migration")
    return title[:1].lower() + title[1:]


def line_counts(old: str, new: str) -> tuple[int, int]:
    """(added, removed) lines between ``old`` and ``new``."""
    a, b = old.splitlines(), new.splitlines()
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1
    return added, removed


def subject_line(ctype: str, scope: str | None, text: str, suffix: str, limit: int = SUBJECT_MAX) -> str:
    """``type(scope): text suffix`` shortened to ``limit``: trim text, then drop the scope, then the suffix."""
    for sc, sf in ((scope, suffix), (None, suffix), (None, "")):
        head = f"{ctype}({sc}): " if sc else f"{ctype}: "
        tail = f" {sf}" if sf else ""
        room = limit - len(head) - len(tail)
        if len(text) <= room:
            return head + text + tail
        if room >= 12:
            return head + text[: room - 3].rstrip() + "..." + tail
    head = f"{ctype}: "
    return (head + text)[: limit - 3] + "..."


def _wrap(text: str, width: int, indent: str = "") -> list[str]:
    return textwrap.wrap(text, width=width, initial_indent=indent,
                         subsequent_indent=" " * len(indent), break_long_words=False, break_on_hyphens=False) or [""]


def _check_batch(b: Any) -> None:
    """plan.json is not type-checked on load: refuse a batch whose fields would crash the message."""
    ok = (isinstance(b.id, str) and b.id.split() == [b.id] and isinstance(b.site_ids, list) and isinstance(b.test_result, dict)
          and isinstance(b.notes, str) and all(isinstance(getattr(e, k), str) for e in b.edits
                                               for k in ("path", "old_text", "new_text")))
    if not ok:
        raise ValueError(f"plan.json batch {b.id!r} is malformed (id must be one word; site_ids, edits, "
                         "test_result or notes has the wrong type)")


def select_batches(plan: Any, ids: list[str], statuses: list[str]) -> list[Any]:
    for b in plan.batches:
        _check_batch(b)
    known = {b.id for b in plan.batches}
    missing = [i for i in ids if i not in known]
    if missing:
        raise ValueError(f"unknown batch id(s): {', '.join(missing)} (plan has {', '.join(sorted(known))})")
    chosen = [b for b in plan.batches if (not ids or b.id in ids) and (not statuses or b.status in statuses)]
    if not chosen:
        have = Counter(b.status for b in plan.batches)
        raise ValueError(f"no batch matches (statuses {statuses or 'any'}, ids {ids or 'any'}); the plan has "
                         + ", ".join(f"{n} {s}" for s, n in sorted(have.items())))
    return chosen


def build_message(batches: list[Any], run: Any, opts: dict[str, Any], *, ctype: str | None, scope: str | None,
                  no_scope: bool, refs: list[str], trailers: list[tuple[str, str]]) -> dict[str, Any]:
    """One message covering ``batches`` (a single batch, or the squashed selection)."""
    from ariadne.features.pr_body import _Text

    clean = _Text(400)
    width = int(opts["width"])
    site_by_id = {s.id: s for s in run.sites}
    files: dict[str, list[int]] = {}
    for b in batches:
        for e in b.edits:
            add, rem = line_counts(e.old_text, e.new_text)
            row = files.setdefault(e.path, [0, 0])
            row[0] += add
            row[1] += rem
    site_ids = [sid for b in batches for sid in b.site_ids]
    sites = [site_by_id[sid] for sid in site_ids if sid in site_by_id]
    if not files:     # a batch without edits (e.g. skipped): fall back to its sites' files
        for s in sites:
            files.setdefault(s.path, [0, 0])
    paths = sorted(files)
    t = ctype or infer_type(paths)
    sc = None if no_scope else (scope or infer_scope(paths))
    what = f"migrate {topic(run.plan.spec)}"
    if len(paths) == 1:
        what += f" in {posixpath.basename(paths[0])}"
    ids = [b.id for b in batches]
    suffix = f"({ids[0]})" if len(ids) == 1 else f"({len(ids)} batches)"
    subject = subject_line(t, sc, clean(what, 200), suffix)

    risks = Counter(str(getattr(s, "risk", "") or b.risk) for b in batches for s in
                    [site_by_id[x] for x in b.site_ids if x in site_by_id])
    top_risk = next((r for r in _RISKS if any(b.risk == r for b in batches)), clean(batches[0].risk, 20))
    ins, dels = sum(v[0] for v in files.values()), sum(v[1] for v in files.values())
    body: list[str] = []
    intro = (f"Migrate {topic(run.plan.spec)} ({clean(run.plan.spec.id, 80)}): {len(sites)} site(s) in "
             f"{len(paths)} file(s), +{ins}/-{dels} line(s), batch{'es' if len(ids) > 1 else ''} "
             f"{', '.join(ids)}.")
    body += _wrap(intro, width)
    body += ["", f"Risk: {top_risk} ("
             + ", ".join(f"{risks[r]} {r}" for r in _RISKS if risks[r]) + ")" if risks else f"Risk: {top_risk}"]
    statuses = sorted({clean(b.status, 20) for b in batches})
    if statuses != ["kept"]:
        body += _wrap(f"Batch status: {', '.join(statuses)} (not all batches were kept by the run).", width)
    tests = []
    for b in batches:
        tr = b.test_result or {}
        if tr.get("summary") or tr.get("gate"):
            ok = tr.get("gate_passed", tr.get("passed"))
            verdict = "passed" if ok else "failed" if ok is not None else "unknown"
            gate = f"{clean(tr['gate'], 40)} gate " if tr.get("gate") else ""
            tests.append(f"{b.id} {gate}{verdict}: {clean(tr.get('summary', ''), 120)}".rstrip(": "))
    if tests:
        body += ["Tests:"] + [ln for x in tests for ln in _wrap(x, width, "- ")]
    max_sites, max_files = int(opts["max_sites"]), int(opts["max_files"])
    if sites:
        body += ["", f"Sites ({len(sites)}):"]
        for s in sites[:max_sites]:
            tags = ", ".join(map(str, s.tags[:3])) if getattr(s, "tags", None) else ""
            text = f"{clean(s.path, 120)}:{clean(s.line, 12)} [{clean(s.risk or '?', 20)}]" + (f" {clean(tags, 60)}" if tags else "")
            body += _wrap(text, width, "- ")
        if len(sites) > max_sites:
            body.append(f"- ... and {len(sites) - max_sites} more")
    body += ["", f"Files ({len(paths)}):"]
    for p in paths[:max_files]:
        a, r = files[p]
        body += _wrap(f"{clean(p, 160)} (+{a}/-{r})", width, "- ")
    if len(paths) > max_files:
        body.append(f"- ... and {len(paths) - max_files} more")
    notes = [clean(b.notes, 200) for b in batches if b.notes]
    if notes:
        body += ["", "Notes:"] + [ln for n in notes for ln in _wrap(n, width, "- ")]

    trailer_rows = [("Ariadne-Run", clean(run.run_dir.name, 100))]
    trailer_rows += [("Ariadne-Batch", i) for i in ids]
    trailer_rows.append(("Ariadne-Spec", clean(run.plan.spec.id, 100)))
    trailer_rows += [("Refs", clean(r, 120)) for r in refs]
    trailer_rows += [(k, clean(v, 120)) for k, v in trailers]
    message = "\n".join([subject, "", *body, "", *(f"{k}: {v}" for k, v in trailer_rows)]) + "\n"
    return {"batches": ids, "type": t, "scope": sc, "subject": subject, "subject_length": len(subject),
            "body": "\n".join(body), "trailers": [{"key": k, "value": v} for k, v in trailer_rows],
            "files": [clean(p, 160) for p in paths], "n_sites": len(sites), "insertions": ins, "deletions": dels,
            "risk": top_risk, "message": message, "redactions": clean.redactions}


def lint(msg: dict[str, Any], width: int) -> list[str]:
    """Conventional-Commit / git style problems of a built message (empty = ok)."""
    problems = []
    lines = msg["message"].rstrip("\n").split("\n")
    subject = lines[0]
    if len(subject) > SUBJECT_MAX:
        problems.append(f"subject is {len(subject)} > {SUBJECT_MAX} characters")
    if not re.match(r"^[a-z]+(\([a-z0-9._/-]+\))?!?: \S", subject):
        problems.append("subject is not '<type>(<scope>): <description>'")
    if len(lines) > 1 and lines[1] != "":
        problems.append("no blank line after the subject")
    # an over-long line is only a problem when it could have been wrapped (not one unbreakable path)
    long = [i + 1 for i, ln in enumerate(lines[2:], 2)
            if len(ln) > max(width, SUBJECT_MAX) and len(ln.removeprefix("- ").strip().split()) > 1]
    if long:
        problems.append(f"body line(s) {long[:5]} longer than {width}")
    return problems


def build(run: Any, opts: dict[str, Any], *, ids: list[str], statuses: list[str], squash: bool,
          ctype: str | None, scope: str | None, no_scope: bool, refs: list[str],
          trailers: list[tuple[str, str]]) -> dict[str, Any]:
    batches = select_batches(run.plan, ids, statuses)
    groups = [batches] if squash else [[b] for b in batches]
    msgs = [build_message(g, run, opts, ctype=ctype, scope=scope, no_scope=no_scope, refs=refs, trailers=trailers)
            for g in groups]
    for m in msgs:
        m["lint"] = lint(m, int(opts["width"]))
    return {"run": run.run_dir.name, "spec": run.plan.spec.id, "mode": "squash" if squash else "per-batch",
            "statuses": statuses or None, "n_messages": len(msgs), "messages": msgs,
            "note": "printed only: Ariadne never creates commits; hand the message to your own commit command"}


def render_text(result: dict[str, Any]) -> str:
    msgs = result["messages"]
    if len(msgs) == 1:
        return msgs[0]["message"].rstrip("\n")
    parts = [f"{_SEPARATOR}\n# commit {i}/{len(msgs)}: {', '.join(m['batches'])}\n{m['message'].rstrip()}"
             for i, m in enumerate(msgs, 1)]
    return "\n\n".join(parts)


def parse_trailers(raw: list[str] | None) -> list[tuple[str, str]]:
    out = []
    for item in raw or []:
        key, sep, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not _TRAILER_KEY_RE.match(key) or not value or "\n" in value:
            raise ValueError(f"--trailer must be KEY=VALUE with KEY like Reviewed-by, got {item!r}")
        out.append((key, value))
    return out


def cmd_commit_msg(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features.pr_body import load_run, screen

    cfg = _config(args)
    opts = feature_config(cfg, "commit-msg", DEFAULTS)
    for k in ("max_sites", "max_files", "width"):
        if not isinstance(opts[k], int) or opts[k] < 1:
            raise ValueError(f"features.commit-msg.{k} must be a positive int")
    if args.scope is not None and not _SCOPE_RE.match(args.scope):
        raise ValueError(f"--scope must be lower-case letters, digits, . _ / -, got {args.scope!r}")
    refs = [*map(str, opts.get("refs") or []), *(args.ref or [])]
    if any(not r.strip() or "\n" in r for r in refs):
        raise ValueError("--ref values must be non-empty single lines")
    statuses = list(args.status or []) or ([] if args.batch else list(opts["statuses"]))
    bad = [s for s in statuses if s not in STATUSES]
    if bad:
        raise ValueError(f"unknown status {bad}; use {', '.join(STATUSES)}")
    run = load_run(args.run.expanduser().resolve())
    result = build(run, opts, ids=list(args.batch or []), statuses=statuses, squash=args.squash, ctype=args.type,
                   scope=args.scope, no_scope=args.no_scope, refs=refs, trailers=parse_trailers(args.trailer))
    text = render_text(result) if args.format == "text" else json.dumps(result, indent=2, default=str)
    verdict = screen(cfg, text)
    if not verdict.get("allowed"):
        print(json.dumps({"blocked": True, "guard": verdict}, indent=2, default=str))
        return 1
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir():
            raise ValueError(f"--out must be a file path, not the directory {out}")
        if out.parent == run.run_dir:
            raise ValueError("--out must not point into the run directory")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("commit-msg", help="Conventional-Commit messages for a run's batches (printed, never committed)")
    p.add_argument("--run", type=Path, required=True, help="run directory (plan.json required; read-only)")
    p.add_argument("--batch", action="append", default=None, metavar="ID", help="only this batch (repeatable)")
    p.add_argument("--status", action="append", default=None, choices=STATUSES,
                   help="batch status to include (repeatable; default kept)")
    p.add_argument("--squash", action="store_true", help="one message for all selected batches")
    p.add_argument("--type", choices=TYPES, default=None, help="commit type (default: inferred)")
    p.add_argument("--scope", default=None, help="commit scope (default: inferred)")
    p.add_argument("--no-scope", action="store_true", help="omit the scope")
    p.add_argument("--ref", action="append", default=None, help="add a 'Refs:' trailer (repeatable)")
    p.add_argument("--trailer", action="append", default=None, metavar="KEY=VALUE",
                   help="extra trailer, e.g. Reviewed-by=Name (repeatable)")
    p.add_argument("--format", choices=FORMATS, default="json", help="output format (default json)")
    p.add_argument("--out", type=Path, default=None, help="also write the output here")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_commit_msg)
