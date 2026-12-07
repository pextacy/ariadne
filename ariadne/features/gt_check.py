"""Validate a ground-truth or labels file against a repo before trusting any recall number built on it.

Usage::

    ariadne gt-check --truth ground_truth.json --repo R --spec specs/requests-to-httpx.json
    ariadne gt-check --truth labels.json                       # repo/spec taken from the labels file
    ariadne gt-check --truth gt.json --repo R --format text --strict
    ariadne gt-check --truth gt.json --repo R --fix-sort --out gt.sorted.json

Accepted files: ``ariadne label`` labels files (``format: ariadne-labels``), ground-truth documents
(``{"truth": [...]}`` from ``label --export`` / ``ariadne fixture``, or ``GroundTruth.to_dict()``
with ``usages`` / ``statement_spans`` / ``import_statements``) and bare ``[[path, line], ...]`` lists.

Checks (``severity`` error unless noted):

* ``schema``          an entry is not ``[path, line]`` / ``{path, line}``, the path is absolute or
                      has ``..``, the line is not an int >= 1, or a label status is unknown;
* ``duplicate``       the same (path, line) appears more than once (also duplicate label ids);
* ``unsorted``        (warning) entries are not in (path, line) order;
* ``inconsistent``    ``truth`` and ``usages`` both present but listing different lines;
* ``bad_span``        a statement/import span ``[path, line, start, end]`` without start <= line <= end
                      or for a line that is not in the truth;
* ``missing_file`` / ``line_out_of_range``   the referenced file or line does not exist in the repo;
* ``no_symbol``       the line no longer uses a ``source_api`` symbol of the spec: for ``.py`` files
                      it is not an AST usage, an import line or inside a usage's statement
                      (``eval.groundtruth``); for other files (or unparsable ones) the line does
                      not mention a source_api top-level module as a word;
* ``false_label_is_usage``  (warning) a label marked ``false`` is an AST usage after all.

``coverage`` (informational) lists AST usages of the spec in the repo that a truth document does
not contain (skipped for labels files, which only cover what a run found).

``--fix-sort --out F`` writes a normalized copy: invalid rows dropped, entries de-duplicated and
sorted (labels by path, line, id). The input is never modified; ``--out`` must differ from it and
not exist unless ``--force``. Line snippets pass through ``guard.policy.redact``.

Exit codes: 0 no errors (warnings allowed unless ``--strict``), 1 errors found, 2 bad input.
Config (``features.gt-check``, optional): ``max_issues`` (200), ``max_unlisted`` (20).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "gt-check",
    "summary": "validate a ground-truth/labels file against a repo: files/lines exist, lines still use a "
               "source_api symbol, duplicates, order, schema; --fix-sort writes a normalized copy",
    "commands": ["gt-check"],
}

DEFAULTS: dict[str, Any] = {"max_issues": 200, "max_unlisted": 20}
LABEL_STATUSES = ("unlabeled", "true", "false")
SNIPPET_CHARS = 160


def _issue(severity: str, code: str, message: str, *, index: int | None = None, path: str | None = None,
           line: int | None = None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"severity": severity, "code": code, "message": message}
    if index is not None:
        out["index"] = index
    if path is not None:
        out["path"] = path
    if line is not None:
        out["line"] = line
    out.update(extra)
    return out


def _pair(item: Any) -> tuple[str, int] | str:
    """(path, line) or an error message."""
    if isinstance(item, dict) and "path" in item and "line" in item:
        path, line = item["path"], item["line"]
    elif isinstance(item, (list, tuple)) and len(item) >= 2:
        path, line = item[0], item[1]
    else:
        return f"expected [path, line] or {{path, line}}, got {json.dumps(item)[:80]}"
    if not isinstance(path, str) or not path.strip():
        return f"path must be a non-empty string, got {path!r}"
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        return f"line must be an integer >= 1, got {line!r}"
    norm = path.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:/", norm) or ".." in norm.split("/"):
        return f"path must be repo-relative without '..', got {path!r}"
    while norm.startswith("./"):
        norm = norm[2:]
    return norm, line


def detect(doc: Any) -> str:
    if isinstance(doc, list):
        return "list"
    if isinstance(doc, dict):
        if doc.get("format") == "ariadne-labels" and isinstance(doc.get("labels"), list):
            return "labels"
        if isinstance(doc.get("truth"), list) or isinstance(doc.get("usages"), list):
            return "truth"
    raise ValueError("not a ground-truth file: expected a labels file, an object with a 'truth' or 'usages' "
                     "list, or a list of [path, line]")


def parse(doc: Any) -> dict[str, Any]:
    """Entries (index, path, line, status) plus the structural issues of ``doc``."""
    kind = detect(doc)
    issues: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    if kind == "labels":
        raw = doc["labels"]
        n_primary = len(raw)
        ids: dict[str, int] = {}
        for i, lab in enumerate(raw):
            p = _pair(lab) if isinstance(lab, dict) else "a label must be an object with path, line and status"
            if isinstance(p, str):
                issues.append(_issue("error", "schema", p, index=i))
                continue
            status = lab.get("status")
            if status not in LABEL_STATUSES:
                issues.append(_issue("error", "schema", f"unknown label status {status!r}", index=i, path=p[0], line=p[1]))
                continue
            lid = "" if lab.get("id") is None else str(lab["id"])
            if lid and lid in ids:
                issues.append(_issue("error", "duplicate", f"label id {lid} already used by entry {ids[lid]}",
                                     index=i, path=p[0], line=p[1]))
            ids.setdefault(lid, i)
            entries.append({"index": i, "path": p[0], "line": p[1], "status": status, "id": lid})
    else:
        raw = doc if kind == "list" else (doc["truth"] if isinstance(doc.get("truth"), list) else doc["usages"])
        n_primary = len(raw)
        if kind == "truth" and not isinstance(doc.get("truth"), list) and isinstance(doc.get("import_statements"), list):
            # GroundTruth.to_dict(): truth = usages + the first line of each import (as _label_tool_truth reads it)
            raw = list(raw) + [r[:2] if isinstance(r, list) else r for r in doc["import_statements"]]
        for i, item in enumerate(raw):
            p = _pair(item)
            if isinstance(p, str):
                issues.append(_issue("error", "schema", p, index=i))
                continue
            entries.append({"index": i, "path": p[0], "line": p[1], "status": "true"})
        if kind == "truth":
            issues += _doc_issues(doc, {(e["path"], e["line"]) for e in entries})
    seen: dict[tuple[str, int], int] = {}
    for e in entries:
        key = (e["path"], e["line"])
        if key in seen:
            issues.append(_issue("error", "duplicate", f"{key[0]}:{key[1]} already listed at entry {seen[key]}",
                                 index=e["index"], path=key[0], line=key[1]))
        else:
            seen[key] = e["index"]
    keys = [(e["path"], e["line"]) for e in entries if e["index"] < n_primary]  # appended import lines aside
    bad = next((i for i in range(1, len(keys)) if keys[i] < keys[i - 1]), None)
    if bad is not None:
        e = entries[bad]
        issues.append(_issue("warning", "unsorted", f"entries are not sorted by (path, line); first out of order "
                             f"at entry {e['index']}", index=e["index"], path=e["path"], line=e["line"]))
    return {"kind": kind, "n_entries": len(raw), "entries": entries, "issues": issues}


def _doc_issues(doc: dict[str, Any], truth: set[tuple[str, int]]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if isinstance(doc.get("truth"), list) and isinstance(doc.get("usages"), list):
        a = {p for p in map(_pair, doc["truth"]) if not isinstance(p, str)}
        b = {p for p in map(_pair, doc["usages"]) if not isinstance(p, str)}
        if a != b:
            issues.append(_issue("error", "inconsistent", f"'truth' and 'usages' differ: {len(a - b)} only in truth, "
                                 f"{len(b - a)} only in usages"))
    for key in ("statement_spans", "import_statements"):
        rows = doc.get(key)
        if rows is None:
            continue
        if not isinstance(rows, list):
            issues.append(_issue("error", "schema", f"'{key}' must be a list"))
            continue
        for i, row in enumerate(rows):
            if not (isinstance(row, list) and len(row) == 4 and all(isinstance(x, int) and not isinstance(x, bool)
                                                                    for x in row[1:])):
                issues.append(_issue("error", "bad_span", f"{key}[{i}] must be [path, line, start, end]"))
                continue
            p = _pair(row[:2])
            if isinstance(p, str):
                issues.append(_issue("error", "bad_span", f"{key}[{i}]: {p}"))
                continue
            if not row[2] <= p[1] <= row[3]:
                issues.append(_issue("error", "bad_span", f"{key}[{i}]: line {p[1]} outside its span "
                                     f"{row[2]}-{row[3]}", path=p[0], line=p[1]))
            elif key == "statement_spans" and p not in truth:
                issues.append(_issue("error", "bad_span", f"{key}[{i}] is for a line that is not in the truth",
                                     path=p[0], line=p[1]))
    return issues


def _modules(spec: Any) -> list[str]:
    return sorted({s.strip().split(".")[0] for s in spec.source_api if s and s.strip()})


class _Repo:
    """File lines and the AST ground truth of ``repo``, both computed lazily."""

    def __init__(self, repo: Path, spec: Any | None):
        self.repo, self.spec = repo, spec
        self._lines: dict[str, list[str] | None] = {}
        self._gt: Any = None

    def lines(self, path: str) -> list[str] | None:
        from ariadne.features.complexity import split_lines

        if path not in self._lines:
            f = self.repo / path
            try:
                self._lines[path] = (split_lines(f.read_text(encoding="utf-8", errors="replace"))
                                     if f.is_file() else None)
            except OSError:
                self._lines[path] = None
        return self._lines[path]

    def gt(self) -> Any:
        if self._gt is None:
            from ariadne.eval.groundtruth import ast_ground_truth_detail

            gt = ast_ground_truth_detail(self.repo, self.spec)
            ok: dict[str, set[int]] = {}
            for p, ln in [*gt.usages, *gt.imports]:
                ok.setdefault(p, set()).add(ln)
            for (p, _), (s, e) in gt.spans.items():
                ok.setdefault(p, set()).update(range(s, e + 1))
            usage_lines = {}
            for p, ln in gt.usages:
                usage_lines.setdefault(p, set()).add(ln)
            self._gt = {"ok": ok, "usages": usage_lines, "unparsable": {e["path"] for e in gt.parse_errors},
                        "truth": sorted(set(gt.usages) | set(gt.import_spans))}
        return self._gt

    def uses_symbol(self, path: str, line: int, text: str) -> tuple[bool, str]:
        """(still a source_api use, method)."""
        if path.endswith(".py"):
            gt = self.gt()
            if path not in gt["unparsable"]:
                return line in gt["ok"].get(path, set()), "ast"
        mods = _modules(self.spec)
        hit = any(re.search(rf"(?<![\w.]){re.escape(m)}(?![\w])", text) for m in mods)
        return hit, "text"


def check(doc: Any, repo: Path | None, spec: Any | None, *, max_unlisted: int = 20) -> dict[str, Any]:
    """Every issue of ``doc`` (see the module docstring)."""
    from ariadne.guard.policy import redact

    parsed = parse(doc)
    issues = list(parsed["issues"])
    notes: list[str] = []
    counts = {"checked_lines": 0, "symbol_ok": 0}
    coverage: dict[str, Any] | None = None
    if repo is None:
        notes.append("no repo: file, line and symbol checks skipped (pass --repo)")
    if spec is None:
        notes.append("no spec: symbol checks skipped (pass --spec)")
    if repo is not None:
        r = _Repo(repo, spec)
        for e in parsed["entries"]:
            lines = r.lines(e["path"])
            if lines is None:
                issues.append(_issue("error", "missing_file", f"{e['path']} does not exist in the repo",
                                     index=e["index"], path=e["path"], line=e["line"]))
                continue
            if e["line"] > len(lines):
                issues.append(_issue("error", "line_out_of_range", f"{e['path']} has {len(lines)} lines",
                                     index=e["index"], path=e["path"], line=e["line"]))
                continue
            counts["checked_lines"] += 1
            if spec is None:
                continue
            text = lines[e["line"] - 1]
            ok, method = r.uses_symbol(e["path"], e["line"], text)
            snippet = redact(text.strip())[:SNIPPET_CHARS]
            if e["status"] == "false":
                if ok and method == "ast" and e["line"] in r.gt()["usages"].get(e["path"], set()):
                    issues.append(_issue("warning", "false_label_is_usage", "labelled false but the AST resolves a "
                                         "source_api usage here", index=e["index"], path=e["path"], line=e["line"],
                                         snippet=snippet))
                continue
            if ok:
                counts["symbol_ok"] += 1
            else:
                issues.append(_issue("error", "no_symbol", f"line no longer uses a source_api symbol ({method} check)",
                                     index=e["index"], path=e["path"], line=e["line"], snippet=snippet))
        if spec is not None and parsed["kind"] != "labels":
            listed = {(e["path"], e["line"]) for e in parsed["entries"]}
            unlisted = [t for t in r.gt()["truth"] if t not in listed]
            coverage = {"ast_truth": len(r.gt()["truth"]), "n_unlisted": len(unlisted),
                        "unlisted": [{"path": p, "line": ln} for p, ln in unlisted[:max_unlisted]]}
    n_err = sum(i["severity"] == "error" for i in issues)
    by_code: dict[str, int] = {}
    for i in issues:
        by_code[i["code"]] = by_code.get(i["code"], 0) + 1
    return {"kind": parsed["kind"], "n_entries": parsed["n_entries"], "n_valid": len(parsed["entries"]),
            **counts, "n_errors": n_err, "n_warnings": len(issues) - n_err,
            "counts": dict(sorted(by_code.items())), "coverage": coverage, "notes": notes,
            "issues": sorted(issues, key=lambda i: (i.get("index", -1), i["code"]))}


def normalize(doc: Any) -> tuple[Any, dict[str, int]]:
    """A sorted, de-duplicated copy of ``doc`` with invalid rows dropped; plus what changed."""
    kind = detect(doc)
    stats = {"dropped_invalid": 0, "dropped_duplicates": 0}

    def pairs(rows: list[Any]) -> list[list[Any]]:
        good = []
        for r in rows:
            p = _pair(r)
            if isinstance(p, str):
                stats["dropped_invalid"] += 1
            else:
                good.append(p)
        uniq = sorted(set(good))
        stats["dropped_duplicates"] += len(good) - len(uniq)
        return [list(p) for p in uniq]

    if kind == "list":
        return pairs(doc), stats
    out = json.loads(json.dumps(doc))
    if kind == "labels":
        seen: set[tuple[str, int]] = set()
        kept = []
        for lab in sorted(out["labels"], key=lambda x: (_sort_key(x), str(x.get("id", "")) if isinstance(x, dict) else "")):
            p = _pair(lab) if isinstance(lab, dict) else "not an object"
            if isinstance(p, str) or lab.get("status") not in LABEL_STATUSES:
                stats["dropped_invalid"] += 1
                continue
            if p in seen:
                stats["dropped_duplicates"] += 1
                continue
            seen.add(p)
            lab["path"], lab["line"] = p
            kept.append(lab)
        out["labels"] = kept
        return out, stats
    for key in ("truth", "usages", "imports"):
        if isinstance(out.get(key), list):
            out[key] = pairs(out[key])
    for key in ("statement_spans", "import_statements"):
        if isinstance(out.get(key), list):
            rows = {(p[0], p[1], r[2], r[3]) for r in out[key]
                    if isinstance(r, list) and len(r) == 4 and not isinstance(p := _pair(r[:2]), str)
                    and all(isinstance(x, int) for x in r[2:])}
            out[key] = [list(r) for r in sorted(rows)]
    return out, stats


def _sort_key(item: Any) -> tuple[str, int]:
    p = _pair(item)
    return ("￿", 0) if isinstance(p, str) else p


def resolve_spec(spec_path: Path | None, doc: Any) -> Any | None:
    from ariadne.core.types import MigrationSpec
    from ariadne.pipeline import load_spec

    if spec_path is not None:
        return load_spec(spec_path)
    ref = doc.get("spec") if isinstance(doc, dict) else None
    if isinstance(ref, dict):
        return MigrationSpec.from_dict(ref)
    if isinstance(ref, str) and re.fullmatch(r"[\w.-]+", ref):
        for base in (Path.cwd() / "specs", Path(__file__).resolve().parents[2] / "specs"):
            if (base / f"{ref}.json").is_file():
                return load_spec(base / f"{ref}.json")
    return None


def resolve_repo(repo: Path | None, doc: Any, truth_path: Path) -> Path | None:
    if repo is not None:
        repo = repo.expanduser().resolve()
        if not repo.is_dir():
            raise ValueError(f"--repo {repo} is not a directory")
        return repo
    raw = doc.get("repo") if isinstance(doc, dict) else None
    if isinstance(raw, str) and Path(raw).expanduser().is_dir():
        return Path(raw).expanduser().resolve()
    parent = truth_path.expanduser().resolve().parent  # e.g. an `ariadne fixture` directory
    try:
        entries = parse(doc)["entries"]
    except ValueError:
        return None
    return parent if entries and any((parent / e["path"]).is_file() for e in entries[:20]) else None


def render(rep: dict[str, Any], md: bool = False) -> str:
    title = f"# Ground-truth check: {Path(rep['truth']).name}" if md else f"gt-check: {rep['truth']}"
    verdict = "OK" if rep["n_errors"] == 0 else "FAILED"
    out = [title, "", f"{verdict}: {rep['kind']} file, {rep['n_entries']} entries ({rep['n_valid']} valid), "
           f"{rep['checked_lines']} lines checked in the repo, {rep['symbol_ok']} still use a source_api symbol; "
           f"{rep['n_errors']} error(s), {rep['n_warnings']} warning(s)"]
    out += [f"{'- ' if md else ''}repo: {rep['repo'] or '-'}, spec: {rep['spec'] or '-'}"]
    if rep["counts"]:
        out += ["", "counts: " + ", ".join(f"{k} {v}" for k, v in rep["counts"].items())]
    out += [f"note: {n}" for n in rep["notes"]]
    if rep["issues"]:
        out += ["", "## Issues" if md else "issues:"]
        for i in rep["issues"]:
            loc = f"{i['path']}:{i['line']}" if "path" in i and "line" in i else (f"entry {i['index']}" if "index" in i else "file")
            snip = f"  `{i['snippet']}`" if md and i.get("snippet") else (f"  | {i['snippet']}" if i.get("snippet") else "")
            out.append(f"{'- ' if md else '  '}[{i['severity']}] {i['code']} {loc}: {i['message']}{snip}")
    cov = rep.get("coverage")
    if cov:
        out += ["", f"coverage: AST finds {cov['ast_truth']} truth lines; {cov['n_unlisted']} not in this file"]
        out += [f"{'- ' if md else '  '}{u['path']}:{u['line']}" for u in cov["unlisted"]]
    if rep.get("written"):
        out += ["", f"normalized copy written to {rep['written']['path']} ({rep['written']['dropped_duplicates']} "
                    f"duplicate(s), {rep['written']['dropped_invalid']} invalid row(s) dropped)"]
    return "\n".join(out) + "\n"


def cmd_gt_check(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._label_tool_truth import read_json
    from ariadne.guard.policy import redact

    fc = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    truth_path = args.truth.expanduser().resolve()
    doc = read_json(truth_path, "ground-truth file")
    detect(doc)
    out_path = None
    if args.fix_sort:
        from ariadne.features._plan_ops_io import check_out_file

        if args.out is None:
            raise ValueError("--fix-sort needs --out (the input file is never modified)")
        out_path = check_out_file(args.out, [truth_path], force=args.force)
        if not out_path.parent.is_dir():
            raise OSError(f"output directory does not exist: {out_path.parent}")
    elif args.out is not None:
        raise ValueError("--out is only used with --fix-sort")
    repo = resolve_repo(args.repo, doc, truth_path)
    spec = resolve_spec(args.spec, doc)
    rep = check(doc, repo, spec, max_unlisted=int(fc["max_unlisted"]))
    max_issues = int(fc["max_issues"])
    rep["truncated"] = len(rep["issues"]) > max_issues
    rep["issues"] = rep["issues"][:max_issues]
    rep = {"truth": str(truth_path), "repo": str(repo) if repo else None, "spec": spec.id if spec else None, **rep}
    if out_path is not None:
        fixed, stats = normalize(doc)
        out_path.write_text(json.dumps(fixed, indent=2) + "\n", encoding="utf-8")
        rep["written"] = {"path": str(out_path), **stats}
    text = (redact(render(rep, md=args.format == "md")) if args.format in ("text", "md")
            else json.dumps(rep, indent=2) + "\n")
    print(text, end="")
    failed = rep["n_errors"] > 0 or (args.strict and rep["n_warnings"] > 0)
    return 1 if failed else 0


def register(sub: Any) -> None:
    p = sub.add_parser("gt-check", help="validate a ground-truth/labels file against a repo (files, lines, symbols)",
                       description="Schema, duplicates, order, file/line existence and source_api symbol checks.")
    p.add_argument("--truth", type=Path, required=True, help="ground-truth JSON or labels file to check")
    p.add_argument("--repo", type=Path, default=None, help="repo the lines refer to (default: the file's 'repo')")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: specs/<file's spec id>.json)")
    p.add_argument("--strict", action="store_true", help="warnings (e.g. unsorted) also make the exit code 1")
    p.add_argument("--fix-sort", action="store_true", help="write a sorted, de-duplicated copy to --out")
    p.add_argument("--out", type=Path, default=None, help="where --fix-sort writes the normalized copy")
    p.add_argument("--force", action="store_true", help="let --fix-sort overwrite an existing --out file")
    p.add_argument("--format", choices=("json", "text", "md"), default="json", help="output format (default json)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_gt_check)
