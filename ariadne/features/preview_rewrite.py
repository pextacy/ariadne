"""Preview a spec's offline rewrite rules on files or stdin, in memory, with no index or SIE.

Usage::

    python -m ariadne preview --spec specs/requests-to-httpx.json src/client.py src/api.py
    cat snippet.py | python -m ariadne preview --spec S --stdin --name snippet.py
    python -m ariadne preview --spec S a.py --format json        # per-rule hits + edits + skips
    python -m ariadne preview --spec S a.py --check              # exit 1 if the rules would change it

The rules run through the *same engine* the offline planner uses
(``ariadne.plan.planner.Planner`` in ``offline-rules`` mode): ``scope="line"`` rules on the
matching lines, ``scope="import"`` rules (or the module rename derived from ``source_api`` /
``target_api``) on the imports, missing target imports added, ``scope="file"`` whole-file rules,
and ``scope="keep"`` rules that pin a file to the source API. Instead of retrieved sites, every
line a line rule matches and every import of a source module becomes a synthetic site, so the
preview shows what the rules alone would do to the file. Nothing is written to disk.

Output: a unified diff (default) or ``--format json`` with, per file, the per-rule hit counts in
the input, the edits (line range + rule notes), lines the rules could not rewrite and whether the
result still parses. Repo text in the output passes through ``guard.policy.redact``.
Exit codes: 0 ok (``--check``: nothing would change), 1 ``--check`` and some file would change,
2 bad input. Config (``features.preview``): ``context_lines`` (diff context, default 3).
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.plan.planner import _parses

FEATURE = {
    "name": "preview",
    "summary": "apply a spec's offline rewrite rules (planner engine) to files or stdin in memory; "
               "unified diff or JSON with per-rule hits, no index/SIE, never writes",
    "commands": ["preview"],
}

DEFAULTS: dict[str, Any] = {"context_lines": 3}

_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([\w.]+)")


@dataclass
class FilePreview:
    """The outcome of previewing the rules on one file."""
    path: str
    original: str
    result: str
    rule_hits: list[dict[str, Any]] = field(default_factory=list)
    edits: list[dict[str, Any]] = field(default_factory=list)
    unchanged_sites: list[dict[str, Any]] = field(default_factory=list)
    kept: str = ""
    parses: bool | None = None

    @property
    def changed(self) -> bool:
        return self.result != self.original


def _memory_planner(cfg: dict[str, Any], texts: dict[str, str]) -> Any:
    """An offline-rules Planner whose files come from ``texts`` instead of a repo on disk."""
    from ariadne.plan.planner import MODE_OFFLINE, Planner, _FileState

    class _MemoryPlanner(Planner):
        def _load_state(self, repo: Path, rel: str) -> _FileState:
            if rel not in texts:
                raise ValueError(f"{rel!r} is not part of the preview")
            return _FileState(path=rel, lines=texts[rel].split("\n"))

        def _paired_tests(self, repo: Path, modules: set[str]) -> list[str]:
            return []  # no repo to search: a preview covers exactly the given inputs

    return _MemoryPlanner(cfg, mode=MODE_OFFLINE)


def _source_modules(spec: Any) -> set[str]:
    from ariadne.plan.planner import _top_module

    return {m for m in (_top_module(a) for a in spec.source_api) if m.isidentifier()}


def synthetic_sites(rel: str, text: str, spec: Any) -> list[Any]:
    """One Site per line a line/import rule matches and per import of a source module."""
    from ariadne.core.types import Site
    from ariadne.plan.planner import _compile_rules, _import_spans

    line_rules, import_rules = _compile_rules(spec)
    lines = text.split("\n")
    modules = _source_modules(spec)
    hits: set[int] = set()
    if rel.endswith(".py"):
        for start, _end in _import_spans(lines):
            m = _IMPORT_RE.match(lines[start])
            if (m and m.group(1).split(".")[0] in modules) or any(rx.search(lines[start]) for rx, _, _ in import_rules):
                hits.add(start)
    for i, line in enumerate(lines):
        if any(rx.search(line) for rx, _, _ in line_rules):
            hits.add(i)
    return [Site(id=f"{rel}#{i + 1}", chunk_id=rel, path=rel, line=i + 1, snippet=lines[i],
                 facts={"usage_kind": "preview"}) for i in sorted(hits)]


def rule_hits(rel: str, text: str, spec: Any) -> list[dict[str, Any]]:
    """Per spec rule: how many lines (or, for file/keep rules, matches in the file) it hits in ``text``."""
    from ariadne.plan.planner import _compile_rules, _file_rules, _keep_rules

    _compile_rules(spec)  # validates every line/import rule
    files = iter(_file_rules(spec))
    keeps = iter(_keep_rules(spec))
    lines = text.split("\n")
    out: list[dict[str, Any]] = []
    for i, rule in enumerate(spec.rules):
        scope = rule.get("scope", "line")
        note = str(rule.get("note", ""))
        if scope == "keep":
            rx, _ = next(keeps)
            n = len(rx.findall(text))
        elif scope == "file":
            path_rx, rx, _, _ = next(files)
            n = len(rx.findall(text)) if path_rx.search(rel) else 0
        else:
            rx = re.compile(rule["match"], re.MULTILINE)
            n = sum(1 for ln in lines if rx.search(ln))
        out.append({"rule": i, "scope": scope, "note": note, "hits": n})
    return out


def preview_texts(texts: dict[str, str], spec: Any, cfg: dict[str, Any]) -> list[FilePreview]:
    """Run the offline rewrite engine over in-memory ``texts`` (path -> content)."""
    from ariadne.core.types import Batch
    from ariadne.plan.planner import _apply_edits_in_memory, _keep_rules

    keeps = _keep_rules(spec)
    planner = _memory_planner(cfg, texts)
    out: list[FilePreview] = []
    for rel, text in texts.items():
        fp = FilePreview(path=rel, original=text, result=text, rule_hits=rule_hits(rel, text, spec))
        fp.kept = next((note for rx, note in keeps if rx.search(text)), "")
        sites = [] if fp.kept else synthetic_sites(rel, text, spec)
        if sites:
            batch = Batch(id="preview", risk="low", site_ids=[s.id for s in sites])
            edits, reasons = planner._offline_edits(batch, sites, Path("."), spec)
            edits = [e for e in edits if e.path == rel]
            fp.result = "\n".join(_apply_edits_in_memory(text.split("\n"), edits))
            fp.edits = [{"start_line": e.start_line, "end_line": e.end_line, "rationale": e.rationale}
                        for e in sorted(edits, key=lambda e: e.start_line)]
            fp.unchanged_sites = [{"line": s.line, "reason": reasons[s.id]} for s in sites if s.id in reasons]
        if rel.endswith(".py") and fp.changed:
            fp.parses = _parses(fp.result)
        out.append(fp)
    return out


def unified_diff(previews: list[FilePreview], context: int) -> str:
    from ariadne.guard.policy import redact

    chunks: list[str] = []
    for fp in previews:
        if not fp.changed:
            continue
        diff = difflib.unified_diff(fp.original.splitlines(keepends=True), fp.result.splitlines(keepends=True),
                                    fromfile=f"a/{fp.path}", tofile=f"b/{fp.path}", n=context)
        chunks.append("".join(ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n" for ln in diff))
    return redact("".join(chunks))


def report(previews: list[FilePreview], spec: Any, context: int) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    files = [{
        "path": fp.path, "changed": fp.changed, "kept": fp.kept or None, "parses": fp.parses,
        "rule_hits": fp.rule_hits, "edits": fp.edits,
        "unchanged_sites": [{**u, "reason": redact(u["reason"])} for u in fp.unchanged_sites],
    } for fp in previews]
    totals: dict[int, int] = {}
    for fp in previews:
        for h in fp.rule_hits:
            totals[h["rule"]] = totals.get(h["rule"], 0) + h["hits"]
    return {
        "spec": spec.id,
        "n_files": len(previews),
        "n_changed": sum(fp.changed for fp in previews),
        "n_edits": sum(len(fp.edits) for fp in previews),
        "broken": [fp.path for fp in previews if fp.parses is False],
        "rule_totals": [{"rule": i, "scope": r.get("scope", "line"), "note": str(r.get("note", "")),
                         "hits": totals.get(i, 0)} for i, r in enumerate(spec.rules)],
        "files": files,
        "diff": unified_diff(previews, context),
    }


def read_inputs(paths: list[Path], use_stdin: bool, name: str) -> dict[str, str]:
    """path label -> text for every input; raises ValueError for unreadable input."""
    if use_stdin == bool(paths):
        raise ValueError("give one or more FILE arguments or --stdin (not both)")
    if use_stdin:
        return {name: sys.stdin.read()}
    texts: dict[str, str] = {}
    for p in paths:
        if not p.is_file():
            raise ValueError(f"not a file: {p}")
        try:
            texts[p.as_posix()] = p.read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"{p} is not UTF-8 text: {e}") from e
    return texts


def cmd_preview(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.pipeline import load_spec

    spec = load_spec(args.spec)
    cfg = _config(args)
    fcfg = feature_config(cfg, "preview", DEFAULTS)
    context = int(args.context if args.context is not None else fcfg["context_lines"])
    if context < 0:
        raise ValueError("--context must be >= 0")
    previews = preview_texts(read_inputs(args.files, args.stdin, args.name), spec, cfg)
    if args.format == "json":
        _emit(report(previews, spec, context))
    else:
        sys.stdout.write(unified_diff(previews, context))
    return 1 if args.check and any(fp.changed for fp in previews) else 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("preview", help="apply a spec's offline rewrite rules to files or --stdin in memory and "
                                       "print a unified diff (or --format json); never writes")
    _common(p, repo=False, spec=True)
    p.add_argument("files", nargs="*", type=Path, metavar="FILE", help="files to preview the rules on")
    p.add_argument("--stdin", action="store_true", help="read one file's text from stdin")
    p.add_argument("--name", default="stdin.py",
                   help="path label for --stdin (its suffix decides python handling; default stdin.py)")
    p.add_argument("--format", choices=("diff", "json"), default="diff", help="output format (default diff)")
    p.add_argument("--context", type=int, default=None, help="diff context lines (default 3)")
    p.add_argument("--check", action="store_true", help="exit 1 when the rules would change any input")
    p.set_defaults(func=cmd_preview)

