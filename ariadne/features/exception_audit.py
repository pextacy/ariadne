"""Exception-handling audit for a migration: where the spec's source exceptions are caught, raised or tested.

Usage::

    python -m ariadne exceptions --repo path/to/repo --spec specs/requests-to-httpx.json
    python -m ariadne exceptions --run runs/<run>                 # repo + spec from the run, sites from it too
    python -m ariadne exceptions --repo R --spec S --out exceptions.json

Every Python file is parsed and each use of a ``source_api`` exception is listed with the target exception
the spec maps it to (the ``source_api``/``target_api`` pairs, else the spec's line rules):

* ``except`` clauses (single types and tuples), ``raise X`` / ``raise X(...)``,
* ``isinstance`` / ``issubclass`` checks and ``pytest.raises(...)`` (exception-like names only).

Issues (each with a severity):

* ``unmapped`` (high) -- a source exception with no target in the spec;
* ``duplicate-after-migration`` (medium) -- an except/isinstance tuple whose members collapse onto the same
  target (``(requests.Timeout, requests.exceptions.Timeout)``), or a member mapping to a target the tuple
  already lists;
* ``shadowed-after-migration`` (medium) -- a later handler of the same ``try`` that will catch a target an
  earlier handler already catches, so it becomes dead code;
* ``bare-except`` -- ``except:`` (high around a source_api call or run site, else low);
* ``broad-swallow`` (medium) -- ``except Exception``/``BaseException`` around a source_api call or run site
  whose body never re-raises (``pass``, ``continue``, a log line...), hiding the new library's errors.

Exit codes: 0 no issues at or above ``--fail-on`` (default medium), 1 issues found, 2 bad input. Read-only;
``--out`` is the only write. Config (``features.exceptions``): ``exclude_dirs``, ``fail_on``, ``max_items``.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "exceptions",
    "summary": "map except/raise/isinstance uses of source_api exceptions to their targets; flag unmapped types, "
               "tuples/handlers that collapse after migration, bare except and swallowing except Exception",
    "commands": ["exceptions"],
}

DEFAULTS: dict[str, Any] = {"exclude_dirs": [], "fail_on": "medium", "max_items": 500}

SEVERITIES = ("low", "medium", "high")
_EXC_NAME = re.compile(r"(Error|Exception|Timeout|Redirects|Warning|Exit|Interrupt)$")
_BROAD = {"Exception", "BaseException", "builtins.Exception", "builtins.BaseException"}


class _FileAudit:
    """Collects exception uses and issues for one parsed file."""

    def __init__(self, pf: Any, entries: list[str], targets: dict[str, str | None], sites: set[int]):
        from ariadne.features._typing_audit_common import bindings

        self.pf, self.entries, self.targets, self.sites = pf, entries, targets, sites
        self.lines = pf.text.splitlines()
        self.bind = bindings(pf.tree, entries)
        self.uses: list[dict[str, Any]] = []
        self.issues: list[dict[str, Any]] = []

    def _resolve(self, node: ast.expr) -> str | None:
        from ariadne.features._typing_audit_common import matched_entry, resolve_chain

        if isinstance(node, ast.Call):
            node = node.func
        return matched_entry(resolve_chain(node, self.bind), self.entries)

    def _text(self, line: int) -> str:
        from ariadne.features._typing_audit_common import redact_text, source_line

        return redact_text(source_line(self.lines, line))

    def _issue(self, kind: str, severity: str, line: int, message: str, **extra: Any) -> None:
        self.issues.append({"path": self.pf.rel, "line": line, "kind": kind, "severity": severity,
                            "message": message, "text": self._text(line), **extra})

    def _members(self, node: ast.expr | None) -> list[ast.expr]:
        if node is None:
            return []
        return list(node.elts) if isinstance(node, ast.Tuple) else [node]

    def _record(self, kind: str, members: list[ast.expr]) -> list[tuple[str | None, str | None]]:
        """Record source exceptions among ``members``; returns (source entry, target) per member."""
        resolved: list[tuple[str | None, str | None]] = []
        for m in members:
            src = self._resolve(m)
            tgt = self.targets.get(src) if src else None
            resolved.append((src, tgt if src else ast.unparse(m)))
            if src is None:
                continue
            self.uses.append({"path": self.pf.rel, "line": m.lineno, "kind": kind, "source": src, "target": tgt,
                              "text": self._text(m.lineno)})
            if tgt is None:
                self._issue("unmapped", "high", m.lineno, f"{src} has no target exception in the spec", source=src)
        return resolved

    def _check_tuple(self, line: int, resolved: list[tuple[str | None, str | None]]) -> None:
        if len(resolved) < 2 or not any(src for src, _ in resolved):
            return
        groups: dict[str, list[str]] = {}
        for src, tgt in resolved:
            if tgt:
                groups.setdefault(tgt, []).append(src or tgt)
        for tgt, names in groups.items():
            if len(names) > 1:
                self._issue("duplicate-after-migration", "medium", line,
                            f"{', '.join(names)} all become {tgt}: drop the duplicates", target=tgt, members=names)

    def _near_site(self, node: ast.Try) -> bool:
        """Does the try body call the source API or hold a run site?"""
        start, end = node.lineno, max((s.end_lineno or s.lineno) for s in node.body)
        if any(start <= ln <= end for ln in self.sites):
            return True
        return any(self._resolve(n) for s in node.body for n in ast.walk(s) if isinstance(n, (ast.Attribute, ast.Name)))

    def run(self) -> None:
        for node in ast.walk(self.pf.tree):
            if isinstance(node, (ast.Try, ast.TryStar)):
                self._try(node)
            elif isinstance(node, ast.Raise) and node.exc is not None:
                self._record("raise", [node.exc])
            elif isinstance(node, ast.Call):
                self._call(node)

    def _try(self, node: ast.Try) -> None:
        near = self._near_site(node)
        caught: dict[str, int] = {}
        for h in node.handlers:
            resolved = self._record("except", self._members(h.type))
            self._check_tuple(h.lineno, resolved)
            for src, tgt in resolved:
                if src and tgt and tgt in caught:
                    self._issue("shadowed-after-migration", "medium", h.lineno,
                                f"{src} becomes {tgt}, already caught by the handler on line {caught[tgt]}",
                                source=src, target=tgt)
            for _, tgt in resolved:
                if tgt:
                    caught.setdefault(tgt, h.lineno)
            self._broad(h, near)

    def _broad(self, h: ast.ExceptHandler, near: bool) -> None:
        if h.type is None:
            self._issue("bare-except", "high" if near else "low", h.lineno,
                        "bare except: also catches KeyboardInterrupt/SystemExit"
                        + (" around a source_api call" if near else ""), around_site=near)
            return
        names = {ast.unparse(m) for m in self._members(h.type)}
        reraises = any(isinstance(n, ast.Raise) for s in h.body for n in ast.walk(s))
        if near and names & _BROAD and not reraises:
            self._issue("broad-swallow", "medium", h.lineno,
                        f"except {', '.join(sorted(names & _BROAD))} swallows errors around a source_api call; "
                        "catch the target exceptions or re-raise", around_site=True)

    def _call(self, node: ast.Call) -> None:
        from ariadne.features._residue_scan_ast import _raw_chain

        raw = _raw_chain(node.func) or ""
        if raw in ("isinstance", "issubclass") and len(node.args) == 2:
            kind, members = raw, self._members(node.args[1])
        elif raw == "raises" or raw.endswith(".raises"):
            kind, members = "pytest.raises", self._members(node.args[0] if node.args else None)
        else:
            return
        exc_like = [m for m in members if _EXC_NAME.search(ast.unparse(m))]
        if exc_like:
            self._check_tuple(node.lineno, self._record(kind, exc_like))


def audit(ctx: Any, opts: dict[str, Any]) -> dict[str, Any]:
    """Scan ``ctx.repo`` for source exceptions and the issues around them."""
    from ariadne.features._typing_audit_common import parse_repo, site_lines, target_map

    files, errors = parse_repo(ctx.repo, list(opts["exclude_dirs"]))
    targets = target_map(ctx.spec)
    by_path = site_lines(ctx.sites)
    uses: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for pf in files:
        fa = _FileAudit(pf, ctx.entries, targets, by_path.get(pf.rel, set()))
        fa.run()
        uses.extend(fa.uses)
        issues.extend(fa.issues)
    uses.sort(key=lambda u: (u["path"], u["line"]))
    issues.sort(key=lambda i: (-SEVERITIES.index(i["severity"]), i["path"], i["line"]))
    threshold = SEVERITIES.index(opts["fail_on"])
    failing = sum(SEVERITIES.index(i["severity"]) >= threshold for i in issues)
    mapping: dict[str, dict[str, Any]] = {}
    for u in uses:
        row = mapping.setdefault(u["source"], {"target": u["target"], "count": 0, "kinds": Counter()})
        row["count"] += 1
        row["kinds"][u["kind"]] += 1
    limit = int(opts["max_items"])
    return {
        "repo": str(ctx.repo),
        "spec": ctx.spec.id,
        "run": str(ctx.run_dir) if ctx.run_dir else None,
        "files_scanned": len(files),
        "parse_errors": errors,
        "counts": {
            "uses": len(uses),
            "issues": len(issues),
            "failing": failing,
            "by_kind": dict(sorted(Counter(u["kind"] for u in uses).items())),
            "issues_by_kind": dict(sorted(Counter(i["kind"] for i in issues).items())),
            "issues_by_severity": {s: sum(i["severity"] == s for i in issues) for s in SEVERITIES},
        },
        "mapping": {s: {**r, "kinds": dict(r["kinds"])} for s, r in sorted(mapping.items())},
        "fail_on": opts["fail_on"],
        "ok": failing == 0,
        "issues": issues[:limit],
        "uses": uses[:limit],
        "truncated": len(issues) > limit or len(uses) > limit,
    }


def cmd_exceptions(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._typing_audit_common import load_context

    opts = feature_config(_config(args), "exceptions", DEFAULTS)
    if args.fail_on:
        opts["fail_on"] = args.fail_on
    if opts["fail_on"] not in SEVERITIES:
        raise ValueError(f"fail_on must be one of {', '.join(SEVERITIES)}, got {opts['fail_on']!r}")
    if args.exclude_dir:
        opts["exclude_dirs"] = [*opts["exclude_dirs"], *args.exclude_dir]
    if args.max_items is not None:
        if args.max_items < 1:
            raise ValueError("--max-items must be >= 1")
        opts["max_items"] = args.max_items
    ctx = load_context(args.repo, args.spec, args.run, need_spec=True)
    report = audit(ctx, opts)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    _emit(report)
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("exceptions", help="map except/raise/isinstance uses of source_api exceptions to their "
                                          "targets; flag unmapped, duplicate, shadowed, bare and swallowing handlers")
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="repo to scan (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the spec in --run/plan.json)")
    p.add_argument("--run", type=Path, default=None, help="run dir whose site lines count as source_api calls")
    p.add_argument("--fail-on", choices=SEVERITIES, default=None,
                   help="lowest issue severity that makes the exit code 1 (default medium)")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--max-items", type=int, default=None, help="cap each listed section (default 500)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.set_defaults(func=cmd_exceptions)
