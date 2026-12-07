"""Argument-usage statistics for every ``source_api`` callable, and kwargs that the target renames or drops.

Usage::

    python -m ariadne call-args --repo path/to/repo --spec specs/requests-to-httpx.json
    python -m ariadne call-args --run runs/<run> --symbol requests.get --symbol requests.post
    python -m ariadne call-args --repo R --spec S --kwarg-map kwargs.json --out call-args.json

Every call whose function resolves (through the file's imports and aliases, and through a module used as a
value such as ``(session or requests).post``) to a ``source_api`` entry is measured with the AST. Per symbol the report gives the number of calls and files, the positional-arity
distribution, how often each keyword is passed (with up to ``max_values`` literal values per keyword, e.g.
``allow_redirects: {"False": 3}``), and the ``*args`` / ``**kwargs`` splats whose contents cannot be checked
statically.

``--kwarg-map FILE`` is JSON ``{symbol: {old_kwarg: new_kwarg | null}}`` (``"*"`` as the symbol applies to
every callable). Each call that passes a mapped keyword becomes a finding: ``rename`` (``old -> new``) or
``unsupported`` (``null``: the target has no equivalent); a call with a ``**`` splat on a mapped symbol is
reported as ``unchecked-splat``. Exit codes: 0 ok, 1 the kwarg map flagged calls, 2 bad input. Read-only;
``--out`` is the only write. Config (``features.call-args``): ``exclude_dirs``, ``include_tests``
(default true), ``max_values`` (default 5), ``max_items`` (default 500).
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "call-args",
    "summary": "keyword/positional argument usage per source_api callable (kwarg counts, arity, splats); "
               "--kwarg-map flags kwargs the target renames or does not support, with locations",
    "commands": ["call-args"],
}

DEFAULTS: dict[str, Any] = {"exclude_dirs": [], "include_tests": True, "max_values": 5, "max_items": 500}


@dataclass
class CallUse:
    path: str
    line: int
    symbol: str
    positional: int
    star_args: bool
    kwargs: dict[str, str | None]   # keyword -> literal value repr (None when not a literal)
    double_star: bool
    text: str


@dataclass
class SymbolStats:
    calls: int = 0
    files: set[str] = field(default_factory=set)
    arity: Counter[int] = field(default_factory=Counter)
    kwargs: Counter[str] = field(default_factory=Counter)
    values: dict[str, Counter[str]] = field(default_factory=dict)
    star_args: int = 0
    double_star: int = 0

    def add(self, use: CallUse) -> None:
        self.calls += 1
        self.files.add(use.path)
        self.arity[use.positional] += 1
        self.star_args += use.star_args
        self.double_star += use.double_star
        for k, v in use.kwargs.items():
            self.kwargs[k] += 1
            if v is not None:
                self.values.setdefault(k, Counter())[v] += 1

    def to_dict(self, max_values: int) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "files": len(self.files),
            "positional_arity": {str(n): c for n, c in sorted(self.arity.items())},
            "kwargs": dict(self.kwargs.most_common()),
            "kwarg_share_pct": {k: round(100.0 * c / self.calls, 1) for k, c in self.kwargs.most_common()},
            "literal_values": {k: dict(c.most_common(max_values)) for k, c in sorted(self.values.items())},
            "star_args": self.star_args,
            "double_star_kwargs": self.double_star,
        }


def _literal(node: ast.expr) -> str | None:
    """Short repr of a literal keyword value (constants, -1, None...), else None."""
    try:
        value = ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    if isinstance(value, (str, bytes)) and len(value) > 40:
        return None
    return repr(value)


def _callee(func: ast.expr, bind: dict[str, str]) -> str | None:
    """Dotted callee, also through a module used as a value: ``(session or requests).post``."""
    from ariadne.features._typing_audit_common import resolve_chain

    direct = resolve_chain(func, bind)
    if direct is not None or not isinstance(func, ast.Attribute):
        return direct
    value = func.value
    options = value.values if isinstance(value, ast.BoolOp) else (
        [value.body, value.orelse] if isinstance(value, ast.IfExp) else [])
    for opt in options:
        if isinstance(opt, (ast.Name, ast.Attribute)) and (base := resolve_chain(opt, bind)):
            return f"{base}.{func.attr}"
    return None


def scan_calls(pf: Any, entries: list[str]) -> list[CallUse]:
    """Every call of an exact ``source_api`` entry in one parsed file."""
    from ariadne.features._typing_audit_common import bindings, redact_text, source_line

    bind = bindings(pf.tree, entries)
    if not bind:
        return []
    wanted = set(entries)
    lines = pf.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")  # ast's line numbering
    uses: list[CallUse] = []
    for node in ast.walk(pf.tree):
        if not isinstance(node, ast.Call):
            continue
        symbol = _callee(node.func, bind)
        if symbol not in wanted:
            continue
        kw = {k.arg: _literal(k.value) for k in node.keywords if k.arg is not None}
        uses.append(CallUse(
            path=pf.rel, line=node.lineno, symbol=symbol,
            positional=sum(not isinstance(a, ast.Starred) for a in node.args),
            star_args=any(isinstance(a, ast.Starred) for a in node.args),
            kwargs={k: (None if v is None else redact_text(v, 60)) for k, v in kw.items()},
            double_star=any(k.arg is None for k in node.keywords),
            text=redact_text(source_line(lines, node.lineno))))
    return uses


def load_kwarg_map(path: Path) -> dict[str, dict[str, str | None]]:
    """Validate ``{symbol: {old_kwarg: new_kwarg | null}}``."""
    if not path.is_file():
        raise ValueError(f"kwarg map not found: {path}")
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"kwarg map {path} is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"kwarg map {path} must be a JSON object {{symbol: {{old: new|null}}}}")
    for sym, m in data.items():
        if not isinstance(m, dict) or not all(isinstance(k, str) and (v is None or isinstance(v, str))
                                              for k, v in m.items()):
            raise ValueError(f"kwarg map {path}: {sym!r} must map kwarg names to a new name or null")
    return data


def _map_for(symbol: str, kmap: dict[str, dict[str, str | None]]) -> dict[str, str | None]:
    return {**kmap.get("*", {}), **kmap.get(symbol, {})}


def check_kwargs(uses: list[CallUse], kmap: dict[str, dict[str, str | None]]) -> list[dict[str, Any]]:
    """Findings for calls that pass a mapped keyword (or splat ``**`` into a mapped symbol)."""
    out: list[dict[str, Any]] = []
    for u in uses:
        mapping = _map_for(u.symbol, kmap)
        if not mapping:
            continue
        base = {"path": u.path, "line": u.line, "symbol": u.symbol, "text": u.text}
        for k in u.kwargs:
            if k not in mapping:
                continue
            new = mapping[k]
            out.append({**base, "kwarg": k, "action": "unsupported" if new is None else "rename", "new": new,
                        "message": f"{k}= has no equivalent in the target" if new is None else f"{k}= -> {new}="})
        if u.double_star:
            out.append({**base, "kwarg": "**", "action": "unchecked-splat", "new": None,
                        "message": f"**kwargs may carry {', '.join(sorted(mapping))}: check by hand"})
    return out


def build_report(ctx: Any, opts: dict[str, Any], symbols: list[str] | None,
                 kmap: dict[str, dict[str, str | None]] | None) -> dict[str, Any]:
    from ariadne.features._typing_audit_common import parse_repo

    entries = ctx.entries
    if symbols:
        unknown = sorted(set(symbols) - set(entries))
        if unknown:
            raise ValueError(f"--symbol not in the spec's source_api: {', '.join(unknown)}")
        entries = sorted(set(symbols))
    files, errors = parse_repo(ctx.repo, list(opts["exclude_dirs"]))
    if not opts["include_tests"]:
        files = [f for f in files if not f.is_test]
    uses = [u for pf in files for u in scan_calls(pf, entries)]
    stats: dict[str, SymbolStats] = {}
    for u in uses:
        stats.setdefault(u.symbol, SymbolStats()).add(u)
    findings = check_kwargs(uses, kmap) if kmap else []
    limit = int(opts["max_items"])
    return {
        "repo": str(ctx.repo),
        "spec": ctx.spec.id,
        "files_scanned": len(files),
        "parse_errors": errors,
        "n_calls": len(uses),
        "symbols_called": len(stats),
        "symbols_never_called": [e for e in entries if e not in stats],
        "symbols": {s: stats[s].to_dict(int(opts["max_values"]))
                    for s in sorted(stats, key=lambda s: (-stats[s].calls, s))},
        "kwarg_map": kmap,
        "findings_by_action": dict(sorted(Counter(f["action"] for f in findings).items())),
        "findings": findings[:limit],
        "ok": not findings,
        "calls": [vars(u) for u in uses[:limit]],
        "truncated": len(uses) > limit or len(findings) > limit,
    }


def cmd_call_args(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._typing_audit_common import load_context

    opts = feature_config(_config(args), "call-args", DEFAULTS)
    if args.no_tests:
        opts["include_tests"] = False
    if args.exclude_dir:
        opts["exclude_dirs"] = [*opts["exclude_dirs"], *args.exclude_dir]
    if args.max_items is not None:
        if args.max_items < 1:
            raise ValueError("--max-items must be >= 1")
        opts["max_items"] = args.max_items
    kmap = load_kwarg_map(args.kwarg_map) if args.kwarg_map else None
    ctx = load_context(args.repo, args.spec, args.run, need_spec=True)
    report = build_report(ctx, opts, args.symbol, kmap)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    _emit(report)
    return 0 if report["ok"] else 1


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("call-args", help="keyword/positional argument stats per source_api callable; "
                                         "--kwarg-map flags kwargs to rename or that the target lacks")
    _common(p, repo=False, spec=False)
    p.add_argument("--repo", type=Path, default=None, help="repo to scan (default: the repo recorded in --run)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the spec in --run/plan.json)")
    p.add_argument("--run", type=Path, default=None, help="run dir to take the repo and spec from")
    p.add_argument("--symbol", action="append", metavar="ENTRY",
                   help="only this source_api entry (repeatable; default all)")
    p.add_argument("--kwarg-map", type=Path, default=None, metavar="FILE",
                   help='JSON {symbol: {old_kwarg: new_kwarg|null}}; "*" applies to every symbol')
    p.add_argument("--no-tests", action="store_true", help="skip test files")
    p.add_argument("--exclude-dir", action="append", metavar="NAME", help="extra directory name to skip (repeatable)")
    p.add_argument("--max-items", type=int, default=None, help="cap the calls and findings lists (default 500)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    p.set_defaults(func=cmd_call_args)
