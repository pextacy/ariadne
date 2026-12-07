"""Shared helpers for the static-analysis features (typing-audit, exceptions, call-args, dupes, dead-code).

* ``Context`` / ``load_context`` -- repo, optional spec and optional run sites from ``--repo/--spec/--run``
  (the repo and spec fall back to what the run recorded, like ``ariadne residue``);
* ``parse_repo`` -- every ``.py`` file of a repo parsed once (``ParsedFile``), parse errors collected;
* ``iter_functions`` -- every function/method of a module with its qualified name;
* ``site_lines`` / ``functions_with_sites`` -- which functions contain run sites;
* ``target_map`` -- ``source_api`` entry -> target symbol, from the spec pairs and its line rules.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

FuncNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass
class Context:
    """What a command analyses: the repo, and optionally a spec and a run's sites."""
    repo: Path
    spec: Any | None = None
    run_dir: Path | None = None
    sites: list[dict[str, Any]] | None = None
    entries: list[str] = field(default_factory=list)   # spec.source_api, sorted and stripped


@dataclass
class ParsedFile:
    rel: str
    text: str
    tree: ast.Module
    is_test: bool


def load_context(repo: Path | None, spec_path: Path | None, run: Path | None, *, need_spec: bool = False) -> Context:
    """Resolve ``--repo/--spec/--run``; the spec is optional unless ``need_spec``."""
    from ariadne.features.residue_scan import load_run_sites, resolve_repo, resolve_spec

    run_dir = run.expanduser().resolve() if run is not None else None
    if run_dir is not None and not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    spec = None
    if spec_path is not None or run_dir is not None:
        try:
            spec = resolve_spec(spec_path, run_dir)
        except ValueError:
            if need_spec or spec_path is not None:
                raise
    elif need_spec:
        raise ValueError("no spec: pass --spec, or --run with a plan.json that embeds the spec")
    ctx = Context(repo=resolve_repo(repo, run_dir), spec=spec, run_dir=run_dir,
                  sites=load_run_sites(run_dir) if run_dir is not None else None)
    if spec is not None:
        ctx.entries = sorted({str(e).strip() for e in spec.source_api if str(e).strip()})
        if need_spec and not ctx.entries:
            raise ValueError(f"spec {spec.id!r} has an empty source_api")
    return ctx


def parse_repo(repo: Path, exclude_dirs: list[str]) -> tuple[list[ParsedFile], list[dict[str, str]]]:
    """Every ``.py`` file of ``repo`` parsed, plus the files that could not be read or parsed."""
    from ariadne.eval.groundtruth import DEFAULT_EXCLUDE_DIRS, _iter_py_files, _read_source
    from ariadne.features._residue_scan_ast import is_test_path

    files: list[ParsedFile] = []
    errors: list[dict[str, str]] = []
    for path in _iter_py_files(repo, set(DEFAULT_EXCLUDE_DIRS) | set(exclude_dirs)):
        rel = path.relative_to(repo).as_posix()
        try:
            text = _read_source(path)
            files.append(ParsedFile(rel, text, ast.parse(text, filename=rel), is_test_path(rel)))
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {e}"})
    return files, errors


def iter_functions(tree: ast.AST, prefix: str = "", in_class: bool = False
                   ) -> Iterator[tuple[str, FuncNode, bool]]:
    """(qualified name, node, is_method) for every function in ``tree``, nested ones included."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qual = f"{prefix}{node.name}"
            yield qual, node, in_class
            yield from iter_functions(node, f"{qual}.<locals>.", False)
        elif isinstance(node, ast.ClassDef):
            yield from iter_functions(node, f"{prefix}{node.name}.", True)
        elif not isinstance(node, ast.expr):
            yield from iter_functions(node, prefix, in_class)


def site_lines(sites: list[dict[str, Any]] | None) -> dict[str, set[int]]:
    """Python site lines by repo-relative path."""
    out: dict[str, set[int]] = {}
    for s in sites or []:
        if str(s.get("path", "")).endswith(".py"):
            out.setdefault(s["path"], set()).add(int(s["line"]))
    return out


def lines_in(node: ast.AST, lines: set[int]) -> list[int]:
    """The ``lines`` that fall inside ``node`` (decorators included)."""
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])  # type: ignore[attr-defined]
    end = getattr(node, "end_lineno", None) or node.lineno  # type: ignore[attr-defined]
    return sorted(ln for ln in lines if start <= ln <= end)


def innermost_with_site(tree: ast.AST, lines: set[int]) -> dict[str, list[int]]:
    """Qualified function name -> site lines it contains (each line counted for its innermost function)."""
    best: dict[int, tuple[int, str]] = {}
    for qual, node, _ in iter_functions(tree):
        size = (node.end_lineno or node.lineno) - node.lineno
        for ln in lines_in(node, lines):
            if ln not in best or size < best[ln][0]:
                best[ln] = (size, qual)
    out: dict[str, list[int]] = {}
    for ln, (_, qual) in sorted(best.items()):
        out.setdefault(qual, []).append(ln)
    return out


def _rule_target(entry: str, rules: list[dict[str, Any]]) -> str | None:
    """Rewrite ``entry`` with the spec's ``line`` rules; the result if it changed."""
    text = entry
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("scope", "line") != "line" or not rule.get("match"):
            continue
        try:
            text = re.sub(str(rule["match"]), str(rule.get("replace", "")), text)
        except re.error:
            continue
    text = text.strip()
    return text if text != entry and re.fullmatch(r"[A-Za-z_][\w.]*", text) else None


def target_map(spec: Any) -> dict[str, str | None]:
    """``source_api`` entry -> target symbol (pairs when the lists line up, else the line rules), or None."""
    from ariadne.features.changelog_gen import api_pairs

    pairs = api_pairs(spec)
    rules = list(getattr(spec, "rules", None) or [])
    return {s: (pairs.get(s) or _rule_target(s, rules) or None) for s in spec.source_api if str(s).strip()}


def resolve_chain(node: ast.expr, bind: dict[str, str]) -> str | None:
    """Dotted name of a Name/Attribute chain through the import bindings (groundtruth ``_dotted``)."""
    from ariadne.eval.groundtruth import _dotted

    return _dotted(node, bind)


def bindings(tree: ast.AST, entries: list[str]) -> dict[str, str]:
    """Local name -> dotted import path for imports related to ``entries``."""
    from ariadne.eval.groundtruth import _bindings

    return _bindings(tree, entries)[0]


def matched_entry(dotted: str | None, entries: list[str]) -> str | None:
    from ariadne.eval.groundtruth import _matched_entry

    return _matched_entry(dotted, entries) if dotted else None


def redact_text(text: str, limit: int = 160) -> str:
    from ariadne.guard.policy import redact

    return redact(text.strip())[:limit]


def source_line(text_lines: list[str], line: int) -> str:
    return text_lines[line - 1] if 0 < line <= len(text_lines) else ""
