"""Confirm candidate chunks as concrete usage sites, and map files to CODEOWNERS.

``confirm_sites`` combines two independent kinds of evidence per candidate chunk:

* **SIE extract** with ``USAGE_SCHEMA`` (``CONFIG_SCHEMA`` for config chunks): typed facts
  such as ``uses_deprecated``, ``api``, ``args``, ``context``. In offline mode the gateway's
  local fallback answers and the evidence is labelled ``offline-extract``, never ``sie-extract``.
* **Python AST analysis** of the chunk, with import aliases resolved from the whole file
  (``import requests as r``, ``from requests import get, Session``), giving the exact line
  of every reference to ``spec.source_api``.

One ``Site`` is emitted per usage line. When a chunk parses, the AST is the source of truth
(mentions in docstrings and comments are not sites). Only for code that does not parse is a
chunk kept on a lexical match (when the model agrees or the match is a fully dotted API);
those sites carry ``facts["low_confidence"] = True``.
"""
from __future__ import annotations

import ast
import inspect
import os
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import Candidate, Chunk, MigrationSpec, Site
from ariadne.extract.schemas import (
    CONFIG_SCHEMA,
    USAGE_SCHEMA,
    find_codeowners_file,
    normalize_config,
    normalize_usage,
    owners_for,
    parse_codeowners,
)

EXTRACT_BATCH = 16
# GLiNER2 needs the whole item in one subword window (~2.5k chars of Python on the live
# server); longer chunks are sent as line-aligned pieces and the answers merged.
EXTRACT_MAX_CHARS = 2200
MAX_SNIPPET_LINES = 12
_SKIP_DIRS = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".tox", ".mypy_cache"}


@dataclass
class Usage:
    line: int                 # 1-based line in the file
    end_line: int
    api: str                  # matched source_api entry
    qualified: str            # resolved dotted name as used
    kind: str                 # "call" | "reference" | "import" | "string-ref"
    apis: list[str] = field(default_factory=list)  # every source_api entry referenced on this line


@dataclass
class _Matcher:
    entries: list[str]
    modules: set[str] = field(init=False)

    def __post_init__(self) -> None:
        self.modules = {e.split(".")[0] for e in self.entries}

    def match(self, qualified: str) -> str | None:
        """Most specific source_api entry covering ``qualified`` (equal or a dotted prefix)."""
        best: str | None = None
        for e in self.entries:
            if (qualified == e or qualified.startswith(e + ".")) and (best is None or len(e) > len(best)):
                best = e
        return best

    def match_import(self, qualified: str) -> str | None:
        """An import is a usage if it imports a source API or the module that holds one."""
        hit = self.match(qualified)
        if hit:
            return hit
        for e in self.entries:
            if e.startswith(qualified + "."):
                return e
        return None


def _import_bindings(tree: ast.AST, matcher: _Matcher) -> dict[str, str]:
    """Local name -> fully qualified dotted name, for every absolute import in ``tree``."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    names[a.asname] = a.name
                else:
                    top = a.name.split(".")[0]
                    names[top] = top
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for a in node.names:
                if a.name == "*":
                    for e in matcher.entries:
                        head, _, last = e.rpartition(".")
                        if head == node.module and last:
                            names[last] = e
                else:
                    names[a.asname or a.name] = f"{node.module}.{a.name}"
    return names


def _dotted(node: ast.AST, bindings: dict[str, str]) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    base = bindings.get(node.id)
    if base is None:
        return None
    return ".".join([base, *reversed(parts)])


def find_usages(tree: ast.AST, bindings: dict[str, str], matcher: _Matcher, line_offset: int = 0) -> list[Usage]:
    """Every reference to a source API in ``tree``; one Usage per line (most specific API wins)."""
    call_funcs = {id(n.func): n for n in ast.walk(tree) if isinstance(n, ast.Call)}
    inner: set[int] = set()  # Name/Attribute nodes that are the .value of an Attribute
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            inner.add(id(n.value))

    found: list[Usage] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and (node.level or not node.module):
                continue
            for a in node.names:
                q = a.name if isinstance(node, ast.Import) else f"{node.module}.{a.name}"
                if isinstance(node, ast.ImportFrom) and a.name == "*":
                    q = node.module or ""
                api = matcher.match_import(q)
                if api:
                    found.append(Usage(node.lineno + line_offset, (node.end_lineno or node.lineno) + line_offset,
                                       api, q, "import"))
        elif (isinstance(node, ast.Attribute)  # read, assigned (requests.x.Y = 3) or deleted
              or (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load))):
            q = _dotted(node, bindings)
            if q is None:
                continue
            api = matcher.match(q)
            if not api:
                continue
            # Report an inner prefix (``requests`` in ``requests.get``) only if the outer
            # chain does not itself resolve; the outer node is visited separately.
            if id(node) in inner:
                continue
            call = call_funcs.get(id(node))
            span = call if call is not None else node
            found.append(Usage(node.lineno + line_offset, (span.end_lineno or node.lineno) + line_offset,
                               api, q, "call" if call is not None else "reference"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value.strip()
            if re.fullmatch(r"[A-Za-z_][\w.]*", s) and "." in s:
                api = matcher.match(s)
                if api:
                    found.append(Usage(node.lineno + line_offset, (node.end_lineno or node.lineno) + line_offset,
                                       api, s, "string-ref"))

    by_line: dict[int, Usage] = {}
    apis: dict[int, list[str]] = {}
    rank = {"call": 3, "reference": 2, "import": 2, "string-ref": 1}
    for u in found:
        line_apis = apis.setdefault(u.line, [])
        if u.api not in line_apis:
            line_apis.append(u.api)
        cur = by_line.get(u.line)
        if cur is None or (rank[u.kind], len(u.api)) > (rank[cur.kind], len(cur.api)):
            by_line[u.line] = u
    for line, u in by_line.items():
        u.apis = sorted(apis[line])
    return [by_line[k] for k in sorted(by_line)]


def _store_repo(store: Any) -> Path | None:
    for attr in ("repo", "root", "repo_root"):
        v = getattr(store, attr, None)
        if v:
            return Path(v)
    return None


def _parse_fragment(text: str) -> ast.AST | None:
    """Parse a chunk; line numbers in the result are relative to the chunk's first line."""
    try:
        return ast.parse(textwrap.dedent(text))
    except SyntaxError:
        pass
    if not text[:1].isspace():
        return None
    # An indented body whose dedent failed (flush-left string literal): nest it under ``if 1:``.
    try:
        tree = ast.parse("if 1:\n" + text)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        for attr in ("lineno", "end_lineno"):
            if getattr(node, attr, None) is not None:
                setattr(node, attr, getattr(node, attr) - 1)
    return tree


class _FileContext:
    """Whole-file view of a path: full source when the store exposes the repo, else chunk-stitched imports."""

    def __init__(self, path: str, store: Any, matcher: _Matcher):
        self.path = path
        self.lines: list[str] | None = None
        self.tree: ast.AST | None = None
        repo = _store_repo(store)
        if repo is not None and (repo / path).is_file():
            src = (repo / path).read_text(encoding="utf-8-sig", errors="replace")
            self.lines = _lines(src)
            try:
                self.tree = ast.parse(src)
            except SyntaxError:
                self.tree = None
        if self.tree is not None:
            self.bindings = _import_bindings(self.tree, matcher)
        else:
            self.bindings = {}
            for ch in store.chunks.values():
                if ch.path == path and ch.language == "python":
                    self.bindings.update(self._chunk_imports(ch.text, matcher))

    @staticmethod
    def _chunk_imports(text: str, matcher: _Matcher) -> dict[str, str]:
        tree = _parse_fragment(text)
        if tree is not None:
            return _import_bindings(tree, matcher)
        out: dict[str, str] = {}
        for line in _lines(text):
            s = line.strip()
            if s.startswith(("import ", "from ")) and "(" not in s:
                t = _parse_fragment(s)
                if t is not None:
                    out.update(_import_bindings(t, matcher))
        return out

    def chunk_is_current(self, chunk: Chunk) -> bool:
        if self.lines is None:
            return False
        return self.lines[chunk.start_line - 1:chunk.end_line] == _lines(chunk.text)


def ast_usages(chunk: Chunk, ctx: _FileContext, matcher: _Matcher) -> list[Usage] | None:
    """Usages inside the chunk's line range, or None if the code could not be parsed."""
    if ctx.tree is not None and ctx.chunk_is_current(chunk):
        all_uses = find_usages(ctx.tree, ctx.bindings, matcher)
        return [u for u in all_uses if chunk.start_line <= u.line <= chunk.end_line]
    tree = _parse_fragment(chunk.text)
    if tree is None:
        return None
    bindings = {**ctx.bindings, **_import_bindings(tree, matcher)}
    return find_usages(tree, bindings, matcher, line_offset=chunk.start_line - 1)


def _lexical_regex(spec: MigrationSpec, *, config: bool) -> re.Pattern[str]:
    """Lexical safety net.

    Code: word-boundary match of dotted entries, module roots and distinctive names.
    Config: a module root written as a dependency (line start or quoted, followed by a
    version operator, extras, separator or end), so ``requests>=2`` and ``"requests"``
    match but prose ("handles requests") and other packages (``types-requests``) do not.
    """
    tokens: set[str] = set()
    for e in spec.source_api:
        root = e.split(".")[0]
        tokens.add(root)
        if not config:
            tokens.add(e)
            last = e.rsplit(".", 1)[-1]
            if len(last) >= 4 and last != root:
                tokens.add(last)
    alt = "|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True))
    if config:
        return re.compile(rf"(?:^\s*|[\"'])(?:{alt})(?=\s*(?:$|[\"'<>=!~;\[\],:@#]))", re.IGNORECASE)
    return re.compile(rf"(?<![\w.])(?:{alt})(?![\w])")


def _lines(text: str) -> list[str]:
    """Lines split at ``\n`` only, as the chunker and planner count them (a form feed or other
    Unicode separator inside a line does not start a new one); a trailing newline adds no line."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def lexical_lines(chunk: Chunk, rx: re.Pattern[str]) -> list[int]:
    out = []
    for i, line in enumerate(_lines(chunk.text)):
        code = line.split("#", 1)[0] if chunk.language == "python" and chunk.kind != "config" else line
        if rx.search(code):
            out.append(chunk.start_line + i)
    return out


def _instruction(spec: MigrationSpec, *, config: bool) -> str:
    src = ", ".join(spec.source_api)
    dst = ", ".join(spec.target_api)
    if config:
        return (f"Migration '{spec.title}': {spec.description} Replace {src} with {dst}. "
                f"Does this configuration declare, pin or configure a package being replaced ({src})? "
                "Report the package, version constraint, setting, value and the 1-based line in the snippet.")
    return (f"Migration '{spec.title}': {spec.description} Replace {src} with {dst}. "
            f"Does this Python code use any of the deprecated APIs ({src}), directly or through an import alias? "
            "Report the fully qualified API, the exact call expression, its argument names, "
            "the 1-based line of the usage within the snippet, and one sentence of context.")


def _live_extract_calls(sie: Any) -> int | None:
    """The gateway's live extract call counter, or None if it does not expose usage()."""
    usage = getattr(sie, "usage", None)
    if not callable(usage):
        return None
    try:
        return int(usage().get("extract", {}).get("live_calls", 0))
    except (AttributeError, TypeError, ValueError):
        return None


def _spec_modules(spec: MigrationSpec) -> str:
    mods = list(dict.fromkeys(e.split(".")[0] for e in spec.source_api if e.strip()))
    return ", ".join(mods) or "source API"


def _boolean_labels(spec: MigrationSpec, *, config: bool) -> dict[str, list[str]]:
    """The schema's boolean asked as a descriptive two-way choice naming the spec's modules
    (see ``ariadne.core.sie.boolean_labels``); GLiNER2 rejects a bare true/false enum."""
    mods = _spec_modules(spec)
    if config:
        return {"mentions_deprecated": [f"declares the {mods} package", "declares no package being migrated"]}
    return {"uses_deprecated": [f"uses the {mods} library", "uses no library being migrated"]}


def _accepts(fn: Any, name: str) -> bool:
    """True if callable ``fn`` takes a keyword argument ``name`` (gateway stand-ins may not)."""
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _pieces(text: str, limit: int = EXTRACT_MAX_CHARS) -> list[tuple[int, str]]:
    """``text`` as (line offset, piece) parts of at most ``limit`` chars, split at line ends."""
    if len(text) <= limit:
        return [(0, text)]
    out: list[tuple[int, str]] = []
    cur: list[str] = []
    size, start = 0, 0
    for i, line in enumerate(_lines(text)):
        line = line[:limit]
        if cur and size + len(line) + 1 > limit:
            out.append((start, "\n".join(cur)))
            cur, size, start = [], 0, i
        cur.append(line)
        size += len(line) + 1
    if cur:
        out.append((start, "\n".join(cur)))
    return out


def _merge_pieces(parts: list[tuple[int, dict[str, Any], str]], flag: str) -> dict[str, Any]:
    """One chunk's facts from its pieces' (line offset, facts, mode): the flag is true if any
    piece says so; the other facts and the mode come from the first positive piece (else
    the first piece), with ``line_hint`` shifted to the chunk."""
    chosen = next((p for p in parts if p[1].get(flag)), parts[0])
    offset, facts, mode = chosen
    merged = {**facts, "extract_mode": mode}
    if merged.get("line_hint"):
        merged["line_hint"] = int(merged["line_hint"]) + offset
    if len(parts) > 1:
        merged["extract_pieces"] = len(parts)
        modes = {m for _, _, m in parts}
        merged["extract_piece_modes"] = sorted(modes)
    return merged


def _run_extract(sie: Any, chunks: list[Chunk], spec: MigrationSpec, *, config: bool,
                 log: EventLog) -> dict[str, dict[str, Any]]:
    """chunk_id -> normalized facts plus ``extract_mode``.

    ``extract_mode`` is "live" only when this very call was answered by the SIE server: the
    gateway may fall back to offline per call while ``sie.mode`` stays "live", so the live
    call counter is compared before/after. Chunks longer than ``EXTRACT_MAX_CHARS`` are sent
    as pieces (see ``_pieces``) and merged. On a gateway error the chunks get
    ``{"sie_error": ..., "extract_mode": "failed"}`` and keep only AST/lexical evidence.
    """
    schema = CONFIG_SCHEMA if config else USAGE_SCHEMA
    extra = ({"boolean_labels": _boolean_labels(spec, config=config)}
             if _accepts(getattr(sie, "extract", None), "boolean_labels") else {})
    flag = "mentions_deprecated" if config else "uses_deprecated"
    norm = normalize_config if config else normalize_usage
    instruction = _instruction(spec, config=config)
    items: list[tuple[str, int, str]] = [(c.id, off, piece) for c in chunks for off, piece in _pieces(c.text)]
    answers: dict[str, list[tuple[int, dict[str, Any], str]]] = {}
    failed: dict[str, str] = {}
    for i in range(0, len(items), EXTRACT_BATCH):
        group = items[i:i + EXTRACT_BATCH]
        before = _live_extract_calls(sie)
        try:
            results = sie.extract([t for _, _, t in group], output_schema=schema, instruction=instruction, **extra)
            if len(results) != len(group):
                raise ValueError(f"sie.extract returned {len(results)} results for {len(group)} items")
        except Exception as exc:  # gateway failure must not lose AST-confirmed sites
            err = f"{type(exc).__name__}: {exc}"[:300]
            log.event("extract.sie_error", n_items=len(group), error=err, mode=getattr(sie, "mode", "unknown"))
            for cid, _, _ in group:
                failed[cid] = err
            continue
        after = _live_extract_calls(sie)
        if before is not None and after is not None:
            call_mode = "live" if after > before else "offline"
        else:
            call_mode = "live" if getattr(sie, "mode", None) == "live" else "offline"
        for (cid, off, _), r in zip(group, results):
            item_mode = (r or {}).get("mode") or call_mode  # per-item offline answer inside a live call
            answers.setdefault(cid, []).append((off, norm((r or {}).get("data")), item_mode))
    out: dict[str, dict[str, Any]] = {}
    for c in chunks:
        if c.id in failed:
            out[c.id] = {"sie_error": failed[c.id], "extract_mode": "failed"}
        elif c.id in answers:
            out[c.id] = _merge_pieces(answers[c.id], flag)
    return out


def _evidence(model: dict[str, Any]) -> str:
    """Label for model evidence: never call an offline (or fallback) answer SIE."""
    return "sie-extract" if model.get("extract_mode") == "live" else "offline-extract"


def _snippet(lines: list[str], start: int, end: int, base: int) -> str:
    end = min(end, start + MAX_SNIPPET_LINES - 1)
    return "\n".join(lines[start - base:end - base + 1])


def _hint_line(hint: int, chunk: Chunk) -> int | None:
    n = chunk.end_line - chunk.start_line + 1
    return chunk.start_line + hint - 1 if 1 <= hint <= n else None


def confirm_sites(candidates: list[Candidate], store: Any, sie: Any, spec: MigrationSpec,
                  log: EventLog = NULL_LOG) -> list[Site]:
    """Turn candidate chunks into confirmed usage sites (one Site per usage line).

    ``store.chunks`` maps chunk_id -> Chunk. If the store exposes ``repo``/``root``, whole
    files are parsed for exact alias resolution; otherwise imports are gathered from all of
    the file's chunks. Returns sites sorted by (path, line).
    """
    if not spec.source_api:
        raise ValueError(f"spec {spec.id!r} has no source_api to confirm against")
    matcher = _Matcher(list(spec.source_api))
    mode = getattr(sie, "mode", "unknown")

    seen: set[str] = set()
    chunks: list[Chunk] = []
    for c in candidates:
        if c.chunk_id in seen:
            continue
        seen.add(c.chunk_id)
        ch = store.chunks.get(c.chunk_id)
        if ch is None:
            log.event("extract.missing_chunk", chunk_id=c.chunk_id)
            continue
        chunks.append(ch)
    # Narrowest chunk first, so a line shared by a class and its method lands on the method.
    chunks.sort(key=lambda ch: (ch.end_line - ch.start_line, ch.path, ch.start_line))

    code_chunks = [c for c in chunks if c.kind != "config"]
    cfg_chunks = [c for c in chunks if c.kind == "config"]
    facts = _run_extract(sie, code_chunks, spec, config=False, log=log)
    facts.update(_run_extract(sie, cfg_chunks, spec, config=True, log=log))

    code_rx = _lexical_regex(spec, config=False)
    conf_rx = _lexical_regex(spec, config=True)
    contexts: dict[str, _FileContext] = {}
    sites: dict[tuple[str, int], Site] = {}

    def emit(ch: Chunk, line: int, end: int, f: dict[str, Any], by: list[str]) -> None:
        key = (ch.path, line)
        if key in sites:
            s = sites[key]
            s.confirmed_by = sorted(set(s.confirmed_by) | set(by))
            return
        sites[key] = Site(id=f"{ch.id}#{line}", chunk_id=ch.id, path=ch.path, line=line,
                          snippet=_snippet(_lines(ch.text), line, max(end, line), ch.start_line),
                          facts=f, confirmed_by=sorted(set(by)))

    for ch in chunks:
        model = facts.get(ch.id, {})
        evidence = _evidence(model)
        if ch.kind == "config":
            positive = bool(model.get("mentions_deprecated"))
            lines = lexical_lines(ch, conf_rx)
            for ln in lines:
                f = {**model, "usage_kind": "config"}
                emit(ch, ln, ln, f, ["lexical", evidence] if positive else ["lexical"])
            ast_lines: list[int] = []
            if ch.language == "python":  # setup.py: its imports/calls are code usages too
                ctx = contexts.get(ch.path)
                if ctx is None:
                    ctx = contexts[ch.path] = _FileContext(ch.path, store, matcher)
                for u in ast_usages(ch, ctx, matcher) or []:
                    f = {**model, "ast_api": u.api, "ast_apis": u.apis, "ast_qualified": u.qualified,
                         "usage_kind": u.kind}
                    emit(ch, u.line, u.end_line, f, ["ast"])
                    ast_lines.append(u.line)
            log.event("extract.chunk", chunk_id=ch.id, kind="config", lexical_lines=lines, ast_lines=ast_lines,
                      model_positive=positive, extract_mode=model.get("extract_mode"), mode=mode)
            continue

        ctx = contexts.get(ch.path)
        if ctx is None:
            ctx = contexts[ch.path] = _FileContext(ch.path, store, matcher)
        uses = ast_usages(ch, ctx, matcher)
        positive = bool(model.get("uses_deprecated"))
        hint = _hint_line(int(model.get("line_hint") or 0), ch)

        if uses:
            for u in uses:
                f = {**model, "ast_api": u.api, "ast_apis": u.apis, "ast_qualified": u.qualified, "usage_kind": u.kind}
                emit(ch, u.line, u.end_line, f, ["ast", evidence] if positive else ["ast"])
            outcome = "ast"
        else:
            # The chunk parsed and the AST found no usage: any lexical hit sits in a docstring,
            # comment or unrelated string, so only unparseable code falls back to lexical sites.
            lex = lexical_lines(ch, code_rx) if uses is None else []
            # Unparseable code: a lexical hit on a fully dotted API is evidence on its own.
            strong = any(
                any(e in line for e in spec.source_api if "." in e)
                for line in (_lines(ch.text)[ln - ch.start_line] for ln in lex)
            )
            if lex and (positive or strong):
                keep = [hint] if hint in lex else lex
                for ln in keep:
                    f = {**model, "usage_kind": "lexical", "low_confidence": True, "ast_parsed": False}
                    emit(ch, ln, ln, f, ["lexical", evidence] if positive else ["lexical"])
                outcome = "lexical-low-confidence"
            else:
                outcome = "rejected"
        log.event("extract.chunk", chunk_id=ch.id, kind="python", outcome=outcome,
                  ast_lines=[u.line for u in uses] if uses else [], ast_parsed=uses is not None,
                  model_positive=positive, extract_mode=model.get("extract_mode"), mode=mode)

    out = sorted(sites.values(), key=lambda s: (s.path, s.line))
    log.event("extract.confirm", n_candidates=len(candidates), n_chunks=len(chunks), n_sites=len(out),
              n_low_confidence=sum(1 for s in out if s.facts.get("low_confidence")),
              n_ast=sum(1 for s in out if "ast" in s.confirmed_by),
              n_sie=sum(1 for s in out if "sie-extract" in s.confirmed_by),
              n_offline_model=sum(1 for s in out if "offline-extract" in s.confirmed_by), mode=mode)
    return out


def _iter_files(repo: Path) -> Iterable[str]:
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for name in sorted(filenames):
            yield (Path(dirpath) / name).relative_to(repo).as_posix()


def codeowners(repo: Path) -> dict[str, list[str]]:
    """Repo-relative file path -> owners, per the repo's CODEOWNERS (last match wins).

    Looks in ``.github/CODEOWNERS``, ``CODEOWNERS``, ``docs/CODEOWNERS`` (first found).
    Files with no owning rule (or whose last matching rule lists no owners) are omitted.
    Returns {} when the repo has no CODEOWNERS file.
    """
    repo = Path(repo)
    if not repo.is_dir():
        raise FileNotFoundError(f"repo directory not found: {repo}")
    src = find_codeowners_file(repo)
    if src is None:
        return {}
    rules = parse_codeowners(src.read_text(encoding="utf-8", errors="replace"))
    result: dict[str, list[str]] = {}
    for path in _iter_files(repo):
        owners = owners_for(path, rules)
        if owners:
            result[path] = owners
    return result
