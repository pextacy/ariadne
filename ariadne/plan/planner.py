"""Migration planner: turns confirmed sites into exact, validated text edits.

Two modes, chosen once at construction:

``claude``
    Used when the Anthropic SDK can resolve a credential: ``ANTHROPIC_API_KEY`` /
    ``ANTHROPIC_AUTH_TOKEN`` in the environment, or an ``ant auth login`` profile
    (resolved by the SDK's own credential chain, which reads only local config
    and sends no request). Each batch is sent to ``planner.model``
    (default ``claude-opus-5-5``) with adaptive thinking, ``output_config.effort``
    and a JSON-schema structured output listing the edits. The call is streamed
    and read with ``get_final_message()``. Server-side refusal fallbacks
    (``fallbacks: "default"``, beta ``server-side-fallback-2026-07-01``) are on
    unless ``planner.fallbacks`` is null. Every returned edit is checked against
    the file on disk; mismatches are re-anchored when the text occurs exactly
    once, otherwise dropped and reported.

``offline-rules``
    No network. ``spec.rules`` (``{"match": regex, "replace": template,
    "scope": "line" | "import", "note": str}``) are applied to the site lines,
    then the file's imports are rewritten (``scope="import"`` rules, or a module
    rename derived from ``source_api``/``target_api``). A site no rule matches is
    skipped with a reason.

Policies shared by both modes:

* ``scope="keep"`` spec rules (``{"scope": "keep", "file_match": regex, "note": str}``)
  name files that must stay on the source API (e.g. a file handing its session to a
  library that only accepts ``requests.Session``); their sites are skipped with the note.
* Module batches. Each non-test source module is one batch: its runtime calls, imports
  and references together with every site of its paired test module(s) (``test_<stem>.py``,
  ``<stem>_test.py``), because a migrated module's tests usually have to change with it
  (e.g. ``responses`` mocks only intercept ``requests``; ``respx`` mocks ``httpx``).
  Config sites (dependency pins) come first, in batches of their own; test files that pair
  with no module come last. A batch that is rolled back only affects its own module.
* Type follows value. A module whose sites are all references (annotations,
  ``except``/``isinstance`` classes, string refs) and has no runtime call of its own
  receives its values from other modules; it is migrated only when every non-test
  runtime call site of the spec has been applied, otherwise it would name the target API
  while the code still produces source-API objects. An unpaired test file waits for the
  runtime call sites of the modules it imports.
* ``scope="file"`` spec rules (``{"scope": "file", "file_match": regex on the path, "match",
  "replace", "note"}``) rewrite the whole text of matching files that have a site in the
  batch, after the line and import rules (e.g. ``responses`` mocks -> ``respx`` in tests).
* Edits are idempotent: a line a rule would add that the file already holds (a
  dependency pin added by an earlier run) is not added again.
* Lines are tracked across batches: the runner reports every kept batch's edits
  (``note_kept``) and a site's original line is mapped through them before its snippet is
  looked up. Two sites of one batch never resolve to the same line; a site whose snippet
  matches more than one line equally near its mapped line is skipped as ambiguous.

Both modes return ``Edit`` objects whose ``old_text`` is the file's current
lines ``start_line..end_line`` joined with ``"\\n"`` (no trailing newline), and
both drop edits that would leave a Python file that no longer parses. Every
planner call is logged as ``planner.call`` with ``usage.input_tokens``/``usage.output_tokens``
(offline calls log 0 actual tokens plus ``est_input_tokens`` = prompt chars / 4,
the size the same prompt would have had), which the baseline comparison reads.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import Batch, Edit, MigrationSpec, Plan, Site
from ariadne.plan.risk import make_batches

MODE_CLAUDE = "claude"
MODE_OFFLINE = "offline-rules"
DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
CREDENTIAL_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

DEFAULT_EFFORT = "high"
DEFAULT_QUERY_EFFORT = "low"
DEFAULT_MAX_TOKENS = 16000
DEFAULT_QUERY_MAX_TOKENS = 4000
DEFAULT_CONTEXT_LINES = 30
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_QUERIES = 40
RELOCATE_WINDOW = 200

_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
               "est_input_tokens")
_IMPORT_LINE = re.compile(r"^\s*(import|from)\s+[\w.]")
RUNTIME_CALL_KIND = "call"
_UNRESOLVED = ("rolled_back", "failed", "skipped")
_RISK_RANK = {"low": 0, "medium": 1, "high": 2}
_TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)(test_[^/]*|[^/]*_test|conftest)\.py$")
_SKIP_DIRS = frozenset({"node_modules", "__pycache__", "venv", "build", "dist", "site-packages"})
_TEST_STEM = re.compile(r"^(?:test_(?P<a>\w+)|(?P<b>\w+)_test)$")

EDITS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "site_ids": {"type": "array", "items": {"type": "string"}},
                    "rationale": {"type": "string"},
                },
                "required": ["path", "start_line", "end_line", "old_text", "new_text", "site_ids", "rationale"],
                "additionalProperties": False,
            },
        },
        "skipped": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"site_id": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["site_id", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["edits", "skipped"],
    "additionalProperties": False,
}

QUERIES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}

_EDIT_SYSTEM = """You plan source-code migrations. You receive a migration spec, a batch of confirmed call sites, and the \
relevant parts of each affected file with 1-based line numbers shown as "  NNN| code". Return the exact text edits \
that migrate every site in the batch.

Rules for each edit:
- path is the repo-relative path exactly as given.
- start_line..end_line is an inclusive 1-based range of the file as shown.
- old_text is exactly the current text of lines start_line..end_line joined with "\\n": no line-number prefixes, no \
trailing newline, indentation and whitespace preserved byte for byte.
- new_text replaces those lines entirely, keeps the surrounding indentation, and must leave the file valid.
- Keep edits minimal and non-overlapping. Update imports when the migrated code needs them; keep an old import while \
code outside this batch still uses it.
- site_ids lists the batch site ids the edit migrates; rationale is one short sentence.
If a site cannot be migrated safely from the context shown, leave it out of edits and list it in skipped with the \
reason. Do not edit tests to make them pass and do not add subprocess, eval or network calls the migration does not \
require."""

_QUERY_SYSTEM = """You help a code search engine find every place in a repository that a library migration touches. \
Given a migration spec, return short search queries (natural-language descriptions and literal code forms such as \
call patterns, import statements, attribute names, config keys and exception names) that would retrieve affected code \
the existing queries could miss. Return only new queries."""


class PlannerError(RuntimeError):
    """A Claude planner call failed in a way that yields no usable plan."""


@dataclass
class _FileState:
    """One file's original lines and the planner's pending replacement per original line."""

    path: str
    lines: list[str]
    new: dict[int, str] = field(default_factory=dict)  # 0-based line index -> replacement text (may hold "\n")
    spans: dict[int, int] = field(default_factory=dict)  # start index -> end index (inclusive) of a multi-line unit
    site_lines: dict[int, list[str]] = field(default_factory=dict)  # start index -> site ids
    notes: dict[int, list[str]] = field(default_factory=dict)  # start index -> rule notes
    skipped: dict[str, str] = field(default_factory=dict)  # site id -> lines of a batch site no rule could rewrite
    held: dict[int, str] = field(default_factory=dict)  # import start index -> why its rewrite was held back
    insert_only: set[int] = field(default_factory=set)  # units changed only to add a missing import


def _credential_source() -> str | None:
    """Where the Anthropic SDK would take its credential from, or None when it has none.

    Checks the environment variables first, then the SDK's credential chain
    (``ant auth`` profile, workload identity). Nothing is sent over the network
    and no secret value is returned.
    """
    for name in CREDENTIAL_ENV:
        if os.environ.get(name, "").strip():
            return f"{name} in environment"
    try:
        from anthropic.lib.credentials import default_credentials

        found = default_credentials()
    except Exception:  # SDK missing or a broken profile: treat as no usable credential
        return None
    return "ant auth profile / SDK credential chain" if found is not None else None


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").split("\n")


def _block(lines: list[str], start: int, end: int) -> str:
    """Text of 1-based inclusive lines ``start..end`` joined with newlines."""
    return "\n".join(lines[start - 1 : end])


def _numbered(lines: list[str], start: int, end: int) -> str:
    return "\n".join(f"{n:>6}| {lines[n - 1]}" for n in range(start, end + 1))


def _apply_edits_in_memory(lines: list[str], edits: list[Edit]) -> list[str]:
    out = list(lines)
    for e in sorted(edits, key=lambda x: x.start_line, reverse=True):
        out[e.start_line - 1 : e.end_line] = e.new_text.split("\n")
    return out


def _parses(text: str) -> bool:
    try:
        ast.parse(text)
    except SyntaxError:
        return False
    return True


def _top_module(api: str) -> str:
    return api.strip().split(".")[0].split("(")[0]


def _estimate_tokens(*texts: str) -> int:
    return sum(len(t) for t in texts) // 4


class Planner:
    """Plans and produces edits for a migration; see the module docstring for the two modes."""

    def __init__(self, cfg: dict, log: EventLog = NULL_LOG, *, mode: str | None = None):
        pcfg: dict[str, Any] = cfg.get("planner", {})
        self.cfg = cfg
        self.log = log
        self.model: str = pcfg.get("model", DEFAULT_MODEL)
        self.effort: str = pcfg.get("effort", DEFAULT_EFFORT)
        self.query_effort: str = pcfg.get("query_effort", DEFAULT_QUERY_EFFORT)
        self.max_tokens: int = int(pcfg.get("max_tokens", DEFAULT_MAX_TOKENS))
        self.query_max_tokens: int = int(pcfg.get("query_max_tokens", DEFAULT_QUERY_MAX_TOKENS))
        self.context_lines: int = int(pcfg.get("context_lines", DEFAULT_CONTEXT_LINES))
        self.timeout_s: float = float(pcfg.get("timeout_s", DEFAULT_TIMEOUT_S))
        self.max_retries: int = int(pcfg.get("max_retries", DEFAULT_MAX_RETRIES))
        self.max_queries: int = int(pcfg.get("max_queries", DEFAULT_MAX_QUERIES))
        self.fallbacks: Any = pcfg.get("fallbacks", "default")

        requested = mode or pcfg.get("mode", "auto")
        if requested not in ("auto", MODE_CLAUDE, MODE_OFFLINE):
            raise ValueError(f"planner mode must be 'auto', '{MODE_CLAUDE}' or '{MODE_OFFLINE}', got {requested!r}")
        cred_source = _credential_source() if requested != MODE_OFFLINE else None
        if requested == MODE_CLAUDE and cred_source is None:
            raise PlannerError(f"planner mode 'claude' needs one of {', '.join(CREDENTIAL_ENV)} in the environment "
                               "or an `ant auth login` profile")
        self.mode: str = MODE_CLAUDE if cred_source is not None else MODE_OFFLINE
        self.name: str = self.model if self.mode == MODE_CLAUDE else MODE_OFFLINE
        self._client: Any = None
        # path -> per kept batch, its edits as (start, end, new line count) in that batch's coordinates
        self._kept: dict[str, list[list[tuple[int, int, int]]]] = {}
        self._totals: dict[str, int] = {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                        "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                                        "est_input_tokens": 0}
        log.event("planner.init", mode=self.mode, model=self.name, effort=self.effort,
                  reason=cred_source if cred_source is not None else
                  ("forced offline" if requested == MODE_OFFLINE else "no Anthropic credential found"))

    def usage(self) -> dict[str, Any]:
        """Token totals over every planner call so far (actual for claude, estimated for offline)."""
        return {"mode": self.mode, "model": self.name, **self._totals}

    def note_kept(self, edits: list[Edit]) -> None:
        """Record the edits of a batch the runner kept, so later batches map site lines through them."""
        by_path: dict[str, list[tuple[int, int, int]]] = {}
        for e in edits:
            by_path.setdefault(e.path, []).append((e.start_line, e.end_line, len(e.new_text.split("\n")) if e.new_text else 0))
        for path, spans in by_path.items():
            self._kept.setdefault(path, []).append(sorted(spans))

    def current_line(self, path: str, line: int) -> int:
        """``line`` of the file as indexed, mapped through every kept batch's edits."""
        for spans in self._kept.get(path, []):
            shift = 0
            for start, end, n_new in spans:
                if line > end:
                    shift += n_new - (end - start + 1)
                elif line >= start:
                    line = start + min(line - start, max(n_new - 1, 0))
                    break
            line += shift
        return line

    def expand_queries(self, spec: MigrationSpec) -> list[str]:
        """Retrieval queries: the spec's own, deterministic ones from the APIs, plus Claude's in claude mode."""
        queries = self._offline_queries(spec)
        if self.mode == MODE_CLAUDE:
            try:
                queries.extend(self._claude_queries(spec, queries))
            except PlannerError as exc:
                self.log.event("planner.fallback", purpose="queries", error=str(exc)[:500], fallback=MODE_OFFLINE)
        out: list[str] = []
        seen: set[str] = set()
        for q in queries:
            q = " ".join(q.split())
            if q and q.lower() not in seen:
                seen.add(q.lower())
                out.append(q)
        out = out[: max(self.max_queries, len(spec.queries))]
        self.log.event("planner.queries", mode=self.mode, n_queries=len(out), n_spec_queries=len(spec.queries))
        return out

    def edits_for_batch(self, batch: Batch, sites: dict[str, Site], repo: Path, spec: MigrationSpec) -> list[Edit]:
        """Validated edits for one batch; sites that get no edit are marked skipped with a reason."""
        missing = [sid for sid in batch.site_ids if sid not in sites]
        if missing:
            self.log.event("planner.unknown_sites", batch=batch.id, site_ids=missing)
        repo = Path(repo)
        reasons = _kept_on_source(spec, [sites[sid] for sid in batch.site_ids if sid in sites], repo)
        reasons.update(_waiting_for_runtime([sites[sid] for sid in batch.site_ids if sid in sites], sites, repo))
        batch_sites = [sites[sid] for sid in batch.site_ids if sid in sites and sid not in reasons]
        if reasons and all(s.facts.get("usage_kind") == "import" for s in batch_sites):
            # An import only moves with its file's usages; with all of them held back it is held too.
            held = next(iter(reasons.values()))
            reasons.update({s.id: held for s in batch_sites})
            batch_sites = []
        source = self.mode
        edits: list[Edit] = []
        if batch_sites and self.mode == MODE_CLAUDE:
            try:
                edits, model_reasons = self._claude_edits(batch, batch_sites, repo, spec)
            except PlannerError as exc:
                self.log.event("planner.fallback", purpose="edits", batch=batch.id, error=str(exc)[:500],
                               fallback=MODE_OFFLINE)
                source = f"{MODE_OFFLINE} (claude failed: {str(exc)[:200]})"
                edits, model_reasons = self._offline_edits(batch, batch_sites, repo, spec)
            reasons.update(model_reasons)
        elif batch_sites:
            edits, model_reasons = self._offline_edits(batch, batch_sites, repo, spec)
            reasons.update(model_reasons)

        edits, compile_reasons = self._drop_uncompilable(edits, repo)
        reasons.update(compile_reasons)

        covered: set[str] = set()
        for e in edits:
            covered.update(e.site_ids)
        skipped = []
        for s in (sites[sid] for sid in batch.site_ids if sid in sites):
            if s.id in covered:
                continue
            s.status = "skipped"
            s.skip_reason = reasons.get(s.id) or f"{self.name}: no edit produced for line {s.line}"
            skipped.append({"site": s.id, "reason": s.skip_reason})
        if skipped:
            batch.notes = "; ".join(filter(None, [batch.notes, f"{len(skipped)} site(s) skipped by planner"]))
        self.log.event("planner.batch", batch=batch.id, mode=self.mode, source=source, n_sites=len(batch_sites),
                       n_edits=len(edits), n_skipped=len(skipped), skipped=skipped)
        return edits

    def plan(self, spec: MigrationSpec, sites: list[Site], *, repo: Path | None = None) -> Plan:
        """Risk-ordered batches for ``sites``. With ``repo`` the edits are planned too (dry-run preview)."""
        batches = _phased_batches(sites, self.cfg)
        if repo is not None:
            by_id = {s.id: s for s in sites}
            for b in batches:
                b.edits = self.edits_for_batch(b, by_id, Path(repo), spec)
        skipped = sum(1 for s in sites if s.status == "skipped")
        notes = (f"planner={self.name} mode={self.mode}; {len(batches)} batches over "
                 f"{len(sites) - skipped} sites ({skipped} skipped before batching)")
        self.log.event("planner.plan", mode=self.mode, model=self.name, n_batches=len(batches),
                       n_sites=len(sites), with_edits=repo is not None)
        return Plan(spec=spec, batches=batches, planner=self.name, notes=notes)

    def _offline_queries(self, spec: MigrationSpec) -> list[str]:
        queries: list[str] = list(spec.queries)
        queries.append(spec.title)
        first_sentence = re.split(r"(?<=[.!?])\s", spec.description.strip(), maxsplit=1)[0]
        if first_sentence:
            queries.append(first_sentence)
        modules: list[str] = []
        for api in spec.source_api:
            api = api.strip()
            if not api:
                continue
            top = _top_module(api)
            if top not in modules:
                modules.append(top)
            parts = api.split(".")
            leaf = parts[-1]
            queries.append(f"code that uses {api}")
            if len(parts) > 1:
                parent = ".".join(parts[:-1])
                queries.extend([f"{api}(", f"from {parent} import {leaf}", f".{leaf}("])
            else:
                queries.append(f"import {api}")
            doc = _docstring_summary(api)
            if doc:
                queries.append(f"{leaf}: {doc}")
        for top in modules:
            queries.extend([f"import {top}", f"from {top} import", f"{top} dependency in requirements or pyproject"])
        return queries

    def _offline_edits(self, batch: Batch, batch_sites: list[Site], repo: Path,
                       spec: MigrationSpec) -> tuple[list[Edit], dict[str, str]]:
        line_rules, import_rules = _compile_rules(spec)
        file_rules = _file_rules(spec)
        derived = _module_renames(spec) if not import_rules else {}
        targets = _target_modules(spec)
        reasons: dict[str, str] = {}
        states: dict[str, _FileState] = {}
        claimed: dict[str, set[int]] = {}
        prompt_chars = 0
        started = time.perf_counter()

        for site in sorted(batch_sites, key=lambda s: (s.path, s.line)):
            try:
                st = states.get(site.path) or self._load_state(repo, site.path)
            except (OSError, ValueError) as exc:
                reasons[site.id] = f"offline-rules: cannot read {site.path}: {exc}"
                continue
            states[site.path] = st
            line, why = _locate(st.lines, site, self.current_line(site.path, site.line), claimed.setdefault(site.path, set()))
            if line is None:
                reasons[site.id] = f"offline-rules: {why}"
                continue
            claimed[site.path].add(line)
            start, end = _site_span(st.lines, site, line)
            unit = next((u for u in st.new if not (end < u or start > st.spans.get(u, u))), None)
            if unit is not None:
                st.site_lines.setdefault(unit, []).append(site.id)
                continue  # the same lines were already rewritten for an earlier site in this batch
            original = "\n".join(st.lines[start : end + 1])
            prompt_chars += len(original)
            imp = (next(((a, b) for a, b in _import_spans(st.lines) if a <= start <= b), None)
                   if site.path.endswith(".py") else None)
            if imp is not None:
                st.site_lines.setdefault(imp[0], []).append(site.id)
                continue  # import sites are handled by the import rewrite below
            text, notes = _apply_rules(line_rules, original)
            if text == original:
                reasons[site.id] = (f"offline-rules: no spec rule matches {site.path}:{line}: "
                                    f"{st.lines[start].strip()[:160]}")
                st.skipped[site.id] = original
                continue
            text, present = _without_existing_lines(text, original, st.lines, start, end)
            if text == original:
                reasons[site.id] = (f"offline-rules: already migrated: {site.path} already has "
                                    f"{', '.join(repr(p) for p in present)[:200]}")
                continue
            st.new[start] = text
            st.spans[start] = end
            st.site_lines.setdefault(start, []).append(site.id)
            st.notes.setdefault(start, []).extend(notes)

        # A module's test files move with it even when they hold no site of their own
        # (e.g. tests that mock the HTTP layer with `responses` but never import `requests`).
        if file_rules:
            modules = {s.path for s in batch_sites if not is_test_path(s.path) and s.path.endswith(".py")}
            for test_path in self._paired_tests(repo, modules):
                if test_path not in states:
                    try:
                        states[test_path] = self._load_state(repo, test_path)
                    except (OSError, ValueError):
                        continue

        edits: list[Edit] = []
        for st in states.values():
            if st.path.endswith(".py") and (st.new or st.site_lines):
                self._rewrite_imports(st, import_rules, derived, rules_vouched=bool(import_rules))
                _ensure_imports(st, targets)
            whole = _apply_file_rules(st, file_rules, targets)
            edits.extend([whole] if whole is not None else _edits_from_state(st))
            credited = set(whole.site_ids) if whole is not None else set()
            for sid in credited:
                reasons.pop(sid, None)
            for i, ids in st.site_lines.items():
                if i not in st.new or i in st.insert_only:
                    for sid in ids:
                        if sid not in credited:
                            reasons.setdefault(sid, f"offline-rules: {st.held[i]}" if i in st.held else
                                               f"offline-rules: import at {st.path}:{i + 1} has no rewrite rule")
        self._record_call("edits", offline=True, batch=batch.id, input_tokens=0, output_tokens=0,
                          est_input_tokens=_estimate_tokens(_EDIT_SYSTEM) + prompt_chars // 4,
                          ms=round((time.perf_counter() - started) * 1000, 1), stop_reason="rules")
        return edits, reasons

    def _paired_tests(self, repo: Path, modules: set[str]) -> list[str]:
        """Repo test files named after one of ``modules`` (``test_<stem>.py`` / ``<stem>_test.py``)."""
        if not modules:
            return []
        out: list[str] = []
        for dirpath, dirnames, filenames in os.walk(repo):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in _SKIP_DIRS)
            for name in sorted(filenames):
                rel = (Path(dirpath) / name).relative_to(repo).as_posix()
                if name.endswith(".py") and is_test_path(rel) and _paired_modules(rel, modules):
                    out.append(rel)
        return out

    def _load_state(self, repo: Path, rel: str) -> _FileState:
        path = _inside(repo, rel)
        return _FileState(path=rel, lines=_read_lines(path))

    def _rewrite_imports(self, st: _FileState, import_rules: list[tuple[re.Pattern[str], str, str]],
                         derived: dict[str, str], *, rules_vouched: bool) -> None:
        """Rewrite the file's imports that the edited code needs.

        A new import is written only when the edited file uses a name it binds.
        The old import is kept next to it while the file still uses the names
        the old one binds. When both bind the same name (``from a import X`` ->
        ``from b import X as X``) they cannot coexist: the old one is replaced
        only if it is a site of this batch and comes from a spec
        ``scope="import"`` rule (``rules_vouched``). Then the rebinding is the
        migration, so batch sites no line rule matched but that use a rebound
        name are attributed to the import edit. A rename derived from
        ``source_api``/``target_api`` never rebinds a ``from`` import: the
        target module may not define the same name.
        """
        if not import_rules and not derived:
            return
        current = _apply_state(st)
        used = _used_names(current)
        present = {line.strip() for line in current.split("\n")}
        for start, end in _import_spans(st.lines):
            if start in st.new:
                continue
            original = "\n".join(st.lines[start : end + 1])
            if rules_vouched:
                text, notes = _apply_rules(import_rules, original)
            else:
                text, note = _rename_import(original, derived)
                notes = [note] if note else []
            if text == original or text.strip() in present:
                continue  # no rewrite, or the new import is already there
            is_site = start in st.site_lines
            old_b, new_b = _bound_names(original), _bound_names(text)
            shared = old_b & new_b if old_b is not None and new_b is not None else None
            old_needed = old_b is None or bool(old_b & used)
            if shared:
                if not rules_vouched:
                    st.held[start] = (f"{original.strip()!r} -> {text.strip()!r} is only a guessed module rename; "
                                      f"{', '.join(sorted(shared))} may not exist in the target (add a scope=import rule)")
                    continue
                if not is_site:
                    st.held[start] = (f"rewriting {original.strip()!r} would rebind {', '.join(sorted(shared))} for "
                                      "code outside this batch; it is rewritten in the batch that holds the import")
                    continue
                rebound = [sid for sid, t in st.skipped.items()
                           if any(re.search(rf"\b{re.escape(n)}\b", t) for n in shared)]
                st.site_lines[start].extend(rebound)
                notes.append("import replaced: it is a site of this batch"
                             + (f"; it also migrates {len(rebound)} site(s) through the rebound name(s)"
                                if rebound else ""))
            elif new_b is not None and not (new_b & used):
                st.held[start] = "nothing in the file uses the new import yet; it is rewritten in the batch that migrates the usage lines"
                continue
            elif old_needed:
                if shared is None:
                    st.held[start] = f"cannot tell which names {original.strip()!r} binds; left for review"
                    continue
                text = original + "\n" + text
                notes.append("old import kept: still used outside this batch")
            st.new[start] = text
            st.spans[start] = end
            st.notes.setdefault(start, []).extend(notes)

    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(timeout=self.timeout_s, max_retries=self.max_retries)
        return self._client

    def _call(self, purpose: str, *, system: str, user: str, schema: dict[str, Any], effort: str,
              max_tokens: int, **log_fields: Any) -> dict[str, Any]:
        """One streamed structured-output call; returns the parsed JSON object or raises PlannerError."""
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
        }
        if self.fallbacks:
            kwargs["fallbacks"] = self.fallbacks
            kwargs["betas"] = [FALLBACK_BETA]
        started = time.perf_counter()
        try:
            with self._get_client().beta.messages.stream(**kwargs) as stream:
                message = stream.get_final_message()
        except anthropic.AnthropicError as exc:  # API, connection, timeout and credential errors
            status = getattr(exc, "status_code", None)
            self._record_call(purpose, input_tokens=0, output_tokens=0, error=f"{type(exc).__name__}: {exc}"[:500],
                              status=status, ms=round((time.perf_counter() - started) * 1000, 1), **log_fields)
            raise PlannerError(f"Anthropic API error ({type(exc).__name__}, status {status}): {exc}") from exc

        usage = message.usage
        stop_details = getattr(message, "stop_details", None)
        self._record_call(
            purpose,
            input_tokens=int(usage.input_tokens or 0),
            output_tokens=int(usage.output_tokens or 0),
            cache_read_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            cache_creation_input_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
            stop_reason=message.stop_reason,
            served_by=message.model,
            fallback_used=any(b.type == "fallback" for b in message.content)
            or any(getattr(it, "type", None) == "fallback_message" for it in (getattr(usage, "iterations", None) or [])),
            request_id=getattr(message, "_request_id", None),
            ms=round((time.perf_counter() - started) * 1000, 1),
            **log_fields,
        )
        if message.stop_reason == "refusal":
            category = getattr(stop_details, "category", None) if stop_details else None
            raise PlannerError(f"{message.model} declined the request (refusal, category={category})")
        if message.stop_reason == "max_tokens":
            raise PlannerError(f"output hit max_tokens={max_tokens} before the JSON was complete; "
                               "raise planner.max_tokens or lower act.batch_size")
        # After a mid-stream fallback the declined model's partial text precedes a "fallback" block.
        blocks = list(message.content)
        last_fallback = max((i for i, b in enumerate(blocks) if b.type == "fallback"), default=-1)
        text = "".join(b.text for b in blocks[last_fallback + 1 :] if b.type == "text")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PlannerError(f"structured output was not valid JSON ({exc}); stop_reason={message.stop_reason}") from exc
        if not isinstance(data, dict):
            raise PlannerError(f"structured output is {type(data).__name__}, expected an object")
        return data

    def _claude_queries(self, spec: MigrationSpec, existing: list[str]) -> list[str]:
        user = "\n\n".join([
            "<spec>\n" + json.dumps(_spec_view(spec), indent=2, sort_keys=True) + "\n</spec>",
            "<existing_queries>\n" + "\n".join(existing) + "\n</existing_queries>",
            f"Return up to {self.max_queries} new queries.",
        ])
        data = self._call("queries", system=_QUERY_SYSTEM, user=user, schema=QUERIES_SCHEMA,
                          effort=self.query_effort, max_tokens=self.query_max_tokens, spec=spec.id)
        queries = data.get("queries", [])
        return [q for q in queries if isinstance(q, str)]

    def _claude_edits(self, batch: Batch, batch_sites: list[Site], repo: Path,
                      spec: MigrationSpec) -> tuple[list[Edit], dict[str, str]]:
        files: dict[str, list[str]] = {}
        reasons: dict[str, str] = {}
        for s in batch_sites:
            if s.path in files:
                continue
            try:
                files[s.path] = _read_lines(_inside(repo, s.path))
            except (OSError, ValueError) as exc:
                reasons[s.id] = f"{self.name}: cannot read {s.path}: {exc}"
        located: dict[str, int] = {}
        claimed: dict[str, set[int]] = {}
        for s in sorted(batch_sites, key=lambda x: (x.path, x.line)):
            if s.path not in files:
                continue
            line, why = _locate(files[s.path], s, self.current_line(s.path, s.line), claimed.setdefault(s.path, set()))
            if line is None:
                reasons[s.id] = f"{self.name}: {why}"
            else:
                located[s.id] = line
                claimed[s.path].add(line)
        readable = [s for s in batch_sites if s.id in located]
        if not readable:
            return [], reasons

        system = _EDIT_SYSTEM + "\n\n<spec>\n" + json.dumps(_spec_view(spec), indent=2, sort_keys=True) + "\n</spec>"
        user = self._edit_prompt(batch, readable, files, located)
        data = self._call("edits", system=system, user=user, schema=EDITS_SCHEMA, effort=self.effort,
                          max_tokens=self.max_tokens, batch=batch.id, n_sites=len(readable),
                          est_input_tokens=_estimate_tokens(system, user))
        for item in data.get("skipped", []):
            if isinstance(item, dict) and item.get("site_id") in batch.site_ids:
                reasons[item["site_id"]] = f"{self.name}: {item.get('reason', 'skipped')}"
        edits, rejected = _validate_claude_edits(data.get("edits", []), files, set(batch.site_ids), self.name)
        for e in edits:  # attribute sites by position too, in case Claude left site_ids short
            e.site_ids.extend(s.id for s in readable if s.path == e.path and s.id not in e.site_ids
                              and e.start_line <= located[s.id] <= e.end_line)
        if rejected:
            self.log.event("planner.edits_rejected", batch=batch.id, n_rejected=len(rejected), rejected=rejected)
            for r in rejected:
                for sid in r.get("site_ids", []):
                    reasons.setdefault(sid, f"{self.name}: proposed edit rejected ({r['reason']})")
        return edits, reasons

    def _edit_prompt(self, batch: Batch, batch_sites: list[Site], files: dict[str, list[str]],
                     located: dict[str, int]) -> str:
        site_rows = []
        for s in batch_sites:
            facts = {k: s.facts[k] for k in ("api", "call", "args", "context") if s.facts.get(k) not in (None, "", [])}
            site_rows.append({"site_id": s.id, "path": s.path, "line": located[s.id], "snippet": s.snippet,
                              "risk": s.risk, "tags": s.tags, "facts": facts})
        parts = [f"<batch id=\"{batch.id}\" risk=\"{batch.risk}\">\n"
                 + json.dumps(site_rows, indent=2, sort_keys=True) + "\n</batch>"]
        for path, lines in files.items():
            n = len(lines)
            ranges: list[tuple[int, int]] = []
            spans = _import_spans(lines, top_level=True) if path.endswith(".py") else []
            if spans:
                ranges.append((1, spans[-1][1] + 1))
            for s in batch_sites:
                if s.path == path:
                    at = located[s.id]
                    ranges.append((max(1, at - self.context_lines), min(n, at + self.context_lines)))
            merged: list[tuple[int, int]] = []
            for a, b in sorted(ranges):
                if merged and a <= merged[-1][1] + 1:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            body = "\n   ...\n".join(_numbered(lines, a, b) for a, b in merged)
            parts.append(f"<file path=\"{path}\" total_lines=\"{n}\">\n{body}\n</file>")
        parts.append("Return the edits that migrate every site in this batch.")
        return "\n\n".join(parts)

    def _drop_uncompilable(self, edits: list[Edit], repo: Path) -> tuple[list[Edit], dict[str, str]]:
        """Drop all edits to a .py file whose edited text no longer parses (when the original did)."""
        reasons: dict[str, str] = {}
        by_file: dict[str, list[Edit]] = {}
        for e in edits:
            by_file.setdefault(e.path, []).append(e)
        kept: list[Edit] = []
        for path, file_edits in by_file.items():
            if path.endswith(".py"):
                lines = _read_lines(_inside(repo, path))
                if _parses("\n".join(lines)):
                    after = "\n".join(_apply_edits_in_memory(lines, file_edits))
                    try:
                        ast.parse(after)
                    except SyntaxError as exc:
                        msg = f"{self.name}: rewrite of {path} does not parse (line {exc.lineno}: {exc.msg})"
                        for e in file_edits:
                            for sid in e.site_ids:
                                reasons[sid] = msg
                        self.log.event("planner.edits_dropped", path=path, reason=msg, n_edits=len(file_edits))
                        continue
            kept.extend(file_edits)
        return kept, reasons

    def _record_call(self, purpose: str, *, offline: bool = False, **fields: Any) -> None:
        """Count tokens and log ``planner.call``.

        Token counts go in a nested ``usage`` dict, the shape the baseline comparison reads.
        """
        usage = {k: int(fields.pop(k) or 0) for k in _USAGE_KEYS if k in fields}
        self._totals["calls"] += 1
        for k, v in usage.items():
            self._totals[k] += v
        mode, model = (MODE_OFFLINE, MODE_OFFLINE) if offline else (self.mode, self.name)
        self.log.event("planner.call", purpose=purpose, mode=mode, model=model, usage=usage, **fields)


def _inside(repo: Path, rel: str) -> Path:
    """Resolve ``rel`` under ``repo`` and refuse paths that escape it."""
    root = repo.resolve()
    path = (root / rel).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"path {rel!r} escapes the repository")
    if not path.is_file():
        raise ValueError(f"{rel!r} is not a file")
    return path


def _spec_view(spec: MigrationSpec) -> dict[str, Any]:
    return {"id": spec.id, "title": spec.title, "description": spec.description, "source_api": spec.source_api,
            "target_api": spec.target_api, "rules": spec.rules}


def _compile_rules(spec: MigrationSpec) -> tuple[list[tuple[re.Pattern[str], str, str]],
                                                  list[tuple[re.Pattern[str], str, str]]]:
    line_rules: list[tuple[re.Pattern[str], str, str]] = []
    import_rules: list[tuple[re.Pattern[str], str, str]] = []
    for i, rule in enumerate(spec.rules):
        if isinstance(rule, dict) and rule.get("scope") in ("keep", "file"):
            continue  # validated and applied by _keep_rules / _file_rules
        if not isinstance(rule, dict) or "match" not in rule or "replace" not in rule:
            raise ValueError(f"spec {spec.id} rule #{i} needs 'match' and 'replace': {rule!r}")
        scope = rule.get("scope", "line")
        if scope not in ("line", "import"):
            raise ValueError(f"spec {spec.id} rule #{i} has scope {scope!r}; expected 'line', 'import', 'file' or 'keep'")
        try:
            rx = re.compile(rule["match"], re.MULTILINE)
        except re.error as exc:
            raise ValueError(f"spec {spec.id} rule #{i} has an invalid regex {rule['match']!r}: {exc}") from exc
        entry = (rx, str(rule["replace"]), str(rule.get("note", "")))
        (import_rules if scope == "import" else line_rules).append(entry)
    return line_rules, import_rules


def _file_rules(spec: MigrationSpec) -> list[tuple[re.Pattern[str], re.Pattern[str], str, str]]:
    """``scope="file"`` rules: (path regex, text regex, replace template, note)."""
    out: list[tuple[re.Pattern[str], re.Pattern[str], str, str]] = []
    for i, rule in enumerate(spec.rules):
        if not (isinstance(rule, dict) and rule.get("scope") == "file"):
            continue
        if not rule.get("file_match") or "match" not in rule or "replace" not in rule:
            raise ValueError(f"spec {spec.id} file rule #{i} needs 'file_match', 'match' and 'replace': {rule!r}")
        try:
            path_rx = re.compile(rule["file_match"])
            rx = re.compile(rule["match"], re.MULTILINE)
        except re.error as exc:
            raise ValueError(f"spec {spec.id} file rule #{i} has an invalid regex: {exc}") from exc
        out.append((path_rx, rx, str(rule["replace"]), str(rule.get("note", ""))))
    return out


def _apply_file_rules(st: _FileState, rules: list[tuple[re.Pattern[str], re.Pattern[str], str, str]],
                      modules: list[str]) -> Edit | None:
    """One whole-file edit when ``scope="file"`` rules change the file's planned text, else None.

    The edit replaces every line of the file with the line/import rewrites plus the file
    rules. It migrates the sites already rewritten and every skipped site whose line the
    file rules changed.
    """
    matching = [(rx, tpl, note) for path_rx, rx, tpl, note in rules if path_rx.search(st.path)]
    if not matching:
        return None
    planned = _apply_state(st)
    text, notes = _apply_rules(matching, planned)
    if text == planned:
        return None
    text, added = _add_missing_imports(text, modules)
    if added:
        notes.append(f"added {', '.join(f'import {m}' for m in added)}: the rewritten file uses it")
    n = len(st.lines) - 1 if st.lines and st.lines[-1] == "" else len(st.lines)
    remaining = set(text.split("\n"))
    ids = [sid for i, sids in st.site_lines.items() if i in st.new and i not in st.insert_only for sid in sids]
    ids += [sid for sid, old in st.skipped.items() if not all(ln in remaining for ln in old.split("\n"))]
    rule_notes = list(dict.fromkeys(n_ for notes_ in st.notes.values() for n_ in notes_)) + notes
    return Edit(path=st.path, start_line=1, end_line=n, old_text="\n".join(st.lines[:n]),
                new_text=text.removesuffix("\n") if st.lines and st.lines[-1] == "" else text,
                site_ids=list(dict.fromkeys(ids)),
                rationale="offline-rules (whole file): " + "; ".join(rule_notes))


def _add_missing_imports(text: str, modules: list[str]) -> tuple[str, list[str]]:
    """``text`` with ``import M`` added after its last top-level import for each module in
    ``modules`` the code loads but never binds; returns the text and the modules added."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text, []
    loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    bound = {a.asname or a.name.split(".")[0] for n in ast.walk(tree)
             if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    missing = [m for m in modules if m in loaded and m not in bound]
    if not missing:
        return text, []
    lines = text.split("\n")
    tops = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    at = (tops[-1].end_lineno or tops[-1].lineno) if tops else 0
    lines[at:at] = [f"import {m}" for m in missing]
    return "\n".join(lines), missing


def _without_existing_lines(text: str, original: str, lines: list[str], start: int, end: int) -> tuple[str, list[str]]:
    """``text`` without the lines a rule adds that the file already holds outside ``start..end``
    (0-based, inclusive), and those lines: re-running a migration must not pin a dependency twice."""
    before = {ln.strip() for ln in original.split("\n")}
    elsewhere = {ln.strip() for i, ln in enumerate(lines) if not start <= i <= end and ln.strip()}
    kept: list[str] = []
    present: list[str] = []
    for ln in text.split("\n"):
        if ln.strip() and ln.strip() not in before and ln.strip() in elsewhere:
            present.append(ln.strip())
        else:
            kept.append(ln)
    return "\n".join(kept), present


def _keep_rules(spec: MigrationSpec) -> list[tuple[re.Pattern[str], str]]:
    """``scope="keep"`` rules: (regex searched in a file's text, why the file stays on the source API)."""
    out: list[tuple[re.Pattern[str], str]] = []
    for i, rule in enumerate(spec.rules):
        if not (isinstance(rule, dict) and rule.get("scope") == "keep"):
            continue
        if not rule.get("file_match"):
            raise ValueError(f"spec {spec.id} keep rule #{i} needs 'file_match': {rule!r}")
        try:
            rx = re.compile(rule["file_match"], re.MULTILINE)
        except re.error as exc:
            raise ValueError(f"spec {spec.id} keep rule #{i} has an invalid regex {rule['file_match']!r}: {exc}") from exc
        out.append((rx, str(rule.get("note") or f"file matches {rule['file_match']!r}")))
    return out


def _kept_on_source(spec: MigrationSpec, batch_sites: list[Site], repo: Path) -> dict[str, str]:
    """Site id -> reason for sites in files a ``scope="keep"`` rule pins to the source API."""
    rules = _keep_rules(spec)
    if not rules:
        return {}
    reasons: dict[str, str] = {}
    verdict: dict[str, str | None] = {}
    for s in batch_sites:
        if s.path not in verdict:
            try:
                text = _inside(repo, s.path).read_text(errors="replace")
            except (OSError, ValueError):
                text = ""
            verdict[s.path] = next((note for rx, note in rules if rx.search(text)), None)
        if verdict[s.path]:
            reasons[s.id] = f"kept on the source API by spec rule: {verdict[s.path]}"
    return reasons


def _waiting_for_runtime(batch_sites: list[Site], sites: dict[str, Site], repo: Path) -> dict[str, str]:
    """Site id -> reason for sites that must wait for runtime call sites in other modules.

    * a non-test module with no runtime call site of its own (only references/imports)
      waits for every non-test runtime call site of the spec;
    * a test file waits for the runtime call sites of its paired module(s), or, when it
      pairs with none, of the modules whose dotted name it mentions.

    Call sites of the same batch never block (they are migrated together); pending call
    sites outside the batch do not block either (a dry-run preview plans every batch up front).
    """
    in_batch = {s.id for s in batch_sites}
    modules = {s.path for s in sites.values() if not is_test_path(s.path) and s.facts.get("usage_kind") != "config"}
    open_calls = [s for s in sites.values()
                  if _is_runtime_call(s) and s.status in _UNRESOLVED and s.id not in in_batch]
    if not open_calls:
        return {}
    reasons: dict[str, str] = {}
    by_path: dict[str, list[Site]] = {}
    for s in batch_sites:
        by_path.setdefault(s.path, []).append(s)
    for path, group in by_path.items():
        if group[0].facts.get("usage_kind") == "config":
            continue
        if is_test_path(path):
            homes = _paired_modules(path, modules) or _mentioned_modules(repo, path, modules)
            blocking = [c for c in open_calls if c.path in homes]
        elif any(_is_runtime_call(s) for s in sites.values() if s.path == path):
            continue  # a module with its own runtime calls is migrated as a unit
        else:
            blocking = open_calls
        if not blocking:
            continue
        sample = ", ".join(f"{c.path}:{c.line} ({c.status})" for c in blocking[:3])
        more = f" and {len(blocking) - 3} more" if len(blocking) > 3 else ""
        why = (f"type follows value: {len(blocking)} runtime call site(s) this file depends on still use the "
               f"source API ({sample}{more}), so its sites must keep matching the objects that code produces")
        reasons.update({s.id: why for s in group})
    return reasons


def _module_stem(path: str) -> str:
    return PurePosixPath(path).stem


def _paired_modules(test_path: str, modules: set[str]) -> set[str]:
    """Source modules a test file is named after: ``test_<stem>.py`` / ``<stem>_test.py`` -> ``<stem>.py``.

    ``test_bulk2_csv.py`` pairs with ``bulk2.py`` when there is no ``bulk2_csv.py``: the
    longest ``_``-prefix of the name that is a module stem wins.
    """
    m = _TEST_STEM.match(_module_stem(test_path))
    if not m:
        return set()
    name = m.group("a") or m.group("b") or ""
    stems: dict[str, set[str]] = {}
    for mod in modules:
        stems.setdefault(_module_stem(mod), set()).add(mod)
    parts = name.split("_")
    for k in range(len(parts), 0, -1):
        hit = stems.get("_".join(parts[:k]))
        if hit:
            return hit
    return set()


def _mentioned_modules(repo: Path, test_path: str, modules: set[str]) -> set[str]:
    """Modules whose dotted import name appears in the test file's text."""
    try:
        text = _inside(repo, test_path).read_text(errors="replace")
    except (OSError, ValueError):
        return set()
    out: set[str] = set()
    for mod in modules:
        dotted = mod.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        if re.search(rf"\b{re.escape(dotted)}\b", text):
            out.add(mod)
    return out


def is_test_path(path: str) -> bool:
    """True for files under a tests/test/testing dir and for test_*.py, *_test.py, conftest.py."""
    return bool(_TEST_PATH.search(path))


def _is_runtime_call(site: Site) -> bool:
    return site.facts.get("usage_kind") == RUNTIME_CALL_KIND and not is_test_path(site.path)


def _phased_batches(sites: list[Site], cfg: dict[str, Any]) -> list[Batch]:
    """Config batches, then one batch per non-test source module (with the sites of its
    paired test files), then the test files that pair with no module.

    Config sites and unpaired test sites are batched by ``make_batches`` (risk-ordered,
    ``act.batch_size``). A module batch is atomic whatever its size: a module half on the
    source API and half on the target is a mixed runtime. Modules with runtime call sites
    come before reference-only modules (which wait for them), each group ordered by
    highest risk, then path. Batch ids are renumbered b01, b02, ... in execution order.
    """
    active = [s for s in sites if s.status != "skipped"]
    config = [s for s in active if s.facts.get("usage_kind") == "config"]
    code = [s for s in active if s.facts.get("usage_kind") != "config"]
    by_module: dict[str, list[Site]] = {}
    for s in code:
        if not is_test_path(s.path):
            by_module.setdefault(s.path, []).append(s)
    leftover: list[Site] = []
    for s in code:
        if is_test_path(s.path):
            homes = sorted(_paired_modules(s.path, set(by_module)))
            if homes:
                by_module[homes[0]].append(s)
            else:
                leftover.append(s)

    def order(item: tuple[str, list[Site]]) -> tuple[int, int, str]:
        path, group = item
        has_calls = any(_is_runtime_call(x) for x in group)
        return (0 if has_calls else 1, max(_RISK_RANK[x.risk] for x in group), path)

    module_batches = [
        Batch(id="", risk=max((x.risk for x in group), key=_RISK_RANK.__getitem__),
              site_ids=[x.id for x in sorted(group, key=lambda x: (is_test_path(x.path), x.path, x.line))],
              notes=f"module {path}" + (f" with tests {', '.join(sorted({x.path for x in group if x.path != path}))}"
                                        if any(x.path != path for x in group) else ""))
        for path, group in sorted(by_module.items(), key=order)
    ]
    batches = make_batches(config, cfg) + module_batches + make_batches(leftover, cfg)
    batches = [b for b in batches if b.site_ids]
    for i, b in enumerate(batches, start=1):
        b.id = f"b{i:02d}"
    return batches


def _module_renames(spec: MigrationSpec) -> dict[str, str]:
    """Top-level module renames implied by index-aligned source_api/target_api (e.g. requests -> httpx)."""
    renames: dict[str, str] = {}
    for src, dst in zip(spec.source_api, spec.target_api, strict=False):  # lists may differ in length
        a, b = _top_module(src), _top_module(dst)
        if a and b and a != b and a.isidentifier() and b.isidentifier():
            renames.setdefault(a, b)
    return renames


def _target_modules(spec: MigrationSpec) -> list[str]:
    """Top-level modules of ``spec.target_api`` (e.g. ``httpx``), in order."""
    return list(dict.fromkeys(m for m in (_top_module(t) for t in spec.target_api) if m.isidentifier()))


def _ensure_imports(st: _FileState, modules: list[str]) -> None:
    """Add ``import M`` for each target module the edited file loads but never binds.

    A rule like ``requests.get(`` -> ``httpx.get(`` in a file that only has
    ``from requests import Session`` would otherwise leave ``httpx`` undefined.
    The import goes after the last module-level import, else after the module
    docstring, else before the first statement.
    """
    try:
        tree = ast.parse(_apply_state(st))
    except SyntaxError:
        return
    loaded: set[str] = set()
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (loaded if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
    missing = [m for m in modules if m in loaded and m not in bound]
    if not missing:
        return
    lines_in = "\n".join(f"import {m}" for m in missing)
    try:
        original = ast.parse("\n".join(st.lines))
    except SyntaxError:
        return
    body = original.body
    top_imports = [n for n in body if isinstance(n, (ast.Import, ast.ImportFrom))]
    docstring = (body[0] if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                 and isinstance(body[0].value.value, str) else None)
    anchor = top_imports[-1] if top_imports else docstring
    note = f"added {lines_in!r}: the rewritten code uses it"
    if anchor is not None:
        a, b = anchor.lineno - 1, (anchor.end_lineno or anchor.lineno) - 1
        unit = next((u for u in st.new if u <= b <= st.spans.get(u, u)), None)
        if unit is None:
            st.new[a], st.spans[a] = "\n".join(st.lines[a : b + 1]) + "\n" + lines_in, b
            st.insert_only.add(a)
            unit = a
        elif st.spans.get(unit, unit) == b:
            st.new[unit] += "\n" + lines_in
        else:
            return
    elif body:
        unit = body[0].lineno - 1
        if unit in st.new:
            st.new[unit] = lines_in + "\n" + st.new[unit]
        elif any(u < unit <= st.spans.get(u, u) for u in st.new):
            return
        else:
            st.new[unit], st.spans[unit] = lines_in + "\n" + st.lines[unit], unit
            st.insert_only.add(unit)
    else:
        return
    st.notes.setdefault(unit, []).append(note)


def _rename_import(text: str, renames: dict[str, str]) -> tuple[str, str]:
    """Rename ``import X`` / ``import X as y`` / ``from X import ...`` for top-level modules in ``renames``."""
    for old, new in renames.items():
        m = re.match(rf"^(\s*)import\s+{re.escape(old)}(\s+as\s+\w+)?\s*$", text)
        if m:
            return f"{m.group(1)}import {new}{m.group(2) or ''}", f"import {old} -> import {new}"
        m = re.match(rf"^(\s*)from\s+{re.escape(old)}(\s+import\s.*)$", text, re.DOTALL)
        if m:
            return f"{m.group(1)}from {new}{m.group(2)}", f"from {old} import -> from {new} import"
    return text, ""


def _locate(lines: list[str], site: Site, start: int | None = None,
            claimed: set[int] | None = None) -> tuple[int | None, str]:
    """Current 1-based line of a site, or (None, why).

    ``start`` is the site's line mapped through the kept batches (``Planner.current_line``),
    default ``site.line``. If that line no longer holds the snippet's first line, the
    nearest line within ``RELOCATE_WINDOW`` that does is used, skipping lines another site
    of the batch already resolved to (``claimed``); a tie between a line above and one
    below is ambiguous and yields None.
    """
    first = next((ln.strip() for ln in site.snippet.split("\n") if ln.strip()), "")
    n = len(lines)
    at = site.line if start is None else start
    taken = claimed or set()
    if not first:
        return (at, "") if 1 <= at <= n and at not in taken else (None, "site has no snippet to locate")
    for delta in range(RELOCATE_WINDOW + 1):
        hits = [c for c in ((at + delta, at - delta) if delta else (at,))
                if 1 <= c <= n and c not in taken and lines[c - 1].strip() == first]
        if len(hits) == 1:
            return hits[0], ""
        if len(hits) > 1:
            return None, (f"snippet of {site.path}:{site.line} matches lines {hits[1]} and {hits[0]} equally near; "
                          "skipped as ambiguous")
    return None, (f"snippet of {site.path}:{site.line} no longer found in the file "
                  f"(within {RELOCATE_WINDOW} lines of line {at})")


def _site_span(lines: list[str], site: Site, line: int) -> tuple[int, int]:
    """0-based inclusive span of a site at 1-based ``line``: the snippet's lines when they match, else one line."""
    start = line - 1
    snippet = [ln.strip() for ln in site.snippet.strip("\n").split("\n")]
    if len(snippet) > 1 and start + len(snippet) <= len(lines):
        if [ln.strip() for ln in lines[start : start + len(snippet)]] == snippet:
            return start, start + len(snippet) - 1
    return start, start


def _apply_rules(rules: list[tuple[re.Pattern[str], str, str]], text: str) -> tuple[str, list[str]]:
    """Apply every matching rule in order; returns the new text and the notes of the rules that fired."""
    notes: list[str] = []
    for rx, template, note in rules:
        try:
            updated, n = rx.subn(template, text)
        except (re.error, IndexError) as exc:
            raise ValueError(f"spec rule {rx.pattern!r} has an invalid replace template {template!r}: {exc}") from exc
        if n:
            text = updated
            notes.append(note or f"{rx.pattern} -> {template}")
    return text, notes


def _import_spans(lines: list[str], *, top_level: bool = False) -> list[tuple[int, int]]:
    """0-based inclusive spans of import statements (module-level and nested, or module-level only)."""
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return [(i, i) for i, ln in enumerate(lines) if _IMPORT_LINE.match(ln) and not (top_level and ln[:1].isspace())]
    nodes = tree.body if top_level else ast.walk(tree)
    spans = [(n.lineno - 1, (n.end_lineno or n.lineno) - 1) for n in nodes
             if isinstance(n, (ast.Import, ast.ImportFrom))]
    # Only rewrite statements that own their lines (no "import a; x = 1").
    return sorted((a, b) for a, b in spans if _IMPORT_LINE.match(lines[a]) and ";" not in "".join(lines[a : b + 1]))


def _bound_names(import_text: str) -> set[str] | None:
    """Names an import statement binds; None when unknown (star import or unparsable)."""
    try:
        tree = ast.parse(import_text.strip())
    except SyntaxError:
        return None
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "*":
                    return None
                names.add(a.asname or a.name)
    return names


def _used_names(text: str) -> set[str]:
    """Identifiers loaded anywhere outside import statements."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        body = "\n".join(ln for ln in text.split("\n") if not _IMPORT_LINE.match(ln))
        return set(re.findall(r"[A-Za-z_]\w*", body))
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def _apply_state(st: _FileState) -> str:
    out: list[str] = []
    i = 0
    while i < len(st.lines):
        if i in st.new:
            out.append(st.new[i])
            i = st.spans.get(i, i) + 1
        else:
            out.append(st.lines[i])
            i += 1
    return "\n".join(out)


def _edits_from_state(st: _FileState) -> list[Edit]:
    edits: list[Edit] = []
    for start in sorted(st.new):
        end = st.spans.get(start, start)
        notes = list(dict.fromkeys(st.notes.get(start, [])))
        edits.append(Edit(
            path=st.path,
            start_line=start + 1,
            end_line=end + 1,
            old_text="\n".join(st.lines[start : end + 1]),
            new_text=st.new[start],
            site_ids=[] if start in st.insert_only else list(st.site_lines.get(start, [])),
            rationale="offline-rules: " + ("; ".join(notes) if notes else "rule rewrite"),
        ))
    return edits


def _validate_claude_edits(raw: list[Any], files: dict[str, list[str]], batch_ids: set[str],
                           model: str) -> tuple[list[Edit], list[dict[str, Any]]]:
    """Keep edits whose old_text matches the file; re-anchor a unique exact match, reject everything else."""
    kept: list[Edit] = []
    rejected: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            rejected.append({"reason": "not an object", "site_ids": []})
            continue
        path = str(item.get("path", ""))
        ids = [s for s in item.get("site_ids", []) if isinstance(s, str) and s in batch_ids]
        info = {"path": path, "start_line": item.get("start_line"), "end_line": item.get("end_line"), "site_ids": ids}
        lines = files.get(path)
        if lines is None:
            rejected.append({**info, "reason": f"path {path!r} is not a file of this batch"})
            continue
        old = str(item.get("old_text", "")).removesuffix("\n")
        new = str(item.get("new_text", "")).removesuffix("\n")
        try:
            start, end = int(item.get("start_line", 0)), int(item.get("end_line", 0))
        except (TypeError, ValueError):
            start, end = 0, 0
        note = ""
        if not (1 <= start <= end <= len(lines)) or _block(lines, start, end) != old:
            anchor = _unique_anchor(lines, old)
            if anchor is None:
                rejected.append({**info, "reason": "old_text does not match the file at the given lines "
                                                   "and is not a unique block elsewhere"})
                continue
            start, end = anchor
            note = f" [re-anchored from lines {item.get('start_line')}-{item.get('end_line')}]"
        if new == old:
            rejected.append({**info, "reason": "new_text equals old_text"})
            continue
        overlap = next((e for e in kept if e.path == path and not (end < e.start_line or start > e.end_line)), None)
        if overlap is not None:
            rejected.append({**info, "reason": f"overlaps edit at lines {overlap.start_line}-{overlap.end_line}"})
            continue
        kept.append(Edit(path=path, start_line=start, end_line=end, old_text=old, new_text=new, site_ids=ids,
                         rationale=f"{model}: {str(item.get('rationale', '')).strip()}{note}"))
    return kept, rejected


def _unique_anchor(lines: list[str], old: str) -> tuple[int, int] | None:
    """1-based (start, end) of the only line-aligned occurrence of ``old`` in ``lines``, else None."""
    if not old.strip():
        return None
    want = old.split("\n")
    k = len(want)
    hits = [i for i in range(len(lines) - k + 1) if lines[i : i + k] == want]
    return (hits[0] + 1, hits[0] + k) if len(hits) == 1 else None


def _module_source(module: str) -> Path | None:
    """Source file of an installed module, located without importing it or its parents."""
    parts = module.split(".")
    try:
        spec = importlib.util.find_spec(parts[0])  # a top-level lookup imports nothing
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    if len(parts) == 1:
        return Path(spec.origin) if spec.origin and spec.origin.endswith(".py") else None
    for loc in spec.submodule_search_locations or []:
        base = Path(loc).joinpath(*parts[1:])
        for candidate in (base.with_suffix(".py"), base / "__init__.py"):
            if candidate.is_file():
                return candidate
    return None


def _resolve_def(module: str, names: list[str], depth: int = 0) -> ast.AST | None:
    """AST node of ``module.names`` read from source, following ``from x import y`` re-exports a few hops."""
    source = _module_source(module)
    if source is None or depth > 4:
        return None
    try:
        node: ast.AST = ast.parse(source.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    is_package = source.name == "__init__.py"
    for i, name in enumerate(names):
        body = getattr(node, "body", [])
        child = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                      and n.name == name), None)
        if child is not None:
            node = child
            continue
        if i == 0:
            for imp in body:
                if not isinstance(imp, ast.ImportFrom):
                    continue
                alias = next((a for a in imp.names if (a.asname or a.name) in (name, "*")), None)
                if alias is None:
                    continue
                base = module.split(".") if is_package else module.split(".")[:-1]
                if imp.level:
                    base = base[: len(base) - (imp.level - 1)] if imp.level > 1 else base
                    target = ".".join([*base, imp.module] if imp.module else base)
                else:
                    target = imp.module or ""
                real = name if alias.name == "*" else alias.name
                found = _resolve_def(target, [real, *names[1:]], depth + 1) if target else None
                if found is not None or alias.name != "*":
                    return found
        return None
    return node


def _docstring_summary(api: str) -> str:
    """First docstring line of an installed API symbol, read from source with ast (nothing is imported)."""
    parts = api.strip().split(".")
    for cut in range(len(parts), 0, -1):
        if _module_source(".".join(parts[:cut])) is None:
            continue
        node = _resolve_def(".".join(parts[:cut]), parts[cut:])
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return ""
        return (ast.get_docstring(node) or "").strip().split("\n")[0][:200]
    return ""
