"""Schema and validation rules for ``ariadne config validate`` (private helper of config_tools).

Every known config key is described by a :class:`Field` (type, allowed values, numeric range).
:func:`validate` walks an effective config dict and returns a list of :class:`Issue` records:
``error`` for values the pipeline would reject or misuse, ``warning`` for values that are legal
but suspicious (unknown keys, unsupported languages, allow entries the deny list always blocks).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable

from ariadne.guard.policy import redact
from ariadne.features._shared import did_you_mean as _suggest

ERROR = "error"
WARNING = "warning"

SIE_MODES = ("auto", "live", "offline")
PLANNER_MODES = ("auto", "claude", "offline-rules")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
RISK_LEVELS = ("low", "medium", "high")
RERANK_SCALES = ("logits", "probabilities", "auto")
SIE_MODEL_ROLES = ("dense", "sparse", "rerank", "extract", "classify", "guard")
CHUNKER_LANGUAGES = ("python",)

_PYTHON_NAME_RE = re.compile(r"^python(\d+(\.\d+)?)?$")
_BAD_REF_RE = re.compile(r"[\s~^:?*\[\\]|\.\.|@\{|//")
_VALUE_PREVIEW_CHARS = 80


@dataclass(frozen=True)
class Field:
    """Expected shape of one config key.

    ``kind``: str | int | number | bool | str_list | str_map | argv_lists | any.
    ``choices`` apply to the value itself, or to each item of a list / each value of a map;
    when ``soft`` a value outside ``choices`` is a warning instead of an error.
    ``lo``/``hi`` bound numbers (``lo_open`` makes the lower bound exclusive).
    """

    kind: str
    choices: tuple[str, ...] | None = None
    soft: bool = False
    lo: float | None = None
    hi: float | None = None
    lo_open: bool = False
    nonempty: bool = False
    nullable: bool = False


@dataclass(frozen=True)
class Issue:
    level: str
    key: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"level": self.level, "key": self.key, "message": self.message}


_POS = Field("number", lo=0, lo_open=True)

SCHEMA: dict[str, dict[str, Field]] = {
    "sie": {
        "base_url": Field("str", nonempty=True),
        "mode": Field("str", choices=SIE_MODES),
        "timeout_s": _POS,
        "models": Field("str_map", nonempty=True),
        "rerank_scale": Field("str", choices=RERANK_SCALES, nullable=True),
    },
    "planner": {
        "model": Field("str", nonempty=True),
        "mode": Field("str", choices=PLANNER_MODES),
        "effort": Field("str", choices=EFFORTS, soft=True),
        "query_effort": Field("str", choices=EFFORTS, soft=True),
        "max_tokens": Field("int", lo=1),
        "query_max_tokens": Field("int", lo=1),
        "context_lines": Field("int", lo=0),
        "timeout_s": _POS,
        "max_retries": Field("int", lo=0),
        "max_queries": Field("int", lo=1),
        "fallbacks": Field("any"),
    },
    "index": {
        "languages": Field("str_list", choices=CHUNKER_LANGUAGES, soft=True),
        "max_chunk_chars": Field("int", lo=200),
        "fallback_window_lines": Field("int", lo=1),
        "exclude_dirs": Field("str_list"),
        "cache_dir": Field("str", nonempty=True, nullable=True),
    },
    "search": {
        "dense_k": Field("int", lo=1),
        "sparse_k": Field("int", lo=1),
        "rrf_k": Field("int", lo=1),
        "rerank_top_n": Field("int", lo=1),
        "rerank_threshold": Field("number", lo=0, hi=1),
    },
    "risk": {
        "labels": Field("str_list", choices=RISK_LEVELS, soft=True),
        "tags": Field("str_list"),
        "level_labels": Field("str_map", choices=RISK_LEVELS, nonempty=True),
        "tag_threshold": Field("number", lo=0, hi=1),
        "classify_batch": Field("int", lo=1),
    },
    "act": {
        "batch_size": Field("int", lo=1),
        "test_command": Field("str_list", nonempty=True),
        "test_timeout_s": _POS,
        "work_branch_prefix": Field("str"),
        "python": Field("str", nonempty=True, nullable=True),
    },
    "guard": {
        "allow": Field("argv_lists"),
        "deny_patterns": Field("str_list"),
        "guard_model_threshold": Field("number", lo=0, hi=1),
        "env_passthrough": Field("str_list"),
    },
    "report": {
        "out_dir": Field("str", nonempty=True),
    },
    "baseline": {k: _POS for k in (
        "price_input_per_mtok", "price_output_per_mtok", "context_window", "prompt_overhead_tokens",
        "output_tokens_per_site", "prefill_tokens_per_s", "decode_tokens_per_s", "max_file_bytes")},
}
FREE_SECTIONS = ("features",)


def preview(value: Any) -> str:
    """Short, secret-redacted ``repr`` of a value for messages."""
    text = redact(repr(value))
    return text if len(text) <= _VALUE_PREVIEW_CHARS else text[: _VALUE_PREVIEW_CHARS - 3] + "..."


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return _is_int(v) or (isinstance(v, float) and math.isfinite(v))


_TYPE_CHECKS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "str": (lambda v: isinstance(v, str), "a string"),
    "int": (_is_int, "an integer"),
    "number": (_is_number, "a finite number"),
    "bool": (lambda v: isinstance(v, bool), "true/false"),
    "str_list": (lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v), "a list of strings"),
    "str_map": (lambda v: isinstance(v, dict) and all(isinstance(x, str) for x in v.values()),
                "an object of strings"),
    "argv_lists": (lambda v: isinstance(v, list) and all(
        isinstance(e, list) and e and all(isinstance(a, str) and a for a in e) for e in v),
        "a list of non-empty lists of non-empty strings"),
    "any": (lambda v: True, "anything"),
}


def _range_issue(key: str, value: float, f: Field) -> Issue | None:
    if f.lo is not None and (value <= f.lo if f.lo_open else value < f.lo):
        return Issue(ERROR, key, f"must be {'>' if f.lo_open else '>='} {f.lo:g}, got {preview(value)}")
    if f.hi is not None and value > f.hi:
        return Issue(ERROR, key, f"must be <= {f.hi:g}, got {preview(value)}")
    return None


def _choice_items(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return list(value.values())
    return [value]


def check_field(key: str, value: Any, f: Field) -> list[Issue]:
    """Type, emptiness, choice and range problems of one value."""
    if value is None:
        return [] if f.nullable else [Issue(ERROR, key, "must not be null")]
    ok, wanted = _TYPE_CHECKS[f.kind]
    if not ok(value):
        return [Issue(ERROR, key, f"must be {wanted}, got {type(value).__name__} {preview(value)}")]
    if f.nonempty and not (value.strip() if isinstance(value, str) else value):
        return [Issue(ERROR, key, "must not be empty")]
    issues: list[Issue] = []
    if f.choices is not None:
        bad = [x for x in _choice_items(value) if x not in f.choices]
        if bad:
            what = "is not supported" if f.soft else "is not allowed"
            issues.append(Issue(WARNING if f.soft else ERROR, key,
                                f"{', '.join(map(preview, bad))} {what}; expected one of {list(f.choices)}"))
    if f.kind in ("int", "number"):
        issue = _range_issue(key, value, f)
        if issue:
            issues.append(issue)
    return issues


def _check_sie(sec: dict[str, Any]) -> list[Issue]:
    issues: list[Issue] = []
    url = sec.get("base_url")
    if isinstance(url, str) and url:
        if not re.match(r"^https?://[^/\s]+", url):
            issues.append(Issue(ERROR, "sie.base_url", f"must be an http(s):// URL, got {preview(url)}"))
        elif re.match(r"^https?://[^/@\s]+@", url):
            issues.append(Issue(WARNING, "sie.base_url",
                                "embeds credentials; secrets belong in the environment, not in config"))
    models = sec.get("models")
    if isinstance(models, dict):
        issues += [Issue(WARNING, f"sie.models.{role}", f"unknown model role{_suggest(role, list(SIE_MODEL_ROLES))}; "
                                                         f"known roles: {list(SIE_MODEL_ROLES)}")
                   for role in models if role not in SIE_MODEL_ROLES]
    return issues


def _check_index(sec: dict[str, Any]) -> list[Issue]:
    dirs = sec.get("exclude_dirs")
    if isinstance(dirs, list) and ".git" not in [str(d).strip("/") for d in dirs]:
        return [Issue(WARNING, "index.exclude_dirs", "does not exclude '.git'; git internals would be indexed")]
    return []


def _compile_patterns(patterns: Any) -> tuple[list[re.Pattern[str]], list[Issue]]:
    compiled: list[re.Pattern[str]] = []
    issues: list[Issue] = []
    if not isinstance(patterns, list):
        return compiled, issues
    for i, p in enumerate(patterns):
        if not isinstance(p, str):
            continue
        try:
            rx = re.compile(p, re.I)
        except re.error as e:
            issues.append(Issue(ERROR, f"guard.deny_patterns.{i}", f"regex {preview(p)} does not compile: {e}"))
            continue
        if rx.search("") is not None:
            issues.append(Issue(WARNING, f"guard.deny_patterns.{i}",
                                f"regex {preview(p)} matches the empty string, so it blocks every command"))
        compiled.append(rx)
    return compiled, issues


def _check_guard(sec: dict[str, Any]) -> tuple[list[Issue], list[re.Pattern[str]]]:
    deny, issues = _compile_patterns(sec.get("deny_patterns"))
    if isinstance(sec.get("deny_patterns"), list) and not sec["deny_patterns"]:
        issues.append(Issue(WARNING, "guard.deny_patterns", "is empty; destructive commands rely on the allow-list only"))
    allow = sec.get("allow")
    if isinstance(allow, list) and _TYPE_CHECKS["argv_lists"][0](allow):
        seen: set[tuple[str, ...]] = set()
        for i, entry in enumerate(allow):
            if tuple(entry) in seen:
                issues.append(Issue(WARNING, f"guard.allow.{i}", f"duplicate entry {preview(entry)}"))
            seen.add(tuple(entry))
            blocked = [rx.pattern for rx in deny if rx.search(" ".join(entry))]
            if blocked:
                issues.append(Issue(WARNING, f"guard.allow.{i}",
                                    f"{preview(entry)} is always blocked by deny pattern(s) {blocked}"))
        if not allow:
            issues.append(Issue(WARNING, "guard.allow", "is empty; the guard will refuse every command"))
    return issues, deny


def _guard_allows(argv: list[str], allow: Any, deny: list[re.Pattern[str]]) -> str | None:
    """Why the guard's static rules would refuse ``argv`` (None when they allow it)."""
    joined = " ".join(argv)
    hit = [rx.pattern for rx in deny if rx.search(joined)]
    if hit:
        return f"matches deny pattern(s) {hit}"
    prog = "python" if _PYTHON_NAME_RE.match(argv[0].rsplit("/", 1)[-1]) else argv[0]
    norm = [prog, *argv[1:]]
    entries = allow if isinstance(allow, list) else []
    if not any(isinstance(e, list) and e and norm[: len(e)] == e for e in entries):
        return f"{prog!r} does not start with any guard.allow entry"
    return None


def _check_act(sec: dict[str, Any], guard: dict[str, Any], deny: list[re.Pattern[str]]) -> list[Issue]:
    issues: list[Issue] = []
    prefix = sec.get("work_branch_prefix")
    if isinstance(prefix, str) and (prefix.startswith(("-", "/", ".")) or _BAD_REF_RE.search(prefix)):
        issues.append(Issue(ERROR, "act.work_branch_prefix", f"{preview(prefix)} is not a valid git branch prefix"))
    cmd = sec.get("test_command")
    if isinstance(cmd, list) and cmd and all(isinstance(a, str) for a in cmd):
        why = _guard_allows(cmd, guard.get("allow"), deny)
        if why:
            issues.append(Issue(WARNING, "act.test_command", f"the guard would refuse the test command: {why}"))
    return issues


def _check_baseline_window(sec: dict[str, Any]) -> list[Issue]:
    window, overhead = sec.get("context_window"), sec.get("prompt_overhead_tokens")
    if _is_number(window) and _is_number(overhead) and overhead >= window:
        return [Issue(ERROR, "baseline.prompt_overhead_tokens", "must be smaller than baseline.context_window")]
    return []


def _check_features(value: Any, known: list[str] | None) -> list[Issue]:
    if not isinstance(value, dict):
        return [Issue(ERROR, "features", f"must be an object of feature sections, got {type(value).__name__}")]
    issues: list[Issue] = []
    for name, sec in value.items():
        if not isinstance(sec, dict):
            issues.append(Issue(ERROR, f"features.{name}", f"must be an object, got {type(sec).__name__}"))
        elif known is not None and name not in known:
            issues.append(Issue(WARNING, f"features.{name}", f"no loaded feature has this name{_suggest(name, known)}"))
    return issues


def _check_section(name: str, sec: dict[str, Any]) -> list[Issue]:
    fields = SCHEMA[name]
    issues: list[Issue] = []
    for key, value in sec.items():
        dotted = f"{name}.{key}"
        if key in fields:
            issues += check_field(dotted, value, fields[key])
        else:
            issues.append(Issue(WARNING, dotted, f"unknown key{_suggest(key, list(fields))}; it is ignored"))
    return issues


def validate(cfg: dict[str, Any], feature_names: list[str] | None = None) -> list[Issue]:
    """All problems found in ``cfg``; ``feature_names`` (when known) checks ``features.*`` names."""
    issues: list[Issue] = []
    sections: dict[str, dict[str, Any]] = {}
    known_sections = [*SCHEMA, *FREE_SECTIONS]
    for name, sec in cfg.items():
        if name == "features":
            issues += _check_features(sec, feature_names)
        elif name not in SCHEMA:
            issues.append(Issue(WARNING, name, f"unknown section{_suggest(name, known_sections)}; it is ignored"))
        elif not isinstance(sec, dict):
            issues.append(Issue(ERROR, name, f"must be an object, got {type(sec).__name__}"))
        else:
            sections[name] = sec
            issues += _check_section(name, sec)
    guard_issues, deny = _check_guard(sections.get("guard", {}))
    issues += _check_sie(sections.get("sie", {})) + _check_index(sections.get("index", {})) + guard_issues
    issues += _check_act(sections.get("act", {}), sections.get("guard", {}), deny)
    issues += _check_baseline_window(sections.get("baseline", {}))
    return issues
