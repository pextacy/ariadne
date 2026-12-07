"""Shared data contract for every Ariadne stage.

Every module passes these dataclasses between stages. Change a field here only
together with every producer and consumer. All types are JSON-serialisable via
``to_dict``; ``from_dict`` reverses it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

RiskLevel = Literal["low", "medium", "high"]
SiteStatus = Literal["pending", "applied", "rolled_back", "skipped", "failed"]


class _Serde:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, d: dict[str, Any]):
        names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Chunk(_Serde):
    """One symbol-level piece of a source file (function, class, module-level block, config)."""
    id: str                 # stable: f"{path}::{symbol}::{start_line}"
    path: str               # repo-relative, posix separators
    language: str           # "python", "json", "toml", "yaml", "ini", "text"
    kind: str               # "function" | "method" | "class" | "module" | "import_block" | "config"
    symbol: str             # qualified name, e.g. "Client.get"; "<module>" for module-level
    start_line: int         # 1-based inclusive
    end_line: int           # 1-based inclusive
    text: str
    imports: list[str] = field(default_factory=list)   # module names imported in this file


@dataclass
class MigrationSpec(_Serde):
    """What the owner asked for, e.g. requests -> httpx."""
    id: str                         # short slug, e.g. "requests-to-httpx"
    title: str
    description: str                # free text from the owner
    source_api: list[str]           # symbols/modules being replaced, e.g. ["requests.get", "requests.Session"]
    target_api: list[str]           # replacements, e.g. ["httpx.get", "httpx.Client"]
    rules: list[dict[str, Any]] = field(default_factory=list)  # optional mechanical rewrite hints {"match": ..., "replace": ..., "note": ...}
    queries: list[str] = field(default_factory=list)            # retrieval queries (planner may add more)


@dataclass
class Candidate(_Serde):
    """A chunk retrieved as possibly affected."""
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: float | None = None
    matched_queries: list[str] = field(default_factory=list)


@dataclass
class Site(_Serde):
    """A confirmed call site that must change."""
    id: str                         # f"{chunk_id}#{line}"
    chunk_id: str
    path: str
    line: int                       # 1-based line of the call/usage
    snippet: str                    # the line(s) of code
    facts: dict[str, Any] = field(default_factory=dict)  # SIE extract output: uses_deprecated, api, args, context...
    confirmed_by: list[str] = field(default_factory=list)  # e.g. ["sie-extract", "ast"]
    risk: RiskLevel = "medium"
    risk_score: float = 0.0
    tags: list[str] = field(default_factory=list)          # touches-auth / touches-money / pure-refactor ...
    risk_source: str = ""                                  # "sie-classify" | "offline-heuristic"
    status: SiteStatus = "pending"
    skip_reason: str = ""


@dataclass
class Edit(_Serde):
    """A concrete text replacement in one file."""
    path: str
    start_line: int                 # 1-based inclusive, in the file as it is before the batch
    end_line: int
    old_text: str                   # must equal the file's current lines start..end exactly
    new_text: str
    site_ids: list[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class Batch(_Serde):
    id: str                         # "b01", "b02"...
    risk: RiskLevel
    site_ids: list[str]
    edits: list[Edit] = field(default_factory=list)
    status: Literal["pending", "kept", "rolled_back", "skipped"] = "pending"
    test_result: dict[str, Any] = field(default_factory=dict)  # {"passed": bool, "returncode": int, "duration_s": float, "summary": str}
    notes: str = ""


@dataclass
class Plan(_Serde):
    spec: MigrationSpec
    batches: list[Batch]
    planner: str                    # "claude-opus-5-5" or "offline-rules"
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Plan":
        return cls(
            spec=MigrationSpec.from_dict(d["spec"]),
            batches=[Batch(**{**b, "edits": [Edit.from_dict(e) for e in b.get("edits", [])]}) for b in d["batches"]],
            planner=d.get("planner", ""),
            notes=d.get("notes", ""),
        )


@dataclass
class GuardDecision(_Serde):
    allowed: bool
    subject: str                    # the command (joined) or message text, truncated to 500 chars
    kind: Literal["command", "message", "edit"]
    reasons: list[str] = field(default_factory=list)
    policy: str = ""                # "allow-list" | "deny-pattern" | "sie-guard" | "offline"
    model_score: float | None = None
