"""Risk classification of confirmed call sites and risk-ordered batching.

``classify_sites`` asks SIE (GLiClass zero-shot, via ``SIE.classify``) to label
each site's compact description as a low / medium / high risk change and to
attach multi-label tags (config ``risk.tags``). Deterministic keyword signals
from the path, enclosing symbol, snippet and extracted facts are applied on top:
a keyword can only *raise* the level, never lower it. When SIE is offline (or a
live call fails) the same keyword signals drive an offline heuristic, recorded
as ``risk_source="offline-heuristic"``; live results are ``"sie-classify"``.

``make_batches`` orders sites low -> medium -> high, keeps each file's sites
together, caps batches at ``act.batch_size`` and puts every high-risk site in a
batch of its own, so a failing risky edit is rolled back in isolation.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import Batch, RiskLevel, Site

LEVELS: tuple[RiskLevel, ...] = ("low", "medium", "high")
_RANK: dict[str, int] = {lvl: i for i, lvl in enumerate(LEVELS)}

# Zero-shot label text -> risk level. Descriptive labels classify far better
# with GLiClass than the bare words "low"/"medium"/"high".
DEFAULT_LEVEL_LABELS: dict[str, RiskLevel] = {
    "low risk mechanical change": "low",
    "medium risk behaviour change": "medium",
    "high risk security or money path": "high",
}

# Severity used for ``risk_score`` (0..1) and the minimum score each final level implies.
_SEVERITY: dict[str, float] = {"low": 0.0, "medium": 0.5, "high": 1.0}
_LEVEL_FLOOR: dict[str, float] = {"low": 0.0, "medium": 0.5, "high": 0.85}
_OFFLINE_BASE_SCORE = 0.2

DEFAULT_TAG_THRESHOLD = 0.5
DEFAULT_CLASSIFY_BATCH = 64

_INSTRUCTION_RISK = (
    "How risky is it to migrate this code site to the new API? "
    "Mechanical renames are low risk, changed runtime behaviour is medium risk, "
    "authentication, secrets, cryptography or money handling is high risk."
)
_INSTRUCTION_TAGS = "Which areas does this code site touch?"


class Classifier(Protocol):
    """The slice of ``ariadne.core.sie.SIE`` this module uses."""

    mode: str

    def classify(
        self, texts: list[str], labels: list[str], *, instruction: str | None = None, multi_label: bool = False
    ) -> list[dict[str, float]]: ...


@dataclass(frozen=True)
class _Signal:
    name: str
    pattern: re.Pattern[str]
    level: RiskLevel
    tags: tuple[str, ...]


def _sig(name: str, regex: str, level: RiskLevel, *tags: str) -> _Signal:
    return _Signal(name, re.compile(regex, re.IGNORECASE), level, tags)


# Deterministic signals over path + symbol + snippet + facts. Regexes avoid the
# obvious false friends (author, tokenize, upstream).
SIGNALS: tuple[_Signal, ...] = (
    _sig("auth", r"auth(?!or)", "high", "touches-auth"),
    _sig("token", r"token(?!i[sz])", "high", "touches-auth"),
    _sig("password", r"passw(or)?d|passwd", "high", "touches-auth"),
    _sig("secret", r"secret|credential", "high", "touches-auth"),
    _sig("crypto", r"crypt|hmac|signature", "high", "touches-auth"),
    _sig("cookie", r"cookie", "high", "touches-auth"),
    _sig("verify=False", r"verify\s*=\s*False", "high", "touches-auth"),
    _sig("payment", r"payment|\bpay_|charge", "high", "touches-money"),
    _sig("billing", r"billing", "high", "touches-money"),
    _sig("invoice", r"invoice", "high", "touches-money"),
    _sig("money", r"money|currency|amount", "high", "touches-money"),
    _sig("price", r"pric(e|ing)", "high", "touches-money"),
    _sig("session", r"session", "medium", "touches-auth"),
    _sig("timeout", r"timeout", "medium", "touches-io"),
    _sig("retry", r"retr(y|ies)|backoff", "medium", "touches-io"),
    _sig("stream", r"(?<![a-z])stream|iter_content|iter_lines", "medium", "touches-io"),
    _sig("async", r"\basync|await\b|asyncio", "medium"),
    _sig("exception-handling", r"\bexcept\b|exceptions\.|raise_for_status", "medium"),
)

_TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
_IO_HINT = re.compile(r"\b(requests|httpx|urllib\d?|aiohttp|http|session|client)\.\w+\(|\bopen\(|socket", re.IGNORECASE)


def _symbol_of(site: Site) -> str:
    """Enclosing symbol from the chunk id ``f"{path}::{symbol}::{start_line}"``."""
    parts = site.chunk_id.split("::")
    return parts[1] if len(parts) >= 3 else "<module>"


def _facts_text(facts: dict[str, Any]) -> str:
    keep = ("api", "call", "args", "context")
    bits = []
    for k in keep:
        v = facts.get(k)
        if v in (None, "", []):
            continue
        bits.append(f"{k}={', '.join(map(str, v)) if isinstance(v, list) else v}")
    return "; ".join(bits)


def describe_site(site: Site, max_snippet_chars: int = 600) -> str:
    """Compact natural-language description fed to the zero-shot classifier."""
    lines = [
        f"file: {site.path}",
        f"in: {_symbol_of(site)}",
        f"code: {site.snippet.strip()[:max_snippet_chars]}",
    ]
    facts = _facts_text(site.facts)
    if facts:
        lines.append(f"facts: {facts}")
    return "\n".join(lines)


def keyword_signals(site: Site) -> tuple[RiskLevel, list[str], list[str]]:
    """Deterministic signals: (strongest level, tags, matched signal names)."""
    haystack = "\n".join((site.path, _symbol_of(site), site.snippet, _facts_text(site.facts)))
    level: RiskLevel = "low"
    tags: list[str] = []
    hits: list[str] = []
    for s in SIGNALS:
        if s.pattern.search(haystack):
            hits.append(s.name)
            if _RANK[s.level] > _RANK[level]:
                level = s.level
            tags.extend(t for t in s.tags if t not in tags)
    if _TEST_PATH.search(site.path):
        tags.append("touches-tests")
    if _IO_HINT.search(site.snippet) and "touches-io" not in tags:
        tags.append("touches-io")
    return level, tags, hits


def _tag_label(tag: str) -> str:
    return tag.replace("-", " ").replace("_", " ")


def _normalise(probs: dict[str, float]) -> dict[str, float]:
    total = sum(max(p, 0.0) for p in probs.values())
    if total <= 0:
        return {k: 1.0 / len(probs) for k in probs} if probs else {}
    return {k: max(p, 0.0) / total for k, p in probs.items()}


def _chunks(items: list[str], n: int) -> list[list[str]]:
    return [items[i : i + n] for i in range(0, len(items), n)]


def _classify_fallbacks(sie: Classifier) -> int:
    """How many ``classify`` calls the gateway has answered from its offline fallback so far.

    ``SIE.classify`` silently degrades to the offline keyword prior when a live
    call fails; those answers must not be reported as ``sie-classify``.
    """
    usage = getattr(sie, "usage", None)
    if not callable(usage):
        return 0
    cap = usage().get("classify", {})
    return int(cap.get("offline_calls", 0)) + int(cap.get("fallbacks", 0))


def _live_classify(
    texts: list[str], sie: Classifier, level_labels: dict[str, RiskLevel], tag_labels: dict[str, str], batch: int
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    risk_out: list[dict[str, float]] = []
    tag_out: list[dict[str, float]] = []
    for part in _chunks(texts, batch):
        r = sie.classify(part, list(level_labels), instruction=_INSTRUCTION_RISK, multi_label=False)
        if len(r) != len(part):
            raise RuntimeError(f"SIE classify returned {len(r)} results for {len(part)} texts")
        risk_out.extend(r)
        if tag_labels:
            t = sie.classify(part, list(tag_labels), instruction=_INSTRUCTION_TAGS, multi_label=True)
            if len(t) != len(part):
                raise RuntimeError(f"SIE classify (tags) returned {len(t)} results for {len(part)} texts")
            tag_out.extend(t)
        else:
            tag_out.extend({} for _ in part)
    return risk_out, tag_out


def classify_sites(sites: list[Site], sie: Classifier | None, cfg: dict, log: EventLog = NULL_LOG) -> list[Site]:
    """Fill ``risk``, ``risk_score``, ``tags`` and ``risk_source`` on every site (in place) and return them.

    Live SIE: level = argmax of the zero-shot risk labels, tags = multi-label
    scores >= ``risk.tag_threshold``. Offline or on SIE failure: keyword
    heuristic. In both modes keyword signals may only raise the level.
    Evidence (model probabilities, signal hits) goes to ``site.facts["risk_evidence"]``.
    """
    if not sites:
        return sites
    rcfg = cfg.get("risk", {})
    allowed_tags: list[str] = list(rcfg.get("tags", []))
    level_labels: dict[str, RiskLevel] = dict(rcfg.get("level_labels", DEFAULT_LEVEL_LABELS))
    bad = sorted({v for v in level_labels.values() if v not in _RANK})
    if bad:
        raise ValueError(f"risk.level_labels maps to unknown levels {bad}; expected {list(LEVELS)}")
    tag_threshold = float(rcfg.get("tag_threshold", DEFAULT_TAG_THRESHOLD))
    batch = max(1, int(rcfg.get("classify_batch", DEFAULT_CLASSIFY_BATCH)))
    tag_labels = {_tag_label(t): t for t in allowed_tags}

    texts = [describe_site(s) for s in sites]
    started = time.perf_counter()
    risk_probs: list[dict[str, float]] | None = None
    tag_probs: list[dict[str, float]] | None = None
    error = ""
    if sie is not None and getattr(sie, "mode", "offline") == "live":
        try:
            before = _classify_fallbacks(sie)
            risk_probs, tag_probs = _live_classify(texts, sie, level_labels, tag_labels, batch)
            if _classify_fallbacks(sie) != before:
                raise RuntimeError("SIE classify fell back to its offline keyword prior during this run")
        except Exception as exc:  # live SIE failure must not stop the run; fall back, and say so
            error = f"{type(exc).__name__}: {exc}"
            log.event("risk.classify.error", error=error[:500], fallback="offline-heuristic")
            risk_probs = tag_probs = None
    source = "sie-classify" if risk_probs is not None else "offline-heuristic"

    raised = 0
    for i, site in enumerate(sites):
        kw_level, kw_tags, hits = keyword_signals(site)
        evidence: dict[str, Any] = {"signals": hits, "signal_level": kw_level}
        if risk_probs is not None and tag_probs is not None:
            by_level: dict[str, float] = {lvl: 0.0 for lvl in LEVELS}
            for label, p in risk_probs[i].items():
                lvl = level_labels.get(label)
                if lvl is not None:
                    by_level[lvl] += float(p)
            probs = _normalise(by_level)
            model_level: RiskLevel = max(LEVELS, key=lambda lv: (probs[lv], _RANK[lv]))
            score = sum(_SEVERITY[lv] * probs[lv] for lv in LEVELS)
            model_tags = [
                tag_labels[label] for label, p in tag_probs[i].items() if label in tag_labels and p >= tag_threshold
            ]
            evidence["model_probs"] = {lv: round(probs[lv], 4) for lv in LEVELS}
            evidence["model_level"] = model_level
            evidence["model_tags"] = model_tags
        else:
            model_level = "low"
            score = _OFFLINE_BASE_SCORE
            model_tags = []

        level: RiskLevel = kw_level if _RANK[kw_level] > _RANK[model_level] else model_level
        if level != model_level:
            raised += 1
            evidence["raised_by_signals"] = True
        # Which part fixed the final level: the model, or keyword signals that raised it.
        evidence["decided_by"] = ("keyword-signals" if level != model_level else
                                  "model" if risk_probs is not None else "offline-heuristic")
        score = max(score, _LEVEL_FLOOR[level])

        tags: list[str] = []
        for t in [*model_tags, *kw_tags]:
            if t in allowed_tags and t not in tags:
                tags.append(t)
        sensitive = {"touches-auth", "touches-money"} & set(tags)
        if level == "low" and "pure-refactor" in allowed_tags and not sensitive:
            if "pure-refactor" not in tags:
                tags.append("pure-refactor")
        elif level != "low" and "pure-refactor" in tags:
            tags.remove("pure-refactor")

        site.risk = level
        site.risk_score = round(min(max(score, 0.0), 1.0), 4)
        site.tags = tags
        site.risk_source = source
        site.facts["risk_evidence"] = evidence

    counts = {lv: sum(1 for s in sites if s.risk == lv) for lv in LEVELS}
    log.event(
        "risk.classify",
        mode="live" if source == "sie-classify" else "offline",
        source=source,
        n_sites=len(sites),
        counts=counts,
        raised_by_signals=raised,
        labels=list(level_labels),
        tags=allowed_tags,
        ms=round((time.perf_counter() - started) * 1000, 1),
        **({"fallback_reason": error[:500]} if error else {}),
    )
    return sites


def make_batches(sites: list[Site], cfg: dict) -> list[Batch]:
    """Risk-ordered batches: low, then medium, then high.

    Within a level sites are sorted by (path, line); a file's sites stay
    together and consecutive files are packed into one batch until
    ``act.batch_size`` is reached (a file with more sites than that is split).
    Every high-risk site gets its own batch. Skipped sites are not batched.
    Ids are stable for the same input: b01, b02, ...
    """
    size = int(cfg.get("act", {}).get("batch_size", 5))
    if size < 1:
        raise ValueError(f"act.batch_size must be >= 1, got {size}")
    unknown = sorted({s.risk for s in sites if s.risk not in _RANK})
    if unknown:
        raise ValueError(f"sites carry unknown risk levels {unknown}; run classify_sites first")

    groups: list[tuple[RiskLevel, list[str]]] = []
    for level in LEVELS:
        level_sites = sorted(
            (s for s in sites if s.risk == level and s.status != "skipped"), key=lambda s: (s.path, s.line, s.id)
        )
        if level == "high":
            groups.extend((level, [s.id]) for s in level_sites)
            continue
        by_file: dict[str, list[str]] = {}
        for s in level_sites:
            by_file.setdefault(s.path, []).append(s.id)
        current: list[str] = []
        for ids in by_file.values():
            if current and len(current) + len(ids) > size:
                groups.append((level, current))
                current = []
            for start in range(0, len(ids), size):
                piece = ids[start : start + size]
                if len(piece) == size:
                    groups.append((level, piece))
                else:
                    current.extend(piece)
        if current:
            groups.append((level, current))

    return [Batch(id=f"b{i:02d}", risk=level, site_ids=ids) for i, (level, ids) in enumerate(groups, start=1)]
