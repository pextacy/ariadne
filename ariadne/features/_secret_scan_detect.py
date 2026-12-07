"""Secret detectors for ``scan-secrets``: span finding, de-duplication, masking, fingerprints.

``detect(text)`` combines ``ariadne.guard.policy.find_secrets`` with extra detectors and
returns non-overlapping :class:`Span` objects (offsets into ``text``). Nothing in this module
ever returns or formats a secret value in clear text: callers get a masked form and a
sha256 fingerprint.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

# Kinds from find_secrets that are inferred from context rather than a known token format.
GENERIC_KINDS = frozenset({"high-entropy-assignment", "bearer-token", "environment-secret-value"})

_SECRET_NAME = r"[A-Za-z0-9_.-]*(?:api[_-]?key|secret|token|passw(?:or)?d|pwd|credential|private[_-]?key|auth(?!or))[A-Za-z0-9_.-]*"

# (kind, pattern, capture group holding the secret; 0 = whole match)
_EXTRA_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA|ANVA|AIPA)[0-9A-Z]{16}\b"), 0),
    ("aws-secret-access-key", re.compile(
        r"(?i)aws_?secret_?(?:access_?)?key[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])"), 1),
    ("slack-token", re.compile(r"\bxox(?:[abposr]|e(?:\.xox[a-z])?)-[A-Za-z0-9-]{10,}"), 0),
    ("slack-webhook-url", re.compile(
        r"https://hooks\.slack\.com/(?:services|workflows)/[A-Za-z0-9]+/[A-Za-z0-9]+/[A-Za-z0-9]+"), 0),
    ("private-key-block", re.compile(
        r"-----BEGIN ([A-Z0-9 ]*)PRIVATE KEY((?: BLOCK)?)-----[\s\S]{0,16384}?-----END \1PRIVATE KEY\2-----"), 0),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{10,}"), 0),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), 0),
    ("stripe-key", re.compile(r"\b[rs]k_(?:live|test)_[0-9A-Za-z]{20,}\b"), 0),
    ("npm-token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"), 0),
    ("url-credentials", re.compile(r"(?i)\b[a-z][a-z0-9+.-]{1,15}://[^\s:/@\"'<>]+:([^\s/@\"'<>]+)@[A-Za-z0-9.-]+"), 1),
    # Quoted keys (JSON/YAML/dict literals), which policy's bare ``name=value`` form misses.
    ("high-entropy-assignment", re.compile(
        rf"(?i)[\"']({_SECRET_NAME})[\"']\s*[:=]\s*[\"']([^\s\"']{{12,}})[\"']"), 2),
]

_URL_PLACEHOLDER_RE = re.compile(r"(?i)^(\*+|x+|\.+|<[^>]*>|\$\{?[A-Za-z_]+\}?|%[0-9a-f]{2}.*|"
                                 r"pass(word)?|pwd|secret|changeme|redacted|\[redacted\])$")
_VALUE_CHARS_RE = re.compile(r"^[A-Za-z0-9+/=_~.-]+$")
_DOTTED_RE = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$")
_PLACEHOLDER_RE = re.compile(r"(?i)^(x+|\*+|\.+|<[^>]*>|\$\{?[A-Za-z_]+\}?|your[_-].*|changeme|redacted|example.*|none|null)$")
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_ENTROPY_MIN = 3.5
_PUBLIC_PREFIX_RE = re.compile(
    r"^(sk-ant-|sk-proj-|sk-|AKIA|ASIA|AGPA|AIDA|AROA|ANPA|ANVA|AIPA|gh[pousr]_|github_pat_|xox[a-z](?:\.xox[a-z])?-|"
    r"eyJ|AIza|[rs]k_(?:live|test)_|npm_|https://hooks\.slack\.com/|-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----)")
MASK = "********"


@dataclass(frozen=True)
class Span:
    kind: str
    start: int
    end: int


def entropy(s: str) -> float:
    """Shannon entropy in bits per character."""
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


def _generic_value_ok(value: str) -> bool:
    """A quoted assignment value worth reporting: an opaque, mixed, high-entropy token."""
    return (
        not _PLACEHOLDER_RE.match(value)
        and bool(_VALUE_CHARS_RE.match(value))
        and not _DOTTED_RE.match(value)
        and not (_HEX_RE.match(value) and len(value) in (32, 40, 64))  # md5/sha1/sha256 digests
        and any(c.isdigit() for c in value)
        and any(c.isalpha() for c in value)
        and entropy(value) >= _ENTROPY_MIN
    )


def _extra_spans(text: str) -> list[Span]:
    spans: list[Span] = []
    for kind, pat, group in _EXTRA_PATTERNS:
        for m in pat.finditer(text):
            value = m.group(group)
            if kind == "url-credentials" and _URL_PLACEHOLDER_RE.match(value):
                continue
            if kind == "high-entropy-assignment" and not _generic_value_ok(value):
                continue
            spans.append(Span(kind, m.start(group), m.end(group)))
    return spans


def _dedupe(spans: list[Span]) -> list[Span]:
    """Keep one span per overlapping cluster: a specific kind beats a generic one, then longest."""
    ranked = sorted(spans, key=lambda s: (s.kind in GENERIC_KINDS, -(s.end - s.start), s.start))
    kept: list[Span] = []
    for span in ranked:
        if all(span.end <= k.start or span.start >= k.end for k in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: (s.start, s.kind))


def detect(text: str, *, disabled: frozenset[str] = frozenset()) -> list[Span]:
    """All secret spans in ``text`` (policy detectors + extras), overlap-free, in text order."""
    from ariadne.guard.policy import find_secrets

    spans = [Span(k, s, e) for k, s, e in find_secrets(text)] + _extra_spans(text)
    return _dedupe([s for s in spans if s.kind not in disabled and s.end > s.start])


def fingerprint(value: str) -> str:
    """Stable baseline key of a secret: sha256 of its exact value (hex)."""
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


def mask(value: str) -> str:
    """Masked form: only a public, non-secret type prefix (``ghp_``, ``AKIA``...) is kept."""
    m = _PUBLIC_PREFIX_RE.match(value)
    prefix = m.group(0) if m and len(value) > len(m.group(0)) + 8 else ""
    return prefix + MASK


def redact_spans(line: str, spans: list[tuple[int, int]]) -> str:
    """``line`` with each ``(start, end)`` range replaced by ``[REDACTED]``."""
    out: list[str] = []
    pos = 0
    for start, end in sorted(spans):
        if end <= pos:
            continue
        out.append(line[pos:max(start, pos)])
        out.append("[REDACTED]")
        pos = end
    out.append(line[pos:])
    return "".join(out)
