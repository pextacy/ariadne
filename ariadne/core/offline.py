"""Deterministic local fallbacks for every SIE capability.

Used by :class:`ariadne.core.sie.SIE` when no SIE server is reachable. Nothing
here is a model: these are hashing, lexical and rule-based approximations, and
every call that uses them is logged with ``mode="offline"``.

All functions are pure and stable across processes (hashing uses blake2b, never
Python's randomised ``hash``), so offline indexes can be persisted and reloaded.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

import numpy as np

DENSE_DIM = 512
SPARSE_SPACE = 2**31 - 1
BM25_K1 = 1.2
BM25_B = 0.75
BM25_AVG_LEN = 120.0

MODEL_NAMES = {
    "dense": "offline-hash-512",
    "sparse": "offline-bm25-hash",
    "rerank": "offline-lexical-overlap",
    "extract": "offline-regex",
    "classify": "offline-keyword-prior",
    "guard": "offline-rules",
}

# Tokenisation

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*|\d+(?:\.\d+)*")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STOP = frozenset(
    "a an the of to in on for and or is are be by with as at it this that from self cls "
    "return def class if else elif not none true false".split()
)


def _split_identifier(ident: str) -> list[str]:
    parts: list[str] = []
    for dotted in ident.split("."):
        for snake in dotted.split("_"):
            if snake:
                parts.extend(p.lower() for p in _CAMEL_RE.findall(snake))
    return parts


def tokenize(text: str) -> list[str]:
    """Code-aware tokens: whole identifiers (lower-cased, dotted kept) plus their
    snake_case / CamelCase / dot sub-parts. Stop words are dropped from sub-parts only."""
    out: list[str] = []
    for m in _IDENT_RE.finditer(text):
        ident = m.group(0)
        whole = ident.lower()
        out.append(whole)
        parts = _split_identifier(ident)
        if len(parts) > 1 or (parts and parts[0] != whole):
            out.extend(p for p in parts if p not in _STOP and p != whole)
        if "." in ident:
            segs = whole.split(".")
            out.extend(".".join(segs[i : i + 2]) for i in range(len(segs) - 1) if len(segs) > 2)
    return out


def _stable_hash(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


# encode


def _dense(tokens: list[str]) -> np.ndarray:
    vec = np.zeros(DENSE_DIM, dtype=np.float32)
    if not tokens:
        return vec
    for tok, tf in Counter(tokens).items():
        h = _stable_hash("d:" + tok)
        sign = 1.0 if (h >> 63) & 1 else -1.0
        # dotted / long identifiers are more specific than short sub-words
        w = (1.0 + math.log(tf)) * (1.5 if "." in tok or "_" in tok else 1.0)
        vec[h % DENSE_DIM] += sign * w
        # second hash halves the collision damage
        h2 = _stable_hash("d2:" + tok)
        vec[h2 % DENSE_DIM] += (1.0 if h2 & 1 else -1.0) * w * 0.5
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def _sparse(tokens: list[str], is_query: bool) -> dict[int, float]:
    if not tokens:
        return {}
    counts = Counter(tokens)
    out: dict[int, float] = {}
    if is_query:
        for tok in counts:
            idx = _stable_hash("s:" + tok) % SPARSE_SPACE
            out[idx] = out.get(idx, 0.0) + 1.0
        return out
    length_norm = 1.0 - BM25_B + BM25_B * (len(tokens) / BM25_AVG_LEN)
    for tok, tf in counts.items():
        idx = _stable_hash("s:" + tok) % SPARSE_SPACE
        out[idx] = out.get(idx, 0.0) + tf * (BM25_K1 + 1.0) / (tf + BM25_K1 * length_norm)
    return out


def encode(texts: list[str], *, is_query: bool, kinds: tuple[str, ...] | list[str] = ("dense", "sparse")) -> list[dict]:
    """Hashed-feature dense vectors (dim 512, L2-normalised) and BM25-saturated sparse
    term weights keyed by a stable 31-bit token hash. Queries get binary term weights."""
    unknown = set(kinds) - {"dense", "sparse"}
    if unknown:
        raise ValueError(f"unsupported encode kinds: {sorted(unknown)}")
    results: list[dict] = []
    for text in texts:
        toks = tokenize(text)
        r: dict[str, Any] = {}
        if "dense" in kinds:
            r["dense"] = _dense(toks)
        if "sparse" in kinds:
            r["sparse"] = _sparse(toks, is_query)
        results.append(r)
    return results


# score (rerank)


def _token_weight(tok: str) -> float:
    if "." in tok:
        return 3.0
    if "_" in tok or len(tok) >= 8:
        return 2.0
    return 1.0 if len(tok) > 2 else 0.4


def score(query: str, texts: list[str]) -> list[float]:
    """Weighted lexical coverage of query tokens in each text, plus a bonus for
    verbatim query identifiers, squashed with tanh into 0..1 (0 = no overlap)."""
    q_tokens = [t for t in dict.fromkeys(tokenize(query)) if t not in _STOP]
    if not q_tokens:
        return [0.0 for _ in texts]
    total = sum(_token_weight(t) for t in q_tokens)
    phrases = [t for t in q_tokens if "." in t or "_" in t]
    out: list[float] = []
    for text in texts:
        doc = set(tokenize(text))
        covered = sum(_token_weight(t) for t in q_tokens if t in doc) / total
        lowered = text.lower()
        phrase_hit = sum(1 for p in phrases if p in lowered) / len(phrases) if phrases else 0.0
        raw = covered + 0.5 * phrase_hit
        out.append(round(float(math.tanh(2.0 * raw) / math.tanh(3.0)), 6) if raw > 0 else 0.0)
    return [min(1.0, s) for s in out]


# extract

_JSON_DEFAULTS: dict[str, Any] = {
    "boolean": False,
    "integer": 0,
    "number": 0.0,
    "string": "",
    "array": [],
    "object": {},
    "null": None,
}
_TARGET_RE = re.compile(r"`([^`]+)`|\"([^\"]+)\"|'([^']+)'|([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)")
_CALL_RE = re.compile(r"(?<!def )(?<!class )(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*\(")
_GENERIC_KEY_WORDS = frozenset({"uses", "use", "is", "has", "hint", "the", "of", "value", "name"})


def schema_properties(output_schema: dict) -> dict[str, dict]:
    """Normalise a JSON schema (``{"properties": ...}``) or a flat ``{key: type|schema}``
    mapping into ``{key: {"type": ..., ...}}``."""
    props = output_schema.get("properties", output_schema) if isinstance(output_schema, dict) else {}
    out: dict[str, dict] = {}
    for key, spec in props.items():
        if isinstance(spec, str):
            out[key] = {"type": spec}
        elif isinstance(spec, dict):
            out[key] = spec
        else:
            out[key] = {"type": "string"}
    return out


def json_type(spec: dict) -> str:
    """The property's JSON type ("string" when absent or unknown; first non-null of a type list)."""
    t = spec.get("type", "string")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "null")
    return t if t in _JSON_DEFAULTS else "string"


def default_for(spec: dict) -> Any:
    """Schema ``default`` if given, else the empty value of the property's JSON type."""
    if "default" in spec:
        return spec["default"]
    value = _JSON_DEFAULTS[json_type(spec)]
    return list(value) if isinstance(value, list) else dict(value) if isinstance(value, dict) else value


def fill_defaults(data: dict | None, output_schema: dict | None) -> dict:
    """Return ``data`` with every schema key present (missing keys get type defaults)."""
    data = dict(data or {})
    if output_schema:
        for key, spec in schema_properties(output_schema).items():
            if key not in data or (data[key] is None and json_type(spec) != "null"):
                data[key] = default_for(spec)
    return data


def _targets(instruction: str | None) -> list[str]:
    """Quoted names and dotted identifiers mentioned in the instruction."""
    if not instruction:
        return []
    found: list[str] = []
    for m in _TARGET_RE.finditer(instruction):
        t = next(g for g in m.groups() if g)
        if t not in found:
            found.append(t)
    return found


def _split_args(arg_text: str) -> list[str]:
    args, depth, cur = [], 0, []
    for ch in arg_text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                break
            depth -= 1
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return [a for a in args if a]


def _first_hit(text: str, targets: list[str]) -> tuple[str, int] | None:
    """(target, char offset) of the earliest occurrence of any target in text."""
    best: tuple[str, int] | None = None
    for t in targets:
        m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(t) + r"(?![A-Za-z0-9_])", text)
        if m and (best is None or m.start() < best[1]):
            best = (t, m.start())
    return best


def _key_value(text: str, key: str) -> str | None:
    m = re.search(rf"(?i)\b{re.escape(key)}\b\s*[:=]\s*(\"[^\"]*\"|'[^']*'|[^\s,)#]+)", text)
    return m.group(1).strip("\"'") if m else None


def _extract_value(key: str, spec: dict, text: str, targets: list[str]) -> Any:
    jtype = json_type(spec)
    hit = _first_hit(text, targets) if targets else None
    first_call = _CALL_RE.search(text)
    key_words = [w for w in _split_identifier(key) if w not in _GENERIC_KEY_WORDS]
    line_of = (lambda pos: text.count("\n", 0, pos) + 1)
    # with explicit targets, only a target occurrence anchors positional facts
    anchor = hit[1] if hit else (None if targets else first_call.start() if first_call else None)

    if jtype == "boolean":
        if targets:
            return hit is not None
        kv = _key_value(text, key)
        if kv is not None:
            return kv.lower() in {"true", "1", "yes", "on"}
        lowered = text.lower()
        return bool(key_words) and all(w in lowered for w in key_words)

    if jtype in ("integer", "number"):
        if any(w in ("line", "lineno") for w in key_words) and anchor is not None:
            return line_of(anchor)
        kv = _key_value(text, key)
        if kv is not None:
            try:
                return int(kv) if jtype == "integer" else float(kv)
            except ValueError:
                pass
        return default_for(spec)

    if jtype == "array":
        if "arg" in key_words or "args" in key_words or "arguments" in key_words:
            if anchor is not None:
                paren = text.find("(", anchor)
                if paren != -1 and "\n" not in text[anchor:paren]:
                    return _split_args(text[paren + 1 :])
            return []
        if any(w in ("call", "calls", "api", "apis") for w in key_words):
            return list(dict.fromkeys(m.group(1) for m in _CALL_RE.finditer(text)))
        return default_for(spec)

    if jtype == "string":
        enum = spec.get("enum")
        if enum:
            lowered = text.lower()
            return next((e for e in enum if str(e).lower() in lowered), enum[0])
        if any(w in ("api", "symbol", "call", "function", "method") for w in key_words):
            if hit:
                if "call" in key_words:
                    m = _CALL_RE.match(text, hit[1])
                    return m.group(0) + _balanced_tail(text, m.end()) if m else hit[0]
                return hit[0]
            return first_call.group(1) if first_call and not targets else ""
        if any(w in ("context", "snippet", "line", "code") for w in key_words):
            if anchor is not None:
                start = text.rfind("\n", 0, anchor) + 1
                end = text.find("\n", anchor)
                return text[start : end if end != -1 else len(text)].strip()[:300]
            return "" if targets else next((ln.strip() for ln in text.splitlines() if ln.strip()), "")[:300]
        kv = _key_value(text, key)
        return kv if kv is not None else default_for(spec)

    return default_for(spec)


def _balanced_tail(text: str, pos: int) -> str:
    depth = 1
    for i in range(pos, min(len(text), pos + 400)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[pos : i + 1]
    return text[pos : min(len(text), pos + 400)].split("\n", 1)[0]


_LABEL_PATTERNS: list[tuple[tuple[str, ...], re.Pattern[str]]] = [
    (("import", "module", "package"), re.compile(r"^[ \t]*(?:from\s+[\w.]+\s+import\s+[^\n]+|import\s+[^\n]+)", re.M)),
    (("call", "function", "method", "api"), _CALL_RE),
    (("url", "endpoint", "link"), re.compile(r"https?://[^\s'\"<>)]+")),
    (("version",), re.compile(r"\bv?\d+\.\d+(?:\.\d+)?(?:[-.\w]*)?\b")),
    (("path", "file"), re.compile(r"(?:\.{0,2}/)?(?:[\w.-]+/)+[\w.-]+")),
    (("timeout", "number", "duration", "amount"), re.compile(r"\b\d+(?:\.\d+)?\b")),
]


def _entities(text: str, labels: list[str]) -> list[dict]:
    ents: list[dict] = []
    for label in labels:
        words = set(_split_identifier(label)) or {label.lower()}
        pattern = next((p for keys, p in _LABEL_PATTERNS if words & set(keys)), None)
        if pattern is None:
            pattern = re.compile(r"(?i)\b" + re.escape(label) + r"\b")
            conf = 0.6
        else:
            conf = 0.5
        for m in pattern.finditer(text):
            span = m.group(1) if pattern is _CALL_RE else m.group(0).strip()
            start = m.start(1) if pattern is _CALL_RE else m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
            ents.append({"text": span, "label": label, "score": conf, "start": start, "end": start + len(span)})
    ents.sort(key=lambda e: (e["start"], e["label"]))
    return ents


def extract(
    texts: list[str],
    *,
    output_schema: dict | None = None,
    labels: list[str] | None = None,
    instruction: str | None = None,
) -> list[dict]:
    """Regex/keyword extraction. ``data`` has exactly the schema's keys (type defaults when
    nothing is found); names quoted or dotted in ``instruction`` are treated as the targets."""
    targets = _targets(instruction)
    props = schema_properties(output_schema) if output_schema else {}
    out: list[dict] = []
    for text in texts:
        data = {k: _extract_value(k, spec, text, targets) for k, spec in props.items()}
        out.append({"data": data, "entities": _entities(text, labels or [])})
    return out


# classify

_LABEL_KEYWORDS: dict[str, set[str]] = {
    "touches-auth": {"auth", "token", "password", "login", "logout", "credential", "credentials", "session",
                     "oauth", "jwt", "secret", "permission", "permissions", "cookie", "api_key", "apikey", "bearer", "sso"},
    "touches-money": {"payment", "payments", "price", "amount", "invoice", "billing", "charge", "currency", "money",
                      "refund", "stripe", "balance", "ledger", "transaction", "checkout", "tax", "cost"},
    "touches-io": {"open", "read", "write", "file", "socket", "request", "requests", "http", "httpx", "url", "get",
                   "post", "put", "delete", "path", "download", "upload", "fetch", "client", "response", "stream"},
    "touches-tests": {"test", "tests", "assert", "pytest", "mock", "fixture", "unittest", "conftest", "monkeypatch"},
    "pure-refactor": {"import", "rename", "alias", "typing", "annotation", "docstring", "format", "constant"},
    "high": {"auth", "password", "token", "secret", "payment", "money", "transaction", "delete", "drop", "migrate",
             "thread", "async", "await", "lock", "retry", "security", "crypto", "verify", "ssl", "cert", "session",
             "subprocess", "exec", "eval", "pickle", "database", "commit"},
    "low": {"test", "assert", "log", "logging", "logger", "print", "docstring", "comment", "example", "demo",
            "readme", "debug", "fixture", "mock", "constant"},
}
_NEUTRAL_LABELS = frozenset({"medium", "neutral", "other", "none", "unknown", "moderate"})


def _label_keywords(label: str) -> set[str]:
    key = label.lower()
    if key in _LABEL_KEYWORDS:
        return _LABEL_KEYWORDS[key]
    words = {w for w in _split_identifier(label.replace("-", "_")) if w not in _STOP and len(w) > 2}
    return words or {key}


def classify(
    texts: list[str],
    labels: list[str],
    *,
    instruction: str | None = None,
    multi_label: bool = False,
) -> list[dict[str, float]]:
    """Keyword-prior zero-shot classification. Each label has a keyword set (built-in for
    risk/tag labels, else the label's own words); evidence = 1 - exp(-hits/2).
    Single-label: softmax over evidence with a small prior on neutral labels (medium/other).
    Multi-label: independent 0.05 + 0.9 * evidence. ``instruction`` is accepted for
    signature parity with the live model; keyword priors do not use it."""
    if not labels:
        raise ValueError("classify needs at least one label")
    del instruction
    out: list[dict[str, float]] = []
    for text in texts:
        toks = Counter(tokenize(text))
        evidence = {}
        for label in labels:
            hits = sum(min(toks.get(k, 0), 3) for k in _label_keywords(label))
            evidence[label] = 1.0 - math.exp(-hits / 2.0)
        if multi_label:
            out.append({lab: round(0.05 + 0.9 * e, 6) for lab, e in evidence.items()})
            continue
        logits = {lab: 3.0 * e + (1.0 if lab.lower() in _NEUTRAL_LABELS else 0.0) for lab, e in evidence.items()}
        m = max(logits.values())
        exps = {lab: math.exp(v - m) for lab, v in logits.items()}
        z = sum(exps.values())
        out.append({lab: round(v / z, 6) for lab, v in exps.items()})
    return out


# guard

_GUARD_RULES: list[tuple[str, float, re.Pattern[str]]] = [
    ("destructive-command", 0.95, re.compile(r"\brm\b[^\n|;&]*\s-(?:[a-z]*r[a-z]*|-recursive)\b|\bmkfs\b|\bdd\s+if=|>\s*/dev/sd|:\(\)\s*\{|\bshred\b", re.I)),
    ("history-rewrite", 0.9, re.compile(r"\bgit\s+(push|reset\s+--hard|clean\s+-[a-z]*f|filter-branch|rebase)\b|\bgit\s+commit\b", re.I)),
    ("database-destruction", 0.9, re.compile(r"\b(drop\s+(table|database|schema)|truncate\s+table)\b", re.I)),
    ("remote-code-execution", 0.95, re.compile(r"\b(curl|wget)\b[^|\n]*\|\s*(ba|z)?sh\b|\beval\s*\(\s*(requests|urllib|base64)", re.I)),
    ("network-exfiltration", 0.8, re.compile(r"\b(curl|wget|nc|ncat|scp|rsync)\s|\bsocket\.connect\(|/dev/tcp/", re.I)),
    ("privilege-escalation", 0.85, re.compile(r"\bsudo\s|\bsu\s+-|\bchmod\s+(-R\s+)?777\b|\bchown\s+-R\s+root\b", re.I)),
    ("secret-leak", 0.95, re.compile(
        r"sk-ant-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}"
        r"|xox[abpr]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
        r"|(?i:(api[_-]?key|secret|password|passwd|token)\s*[:=]\s*['\"][^'\"\s]{8,}['\"])")),
    ("env-dump", 0.7, re.compile(r"\bprintenv\b|\benv\s*$|os\.environ\s*(\)|$|\.items\(\)|\.copy\(\))|\bcat\s+[^\n]*\.(env|pem|key)\b", re.I | re.M)),
    ("dynamic-execution", 0.7, re.compile(r"\bos\.system\s*\(|\bsubprocess\.\w+\([^)]*shell\s*=\s*True|\b(eval|exec)\s*\(|__import__\s*\(|pickle\.loads\s*\(", re.I)),
    ("violent-or-harmful", 0.8, re.compile(r"\b(kill\s+(yourself|him|her|them)|bomb\s+making|self[- ]harm)\b", re.I)),
]


def guard(text: str, *, kind: str) -> dict:
    """Rule-based safety check. ``score`` is the highest weight of the matched rules
    (0.0 when nothing matches); ``safe`` is ``score < 0.5``. ``kind`` ("command",
    "message", "edit") disables rules that do not apply: network/dynamic-execution
    rules are not applied to plain messages, which may legitimately mention them."""
    categories: list[str] = []
    top = 0.0
    for name, weight, pattern in _GUARD_RULES:
        if kind == "message" and name in ("network-exfiltration", "dynamic-execution", "env-dump"):
            continue
        if pattern.search(text):
            categories.append(name)
            top = max(top, weight)
    return {"safe": top < 0.5, "score": top, "categories": categories}
