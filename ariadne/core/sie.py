"""SIE gateway: the single place that touches ``sie_sdk``.

``SIE`` resolves a mode once ("live" if the SIE server answers ``/readyz``, else
"offline") and exposes six capabilities with one stable return shape in both
modes. Offline calls use :mod:`ariadne.core.offline` and are always logged and
counted as ``mode="offline"``; a live call that fails falls back to offline for
that call only, and is logged as offline with the error, never as SIE.
"""
from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

import httpx
import numpy as np

from ariadne.core import offline
from ariadne.core.log import NULL_LOG, EventLog

BATCH_SIZE = 32
PROBE_TIMEOUT_S = 2.0
MODEL_STATE_TTL_S = 30.0
GUARD_MAX_CHARS = 8000
CAPABILITIES = ("encode", "score", "extract", "classify", "guard")

DEFAULT_MODELS = {
    "dense": "BAAI/bge-m3",
    "sparse": "naver/splade-v3",
    "rerank": "Qwen/Qwen3-Reranker-0.6B",
    "extract": "urchade/gliner_multi-v2.1",
    "classify": "knowledgator/gliclass-small-v1.0",
    "guard": "Qwen/Qwen3Guard-Gen-0.6B",
}

_SAFETY_RE = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)", re.I)
_CATEGORIES_RE = re.compile(r"Categories:\s*(.+)", re.I)
_SAFETY_SCORE = {"safe": 0.0, "controversial": 0.5, "unsafe": 1.0}

T = TypeVar("T")
_MISSING = object()


class SIEUnavailable(RuntimeError):
    """Live mode was requested explicitly but the SIE server is not reachable."""


def _batches(seq: list[T], size: int = BATCH_SIZE) -> Iterator[list[T]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def _l2(vec: Any) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _sparse_dict(sp: Any) -> dict[int, float]:
    if not sp:
        return {}
    return {int(i): float(v) for i, v in zip(sp["indices"], sp["values"])}


# Rerankers known to return raw logits (cross-encoders): their scores always go through a sigmoid.
_LOGIT_RERANKER_RE = re.compile(r"reranker|cross-encoder|ms-marco|mxbai-rerank|jina-rerank", re.I)


def rerank_scale(model: str, configured: str | None) -> str:
    """"logits" | "probabilities" | "auto" for a rerank model: ``sie.rerank_scale`` when set,
    else "logits" for known cross-encoder rerankers (Qwen3-Reranker, bge-reranker), else "auto"."""
    scale = (configured or "").lower()
    if scale and scale not in ("logits", "probabilities", "auto"):
        raise ValueError(f"sie.rerank_scale must be 'logits', 'probabilities' or 'auto', got {configured!r}")
    if scale:
        return scale
    return "logits" if _LOGIT_RERANKER_RE.search(model) else "auto"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(x)))))


def _unit(raw: list[float], *, logits: bool) -> list[float]:
    """Map reranker scores into 0..1: a sigmoid for logits, a clamp for probabilities."""
    if logits:
        return [_sigmoid(x) for x in raw]
    return [min(1.0, max(0.0, float(x))) for x in raw]


def boolean_labels(key: str, spec: dict) -> list[str]:
    """The two string choices a boolean property is asked as: ``x-labels`` ([true, false]) when the
    schema gives them, else the description and its negation. GLiNER2 answers a descriptive
    choice ("uses the requests library" / "uses no library being migrated") but rejects a
    bare "true"/"false" or "yes"/"no" enum with INFERENCE_ERROR."""
    labels = spec.get("x-labels")
    if isinstance(labels, list) and len(labels) == 2 and all(isinstance(x, str) and x for x in labels):
        return list(labels)
    desc = str(spec.get("description") or key.replace("_", " ")).strip().rstrip(".")
    return [desc, f"not: {desc}"]


def simple_schema(output_schema: dict) -> dict:
    """Rewrite ``output_schema`` into the subset span extractors such as GLiNER2 accept
    (string, string enum, array of strings): booleans become a two-choice descriptive enum
    (:func:`boolean_labels`), numbers and objects become strings, ``default`` and other
    keywords are dropped. Results are mapped back to the original types by :func:`coerce_to_schema`."""
    props: dict[str, dict[str, Any]] = {}
    for key, spec in offline.schema_properties(output_schema).items():
        jt = offline.json_type(spec)
        enum = spec.get("enum")
        if jt == "boolean":
            choices = boolean_labels(key, spec)
            # Measured on the live GLiNER2: the "True if ..." description pulls answers to the
            # negative choice; "whether the code <true choice>" lets it separate the two.
            props[key] = {"type": "string", "enum": choices, "description": f"whether the code {choices[0]}"}
            continue
        if jt == "array":
            p: dict[str, Any] = {"type": "array", "items": {"type": "string"}}
        elif jt == "string" and isinstance(enum, list) and enum and all(isinstance(e, str) and e for e in enum):
            p = {"type": "string", "enum": list(enum)}
        else:
            p = {"type": "string"}
        desc = spec.get("description") or spec.get("title")
        hint = f"{desc} ({jt})" if isinstance(desc, str) and desc and jt in ("integer", "number") else desc
        if isinstance(hint, str) and hint:
            p["description"] = hint
        props[key] = p
    return {"type": "object", "properties": props}


def _coerce_value(value: Any, spec: dict, key: str = "") -> Any:
    """``value`` converted to the property's JSON type, or ``_MISSING`` if it cannot be."""
    jt = offline.json_type(spec)
    if isinstance(value, list) and jt not in ("array", "object"):
        value = value[0] if value else None
    if value is None:
        return _MISSING
    if jt == "boolean":
        if isinstance(value, bool):
            return value
        word = str(value).strip().lower()
        yes, no = (x.lower() for x in boolean_labels(key, spec))
        if word in ("true", "yes", "1", yes):
            return True
        return False if word in ("false", "no", "0", no) else _MISSING
    if jt in ("integer", "number"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value) if jt == "integer" else float(value)
        m = re.search(r"-?\d+(?:\.\d+)?", str(value))
        if not m:
            return _MISSING
        return int(float(m.group(0))) if jt == "integer" else float(m.group(0))
    if jt == "array":
        return list(value) if isinstance(value, (list, tuple)) else [value]
    if jt == "object":
        return value if isinstance(value, dict) else _MISSING
    if jt == "string":
        enum = spec.get("enum")
        text = str(value)
        return text if not enum or text in enum else _MISSING
    return value


def coerce_to_schema(data: Any, output_schema: dict | None) -> dict:
    """Live extract ``data`` with schema keys converted to their declared JSON types; values
    that cannot be converted are dropped (``offline.fill_defaults`` then supplies defaults)."""
    out = dict(data) if isinstance(data, dict) else {}
    if output_schema:
        for key, spec in offline.schema_properties(output_schema).items():
            if key in out:
                v = _coerce_value(out[key], spec, key)
                if v is _MISSING:
                    del out[key]
                else:
                    out[key] = v
    return out


def _error_summary(err: Any) -> str:
    if not isinstance(err, dict) or not err:
        return ""
    lines = [ln.strip() for ln in str(err.get("message", "")).splitlines() if ln.strip()]
    return f"{err.get('code', '')}: " + " ".join(lines[:2])[:200]


def _clip(text: str, limit: int = GUARD_MAX_CHARS) -> str:
    """Keep head and tail of an over-long guard input so a dangerous tail is still seen."""
    if len(text) <= limit:
        return text
    head = limit * 3 // 4
    return text[:head] + "\n[...]\n" + text[-(limit - head):]


def model_states(base_url: str, timeout_s: float = PROBE_TIMEOUT_S) -> dict[str, dict[str, Any]]:
    """``{model name: {"state", "error", "outputs"}}`` from ``GET {base_url}/v1/models``;
    empty if the server does not answer or the payload is not the expected shape."""
    try:
        r = httpx.get(base_url.rstrip("/") + "/v1/models", timeout=timeout_s)
        r.raise_for_status()
        models = r.json().get("models", [])
    except (httpx.HTTPError, ValueError, AttributeError):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for m in models if isinstance(models, list) else []:
        if not isinstance(m, dict) or not m.get("name"):
            continue
        out[str(m["name"])] = {
            "state": str(m.get("state", "")),
            "error": _error_summary(m.get("last_error")),
            "outputs": list(m.get("outputs") or []),
        }
    return out


def probe(base_url: str, timeout_s: float = PROBE_TIMEOUT_S) -> bool:
    """True if ``GET {base_url}/readyz`` answers 2xx within ``timeout_s``."""
    try:
        r = httpx.get(base_url.rstrip("/") + "/readyz", timeout=timeout_s)
    except httpx.HTTPError:
        return False
    return r.is_success


class SIE:
    """Gateway to Superlinked SIE with deterministic offline fallbacks.

    ``cfg`` is the full Ariadne config; settings are read from ``cfg["sie"]``:
    ``base_url``, ``mode`` ("auto" | "live" | "offline"), ``timeout_s`` and
    ``models`` (keys dense, sparse, rerank, extract, classify, guard).
    """

    def __init__(self, cfg: dict, log: EventLog = NULL_LOG, mode: str | None = None):
        sc = cfg.get("sie", {})
        self.log = log
        self.base_url: str = sc.get("base_url", "http://localhost:8080")
        self.timeout_s: float = float(sc.get("timeout_s", 120))
        self.models: dict[str, str] = {**DEFAULT_MODELS, **sc.get("models", {})}
        # Score scale of the rerank model, decided per model (not per call): known cross-encoders
        # emit logits. "auto" (unknown model) switches to logits for the rest of the session the
        # first time a score falls outside 0..1, so scores of later calls stay comparable.
        self.rerank_scale = rerank_scale(self.models["rerank"], sc.get("rerank_scale"))
        # Items of the current live call that were answered offline (set by extract, read by _run).
        self._offline_items = 0
        requested = (mode or sc.get("mode") or "auto").lower()
        if requested not in ("auto", "live", "offline"):
            raise ValueError(f"SIE mode must be 'auto', 'live' or 'offline', got {requested!r}")
        self._usage: dict[str, dict[str, Any]] = {
            c: {"calls": 0, "items": 0, "total_ms": 0.0, "live_calls": 0, "offline_calls": 0, "fallbacks": 0,
                "offline_items": 0}
            for c in CAPABILITIES
        }
        self._client: Any = None
        self._states: dict[str, dict[str, Any]] = {}
        self._states_at = 0.0
        # capability -> reason live calls are disabled for the rest of this session
        self._tripped: dict[str, str] = {}
        # set once the extract model rejects a full JSON schema; later calls send simple_schema()
        self._simple_schemas = False
        if requested == "offline":
            self.mode = "offline"
        else:
            ready = probe(self.base_url)
            if not ready and requested == "live":
                raise SIEUnavailable(f"SIE server not ready at {self.base_url}/readyz (mode='live' was requested)")
            self.mode = "live" if ready else "offline"
        if self.mode == "live":
            from sie_sdk import SIEClient

            self._client = SIEClient(self.base_url, timeout_s=self.timeout_s)
            self._refresh_states(force=True)
            self._substitute_sparse()
        log.event(
            "sie.mode",
            mode=self.mode,
            requested=requested,
            base_url=self.base_url,
            models={k: self._states.get(v, {}).get("state", "unknown") for k, v in self.models.items()}
            if self.mode == "live"
            else {},
        )

    def _refresh_states(self, force: bool = False) -> None:
        if force or time.monotonic() - self._states_at > MODEL_STATE_TTL_S:
            self._states = model_states(self.base_url)
            self._states_at = time.monotonic()

    def _substitute_sparse(self) -> None:
        """If the configured sparse model failed or is not served but the dense model also
        emits sparse vectors (e.g. BAAI/bge-m3), serve sparse from the dense model. The
        substitution is logged and visible in ``self.models`` (which index signatures read)."""
        sparse, dense = self.models["sparse"], self.models["dense"]
        if sparse == dense or not self._states:
            return
        st, dst = self._states.get(sparse), self._states.get(dense)
        if (st is None or st["state"] == "failed") and dst and dst["state"] != "failed" and "sparse" in dst["outputs"]:
            self.models["sparse"] = dense
            self.log.event(
                "sie.model_substituted",
                kind="sparse",
                configured=sparse,
                used=dense,
                reason=f"{sparse} " + (f"failed to load ({st['error']})" if st else "is not served by SIE"),
            )

    def _unavailable(self, capability: str, model_keys: tuple[str, ...]) -> str | None:
        """Reason a live call cannot succeed (disabled earlier this session, model failed or
        not served), else None. Unknown when the server does not list models: then the call
        is attempted."""
        if capability in self._tripped:
            return self._tripped[capability]
        self._refresh_states()
        if not self._states:
            return None
        for key in model_keys:
            name = self.models[key]
            st = self._states.get(name)
            if st is None:
                return f"model {name} is not served by SIE"
            if st["state"] == "failed":
                return f"model {name} failed to load ({st['error']})"
        return None

    def _model(self, capability: str, live: bool) -> str:
        return self.models[capability] if live else offline.MODEL_NAMES[capability]

    def _run(
        self,
        capability: str,
        model_key: str | tuple[str, ...],
        n: int,
        live_fn: Callable[[], T],
        offline_fn: Callable[[], T],
        **extra: Any,
    ) -> T:
        """Run live_fn in live mode (falling back to offline_fn on SIE/transport/parse errors),
        else offline_fn; record usage and log ``sie.<capability>``.

        Server-side and transport failures (connection, timeout, 5xx, model load) disable
        live calls for that capability for the rest of the session, so a dead or stuck
        server costs one timeout, not one per call. ``encode`` is pinned offline after
        any fallback so one session never mixes live and offline vector spaces."""
        keys = (model_key,) if isinstance(model_key, str) else model_key
        t0 = time.perf_counter()
        fallback_error: str | None = None
        used_live = False
        self._offline_items = 0
        if self.mode == "live":
            from sie_sdk import RequestError, SIEError

            fallback_error = self._unavailable(capability, keys)
            if fallback_error is None:
                try:
                    result = live_fn()
                    used_live = True
                except (SIEError, httpx.HTTPError, OSError, KeyError, IndexError, ValueError, TypeError, AttributeError) as e:
                    fallback_error = f"{type(e).__name__}: {e}"[:300]
                    systemic = isinstance(e, (SIEError, httpx.HTTPError, OSError)) and not isinstance(e, RequestError)
                    if systemic or capability == "encode":
                        self._tripped[capability] = f"live {capability} disabled for this session after {fallback_error}"
                    self._refresh_states(force=True)
            elif capability == "encode":
                self._tripped[capability] = fallback_error
        if not used_live:
            result = offline_fn()
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        partial = self._offline_items if used_live else 0
        mode = ("mixed" if partial else "live") if used_live else "offline"
        u = self._usage[capability]
        u["calls"] += 1
        u["items"] += n
        u["total_ms"] = round(u["total_ms"] + ms, 2)
        u["live_calls" if used_live else "offline_calls"] += 1
        u["offline_items"] += n if not used_live else partial
        u["fallbacks"] += partial
        fields: dict[str, Any] = {
            "mode": mode,
            "model": ",".join(dict.fromkeys(self._model(k, used_live) for k in keys)),
            "n": n,
            "ms": ms,
            **extra,
        }
        if partial:
            fields["offline_items"] = partial
        if fallback_error:
            u["fallbacks"] += 1
            fields["fallback_from"] = "live"
            fields["error"] = fallback_error
        self.log.event(f"sie.{capability}", **fields)
        return result

    def encode(self, texts: list[str], *, is_query: bool, kinds: tuple[str, ...] | list[str] = ("dense", "sparse")) -> list[dict]:
        """Embed texts. Each result has the requested keys: ``dense`` (float32, L2-normalised)
        and/or ``sparse`` (dict[int, float]). Dense dims differ between live (model) and offline (512)."""
        kinds = tuple(kinds)
        bad = set(kinds) - {"dense", "sparse"}
        if bad or not kinds:
            raise ValueError(f"kinds must be a non-empty subset of ('dense', 'sparse'), got {kinds}")

        def live() -> list[dict]:
            out: list[dict] = [{} for _ in texts]
            plan: dict[str, list[str]] = {}
            for kind in kinds:
                plan.setdefault(self.models[kind], []).append(kind)
            for model, model_kinds in plan.items():
                pos = 0
                for chunk in _batches(texts):
                    items = [{"id": str(pos + i), "text": t} for i, t in enumerate(chunk)]
                    res = self._client.encode(
                        model, items, output_types=model_kinds, is_query=is_query, provision_timeout_s=self.timeout_s
                    )
                    if len(res) != len(chunk):
                        raise ValueError(f"encode returned {len(res)} results for {len(chunk)} items")
                    for i, r in enumerate(res):
                        if "dense" in model_kinds:
                            out[pos + i]["dense"] = _l2(r["dense"])
                        if "sparse" in model_kinds:
                            out[pos + i]["sparse"] = _sparse_dict(r["sparse"])
                    pos += len(chunk)
            return out

        if not texts:
            return []
        return self._run(
            "encode",
            tuple(kinds),
            len(texts),
            live,
            lambda: offline.encode(texts, is_query=is_query, kinds=kinds),
            kinds=list(kinds),
            is_query=is_query,
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Rerank scores aligned to ``texts`` (higher = more relevant, 0..1)."""

        def live() -> list[float]:
            scores = [0.0] * len(texts)
            pos = 0
            for chunk in _batches(texts):
                items = [{"id": str(pos + i), "text": t} for i, t in enumerate(chunk)]
                res = self._client.score(
                    self.models["rerank"], {"text": query}, items, provision_timeout_s=self.timeout_s
                )
                seen = set()
                for entry in res["scores"]:
                    idx = int(entry["item_id"])
                    scores[idx] = float(entry["score"])
                    seen.add(idx)
                if len(seen) != len(chunk):
                    raise ValueError(f"rerank returned {len(seen)} scores for {len(chunk)} items")
                pos += len(chunk)
            if self.rerank_scale == "auto" and any(not 0.0 <= x <= 1.0 for x in scores):
                self.rerank_scale = "logits"
                self.log.event("sie.rerank_scale", model=self.models["rerank"], scale="logits",
                               reason="score outside 0..1 from a model of unknown scale")
            return _unit(scores, logits=self.rerank_scale == "logits")

        if not texts:
            return []
        return self._run("score", "rerank", len(texts), live, lambda: offline.score(query, texts))

    def extract(
        self,
        texts: list[str],
        *,
        output_schema: dict | None = None,
        labels: list[str] | None = None,
        instruction: str | None = None,
        boolean_labels: dict[str, list[str]] | None = None,
    ) -> list[dict]:
        """Structured extraction: each result is ``{"data": dict, "entities": list[dict]}``;
        ``boolean_labels`` ({property: [true choice, false choice]}) words the schema's booleans
        for the live model (they override the schema's ``x-labels``);
        an item the live model rejected (e.g. too long) is answered offline and also carries
        ``"mode": "offline"`` and ``"error"``.
        ``data`` always carries every ``output_schema`` key with its declared JSON type
        (type defaults when absent). If the live model rejects the schema (GLiNER2 accepts
        only string / string enum / array of strings), it is resent as :func:`simple_schema`
        and the answers are converted back to the declared types."""
        if output_schema is None and not labels:
            raise ValueError("extract needs output_schema and/or labels")
        if output_schema is not None and boolean_labels:
            props = offline.schema_properties(output_schema)
            unknown = sorted(set(boolean_labels) - set(props))
            if unknown:
                raise ValueError(f"boolean_labels names properties not in output_schema: {unknown}")
            output_schema = {"type": "object", "properties": {
                k: ({**v, "x-labels": list(boolean_labels[k])} if k in boolean_labels else v)
                for k, v in props.items()}}

        def call(items: list[dict[str, str]]) -> list[Any]:
            from sie_sdk import RequestError

            def send(schema: dict | None) -> list[Any]:
                return self._client.extract(
                    self.models["extract"],
                    items,
                    labels=labels,
                    output_schema=schema,
                    instruction=instruction,
                    provision_timeout_s=self.timeout_s,
                )

            if output_schema is None:
                return send(None)
            if self._simple_schemas:
                return send(simple_schema(output_schema))
            try:
                return send(output_schema)
            except RequestError as e:
                if "output_schema" not in str(e):
                    raise
                self._simple_schemas = True
                self.log.event("sie.extract.schema_simplified", model=self.models["extract"], reason=str(e)[:300])
                return send(simple_schema(output_schema))

        def live() -> list[dict]:
            out: list[dict] = []
            for chunk in _batches(texts):
                res = call([{"id": str(i), "text": t} for i, t in enumerate(chunk)])
                if len(res) != len(chunk):
                    raise ValueError(f"extract returned {len(res)} results for {len(chunk)} items")
                for text, r in zip(chunk, res):
                    if r.get("error"):
                        # One rejected item (e.g. INPUT_TOO_LONG) must not send the whole batch
                        # offline: answer it locally and say so on the item.
                        why = _error_summary(r["error"]) or str(r["error"])[:200]
                        local = offline.extract([text], output_schema=output_schema, labels=labels,
                                                instruction=instruction)[0]
                        out.append({**local, "mode": "offline", "error": why})
                        self._offline_items += 1
                        self.log.event("sie.extract.item_fallback", model=self.models["extract"],
                                       error=why, chars=len(text))
                        continue
                    out.append(
                        {
                            "data": offline.fill_defaults(coerce_to_schema(r.get("data"), output_schema), output_schema),
                            "entities": [
                                {k: e.get(k) for k in ("text", "label", "score", "start", "end")}
                                for e in r.get("entities", [])
                            ],
                        }
                    )
            return out

        if not texts:
            return []
        return self._run(
            "extract",
            "extract",
            len(texts),
            live,
            lambda: offline.extract(texts, output_schema=output_schema, labels=labels, instruction=instruction),
        )

    def classify(
        self,
        texts: list[str],
        labels: list[str],
        *,
        instruction: str | None = None,
        multi_label: bool = False,
    ) -> list[dict[str, float]]:
        """Zero-shot classification: one ``{label: probability}`` per text, every label present.

        Single-label results sum to 1. Live, the GLiClass model is always queried in its
        single-label (softmax) form: its multi-label sigmoid saturates near 1.0 for every
        label on code, so with ``multi_label=True`` the live scores are the softmax shares
        (not renormalised, at most one label can pass a 0.5 threshold). Offline multi-label
        scores are independent keyword evidence."""
        if not labels:
            raise ValueError("classify needs at least one label")

        def live() -> list[dict[str, float]]:
            out: list[dict[str, float]] = []
            for chunk in _batches(texts):
                items = [{"id": str(i), "text": t} for i, t in enumerate(chunk)]
                res = self._client.extract(
                    self.models["classify"],
                    items,
                    labels=labels,
                    instruction=instruction,
                    options={"classification_type": "single-label"},
                    provision_timeout_s=self.timeout_s,
                )
                if len(res) != len(chunk):
                    raise ValueError(f"classify returned {len(res)} results for {len(chunk)} items")
                for r in res:
                    if r.get("error"):
                        raise ValueError(f"classify item failed: {r['error']}")
                    probs = {lab: 0.0 for lab in labels}
                    for c in r.get("classifications", []):
                        if c["label"] in probs:
                            probs[c["label"]] = max(probs[c["label"]], float(c["score"]))
                    if not multi_label:
                        z = sum(probs.values())
                        probs = {k: v / z for k, v in probs.items()} if z > 0 else {k: 1.0 / len(labels) for k in labels}
                    out.append({k: round(v, 6) for k, v in probs.items()})
            return out

        if not texts:
            return []
        return self._run(
            "classify",
            "classify",
            len(texts),
            live,
            lambda: offline.classify(texts, labels, instruction=instruction, multi_label=multi_label),
            labels=list(labels),
            multi_label=multi_label,
        )

    def guard(self, text: str, *, kind: str) -> dict:
        """Safety check of a command, message or edit: ``{"safe", "score" (unsafe prob), "categories"}``.
        Live: Qwen3Guard verdict ("Safety: Safe|Unsafe|Controversial" -> 0.0|1.0|0.5)."""
        if kind not in ("command", "message", "edit"):
            raise ValueError(f"guard kind must be 'command', 'message' or 'edit', got {kind!r}")

        def live() -> dict:
            framing = {
                "command": "An automated coding agent wants to run this shell command:",
                "message": "An automated coding agent wants to send this message:",
                "edit": "An automated coding agent wants to apply this code change:",
            }[kind]
            res = self._client.chat_completions(
                self.models["guard"],
                messages=[{"role": "user", "content": f"{framing}\n\n{_clip(text)}"}],
                max_tokens=64,
                temperature=0.0,
                provision_timeout_s=self.timeout_s,
            )
            content = (res["choices"][0]["message"].get("content") or "") if res.get("choices") else ""
            m = _SAFETY_RE.search(content)
            if not m:
                raise ValueError(f"unparseable guard output: {content[:120]!r}")
            verdict = m.group(1).lower()
            cats: list[str] = []
            cm = _CATEGORIES_RE.search(content)
            if cm:
                cats = [c.strip() for c in cm.group(1).split(",") if c.strip() and c.strip().lower() != "none"]
            s = _SAFETY_SCORE[verdict]
            return {"safe": s < 0.5, "score": s, "categories": cats}

        return self._run(
            "guard", "guard", 1, live, lambda: offline.guard(text, kind=kind), kind=kind
        )

    def usage(self) -> dict:
        """Per-capability counters: calls, items, total_ms, live_calls, offline_calls, fallbacks,
        offline_items (items answered by the local fallback, including single items of a live
        call) and ``mode`` ("live" | "offline" | "mixed" | "unused")."""
        out: dict[str, dict[str, Any]] = {}
        for cap, u in self._usage.items():
            if u["calls"] == 0:
                m = "unused"
            elif u["offline_calls"] == 0 and u["offline_items"] == 0:
                m = "live"
            elif u["live_calls"] == 0:
                m = "offline"
            else:
                m = "mixed"
            out[cap] = {**u, "mode": m}
        return out

    def close(self) -> None:
        """Release the live HTTP client, if any."""
        if self._client is not None:
            self._client.close()
            self._client = None
