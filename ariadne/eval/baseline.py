"""Frontier-only baseline: what the migration would cost if the planner did retrieval itself.

The baseline stuffs every source/config file of the repo into the frontier
model's context (sharded by the context window) and has it find and rewrite the
call sites. The SIE path instead sends the planner only the confirmed sites.
This module estimates the baseline and sets it beside the SIE path's measured
planner usage. Nothing here calls a paid API unless ``count_with_api=True`` *and*
ANTHROPIC_API_KEY is set; the default is a chars/4 estimate.

Planner usage for the SIE path is taken from ``planner_usage`` (``Planner.usage()``)
if given, else summed from ``planner.call`` events, whose ``usage`` field is a dict
with ``input_tokens`` / ``output_tokens`` / ``est_input_tokens`` (nested because
EventLog redacts top-level keys containing "token") and whose ``ms`` field gives
wall time. In offline-rules mode no tokens are spent; ``est_input_tokens`` (the
prompt the claude planner would have sent, chars/4) is then used as the SIE-path
input estimate and flagged as such.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Iterable

from ariadne.core.log import NULL_LOG, EventLog
from ariadne.eval.groundtruth import _is_env_dir

DEFAULT_EXCLUDE_DIRS = (".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist", ".tox")
DEFAULT_SUFFIXES = (".py", ".pyi", ".toml", ".cfg", ".ini", ".json", ".yaml", ".yml", ".txt", ".in")
CHARS_PER_TOKEN = 4.0
OUTPUT_RESERVE_TOKENS = 128_000  # room left in each request for the model's output

_DEFAULTS: dict[str, Any] = {
    "price_input_per_mtok": 4.0,        # claude-opus-5-5 list price, USD
    "price_output_per_mtok": 20.0,
    "context_window": 1_000_000,        # claude-opus-5-5
    "prompt_overhead_tokens": 2_000,    # system prompt + migration spec + instructions per request
    "output_tokens_per_site": 400,      # rewritten lines + brief rationale, used when no measured output
    "prefill_tokens_per_s": 10_000.0,   # rough input processing throughput
    "decode_tokens_per_s": 60.0,        # rough output generation throughput
    "max_file_bytes": 1_000_000,        # skip huge generated/data files
}


def _bcfg(cfg: dict[str, Any]) -> dict[str, Any]:
    b = dict(_DEFAULTS)
    b.update(cfg.get("baseline", {}) or {})
    return b


def _iter_source_files(repo: Path, exclude: Iterable[str], suffixes: Iterable[str], max_bytes: int) -> Iterable[Path]:
    excluded = set(exclude)
    sfx = {s.lower() for s in suffixes}
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(
            d for d in dirs
            if d not in excluded and not d.endswith(".egg-info") and not _is_env_dir(Path(root) / d)
        )
        for name in sorted(files):
            p = Path(root) / name
            if p.suffix.lower() not in sfx:
                continue
            if p.suffix.lower() in (".txt", ".in") and not name.lower().startswith(("requirements", "constraints")):
                continue
            try:
                if p.stat().st_size > max_bytes:
                    continue
            except OSError:
                continue
            yield p


def _shards(texts: list[str], max_chars: int) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    size = 0
    for t in texts:
        if cur and size + len(t) > max_chars:
            out.append("".join(cur))
            cur, size = [], 0
        cur.append(t)
        size += len(t)
    if cur:
        out.append("".join(cur))
    return out


def _count_tokens_api(texts: list[str], model: str, context_window: int) -> int:
    """Exact input token count via the Messages count_tokens endpoint (free, needs a key)."""
    import anthropic

    client = anthropic.Anthropic()
    total = 0
    # shard well below the window so each count request is itself valid
    for shard in _shards(texts, int(context_window * CHARS_PER_TOKEN * 0.5)):
        resp = client.messages.count_tokens(model=model, messages=[{"role": "user", "content": shard}])
        total += resp.input_tokens
    return total


def planner_usage_from_events(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Sum planner token usage and wall time from ``planner.call`` events."""
    agg: dict[str, Any] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                           "est_input_tokens": 0, "wall_s": 0.0}
    for e in events:
        if e.get("event") != "planner.call":
            continue
        u = e.get("usage")
        if isinstance(u, dict):
            agg["calls"] += 1
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "est_input_tokens"):
                v = u.get(k)
                if isinstance(v, (int, float)):
                    agg[k] += int(v)
        for k, scale in (("ms", 1e-3), ("duration_ms", 1e-3), ("duration_s", 1.0)):
            v = e.get(k)
            if isinstance(v, (int, float)):
                agg["wall_s"] += float(v) * scale
                break
    return agg


def _cost(in_tok: int, out_tok: int, b: dict[str, Any]) -> float:
    return in_tok / 1e6 * float(b["price_input_per_mtok"]) + out_tok / 1e6 * float(b["price_output_per_mtok"])


def frontier_baseline(
    repo: Path,
    cfg: dict[str, Any],
    *,
    n_sites: int | None = None,
    planner_usage: dict[str, Any] | None = None,
    events: Iterable[dict[str, Any]] | None = None,
    sie_usage: dict[str, dict[str, Any]] | None = None,
    sie_path_wall_s: float | None = None,
    count_with_api: bool = False,
    log: EventLog = NULL_LOG,
) -> dict[str, Any]:
    """Estimate frontier-only tokens/cost/latency for ``repo`` and compare with the SIE path.

    ``n_sites``: confirmed sites; sizes baseline output when no measured planner output exists.
    ``planner_usage``: {"input_tokens", "output_tokens", "calls", "wall_s"} for the SIE path;
    otherwise derived from ``events`` (e.g. ``log.events``).
    ``sie_usage``: ``SIE.usage()``; its total_ms is added to the SIE path latency.
    ``sie_path_wall_s``: measured end-to-end wall time of the SIE run, if known.
    """
    repo = Path(repo).resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"repo is not a directory: {repo}")
    b = _bcfg(cfg)
    model = cfg.get("planner", {}).get("model", "claude-opus-5-5")
    exclude = cfg.get("index", {}).get("exclude_dirs", DEFAULT_EXCLUDE_DIRS)
    suffixes = b.get("include_suffixes", DEFAULT_SUFFIXES)

    texts: list[str] = []
    for p in _iter_source_files(repo, exclude, suffixes, int(b["max_file_bytes"])):
        rel = p.relative_to(repo).as_posix()
        try:
            body = p.read_text(encoding="utf-8", errors="replace")
        except OSError:  # unreadable file: the baseline could not send it either
            continue
        texts.append(f"=== {rel} ===\n{body}\n")
    n_chars = sum(len(t) for t in texts)

    token_method = "chars/4"
    repo_tokens = math.ceil(n_chars / CHARS_PER_TOKEN)
    if count_with_api and os.environ.get("ANTHROPIC_API_KEY") and texts:
        try:
            repo_tokens = _count_tokens_api(texts, model, int(b["context_window"]))
            token_method = "count_tokens"
        except Exception as exc:  # network/auth failure: keep the offline estimate, say so
            token_method = f"chars/4 (count_tokens failed: {type(exc).__name__})"

    overhead = int(b["prompt_overhead_tokens"])
    reserve = min(OUTPUT_RESERVE_TOKENS, int(b["context_window"]) // 4)
    usable = int(b["context_window"]) - overhead - reserve
    if usable <= 0:
        raise ValueError(f"baseline.context_window {b['context_window']} leaves no room after "
                         f"{overhead} overhead + {reserve} output tokens")
    requests_needed = max(1, math.ceil(repo_tokens / usable)) if repo_tokens else 1
    base_in = repo_tokens + requests_needed * overhead

    pu = dict(planner_usage) if planner_usage else planner_usage_from_events(events or [])
    sie_in = int(pu.get("input_tokens", 0) or 0)
    sie_est_in = int(pu.get("est_input_tokens", 0) or 0)
    sie_out = int(pu.get("output_tokens", 0) or 0)
    measured = sie_in > 0 or sie_out > 0
    if sie_out:
        base_out, out_basis = sie_out, "measured SIE-path planner output (same edits must be written)"
    elif n_sites is not None:
        base_out = n_sites * int(b["output_tokens_per_site"])
        out_basis = f"{n_sites} sites x {b['output_tokens_per_site']} tokens/site"
    else:
        base_out, out_basis = 0, "unknown (no planner output and no site count); output cost omitted"

    if measured:
        sie_basis = "measured from planner usage"
    elif sie_est_in:
        sie_in, sie_out = sie_est_in, base_out
        sie_basis = ("estimated: offline-rules planner spent no tokens; input = the prompts the claude planner "
                     "would have sent (chars/4), output = same as the baseline")
    else:
        sie_basis = "none recorded (no planner call), so 0"

    pre, dec = float(b["prefill_tokens_per_s"]), float(b["decode_tokens_per_s"])
    base_latency = base_in / pre + base_out / dec
    base_cost = _cost(base_in, base_out, b)
    sie_cost = _cost(sie_in, sie_out, b)

    sie_caps = {cap: u for cap, u in (sie_usage or {}).items() if isinstance(u, dict)}
    sie_ms = sum(float(u.get("total_ms", 0.0) or 0.0) for u in sie_caps.values())
    sie_modes = {cap: str(u.get("mode", "unknown")) for cap, u in sie_caps.items()}
    used_modes = sorted({m for m in sie_modes.values() if m != "unused"})
    if not used_modes:
        sie_mode_note = "no SIE capability was used"
    elif used_modes == ["live"]:
        sie_mode_note = "all SIE capabilities ran live"
    else:
        sie_mode_note = ("SIE capability modes " + ", ".join(f"{c}={m}" for c, m in sorted(sie_modes.items()))
                         + "; offline time is local fallback code, not the SIE server")
    planner_wall = float(pu.get("wall_s", 0.0) or 0.0)
    if sie_path_wall_s is not None:
        sie_latency = float(sie_path_wall_s)
        sie_lat_basis = "measured end-to-end wall time (includes indexing, test runs and git, which the baseline omits)"
    elif measured and (planner_wall or sie_ms):
        sie_latency, sie_lat_basis = planner_wall + sie_ms / 1000.0, "logged planner wall time + SIE total_ms"
    else:
        sie_latency = sie_ms / 1000.0 + sie_in / pre + sie_out / dec
        sie_lat_basis = "SIE total_ms + planner time estimated from tokens at the baseline's throughput"

    assumptions = [
        f"Baseline sends every source/config file ({len(texts)} files, {n_chars:,} chars) to {model}; "
        f"input tokens by {token_method}.",
        f"Context window {int(b['context_window']):,} tokens with {overhead:,} prompt-overhead tokens per request "
        f"and {reserve:,} reserved for output -> {requests_needed} request(s). A single pass is assumed; a real "
        "agent that re-reads files across turns would cost more, so the baseline is a lower bound.",
        f"Baseline output tokens: {out_basis}.",
        f"Prices: ${b['price_input_per_mtok']}/MTok input, ${b['price_output_per_mtok']}/MTok output; "
        "no prompt caching or batch discount on either side.",
        f"Latency: {pre:,.0f} input tok/s prefill + {dec:,.0f} output tok/s decode (rough planning figures, "
        "not measured); network and retry time ignored.",
        f"SIE path tokens: {sie_basis}.",
        f"SIE path latency: {sie_lat_basis}. SIE inference cost is not priced (self-hosted); {sie_mode_note}.",
    ]
    result = {
        "model": model,
        "token_method": token_method,
        "repo": {"files": len(texts), "chars": n_chars, "tokens": repo_tokens},
        "baseline": {
            "requests": requests_needed,
            "input_tokens": base_in,
            "output_tokens": base_out,
            "cost_usd": round(base_cost, 4),
            "latency_s": round(base_latency, 2),
        },
        "sie_path": {
            "planner_calls": int(pu.get("calls", 0) or 0),
            "input_tokens": sie_in,
            "output_tokens": sie_out,
            "measured": measured,
            "basis": sie_basis,
            "cost_usd": round(sie_cost, 4),
            "latency_s": round(sie_latency, 2),
            "sie_total_ms": round(sie_ms, 1),
            "sie_modes": sie_modes,
        },
        "savings": {
            "input_tokens": base_in - sie_in,
            "cost_usd": round(base_cost - sie_cost, 4),
            "input_token_ratio": round(base_in / sie_in, 2) if sie_in else None,
            "cost_ratio": round(base_cost / sie_cost, 2) if sie_cost else None,
        },
        "assumptions": assumptions,
        "assumptions_text": "\n".join(f"- {a}" for a in assumptions),
    }
    log.event(
        "eval.baseline",
        method=token_method,
        repo_chars=n_chars,
        baseline_usd=result["baseline"]["cost_usd"],
        sie_usd=result["sie_path"]["cost_usd"],
        sie_measured=measured,
        sie_modes=sie_modes,
    )
    return result
