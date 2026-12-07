"""Evidence log: every claim in the demo is backed by a JSONL event.

Usage:
    from ariadne.core.log import EventLog
    log = EventLog(run_dir)            # writes run_dir/events.jsonl
    log.event("sie.encode", model=..., n_items=..., ms=..., mode="live")

Never log secrets. ``event`` replaces fields with a secret-like name (``api_key``,
``auth_token``, ``password``, ``secret``...) by "[redacted]", and runs every string value
(nested in lists and dicts too) through the guard's secret scanner, so a key that ends up
in ``stderr`` or ``error`` is redacted as well. Ordinary names such as ``snapshot_id`` or
``n_tokens`` are kept.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

# Field names that hold a credential (exact words, so "keys"/"n_tokens"/"usage" stay visible).
_SECRET_FIELD = re.compile(
    r"(^|_)(api_?key|secret|secret_key|password|passwd|token|auth_?token|access_?token|refresh_?token|"
    r"bearer|private_?key|credentials?)$", re.I)


def _scrub(value: Any) -> Any:
    """``value`` with secrets inside its strings replaced (guard secret scanner)."""
    if isinstance(value, str):
        from ariadne.guard.policy import redact

        return redact(value)
    if isinstance(value, dict):
        return {k: "[redacted]" if isinstance(k, str) and _SECRET_FIELD.search(k) else _scrub(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub(v) for v in value]
    return value


class EventLog:
    def __init__(self, run_dir: str | Path | None = None):
        self.path: Path | None = None
        self.events: list[dict[str, Any]] = []
        if run_dir is not None:
            d = Path(run_dir)
            d.mkdir(parents=True, exist_ok=True)
            self.path = d / "events.jsonl"

    def event(self, name: str, **fields: Any) -> dict[str, Any]:
        rec: dict[str, Any] = {"ts": round(time.time(), 3), "event": name}
        for k, v in fields.items():
            rec[k] = "[redacted]" if _SECRET_FIELD.search(k) else _scrub(v)
        self.events.append(rec)
        if self.path is not None:
            with self.path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        return rec

    def of(self, prefix: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["event"].startswith(prefix)]


NULL_LOG = EventLog(None)
