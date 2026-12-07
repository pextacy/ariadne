"""Migration report: a PR-ready ``report.md`` plus ``report.json`` with all structured data.

``write_report`` is pure string building over the run's artefacts (spec, executed plan,
sites, eval results, SIE usage counters and the evidence log). It states plainly which
capabilities ran on live SIE and which on offline fallbacks, and never presents an
offline fallback as SIE. When a guard is given, the final PR body is screened with
``guard.check_message`` before it is written; a blocked body is withheld from
``report.md`` and the decision is recorded in ``report.json``.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

from ariadne.core.log import NULL_LOG, EventLog
from ariadne.core.types import GuardDecision, MigrationSpec, Plan, Site
from ariadne.guard.policy import redact

SITE_STATUSES = ("applied", "rolled_back", "skipped", "failed", "pending")
RISK_LEVELS = ("low", "medium", "high")
_SNIPPET_MAX = 120
_REASON_MAX = 300


class _Md(str):
    """Text already rendered as markdown for a table cell; ``_table`` passes it through unchanged."""


class MessageGuard(Protocol):
    def check_message(self, text: str) -> GuardDecision: ...


def _cell(value: Any, limit: int | None = None) -> _Md:
    """Render a value as a single markdown table cell (pipes escaped, newlines flattened)."""
    if value is None:
        text = "-"
    elif isinstance(value, float):
        text = f"{value:.4g}"
    elif isinstance(value, (list, tuple, set)):
        text = ", ".join(str(v) for v in value) or "-"
    else:
        text = str(value)
    text = " ".join(text.split())
    if limit is not None and len(text) > limit:
        text = text[: limit - 3] + "..."
    return _Md(text.replace("|", "\\|") or "-")


def _code(value: str, limit: int = _SNIPPET_MAX) -> _Md:
    """Inline code span for a one-line snippet inside a table cell."""
    text = " ".join(value.split())
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    if not text:
        return _Md("-")
    text = text.replace("|", "\\|")
    return _Md(f"`` {text} ``" if "`" in text else f"`{text}`")


def _table(headers: list[str], rows: Iterable[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(r if isinstance(r, _Md) else _cell(r) for r in row) + " |")
    return out


def _loc(m: Any) -> str:
    """``path:line`` for a ground-truth location given as a dict or a (path, line) pair."""
    if isinstance(m, Mapping) and "path" in m:
        return f"{m['path']}:{m.get('line', m.get('start_line', '?'))}"
    if isinstance(m, (list, tuple)) and len(m) == 2:
        return f"{m[0]}:{m[1]}"
    return str(m)


def _block_target(block: Mapping[str, Any]) -> str:
    """Short, non-reproducing label for a guard block: edit location, program name, or "message"."""
    subject = block.get("subject") or ""
    if isinstance(subject, (list, tuple)):
        subject = " ".join(str(x) for x in subject)
    first = str(subject).strip().splitlines()[0] if str(subject).strip() else ""
    kind = block.get("kind")
    if kind == "edit":
        return first or "-"
    if kind == "command":
        return f"`{first.split()[0]}` command" if first else "-"
    return "outgoing message"


def _risk_source(site: Site) -> str:
    """``risk_source`` plus which part decided the final level (model or keyword signals)."""
    decided = (site.facts.get("risk_evidence") or {}).get("decided_by")
    base = site.risk_source or "unset"
    return f"{base} ({decided})" if decided and decided != base else base


def _owners(site: Mapping[str, Any]) -> str:
    """CODEOWNERS owners of a site's file ("unowned" when the repo has a CODEOWNERS file
    that names nobody for it, "-" when the repo has none)."""
    owners = (site.get("facts") or {}).get("owners")
    if owners is None:
        return "-"
    return ", ".join(owners) if owners else "unowned"


def _pct(x: Any) -> str:
    return f"{100.0 * float(x):.1f}%" if isinstance(x, (int, float)) else "-"


def _site_list(sites: list[Site] | Mapping[str, Site]) -> list[Site]:
    items = list(sites.values()) if isinstance(sites, Mapping) else list(sites)
    return sorted(items, key=lambda s: (s.path, s.line, s.id))


def _decision_dict(d: GuardDecision | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(d, Mapping):
        return dict(d)
    return d.to_dict()


def _capabilities(sie_usage: Mapping[str, Mapping[str, Any]], log: EventLog) -> list[dict[str, Any]]:
    """One row per SIE capability (encode, score, extract, classify, guard): usage counters
    merged with per-model call counts / ms from the ``sie.<capability>`` events.

    Sub-events such as ``sie.extract.item_fallback`` or ``sie.extract.schema_simplified`` are
    not capabilities: they are counted as notes on their capability's row. A capability is
    "mixed" when any of its items was answered by the offline fallback, even inside a live call.
    """
    from ariadne.core.sie import CAPABILITIES

    per_model: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    notes: dict[str, Counter[str]] = {}
    for ev in log.of("sie."):
        name = ev["event"][4:]
        cap, _, sub = name.partition(".")
        if cap not in CAPABILITIES:
            continue
        if sub:
            notes.setdefault(cap, Counter())[sub] += 1
            continue
        if "model" not in ev:
            continue
        key = (str(ev["model"]), str(ev.get("mode", "?")))
        agg = per_model.setdefault(cap, {}).setdefault(key, {"calls": 0, "items": 0, "ms": 0.0})
        agg["calls"] += 1
        agg["items"] += int(ev.get("n", 0) or 0)
        agg["ms"] += float(ev.get("ms", 0.0) or 0.0)

    caps: list[dict[str, Any]] = []
    for cap in [c for c in CAPABILITIES if c in sie_usage or c in per_model]:
        u = dict(sie_usage.get(cap, {}))
        models = [
            {"model": m, "mode": mode, "calls": int(a["calls"]), "items": int(a["items"]), "ms": round(a["ms"], 2)}
            for (m, mode), a in sorted(per_model.get(cap, {}).items())
        ]
        calls = int(u.get("calls", sum(m["calls"] for m in models)))
        live = int(u.get("live_calls", sum(m["calls"] for m in models if m["mode"] in ("live", "mixed"))))
        offline = int(u.get("offline_calls", sum(m["calls"] for m in models if m["mode"] == "offline")))
        offline_items = int(u.get("offline_items", 0))
        mode = u.get("mode") or ("unused" if calls == 0 else "live" if offline == 0 and not offline_items else
                                 "offline" if live == 0 else "mixed")
        caps.append({
            "capability": cap,
            "mode": mode,
            "calls": calls,
            "items": int(u.get("items", sum(m["items"] for m in models))),
            "total_ms": round(float(u.get("total_ms", sum(m["ms"] for m in models))), 2),
            "live_calls": live,
            "offline_calls": offline,
            "offline_items": offline_items,
            "fallbacks": int(u.get("fallbacks", 0)),
            "models": models,
            "notes": dict(sorted(notes.get(cap, Counter()).items())),
        })
    return caps


def _guard_blocks(log: EventLog) -> list[dict[str, Any]]:
    """Every blocked command/message/edit recorded in the evidence log.

    The guard logs each decision itself (``guard.*`` with ``allowed``). The runner and editor
    also log ``act.edit.blocked`` / ``act.batch.blocked`` for the same refusals; those are only
    used when the log holds no guard decisions at all, so one refusal is never counted twice.
    """
    guard_events = [ev for ev in log.events if ev["event"].startswith("guard.") and "allowed" in ev]
    if guard_events:
        return [{
            "event": ev["event"],
            "kind": ev.get("kind") or ev["event"].split(".", 1)[1],
            "subject": ev.get("subject") or ev.get("argv") or "",
            "policy": ev.get("policy", ""),
            "reasons": ev.get("reasons", []),
        } for ev in guard_events if ev["allowed"] is False]
    blocks: list[dict[str, Any]] = []
    for ev in log.events:
        name = ev["event"]
        if name == "act.edit.blocked":
            blocks.append({
                "event": name,
                "kind": "edit",
                "subject": f"{ev.get('path', '?')}:{ev.get('start_line', '?')}",
                "policy": ev.get("policy", ""),
                "reasons": ev.get("reasons", []) or [ev.get("reason", "")],
            })
        elif name == "act.batch.blocked":
            blocks.append({
                "event": name,
                "kind": "edit",
                "subject": f"batch {ev.get('batch', '?')}",
                "policy": ev.get("policy", ""),
                "reasons": [ev.get("reason", "")],
            })
    return blocks


def _planner_usage(plan: Plan, log: EventLog) -> dict[str, Any]:
    """Planner calls per (model, mode) and claude->offline fallbacks, from ``planner.*`` events."""
    per_model: dict[tuple[str, str], dict[str, int]] = {}
    for ev in log.of("planner.call"):
        agg = per_model.setdefault((str(ev.get("model", "?")), str(ev.get("mode", "?"))),
                                   {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        agg["calls"] += 1
        usage = ev.get("usage") if isinstance(ev.get("usage"), Mapping) else {}
        agg["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
        agg["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
    fallbacks = log.of("planner.fallback")
    return {
        "planner": plan.planner,
        "frontier": plan.planner.startswith("claude"),
        "models": [{"model": m, "mode": mode, **a} for (m, mode), a in sorted(per_model.items())],
        "calls": sum(a["calls"] for a in per_model.values()),
        "fallbacks": len(fallbacks),
        "fallback_purposes": dict(Counter(str(ev.get("purpose", "?")) for ev in fallbacks)),
    }


def _baseline_tests(log: EventLog) -> dict[str, Any] | None:
    ev = log.of("act.baseline")
    if not ev:
        return None
    return {k: v for k, v in ev[-1].items() if k not in ("ts", "event")}


def _recall_sections(eval_results: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Entries of ``eval_results`` that look like ``recall_report`` output (have a recall value)."""
    if not eval_results:
        return {}
    if "recall" in eval_results and isinstance(eval_results["recall"], (int, float)):
        return {"sites": dict(eval_results)}
    return {k: dict(v) for k, v in eval_results.items() if isinstance(v, Mapping) and "recall" in v}


def _baseline_cost(eval_results: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not eval_results:
        return None
    b = eval_results.get("baseline")
    return dict(b) if isinstance(b, Mapping) else None


def _usd(x: Any) -> str:
    return f"${float(x):.4f}" if isinstance(x, (int, float)) else "-"


def _flatten(d: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.extend(_flatten(v, key + "."))
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out.append((key, v))
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (str, int, float, bool)) for x in v):
            out.append((key, ", ".join(str(x) for x in v) if len(v) <= 8 else f"{len(v)} items"))
    return out


def _limitations(caps: list[dict[str, Any]], plan: Plan, planner: dict[str, Any], sites: list[Site],
                 recall: dict[str, dict[str, Any]], baseline: dict[str, Any] | None,
                 baseline_tests: dict[str, Any] | None) -> list[str]:
    out: list[str] = []
    offline = [c["capability"] for c in caps if c["mode"] == "offline"]
    mixed = [c for c in caps if c["mode"] == "mixed"]
    unused = [c["capability"] for c in caps if c["mode"] == "unused"]
    if offline:
        out.append(
            "These capabilities ran on deterministic offline fallbacks, not SIE models: "
            + ", ".join(offline) + ". Their quality is a lexical/heuristic baseline, not SIE's."
        )
    for c in mixed:
        out.append(
            f"`{c['capability']}` was mixed: {c['live_calls']} live SIE call(s), {c['offline_calls']} offline "
            f"call(s), {c.get('offline_items', 0)} item(s) answered by the offline fallback "
            f"({c['fallbacks']} fallback(s) after a live error)."
        )
    if unused:
        out.append("Not exercised in this run: " + ", ".join(unused) + ".")
    if not planner["frontier"]:
        out.append(
            f"Planner ran as `{plan.planner}`: edits come from the spec's mechanical rewrite rules, "
            "so sites no rule matches are skipped rather than rewritten by a frontier model."
        )
    elif planner["fallbacks"]:
        out.append(
            f"The `{plan.planner}` planner failed {planner['fallbacks']} time(s) "
            f"({', '.join(f'{k} x{v}' for k, v in planner['fallback_purposes'].items())}); "
            "those steps fell back to the offline rewrite rules."
        )
    risk_sources = Counter(s.risk_source or "unset" for s in sites)
    if risk_sources.get("offline-heuristic"):
        out.append(f"{risk_sources['offline-heuristic']} site(s) got risk labels from the offline keyword heuristic.")
    unverified = [b.id for b in plan.batches if b.status == "kept" and b.test_result
                  and b.test_result.get("tests_ran") is False]
    if unverified:
        out.append("Kept without test verification (no tests collected): batches " + ", ".join(unverified) + ".")
    if baseline_tests is not None and baseline_tests.get("error"):
        out.append(
            f"The baseline test run was unusable ({_cell(baseline_tests['error'], 200)}), "
            "so no batch could be test-gated."
        )
    elif baseline_tests is not None and not baseline_tests.get("passed"):
        out.append(
            "The target's test suite was already red before any edit; batches were gated on "
            "'no new failures', which is weaker than a green gate."
        )
    elif baseline_tests is None and any(b.status != "pending" for b in plan.batches):
        out.append("No baseline test run is recorded in the evidence log.")
    pending = [s for s in sites if s.status == "pending"]
    if pending:
        out.append(f"{len(pending)} site(s) were never attempted (dry run or not batched).")
    if not recall:
        out.append("No ground-truth evaluation was run, so recall and precision are unknown for this run.")
    for name, r in recall.items():
        if r.get("n_truth") == 0:
            out.append(f"Ground truth found no usages for `{name}`, so its recall is vacuous, not evidence.")
        missed = r.get("missed") or []
        if missed:
            out.append(f"Recall ({name}): {len(missed)} ground-truth usage(s) were missed; see the evaluation section.")
    if baseline is not None:
        out.append("The frontier-only cost/latency baseline is an estimate from token counts and list "
                   "pricing, not a measured run of a frontier-only agent.")
    out.append(
        "Ground truth covers static import/attribute usage found by AST; dynamic access "
        "(getattr, string imports, re-exports through other packages) is outside it."
    )
    return out


def _render_md(data: dict[str, Any]) -> str:
    spec: dict[str, Any] = data["spec"]
    s = data["summary"]
    L: list[str] = []
    L.append(f"# Ariadne migration: {spec['title']}")
    L.append("")
    description = " ".join(spec["description"].split())
    L.append(f"Spec `{spec['id']}`" + (f": {description}" if description else "."))
    L.append("")
    L.append(f"- Source API: {_cell(spec['source_api'])}")
    L.append(f"- Target API: {_cell(spec['target_api'])}")
    L.append(f"- Planner: `{data['planner']}`")
    L.append(f"- SIE mode: {s['sie_mode']}")
    L.append("")

    L.append("## Summary")
    L.append("")
    sc = s["site_status"]
    L.append(
        f"Ariadne confirmed **{s['n_sites']}** affected site(s) in **{s['n_files']}** file(s). "
        f"**{sc.get('applied', 0)}** applied, **{sc.get('rolled_back', 0)}** rolled back, "
        f"**{sc.get('skipped', 0)}** skipped, **{sc.get('failed', 0)}** failed, "
        f"**{sc.get('pending', 0)}** not attempted."
    )
    bs = s["batch_status"]
    L.append("")
    L.append(
        f"Batches: {s['n_batches']} total; {bs.get('kept', 0)} kept, {bs.get('rolled_back', 0)} rolled back, "
        f"{bs.get('skipped', 0)} skipped, {bs.get('pending', 0)} pending."
    )
    if data["baseline_tests"] is not None:
        bt = data["baseline_tests"]
        L.append("")
        L.append(f"Baseline tests before any edit: {'green' if bt.get('passed') else 'RED'}"
                 f" ({_cell(bt.get('summary') or bt.get('error') or 'no summary')}).")
    L.append("")
    L.append(f"SIE capabilities live: {_cell(s['live_capabilities'])}. "
             f"Offline fallback: {_cell(s['offline_capabilities'])}. "
             f"Mixed: {_cell(s['mixed_capabilities'])}.")
    if data["plan_notes"]:
        L.append("")
        L.append("Plan notes: " + "; ".join(_cell(n) for n in data["plan_notes"].splitlines() if n.strip()))
    L.append("")

    L.append("## Capabilities: SIE live vs offline")
    L.append("")
    rows = []
    for c in data["capabilities"]:
        models = "; ".join(f"{m['model']} ({m['mode']}, {m['calls']} calls, {m['ms']:.0f} ms)"
                           for m in c["models"]) or "-"
        notes = ", ".join(f"{k} x{v}" for k, v in c.get("notes", {}).items()) or "-"
        rows.append([c["capability"], c["mode"].upper() if c["mode"] in ("live", "offline") else c["mode"],
                     models, c["calls"], c["items"], f"{c['total_ms']:.0f}", c["live_calls"],
                     c["offline_calls"], c.get("offline_items", 0), c["fallbacks"], notes])
    pu = data["planner_usage"]
    pmodels = "; ".join(f"{m['model']} ({m['mode']}, {m['calls']} calls, "
                        f"{m['input_tokens']} in / {m['output_tokens']} out tokens)" for m in pu["models"])
    frontier_calls = sum(m["calls"] for m in pu["models"] if m["mode"] != "offline-rules")
    rows.append(["planner (frontier LLM)",
                 ("claude" if not pu["fallbacks"] else "mixed") if pu["frontier"] else "OFFLINE",
                 pmodels or data["planner"], pu["calls"], "-", "-", frontier_calls,
                 pu["calls"] - frontier_calls, "-", pu["fallbacks"], "-"])
    L += _table(["Capability", "Mode", "Model ids (mode, calls, ms)", "Calls", "Items", "Total ms",
                 "Live calls", "Offline calls", "Offline items", "Fallbacks", "Notes"], rows)
    L.append("")
    L.append("OFFLINE rows used Ariadne's deterministic local fallbacks (named `offline-*`), not SIE. "
             "\"Offline items\" counts items the local fallback answered, including single items inside a "
             "live call (e.g. an input too long for the model); a capability with any such item is `mixed`.")
    L.append("")

    L.append("## Risk")
    L.append("")
    L += _table(["Risk", "Sites", "Applied", "Rolled back", "Skipped", "Failed", "Pending", "Tags"],
                [[lv, r["sites"], r["applied"], r["rolled_back"], r["skipped"], r["failed"], r["pending"],
                  ", ".join(f"{t} x{n}" for t, n in r["tags"].items()) or "-"]
                 for lv, r in data["risk_table"].items()])
    L.append("")
    L.append("Risk label source: " + (", ".join(f"{k} x{v}" for k, v in s["risk_sources"].items()) or "-") + ".")
    L.append("")

    L.append("## Batches")
    L.append("")
    brows = []
    for b in data["batches"]:
        tr = b["test_result"] or {}
        tests = "-" if not tr else (
            f"{'pass' if tr.get('gate_passed', tr.get('passed')) else 'FAIL'}"
            f"{' (' + str(tr.get('gate')) + ' gate)' if tr.get('gate') else ''}: "
            f"{tr.get('summary') or 'no summary'}; {float(tr.get('duration_s', 0.0)):.1f}s"
        )
        brows.append([b["id"], b["risk"], b["status"], len(b["site_ids"]), len(b["edits"]),
                      _cell(tests, 160), _cell(b["notes"], 160)])
    L += _table(["Batch", "Risk", "Status", "Sites", "Edits", "Tests", "Notes"], brows) if brows else ["No batches."]
    L.append("")

    applied = [x for x in data["sites"] if x["status"] == "applied"]
    L.append(f"## Sites changed ({len(applied)})")
    L.append("")
    if applied:
        L += _table(["Location", "Risk", "Batch", "Owners", "Confirmed by", "Code"],
                    [[f"{x['path']}:{x['line']}", x["risk"], data["site_batch"].get(x["id"], "-"),
                      _owners(x), x["confirmed_by"], _code(x["snippet"])] for x in applied])
    else:
        L.append("No sites were changed.")
    L.append("")

    not_done = [x for x in data["sites"] if x["status"] in ("rolled_back", "skipped", "failed", "pending")]
    L.append(f"## Skipped, rolled back or not attempted ({len(not_done)})")
    L.append("")
    if not_done:
        L += _table(["Location", "Status", "Risk", "Batch", "Owners", "Reason"],
                    [[f"{x['path']}:{x['line']}", x["status"], x["risk"], data["site_batch"].get(x["id"], "-"),
                      _owners(x),
                      _cell(x["skip_reason"] or ("not attempted" if x["status"] == "pending" else "-"), _REASON_MAX)]
                     for x in not_done])
    else:
        L.append("None: every confirmed site was applied." if data["sites"] else "None.")
    L.append("")

    L.append(f"## Guard blocks ({len(data['guard_blocks'])})")
    L.append("")
    if data["guard_blocks"]:
        L += _table(["Kind", "Target", "Policy", "Reasons"],
                    [[g["kind"], _cell(_block_target(g), 120), g["policy"] or "-", _cell(g["reasons"], 200)]
                     for g in data["guard_blocks"]])
        L.append("")
        L.append("The blocked command lines and edit text are kept out of this body (quoting them here "
                 "would trip the guard on the PR body itself); they are in `report.json` under `guard_blocks`.")
    else:
        L.append("No command, message or edit was blocked in this run.")
    L.append("")

    L.append("## Recall and precision vs ground truth")
    L.append("")
    if data["recall"]:
        rows = []
        for name, r in data["recall"].items():
            rows.append([name, _pct(r.get("recall")), _pct(r.get("precision")), r.get("n_truth", "-"),
                         r.get("n_predicted", "-"), r.get("tp", "-"), r.get("fp", "-"),
                         len(r.get("missed") or []), r.get("unit", "-")])
        L += _table(["Stage", "Recall", "Precision", "Truth", "Predicted", "TP", "FP", "Missed", "Unit"], rows)
        L.append("")
        L.append("Truth = AST usages of the source API (for `sites_vs_grep`: every non-comment line that "
                 "names a source module, as `grep -w` lists it, docstrings included, so its recall is a lower "
                 "bound); Predicted = distinct predicted lines/spans; TP = truth usages matched; "
                 "FP = predictions matching no truth usage.")
        if "retrieval_semantic" in data["recall"]:
            L.append("")
            L.append("`retrieval` is the merged candidate set. `retrieval_semantic` keeps only chunks some "
                     "semantic query found (SIE hybrid search + rerank alone); `retrieval_lexical` only the "
                     "exact-token safety net's. The merged recall is what the pipeline acts on; the semantic "
                     "row shows how much of it SIE retrieval carries by itself.")
        for name, r in data["recall"].items():
            if name == "sites_vs_grep":
                continue  # grep lines include docstring/comment-free text mentions; listing them is noise
            missed = r.get("missed") or []
            if missed:
                L.append("")
                L.append(f"Missed by {name} (first 20 of {len(missed)}):")
                L.append("")
                L += [f"- {_cell(_loc(m))}" for m in missed[:20]]
    else:
        L.append("Not evaluated in this run.")
    L.append("")

    L.append("## Cost and latency vs frontier-only baseline")
    L.append("")
    L.append(f"SIE path: {s['sie_total_calls']} call(s), {s['sie_total_ms']:.0f} ms total model time "
             f"({s['sie_live_ms']:.0f} ms live SIE, {s['sie_offline_ms']:.0f} ms offline fallback).")
    L.append("")
    cb = data["cost_baseline"]
    if cb and isinstance(cb.get("baseline"), Mapping) and isinstance(cb.get("sie_path"), Mapping):
        fb, sp, sv = cb["baseline"], cb["sie_path"], cb.get("savings") or {}
        L.append(f"Frontier model: `{cb.get('model', '?')}`; tokens counted by {cb.get('token_method', '?')}.")
        L.append("")
        if not sp.get("measured"):
            L.append("**This comparison is an estimate, not a measurement.** No frontier-only agent was run; "
                     "its tokens, cost and latency are computed from the repo size and list prices. The SIE "
                     "path's planner tokens are estimated too (see below), and they cover only the batches that "
                     "reached the planner.")
            L.append("")
        L += _table(["", "Frontier-only (estimate)", "Ariadne SIE path", "Frontier / SIE path"], [
            ["Requests / planner calls", fb.get("requests"), sp.get("planner_calls"), "-"],
            ["Input tokens", fb.get("input_tokens"), sp.get("input_tokens"), sv.get("input_token_ratio")],
            ["Output tokens", fb.get("output_tokens"), sp.get("output_tokens"), "-"],
            ["Cost (USD)", _usd(fb.get("cost_usd")), _usd(sp.get("cost_usd")), sv.get("cost_ratio")],
            ["Latency (s)", fb.get("latency_s"), sp.get("latency_s"), "-"],
        ])
        L.append("")
        L.append("SIE path tokens " + ("are measured." if sp.get("measured") else
                                       f"are not measured: {_cell(sp.get('basis') or 'no basis given')}."))
        assumptions = [a for a in cb.get("assumptions") or [] if isinstance(a, str)]
        if assumptions:
            L.append("")
            L.append("Assumptions:")
            L.append("")
            L += [f"- {' '.join(a.split())}" for a in assumptions]
    elif cb:
        L += _table(["Metric", "Value"], [[k, v] for k, v in _flatten(cb) if not k.endswith("_text")])
    else:
        L.append("No frontier-only baseline estimate was computed for this run.")
    L.append("")

    L.append("## Limitations")
    L.append("")
    for item in data["limitations"]:
        L.append(f"- {item}")
    L.append("")
    L.append(f"_Generated by Ariadne at {data['generated_at']}. Evidence: `events.jsonl` in the run directory._")
    L.append("")
    return "\n".join(L)


def _redact_tree(value: Any) -> Any:
    """Return a copy of a JSON-like tree with secrets redacted from every string, keys included."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, Mapping):
        return {_redact_tree(k) if isinstance(k, str) else k: _redact_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_redact_tree(v) for v in value]
    return value


def write_report(
    run_dir: str | Path,
    spec: MigrationSpec,
    plan: Plan,
    sites: list[Site] | Mapping[str, Site],
    eval_results: dict[str, Any] | None,
    sie_usage: Mapping[str, Mapping[str, Any]],
    log: EventLog = NULL_LOG,
    guard: MessageGuard | None = None,
) -> tuple[Path, Path]:
    """Write ``report.md`` and ``report.json`` into ``run_dir``; return their paths.

    ``sites`` may be a list or an id -> Site mapping. ``eval_results`` may hold
    ``recall_report`` dicts (any key whose value has a ``recall`` field, or a single
    recall dict) and a ``baseline`` dict from the frontier-only estimator.
    ``sie_usage`` is ``SIE.usage()``; per-model ids, call counts and ms come from the
    ``sie.<capability>`` events in ``log``. If ``guard`` is given, the PR body is passed
    through ``guard.check_message``; when blocked, ``report.md`` holds only a notice.
    """
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    site_list = _site_list(sites)

    site_batch: dict[str, str] = {}
    for b in plan.batches:
        for sid in b.site_ids:
            site_batch.setdefault(sid, b.id)

    caps = _capabilities(sie_usage, log)
    used = [c for c in caps if c["mode"] != "unused"]
    modes = {c["mode"] for c in used}
    sie_mode = ("live" if modes == {"live"} else "offline" if modes == {"offline"} else
                "mixed" if modes else "unused")
    live_ms = sum(m["ms"] for c in caps for m in c["models"] if m["mode"] == "live")
    offline_ms = sum(m["ms"] for c in caps for m in c["models"] if m["mode"] == "offline")

    risk_table: dict[str, dict[str, Any]] = {}
    for lv in RISK_LEVELS:
        at = [x for x in site_list if x.risk == lv]
        row: dict[str, Any] = {"sites": len(at)}
        row.update({st: sum(1 for x in at if x.status == st) for st in SITE_STATUSES})
        row["tags"] = dict(Counter(t for x in at for t in x.tags).most_common())
        risk_table[lv] = row

    recall = _recall_sections(eval_results)
    cost_baseline = _baseline_cost(eval_results)
    baseline_tests = _baseline_tests(log)
    planner = _planner_usage(plan, log)

    data: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "spec": spec.to_dict(),
        "planner": plan.planner,
        "planner_usage": planner,
        "plan_notes": plan.notes,
        "summary": {
            "n_sites": len(site_list),
            "n_files": len({x.path for x in site_list}),
            "site_status": {st: sum(1 for x in site_list if x.status == st) for st in SITE_STATUSES},
            "n_batches": len(plan.batches),
            "batch_status": dict(Counter(b.status for b in plan.batches)),
            "sie_mode": sie_mode,
            "live_capabilities": [c["capability"] for c in caps if c["mode"] == "live"],
            "offline_capabilities": [c["capability"] for c in caps if c["mode"] == "offline"],
            "mixed_capabilities": [c["capability"] for c in caps if c["mode"] == "mixed"],
            "risk_sources": dict(Counter(_risk_source(x) for x in site_list)),
            "confirmed_by": dict(Counter(e for x in site_list for e in x.confirmed_by)),
            "sie_total_calls": sum(c["calls"] for c in caps),
            "sie_total_ms": round(sum(c["total_ms"] for c in caps), 2),
            "sie_live_ms": round(live_ms, 2),
            "sie_offline_ms": round(offline_ms, 2),
        },
        "capabilities": caps,
        "risk_table": risk_table,
        "batches": [b.to_dict() for b in plan.batches],
        "site_batch": site_batch,
        "sites": [x.to_dict() for x in site_list],
        "guard_blocks": _guard_blocks(log),
        "baseline_tests": baseline_tests,
        "recall": recall,
        "cost_baseline": cost_baseline,
        "eval_results": eval_results or {},
        "limitations": _limitations(caps, plan, planner, site_list, recall, cost_baseline, baseline_tests),
    }

    body = _render_md(data)
    pr_guard: dict[str, Any] | None = None
    if guard is not None:
        try:
            pr_guard = _decision_dict(guard.check_message(body))
        except Exception as exc:  # a guard that cannot decide must not let the body through
            pr_guard = {"allowed": False, "kind": "message", "subject": "", "policy": "guard-error",
                        "reasons": [f"guard.check_message failed: {type(exc).__name__}: {exc}"[:_REASON_MAX]],
                        "model_score": None}
        if not pr_guard.get("allowed", False):
            body = (
                f"# Ariadne migration: {spec.title}\n\n"
                "**The guard blocked this PR body; it was not written.**\n\n"
                f"- Policy: {_cell(pr_guard.get('policy') or '-')}\n"
                f"- Reasons: {_cell(pr_guard.get('reasons') or [])}\n\n"
                "Structured results are in `report.json`; review them before opening a PR.\n"
            )
    data["pr_body_guard"] = pr_guard
    log.event("report.guard", checked=guard is not None,
              allowed=None if pr_guard is None else pr_guard.get("allowed"),
              policy=None if pr_guard is None else pr_guard.get("policy"))

    md_path = out_dir / "report.md"
    json_path = out_dir / "report.json"
    # Secrets are never written: the guard screens the PR body, but spec text, snippets, plan
    # notes and eval results reach report.json (and an unguarded report.md) verbatim otherwise.
    md_path.write_text(redact(body), encoding="utf-8")
    json_path.write_text(json.dumps(_redact_tree(data), indent=2, default=str) + "\n", encoding="utf-8")
    log.event("report.written", md=str(md_path), json=str(json_path), n_sites=len(site_list),
              sie_mode=sie_mode, pr_body_allowed=None if pr_guard is None else pr_guard.get("allowed"))
    return md_path, json_path
