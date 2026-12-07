"""Explain one site of a run: everything Ariadne knew and did about it, in one place.

Usage::

    ariadne explain --run runs/offline-migrate-final --site 'simple_salesforce/api.py::Salesforce.__init__::40#120'
    ariadne explain --run RUN --site simple_salesforce/api.py:120            # path:line works too
    ariadne explain --run RUN --site SITE --format json --context 8
    ariadne explain --run RUN --site SITE --repo path/to/clone               # code from a clone

For the site it reports (all read-only, from the run dir):

* **code**       the lines around the site, from the run's pre-run ``baseline/`` snapshot, else a
  per-batch ``snapshots/`` copy, else the repo (``--repo`` or the one in summary.json; marked
  ``repo`` since it may have changed after the run);
* **retrieval**  the candidate chunk's rank, dense / sparse / fused / rerank scores and matched
  queries (``candidates.json``), plus the extract stage's verdict for the chunk (``events.jsonl``);
* **facts**      the extracted facts and which stages confirmed the site;
* **risk**       level, score, source, tags and the risk signals that raised it;
* **batch**      the batch it was planned in (risk, size, status, notes) with its test-gate result;
* **edits**      the planned edits that touch it (lines, before / after, rationale);
* **outcome**    final status and skip reason, and the act events of its batch.

``--site`` takes a site id, or ``path:line``. An unknown site exits 2 and suggests the closest
ids (difflib). Text by default; ``--format json`` for the structured record. Source text and
log text pass through ``guard.policy.redact``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path
from typing import Any

from ariadne.features._shared import as_dict as _dict

FEATURE = {
    "name": "explain",
    "summary": "explain one site of a run: code context, retrieval scores, facts, risk reasons, batch, "
               "planned edit before/after, test gate and final status (text or JSON)",
    "commands": ["explain"],
}

DEFAULTS: dict[str, Any] = {"context": 5, "max_queries": 8}
_PATH_LINE_RE = re.compile(r"^(?P<path>.+?):(?P<line>\d+)$")


def _read_json(path: Path) -> Any:
    """Parsed JSON of ``path``, or None when the file is missing; bad JSON is an input error."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e


def load_sites(run: Path) -> list[dict[str, Any]]:
    """The run's sites (``sites.json``, else ``report.json['sites']``)."""
    from ariadne.features.residue_scan import load_run_sites

    return load_run_sites(run)


def load_batches(run: Path) -> list[dict[str, Any]]:
    """Batches from ``plan.json`` (final statuses are written back), else ``report.json``."""
    for name in ("plan.json", "report.json"):
        data = _read_json(run / name)
        if isinstance(data, dict) and isinstance(data.get("batches"), list):
            return [b for b in data["batches"] if isinstance(b, dict)]
    return []


def load_events(run: Path) -> list[dict[str, Any]]:
    """Events from ``events.jsonl``; malformed lines are skipped."""
    path = run / "events.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict) and isinstance(ev.get("event"), str):
            out.append(ev)
    return out


def _key(site: dict[str, Any]) -> str:
    return f"{site['path']}:{site['line']}"


def find_site(sites: list[dict[str, Any]], query: str) -> dict[str, Any]:
    """The site whose id (or ``path:line``) is ``query``; ValueError with suggestions otherwise."""
    query = query.strip()
    for s in sites:
        if str(s.get("id", "")) == query:
            return s
    m = _PATH_LINE_RE.match(query)
    if m:
        hits = [s for s in sites if s["path"] == m["path"] and s["line"] == int(m["line"])]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"{query} matches {len(hits)} sites; pass one of: "
                             + ", ".join(str(s.get("id")) for s in hits))
    pool = [str(s.get("id", "")) for s in sites] + [_key(s) for s in sites]
    close = difflib.get_close_matches(query, pool, n=5, cutoff=0.5)
    hint = f"; did you mean: {', '.join(close)}" if close else f"; the run has {len(sites)} site(s)"
    raise ValueError(f"unknown site {query!r}{hint}")


def _snapshot_files(run: Path, rel: str) -> list[tuple[str, Path]]:
    """(source label, file) candidates for ``rel``: baseline snapshots first, then batch snapshots."""
    out: list[tuple[str, Path]] = []
    for label, root in (("baseline", run / "baseline" / "snapshots"), ("snapshot", run / "snapshots")):
        if root.is_dir():
            for snap in sorted(p for p in root.iterdir() if p.is_dir()):
                base = (snap / "files").resolve()
                f = (base / rel).resolve()
                if f.is_file() and f.is_relative_to(base):  # a site path like ../../x must not escape
                    out.append((f"{label}:{snap.name}", f))
    return out


def recorded_repo(run: Path) -> Path | None:
    """The target repo recorded in the run's summary.json / report.json, if any."""
    for name in ("summary.json", "report.json"):
        data = _read_json(run / name)
        if isinstance(data, dict) and isinstance(data.get("repo"), str) and data["repo"]:
            return Path(data["repo"])
    return None


def code_context(run: Path, site: dict[str, Any], repo: Path | None, context: int) -> dict[str, Any]:
    """Lines ``line-context .. line+context`` of the site's file and where they came from."""
    from ariadne.guard.policy import redact

    rel = site["path"]
    sources = _snapshot_files(run, rel)
    repo = repo or recorded_repo(run)
    if repo is not None:
        f = (repo / rel).resolve()
        if f.is_file() and f.is_relative_to(repo.resolve()):
            sources.append(("repo", f))
    for label, path in sources:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        line = int(site["line"])
        lo, hi = max(1, line - context), min(len(lines), line + context)
        return {"source": label, "file": str(path), "start": lo, "end": hi, "line": line,
                "lines": [{"n": n, "text": redact(lines[n - 1]), "site": n == line} for n in range(lo, hi + 1)],
                "line_in_file": 1 <= line <= len(lines)}
    return {"source": None, "file": None, "lines": [],
            "note": "file not found in baseline/, snapshots/ or the repo"}


def retrieval(run: Path, site: dict[str, Any], events: list[dict[str, Any]], max_queries: int) -> dict[str, Any]:
    """Candidate rank and scores of the site's chunk, plus the extract verdict for it."""
    from ariadne.guard.policy import redact

    data = _read_json(run / "candidates.json")
    cands = data.get("candidates") if isinstance(data, dict) else data if isinstance(data, list) else None
    out: dict[str, Any] = {"chunk_id": site.get("chunk_id", ""), "found": False}
    for rank, c in enumerate(cands or [], 1):
        if isinstance(c, dict) and c.get("chunk_id") == site.get("chunk_id"):
            queries = [redact(str(q)) for q in c.get("matched_queries") or []]
            out.update(found=True, rank=rank, n_candidates=len(cands), lines=[c.get("start_line"), c.get("end_line")],
                       **{k: c.get(k) for k in ("dense_score", "sparse_score", "fused_score", "rerank_score")},
                       n_matched_queries=len(queries), matched_queries=queries[:max_queries])
            break
    extract = [e for e in events if e["event"] == "extract.chunk" and e.get("chunk_id") == site.get("chunk_id")]
    if extract:
        e = extract[-1]
        out["extract"] = {k: e.get(k) for k in ("outcome", "ast_lines", "model_positive", "extract_mode")}
    if cands is None:
        out["note"] = "no candidates.json in the run"
    return out


def risk_section(site: dict[str, Any]) -> dict[str, Any]:
    """Risk level, score, source, tags and the evidence signals behind them."""
    evidence = _dict(_dict(site.get("facts")).get("risk_evidence"))
    return {"level": site.get("risk"), "score": site.get("risk_score"), "source": site.get("risk_source"),
            "tags": list(site.get("tags") or []), "signals": list(evidence.get("signals") or []),
            "signal_level": evidence.get("signal_level"),
            "raised_by_signals": bool(evidence.get("raised_by_signals"))}


def batch_section(batches: list[dict[str, Any]], site_id: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """(batch summary, edits touching the site) for the batch that holds ``site_id``."""
    from ariadne.guard.policy import redact

    for b in batches:
        if site_id not in (b.get("site_ids") or []):
            continue
        edits = [{"path": e.get("path"), "start_line": e.get("start_line"), "end_line": e.get("end_line"),
                  "before": redact(str(e.get("old_text", ""))), "after": redact(str(e.get("new_text", ""))),
                  "rationale": redact(str(e.get("rationale", ""))), "shared_with": len(e.get("site_ids") or []) - 1}
                 for e in b.get("edits") or [] if isinstance(e, dict) and site_id in (e.get("site_ids") or [])]
        tr = _dict(b.get("test_result"))
        test = None
        if tr:
            test = {k: tr.get(k) for k in ("gate", "passed", "gate_passed", "returncode", "duration_s",
                                           "n_passed", "n_failed", "n_errors") if k in tr}
            test["summary"] = redact(str(tr.get("summary", "")))
            test["new_failures"] = [redact(str(x)) for x in tr.get("new_failures") or []]
            if tr.get("error"):
                test["error"] = redact(str(tr["error"]))
        return {"id": b.get("id"), "risk": b.get("risk"), "status": b.get("status"),
                "n_sites": len(b.get("site_ids") or []), "n_edits": len(b.get("edits") or []),
                "notes": redact(str(b.get("notes", ""))), "test_result": test}, edits
    return None, []


def batch_events(events: list[dict[str, Any]], batch_id: str | None, site_id: str) -> list[dict[str, Any]]:
    """The act events of the site's batch and the edit events that name the site."""
    from ariadne.guard.policy import redact

    keep = []
    for e in events:
        name = e["event"]
        if (name.startswith("act.batch.") and batch_id and e.get("batch") == batch_id) or \
                (name == "act.edit.applied" and site_id in (e.get("site_ids") or [])):
            row = {"event": name, "ts": e.get("ts")}
            for k in ("stage", "reason", "files", "n_edits", "path"):
                if k in e:
                    row[k] = redact(str(e[k])) if isinstance(e[k], str) else e[k]
            keep.append(row)
    return keep


def explain(run: Path, site_query: str, *, repo: Path | None = None, context: int = 5,
            max_queries: int = 8) -> dict[str, Any]:
    """The full explanation record of one site of ``run``."""
    from ariadne.guard.policy import redact

    if not run.is_dir():
        raise ValueError(f"run dir not found: {run}")
    if context < 0:
        raise ValueError("--context must be >= 0")
    site = find_site(load_sites(run), site_query)
    sid = str(site.get("id") or _key(site))
    events = load_events(run)
    batch, edits = batch_section(load_batches(run), sid)
    facts = {k: v for k, v in _dict(site.get("facts")).items() if k != "risk_evidence"}
    return {
        "run": str(run),
        "site": {"id": sid, "path": site["path"], "line": site["line"], "chunk_id": site.get("chunk_id", ""),
                 "snippet": redact(str(site.get("snippet", "")))},
        "code": code_context(run, site, repo, context),
        "retrieval": retrieval(run, site, events, max_queries),
        "facts": json.loads(redact(json.dumps(facts, default=str))),
        "confirmed_by": list(site.get("confirmed_by") or []),
        "risk": risk_section(site),
        "batch": batch,
        "edits": edits,
        "outcome": {"status": site.get("status"), "skip_reason": redact(str(site.get("skip_reason", ""))),
                    "events": batch_events(events, batch["id"] if batch else None, sid)},
    }


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return "-" if v is None else str(v)


def _indent(text: str, prefix: str) -> list[str]:
    return [prefix + ln for ln in (text.splitlines() or [""])]


def _text_code(code: dict[str, Any]) -> list[str]:
    if not code["lines"]:
        return [f"  ({code.get('note', 'no source')})"]
    out = [f"  from {code['source']}: {code['file']}"]
    width = len(str(code["end"]))
    for ln in code["lines"]:
        out.append(f"  {'>' if ln['site'] else ' '} {ln['n']:>{width}} | {ln['text']}")
    return out


def _text_retrieval(r: dict[str, Any]) -> list[str]:
    if not r["found"]:
        out = [f"  chunk {r['chunk_id']} is not among the run's candidates" + (f" ({r['note']})" if "note" in r else "")]
    else:
        out = [f"  chunk {r['chunk_id']} (lines {r['lines'][0]}-{r['lines'][1]})",
               f"  rank {r['rank']}/{r['n_candidates']}  fused {_fmt(r['fused_score'])}  dense {_fmt(r['dense_score'])}  "
               f"sparse {_fmt(r['sparse_score'])}  rerank {_fmt(r['rerank_score'])}",
               f"  matched {r['n_matched_queries']} quer{'y' if r['n_matched_queries'] == 1 else 'ies'}: "
               + "; ".join(r["matched_queries"])]
    if "extract" in r:
        e = r["extract"]
        out.append(f"  extract: {e['outcome']} (ast lines {e['ast_lines']}, model positive {e['model_positive']}, "
                   f"mode {e['extract_mode']})")
    return out


def _text_batch(batch: dict[str, Any] | None, edits: list[dict[str, Any]]) -> list[str]:
    if batch is None:
        return ["  not planned in any batch"]
    out = [f"  {batch['id']}: risk {batch['risk']}, {batch['n_sites']} site(s), {batch['n_edits']} edit(s), "
           f"status {batch['status']}"]
    if batch["notes"]:
        out += _indent(batch["notes"], "  notes: ")
    t = batch["test_result"]
    if t:
        out.append(f"  test gate ({t.get('gate', '-')}): {'passed' if t.get('gate_passed', t.get('passed')) else 'FAILED'}"
                   f" - {t['summary'] or 'no summary'}")
        out += [f"    new failure: {f}" for f in t["new_failures"]]
    else:
        out.append("  test gate: not run for this batch")
    for e in edits:
        out.append(f"  edit {e['path']}:{e['start_line']}-{e['end_line']}"
                   + (f" (shared with {e['shared_with']} other site(s))" if e["shared_with"] else ""))
        out += _indent(e["before"], "    - ") + _indent(e["after"], "    + ")
        if e["rationale"]:
            out.append(f"    why: {e['rationale']}")
    if not edits:
        out.append("  no edit touches this site")
    return out


def render_text(d: dict[str, Any]) -> str:
    """Human-readable explanation."""
    s, risk, oc = d["site"], d["risk"], d["outcome"]
    lines = [f"site {s['id']}", f"  {s['path']}:{s['line']}   {s['snippet'].strip()}", "", "code"]
    lines += _text_code(d["code"])
    lines += ["", "retrieval"] + _text_retrieval(d["retrieval"])
    lines += ["", f"facts (confirmed by {', '.join(d['confirmed_by']) or '-'})"]
    lines += [f"  {k}: {json.dumps(v, default=str)}" for k, v in d["facts"].items()] or ["  none"]
    lines += ["", "risk",
              f"  {risk['level']} (score {_fmt(risk['score'])}, source {risk['source'] or '-'})",
              f"  tags: {', '.join(risk['tags']) or '-'}",
              f"  signals: {', '.join(risk['signals']) or '-'}"
              + (" (raised the level)" if risk["raised_by_signals"] else "")]
    lines += ["", "batch"] + _text_batch(d["batch"], d["edits"])
    lines += ["", "outcome", f"  status: {oc['status']}"]
    if oc["skip_reason"]:
        lines += _indent(oc["skip_reason"], "  reason: ")
    lines += [f"  event {e['event']}" + (f": {e['reason']}" if e.get("reason") else "") for e in oc["events"]]
    return "\n".join(lines) + "\n"


def cmd_explain(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    opts = feature_config(_config(args), "explain", DEFAULTS)
    context = args.context if args.context is not None else int(opts["context"])
    repo = args.repo.expanduser().resolve() if args.repo else None
    d = explain(args.run.expanduser().resolve(), args.site, repo=repo, context=context,
                max_queries=int(opts["max_queries"]))
    if args.format == "json":
        _emit(d)
    else:
        print(render_text(d), end="")
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("explain", help="explain one site of a run: code, retrieval scores, facts, risk, batch, "
                                       "planned edit, test gate and final status")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, required=True, help="run directory (sites.json, plan.json, events.jsonl...)")
    p.add_argument("--site", required=True, help="site id, or path:line")
    p.add_argument("--repo", type=Path, default=None,
                   help="repo to read code from when the run has no snapshot of the file (default: the run's repo)")
    p.add_argument("--context", type=int, default=None, help="lines of code around the site (default 5)")
    p.add_argument("--format", choices=("text", "json"), default="text", help="output format (default: text)")
    p.set_defaults(func=cmd_explain)
