"""Review checklist: a reviewer's tick-box checklist (markdown or JSON) for one Ariadne run.

Usage::

    ariadne checklist --run runs/offline-migrate-final                 # markdown on stdout
    ariadne checklist --run RUN --format json                          # structured items
    ariadne checklist --run RUN --owner-split                          # one section per CODEOWNERS owner
    ariadne checklist --run RUN --owner-split --repo path/to/clone     # CODEOWNERS from that clone
    ariadne checklist --run RUN --spec specs/requests-to-httpx.json    # notes from this spec file
    ariadne checklist --run RUN --out /tmp/checklist.md                # write it; JSON summary on stdout

Sections, each made of ``- [ ]`` items a reviewer ticks off:

* **Breaking-change notes**  sentences of the spec description that warn about behaviour
  changes (``does not``, ``must``, ``by hand``, ``default`` ...) plus the notes of ``keep`` /
  ``manual`` rewrite rules;
* **Sensitive sites**        every high-risk site and every site tagged ``touches-auth`` or
  ``touches-money``, with status and batch (capped at ``max_sites`` per group);
* **Batches**                one item per batch (risk, status, sites, edits, files) with sub-items:
  read the edits and check the gate (kept), understand the rollback (rolled back), accept the
  skip reason (skipped), plus a call-out when the batch holds sensitive sites;
* **Rolled back and skipped** rollback reasons and skip reasons grouped with example locations;
* **Test evidence**          baseline, every gate run (batch, result, summary), new failures;
* **Sign-off**               reviewer / date lines and final confirmations.

``--owner-split`` groups batches and sensitive sites by owner, from ``facts.owners`` of the sites
or the CODEOWNERS file of ``--repo`` (default: the run's repo from ``summary.json``); each owner
gets a sign-off line. Without CODEOWNERS the split is skipped with a note.

All run text is secret-redacted (``guard.policy.redact``). The run is only read; ``--out`` is the
sole write. Exit 0 (2 on bad input). Config (``features.checklist``, optional): ``max_sites``,
``reason_chars``, ``examples``, ``note_keywords``.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ariadne.features._shared import md_cell_escape as _cell, one_line as _clean

FEATURE = {
    "name": "checklist",
    "summary": "reviewer checklist for a run: per-batch tick boxes, high-risk/auth/money sites, rollbacks and "
               "skips with reasons, test evidence, breaking-change notes, sign-off (md/JSON, CODEOWNERS split)",
    "commands": ["checklist"],
}

DEFAULTS: dict[str, Any] = {
    "max_sites": 25,
    "reason_chars": 160,
    "examples": 3,
    "note_keywords": ["note", "does not", "doesn't", "no longer", "must", "by hand", "manual", "may need",
                      "breaking", "by default", "default", "removed", "deprecated", "not supported",
                      "no equivalent", "no one-line equivalent", "behaviour", "behavior", "instead of"],
}
FORMATS: tuple[str, ...] = ("md", "json")
SENSITIVE: tuple[tuple[str, str], ...] = (("high-risk", "High-risk sites"), ("touches-auth", "Sites touching auth"),
                                          ("touches-money", "Sites touching money"))
UNOWNED = "(unowned)"
_RUN_ARTIFACTS = frozenset({"summary.json", "plan.json", "sites.json", "events.jsonl", "report.json",
                            "report.md", "eval.json", "diff.patch", "candidates.json"})
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(`\"'])")


def _loc(site: dict[str, Any]) -> str:
    return _clean(f"{site.get('path')}:{site.get('line')}")


def breaking_notes(spec: dict[str, Any], keywords: list[str]) -> list[dict[str, str]]:
    """Warning sentences from the spec description plus notes of keep/manual rules."""
    pats = [re.compile(r"\b" + re.escape(k.lower()) + r"\b") for k in keywords]
    out: list[dict[str, str]] = []
    for sentence in _SENTENCE_RE.split(" ".join(str(spec.get("description") or "").split())):
        if sentence and any(p.search(sentence.lower()) for p in pats):
            out.append({"source": "description", "text": _clean(sentence)})
    for rule in spec.get("rules") or []:
        if not isinstance(rule, dict) or not rule.get("note"):
            continue
        scope = str(rule.get("scope") or "")
        if scope in ("keep", "manual", "review") or (scope != "import" and not rule.get("replace")):
            out.append({"source": f"rule:{scope or 'manual'}", "text": _clean(rule["note"])})
    seen: set[str] = set()
    return [n for n in out if not (n["text"] in seen or seen.add(n["text"]))]


def site_groups(sites: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """``high-risk`` / ``touches-auth`` / ``touches-money`` -> sites (riskiest first)."""
    from ariadne.features._run_digest_data import risk_rank

    groups: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in SENSITIVE}
    for s in sorted(sites, key=lambda s: (*risk_rank(s), str(s.get("path")), s.get("line") or 0)):
        tags = {str(t) for t in s.get("tags") or []}
        if s.get("risk") == "high":
            groups["high-risk"].append(s)
        for tag in ("touches-auth", "touches-money"):
            if tag in tags:
                groups[tag].append(s)
    return groups


def owners_map(view: Any, repo: Path | None) -> tuple[dict[str, list[str]] | None, str]:
    """(path -> owners or None, note). Site facts first, then CODEOWNERS of ``repo`` / the run's repo."""
    known = {str(s.get("path")): [str(o) for o in (s.get("facts") or {}).get("owners")]
             for s in view.sites if isinstance((s.get("facts") or {}).get("owners"), list)}
    if known:
        return known, "owners from site facts"
    repo = repo or (Path(view.summary["repo"]) if view.summary.get("repo") else None)
    if repo is None or not Path(repo).is_dir():
        return None, "no repo to read CODEOWNERS from (pass --repo)"
    from ariadne.extract.schemas import find_codeowners_file, owners_for, parse_codeowners

    src = find_codeowners_file(Path(repo))
    if src is None:
        return None, "no CODEOWNERS file in the repo; owner split skipped"
    rules = parse_codeowners(src.read_text(encoding="utf-8", errors="replace"))
    paths = {str(s.get("path")) for s in view.sites} | {str(e.get("path")) for b in view.batches
                                                        for e in b.get("edits") or [] if isinstance(e, dict)}
    found = {p: owners_for(p, rules) for p in sorted(paths) if p and p != "None"}
    return {p: o for p, o in found.items() if o}, f"owners from {src.relative_to(Path(repo)).as_posix()}"


def _batch_item(b: dict[str, Any], by_id: dict[str, dict[str, Any]], reasons: dict[str, str],
                opts: dict[str, Any]) -> dict[str, Any]:
    sites = [by_id[i] for i in b.get("site_ids") or [] if i in by_id]
    edits = [e for e in b.get("edits") or [] if isinstance(e, dict)]
    files = sorted({_clean(e.get("path")) for e in edits if e.get("path")} or {_clean(s.get("path")) for s in sites})
    status = str(b.get("status") or "pending")
    tr = b.get("test_result") if isinstance(b.get("test_result"), dict) else {}
    lim = int(opts["reason_chars"])
    reason = _clean(reasons.get(str(b.get("id"))) or b.get("notes") or "", lim)
    checks: list[str] = []
    if status == "kept":
        checks.append(f"Read the {len(edits)} edit(s) in " + (", ".join(f"`{f}`" for f in files) or "-"))
        checks.append(f"Gate evidence: {_clean(tr.get('summary') or 'no test summary recorded', lim)}")
    elif status == "rolled_back":
        checks.append(f"Rollback reason understood: {reason or '-'}")
        new = [_clean(t) for t in tr.get("new_failures") or tr.get("failed_ids") or []]
        if new:
            checks.append("Failing tests looked at: " + ", ".join(f"`{t}`" for t in new[:5])
                          + (f" (+{len(new) - 5} more)" if len(new) > 5 else ""))
    elif status == "skipped":
        checks.append(f"Skip accepted (or follow-up filed): {reason or '-'}")
    else:
        checks.append("Batch never ran: decide whether to re-run the migration")
    tags = Counter(t for s in sites for t in s.get("tags") or [])
    n_high = sum(s.get("risk") == "high" for s in sites)
    flags = [f"{n_high} high-risk"] if n_high else []
    flags += [f"{tags[t]} {t}" for t in ("touches-auth", "touches-money") if tags.get(t)]
    if flags:
        checks.append("Sensitive: " + ", ".join(flags) + " site(s); have an owner look at them")
    return {"id": _clean(b.get("id")), "risk": _clean(b.get("risk") or "-"), "status": status, "sites": len(sites),
            "edits": len(edits), "files": files, "reason": reason, "checks": checks, "sensitive": flags,
            "paths": sorted({str(s.get("path")) for s in sites} | {str(e.get("path")) for e in edits})}


def skip_groups(sites: list[dict[str, Any]], opts: dict[str, Any]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sites:
        if s.get("status") in ("skipped", "failed", "pending"):
            groups[_clean(s.get("skip_reason") or "no reason recorded", int(opts["reason_chars"]))].append(s)
    return [{"reason": r, "count": len(v), "examples": [_loc(s) for s in v[:int(opts["examples"])]]}
            for r, v in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))]


def test_evidence(view: Any, opts: dict[str, Any]) -> dict[str, Any]:
    from ariadne.features._run_digest_data import final_tests

    lim = int(opts["reason_chars"])
    base = view.report.get("baseline_tests") if isinstance(view.report.get("baseline_tests"), dict) else None
    if base is None:
        base = next((e for e in view.events if e["event"] == "act.baseline"), None)
    gates = []
    for b in view.batches:
        tr = b.get("test_result") if isinstance(b.get("test_result"), dict) else {}
        if tr.get("summary") or tr.get("passed") is not None:
            gates.append({"batch": _clean(b.get("id")), "status": b.get("status"), "passed": tr.get("passed"),
                          "gate": tr.get("gate"), "summary": _clean(tr.get("summary"), lim),
                          "new_failures": [_clean(t) for t in tr.get("new_failures") or []]})
    return {"baseline": None if not base else {"passed": base.get("passed"), "summary": _clean(base.get("summary"), lim)},
            "gates": gates, "final": final_tests(view),
            "test_runs": sum(e["event"] == "act.tests" for e in view.events)}


def build(view: Any, opts: dict[str, Any], *, spec: dict[str, Any] | None = None,
          owners: dict[str, list[str]] | None = None, owner_note: str | None = None) -> dict[str, Any]:
    """The whole checklist as a JSON-ready dict (``owners`` set = owner split)."""
    spec = spec or view.spec
    by_id = {str(s.get("id")): s for s in view.sites}
    reasons = {str(e.get("batch")): str(e.get("reason") or "") for e in view.events
               if e["event"] in ("act.batch.rolled_back", "act.batch.skipped")}
    batches = [_batch_item(b, by_id, reasons, opts) for b in view.batches]
    groups = site_groups(view.sites)
    site_batch = {sid: _clean(b.get("id")) for b in view.batches for sid in b.get("site_ids") or []}
    cap = int(opts["max_sites"])
    sensitive = {k: {"total": len(v), "sites": [{"loc": _loc(s), "risk": s.get("risk"), "status": s.get("status"),
                                                 "batch": site_batch.get(str(s.get("id")), "-")} for s in v[:cap]]}
                 for k, v in groups.items()}
    out: dict[str, Any] = {
        "run": view.name, "spec": _clean(spec.get("id")), "title": _clean(spec.get("title")),
        "branch": _clean(view.summary.get("branch") or ""), "planner": _clean(view.plan.get("planner") or ""),
        "breaking_notes": breaking_notes(spec, list(opts["note_keywords"])),
        "sensitive": sensitive, "batches": batches,
        "rollbacks": [{"batch": b["id"], "risk": b["risk"], "reason": b["reason"]} for b in batches
                      if b["status"] == "rolled_back"],
        "skips": skip_groups(view.sites, opts), "tests": test_evidence(view, opts),
        "owner_split": None, "owner_note": owner_note,
    }
    if owners is not None:
        split: dict[str, dict[str, Any]] = defaultdict(lambda: {"batches": [], "sensitive": []})
        for b in batches:
            for o in sorted({o for p in b["paths"] for o in owners.get(p, [])} or {UNOWNED}):
                split[o]["batches"].append(b["id"])
        for s in sorted({id(s): s for v in groups.values() for s in v}.values(),
                        key=lambda s: (str(s.get("path")), s.get("line") or 0)):
            for o in owners.get(str(s.get("path")), []) or [UNOWNED]:
                split[o]["sensitive"].append(_loc(s))
        out["owner_split"] = {_clean(o): v for o, v in sorted(split.items(), key=lambda kv: (kv[0] == UNOWNED, kv[0]))}
    for b in batches:
        b.pop("paths")
    out["n_checks"] = count_checks(out)
    return out


def count_checks(c: dict[str, Any]) -> int:
    n = len(c["breaking_notes"]) + sum(len(g["sites"]) for g in c["sensitive"].values())
    n += sum(1 + len(b["checks"]) for b in c["batches"]) + len(c["skips"]) + 1 + len(SIGN_OFF)
    return n + (len(c["owner_split"]) if c["owner_split"] else 0)


SIGN_OFF = ("Every kept edit was read and is correct",
            "Sensitive (high-risk / auth / money) sites were reviewed by their owners",
            "Rolled-back batches and skips have follow-up issues or are accepted as-is",
            "Breaking-change notes were communicated to the affected teams")


def _gate_word(passed: Any) -> str:
    return {True: "pass", False: "FAIL"}.get(passed, "?")


def render_md(c: dict[str, Any]) -> str:
    out = [f"# Review checklist: {c['title'] or c['spec']}", "",
           f"Run `{c['run']}` · spec `{c['spec']}`" + (f" · branch `{c['branch']}`" if c["branch"] else "")
           + (f" · planner `{c['planner']}`" if c["planner"] else ""), ""]
    out += ["## Breaking-change notes", ""]
    out += [f"- [ ] Acknowledged ({n['source']}): {n['text']}" for n in c["breaking_notes"]] or \
        ["_The spec states no behaviour changes._"]
    out += ["", "## Sensitive sites", ""]
    for key, label in SENSITIVE:
        g = c["sensitive"][key]
        out.append(f"### {label} ({g['total']})")
        out.append("")
        if not g["total"]:
            out += ["_None._", ""]
            continue
        out += [f"- [ ] `{s['loc']}` · {s['risk']} · {s['status']} · batch {s['batch']}" for s in g["sites"]]
        if g["total"] > len(g["sites"]):
            out.append(f"- ... and {g['total'] - len(g['sites'])} more (see `sites.json`)")
        out.append("")
    out += ["## Batches", ""]
    for b in c["batches"]:
        files = (" · " + ", ".join(f"`{f}`" for f in b["files"][:4]) + (" ..." if len(b["files"]) > 4 else "")) \
            if b["files"] else ""
        out.append(f"- [ ] **{b['id']}** · {b['risk']} · {b['status']} · {b['sites']} site(s) · "
                   f"{b['edits']} edit(s){files}")
        out += [f"  - [ ] {chk}" for chk in b["checks"]]
    if not c["batches"]:
        out.append("_The run has no batches._")
    out += ["", "## Rolled back and skipped", ""]
    if c["rollbacks"]:
        out += ["### Rolled-back batches", ""]
        out += [f"- **{r['batch']}** ({r['risk']}): {r['reason'] or '-'}" for r in c["rollbacks"]]
        out.append("")
    if c["skips"]:
        out += ["### Skipped sites by reason", ""]
        out += [f"- [ ] {s['count']} site(s): {s['reason']} (e.g. " + ", ".join(f"`{x}`" for x in s["examples"]) + ")"
                for s in c["skips"]]
        out.append("")
    if not c["rollbacks"] and not c["skips"]:
        out += ["_Nothing was rolled back or skipped._", ""]
    t = c["tests"]
    out += ["## Test evidence", ""]
    if t["baseline"]:
        out.append(f"- Baseline before any edit: {_gate_word(t['baseline']['passed'])} ({t['baseline']['summary']})")
    out.append(f"- Test-gate runs recorded: {t['test_runs']}")
    if t["gates"]:
        out += ["", "| Batch | Status | Gate | Result | Summary |", "|---|---|---|---|---|"]
        out += [f"| {g['batch']} | {g['status']} | {g['gate'] or '-'} | {_gate_word(g['passed'])} | "
                f"{_cell(g['summary'] or '-')} |" for g in t["gates"]]
        news = [f for g in t["gates"] for f in g["new_failures"]]
        if news:
            out += ["", "New failures: " + ", ".join(f"`{f}`" for f in news)]
    final = t["final"]
    out += ["", f"- [ ] Final state is green: {_gate_word(final['passed']) if final else '?'} "
                f"({_clean(final['summary']) if final else 'no test evidence'})", ""]
    if c["owner_split"] is not None:
        out += ["## By owner", ""]
        for owner, v in c["owner_split"].items():
            out.append(f"### {owner}")
            out.append("")
            out.append("- Batches: " + (", ".join(v["batches"]) or "-"))
            if v["sensitive"]:
                out.append(f"- Sensitive sites ({len(v['sensitive'])}): " + ", ".join(f"`{x}`" for x in v["sensitive"][:10])
                           + (" ..." if len(v["sensitive"]) > 10 else ""))
            out += [f"- [ ] Signed off by {owner}: ____________ date: ________", ""]
    elif c["owner_note"]:
        out += [f"_Owner split: {c['owner_note']}._", ""]
    out += ["## Sign-off", ""] + [f"- [ ] {s}" for s in SIGN_OFF]
    out += ["", "Reviewer: ____________________  Date: ____________", "",
            f"_Generated by Ariadne `checklist` ({c['n_checks']} items) from run `{c['run']}`; "
            "nothing in the repository was changed._"]
    return "\n".join(out) + "\n"


def _load_spec(path: Path) -> dict[str, Any]:
    from ariadne.pipeline import load_spec

    try:
        return load_spec(path).to_dict()
    except Exception as e:
        raise ValueError(f"cannot load spec {path}: {e}") from e


def cmd_checklist(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._run_digest_data import load_view

    opts = feature_config(_config(args), "checklist", DEFAULTS)
    for key in ("max_sites", "reason_chars", "examples"):
        if not isinstance(opts[key], int) or opts[key] < 1:
            raise ValueError(f"features.checklist.{key} must be a positive integer, got {opts[key]!r}")
    if args.max_sites is not None:
        if args.max_sites < 1:
            raise ValueError("--max-sites must be >= 1")
        opts["max_sites"] = args.max_sites
    if args.repo is not None and not args.repo.is_dir():
        raise ValueError(f"--repo is not a directory: {args.repo}")
    out = None
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir() or (out.parent == args.run.expanduser().resolve() and out.name in _RUN_ARTIFACTS):
            raise ValueError(f"--out must be a new file outside the run artifacts, not {out}")
    view = load_view(args.run)
    owners, note = (owners_map(view, args.repo) if args.owner_split else (None, None))
    data = build(view, opts, spec=_load_spec(args.spec) if args.spec else None, owners=owners, owner_note=note)
    rendered = render_md(data) if args.format == "md" else json.dumps(data, indent=2) + "\n"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        _emit({"written": str(out), "format": args.format, "items": data["n_checks"],
               "batches": len(data["batches"]), "owners": list(data["owner_split"] or {}), "owner_note": note})
    else:
        print(rendered, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("checklist", help="reviewer checklist for a run (batches, sensitive sites, skips, tests, "
                                         "sign-off)", description=__doc__,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory (read-only)")
    p.add_argument("--format", choices=FORMATS, default="md", help="md (default) or json")
    p.add_argument("--owner-split", action="store_true", help="group batches and sensitive sites by CODEOWNERS owner")
    p.add_argument("--repo", type=Path, default=None, help="clone to read CODEOWNERS from (default: the run's repo)")
    p.add_argument("--spec", type=Path, default=None, help="spec JSON for breaking-change notes (default: the run's)")
    p.add_argument("--max-sites", type=int, default=None, help="sites listed per sensitive group (default: config, 25)")
    p.add_argument("--out", type=Path, default=None, help="write the checklist here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_checklist)
