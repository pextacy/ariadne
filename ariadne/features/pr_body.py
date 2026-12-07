"""PR body: a pull-request-ready markdown description generated from a finished Ariadne run.

Usage::

    ariadne pr-body --run-dir runs/<run>                 # markdown on stdout
    ariadne pr-body --run-dir runs/<run> --out pr.md     # write the file, JSON summary on stdout
    ariadne pr-body --run-dir runs/<run> --json          # {"title", "body", "guard", "stats"} on stdout
    ariadne pr-body --run-dir runs/<run> --repo <clone>  # CODEOWNERS from the clone when sites lack owners

The body has a title, a summary, a risk table, kept / rolled-back batches, test results,
sites left unchanged grouped by reason, suggested reviewers from the CODEOWNERS owners in the
site facts, a reviewer checklist and collapsible diff statistics. Every piece of run or repo
text is passed through the guard's secret redaction, and the final text is screened with
``Guard.check_message`` on the offline SIE guard: a blocked body is never printed or written
and the command exits 1. This command never opens a pull request, pushes or commits anything.

Reads ``plan.json`` (required), ``sites.json``, ``summary.json``, ``diff.patch`` and
``events.jsonl`` from the run directory (all read-only). Config: ``features["pr-body"]`` with
the keys in ``DEFAULTS``.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._shared import line_count as _loc, read_json_named as _read_json

FEATURE = {
    "name": "pr-body",
    "summary": "PR-ready markdown description of a run (risk, batches, tests, skips, owners, checklist), guard-screened",
    "commands": ["pr-body"],
}

DEFAULTS: dict[str, Any] = {
    "title_prefix": "[Ariadne]",
    "max_rows": 40,                # rows per table before "... and N more"
    "max_examples": 3,             # example locations per skip reason
    "max_failed_tests": 10,        # new failures listed per rolled-back batch
    "max_reason_chars": 200,
    "extra_checklist": [],         # extra reviewer checklist lines (plain text)
}

# Run artefacts this command must never overwrite with --out.
_RUN_ARTIFACTS = frozenset({"plan.json", "sites.json", "summary.json", "diff.patch", "events.jsonl", "report.md",
                            "report.json", "eval.json", "candidates.json"})
_RISKS = ("high", "medium", "low")
_STATUSES = ("applied", "rolled_back", "skipped", "failed", "pending")
_SENSITIVE_TAGS = {"touches-auth": "authentication / session handling",
                   "touches-money": "payments or money amounts",
                   "touches-io": "network or file I/O behaviour"}
_MANIFEST_RE = re.compile(r"(^|/)(pyproject\.toml|setup\.py|setup\.cfg|requirements[^/]*\.txt|Pipfile(\.lock)?|"
                          r"poetry\.lock|uv\.lock|package\.json|package-lock\.json|go\.mod|Cargo\.toml)$")
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


@dataclass
class RunData:
    """Everything the PR body is built from (read from one run directory)."""
    run_dir: Path
    plan: Any                                   # ariadne.core.types.Plan
    sites: list[Any]                            # ariadne.core.types.Site
    summary: dict[str, Any] = field(default_factory=dict)
    diff: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)


def _read_events(path: Path) -> list[dict[str, Any]]:
    """Events from ``events.jsonl``; unparseable lines are skipped (a crashed run may truncate one)."""
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict) and isinstance(ev.get("event"), str):
            events.append(ev)
    return events


def load_run(run_dir: Path) -> RunData:
    """Load a run directory; raises ValueError when it has no usable ``plan.json``."""
    from ariadne.core.types import Plan, Site

    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError(f"run directory not found: {run_dir}")
    plan_path = run_dir / "plan.json"
    if not plan_path.is_file():
        raise ValueError(f"{run_dir} has no plan.json; is it an Ariadne run directory?")
    try:
        plan = Plan.from_dict(_read_json(plan_path, "plan.json"))
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"plan.json does not match the Plan schema: {type(e).__name__}: {e}") from e
    sites: list[Any] = []
    if (run_dir / "sites.json").is_file():
        raw = _read_json(run_dir / "sites.json", "sites.json")
        if not isinstance(raw, list):
            raise ValueError("sites.json must hold a list of sites")
        try:
            sites = [Site.from_dict(s) for s in raw if isinstance(s, dict)]
        except TypeError as e:
            raise ValueError(f"sites.json does not match the Site schema: {e}") from e
    summary_path = run_dir / "summary.json"
    summary = _read_json(summary_path, "summary.json") if summary_path.is_file() else {}
    diff_path = run_dir / "diff.patch"
    diff = diff_path.read_text(encoding="utf-8", errors="replace") if diff_path.is_file() else None
    return RunData(run_dir=run_dir, plan=plan, sites=sorted(sites, key=lambda s: (s.path, s.line, s.id)),
                   summary=summary if isinstance(summary, dict) else {}, diff=diff,
                   events=_read_events(run_dir / "events.jsonl"))


def diff_stats(diff: str) -> list[dict[str, Any]]:
    """Per-file ``{"path", "added", "removed", "binary"}`` of a unified / git diff, in diff order."""
    files: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    in_hunk = False
    lines = diff.splitlines()
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        m = _DIFF_GIT_RE.match(line)
        starts_plain = line.startswith("--- ") and nxt.startswith("+++ ") and (cur is None or in_hunk)
        if m or starts_plain:
            cur = {"path": m.group(2) if m else "", "added": 0, "removed": 0, "binary": False}
            files.append(cur)
            in_hunk = False
            if not m:
                continue
        if cur is None:
            continue
        if line.startswith("@@"):
            in_hunk = True
        elif not in_hunk:
            if line.startswith("+++ ") and line[4:].strip() != "/dev/null":
                cur["path"] = re.sub(r"^b/", "", line[4:].split("\t")[0].strip())
            elif line.startswith("--- ") and not cur["path"] and line[4:].strip() != "/dev/null":
                cur["path"] = re.sub(r"^a/", "", line[4:].split("\t")[0].strip())
            elif line.startswith("Binary files") or line.startswith("GIT binary patch"):
                cur["binary"] = True
        elif line.startswith("+"):
            cur["added"] += 1
        elif line.startswith("-"):
            cur["removed"] += 1
    return [f for f in files if f["path"]]


def owners_by_path(sites: list[Any], repo: Path | None) -> dict[str, list[str]] | None:
    """File -> CODEOWNERS owners, from ``facts["owners"]`` of the sites, else from ``repo``'s
    CODEOWNERS file. ``None`` when no ownership data exists at all."""
    known = {s.path: list(s.facts["owners"]) for s in sites if isinstance(s.facts.get("owners"), list)}
    if known:
        return known
    if repo is None:
        return None
    from ariadne.extract.extractor import codeowners
    from ariadne.extract.schemas import find_codeowners_file

    if not Path(repo).is_dir():
        raise ValueError(f"--repo is not a directory: {repo}")
    if find_codeowners_file(Path(repo)) is None:
        return None
    return codeowners(Path(repo))


def _last_event(events: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    found = [e for e in events if e.get("event") == name]
    return found[-1] if found else None


def _test_command(events: list[dict[str, Any]]) -> str | None:
    """The test command of the run with the interpreter shown by basename only (no home paths)."""
    ev = _last_event(events, "act.tests")
    argv = ev.get("argv") if ev else None
    if not isinstance(argv, list) or not argv:
        return None
    return " ".join([Path(str(argv[0])).name, *map(str, argv[1:])])


def _guard_blocks(events: list[dict[str, Any]]) -> Counter[str]:
    """Blocked guard decisions during the run, counted by kind."""
    return Counter(str(e.get("kind") or "?") for e in events
                   if e.get("event", "").startswith("guard.") and e.get("allowed") is False)


class _Text:
    """Redacts every piece of run/repo text that goes into the body and counts the redactions."""

    def __init__(self, max_chars: int):
        self.max_chars = max_chars
        self.redactions = 0

    def __call__(self, value: Any, limit: int | None = None) -> str:
        from ariadne.guard.policy import redact

        raw = " ".join(str(value).split())
        clean = redact(raw)
        if clean != raw:
            self.redactions += clean.count("[REDACTED]") - raw.count("[REDACTED]")
        limit = limit or self.max_chars
        return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _cell(text: Any) -> str:
    s = str(text) if text not in (None, "") else "-"
    return s.replace("|", "\\|")


def _tick(text: str) -> str:
    """Inline code span that survives backticks in the text."""
    return f"`` {text} ``" if "`" in text else f"`{text}`"


def _table(headers: list[str], rows: list[list[Any]], max_rows: int) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows[:max_rows]]
    if len(rows) > max_rows:
        out.append(f"\n_... and {len(rows) - max_rows} more row(s)._")
    return out


def _details(summary: str, lines: list[str]) -> list[str]:
    return ["<details>", f"<summary>{summary}</summary>", "", *lines, "", "</details>"]


@dataclass
class _Ctx:
    run: RunData
    opts: dict[str, Any]
    text: _Text
    owners: dict[str, list[str]] | None
    files: list[dict[str, Any]]
    repo_checked: bool = False

    @property
    def status_counts(self) -> Counter[str]:
        return Counter(s.status for s in self.run.sites)

    def batches(self, status: str) -> list[Any]:
        return [b for b in self.run.plan.batches if b.status == status]

    @property
    def dry_run(self) -> bool:
        if "dry_run" in self.run.summary:
            return bool(self.run.summary["dry_run"])
        return all(b.status == "pending" for b in self.run.plan.batches)


def make_title(ctx: _Ctx) -> str:
    spec = ctx.run.plan.spec
    n, applied = len(ctx.run.sites), ctx.status_counts["applied"]
    if ctx.dry_run:
        suffix = " (plan only, not executed)"
    elif n and applied < n:
        suffix = f" (partial: {applied}/{n} sites)"
    else:
        suffix = ""
    return ctx.text(f"{ctx.opts['title_prefix']} {spec.title or spec.id}{suffix}".strip(), 250)


def _summary_section(ctx: _Ctx) -> list[str]:
    run, t = ctx.run, ctx.text
    spec, counts = run.plan.spec, ctx.status_counts
    out = ["## Summary", "", t(spec.description, 1200) or "_No description in the spec._", ""]
    facts = [f"- **Spec:** {_tick(t(spec.id))}"]
    if run.summary.get("branch"):
        facts.append(f"- **Branch:** {_tick(t(run.summary['branch']))}")
    facts.append(f"- **Planner:** {_tick(t(run.plan.planner or 'unknown'))}")
    if run.summary.get("sie_mode"):
        facts.append(f"- **SIE mode:** {t(run.summary['sie_mode'])}")
    facts.append(f"- **Sites:** {len(run.sites)} in {len({s.path for s in run.sites})} file(s): "
                 + ", ".join(f"{counts[st]} {st.replace('_', ' ')}" for st in _STATUSES if counts[st]))
    bc = Counter(b.status for b in run.plan.batches)
    facts.append(f"- **Batches:** {len(run.plan.batches)}: "
                 + (", ".join(f"{n} {st.replace('_', ' ')}" for st, n in sorted(bc.items())) or "none"))
    if ctx.files:
        facts.append(f"- **Diff:** {len(ctx.files)} file(s), +{sum(f['added'] for f in ctx.files)} "
                     f"/ -{sum(f['removed'] for f in ctx.files)}")
    ev = run.summary.get("eval") if isinstance(run.summary.get("eval"), dict) else {}
    recall = [f"{k} recall {100 * v['recall']:.1f}%" for k, v in ev.items()
              if isinstance(v, dict) and isinstance(v.get("recall"), (int, float))]
    if recall:
        facts.append(f"- **Evaluation:** {', '.join(recall)}")
    out += facts
    if ctx.dry_run:
        out += ["", "> [!NOTE]", "> This run was a dry run: no edit was applied and no test was run."]
    elif not ctx.batches("kept"):
        out += ["", "> [!WARNING]", "> No batch was kept: this change set is empty."]
    return out


def _risk_section(ctx: _Ctx) -> list[str]:
    sites = ctx.run.sites
    if not sites:
        return ["## Risk", "", "_No sites recorded (sites.json missing or empty)._"]
    rows = []
    for lvl in _RISKS:
        at = [s for s in sites if s.risk == lvl]
        if at:
            c = Counter(s.status for s in at)
            rows.append([f"**{lvl}**", len(at), *(c[st] for st in _STATUSES)])
    out = ["## Risk", "", *_table(["Risk", "Sites", "Applied", "Rolled back", "Skipped", "Failed", "Pending"],
                                   rows, ctx.opts["max_rows"])]
    tags = Counter(t for s in sites for t in s.tags)
    if tags:
        applied = Counter(t for s in sites if s.status == "applied" for t in s.tags)
        out += ["", *_table(["Tag", "Sites", "Applied"],
                            [[_tick(ctx.text(tag)), n, applied[tag]] for tag, n in tags.most_common()],
                            ctx.opts["max_rows"])]
    sources = Counter(s.risk_source or "unset" for s in sites)
    out += ["", "Risk labels from: " + ", ".join(f"{ctx.text(k)} ({n})" for k, n in sources.most_common()) + "."]
    return out


def _batch_rows(ctx: _Ctx, batches: list[Any], reason: bool) -> list[list[Any]]:
    rows = []
    for b in batches:
        paths = sorted({e.path for e in b.edits})
        tr = b.test_result or {}
        row = [_tick(b.id), b.risk, len(b.site_ids), ctx.text(", ".join(paths), 120) or "-",
               ctx.text(tr.get("summary") or "-", 120)]
        if reason:
            row.append(ctx.text(b.notes or tr.get("error") or "-"))
        rows.append(row)
    return rows


def _batches_section(ctx: _Ctx) -> list[str]:
    out = ["## Batches"]
    kept, rolled, skipped = ctx.batches("kept"), ctx.batches("rolled_back"), ctx.batches("skipped")
    max_rows = ctx.opts["max_rows"]
    out += ["", f"### Kept ({len(kept)})", ""]
    out += (_table(["Batch", "Risk", "Sites", "Files", "Tests"], _batch_rows(ctx, kept, False), max_rows)
            if kept else ["_None._"])
    out += ["", f"### Rolled back ({len(rolled)})", ""]
    if not rolled:
        out.append("_None._")
    else:
        out += _table(["Batch", "Risk", "Sites", "Files", "Tests", "Reason"], _batch_rows(ctx, rolled, True), max_rows)
        for b in rolled:
            failures = (b.test_result or {}).get("new_failures") or (b.test_result or {}).get("failed_ids") or []
            if failures:
                limit = ctx.opts["max_failed_tests"]
                lines = [f"- {_tick(ctx.text(f, 300))}" for f in failures[:limit]]
                if len(failures) > limit:
                    lines.append(f"- _... and {len(failures) - limit} more_")
                out += ["", *_details(f"New test failures in {b.id} ({len(failures)})", lines)]
    if skipped:
        reasons = Counter(ctx.text(b.notes or "no reason recorded") for b in skipped)
        lines = _table(["Reason", "Batches"], [[r, n] for r, n in reasons.most_common()], max_rows)
        out += ["", *_details(f"Skipped batches ({len(skipped)})", lines)]
    return out


def _tests_section(ctx: _Ctx) -> list[str]:
    events, t = ctx.run.events, ctx.text
    out = ["## Tests", ""]
    cmd = _test_command(events)
    if cmd:
        out.append(f"- **Command:** {_tick(t(cmd, 300))}")
    base = _last_event(events, "act.baseline")
    if base:
        out.append(f"- **Baseline (before any edit):** {'passed' if base.get('passed') else 'FAILED'}: "
                   f"{t(base.get('summary') or '-')}")
    tested = [b for b in ctx.run.plan.batches if b.test_result]
    for b in tested:
        tr = b.test_result
        verdict = "passed" if tr.get("gate_passed", tr.get("passed")) else "failed"
        gate = f" ({t(tr['gate'])} gate)" if tr.get("gate") else ""
        dur = f", {tr['duration_s']:.0f}s" if isinstance(tr.get("duration_s"), (int, float)) else ""
        out.append(f"- **{b.id}** -> {b.status.replace('_', ' ')}: {verdict}{gate}: {t(tr.get('summary') or '-')}{dur}")
    kept = [b for b in ctx.batches("kept") if b.test_result]
    if kept:
        out.append(f"- **Final state:** {t(kept[-1].test_result.get('summary') or '-')} (after {kept[-1].id})")
    if len(out) == 2:
        out.append("_No tests were run in this run._")
    return out


def _unchanged_section(ctx: _Ctx) -> list[str]:
    left = [s for s in ctx.run.sites if s.status != "applied"]
    if not left:
        return ["## Sites left unchanged", "", "_None: every site was migrated._"]
    groups: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for s in left:
        reason = s.skip_reason or ("not executed (dry run)" if s.status == "pending" else "no reason recorded")
        groups[(s.status, ctx.text(reason))].append(s)
    n_ex = ctx.opts["max_examples"]
    rows = []
    for (status, reason), group in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        examples = ", ".join(_tick(ctx.text(_loc(s), 120)) for s in group[:n_ex])
        more = f" (+{len(group) - n_ex})" if len(group) > n_ex else ""
        rows.append([status.replace("_", " "), len(group), reason, examples + more])
    table = _table(["Status", "Sites", "Reason", "Examples"], rows, ctx.opts["max_rows"])
    return ["## Sites left unchanged", "",
            f"{len(left)} of {len(ctx.run.sites)} site(s) still use the source API, in {len(groups)} group(s).", "",
            *_details(f"Sites left unchanged, by reason ({len(left)})", table)]


def _reviewers(ctx: _Ctx) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """(owners of the changed files, per-owner stats over all sites)."""
    if ctx.owners is None:
        return [], {}
    stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"files": set(), "sites": 0, "applied": 0})
    for s in ctx.run.sites:
        for o in ctx.owners.get(s.path, []):
            stats[o]["files"].add(s.path)
            stats[o]["sites"] += 1
            stats[o]["applied"] += s.status == "applied"
    changed = {f["path"] for f in ctx.files} | {s.path for s in ctx.run.sites if s.status == "applied"}
    reviewers = sorted({o for p in changed for o in ctx.owners.get(p, [])})
    return reviewers, stats


def _owners_section(ctx: _Ctx) -> list[str]:
    out = ["## Code owners", ""]
    if ctx.owners is None:
        where = ("the sites carry no owners and the repo has no CODEOWNERS file" if ctx.repo_checked
                 else "the sites carry no owners (pass `--repo` to read the repo's CODEOWNERS file)")
        return out + [f"_No CODEOWNERS data: {where}._"]
    reviewers, stats = _reviewers(ctx)
    out.append("**Suggested reviewers:** " + (" ".join(ctx.text(r) for r in reviewers)
                                              if reviewers else "_none: the changed files have no owner_"))
    if stats:
        rows = [[ctx.text(o), len(st["files"]), st["sites"], st["applied"]]
                for o, st in sorted(stats.items(), key=lambda kv: (-kv[1]["sites"], kv[0]))]
        out += ["", *_table(["Owner", "Files", "Sites", "Applied"], rows, ctx.opts["max_rows"])]
    unowned = sorted({s.path for s in ctx.run.sites if not ctx.owners.get(s.path)})
    if unowned:
        out += ["", f"{len(unowned)} file(s) with sites have no owner."]
    return out


def _checklist(ctx: _Ctx) -> list[str]:
    run, counts = ctx.run, ctx.status_counts
    applied = [s for s in run.sites if s.status == "applied"]
    items: list[str] = []
    if ctx.files:
        items.append(f"Review the diff: {len(ctx.files)} file(s), +{sum(f['added'] for f in ctx.files)} "
                     f"/ -{sum(f['removed'] for f in ctx.files)}")
    manifests = [f["path"] for f in ctx.files if _MANIFEST_RE.search(f["path"])]
    if manifests:
        items.append(f"Dependency manifests changed ({', '.join(_tick(ctx.text(p)) for p in manifests)}): "
                     "check version pins and regenerate lock files")
    high = sum(s.risk == "high" for s in applied)
    if high:
        items.append(f"Review the {high} applied high-risk site(s) line by line")
    for tag, what in _SENSITIVE_TAGS.items():
        n = sum(tag in s.tags for s in applied)
        if n:
            items.append(f"{n} applied site(s) tagged {_tick(tag)}: verify {what}")
    if any(b.test_result for b in run.plan.batches):
        items.append("Re-run the test suite on the PR branch and compare with the baseline above")
    rolled = ctx.batches("rolled_back")
    if rolled:
        items.append(f"{len(rolled)} batch(es) were rolled back ({counts['rolled_back']} site(s)): "
                     "track them in a follow-up, they are not in this PR")
    if counts["skipped"] + counts["failed"] + counts["pending"]:
        items.append(f"{counts['skipped'] + counts['failed'] + counts['pending']} site(s) were not migrated: "
                     "confirm the reasons above and keep both APIs working until they are")
    if any(s.risk_source == "offline-heuristic" for s in run.sites):
        items.append("Risk labels come from the offline heuristic, not the SIE classifier: double-check them")
    if run.plan.planner and not str(run.plan.planner).startswith("claude"):
        items.append(f"Edits were planned by {_tick(ctx.text(run.plan.planner))} (no frontier model): "
                     "check they follow the spec's intent")
    blocks = _guard_blocks(run.events)
    if blocks:
        items.append(f"The guard blocked {sum(blocks.values())} action(s) during the run "
                     f"({', '.join(f'{n} {k}' for k, n in sorted(blocks.items()))}): see `report.json` guard_blocks")
    reviewers, _ = _reviewers(ctx)
    if reviewers:
        items.append("Request review from the code owners: " + " ".join(ctx.text(r) for r in reviewers))
    items += [ctx.text(x) for x in ctx.opts.get("extra_checklist") or [] if str(x).strip()]
    items.append("CI is green on the PR branch")
    if ctx.text.redactions:
        items.append(f"{ctx.text.redactions} secret-like value(s) were redacted from this description: "
                     "make sure none were committed")
    return ["## Reviewer checklist", "", *(f"- [ ] {i}" for i in items)]


def _diff_section(ctx: _Ctx) -> list[str]:
    if ctx.run.diff is None:
        return ["## Diff", "", "_No diff.patch in this run._"]
    if not ctx.files:
        return ["## Diff", "", "_The diff is empty._"]
    rows = [[_tick(ctx.text(f["path"], 200)), "binary" if f["binary"] else f"+{f['added']}",
             "" if f["binary"] else f"-{f['removed']}"] for f in ctx.files]
    rows.append(["**total**", f"+{sum(f['added'] for f in ctx.files)}", f"-{sum(f['removed'] for f in ctx.files)}"])
    table = _table(["File", "Added", "Removed"], rows, ctx.opts["max_rows"] + 1)
    return ["## Diff", "", *_details(f"Diff stats ({len(ctx.files)} file(s))", table)]


_SECTIONS = (_summary_section, _risk_section, _batches_section, _tests_section, _unchanged_section,
             _owners_section, _diff_section)


def render(run: RunData, opts: dict[str, Any], owners: dict[str, list[str]] | None, *,
           repo_checked: bool = False) -> tuple[str, str]:
    """Return ``(title, markdown body)``; the body starts with the title as an H1.
    ``repo_checked`` says a repo was searched for CODEOWNERS (only changes a notice)."""
    ctx = _Ctx(run=run, opts=opts, text=_Text(int(opts["max_reason_chars"])), owners=owners,
               files=diff_stats(run.diff or ""), repo_checked=repo_checked)
    title = make_title(ctx)
    parts = [[f"# {title}"], *(section(ctx) for section in _SECTIONS)]
    parts.insert(-1, _checklist(ctx))  # after every section that redacts text, so the count is final
    parts.append(["---", f"_Generated by Ariadne `pr-body` from run {_tick(ctx.text(run.run_dir.name))}. "
                         "No pull request was opened._"])
    return title, "\n\n".join("\n".join(p) for p in parts) + "\n"


def screen(cfg: dict[str, Any], body: str) -> dict[str, Any]:
    """``Guard.check_message`` on the offline SIE guard; a guard error counts as blocked."""
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.guard.policy import Guard

    log = EventLog(None)
    sie = SIE(cfg, log, mode="offline")
    try:
        return Guard(cfg, sie, log).check_message(body).to_dict()
    except Exception as e:  # fail closed: a guard that cannot decide must not let the body out
        return {"allowed": False, "kind": "message", "policy": "guard-error",
                "reasons": [f"{type(e).__name__}: {e}"[:300]], "model_score": None}
    finally:
        sie.close()


def _check_out(out: Path, run_dir: Path) -> Path:
    out = out.expanduser().resolve()
    if out.parent == run_dir.resolve() and out.name in _RUN_ARTIFACTS:
        raise ValueError(f"--out would overwrite the run artefact {out.name}; choose another path")
    if out.is_dir():
        raise ValueError(f"--out is a directory: {out}")
    return out


def cmd_pr_body(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    cfg = _config(args)
    opts = feature_config(cfg, "pr-body", DEFAULTS)
    if args.title_prefix is not None:
        opts["title_prefix"] = args.title_prefix
    for key in ("max_rows", "max_examples", "max_failed_tests", "max_reason_chars"):
        if not isinstance(opts[key], int) or opts[key] < 1:
            raise ValueError(f"features.pr-body.{key} must be a positive integer, got {opts[key]!r}")
    out = _check_out(args.out, args.run_dir) if args.out else None
    run = load_run(args.run_dir)
    title, body = render(run, opts, owners_by_path(run.sites, args.repo), repo_checked=args.repo is not None)
    decision = screen(cfg, body)
    decision.pop("subject", None)  # never echo the (redacted) body back in the verdict
    stats = {"chars": len(body), "lines": body.count("\n"), "sites": len(run.sites),
             "batches": len(run.plan.batches)}
    if not decision.get("allowed"):
        _emit({"allowed": False, "title": title, "guard": decision, "written": None})
        return 1
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        _emit({"allowed": True, "title": title, "guard": decision, "written": str(out), "stats": stats})
    elif args.json:
        _emit({"allowed": True, "title": title, "body": body, "guard": decision, "stats": stats})
    else:
        print(body, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("pr-body", help="PR-ready markdown description of a run (never opens a PR)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="run directory with plan.json (read-only)")
    p.add_argument("--out", type=Path, default=None, help="write the markdown here; prints a JSON summary instead")
    p.add_argument("--json", action="store_true", help="print {title, body, guard, stats} JSON instead of markdown")
    p.add_argument("--repo", type=Path, default=None,
                   help="target clone to read CODEOWNERS from when the sites carry no owners (read-only)")
    p.add_argument("--title-prefix", default=None, help=f"title prefix (default {DEFAULTS['title_prefix']!r})")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a config value, e.g. --set features.pr-body.max_rows=20")
    p.set_defaults(func=cmd_pr_body)
