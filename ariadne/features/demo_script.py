"""``ariadne demo-script``: a markdown walkthrough for demoing one run, with a time budget per step.

Usage::

    ariadne demo-script --run runs/offline-migrate-final                  # markdown on stdout, 5 minutes
    ariadne demo-script --run RUN --minutes 3 --out /tmp/demo.md          # write it; JSON summary on stdout
    ariadne demo-script --run RUN --format json                           # the steps as JSON
    ariadne demo-script --run RUN --artifacts-dir /tmp/demo               # where slides/card/report go

The script lists, in order, the ``ariadne`` commands to show with the run's real paths (the run
directory, the target repo and the spec file, relative to the Ariadne root when inside it), an
expected-output snippet taken from the run itself (stage timings, the digest, test summaries,
recall/precision, guard decisions), narration lines to say while it runs, and a time budget per
step. ``--minutes`` (default 5) is split over the steps by weight in 5-second slots; each step gets
at least one slot.

Long steps (the full ``migrate``) are marked "pre-recorded": the narration tells you to show the
finished run instead of waiting. A dry-run (plan) run skips the migrate, batch and test steps.
Only commands this Ariadne install actually has are included (checked against the CLI parser).

Output is redacted (``guard.policy.redact``) and has home paths anonymised; it contains no
timestamps of its own, so it is deterministic. The run directory is only read; ``--out`` is the
only write. Exit codes: 0 ok, 2 bad input.

Config (``features.demo-script``, optional): ``minutes`` (default 5), ``artifacts_dir`` (default
``/tmp/ariadne-demo``), ``snippet_lines`` (max lines per snippet, default 14).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "demo-script",
    "summary": "markdown demo walkthrough for a run: ordered ariadne commands with real paths, expected output "
               "from the run, narration, per-step time budget (--minutes)",
    "commands": ["demo-script"],
}

DEFAULTS: dict[str, Any] = {"minutes": 5, "artifacts_dir": "/tmp/ariadne-demo", "snippet_lines": 14}
SLOT_S = 5
MAX_MINUTES = 120
CORE_COMMANDS: tuple[str, ...] = ("index", "search", "plan", "migrate", "eval", "guard-check", "features")


@dataclass
class Step:
    key: str
    title: str
    weight: float
    commands: list[str] = field(default_factory=list)
    expected: str = ""
    narration: list[str] = field(default_factory=list)
    prerecorded: bool = False
    seconds: int = 0


def _q(arg: str) -> str:
    """Shell-quote ``arg`` only when needed (keeps the commands readable)."""
    import shlex

    return arg if arg and all(c.isalnum() or c in "-_./=:,@+%" for c in arg) else shlex.quote(arg)


def _clip(text: str, max_lines: int) -> str:
    lines = [ln.rstrip() for ln in text.strip("\n").splitlines()]
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more lines)"]
    return "\n".join(lines)


def available_commands() -> set[str]:
    """Every subcommand of this Ariadne CLI: the core commands plus each loaded feature's."""
    from ariadne.features import catalog

    return set(CORE_COMMANDS) | {c for feat in catalog()["features"] for c in feat.get("commands") or []}


def spec_file(spec_id: str) -> str:
    """``specs/<id>.json`` when it exists, else a placeholder the presenter fills in."""
    from ariadne.features._run_present_data import ARIADNE_ROOT

    if not spec_id or "/" in spec_id or "\\" in spec_id or spec_id.startswith("."):
        return "<SPEC.json>"  # the id comes from the run's plan.json: never let it point outside specs/
    return f"specs/{spec_id}.json" if (ARIADNE_ROOT / "specs" / f"{spec_id}.json").is_file() else "<SPEC.json>"


def allocate(weights: list[float], total_s: int, slot: int = SLOT_S) -> list[int]:
    """Split ``total_s`` over ``weights`` in ``slot``-second units (largest remainder, >= 1 slot each)."""
    n = len(weights)
    slots = total_s // slot
    if n == 0:
        return []
    if slots < n:
        raise ValueError(f"--minutes too small: {n} steps need at least {n * slot} s")
    wsum = sum(weights) or float(n)
    spare = slots - n
    raw = [spare * (w / wsum) for w in weights]
    base = [int(r) for r in raw]
    left = spare - sum(base)
    order = sorted(range(n), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:left]:
        base[i] += 1
    return [(b + 1) * slot for b in base]


def _fence(body: str, lang: str) -> list[str]:
    """A code fence longer than any backtick run in ``body`` (run text must not close it early)."""
    import re

    ticks = "`" * max(3, 1 + max((len(m) for m in re.findall(r"`+", body)), default=0))
    return [ticks + lang, body, ticks]


def _mmss(s: int) -> str:
    return f"{s // 60}:{s % 60:02d}"


def _timeline_snippet(f: dict[str, Any]) -> str:
    from ariadne.features._run_present_data import fmt_seconds

    rows = [f"{st['stage']:<10} {fmt_seconds(st['seconds']):>9}" for st in f["stages"]]
    head = f"pipeline total {fmt_seconds(f['total_s'])}, finished={f['finished']} ok={f['ok']}"
    return "\n".join([head, "stage           time"] + rows) if rows else head


def _digest_snippet(view: Any) -> str:
    from ariadne.features.run_digest import build

    return build(view, style="plain", top=2, max_chars=900, links={})["text"]


def build_steps(view: Any, f: dict[str, Any], *, artifacts_dir: str, snippet_lines: int,
                commands: set[str] | None = None) -> list[Step]:
    """The ordered demo steps for run facts ``f`` (``view`` is the loaded run)."""
    from ariadne.features._run_present_data import fmt_seconds, pct, scrub

    run = f["run_path"]
    repo = f["repo"] or "<REPO>"
    spec = spec_file(f["spec"]["id"])
    out = scrub(artifacts_dir.rstrip("/") or "/tmp/ariadne-demo")
    s, b, q, t, g = f["sites"], f["batches"], f["quality"], f["tests"], f["guard"]
    risk = ", ".join(f"{k} {v['total']}" for k, v in f["risk"].items()) or "n/a"
    final = t["final"]
    steps: list[Step] = []

    desc = f["spec"]["description"]
    first = desc.split(". ")[0].rstrip(".") + "." if desc else ""
    steps.append(Step("problem", "The problem", 1.0, [f"ariadne specs show {_q(f['spec']['id'])}"],
                      f"{f['spec']['title']}\nsource API: {f['spec']['n_source_api']} symbols "
                      f"({', '.join(f['spec']['source_api'][:4])}{', ...' if f['spec']['n_source_api'] > 4 else ''})",
                      [f"Migration: {f['spec']['title']}.", first or "The spec names the source and target API.",
                       f"Target: the real repository {repo}."]))

    steps.append(Step("plan", "Map and plan (dry run)", 1.5,
                      [f"ariadne plan --repo {_q(repo)} --spec {_q(spec)} --offline --run-dir {_q(out + '/plan')}"],
                      f"{f['n_candidates'] if f['n_candidates'] is not None else '?'} candidate chunks -> "
                      f"{s['total']} confirmed sites in {s['files'] or '?'} files\n"
                      f"risk: {risk}\n{f['n_batches']} batches planned",
                      ["Index, hybrid search and extraction find every call site; risk labels each one.",
                       f"Site recall vs the AST ground truth: {pct(q['recall'])}, precision {pct(q['precision'])}.",
                       "The plan is small batches, lowest risk first."]))

    if not f["dry_run"]:
        steps.append(Step("migrate", "Test-gated migration", 1.0,
                          [f"ariadne migrate --repo {_q(repo)} --spec {_q(spec)} --offline "
                           f"--run-dir {_q(out + '/migrate')}"],
                          f"batches: {b['kept']} kept, {b['rolled_back']} rolled back, {b['skipped']} skipped\n"
                          f"{t['runs']} test runs incl. the baseline ({t['passed']} green, {t['failed']} red)",
                          [f"The real run took {fmt_seconds(f['total_s'])}; show the finished run "
                           f"{run} instead of waiting.",
                           "Every batch runs the repo's own tests; a red batch is rolled back automatically."],
                          prerecorded=True))

    steps.append(Step("timeline", "Where the time went", 1.0, [f"ariadne timeline --run {_q(run)} --format text"],
                      _timeline_snippet(f),
                      ["Retrieval, extraction and planning take seconds; the test gate dominates."
                       if not f["dry_run"] else "Every stage is timed and logged in events.jsonl."]))

    if not f["dry_run"]:
        narr = [f"{s['migrated']} of {s['total']} sites migrated; {s['residue']} left with a stated reason."]
        narr += [f"Batch {r['batch']} was rolled back: {scrub(r['reason'], 140)}" for r in f["rollbacks"][:2]]
        if final is not None:
            narr.append(f"Final test state ({final['source']}): {final['summary'] or 'n/a'}.")
        steps.append(Step("outcome", "Outcome and tests", 1.5, [f"ariadne digest --run {_q(run)}"],
                          _digest_snippet(view), narr))

    if f["skips"]:
        steps.append(Step("skips", "What was not migrated, and why", 1.0,
                          [f"ariadne explain --run {_q(run)} --site {_q(f['skips'][0]['loc'])} --offline"],
                          "\n".join(f"{x['count']:>4}  {x['reason']}" for x in f["skips"]),
                          ["Ariadne never hides residue: every skipped site carries its reason.",
                           f"Top reason ({f['skips'][0]['count']} sites): {f['skips'][0]['example']}",
                           f"explain shows one of them, {f['skips'][0]['loc']}, with its code and history."]))

    steps.append(Step("guard", "The guard", 1.0, ['ariadne guard-check --offline "git push origin main"'],
                      '"allowed": false\n"reasons": ["matches deny pattern ..."]\n'
                      f"this run: {g['decisions']} guard decisions, {g['blocked']} blocked, "
                      f"{g['commands_run']} guarded commands run",
                      ["Every shell command and outgoing message is screened; push and rm -rf are denied by policy."]))

    steps.append(Step("report", "Report and slides", 1.0,
                      [f"ariadne html-report --run {_q(run)} --out {_q(out + '/report.html')}",
                       f"ariadne slides --run {_q(run)} --out {_q(out + '/deck.html')}",
                       f"ariadne card --run {_q(run)} --out {_q(out + '/card.svg')}"],
                      f"recall {pct(q['recall'])}, precision {pct(q['precision'])} (sites)\n"
                      f"retrieval recall {pct(q['retrieval_recall'])}, precision {pct(q['retrieval_precision'])}",
                      ["A PR-ready report: risk table, batches, tests, diff, and the limitations of the run.",
                       "The PR itself is opened only with the owner's approval."]))

    steps.append(Step("close", "Close", 0.5, [],
                      "", [f"{f['spec']['title']}: {s['migrated']}/{s['total']} sites, tests "
                           f"{'green' if t['green'] else 'n/a' if t['green'] is None else 'red'}, "
                           f"recall {pct(q['recall'])}.", "Questions."]))

    if commands is not None:  # drop commands this install does not have
        for st in steps:
            st.commands = [c for c in st.commands if c.split()[1] in commands]
    for st in steps:
        st.expected = _clip(scrub_block(st.expected), snippet_lines)
        st.narration = [scrub(n, 300) for n in st.narration]
    return steps


def scrub_block(text: str) -> str:
    """Line-wise ``scrub`` (keeps line breaks, which ``scrub`` alone would fold)."""
    from ariadne.features._run_present_data import scrub

    return "\n".join(scrub(line, fold=False).rstrip() for line in text.splitlines())


def build_script(view: Any, *, minutes: float, artifacts_dir: str, snippet_lines: int,
                 commands: set[str] | None = None) -> dict[str, Any]:
    from ariadne.features._run_present_data import facts

    if not 0 < minutes <= MAX_MINUTES:
        raise ValueError(f"--minutes must be in (0, {MAX_MINUTES}], got {minutes}")
    if snippet_lines < 1:
        raise ValueError("snippet_lines must be >= 1")
    f = facts(view)
    steps = build_steps(view, f, artifacts_dir=artifacts_dir, snippet_lines=snippet_lines, commands=commands)
    total = int(round(minutes * 60))
    for st, secs in zip(steps, allocate([st.weight for st in steps], total)):
        st.seconds = secs
    return {"run": f["run"], "run_path": f["run_path"], "spec": f["spec"]["id"], "title": f["spec"]["title"],
            "dry_run": f["dry_run"], "minutes": minutes, "total_s": sum(st.seconds for st in steps),
            "steps": [{k: v for k, v in asdict(st).items() if k != "weight"} for st in steps]}


def to_markdown(script: dict[str, Any]) -> str:
    lines = [f"# Demo script: {script['title']}", "",
             f"Run `{script['run_path']}` (spec `{script['spec']}`"
             f"{', dry run' if script['dry_run'] else ''}). Time budget: {_mmss(script['total_s'])} "
             f"over {len(script['steps'])} steps.", "",
             "| # | step | time | ends at |", "|---|---|---|---|"]
    at = 0
    for i, st in enumerate(script["steps"], 1):
        at += st["seconds"]
        title = st["title"].replace("|", "\\|") + (" (pre-recorded)" if st["prerecorded"] else "")
        lines.append(f"| {i} | {title} | {_mmss(st['seconds'])} | {_mmss(at)} |")
    lines.append("")
    for i, st in enumerate(script["steps"], 1):
        lines += [f"## {i}. {st['title']} ({_mmss(st['seconds'])})", ""]
        if st["prerecorded"]:
            lines += ["> Pre-recorded: show the finished run rather than running this live.", ""]
        if st["commands"]:
            lines += _fence("\n".join(st["commands"]), "bash") + [""]
        if st["expected"]:
            lines += ["Expected output (from this run):", ""] + _fence(st["expected"], "text") + [""]
        if st["narration"]:
            lines += ["Say:", ""] + [f"- {n}" for n in st["narration"]] + [""]
    return "\n".join(lines).rstrip() + "\n"


def cmd_demo_script(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._run_present_data import check_out, load_view

    conf = feature_config(_config(args), "demo-script", DEFAULTS)
    minutes = float(args.minutes if args.minutes is not None else conf["minutes"])
    out = check_out(args.out, args.run) if args.out and str(args.out) != "-" else None
    script = build_script(load_view(args.run), minutes=minutes,
                          artifacts_dir=str(args.artifacts_dir or conf["artifacts_dir"]),
                          snippet_lines=int(conf["snippet_lines"]), commands=available_commands())
    text = json.dumps(script, indent=2) + "\n" if args.format == "json" else to_markdown(script)
    if out is None:
        print(text, end="")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    _emit({"written": str(out), "format": args.format, "run": script["run"], "steps": len(script["steps"]),
           "total_s": script["total_s"]})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("demo-script", help="markdown demo walkthrough for a run (commands, expected output, "
                                           "narration, time budget)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory (read-only)")
    p.add_argument("--minutes", type=float, default=None, help="total time budget in minutes (default 5)")
    p.add_argument("--artifacts-dir", default=None, help="where the demo's slides/card/report go "
                                                         "(default /tmp/ariadne-demo)")
    p.add_argument("--format", choices=("md", "json"), default="md", help="output format (default md)")
    p.add_argument("--out", type=Path, default=None, help="write the script here (default or '-': stdout)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_demo_script)
