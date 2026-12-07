"""Run digest: a short, chat-sized summary of one Ariadne run (it never sends anything).

Usage::

    ariadne digest --run runs/offline-migrate-final                    # plain text on stdout
    ariadne digest --run RUN --style slack                             # Slack mrkdwn
    ariadne digest --run RUN --style markdown                          # Teams / Discord markdown
    ariadne digest --run RUN --max-chars 600 --top 2
    ariadne digest --run RUN --link report=https://ci.example/run/42 --link pr=https://git.example/pr/7
    ariadne digest --run RUN --json                                    # {allowed, text, guard, ...}
    ariadne digest --run RUN --out /tmp/digest.txt                     # write it; JSON summary on stdout

The digest has a headline (spec, migrated/total sites, batches kept/rolled back, test state),
then site and batch counts, the final test state, recall, rolled-back batches with their reason,
the top-N riskiest sites and a links line. Links that were not given stay as placeholders
(``{REPORT_URL}``, ``{PR_URL}``) for the person posting it to fill in.

``--max-chars`` (default per style from config) is met by first trimming the risk and rollback
lists, then dropping detail lines, and only then cutting the text with an ellipsis.

The text passes through the guard's secret redaction and then ``Guard.check_message`` on the
offline guard. A blocked digest is never printed or written: the verdict is printed as JSON and
the command exits 1. Ariadne only produces the text; posting it is up to a human.

Config (``features.digest``, all optional): ``style``, ``top``, ``max_chars`` (per style),
``links`` (name -> URL or placeholder), ``reason_chars``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "digest",
    "summary": "short chat summary of a run (plain, Slack mrkdwn or Teams/Discord markdown), length-capped, "
               "guard-screened; never sends",
    "commands": ["digest"],
}

STYLES: tuple[str, ...] = ("plain", "slack", "markdown")
DEFAULTS: dict[str, Any] = {
    "style": "plain",
    "top": 3,
    "max_chars": {"plain": 2000, "slack": 3000, "markdown": 2000},
    "links": {"report": "{REPORT_URL}", "pr": "{PR_URL}"},
    "reason_chars": 140,
}
_MIN_CHARS = 80
_DROP_ORDER: tuple[str, ...] = ("recall", "batches", "sites", "tests")
_RUN_ARTIFACTS = frozenset({"plan.json", "sites.json", "summary.json", "diff.patch", "events.jsonl", "report.md",
                            "report.json", "eval.json", "candidates.json"})


class _Fmt:
    """Inline markup for one chat style."""

    def __init__(self, style: str) -> None:
        if style not in STYLES:
            raise ValueError(f"unknown style {style!r}; choose one of {', '.join(STYLES)}")
        self.style = style

    def esc(self, text: str) -> str:
        if self.style == "slack":
            return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return text

    def bold(self, text: str) -> str:
        return {"plain": text, "slack": f"*{self.esc(text)}*", "markdown": f"**{text}**"}[self.style]

    def code(self, text: str) -> str:
        if self.style == "plain":
            return text
        return f"`{self.esc(text).replace('`', chr(39))}`"

    def bullet(self, text: str) -> str:
        return {"plain": f"  - {text}", "slack": f"• {text}", "markdown": f"- {text}"}[self.style]

    def link(self, name: str, url: str) -> str:
        if not url.startswith(("http://", "https://")):  # an unresolved placeholder
            return f"{name}: {url}"
        if self.style == "slack":
            return f"<{url}|{self.esc(name)}>"
        return f"[{name}]({url})" if self.style == "markdown" else f"{name}: {url}"


def _clean(text: Any, limit: int) -> str:
    from ariadne.guard.policy import redact

    s = " ".join(redact(str(text)).split())
    return s if len(s) <= limit else s[: max(limit - 3, 0)] + "..."


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "es" if word.endswith("ch") else "s")


def test_state(m: dict[str, Any]) -> str:
    """``green`` / ``red`` / ``unknown`` for the code the run leaves behind."""
    final = m["tests"]["final"]
    if not final or final["passed"] is None:
        return "unknown"
    return "green" if final["passed"] else "red"


def headline(m: dict[str, Any], f: _Fmt) -> str:
    spec = _clean(m.get("title") or m.get("spec") or "unknown spec", 120)
    s, b = m["sites"], m["batches"]
    if m.get("dry_run"):
        tail = f"plan only (dry run), {_plural(s['total'], 'site')} in {_plural(sum(b.values()), 'batch')}"
    else:
        tail = (f"{s['migrated']}/{s['total']} sites migrated, {b['kept']} kept / {b['rolled_back']} rolled back"
                f", tests {test_state(m)}")
    return f"{f.bold('Ariadne: ' + spec)} ({f.code(str(m.get('spec') or '?'))}): {f.esc(tail)}"


def _sites_line(m: dict[str, Any], f: _Fmt) -> str:
    st = m["sites"]["status"]
    parts = [f"{st.get(k, 0)} {k.replace('_', ' ')}" for k in ("applied", "skipped", "rolled_back", "failed",
                                                               "pending") if st.get(k)]
    files = m["sites"]["files"]
    return f"{f.bold('Sites')}: " + (", ".join(parts) or "none") + (f" across {_plural(files, 'file')}" if files else "")


def _batches_line(m: dict[str, Any], f: _Fmt) -> str:
    b = m["batches"]
    return f"{f.bold('Batches')}: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in b.items() if v or k == "kept")


def _tests_line(m: dict[str, Any], f: _Fmt, reason_chars: int) -> str:
    t = m["tests"]
    final = t["final"]
    text = f"{f.bold('Tests')}: {test_state(m)}"
    if final:
        text += f" ({f.esc(final['source'])}: {f.esc(_clean(final['summary'], reason_chars))})"
    if t["runs"]:
        text += f"; {t['runs']} gate run(s), {t['failed']} failed"
    return text


def _recall_line(m: dict[str, Any], f: _Fmt) -> str:
    r = m["recall"]
    return f"{f.bold('Recall')}: sites {_pct(r['sites'])}, retrieval {_pct(r['retrieval'])}"


def _rollback_lines(m: dict[str, Any], f: _Fmt, n: int, reason_chars: int) -> list[str]:
    rows = m["rollbacks"]
    if not rows or n <= 0:
        return [f"{f.bold('Rollbacks')}: {len(rows)}"] if rows else []
    out = [f"{f.bold('Rollbacks')} ({len(rows)}):"]
    for r in rows[:n]:
        meta = ", ".join(x for x in (r["risk"], _plural(r["sites"], "site") if r["sites"] else None) if x)
        reason = _clean(r["reason"] or "no reason logged", reason_chars)
        out.append(f.bullet(f"{f.code(r['batch'])}{f' ({meta})' if meta else ''}: {f.esc(reason)}"))
    if len(rows) > n:
        out.append(f.bullet(f"... and {len(rows) - n} more"))
    return out


def _risk_lines(m: dict[str, Any], f: _Fmt, n: int, reason_chars: int) -> list[str]:
    rows = m["top_risks"][:n]
    if not rows:
        return []
    out = [f"{f.bold('Top risks')}:"]
    for r in rows:
        tags = f" [{', '.join(r['tags'])}]" if r["tags"] else ""
        why = f": {_clean(r['skip_reason'], reason_chars // 2)}" if r["skip_reason"] else ""
        out.append(f.bullet(f"{str(r['risk'] or '?').upper()} {f.code(_clean(r['loc'], 120))}{f.esc(tags)} "
                            f"{f.esc(str(r['status']).replace('_', ' '))}{f.esc(why)}"))
    return out


def _links_line(links: dict[str, str], f: _Fmt) -> str:
    return " | ".join(f.link(k, v) for k, v in links.items()) if links else ""


def compose(m: dict[str, Any], f: _Fmt, links: dict[str, str], *, n_risks: int, n_rollbacks: int,
            dropped: frozenset[str] = frozenset(), reason_chars: int = DEFAULTS["reason_chars"]) -> str:
    """The digest text for the given amount of detail."""
    lines = [headline(m, f)]
    detail = {"sites": [_sites_line(m, f)], "batches": [_batches_line(m, f)],
              "tests": [_tests_line(m, f, reason_chars)], "recall": [_recall_line(m, f)]}
    for key in ("sites", "batches", "tests", "recall"):
        if key not in dropped:
            lines += detail[key]
    lines += _rollback_lines(m, f, n_rollbacks, reason_chars)
    lines += _risk_lines(m, f, n_risks, reason_chars)
    link_line = _links_line(links, f)
    if link_line:
        lines.append(link_line)
    return "\n".join(lines) + "\n"


def fit(m: dict[str, Any], f: _Fmt, links: dict[str, str], *, top: int, max_chars: int,
        reason_chars: int = DEFAULTS["reason_chars"]) -> str:
    """The richest digest within ``max_chars``: trim lists, drop detail lines, then cut."""
    if max_chars < _MIN_CHARS:
        raise ValueError(f"--max-chars must be >= {_MIN_CHARS}, got {max_chars}")
    n_risks, n_rb, dropped = top, top, frozenset[str]()
    steps = [("risks", i) for i in range(top - 1, -1, -1)] + [("rollbacks", i) for i in range(top - 1, -1, -1)] \
        + [("drop", k) for k in _DROP_ORDER]
    text = compose(m, f, links, n_risks=n_risks, n_rollbacks=n_rb, dropped=dropped, reason_chars=reason_chars)
    for kind, value in steps:
        if len(text) <= max_chars:
            return text
        if kind == "risks":
            n_risks = int(value)
        elif kind == "rollbacks":
            n_rb = int(value)
        else:
            dropped = dropped | {str(value)}
        text = compose(m, f, links, n_risks=n_risks, n_rollbacks=n_rb, dropped=dropped, reason_chars=reason_chars)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 4].rstrip() + "...\n"


def build(view: Any, *, style: str, top: int, max_chars: int, links: dict[str, str],
          reason_chars: int = DEFAULTS["reason_chars"]) -> dict[str, Any]:
    """Metrics + the fitted, redacted digest text of a loaded run."""
    from ariadne.features._run_digest_data import metrics
    from ariadne.guard.policy import redact

    if top < 0:
        raise ValueError("--top must be >= 0")
    m = metrics(view, top=top)
    f = _Fmt(style)
    full = compose(m, f, links, n_risks=top, n_rollbacks=top, reason_chars=reason_chars)
    text = fit(m, f, links, top=top, max_chars=max_chars, reason_chars=reason_chars)
    text = redact(text)
    return {"style": style, "chars": len(text), "max_chars": max_chars, "truncated": text != redact(full),
            "text": text, "metrics": m}


def parse_links(defaults: dict[str, Any], items: list[str] | None) -> dict[str, str]:
    """Config links overlaid with ``--link NAME=URL``; a URL must be http(s) without spaces."""
    links = {str(k): str(v) for k, v in (defaults or {}).items()}
    for item in items or []:
        name, sep, url = item.partition("=")
        name, url = name.strip(), url.strip()
        if not sep or not name or not url:
            raise ValueError(f"--link expects NAME=URL, got {item!r}")
        if not url.startswith(("http://", "https://")) or any(c.isspace() or c in "<>|" for c in url):
            raise ValueError(f"--link {name}: URL must be http(s):// without spaces or <>|, got {url!r}")
        links[name] = url
    return links


def _check_out(out: Path, run_dir: Path) -> Path:
    out = out.expanduser().resolve()
    if out.parent == run_dir.expanduser().resolve() and out.name in _RUN_ARTIFACTS:
        raise ValueError(f"--out would overwrite the run artefact {out.name}; choose another path")
    if out.is_dir():
        raise ValueError(f"--out is a directory: {out}")
    return out


def cmd_digest(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._run_digest_data import load_view
    from ariadne.features.pr_body import screen

    cfg = _config(args)
    conf = feature_config(cfg, "digest", DEFAULTS)
    style = args.style or str(conf["style"])
    if style not in STYLES:
        raise ValueError(f"features.digest.style must be one of {', '.join(STYLES)}, got {style!r}")
    limits = conf["max_chars"] if isinstance(conf["max_chars"], dict) else {s: conf["max_chars"] for s in STYLES}
    max_chars = int(args.max_chars if args.max_chars is not None else limits.get(style, 2000))
    top = int(args.top if args.top is not None else conf["top"])
    out = _check_out(args.out, args.run) if args.out else None
    result = build(load_view(args.run), style=style, top=top, max_chars=max_chars,
                   links=parse_links(conf["links"], args.link), reason_chars=int(conf["reason_chars"]))
    decision = screen(cfg, result["text"])
    decision.pop("subject", None)  # never echo the text back in the verdict
    if not decision.get("allowed"):
        _emit({"allowed": False, "run": str(args.run), "guard": decision, "written": None})
        return 1
    info = {"allowed": True, "style": style, "chars": result["chars"], "max_chars": max_chars,
            "truncated": result["truncated"], "guard": decision}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result["text"], encoding="utf-8")
        _emit({**info, "written": str(out)})
    elif args.json:
        _emit({**info, "text": result["text"], "metrics": result["metrics"]})
    else:
        print(result["text"], end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("digest", help="short chat summary of a run (plain / Slack / Teams-Discord markdown); "
                                      "guard-screened, never sent",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory (read-only)")
    p.add_argument("--style", choices=STYLES, default=None, help="markup style (default: config, plain)")
    p.add_argument("--max-chars", type=int, default=None,
                   help="length cap in characters (default per style: 2000 plain/markdown, 3000 slack)")
    p.add_argument("--top", type=int, default=None, help="risky sites and rollbacks to list (default: config, 3)")
    p.add_argument("--link", action="append", metavar="NAME=URL",
                   help="fill a link placeholder, e.g. --link report=https://... (repeatable)")
    p.add_argument("--json", action="store_true", help="print {allowed, text, guard, metrics} JSON instead of text")
    p.add_argument("--out", type=Path, default=None, help="write the digest here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_digest)
