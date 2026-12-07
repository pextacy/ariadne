"""Email report: an RFC 5322 ``.eml`` message summarising one run (plain text + HTML). Never sends.

Usage::

    ariadne email --run runs/offline-migrate-final                   # .eml on stdout
    ariadne email --run RUN --to dev@example.org --to qa@example.org --from bot@example.org
    ariadne email --run RUN --subject "Weekly migration status" --cc lead@example.org
    ariadne email --run RUN --attach diff --attach report-md          # attach diff.patch / report.md
    ariadne email --run RUN --link report=https://ci.example/run/42
    ariadne email --run RUN --out /tmp/run.eml                        # write it; JSON summary on stdout
    ariadne email --run RUN --format json                             # {headers, text, html, guard}

The message is built with the standard library ``email`` package: a ``multipart/alternative``
body (``text/plain`` first, then the ``text/html`` alternative) with ``From``, ``To``, optional
``Cc``, ``Subject``, ``Date``, ``Message-ID`` and ``X-Ariadne-*`` headers. Missing addresses use
placeholders (``ariadne@example.invalid``, ``reviewers@example.invalid``); the ``.invalid`` domain
cannot be delivered anywhere. Addresses are validated and header injection (CR/LF) is refused.

The body has a headline, site and batch counts, the final test state, recall, rolled-back
batches with their reason, the riskiest sites and a links line. Every piece of run text passes
through the guard's secret redaction, and the plain text is screened with
``Guard.check_message`` on the offline guard: a blocked message is never printed or written and
the command exits 1. Attachments are redacted too.

This command only writes ``--out`` (CRLF line endings, as RFC 5322 requires on the wire); stdout
uses ``\\n``. It never opens a network connection: there is deliberately no SMTP code here.

Config (``features.email``, all optional): ``from``, ``to`` (list), ``subject_prefix``, ``top``,
``reason_chars``, ``links`` (name -> URL), ``domain`` (Message-ID domain).
"""
from __future__ import annotations

import argparse
import html
import re
from email import policy
from email.message import EmailMessage
from email.utils import formatdate, getaddresses, make_msgid
from pathlib import Path
from typing import Any

from ariadne.features._shared import one_line as _clean

FEATURE = {
    "name": "email",
    "summary": "RFC 5322 .eml of a run summary (plain text + HTML alternative, optional attachments), "
               "guard-screened and redacted; never sends",
    "commands": ["email"],
}

DEFAULTS: dict[str, Any] = {
    "from": "Ariadne <ariadne@example.invalid>",
    "to": ["reviewers@example.invalid"],
    "subject_prefix": "[Ariadne]",
    "top": 5,
    "reason_chars": 200,
    "links": {},
    "domain": "ariadne.invalid",
}
FORMATS: tuple[str, ...] = ("eml", "json")
ATTACHMENTS: dict[str, tuple[str, str, str]] = {   # name -> (run file, mime maintype, subtype)
    "diff": ("diff.patch", "text", "x-diff"),
    "report-md": ("report.md", "text", "markdown"),
    "summary": ("summary.json", "application", "json"),
}
_RUN_ARTIFACTS = frozenset({"summary.json", "plan.json", "sites.json", "events.jsonl", "report.json",
                            "report.md", "eval.json", "diff.patch", "candidates.json"})
_ADDR_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?$")
_SPECIALS_RE = re.compile(r'[][\\()<>@,:;".]')
_MAX_ATTACH_BYTES = 2_000_000


def parse_addresses(values: list[str] | str | None, what: str) -> list[str]:
    """Validated ``Name <addr>`` / ``addr`` strings (comma lists allowed); ValueError on bad input."""
    if values is None:
        return []
    raw = [values] if isinstance(values, str) else [str(v) for v in values]
    out: list[str] = []
    for item in raw:
        if any(c in item for c in "\r\n\0"):
            raise ValueError(f"{what}: line breaks are not allowed in an address ({item!r})")
        found = [(n, a) for n, a in getaddresses([item]) if n or a]
        if item.strip() and not found:
            raise ValueError(f"{what}: not a valid email address: {item.strip()!r}")
        for name, addr in found:
            if not _ADDR_RE.match(addr or ""):
                raise ValueError(f"{what}: not a valid email address: {item.strip()!r}")
            out.append(_format_address(name, addr))
    return out


def _format_address(name: str, addr: str) -> str:
    """``Name <addr>``; a name with RFC 5322 specials (``,`` ``;`` ``"`` ...) is quoted so the joined
    ``To:`` header still parses as the same recipients."""
    if not name:
        return addr
    if _SPECIALS_RE.search(name):
        name = '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return f"{name} <{addr}>"


def _header_text(value: str, what: str) -> str:
    if any(c in value for c in "\r\n\0"):
        raise ValueError(f"{what}: line breaks are not allowed in a header")
    return value.strip()


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def test_state(m: dict[str, Any]) -> str:
    final = m["tests"]["final"]
    if not final:
        return "no test evidence"
    state = {True: "green", False: "RED"}.get(final["passed"], "unknown")
    return f"tests {state} ({final['source']}: {_clean(final['summary'], 120)})"


def default_subject(m: dict[str, Any], prefix: str) -> str:
    s, b = m["sites"], m["batches"]
    dry = " (dry run)" if m.get("dry_run") else ""
    return _clean(f"{prefix} {m.get('spec') or 'migration'}{dry}: {s['migrated']}/{s['total']} sites migrated, "
                  f"{b.get('kept', 0)} kept, {b.get('rolled_back', 0)} rolled back", 200)


def sections(m: dict[str, Any], *, top: int, reason_chars: int, links: dict[str, str]) -> dict[str, Any]:
    """Format-neutral content of the message (all strings already redacted)."""
    s, b, r = m["sites"], m["batches"], m["recall"]
    facts = [
        ("Run", _clean(m["run"])), ("Spec", _clean(" - ".join(str(x) for x in (m.get("spec"), m.get("title")) if x) or "-")),
        ("Planner", _clean(m.get("planner") or "-")), ("SIE mode", _clean(m.get("sie_mode") or "-")),
        ("Sites", f"{s['total']} total: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in s["status"].items()
                                                      if v)),
        ("Batches", ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in b.items()) or "-"),
        ("Tests", test_state(m)),
        ("Recall", f"sites {_pct(r['sites'])}, retrieval {_pct(r['retrieval'])}"),
    ]
    if m.get("total_s") is not None:
        facts.append(("Wall time", f"{m['total_s']:.1f}s"))
    rollbacks = [{"batch": _clean(x["batch"]), "risk": _clean(x.get("risk") or "-"),
                  "reason": _clean(x.get("reason") or "-", reason_chars)} for x in m["rollbacks"][:top]]
    risks = [{"loc": _clean(x["loc"]), "risk": _clean(x.get("risk") or "-"), "status": _clean(x.get("status") or "-"),
              "tags": _clean(", ".join(x["tags"]) or "-"), "reason": _clean(x.get("skip_reason") or "", reason_chars)}
             for x in m["top_risks"][:top]]
    return {"headline": _clean(f"{m.get('title') or m.get('spec') or 'Migration'}: {s['migrated']} of {s['total']} "
                               f"sites migrated, {s['residue']} left; {test_state(m)}"),
            "facts": facts, "rollbacks": rollbacks, "more_rollbacks": max(len(m["rollbacks"]) - top, 0),
            "risks": risks, "links": {_clean(k): _clean(v) for k, v in links.items()}}


FOOTER = ("Generated by Ariadne from the run's artifacts. This message was not sent by Ariadne; "
          "review it before forwarding.")


def render_text(c: dict[str, Any]) -> str:
    w = max(len(k) for k, _ in c["facts"])
    out = [c["headline"], "", *[f"{k + ':':<{w + 1}} {v}" for k, v in c["facts"]]]
    if c["rollbacks"]:
        out += ["", "Rolled-back batches:"]
        out += [f"  - {x['batch']} ({x['risk']}): {x['reason']}" for x in c["rollbacks"]]
        if c["more_rollbacks"]:
            out.append(f"  ... and {c['more_rollbacks']} more")
    if c["risks"]:
        out += ["", "Riskiest sites:"]
        out += [f"  - {x['loc']} [{x['risk']}, {x['status']}] tags: {x['tags']}" + (f" - {x['reason']}" if x["reason"]
                                                                                   else "") for x in c["risks"]]
    if c["links"]:
        out += ["", "Links:"] + [f"  {k}: {v}" for k, v in c["links"].items()]
    return "\n".join(out + ["", "-- ", FOOTER]) + "\n"


def render_html(c: dict[str, Any], subject: str) -> str:
    e = html.escape
    td = 'style="padding:2px 12px 2px 0;vertical-align:top"'
    rows = "\n".join(f"<tr><th align=\"left\" {td}>{e(k)}</th><td {td}>{e(v)}</td></tr>" for k, v in c["facts"])
    parts = ["<!DOCTYPE html>", '<html><head><meta charset="utf-8">', f"<title>{e(subject)}</title></head>",
             '<body style="font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;font-size:14px">',
             f"<p><strong>{e(c['headline'])}</strong></p>", f"<table>{rows}</table>"]
    if c["rollbacks"]:
        items = "\n".join(f"<li><code>{e(x['batch'])}</code> ({e(x['risk'])}): {e(x['reason'])}</li>"
                        for x in c["rollbacks"])
        more = f"<li>... and {c['more_rollbacks']} more</li>" if c["more_rollbacks"] else ""
        parts.append(f"<h3>Rolled-back batches</h3><ul>{items}{more}</ul>")
    if c["risks"]:
        head = "".join(f"<th align=\"left\" {td}>{h}</th>" for h in ("Location", "Risk", "Status", "Tags", "Reason"))
        body = "\n".join(f"<tr><td {td}><code>{e(x['loc'])}</code></td><td {td}>{e(x['risk'])}</td>"
                       f"<td {td}>{e(x['status'])}</td><td {td}>{e(x['tags'])}</td><td {td}>{e(x['reason'])}</td></tr>"
                       for x in c["risks"])
        parts.append(f"<h3>Riskiest sites</h3><table><tr>{head}</tr>{body}</table>")
    if c["links"]:
        links = "\n".join(f"<li>{e(k)}: <a href=\"{e(v)}\">{e(v)}</a></li>" if v.startswith(("http://", "https://"))
                        else f"<li>{e(k)}: {e(v)}</li>" for k, v in c["links"].items())
        parts.append(f"<h3>Links</h3><ul>{links}</ul>")
    parts += [f'<hr><p style="color:#666;font-size:12px">{e(FOOTER)}</p>', "</body></html>"]
    return "\n".join(parts) + "\n"


def build_message(view: Any, *, sender: str, to: list[str], cc: list[str] | None = None,
                  subject: str | None = None, subject_prefix: str = "[Ariadne]", top: int = 5,
                  reason_chars: int = 200, links: dict[str, str] | None = None, attach: list[str] | None = None,
                  domain: str = "ariadne.invalid", date: str | None = None) -> tuple[EmailMessage, dict[str, Any]]:
    """The message plus its format-neutral parts (``text``, ``html``, ``metrics``)."""
    from ariadne.features._run_digest_data import metrics
    from ariadne.guard.policy import redact

    if top < 0:
        raise ValueError("--top must be >= 0")
    if not to:
        raise ValueError("at least one recipient is required")
    m = metrics(view, top=top)
    subj = _clean(_header_text(subject, "--subject"), 250) if subject else default_subject(m, subject_prefix)
    content = sections(m, top=top, reason_chars=reason_chars, links=links or {})
    text, page = render_text(content), render_html(content, subj)

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = ", ".join(to)
    if cc:
        msg["Cc"] = ", ".join(cc)
    msg["Subject"] = subj
    msg["Date"] = date or formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(idstring="ariadne", domain=_header_text(domain, "domain"))
    msg["X-Ariadne-Run"] = _clean(view.name, 200)
    if m.get("spec"):
        msg["X-Ariadne-Spec"] = _clean(m["spec"], 200)
    msg["X-Ariadne-Sent"] = "no (generated file; Ariadne never sends mail)"
    msg.set_content(text, subtype="plain", charset="utf-8", cte=_cte(text))
    msg.add_alternative(page, subtype="html", charset="utf-8", cte=_cte(page))

    attached: list[dict[str, Any]] = []
    for name in dict.fromkeys(attach or []):
        if name not in ATTACHMENTS:
            raise ValueError(f"unknown attachment {name!r}; choose from {', '.join(ATTACHMENTS)}")
        fname, main, sub = ATTACHMENTS[name]
        path = view.path / fname
        if not path.is_file():
            attached.append({"name": name, "file": fname, "attached": False, "reason": "missing in run"})
            continue
        data = path.read_bytes()[:_MAX_ATTACH_BYTES]
        body = redact(data.decode("utf-8", errors="replace"))
        if msg.get_content_type() == "multipart/alternative":
            msg.make_mixed()
        msg.add_attachment(body.encode("utf-8"), maintype=main, subtype=sub, filename=fname)
        attached.append({"name": name, "file": fname, "attached": True, "bytes": len(body.encode("utf-8")),
                         "truncated": path.stat().st_size > _MAX_ATTACH_BYTES})
    return msg, {"subject": subj, "text": text, "html": page, "metrics": m, "attachments": attached}


def _cte(body: str) -> str:
    """Readable 8bit bodies unless a line is too long for SMTP (998 octets), then quoted-printable."""
    return "8bit" if all(len(ln.encode("utf-8")) <= 900 for ln in body.splitlines()) else "quoted-printable"


def headers(msg: EmailMessage) -> dict[str, str]:
    return {k: str(v) for k, v in msg.items()}


def to_bytes(msg: EmailMessage, crlf: bool = True) -> bytes:
    """RFC 5322 bytes (``policy.SMTP``: CRLF line endings) or ``\\n`` endings for terminals."""
    return msg.as_bytes(policy=policy.SMTP if crlf else policy.default)


def _check_out(out: Path, run_dir: Path) -> Path:
    out = out.expanduser().resolve()
    if out.is_dir():
        raise ValueError(f"--out is a directory: {out}")
    if out.parent == run_dir.expanduser().resolve() and out.name in _RUN_ARTIFACTS:
        raise ValueError(f"--out would overwrite the run artefact {out.name}; choose another path")
    return out


def cmd_email(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._run_digest_data import load_view
    from ariadne.features.pr_body import screen
    from ariadne.features.run_digest import parse_links

    cfg = _config(args)
    conf = feature_config(cfg, "email", DEFAULTS)
    sender = parse_addresses(args.sender or conf["from"], "--from")
    if len(sender) != 1:
        raise ValueError("--from needs exactly one address")
    to = parse_addresses(args.to or conf["to"], "--to")
    cc = parse_addresses(args.cc, "--cc")
    out = _check_out(args.out, args.run) if args.out else None
    top = int(args.top if args.top is not None else conf["top"])
    msg, parts = build_message(
        load_view(args.run), sender=sender[0], to=to, cc=cc, subject=args.subject,
        subject_prefix=_header_text(str(conf["subject_prefix"]), "subject_prefix"), top=top,
        reason_chars=int(conf["reason_chars"]), links=parse_links(conf["links"], args.link), attach=args.attach,
        domain=str(conf["domain"]))
    decision = screen(cfg, parts["text"])
    decision.pop("subject", None)  # never echo the text back in the verdict
    if not decision.get("allowed"):
        _emit({"allowed": False, "run": str(args.run), "guard": decision, "written": None})
        return 1
    info = {"allowed": True, "subject": parts["subject"], "to": to, "cc": cc, "sent": False,
            "attachments": parts["attachments"], "guard": decision}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        data = to_bytes(msg, crlf=True)
        out.write_bytes(data)
        _emit({**info, "written": str(out), "bytes": len(data)})
    elif args.format == "json":
        _emit({**info, "headers": headers(msg), "text": parts["text"], "html": parts["html"]})
    else:
        print(to_bytes(msg, crlf=False).decode("utf-8", errors="replace"), end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("email", help="RFC 5322 .eml summary of a run (text + HTML); guard-screened, never sent",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory (read-only)")
    p.add_argument("--to", action="append", metavar="ADDR", default=None,
                   help="recipient (repeatable or comma list; default: config, reviewers@example.invalid)")
    p.add_argument("--cc", action="append", metavar="ADDR", default=None, help="Cc recipient (repeatable)")
    p.add_argument("--from", dest="sender", default=None, metavar="ADDR",
                   help="sender (default: config, ariadne@example.invalid)")
    p.add_argument("--subject", default=None, help="subject line (default: spec + headline numbers)")
    p.add_argument("--attach", action="append", choices=tuple(ATTACHMENTS), default=None,
                   help="attach a run file (redacted): diff, report-md, summary (repeatable)")
    p.add_argument("--top", type=int, default=None, help="rollbacks and risky sites to list (default: config, 5)")
    p.add_argument("--link", action="append", metavar="NAME=URL", help="add a link line (repeatable)")
    p.add_argument("--format", choices=FORMATS, default="eml", help="stdout format: eml (default) or json")
    p.add_argument("--out", type=Path, default=None, help="write the .eml here (CRLF); prints a JSON summary")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_email)
