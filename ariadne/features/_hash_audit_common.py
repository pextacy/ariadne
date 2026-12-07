"""Shared report plumbing for the supply-chain / CI audits: ``hash-audit``, ``typosquat``,
``docker-audit``, ``gha-audit`` and ``redos``.

Each audit declares ``RULES = {rule id: (default severity, CWE or "", short description)}`` and
produces :class:`Finding` objects; this module adds the common CLI flags (on top of the repo-scan
flags of ``_unsafe_calls_common``), filters by ``--min-severity`` / ``--disable-rule``, counts,
gates on ``--fail-on`` and renders ``json`` / ``text`` / ``md`` / ``sarif``. Code excerpts are
passed through ``guard.policy.redact``; paths are repo-relative and the report names the root
directory only by its base name. Nothing here writes anywhere except the guarded ``--out``.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._unsafe_calls_common import at_least, md_cell as _md, resolve_roots

FORMATS: tuple[str, ...] = ("json", "text", "md", "sarif")
SEVERITIES: tuple[str, ...] = ("high", "medium", "low", "info")
_SARIF_LEVEL = {"high": "error", "medium": "warning", "low": "note", "info": "note"}

Rules = dict[str, tuple[str, str, str]]


@dataclass
class Finding:
    path: str
    line: int
    rule: str
    severity: str
    message: str
    code: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        extra = d.pop("extra")
        return {**d, **extra}


def make(rules: Rules, path: str, line: int, rule: str, message: str, code: str = "",
         severity: str | None = None, **extra: Any) -> Finding:
    """A finding with the rule's default severity (unless given), a redacted message and a redacted,
    shortened excerpt (messages often quote the offending value, so they are redacted too)."""
    from ariadne.guard.policy import redact

    text = redact(" ".join(str(code).split()))  # before truncating: a cut secret no longer matches
    if len(text) > 200:
        text = text[:197] + "..."
    return Finding(path, int(line), rule, severity or rules[rule][0], redact(str(message)), text, extra)


def bump(severity: str, steps: int) -> str:
    """Move a severity ``steps`` levels up (negative: down), clamped to the known range."""
    i = SEVERITIES.index(severity) - steps
    return SEVERITIES[max(0, min(len(SEVERITIES) - 1, i))]


def ignored(line_text: str, command: str, rule: str) -> bool:
    """``# <command>: ignore`` silences a line; ``# <command>: ignore[rule-a,rule-b]`` only those rules."""
    m = re.search(rf"{re.escape(command)}:\s*ignore(?:\[([^\]]*)\])?", line_text)
    if not m:
        return "# nosec" in line_text
    if m.group(1) is None:
        return True
    return rule in {r.strip() for r in m.group(1).split(",")}


def add_args(p: argparse.ArgumentParser, rules: Rules) -> None:
    from ariadne.features._unsafe_calls_common import add_scan_args

    add_scan_args(p, FORMATS)
    p.add_argument("--min-severity", choices=SEVERITIES, default=None, help="drop findings below this (default low)")
    p.add_argument("--fail-on", choices=SEVERITIES, default=None,
                   help="lowest severity that makes the exit code 1 (default medium)")
    p.add_argument("--disable-rule", action="append", metavar="RULE",
                   help=f"drop a rule (repeatable): {', '.join(rules)}")


def resolve_options(args: argparse.Namespace, name: str, defaults: dict[str, Any], rules: Rules) -> dict[str, Any]:
    """Defaults <- ``features.<name>`` <- CLI flags, validated."""
    from ariadne.features._unsafe_calls_common import check_severity, config_list, scan_options

    base = {"min_severity": "low", "fail_on": "medium", "disabled_rules": [], "max_findings": 2000,
            "include": [], "exclude": [], "exclude_dirs": []}
    opts = scan_options(args, name, {**base, **defaults})
    for key in ("min_severity", "fail_on"):
        if getattr(args, key, None) is not None:
            opts[key] = getattr(args, key)
        opts[key] = check_severity(opts[key], key)
    opts["disabled_rules"] = config_list(opts, "disabled_rules") + list(getattr(args, "disable_rule", None) or [])
    unknown = sorted(set(opts["disabled_rules"]) - set(rules))
    if unknown:
        raise ValueError(f"unknown rule(s) {unknown}; known: {', '.join(rules)}")
    if int(opts["max_findings"]) < 1:
        raise ValueError("max_findings must be >= 1")
    return opts


def build_report(command: str, base: Path, findings: list[Finding], opts: dict[str, Any], *,
                 files_scanned: int, errors: list[dict[str, str]] | None = None, suppressed: int = 0,
                 **extra: Any) -> dict[str, Any]:
    disabled = set(opts["disabled_rules"])
    kept = [f for f in findings if f.rule not in disabled and at_least(f.severity, opts["min_severity"])]
    order = {s: i for i, s in enumerate(SEVERITIES)}
    kept.sort(key=lambda f: (order[f.severity], f.path, f.line, f.rule, f.message))
    failing = sum(at_least(f.severity, opts["fail_on"]) for f in kept)
    limit = int(opts["max_findings"])
    return {
        "command": command, "root": base.name or str(base), "files_scanned": files_scanned,
        "errors": list(errors or []), "suppressed": suppressed,
        "min_severity": opts["min_severity"], "fail_on": opts["fail_on"],
        "counts": {"total": len(kept), "by_severity": {s: sum(f.severity == s for f in kept) for s in SEVERITIES},
                   "by_rule": dict(sorted(Counter(f.rule for f in kept).items(), key=lambda kv: (-kv[1], kv[0])))},
        "failing": failing, "ok": failing == 0,
        **extra,
        "findings": [f.to_dict() for f in kept[:limit]], "truncated": len(kept) > limit,
    }


def render_md(report: dict[str, Any], title: str, rules: Rules, sections: list[str] | None = None) -> str:
    c = report["counts"]
    sev = c["by_severity"]
    out = [f"# {title}", "", f"- Files scanned: {report['files_scanned']} ({len(report['errors'])} unreadable)",
           f"- Findings: {c['total']} (high {sev['high']}, medium {sev['medium']}, low {sev['low']}, "
           f"info {sev['info']}); suppressed: {report['suppressed']}",
           f"- Gate (fail on `{report['fail_on']}`): **{'PASS' if report['ok'] else 'FAIL'}**", ""]
    out += list(sections or [])
    if c["by_rule"]:
        out += ["| Rule | Description | Count |", "|---|---|--:|"]
        out += [f"| `{r}` | {_md(rules[r][2])} | {n} |" for r, n in c["by_rule"].items()]
        out.append("")
    if report["findings"]:
        out += ["## Findings", "", "| Severity | Location | Rule | Code | Why |", "|---|---|---|---|---|"]
        out += [f"| {f['severity']} | `{_md(f['path'])}:{f['line']}` | `{f['rule']}` | `{_md(f['code'])}` | "
                f"{_md(f['message'])} |" for f in report["findings"]]
        out.append("")
    if report["truncated"]:
        out.append(f"_Output truncated to {len(report['findings'])} findings._")
    for e in report["errors"]:
        out.append(f"- unreadable `{_md(e['path'])}`: {_md(e['error'])}")
    return "\n".join(out) + "\n"


def render_text(report: dict[str, Any], title: str, lines: list[str] | None = None) -> str:
    c = report["counts"]
    sev = c["by_severity"]
    out = [f"{title}: {c['total']} finding(s) in {report['files_scanned']} file(s) "
           f"(high {sev['high']}, medium {sev['medium']}, low {sev['low']}, info {sev['info']}) - "
           f"{'PASS' if report['ok'] else 'FAIL'} (fail on {report['fail_on']})"]
    out += list(lines or [])
    for f in report["findings"]:
        out.append(f"{f['path']}:{f['line']}: {f['severity']} [{f['rule']}] {f['message']}")
        if f.get("code"):
            out.append(f"    {f['code']}")
    if report["truncated"]:
        out.append("... (truncated)")
    for e in report["errors"]:
        out.append(f"error: {e['path']}: {e['error']}")
    return "\n".join(out) + "\n"


def render_sarif(report: dict[str, Any], tool: str, rules: Rules) -> dict[str, Any]:
    used = sorted({f["rule"] for f in report["findings"]})
    sarif_rules = []
    for r in used:
        sev, cwe, desc = rules[r]
        props: dict[str, Any] = {"severity": sev, "tags": ["security", "supply-chain"] + ([cwe] if cwe else [])}
        if cwe:
            props["cwe"] = cwe
        sarif_rules.append({"id": r, "shortDescription": {"text": desc}, "properties": props})
    results = [{"ruleId": f["rule"], "ruleIndex": used.index(f["rule"]), "level": _SARIF_LEVEL[f["severity"]],
                "message": {"text": f["message"]},
                "locations": [{"physicalLocation": {"artifactLocation": {"uri": f["path"]},
                                                    "region": {"startLine": max(1, f["line"])}}}],
                "properties": {"severity": f["severity"]}} for f in report["findings"]]
    return {"version": "2.1.0", "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "runs": [{"tool": {"driver": {"name": f"ariadne-{tool}", "rules": sarif_rules}}, "results": results}]}


def emit(args: argparse.Namespace, report: dict[str, Any], *, title: str, tool: str, rules: Rules,
         md_sections: list[str] | None = None, text_lines: list[str] | None = None) -> int:
    """Render in ``args.format``, print or write ``--out``; exit code 1 when the gate fails."""
    from ariadne.features._unsafe_calls_common import emit_output

    fmt = getattr(args, "format", "json")
    if fmt == "md":
        rendered = render_md(report, title, rules, md_sections)
    elif fmt == "text":
        rendered = render_text(report, title, text_lines)
    elif fmt == "sarif":
        rendered = json.dumps(render_sarif(report, tool, rules), indent=2) + "\n"
    else:
        rendered = json.dumps(report, indent=2, default=str) + "\n"
    emit_output(args, rendered, {"total": report["counts"]["total"], "failing": report["failing"],
                                 "ok": report["ok"]})
    return 0 if report["ok"] else 1


def read_text(path: Path, limit: int = 2_000_000) -> str:
    """File text (UTF-8, undecodable bytes replaced); raises ValueError for files over ``limit`` bytes."""
    size = path.stat().st_size
    if size > limit:
        raise ValueError(f"file too large ({size} bytes)")
    return path.read_bytes().decode("utf-8", errors="replace")
