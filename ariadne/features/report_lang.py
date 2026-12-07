"""Report in another language: render a run's migration report from built-in message catalogs.

Usage::

    ariadne report-lang --run runs/offline-migrate-final --lang tr      # Turkish markdown on stdout
    ariadne report-lang --run RUN --lang de --out /tmp/bericht.md       # write it; JSON summary on stdout
    ariadne report-lang --run RUN --lang es --format json               # {lang, markdown, missing_keys}
    ariadne report-lang --run RUN --lang tr --max-rows 10               # shorter tables
    ariadne report-lang --list                                          # languages + catalog coverage

Languages: ``en`` (reference), ``tr``, ``de``, ``es``. Headings, labels, risk levels, statuses,
tag names, counted phrases (with plural forms) and number formats (decimal comma, percent
placement such as Turkish ``%99,0``) come from the catalogs in ``_report_lang_catalog``. A key a
catalog lacks falls back to English and is reported in ``missing_keys``.

Content is never translated: spec ids, the spec description, file paths, code snippets, test
names and tool messages (skip/rollback reasons, guard reasons) stay exactly as the run recorded
them, in backticks or in columns marked "original". All of it is secret-redacted.

Sections: metadata, spec description, summary (site/batch status, test state, gate runs), risk
table, batches, changed sites, unchanged sites grouped by reason, guard blocks, recall/precision.

Reads the run directory only (``summary.json``, ``plan.json``, ``sites.json``, ``events.jsonl``,
``report.json``, ``eval.json``); ``--out`` is the sole write. Config (``features.report-lang``,
optional): ``lang`` (default en), ``max_rows`` (default 30), ``reason_chars`` (default 160).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ariadne.features._shared import md_cell_escape as _cell

FEATURE = {
    "name": "report-lang",
    "summary": "render a run's report in another language (tr, en, de, es) from built-in message catalogs; "
               "code and paths untouched; --list shows catalog coverage",
    "commands": ["report-lang"],
}

DEFAULTS: dict[str, Any] = {"lang": "en", "max_rows": 30, "reason_chars": 160}
FORMATS: tuple[str, ...] = ("md", "json")
RISKS: tuple[str, ...] = ("high", "medium", "low")
STATUSES: tuple[str, ...] = ("applied", "rolled_back", "skipped", "failed", "pending")
BATCH_STATUSES: tuple[str, ...] = ("kept", "rolled_back", "skipped", "pending")
_RUN_ARTIFACTS = frozenset({"summary.json", "plan.json", "sites.json", "events.jsonl", "report.json",
                            "report.md", "eval.json", "diff.patch", "candidates.json"})


def languages() -> dict[str, str]:
    from ariadne.features._report_lang_catalog import LANG_NAMES

    return dict(LANG_NAMES)


def coverage(lang: str) -> dict[str, Any]:
    """Keys of the English reference present (with every needed plural form) in ``lang``."""
    from ariadne.features._report_lang_catalog import CATALOGS, EN

    cat = CATALOGS.get(lang)
    if cat is None:
        raise ValueError(f"unknown language {lang!r}; choose from {', '.join(CATALOGS)}")
    missing = []
    for key, ref in EN.items():
        val = cat.get(key)
        if val is None or (isinstance(ref, dict) and (not isinstance(val, dict) or "other" not in val)):
            missing.append(key)
        elif isinstance(ref, str) and not isinstance(val, str):
            missing.append(key)
    total = len(EN)
    return {"lang": lang, "name": languages()[lang], "keys": total, "translated": total - len(missing),
            "coverage": round((total - len(missing)) / total, 4) if total else 1.0, "missing": missing,
            "extra": sorted(set(cat) - set(EN))}


class Messages:
    """``t(key, **fields)`` and ``n(key, count)`` for one language, falling back to English."""

    def __init__(self, lang: str):
        from ariadne.features._report_lang_catalog import CATALOGS, EN, NUMBERS

        if lang not in CATALOGS:
            raise ValueError(f"unknown language {lang!r}; choose from {', '.join(CATALOGS)}")
        self.lang, self.cat, self.ref, self.num = lang, CATALOGS[lang], EN, NUMBERS[lang]
        self.missing: set[str] = set()

    def _raw(self, key: str) -> Any:
        if key in self.cat:
            return self.cat[key]
        if key in self.ref:
            self.missing.add(key)
            return self.ref[key]
        raise KeyError(f"no message {key!r}")

    def t(self, key: str, **fields: Any) -> str:
        raw = self._raw(key)
        if isinstance(raw, dict):
            raw = raw.get("other", "")
        return str(raw).format(**fields)

    def n(self, key: str, count: int) -> str:
        raw = self._raw(key)
        if isinstance(raw, str):
            return raw.format(n=self.int(count))
        form = raw.get("one") if count == 1 and "one" in raw else raw.get("other", "")
        return str(form).format(n=self.int(count))

    def has(self, key: str) -> bool:
        return key in self.cat or key in self.ref

    def int(self, value: int) -> str:
        return str(value)

    def pct(self, value: float | None) -> str:
        if value is None:
            return self.t("na")
        return self.num["pct"].format(v=f"{value * 100:.1f}".replace(".", self.num["decimal"]))

    def secs(self, value: float | None) -> str:
        return "-" if value is None else f"{value:.1f}".replace(".", self.num["decimal"]) + " s"

    def label(self, prefix: str, value: Any, fallback: str = "") -> str:
        """Translated enum value (``risk_high``, ``status_kept``, ``tag_touches-auth``); unknowns as code."""
        key = f"{prefix}_{value}"
        return self.t(key) if self.has(key) else (fallback or _code(value))


def _clean(text: Any, limit: int = 0) -> str:
    from ariadne.guard.policy import redact

    s = " ".join(redact(str(text if text is not None else "")).split())
    return s if not limit or len(s) <= limit else s[:max(limit - 3, 1)].rstrip() + "..."


def _code(text: Any, limit: int = 0) -> str:
    s = _clean(text, limit).replace("`", "'")
    return f"`{_cell(s)}`" if s else "-"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + \
        ["| " + " | ".join(r) + " |" for r in rows]


def _precision(view: Any, which: str) -> float | None:
    for src in (view.eval, view.report.get("recall") or {}, (view.summary.get("eval") or {})):
        val = (src.get(which) or {}).get("precision") if isinstance(src, dict) else None
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def _status_list(m: Messages, counts: dict[str, int], order: tuple[str, ...]) -> str:
    return " · ".join(f"{m.label('status', k)} {m.int(counts.get(k, 0))}" for k in order) or "-"


def _summary(view: Any, m: Messages, met: dict[str, Any]) -> list[str]:
    s = met["sites"]
    out = ["## " + m.t("summary_heading"), "",
           m.t("summary_sites", sites=m.n("n_sites", s["total"]), files=m.n("n_files", s["files"] or 0)), "",
           f"- {m.t('site_status_line')}: {_status_list(m, s['status'], STATUSES)}",
           f"- {m.t('batch_status_line', batches=m.n('n_batches', sum(met['batches'].values())))}: "
           f"{_status_list(m, met['batches'], BATCH_STATUSES)}"]
    base = view.report.get("baseline_tests") if isinstance(view.report.get("baseline_tests"), dict) else None
    state = {True: m.t("state_green"), False: m.t("state_red")}
    if base and base.get("summary"):
        out.append("- " + m.t("baseline_line", state=state.get(base.get("passed"), m.t("state_unknown")),
                                summary=_code(base.get("summary"))))
    final = met["tests"]["final"]
    if final:
        src = final["source"]
        source = m.t("source_batch", batch=_code(src.split(" ", 1)[1])) if src.startswith("batch ") \
            else m.t("source_baseline")
        out.append("- " + m.t("final_line", state=state.get(final["passed"], m.t("state_unknown")), source=source))
    else:
        out.append("- " + m.t("no_tests"))
    t = met["tests"]
    if t["runs"]:
        out.append("- " + m.t("gate_runs", runs=m.int(t["runs"]), passed=m.int(t["passed"]), failed=m.int(t["failed"])))
    return out


def _risk(view: Any, m: Messages) -> list[str]:
    rows = []
    for risk in (*RISKS, None):
        group = [s for s in view.sites if (s.get("risk") if s.get("risk") in RISKS else None) == risk]
        if not group:
            continue
        c = Counter(str(s.get("status") or "pending") for s in group)
        tags = Counter(str(t) for s in group for t in s.get("tags") or [])
        rows.append([m.label("risk", risk or "unknown"), m.int(len(group)),
                     *[m.int(c.get(st, 0)) for st in STATUSES],
                     ", ".join(f"{m.label('tag', k)} ×{v}" for k, v in tags.most_common()) or "-"])
    head = [m.t("col_risk"), m.t("col_sites"), *[m.label("status", st) for st in STATUSES], m.t("col_tags")]
    return ["## " + m.t("risk_heading"), ""] + (_table(head, rows) if rows else [m.t("none")])


def _batches(view: Any, m: Messages, opts: dict[str, Any]) -> list[str]:
    rows = []
    for b in view.batches[:opts["max_rows"]]:
        tr = b.get("test_result") if isinstance(b.get("test_result"), dict) else {}
        tests = "-"
        if tr.get("summary"):
            tests = f"{m.t('test_pass') if tr.get('passed') else m.t('test_fail')}: {_code(tr['summary'])}"
            if isinstance(tr.get("duration_s"), (int, float)):
                tests += f"; {m.secs(float(tr['duration_s']))}"
        rows.append([_code(b.get("id")), m.label("risk", b.get("risk") or "unknown"),
                     m.label("status", b.get("status") or "pending"), m.int(len(b.get("site_ids") or [])),
                     m.int(len(b.get("edits") or [])), tests,
                     _cell(_clean(b.get("notes"), opts["reason_chars"])) or "-"])
    out = ["## " + m.t("batches_heading"), ""]
    if not rows:
        return out + [m.t("none")]
    out += _table([m.t(k) for k in ("col_batch", "col_risk", "col_status", "col_sites", "col_edits", "col_tests",
                                    "col_notes")], rows)
    if len(view.batches) > opts["max_rows"]:
        out += ["", m.t("more", n=m.int(len(view.batches) - opts["max_rows"]))]
    return out


def _sites(view: Any, m: Messages, opts: dict[str, Any]) -> list[str]:
    changed = [s for s in view.sites if s.get("status") == "applied"]
    out = ["## " + m.t("changed_heading", n=m.int(len(changed))), ""]
    if changed:
        rows = [[_code(f"{s.get('path')}:{s.get('line')}"), m.label("risk", s.get("risk") or "unknown"),
                 _code(s.get("snippet"), 120)] for s in changed[:opts["max_rows"]]]
        out += _table([m.t("col_location"), m.t("col_risk"), m.t("col_code")], rows)
        if len(changed) > opts["max_rows"]:
            out += ["", m.t("more", n=m.int(len(changed) - opts["max_rows"]))]
    else:
        out.append(m.t("none"))
    left = [s for s in view.sites if s.get("status") != "applied"]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for s in left:
        groups[(str(s.get("status") or "pending"), _clean(s.get("skip_reason"), opts["reason_chars"]))].append(s)
    out += ["", "## " + m.t("unchanged_heading", n=m.int(len(left))), ""]
    if not groups:
        return out + [m.t("none")]
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    rows = [[m.label("status", st), m.int(len(v)), _cell(reason) or "-",
             ", ".join(_code(f"{s.get('path')}:{s.get('line')}") for s in v[:3])]
            for (st, reason), v in ranked[:opts["max_rows"]]]
    out += _table([m.t("col_status"), m.t("col_sites"), m.t("col_reason"), m.t("col_examples")], rows)
    if len(ranked) > opts["max_rows"]:
        out += ["", m.t("more", n=m.int(len(ranked) - opts["max_rows"]))]
    return out


def _guard(view: Any, m: Messages, opts: dict[str, Any]) -> list[str]:
    blocks = [b for b in view.report.get("guard_blocks") or [] if isinstance(b, dict)]
    if not blocks:
        blocks = [e for e in view.events if e["event"] == "guard.decision" and e.get("allowed") is False]
    out = ["## " + m.t("guard_heading", n=m.int(len(blocks))), ""]
    if not blocks:
        return out + [m.t("guard_none")]
    rows = [[_code(b.get("kind")), _cell(_clean("; ".join(map(str, b.get("reasons") or [])), opts["reason_chars"])),
             _code(b.get("subject"), 80)] for b in blocks[:opts["max_rows"]]]
    return out + _table([m.t("col_kind"), m.t("col_reasons"), m.t("col_code")], rows)


def _recall(view: Any, m: Messages, met: dict[str, Any]) -> list[str]:
    rows = [[m.t(f"row_{w}"), m.pct(met["recall"][w]), m.pct(_precision(view, w))] for w in ("sites", "retrieval")]
    return ["## " + m.t("recall_heading"), ""] + _table([m.t("col_measure"), m.t("col_recall"),
                                                         m.t("col_precision")], rows)


def render(view: Any, lang: str, opts: dict[str, Any]) -> tuple[str, Messages]:
    """The translated markdown report and the ``Messages`` used (for ``missing``)."""
    from ariadne.features._run_digest_data import metrics

    m = Messages(lang)
    met = metrics(view, top=0)
    spec = view.spec
    meta = [f"- {m.t('meta_spec')}: {_code(spec.get('id'))}", f"- {m.t('meta_run')}: {_code(view.name)}"]
    for key, val in (("meta_planner", met.get("planner")), ("meta_sie_mode", met.get("sie_mode")),
                     ("meta_branch", view.summary.get("branch")), ("meta_generated", view.report.get("generated_at"))):
        if val:
            meta.append(f"- {m.t(key)}: {_code(val)}")
    if met.get("dry_run"):
        meta.append(f"- **{m.t('meta_dry_run')}**")
    parts: list[list[str]] = [["# " + m.t("title", title=_clean(spec.get("title") or spec.get("id") or view.name))],
                              meta]
    if spec.get("description"):
        parts.append(["## " + m.t("desc_heading"), "", "> " + _clean(spec["description"])])
    parts += [_summary(view, m, met), _risk(view, m), _batches(view, m, opts), _sites(view, m, opts),
              _guard(view, m, opts), _recall(view, m, met),
              ["---", "_" + m.t("footer", lang=f"{lang}, {languages()[lang]}", run=_clean(view.name)) + "_"]]
    return "\n\n".join("\n".join(p) for p in parts) + "\n", m


def _list_text(rows: list[dict[str, Any]]) -> str:
    out = ["| Code | Language | Translated | Coverage | Missing |", "|---|---|--:|--:|---|"]
    out += [f"| {r['lang']} | {r['name']} | {r['translated']}/{r['keys']} | {r['coverage'] * 100:.1f}% | "
            f"{', '.join(r['missing']) or '-'} |" for r in rows]
    return "\n".join(out) + "\n"


def cmd_report_lang(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.features._run_digest_data import load_view

    opts = feature_config(_config(args), "report-lang", DEFAULTS)
    if args.list:
        rows = [coverage(code) for code in languages()]
        if args.format == "md":
            print(_list_text(rows), end="")
        else:
            _emit({"languages": rows})
        return 0
    if args.run is None:
        raise ValueError("--run is required (or use --list)")
    lang = (args.lang or str(opts["lang"])).lower()
    if lang not in languages():
        raise ValueError(f"unknown language {lang!r}; choose from {', '.join(languages())}")
    for key in ("max_rows", "reason_chars"):
        if not isinstance(opts[key], int) or opts[key] < 1:
            raise ValueError(f"features.report-lang.{key} must be a positive integer, got {opts[key]!r}")
    if args.max_rows is not None:
        if args.max_rows < 1:
            raise ValueError("--max-rows must be >= 1")
        opts["max_rows"] = args.max_rows
    out = None
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_dir() or out.name in _RUN_ARTIFACTS or out.is_relative_to(args.run.expanduser().resolve()):
            raise ValueError(f"--out must be a file outside the run directory, not {out}")
    md, m = render(load_view(args.run), lang, opts)
    info = {"lang": lang, "name": languages()[lang], "missing_keys": sorted(m.missing)}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        _emit({**info, "written": str(out), "chars": len(md)})
    elif args.format == "json":
        _emit({**info, "run": str(args.run), "markdown": md})
    else:
        print(md, end="")
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("report-lang", help="render a run's report in tr/en/de/es from built-in catalogs",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, default=None, help="run directory (read-only)")
    p.add_argument("--lang", type=str.lower, default=None, metavar="LANG",
                   help="language code: tr, en, de or es (default: config, en)")
    p.add_argument("--list", action="store_true", help="list languages and message-catalog coverage")
    p.add_argument("--format", choices=FORMATS, default=None,
                   help="md (report default) or json (--list default)")
    p.add_argument("--max-rows", type=int, default=None, help="rows per table (default: config, 30)")
    p.add_argument("--out", type=Path, default=None, help="write the markdown here; prints a JSON summary instead")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_report_lang)
