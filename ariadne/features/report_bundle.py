"""Report bundle: run every reporting exporter for one run into a single directory, with an index.

Usage::

    ariadne bundle --run runs/offline-migrate-final --out-dir /tmp/bundle
    ariadne bundle --run RUN --out-dir DIR --only sarif,junit --only diffstat
    ariadne bundle --run RUN --out-dir DIR --lang tr                  # adds report.tr.md (report-lang)
    ariadne bundle --run RUN --out-dir DIR --force                    # reuse a non-empty directory
    ariadne bundle --list                                             # the exporters and their files

Exporters (``--only`` picks a subset; ``report-lang`` is added by ``--lang`` or ``--only``)::

    html-report  report.html        sarif      ariadne.sarif     junit     junit.xml
    pr-body      pr-body.md         diffstat   diffstat.md       csv       csv/*.csv
    checklist    checklist.md       email      summary.eml       digest    digest.txt
    changelog    changelog.md       report-lang report.<lang>.md

Most exporters are called in-process through the functions their feature modules expose
(``build_sarif``, ``build_junit``, ``build_report``, ``render`` ...). Those without a reusable
function (``digest``, ``changelog``) run through ``ariadne.cli.main`` with stdout captured. Text
from guard-screened exporters (``pr-body``, ``email``) is written only when the guard allows it.
One failing exporter does not stop the others; its error is recorded.

The output directory gets ``index.md`` (what each file is, size, sha256, exporter status and the
run's headline numbers) and ``manifest.json`` (sha256 and byte size of every file, exporter
statuses). ``--out-dir`` may not be the run directory or lie inside it. A non-empty directory is
refused unless it holds an earlier bundle (its ``manifest.json``) or ``--force`` is given; files of
the earlier bundle that are not produced again are removed.

The run is only read. Exit codes: 0 every exporter ok or skipped (nothing to export), 1 an
exporter failed or was blocked by the guard, 2 bad input.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

FEATURE = {
    "name": "bundle",
    "summary": "one-shot export bundle of a run (html, sarif, junit, pr-body, diffstat, csv, checklist, email, "
               "digest, changelog) with index.md and a sha256 manifest.json",
    "commands": ["bundle"],
}

MANIFEST = "manifest.json"
INDEX = "index.md"


class Skip(Exception):
    """The exporter has nothing to export for this run (not an error)."""


class Blocked(Exception):
    """The guard refused the exporter's text."""


@dataclass
class Ctx:
    run: Path
    out: Path
    cfg: dict[str, Any]
    cli_args: list[str]
    lang: str | None = None
    written: list[str] = field(default_factory=list)

    def write(self, rel: str, data: str | bytes) -> None:
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():  # a reused directory: never write through a planted link
            path.unlink()
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            path.write_bytes(data)
        self.written.append(rel)


def _cli(ctx: Ctx, argv: list[str]) -> str:
    """``ariadne.cli.main(argv)`` with stdout captured; RuntimeError on a non-zero exit."""
    from ariadne.cli import main

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = main([*argv, *ctx.cli_args])
        except SystemExit as e:  # argparse errors
            rc = e.code if isinstance(e.code, int) else 2
    if rc != 0:
        raise RuntimeError(f"`ariadne {argv[0]}` exited {rc}: {err.getvalue().strip()[-300:]}")
    return out.getvalue()


def _need(ctx: Ctx, *names: str) -> None:
    if not any((ctx.run / n).is_file() for n in names):
        raise Skip(f"run has no {' / '.join(names)}")


def ex_html(ctx: Ctx) -> str:
    from ariadne.features import feature_config, html_report

    _need(ctx, *html_report.ARTIFACTS)
    page, info = html_report.build_report(ctx.run, ctx.out / "report.html",
                                          feature_config(ctx.cfg, "html-report", html_report.DEFAULTS))
    ctx.write("report.html", page)
    return f"{info['sections']['sites']} sites, {info['sections']['batches']} batches"


def ex_sarif(ctx: Ctx) -> str:
    from ariadne.features import sarif_export

    _need(ctx, "sites.json", "report.json")
    doc = sarif_export.build_sarif(ctx.run)
    ctx.write("ariadne.sarif", json.dumps(doc, indent=2) + "\n")
    return f"{len(doc['runs'][0]['results'])} results"


def ex_junit(ctx: Ctx) -> str:
    from ariadne.features import junit_export

    _need(ctx, "plan.json")
    root, counts = junit_export.build_junit(junit_export.load_run(ctx.run), cfg=ctx.cfg)
    ctx.write("junit.xml", junit_export.to_xml(root))
    return ", ".join(f"{k} {v}" for k, v in counts.items() if k != "time_s")


def _screen(ctx: Ctx, text: str) -> None:
    from ariadne.features.pr_body import screen

    decision = screen(ctx.cfg, text)
    if not decision.get("allowed"):
        raise Blocked("guard refused the text: " + "; ".join(map(str, decision.get("reasons") or []))[:300])


def ex_pr_body(ctx: Ctx) -> str:
    from ariadne.features import feature_config, pr_body

    _need(ctx, "plan.json")
    run = pr_body.load_run(ctx.run)
    title, body = pr_body.render(run, feature_config(ctx.cfg, "pr-body", pr_body.DEFAULTS),
                                 pr_body.owners_by_path(run.sites, None))
    _screen(ctx, body)
    ctx.write("pr-body.md", body)
    return title


def ex_diffstat(ctx: Ctx) -> str:
    from ariadne.features import diffstat

    _need(ctx, "diff.patch")
    plan_path = ctx.run / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else None
    stats = diffstat.summarise(diffstat.parse_patch((ctx.run / "diff.patch").read_text(encoding="utf-8",
                                                                                        errors="replace")),
                               plan if isinstance(plan, dict) else None)
    ctx.write("diffstat.md", diffstat.render_md(stats))
    return stats["summary"]


def ex_csv(ctx: Ctx) -> str:
    from ariadne.features import csv_export

    _need(ctx, "sites.json", "plan.json", "report.json")
    res = csv_export.export(ctx.run, ctx.out / "csv")
    ctx.written += [f"csv/{Path(f['path']).name}" for f in res["files"].values()]
    return ", ".join(f"{t} {f['rows']}" for t, f in res["files"].items())


def ex_checklist(ctx: Ctx) -> str:
    from ariadne.features import feature_config, review_checklist
    from ariadne.features._run_digest_data import load_view

    data = review_checklist.build(load_view(ctx.run),
                                  feature_config(ctx.cfg, "checklist", review_checklist.DEFAULTS))
    ctx.write("checklist.md", review_checklist.render_md(data))
    return f"{data['n_checks']} items"


def ex_email(ctx: Ctx) -> str:
    from ariadne.features import email_report, feature_config
    from ariadne.features._run_digest_data import load_view

    conf = feature_config(ctx.cfg, "email", email_report.DEFAULTS)
    msg, parts = email_report.build_message(
        load_view(ctx.run), sender=email_report.parse_addresses(conf["from"], "from")[0],
        to=email_report.parse_addresses(conf["to"], "to"), subject_prefix=str(conf["subject_prefix"]),
        top=int(conf["top"]), reason_chars=int(conf["reason_chars"]), domain=str(conf["domain"]))
    _screen(ctx, parts["text"])
    ctx.write("summary.eml", email_report.to_bytes(msg, crlf=True))
    return parts["subject"]


def ex_report_lang(ctx: Ctx) -> str:
    from ariadne.features import feature_config, report_lang
    from ariadne.features._run_digest_data import load_view

    opts = feature_config(ctx.cfg, "report-lang", report_lang.DEFAULTS)
    lang = (ctx.lang or str(opts["lang"])).lower()
    md, _ = report_lang.render(load_view(ctx.run), lang, opts)
    ctx.write(f"report.{lang}.md", md)
    return report_lang.languages().get(lang, lang)


def ex_digest(ctx: Ctx) -> str:
    text = _cli(ctx, ["digest", "--run", str(ctx.run)])
    ctx.write("digest.txt", text)
    return f"{len(text)} chars (via CLI)"


def ex_changelog(ctx: Ctx) -> str:
    _need(ctx, "plan.json")
    text = _cli(ctx, ["changelog", "--run", str(ctx.run), "--format", "md"])
    ctx.write("changelog.md", text)
    return "Keep-a-Changelog entry (via CLI)"


# name -> (function, files, description, how it is called)
EXPORTERS: dict[str, tuple[Callable[[Ctx], str], str, str, str]] = {
    "html-report": (ex_html, "report.html", "standalone offline HTML report", "in-process"),
    "sarif": (ex_sarif, "ariadne.sarif", "SARIF 2.1.0 for code scanning", "in-process"),
    "junit": (ex_junit, "junit.xml", "batch test gates as JUnit XML", "in-process"),
    "pr-body": (ex_pr_body, "pr-body.md", "pull-request description (guard-screened)", "in-process"),
    "diffstat": (ex_diffstat, "diffstat.md", "per file/dir/batch diffstat", "in-process"),
    "csv": (ex_csv, "csv/*.csv", "sites, batches and edits as CSV", "in-process"),
    "checklist": (ex_checklist, "checklist.md", "reviewer checklist", "in-process"),
    "email": (ex_email, "summary.eml", "RFC 5322 summary email, not sent (guard-screened)", "in-process"),
    "digest": (ex_digest, "digest.txt", "short chat digest", "cli"),
    "changelog": (ex_changelog, "changelog.md", "Keep-a-Changelog entry", "cli"),
    "report-lang": (ex_report_lang, "report.<lang>.md", "report in another language", "in-process"),
}
OPTIONAL = frozenset({"report-lang"})


def parse_only(items: list[str] | None, lang: str | None) -> list[str]:
    chosen = [x.strip() for item in items or [] for x in item.split(",") if x.strip()]
    if bad := sorted(set(chosen) - set(EXPORTERS)):
        raise ValueError(f"unknown exporter {bad}; choose from {', '.join(EXPORTERS)}")
    if not chosen:
        chosen = [n for n in EXPORTERS if n not in OPTIONAL or (n == "report-lang" and lang)]
    return [n for n in EXPORTERS if n in chosen]


def check_out_dir(out: Path, run: Path, force: bool) -> tuple[Path, dict[str, Any] | None]:
    """Resolved out dir and the previous manifest (if any); ValueError when unsafe."""
    out, run = Path(out).expanduser().resolve(), Path(run).expanduser().resolve()
    if out == run or out.is_relative_to(run):
        raise ValueError(f"--out-dir {out} is inside the run directory {run}; choose a directory outside it")
    if out.exists() and not out.is_dir():
        raise ValueError(f"--out-dir exists and is not a directory: {out}")
    previous = None
    if out.is_dir() and any(out.iterdir()):
        mf = out / MANIFEST
        try:
            previous = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else None
        except json.JSONDecodeError:
            previous = None
        if not (isinstance(previous, dict) and previous.get("tool") == "ariadne bundle") and not force:
            raise ValueError(f"--out-dir {out} is not empty and holds no earlier bundle; pass --force to use it")
    return out, previous if isinstance(previous, dict) else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _remove_stale(out: Path, previous: dict[str, Any] | None, keep: set[str]) -> list[str]:
    removed = []
    for entry in (previous or {}).get("files") or []:
        rel = str(entry.get("path") or "") if isinstance(entry, dict) else ""
        if not rel or rel in keep:
            continue
        parent = (out / rel).parent.resolve()
        target = parent / Path(rel).name  # the entry itself: a link is removed, never followed
        if parent.is_relative_to(out) and (target.is_symlink() or target.is_file()):
            target.unlink()
            removed.append(rel)
            while parent != out and parent.is_relative_to(out) and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent
    return removed


def render_index(run: Path, metrics: dict[str, Any] | None, results: dict[str, dict[str, Any]],
                 files: list[dict[str, Any]]) -> str:
    from ariadne.guard.policy import redact

    def cell(x: Any) -> str:
        return redact(" ".join(str(x).split())).replace("|", "\\|")

    out = [f"# Ariadne bundle: {cell(run.name)}", ""]
    if metrics:
        s, b = metrics["sites"], metrics["batches"]
        out += [f"- Spec: `{cell(metrics.get('spec'))}` - {cell(metrics.get('title') or '')}",
                f"- Sites: {s['migrated']}/{s['total']} migrated, {s['residue']} left",
                "- Batches: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in b.items()), ""]
    out += ["## Files", "", "| File | Exporter | Bytes | sha256 |", "|---|---|--:|---|"]
    out += [f"| [{cell(f['path'])}]({f['path']}) | {f['exporter']} | {f['bytes']} | `{f['sha256'][:16]}` |"
            for f in files]
    out += ["", "## Exporters", "", "| Exporter | Status | Via | Detail |", "|---|---|---|---|"]
    out += [f"| {n} | {r['status']} | {EXPORTERS[n][3]} | {cell(r.get('detail') or r.get('error') or '-')} |"
            for n, r in results.items()]
    out += ["", f"Full checksums are in `{MANIFEST}`. Generated by `ariadne bundle`; the run directory was only "
                "read."]
    return "\n".join(out) + "\n"


def build_bundle(run: Path, out: Path, *, only: list[str], cfg: dict[str, Any], cli_args: list[str] | None = None,
                 lang: str | None = None, previous: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run the chosen exporters into ``out`` and write index.md + manifest.json."""
    from ariadne.features._run_digest_data import load_view, metrics

    view = load_view(run)  # validates the run directory
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(run=Path(run).resolve(), out=out, cfg=cfg, cli_args=cli_args or [], lang=lang)
    results: dict[str, dict[str, Any]] = {}
    owner: dict[str, str] = {}
    for name in only:
        start, before = time.monotonic(), len(ctx.written)
        try:
            detail = EXPORTERS[name][0](ctx)
            status = {"status": "ok", "detail": detail}
        except Skip as e:
            status = {"status": "skipped", "detail": str(e)}
        except Blocked as e:
            status = {"status": "blocked", "error": str(e)}
        except Exception as e:  # one exporter must not break the bundle
            status = {"status": "error", "error": f"{type(e).__name__}: {e}"[:500]}
        new = ctx.written[before:]
        owner.update({rel: name for rel in new})
        results[name] = {**status, "files": new, "seconds": round(time.monotonic() - start, 3)}
    try:
        m = metrics(view, top=0)
    except Exception:
        m = None
    produced = list(dict.fromkeys(ctx.written))
    removed = _remove_stale(out, previous, set(produced) | {INDEX, MANIFEST})

    def entry(rel: str, exporter: str) -> dict[str, Any]:
        p = out / rel
        return {"path": rel, "exporter": exporter, "bytes": p.stat().st_size, "sha256": _sha256(p)}

    files = [entry(rel, owner[rel]) for rel in produced]
    ctx.write(INDEX, render_index(ctx.run, m, results, files))
    files.append(entry(INDEX, "bundle"))
    manifest = {"tool": "ariadne bundle", "version": 1, "run": str(ctx.run), "run_name": ctx.run.name,
                "spec": (m or {}).get("spec"), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "exporters": results, "files": files, "removed_stale": removed}
    ctx.write(MANIFEST, json.dumps(manifest, indent=2) + "\n")
    return manifest


def cmd_bundle(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit

    if args.list:
        _emit({"exporters": [{"name": n, "files": f, "description": d, "via": v, "default": n not in OPTIONAL}
                             for n, (_, f, d, v) in EXPORTERS.items()]})
        return 0
    if args.run is None or args.out_dir is None:
        raise ValueError("--run and --out-dir are required (or use --list)")
    run = args.run.expanduser().resolve()
    if not run.is_dir():
        raise ValueError(f"run directory not found: {run}")
    cfg = _config(args)
    if args.lang:
        from ariadne.features.report_lang import languages

        if args.lang.lower() not in languages():
            raise ValueError(f"unknown language {args.lang!r}; choose from {', '.join(languages())}")
    only = parse_only(args.only, args.lang)
    out, previous = check_out_dir(args.out_dir, run, args.force)
    cli_args = (["--config", str(args.config)] if args.config else []) + \
        [x for item in args.set or [] for x in ("--set", item)]
    manifest = build_bundle(run, out, only=only, cfg=cfg, cli_args=cli_args, lang=args.lang, previous=previous)
    bad = {n: r["status"] for n, r in manifest["exporters"].items() if r["status"] in ("error", "blocked")}
    _emit({"out_dir": str(out), "files": len(manifest["files"]),
           "exporters": {n: r["status"] for n, r in manifest["exporters"].items()},
           "problems": {n: manifest["exporters"][n].get("error") for n in bad},
           "removed_stale": manifest["removed_stale"], "manifest": str(out / MANIFEST)})
    return 1 if bad else 0


def register(sub: Any) -> None:
    p = sub.add_parser("bundle", help="export bundle of a run (all reporting exporters + index.md + manifest.json)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, default=None, help="run directory (read-only)")
    p.add_argument("--out-dir", type=Path, default=None, help="bundle directory (outside the run directory)")
    p.add_argument("--only", action="append", metavar="NAME[,NAME]",
                   help="exporters to run (repeatable or comma list; default: all but report-lang)")
    p.add_argument("--lang", default=None, help="also render the report in this language (tr, en, de, es)")
    p.add_argument("--force", action="store_true", help="write into a non-empty directory that holds no bundle")
    p.add_argument("--list", action="store_true", help="list the exporters and exit")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_bundle)
