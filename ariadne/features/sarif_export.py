"""Export a run's migration sites as SARIF 2.1.0 for GitHub code scanning.

Usage::

    python -m ariadne sarif --run runs/<run-dir>                    # SARIF on stdout
    python -m ariadne sarif --run runs/<run-dir> --out ariadne.sarif # write a file, JSON summary on stdout
    python -m ariadne sarif --run DIR --status skipped --status rolled_back --min-risk medium

Every confirmed site in ``<run>/sites.json`` (falling back to ``report.json``'s ``sites``)
becomes one SARIF result:

* one rule per ``source_api`` symbol of the run's MigrationSpec (read from ``plan.json``,
  ``report.json`` or ``--spec``), plus a module-level rule (e.g. ``requests``) for imports and
  dependency pins that do not name a single symbol;
* ``level`` follows the site's risk (high=error, medium=warning, low=note; configurable via
  ``features.sarif-export.level_map``);
* locations are repo-relative (``uriBaseId`` ``SRCROOT``, pointing at the run's repo);
* ``properties`` carry risk, risk score, tags, status, skip_reason, confirmed_by and usage kind;
* ``partialFingerprints`` are line-independent, so GitHub tracks alerts across edits;
* the run's ``invocations`` come from ``events.jsonl`` / ``summary.json`` (start/end time,
  success, dry run, SIE mode).

All user/repo text (snippets, messages, skip reasons) passes through ``guard.policy.redact``.
The command only reads the run directory and writes ``--out``; it never touches the repo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ariadne.features._shared import read_json as _read_json

FEATURE = {
    "name": "sarif-export",
    "summary": "export a run's sites as SARIF 2.1.0 (GitHub code scanning): rules per source API, level from risk",
    "commands": ["sarif"],
}

DEFAULTS: dict[str, Any] = {
    "level_map": {"high": "error", "medium": "warning", "low": "note"},
    "default_level": "warning",
    "include_snippets": True,
    "information_uri": "",
}

SARIF_VERSION = "2.1.0"
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_LEVELS = ("none", "note", "warning", "error")
RISK_ORDER = {"low": 0, "medium": 1, "high": 2}
SITE_STATUSES = ("pending", "applied", "rolled_back", "skipped", "failed")
_LEVEL_RANK = {lvl: i for i, lvl in enumerate(SARIF_LEVELS)}
_FROM_IMPORT = re.compile(r"^\s*from\s+([\w.]+)\s+import\s+\(?([\w\s,]+)\)?")


def _read_optional(path: Path) -> Any:
    return _read_json(path) if path.is_file() else None


def load_sites(run_dir: Path) -> list[dict[str, Any]]:
    """Sites from ``sites.json``, else ``report.json['sites']``; each needs ``path`` and ``line``."""
    data = _read_optional(run_dir / "sites.json")
    if data is None:
        report = _read_optional(run_dir / "report.json") or {}
        data = report.get("sites") if isinstance(report, dict) else None
    if data is None:
        raise ValueError(f"run dir {run_dir} has no sites.json (or report.json with sites)")
    if not isinstance(data, list) or not all(isinstance(s, dict) for s in data):
        raise ValueError(f"{run_dir}: sites must be a JSON list of objects")
    bad = [i for i, s in enumerate(data) if not isinstance(s.get("path"), str) or not s.get("path")]
    if bad:
        raise ValueError(f"{run_dir}: site(s) at index {bad[:5]} have no 'path'")
    return data


def load_spec_dict(run_dir: Path, spec_path: Path | None) -> dict[str, Any]:
    """The MigrationSpec as a dict: ``--spec`` file, else plan.json, else report.json (may be empty)."""
    if spec_path is not None:
        from ariadne.pipeline import load_spec

        return load_spec(spec_path).to_dict()
    for name in ("plan.json", "report.json"):
        doc = _read_optional(run_dir / name)
        if isinstance(doc, dict) and isinstance(doc.get("spec"), dict):
            return doc["spec"]
    return {}


def load_events(run_dir: Path) -> list[dict[str, Any]]:
    """Parsed ``events.jsonl`` lines; unreadable lines are skipped."""
    path = run_dir / "events.jsonl"
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict):
            events.append(ev)
    return events


def source_symbols(spec: dict[str, Any]) -> list[str]:
    """Unique ``source_api`` symbols in spec order."""
    return list(dict.fromkeys(str(s) for s in spec.get("source_api") or [] if s))


def root_module(symbols: list[str], sites: list[dict[str, Any]]) -> str:
    """The most common top-level module of the source API (``requests`` for requests.*)."""
    roots = Counter(s.split(".")[0] for s in symbols)
    if not roots:
        roots = Counter(str(_facts(s).get("ast_api") or "").split(".")[0] for s in sites)
        roots.pop("", None)
    return roots.most_common(1)[0][0] if roots else "source-api"


def _from_import_symbol(snippet: str, known: set[str]) -> str:
    m = _FROM_IMPORT.match(snippet)
    if not m:
        return ""
    for name in re.split(r"[\s,]+", m.group(2)):
        if f"{m.group(1)}.{name}" in known:
            return f"{m.group(1)}.{name}"
    return ""


def _named_symbol(snippet: str, symbols: list[str]) -> str:
    for sym in sorted(symbols, key=len, reverse=True):
        if re.search(rf"(?<![\w.]){re.escape(sym)}(?!\w)", snippet):
            return sym
    return ""


def _facts(site: dict[str, Any]) -> dict[str, Any]:
    facts = site.get("facts")
    return facts if isinstance(facts, dict) else {}


def resolve_symbol(site: dict[str, Any], symbols: list[str], root: str) -> str:
    """The source-API symbol a site uses; the root module for bare imports and dependency pins."""
    facts = _facts(site)
    if facts.get("api"):
        return str(facts["api"])
    kind = facts.get("usage_kind") or ""
    if kind not in ("import", "config") and facts.get("ast_api"):
        return str(facts["ast_api"])
    snippet = str(site.get("snippet") or "")
    return _named_symbol(snippet, symbols) or _from_import_symbol(snippet, set(symbols)) or root


def _rule_name(symbol: str) -> str:
    parts = re.split(r"[^0-9A-Za-z]+", symbol)
    return "Migrate" + "".join(p[:1].upper() + p[1:] for p in parts if p)


def _targets(spec: dict[str, Any]) -> dict[str, str]:
    src, dst = spec.get("source_api") or [], spec.get("target_api") or []
    return {str(s): str(t) for s, t in zip(src, dst)} if len(src) == len(dst) else {}


def build_rule(symbol: str, spec: dict[str, Any], root: str, level: str) -> dict[str, Any]:
    """One reportingDescriptor for ``symbol``."""
    target = _targets(spec).get(symbol, "")
    title = spec.get("title") or spec.get("id") or "migration"
    if symbol == root and symbol not in (spec.get("source_api") or []):
        short = f"Module or dependency reference to {root}"
        help_text = f"Imports and dependency pins of `{root}` that change with the migration ({title})."
    else:
        short = f"Use of {symbol}" + (f" (migrate to {target})" if target else "")
        help_text = f"`{symbol}` is replaced by this migration ({title})." + (
            f" Replace it with `{target}`." if target else "")
    from ariadne.guard.policy import redact

    return {
        "id": symbol,
        "name": _rule_name(symbol),
        "shortDescription": {"text": redact(short)},
        "fullDescription": {"text": redact(str(spec.get("description") or short))[:4000]},
        "help": {"text": redact(help_text), "markdown": redact(help_text)},
        "defaultConfiguration": {"level": level},
        "properties": {"tags": ["migration", "ariadne"] + ([f"spec:{spec['id']}"] if spec.get("id") else []),
                       "source_api": symbol, "target_api": target},
    }


def site_level(risk: str, opts: dict[str, Any]) -> str:
    level = (opts.get("level_map") or {}).get(risk) or opts.get("default_level") or "warning"
    if level not in SARIF_LEVELS:
        raise ValueError(f"sarif-export: level {level!r} for risk {risk!r} is not one of {SARIF_LEVELS}")
    return level


def _artifact_uri(path: str) -> str:
    return quote(path.replace("\\", "/").lstrip("/"), safe="/")


def _fingerprint(site: dict[str, Any], symbol: str, seen: Counter[str]) -> str:
    base = "|".join((str(site.get("path")), symbol, " ".join(str(site.get("snippet") or "").split())))
    seen[base] += 1
    return hashlib.sha256(f"{base}|{seen[base]}".encode()).hexdigest()[:32]


def _message(site: dict[str, Any], symbol: str, target: str) -> str:
    facts = _facts(site)
    kind = facts.get("usage_kind") or "usage"
    status = site.get("status") or "pending"
    text = f"{symbol} {kind} ({site.get('risk') or 'medium'} risk, {status})"
    if target:
        text += f": migrate to {target}"
    if site.get("skip_reason"):
        text += f". Skipped/rolled back because: {site['skip_reason']}"
    tags = site.get("tags") or []
    if tags:
        text += f". Tags: {', '.join(map(str, tags))}"
    return text + "."


def _location(site: dict[str, Any], art_index: int, snippets: bool) -> dict[str, Any]:
    from ariadne.guard.policy import redact

    phys: dict[str, Any] = {"artifactLocation": {"uri": _artifact_uri(str(site["path"])),
                                                 "uriBaseId": "SRCROOT", "index": art_index}}
    line = site.get("line")
    if isinstance(line, int) and line >= 1:
        region: dict[str, Any] = {"startLine": line}
        if snippets and site.get("snippet"):
            region["snippet"] = {"text": redact(str(site["snippet"]))}
        phys["region"] = region
    return {"physicalLocation": phys}


def build_result(site: dict[str, Any], symbol: str, rule_index: int, art_index: int, target: str,
                 opts: dict[str, Any], seen: Counter[str]) -> dict[str, Any]:
    """One SARIF result for a site."""
    from ariadne.guard.policy import redact

    facts = _facts(site)
    risk = str(site.get("risk") or "medium")
    return {
        "ruleId": symbol,
        "ruleIndex": rule_index,
        "level": site_level(risk, opts),
        "kind": "fail",
        "message": {"text": redact(_message(site, symbol, target))},
        "locations": [_location(site, art_index, bool(opts.get("include_snippets", True)))],
        "partialFingerprints": {"ariadneSite/v1": _fingerprint(site, symbol, seen)},
        "properties": {
            "siteId": redact(str(site.get("id") or "")),
            "risk": risk,
            "riskScore": site.get("risk_score", 0.0),
            "riskSource": site.get("risk_source") or "",
            "tags": [str(t) for t in site.get("tags") or []],
            "status": site.get("status") or "pending",
            "skipReason": redact(str(site.get("skip_reason") or "")),
            "confirmedBy": [str(c) for c in site.get("confirmed_by") or []],
            "usageKind": facts.get("usage_kind") or "",
            "owners": facts.get("owners") or [],
        },
    }


def filter_sites(sites: list[dict[str, Any]], statuses: list[str] | None, min_risk: str | None) -> list[dict[str, Any]]:
    """Keep sites whose status is in ``statuses`` (if given) and whose risk is at least ``min_risk``."""
    floor = RISK_ORDER[min_risk] if min_risk else 0
    return [s for s in sites
            if (not statuses or (s.get("status") or "pending") in statuses)
            and RISK_ORDER.get(str(s.get("risk") or "medium"), 1) >= floor]


def _utc(ts: Any) -> str | None:
    if not isinstance(ts, (int, float)):
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _first(events: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next((e for e in events if e.get("event") == name), {})


def build_invocation(events: list[dict[str, Any]], summary: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """The SARIF invocation for the pipeline run (success, start/end times, run settings)."""
    start, done = _first(events, "pipeline.start"), _first(events, "pipeline.done")
    if done:
        ok = bool(done.get("ok", True))
    else:
        ok = bool(summary) and not summary.get("error")
    inv: dict[str, Any] = {"executionSuccessful": ok}
    for key, ev in (("startTimeUtc", start), ("endTimeUtc", done)):
        stamp = _utc(ev.get("ts"))
        if stamp:
            inv[key] = stamp
    inv["properties"] = {
        "runDir": run_dir.name,
        "dryRun": summary.get("dry_run", start.get("dry_run")),
        "sieMode": summary.get("sie_mode") or start.get("requested_mode"),
        "planner": summary.get("planner"),
        "branch": summary.get("branch"),
        "totalSeconds": done.get("total_s"),
        "siteStatus": summary.get("site_status"),
        "batches": summary.get("batches"),
    }
    inv["properties"] = {k: v for k, v in inv["properties"].items() if v is not None}
    return inv


def _tool_version() -> str:
    try:
        from importlib.metadata import version

        return version("ariadne")
    except Exception:  # not installed as a distribution
        return "0.0.0"


def _src_root(repo: str | None) -> dict[str, Any]:
    if not repo:
        return {}
    uri = Path(repo).expanduser().resolve().as_uri()
    return {"SRCROOT": {"uri": uri if uri.endswith("/") else uri + "/"}}


def _strongest(levels: list[str]) -> str:
    return max(levels, key=_LEVEL_RANK.__getitem__) if levels else "warning"


def build_sarif(run_dir: Path, *, spec_path: Path | None = None, statuses: list[str] | None = None,
                min_risk: str | None = None, repo: str | None = None,
                opts: dict[str, Any] | None = None) -> dict[str, Any]:
    """The full SARIF 2.1.0 log for one Ariadne run directory."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    opts = {**DEFAULTS, **(opts or {})}
    all_sites = load_sites(run_dir)
    spec = load_spec_dict(run_dir, spec_path)
    summary = _read_optional(run_dir / "summary.json")
    summary = summary if isinstance(summary, dict) else {}
    sites = filter_sites(all_sites, statuses, min_risk)

    symbols = source_symbols(spec)
    root = root_module(symbols, all_sites)
    resolved = [resolve_symbol(s, symbols, root) for s in sites]
    rule_ids = list(dict.fromkeys(symbols + resolved))
    levels: dict[str, list[str]] = {}
    for site, sym in zip(sites, resolved):
        levels.setdefault(sym, []).append(site_level(str(site.get("risk") or "medium"), opts))
    rules = [build_rule(sym, spec, root, _strongest(levels.get(sym, []))) for sym in rule_ids]
    rule_index = {sym: i for i, sym in enumerate(rule_ids)}

    paths = list(dict.fromkeys(str(s["path"]) for s in sites))
    art_index = {p: i for i, p in enumerate(paths)}
    targets, seen = _targets(spec), Counter()
    results = [build_result(s, sym, rule_index[sym], art_index[str(s["path"])], targets.get(sym, ""), opts, seen)
               for s, sym in zip(sites, resolved)]

    driver: dict[str, Any] = {"name": "Ariadne", "version": _tool_version(), "semanticVersion": _tool_version()}
    if opts.get("information_uri"):
        driver["informationUri"] = opts["information_uri"]
    run: dict[str, Any] = {
        "tool": {"driver": {**driver, "rules": rules}},
        "invocations": [build_invocation(load_events(run_dir), summary, run_dir)],
        "artifacts": [{"location": {"uri": _artifact_uri(p), "uriBaseId": "SRCROOT"}} for p in paths],
        "results": results,
        "automationDetails": {"id": f"ariadne/{spec.get('id') or 'migration'}/{run_dir.name}"},
        "columnKind": "unicodeCodePoints",
        "properties": {"spec": spec.get("id"), "specTitle": spec.get("title"), "nSites": len(all_sites),
                       "nExported": len(results),
                       "filters": {"status": statuses or [], "minRisk": min_risk}},
    }
    base = _src_root(repo or summary.get("repo"))
    if base:
        run["originalUriBaseIds"] = base
    return {"$schema": SARIF_SCHEMA, "version": SARIF_VERSION, "runs": [run]}


def _check_result(res: Any, where: str, rules: list[Any], n_artifacts: int) -> list[str]:
    if not isinstance(res, dict):
        return [f"{where}: not an object"]
    errs = []
    if not isinstance((res.get("message") or {}).get("text"), str):
        errs.append(f"{where}: message.text is required")
    idx = res.get("ruleIndex")
    if idx is not None and (not isinstance(idx, int) or not 0 <= idx < len(rules)
                            or rules[idx].get("id") != res.get("ruleId")):
        errs.append(f"{where}: ruleIndex {idx} does not point at rule {res.get('ruleId')!r}")
    if res.get("ruleId") is not None and res["ruleId"] not in {r.get("id") for r in rules}:
        errs.append(f"{where}: ruleId {res['ruleId']!r} has no rule")
    if res.get("level", "warning") not in SARIF_LEVELS:
        errs.append(f"{where}: level {res.get('level')!r} is not a SARIF level")
    for j, loc in enumerate(res.get("locations") or []):
        phys = (loc or {}).get("physicalLocation") or {}
        art = phys.get("artifactLocation") or {}
        if not isinstance(art.get("uri"), str) or not art["uri"]:
            errs.append(f"{where}.locations[{j}]: artifactLocation.uri is required")
        if "index" in art and not 0 <= art["index"] < n_artifacts:
            errs.append(f"{where}.locations[{j}]: artifact index {art['index']} out of range")
        line = (phys.get("region") or {}).get("startLine", 1)
        if not isinstance(line, int) or line < 1:
            errs.append(f"{where}.locations[{j}]: region.startLine must be an integer >= 1")
    return errs


def _check_run(run: Any, where: str) -> list[str]:
    if not isinstance(run, dict):
        return [f"{where}: not an object"]
    driver = (run.get("tool") or {}).get("driver") or {}
    errs = [] if isinstance(driver.get("name"), str) and driver["name"] else [f"{where}: tool.driver.name is required"]
    rules = driver.get("rules") or []
    ids = [r.get("id") for r in rules if isinstance(r, dict)]
    if len(ids) != len(rules) or not all(isinstance(i, str) and i for i in ids):
        errs.append(f"{where}: every rule needs a string id")
    if len(set(ids)) != len(ids):
        errs.append(f"{where}: rule ids are not unique")
    for k, inv in enumerate(run.get("invocations") or []):
        if not isinstance((inv or {}).get("executionSuccessful"), bool):
            errs.append(f"{where}.invocations[{k}]: executionSuccessful (bool) is required")
    results = run.get("results")
    if results is not None and not isinstance(results, list):
        return errs + [f"{where}: results must be a list"]
    n_art = len(run.get("artifacts") or [])
    for i, res in enumerate(results or []):
        errs += _check_result(res, f"{where}.results[{i}]", rules, n_art)
    return errs


def validate_sarif(doc: Any) -> list[str]:
    """Structural problems against the SARIF 2.1.0 required fields (empty list means valid)."""
    if not isinstance(doc, dict):
        return ["log: not a JSON object"]
    errs = [] if doc.get("version") == SARIF_VERSION else [f"log: version must be {SARIF_VERSION!r}"]
    runs = doc.get("runs")
    if not isinstance(runs, list):
        return errs + ["log: runs must be a list"]
    for i, run in enumerate(runs):
        errs += _check_run(run, f"runs[{i}]")
    return errs


def cmd_sarif(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    if args.no_snippets:
        opts["include_snippets"] = False
    doc = build_sarif(args.run, spec_path=args.spec, statuses=args.status, min_risk=args.min_risk,
                      repo=args.repo_root, opts=opts)
    problems = validate_sarif(doc)
    if problems:
        raise RuntimeError(f"generated SARIF is invalid: {problems[:5]}")
    text = json.dumps(doc, indent=2, default=str) + "\n"
    if args.out is None:
        print(text, end="")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    run = doc["runs"][0]
    levels = Counter(r["level"] for r in run["results"])
    _emit({"out": str(args.out.resolve()), "version": SARIF_VERSION, "n_rules": len(run["tool"]["driver"]["rules"]),
           "n_results": len(run["results"]), "n_artifacts": len(run["artifacts"]), "levels": dict(levels)})
    return 0


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("sarif", help="export a run's sites as SARIF 2.1.0 (GitHub code scanning)")
    _common(p, repo=False, spec=False)
    p.add_argument("--run", type=Path, required=True, help="run directory (with sites.json)")
    p.add_argument("--out", type=Path, default=None, help="write SARIF here (default: stdout)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the spec in plan.json/report.json)")
    p.add_argument("--status", action="append", choices=SITE_STATUSES,
                   help="only export sites with this status (repeatable; default: all)")
    p.add_argument("--min-risk", choices=tuple(RISK_ORDER), default=None, help="only export sites at or above this risk")
    p.add_argument("--repo-root", default=None, help="SRCROOT for locations (default: the run's repo from summary.json)")
    p.add_argument("--no-snippets", action="store_true", help="omit code snippets from result regions")
    p.set_defaults(func=cmd_sarif)
