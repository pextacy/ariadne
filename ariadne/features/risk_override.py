"""Policy-based risk overrides for a run's ``sites.json``.

Owners know things a classifier cannot: "everything under ``billing/`` touches money",
"the vendored ``_compat`` module must never be edited", "login code is at least medium
risk". This feature applies such a policy, written as a JSON rules file, to the sites of a
run and writes the result next to an audit trail of every change.

Usage::

    ariadne risk-override --rules policy.json --check                 # validate the rules only
    ariadne risk-override --rules policy.json --check --run RUN       # ... and report dead rules
    ariadne risk-override --run RUN --rules policy.json               # write the overrides
    ariadne risk-override --run RUN --rules policy.json --out-dir /tmp/out

Rules file: a JSON list of rules, or an object ``{"rules": [...]}``. Each rule::

    {
      "id": "money-paths",                 # optional, defaults to "rule-<n>" (1-based)
      "glob": "simple_salesforce/bulk*.py",  # required, matched against the site path
      "symbol_regex": "^Bulk.*\\.(create|update)$",  # optional, re.search on the symbol
      "min_risk": "medium",                # optional: raise the risk to at least this level
      "set_risk": "low",                   # optional: set the risk exactly (may lower it)
      "add_tags": ["touches-money"],       # optional: tags to add (kept unique, in order)
      "skip": true,                        # optional: mark pending sites as skipped
      "stop": true,                        # optional: no later rule applies to a matched site
      "reason": "bulk jobs move invoices"  # required: why this rule exists (goes in the audit)
    }

Semantics:
  * Rules are evaluated in file order and every matching rule applies (unless an earlier
    matching rule has ``"stop": true``).
  * Risk can only be raised (``min_risk``) unless a rule sets it explicitly (``set_risk``);
    a later ``min_risk`` may raise it again. ``min_risk`` and ``set_risk`` are exclusive in
    one rule. With ``features.risk-override.allow_lowering = false`` a ``set_risk`` that would
    lower a site's risk is refused and recorded in the audit instead.
  * ``risk_score`` is clamped into the band of the new level (low < 0.5 <= medium < 0.85 <=
    high), ``risk_source`` gains a ``+policy`` suffix and ``facts.risk_override`` records the
    original risk and the ids of the rules that changed the site.
  * ``skip`` only changes sites whose status is ``pending`` (or already ``skipped``); a site
    that was applied, rolled back or failed keeps its status and the audit says so.
  * Glob: ``*`` and ``?`` never cross ``/``, ``**`` matches any number of directories and
    ``[...]`` is a character class. A glob without ``/`` matches the file name in any
    directory (like ``.gitignore``); one with ``/`` is anchored to the repo root.
  * The symbol is the middle part of the site's ``chunk_id`` (``path::symbol::line``), e.g.
    ``Salesforce.query`` or ``<module>``.

Outputs (in ``--out-dir``, default the run directory): ``sites.overridden.json`` (same
schema as ``sites.json``) and ``risk_overrides.audit.json`` (one entry per changed site and
rule). A JSON summary goes to stdout. Exit codes: 0 ok, 1 ``--check`` found errors, 2 bad
input. The run's own ``sites.json`` is never modified.

Config (``features.risk-override``): ``output_name``, ``audit_name``, ``allow_lowering``.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "risk-override",
    "summary": "apply an ordered JSON policy of risk overrides (raise/set risk, tags, skip) to a run's sites",
    "commands": ["risk-override"],
}

DEFAULTS: dict[str, Any] = {
    "output_name": "sites.overridden.json",
    "audit_name": "risk_overrides.audit.json",
    "allow_lowering": True,
}

LEVELS: tuple[str, ...] = ("low", "medium", "high")
_RANK: dict[str, int] = {lvl: i for i, lvl in enumerate(LEVELS)}
# Score band of each level, consistent with ariadne.plan.risk's level floors.
_BAND: dict[str, tuple[float, float]] = {"low": (0.0, 0.49), "medium": (0.5, 0.84), "high": (0.85, 1.0)}
_KNOWN_KEYS = frozenset({"id", "glob", "symbol_regex", "min_risk", "set_risk", "add_tags", "skip", "stop", "reason"})
_EFFECT_KEYS = ("min_risk", "set_risk", "add_tags", "skip")
_SKIPPABLE = frozenset({"pending", "skipped"})


@dataclass
class Rule:
    """One validated override rule."""
    id: str
    index: int                          # 0-based position in the file
    glob: str
    pattern: re.Pattern[str]
    reason: str
    symbol_regex: re.Pattern[str] | None = None
    min_risk: str | None = None
    set_risk: str | None = None
    add_tags: list[str] = field(default_factory=list)
    skip: bool = False
    stop: bool = False

    def matches(self, path: str, symbol: str) -> bool:
        if not self.pattern.match(path):
            return False
        return self.symbol_regex is None or bool(self.symbol_regex.search(symbol))


def glob_to_regex(glob: str) -> re.Pattern[str]:
    """Compile a path glob (``*``, ``?``, ``**``, ``[...]``) into an anchored regex."""
    anchored = "/" in glob.rstrip("/")
    pat = glob.lstrip("/") if anchored else glob
    out: list[str] = []
    i = 0
    while i < len(pat):
        c = pat[i]
        if pat.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            end = pat.find("]", i + 2)
            if end == -1:
                out.append(re.escape(c))
                i += 1
                continue
            body = pat[i + 1:end]
            if body.startswith("!"):
                body = "^" + body[1:]
            out.append("[" + body.replace("\\", "\\\\") + "]")
            i = end + 1
        else:
            out.append(re.escape(c))
            i += 1
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile(prefix + "".join(out) + r"\Z")


def _check_level(raw: dict[str, Any], key: str, errors: list[str], where: str) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if value not in LEVELS:
        errors.append(f"{where}: {key} must be one of {list(LEVELS)}, got {value!r}")
        return None
    return value


def _check_regex(raw: dict[str, Any], errors: list[str], where: str) -> re.Pattern[str] | None:
    value = raw.get("symbol_regex")
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        errors.append(f"{where}: symbol_regex must be a non-empty string")
        return None
    try:
        return re.compile(value)
    except re.error as e:
        errors.append(f"{where}: symbol_regex {value!r} is invalid: {e}")
        return None


def _check_tags(raw: dict[str, Any], errors: list[str], where: str) -> list[str]:
    tags = raw.get("add_tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) and t.strip() for t in tags):
        errors.append(f"{where}: add_tags must be a list of non-empty strings")
        return []
    return list(dict.fromkeys(t.strip() for t in tags))


def _check_bool(raw: dict[str, Any], key: str, errors: list[str], where: str) -> bool:
    value = raw.get(key, False)
    if not isinstance(value, bool):
        errors.append(f"{where}: {key} must be true or false")
        return False
    return value


def parse_rule(raw: Any, index: int) -> tuple[Rule | None, list[str], list[str]]:
    """Validate one raw rule; return (rule or None, errors, warnings)."""
    where = f"rule {index + 1}"
    if not isinstance(raw, dict):
        return None, [f"{where}: must be an object, got {type(raw).__name__}"], []
    rid = raw.get("id", f"rule-{index + 1}")
    if not isinstance(rid, str) or not rid.strip():
        return None, [f"{where}: id must be a non-empty string"], []
    where = f"rule {index + 1} ({rid})"
    errors: list[str] = []
    warnings = [f"{where}: unknown key {k!r} ignored" for k in sorted(set(raw) - _KNOWN_KEYS)]
    glob = raw.get("glob")
    if not isinstance(glob, str) or not glob.strip():
        errors.append(f"{where}: glob is required and must be a non-empty string")
    reason = raw.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        errors.append(f"{where}: reason is required and must be a non-empty string")
    symbol_regex = _check_regex(raw, errors, where)
    min_risk = _check_level(raw, "min_risk", errors, where)
    set_risk = _check_level(raw, "set_risk", errors, where)
    if raw.get("min_risk") is not None and raw.get("set_risk") is not None:
        errors.append(f"{where}: use either min_risk or set_risk, not both")
    tags = _check_tags(raw, errors, where)
    skip = _check_bool(raw, "skip", errors, where)
    stop = _check_bool(raw, "stop", errors, where)
    if not any(raw.get(k) for k in _EFFECT_KEYS) and not stop:
        warnings.append(f"{where}: has no effect (no min_risk, set_risk, add_tags, skip or stop)")
    if errors:
        return None, errors, warnings
    rule = Rule(id=rid.strip(), index=index, glob=glob.strip(), pattern=glob_to_regex(glob.strip()),
                reason=reason.strip(), symbol_regex=symbol_regex, min_risk=min_risk, set_risk=set_risk,
                add_tags=tags, skip=skip, stop=stop)
    return rule, errors, warnings


def parse_rules(data: Any) -> tuple[list[Rule], list[str], list[str]]:
    """Validate a decoded rules document; return (rules, errors, warnings)."""
    if isinstance(data, dict):
        extra = sorted(set(data) - {"rules", "version", "description"})
        data, top_warnings = data.get("rules"), [f"unknown top-level key {k!r} ignored" for k in extra]
    else:
        top_warnings = []
    if not isinstance(data, list):
        return [], ["rules file must be a JSON list of rules or an object with a \"rules\" list"], top_warnings
    rules: list[Rule] = []
    errors: list[str] = []
    warnings = list(top_warnings)
    if not data:
        warnings.append("rules file has no rules")
    seen: dict[str, int] = {}
    for i, raw in enumerate(data):
        rule, errs, warns = parse_rule(raw, i)
        errors += errs
        warnings += warns
        if rule is None:
            continue
        if rule.id in seen:
            errors.append(f"rule {i + 1}: duplicate id {rule.id!r} (first used by rule {seen[rule.id] + 1})")
            continue
        seen[rule.id] = i
        rules.append(rule)
    return rules, errors, warnings


def load_rules(path: Path) -> tuple[list[Rule], list[str], list[str]]:
    """Read and validate a rules file; raise ValueError when it cannot be read as JSON."""
    if not path.is_file():
        raise ValueError(f"rules file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"rules file {path} is not valid JSON: {e}") from e
    return parse_rules(data)


def load_sites(run_dir: Path) -> list[dict[str, Any]]:
    """Return the sites of a run directory, checking the fields the overrides rely on."""
    if not run_dir.is_dir():
        raise ValueError(f"run directory not found: {run_dir}")
    path = run_dir / "sites.json"
    if not path.is_file():
        raise ValueError(f"{path} not found (is this an Ariadne run directory?)")
    try:
        sites = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(sites, list):
        raise ValueError(f"{path} must contain a JSON list of sites")
    for i, s in enumerate(sites):
        if not isinstance(s, dict) or not isinstance(s.get("path"), str) or "id" not in s:
            raise ValueError(f"{path}: site {i} must be an object with 'id' and 'path'")
        if s.get("risk", "medium") not in LEVELS:
            raise ValueError(f"{path}: site {s['id']!r} has unknown risk {s.get('risk')!r}")
    return sites


def site_symbol(site: dict[str, Any]) -> str:
    """The symbol part of ``chunk_id`` (``path::symbol::line``), or '' when it has none."""
    chunk_id = str(site.get("chunk_id") or "")
    path = str(site.get("path") or "")
    rest = chunk_id[len(path) + 2:] if chunk_id.startswith(path + "::") else chunk_id
    symbol, sep, _line = rest.rpartition("::")
    return symbol if sep else rest


def _clamp_score(score: Any, level: str) -> float:
    lo, hi = _BAND[level]
    try:
        value = float(score)
    except (TypeError, ValueError):
        value = lo
    return round(min(max(value, lo), hi), 4)


def _risk_change(rule: Rule, current: str, allow_lowering: bool) -> tuple[str, str | None]:
    """Return (new risk, note) for one rule on a site whose risk is ``current``."""
    if rule.set_risk is not None:
        if _RANK[rule.set_risk] < _RANK[current] and not allow_lowering:
            return current, f"set_risk {rule.set_risk} refused: lowering is disabled (allow_lowering=false)"
        return rule.set_risk, None
    if rule.min_risk is not None and _RANK[rule.min_risk] > _RANK[current]:
        return rule.min_risk, None
    return current, None


def _apply_rule(rule: Rule, site: dict[str, Any], allow_lowering: bool) -> dict[str, Any]:
    """Apply one matching rule to ``site`` in place; return the changes (empty when a no-op)."""
    changes: dict[str, Any] = {}
    old_risk = site.get("risk", "medium")
    new_risk, note = _risk_change(rule, old_risk, allow_lowering)
    if note:
        changes["refused"] = note
    if new_risk != old_risk:
        site["risk"] = new_risk
        old_score = site.get("risk_score", 0.0)
        site["risk_score"] = _clamp_score(old_score, new_risk)
        changes["risk"] = [old_risk, new_risk]
        changes["risk_score"] = [old_score, site["risk_score"]]
    tags = list(site.get("tags") or [])
    added = [t for t in rule.add_tags if t not in tags]
    if added:
        site["tags"] = tags + added
        changes["tags_added"] = added
    if rule.skip:
        status = site.get("status", "pending")
        if status not in _SKIPPABLE:
            changes["skip_ignored"] = f"site status is {status!r}; only pending sites can be skipped"
        else:
            new_reason = f"policy {rule.id}: {rule.reason}"
            if status != "skipped" or site.get("skip_reason") != new_reason:
                site["status"] = "skipped"
                site["skip_reason"] = new_reason
                changes["status"] = [status, "skipped"]
    return changes


def _mark_overridden(site: dict[str, Any], original_risk: str, rule_ids: list[str]) -> None:
    facts = dict(site.get("facts") or {})
    facts["risk_override"] = {"original_risk": original_risk, "rules": rule_ids}
    site["facts"] = facts
    source = str(site.get("risk_source") or "")
    if not source.endswith("+policy"):
        site["risk_source"] = f"{source}+policy" if source else "policy"


def apply_rules(sites: list[dict[str, Any]], rules: list[Rule], *,
                allow_lowering: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Counter]]:
    """Apply ``rules`` in order to copies of ``sites``.

    Returns (overridden sites, audit entries, per-rule counters with ``matched``/``changed``).
    """
    from ariadne.guard.policy import redact

    out: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    stats: dict[str, Counter] = {r.id: Counter(matched=0, changed=0) for r in rules}
    for original in sites:
        site = json.loads(json.dumps(original))
        symbol = site_symbol(site)
        changed_by: list[str] = []
        for rule in rules:
            if not rule.matches(site["path"], symbol):
                continue
            stats[rule.id]["matched"] += 1
            changes = _apply_rule(rule, site, allow_lowering)
            if changes:
                audit.append({"site_id": site["id"], "path": site["path"], "line": site.get("line"),
                              "symbol": symbol, "rule": rule.id, "rule_index": rule.index + 1,
                              "reason": redact(rule.reason), "changes": changes})
            if any(k in changes for k in ("risk", "tags_added", "status")):
                stats[rule.id]["changed"] += 1
                changed_by.append(rule.id)
            if rule.stop:
                break
        if changed_by:
            _mark_overridden(site, original.get("risk", "medium"), changed_by)
        out.append(site)
    return out, audit, stats


def _risk_counts(sites: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(s.get("risk", "medium") for s in sites)
    return {lvl: counts.get(lvl, 0) for lvl in LEVELS}


def unmatched_rules(sites: list[dict[str, Any]], rules: list[Rule]) -> list[str]:
    """Ids of rules that match no site at all (likely a typo in the glob or regex)."""
    pairs = [(s["path"], site_symbol(s)) for s in sites]
    return [r.id for r in rules if not any(r.matches(p, sym) for p, sym in pairs)]


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)
    return str(path)


_RUN_ARTIFACTS = frozenset({"plan.json", "sites.json", "report.json", "report.md", "summary.json", "eval.json",
                            "events.jsonl", "diff.patch", "candidates.json"})


def _output_name(conf: dict[str, Any], key: str) -> str:
    """A configured output file name: plain (no directories) and never a run artifact."""
    name = str(conf[key])
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"{key} must be a plain file name, got {name!r}")
    if name in _RUN_ARTIFACTS:
        raise ValueError(f"{key} must not be {name}: run artifacts are never overwritten")
    return name


def _check(args: argparse.Namespace) -> int:
    from ariadne.cli import _emit
    from ariadne.guard.policy import redact

    rules, errors, warnings = load_rules(args.rules)
    report: dict[str, Any] = {"rules_file": str(args.rules), "ok": not errors, "n_rules": len(rules),
                              "errors": [redact(e) for e in errors], "warnings": [redact(w) for w in warnings]}
    if args.run is not None and not errors:
        sites = load_sites(args.run)
        dead = unmatched_rules(sites, rules)
        report.update(run=str(args.run), n_sites=len(sites), unmatched_rules=dead)
        report["warnings"] += [f"rule {rid!r} matches no site in the run" for rid in dead]
    _emit(report)
    return 0 if not errors else 1


def _apply(args: argparse.Namespace, conf: dict[str, Any]) -> int:
    from ariadne.cli import _emit

    if args.run is None:
        raise ValueError("--run DIR is required unless --check is given")
    rules, errors, warnings = load_rules(args.rules)
    if errors:
        raise ValueError(f"invalid rules file {args.rules}: " + "; ".join(errors))
    sites = load_sites(args.run)
    new_sites, audit, stats = apply_rules(sites, rules, allow_lowering=bool(conf["allow_lowering"]))
    out_dir = args.out_dir or args.run
    names = [_output_name(conf, key) for key in ("output_name", "audit_name")]
    if names[0] == names[1]:
        raise ValueError("output_name and audit_name must differ")
    sites_path = _write_json(out_dir / names[0], new_sites)
    audit_path = _write_json(out_dir / names[1], {
        "run": str(args.run), "rules_file": str(args.rules), "n_entries": len(audit), "entries": audit})
    changed_ids = {e["site_id"] for e in audit if any(k in e["changes"] for k in ("risk", "tags_added", "status"))}
    _emit({
        "run": str(args.run), "rules_file": str(args.rules), "n_sites": len(sites), "n_rules": len(rules),
        "n_changed_sites": len(changed_ids), "n_audit_entries": len(audit),
        "risk_before": _risk_counts(sites), "risk_after": _risk_counts(new_sites),
        "n_skipped_by_policy": sum(1 for e in audit if "status" in e["changes"]),
        "rules": [{"id": r.id, **stats[r.id]} for r in rules],
        "unmatched_rules": [r.id for r in rules if stats[r.id]["matched"] == 0],
        "warnings": warnings, "outputs": {"sites": sites_path, "audit": audit_path},
    })
    return 0


def cmd_risk_override(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    if args.check:
        return _check(args)
    return _apply(args, feature_config(_config(args), FEATURE["name"], DEFAULTS))


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("risk-override", help="apply a JSON policy of risk overrides to a run's sites.json",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common(p, repo=False, spec=False)
    p.add_argument("--rules", type=Path, required=True, help="rules JSON file (list of override rules)")
    p.add_argument("--run", type=Path, default=None, help="run directory containing sites.json")
    p.add_argument("--check", action="store_true",
                   help="only validate the rules file (with --run: also report rules matching no site)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="where to write sites.overridden.json and the audit (default: the run directory)")
    p.set_defaults(func=cmd_risk_override)
