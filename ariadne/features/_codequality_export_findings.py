"""Shared finding model for CI exporters (``codequality``, ``gh-annotations``).

A :class:`Finding` is one place in the target repo that a CI system should flag. Findings come
from either source:

* **sites**: a run directory's confirmed migration sites (``sites.json``, else ``report.json``),
  each resolved to the ``source_api`` symbol it uses (same logic as the SARIF exporter);
* **residue**: a fresh residue scan of ``--repo`` for the spec's ``source_api`` (the ``residue``
  feature), optionally compared with a run so that deliberately skipped sites are marked expected.

All repo text (snippets, reasons) is passed through ``guard.policy.redact`` before it is stored.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RISKS = ("low", "medium", "high")
RISK_ORDER = {r: i for i, r in enumerate(RISKS)}
SOURCES = ("auto", "sites", "residue")
SITE_STATUSES = ("pending", "applied", "rolled_back", "skipped", "failed")
_RESIDUE_RISK = {"code": "high", "test": "medium", "string": "medium", "comment": "low"}


@dataclass
class Finding:
    """One CI-reportable location."""
    path: str
    line: int
    symbol: str
    text: str          # first non-blank source line, redacted
    risk: str          # low | medium | high
    kind: str          # usage kind (sites) or residue kind
    status: str        # site status, or expected/unexpected for residue
    message: str       # redacted, one paragraph
    check_name: str
    source: str        # "sites" | "residue"

    def key(self) -> str:
        """The stable identity used for fingerprints: path, symbol and the normalised line text."""
        return "|".join((self.path, self.symbol, " ".join(self.text.split())))


def fingerprints(findings: list[Finding]) -> list[str]:
    """One sha256 hex digest per finding, line-number independent and unique within the list."""
    seen: Counter[str] = Counter()
    out = []
    for f in findings:
        base = f.key()
        seen[base] += 1
        out.append(hashlib.sha256(f"{base}|{seen[base]}".encode()).hexdigest())
    return out


def _first_line(text: Any) -> str:
    return next((ln.strip() for ln in str(text or "").splitlines() if ln.strip()), "")


def _line(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else 1


def from_sites(run_dir: Path, *, spec_path: Path | None = None, statuses: list[str] | None = None,
               min_risk: str | None = None) -> tuple[list[Finding], dict[str, Any]]:
    """Findings for a run's sites, plus a context dict (spec id, run, counts)."""
    from ariadne.features import sarif_export as sx
    from ariadne.guard.policy import redact

    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    all_sites = sx.load_sites(run_dir)
    spec = sx.load_spec_dict(run_dir, spec_path)
    symbols = sx.source_symbols(spec)
    root = sx.root_module(symbols, all_sites)
    targets = sx._targets(spec)
    findings = []
    for site in sx.filter_sites(all_sites, statuses, min_risk):
        sym = sx.resolve_symbol(site, symbols, root)
        risk = str(site.get("risk") or "medium")
        findings.append(Finding(
            path=str(site["path"]).replace("\\", "/").lstrip("/"),
            line=_line(site.get("line")),
            symbol=sym,
            text=redact(_first_line(site.get("snippet"))),
            risk=risk if risk in RISK_ORDER else "medium",
            kind=str((site.get("facts") or {}).get("usage_kind") or "usage"),
            status=str(site.get("status") or "pending"),
            message=redact(sx._message(site, sym, targets.get(sym, ""))),
            check_name=f"ariadne/{sym}",
            source="sites",
        ))
    ctx = {"source": "sites", "run": str(run_dir), "spec": spec.get("id"), "n_total": len(all_sites)}
    return findings, ctx


def residue_risk(row: dict[str, Any], expected: bool) -> str:
    """Risk of a residue reference: expected or non-failing residue is low, else by category."""
    if expected or not row.get("fails", True):
        return "low"
    return _RESIDUE_RISK.get(str(row.get("category")), "medium")


def from_residue(repo: Path | None, spec_path: Path | None, run_dir: Path | None, cfg: dict[str, Any] | None, *,
                 include_expected: bool = False) -> tuple[list[Finding], dict[str, Any]]:
    """Findings for a residue scan of ``repo`` (unexpected residue; expected too if asked)."""
    from ariadne.features import feature_config
    from ariadne.features import residue_scan as rs

    if run_dir is not None and not run_dir.is_dir():
        raise ValueError(f"run dir not found: {run_dir}")
    opts = feature_config(cfg, "residue", rs.DEFAULTS)
    opts["max_items"] = 10 ** 9  # every reference becomes a finding; the exporters cap output themselves
    spec = rs.resolve_spec(spec_path, run_dir)
    report = rs.build_report(rs.resolve_repo(repo, run_dir), spec, run_dir, opts)
    rows = [(r, False) for r in report["unexpected"]]
    if include_expected:
        rows += [(r, True) for r in report["expected"]]
    findings = []
    for row, expected in rows:
        reason = str(row.get("reason") or "")
        label = "expected" if expected else "unexpected"
        findings.append(Finding(
            path=str(row["path"]),
            line=_line(row.get("line")),
            symbol=str(row.get("symbol") or ""),
            text=str(row.get("text") or ""),  # already redacted by the residue report
            risk=residue_risk(row, expected),
            kind=str(row.get("kind") or "reference"),
            status=label,
            message=f"{row.get('symbol')} {row.get('kind')} still present ({label} residue, "
                    f"{row.get('category')}): {reason}.",
            check_name=f"ariadne/residue/{row.get('kind') or 'reference'}",
            source="residue",
        ))
    ctx = {"source": "residue", "repo": report["repo"], "run": report["run"], "spec": report["spec"],
           "n_total": report["counts"]["total"], "residue_ok": report["ok"]}
    return findings, ctx


def add_source_args(p: argparse.ArgumentParser) -> None:
    """The options shared by every exporter that reads sites or residue."""
    p.add_argument("--run", type=Path, default=None, help="run directory (sites.json; also matches residue to sites)")
    p.add_argument("--repo", type=Path, default=None, help="repo to scan for residue (default: the run's repo)")
    p.add_argument("--spec", type=Path, default=None, help="MigrationSpec JSON (default: the spec in the run)")
    p.add_argument("--source", choices=SOURCES, default="auto",
                   help="sites of --run, or a residue scan (auto: residue when --repo/--spec is given)")
    p.add_argument("--include-expected", action="store_true",
                   help="residue: also report references the run skipped on purpose (as low risk)")
    p.add_argument("--status", action="append", choices=SITE_STATUSES,
                   help="sites: only sites with this status (repeatable; default all)")
    p.add_argument("--min-risk", choices=RISKS, default=None, help="only findings at or above this risk")


def collect(args: argparse.Namespace, cfg: dict[str, Any]) -> tuple[list[Finding], dict[str, Any]]:
    """Findings for parsed CLI args (see :func:`add_source_args`)."""
    source = args.source
    if source == "auto":
        source = "residue" if (args.repo is not None or args.spec is not None) else "sites"
    if source == "sites":
        if args.run is None:
            raise ValueError("--run is required to export sites (or pass --repo/--spec for a residue scan)")
        findings, ctx = from_sites(args.run, spec_path=args.spec, statuses=args.status, min_risk=args.min_risk)
    else:
        if args.status:
            raise ValueError("--status filters run sites; it does not apply to a residue scan")
        findings, ctx = from_residue(args.repo, args.spec, args.run, cfg, include_expected=args.include_expected)
        if args.min_risk:
            findings = [f for f in findings if RISK_ORDER[f.risk] >= RISK_ORDER[args.min_risk]]
    return findings, ctx
