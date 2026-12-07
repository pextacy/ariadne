"""``ariadne metrics``: OpenMetrics / Prometheus text exposition of one run or of every run.

Usage::

    ariadne metrics --run runs/offline-migrate-final                 # OpenMetrics text, one run
    ariadne metrics                                                  # every run under report.out_dir (runs/)
    ariadne metrics --dir /path/to/runs --format prometheus          # Prometheus text format 0.0.4
    ariadne metrics --run RUN --format json                          # the same families as JSON
    ariadne metrics --out /var/lib/node_exporter/textfile/ariadne.prom --format prometheus

Every sample carries the labels ``run`` and ``spec``. Families (``ariadne_run_`` prefix):

* ``info`` (gauge, always 1) with ``planner``, ``sie_mode``, ``kind`` (migrate | plan), ``status``;
* ``sites`` (gauge) per ``status`` (applied, rolled_back, skipped, failed, pending) and
  ``sites_by_risk`` (gauge) per ``risk``;
* ``batches`` (counter, ``_total`` samples) per ``outcome`` (kept, rolled_back, skipped, pending);
* ``recall_ratio`` / ``precision_ratio`` (gauge, unit ``ratio``) per ``scope`` (sites, retrieval);
* ``stage_seconds`` (gauge, unit ``seconds``) per ``stage`` and ``duration_seconds`` (the pipeline total);
* ``test_runs`` (counter) per ``result`` (passed, failed): the gate's test runs, baseline included;
* ``guard_decisions`` (counter) per ``verdict`` (allowed, blocked) and ``guard_blocks`` (counter);
* ``start_timestamp_seconds`` (gauge): when the run started (from its event log).

Unknown values (e.g. no recall in a run without ground truth) are left out, never written as 0.
Label values are escaped (backslash, double quote, newline) and secret-redacted with local paths
anonymised; HELP text is escaped the same way. Families are contiguous, each with ``# HELP`` and
``# TYPE`` (and ``# UNIT`` in OpenMetrics, which also ends with ``# EOF``). In the Prometheus
format counter families are named with their ``_total`` suffix, as Prometheus expects.

The output carries no scrape timestamp, so it is deterministic. Runs that cannot be read are
skipped with a note on stderr. Exit codes: 0 ok, 2 bad input (no runs, unreadable --run).
Config (``features.metrics``, optional): ``format`` (default ``openmetrics``), ``prefix``
(default ``ariadne_run``).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "metrics",
    "summary": "OpenMetrics/Prometheus text exposition (or JSON) of one or all runs: sites, batches, recall, "
               "precision, stage seconds, tests, guard blocks",
    "commands": ["metrics"],
}

FORMATS: tuple[str, ...] = ("openmetrics", "prometheus", "json")
DEFAULTS: dict[str, Any] = {"format": "openmetrics", "prefix": "ariadne_run"}
CONTENT_TYPES = {"openmetrics": "application/openmetrics-text; version=1.0.0; charset=utf-8",
                 "prometheus": "text/plain; version=0.0.4; charset=utf-8", "json": "application/json"}
_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


@dataclass
class Family:
    name: str              # without the _total suffix for counters
    type: str              # gauge | counter
    help: str
    unit: str = ""
    samples: list[tuple[dict[str, str], float]] = field(default_factory=list)

    def add(self, labels: dict[str, Any], value: float | int | None) -> None:
        if value is None or isinstance(value, bool):
            return
        v = float(value)
        if not math.isfinite(v):  # run JSON may hold NaN/Infinity; JSON output could not carry them
            return
        self.samples.append(({k: str(x) for k, x in labels.items()}, v))


def escape_label(value: str) -> str:
    """Label value escaping shared by both text formats: ``\\``, ``"`` and newline."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def escape_help(text: str, fmt: str) -> str:
    """HELP escaping: ``\\`` and newline (Prometheus); OpenMetrics also escapes ``"``."""
    s = text.replace("\\", "\\\\").replace("\n", "\\n")
    return s.replace('"', '\\"') if fmt == "openmetrics" else s


def format_value(v: float) -> str:
    if math.isinf(v):
        return "+Inf" if v > 0 else "-Inf"
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return repr(v)


def _labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    for k in labels:
        if not _LABEL_RE.match(k) or k.startswith("__"):
            raise ValueError(f"invalid label name {k!r}")
    return "{" + ",".join(f'{k}="{escape_label(v)}"' for k, v in labels.items()) + "}"


def _families(prefix: str) -> dict[str, Family]:
    p = prefix
    fams = [
        Family(f"{p}_info", "gauge", "Ariadne run metadata (value is always 1)."),
        Family(f"{p}_sites", "gauge", "Confirmed call sites per status."),
        Family(f"{p}_sites_by_risk", "gauge", "Confirmed call sites per risk level."),
        Family(f"{p}_batches", "counter", "Planned batches per outcome."),
        Family(f"{p}_recall_ratio", "gauge", "Recall vs the AST ground truth (0..1).", "ratio"),
        Family(f"{p}_precision_ratio", "gauge", "Precision vs the AST ground truth (0..1).", "ratio"),
        Family(f"{p}_stage_seconds", "gauge", "Seconds spent per pipeline stage.", "seconds"),
        Family(f"{p}_duration_seconds", "gauge", "Total pipeline seconds.", "seconds"),
        Family(f"{p}_test_runs", "counter", "Test gate runs (baseline included) per result."),
        Family(f"{p}_guard_decisions", "counter", "Guard decisions per verdict."),
        Family(f"{p}_guard_blocks", "counter", "Commands or messages blocked by the guard."),
        Family(f"{p}_start_timestamp_seconds", "gauge", "Unix time the run started.", "seconds"),
    ]
    for fam in fams:
        if not _NAME_RE.match(fam.name):
            raise ValueError(f"invalid metric prefix {prefix!r}")
    return {f.name[len(p) + 1:]: f for f in fams}


def _status(f: dict[str, Any]) -> str:
    if f["ok"] is False:
        return "error"
    return "ok" if f["finished"] else "incomplete"


def add_run(fams: dict[str, Family], f: dict[str, Any], run_label: str | None = None) -> None:
    """Add every sample of one run (its presentation facts ``f``) to ``fams``."""
    from ariadne.features._run_present_data import scrub

    base = {"run": scrub(run_label or f["run"], 160), "spec": f["spec"]["id"]}
    kind = "plan" if f["dry_run"] else "migrate" if f["dry_run"] is False else "unknown"
    fams["info"].add({**base, "planner": f["planner"] or "", "sie_mode": f["sie_mode"] or "", "kind": kind,
                      "status": _status(f)}, 1)
    for status, n in f["sites"]["status"].items():
        fams["sites"].add({**base, "status": status}, n)
    for risk, row in f["risk"].items():
        fams["sites_by_risk"].add({**base, "risk": risk}, row["total"])
    for outcome, n in f["batches"].items():
        fams["batches"].add({**base, "outcome": outcome}, n)
    q = f["quality"]
    for scope, rec, prec in (("sites", q["recall"], q["precision"]),
                             ("retrieval", q["retrieval_recall"], q["retrieval_precision"])):
        fams["recall_ratio"].add({**base, "scope": scope}, rec)
        fams["precision_ratio"].add({**base, "scope": scope}, prec)
    for st in f["stages"]:
        fams["stage_seconds"].add({**base, "stage": st["stage"]}, st["seconds"])
    fams["duration_seconds"].add(base, f["total_s"])
    t = f["tests"]
    if t["runs"]:
        fams["test_runs"].add({**base, "result": "passed"}, t["passed"])
        fams["test_runs"].add({**base, "result": "failed"}, t["failed"])
    g = f["guard"]
    fams["guard_decisions"].add({**base, "verdict": "allowed"}, g["allowed"])
    fams["guard_decisions"].add({**base, "verdict": "blocked"}, g["decisions"] - g["allowed"])
    fams["guard_blocks"].add(base, g["blocked"])
    fams["start_timestamp_seconds"].add(base, f["start_ts"])


def collect_families(facts_list: list[dict[str, Any]], prefix: str = DEFAULTS["prefix"]) -> list[Family]:
    """Families over the runs; a run name shared by several runs is replaced by its path."""
    from collections import Counter

    fams = _families(prefix)
    names = Counter(f["run"] for f in facts_list)
    seen: set[str] = set()
    for f in sorted(facts_list, key=lambda x: (x["run"], x["run_path"])):
        label = f["run"] if names[f["run"]] == 1 else f["run_path"]
        if label in seen:  # the same run given twice
            continue
        seen.add(label)
        add_run(fams, f, label)
    return list(fams.values())


def render_text(families: list[Family], fmt: str) -> str:
    """OpenMetrics (``openmetrics``) or Prometheus 0.0.4 (``prometheus``) text exposition."""
    if fmt not in ("openmetrics", "prometheus"):
        raise ValueError(f"text format must be openmetrics or prometheus, got {fmt!r}")
    lines: list[str] = []
    for fam in families:
        counter = fam.type == "counter"
        header = fam.name + ("_total" if counter and fmt == "prometheus" else "")
        lines.append(f"# HELP {header} {escape_help(fam.help, fmt)}")
        lines.append(f"# TYPE {header} {fam.type}")
        if fam.unit and fmt == "openmetrics":
            lines.append(f"# UNIT {header} {fam.unit}")
        sample = fam.name + ("_total" if counter else "")
        lines += [f"{sample}{_labels(labels)} {format_value(v)}" for labels, v in fam.samples]
    if fmt == "openmetrics":
        lines.append("# EOF")
    return "\n".join(lines) + "\n"


def render_json(families: list[Family], runs: list[str], skipped: list[dict[str, str]]) -> dict[str, Any]:
    return {"runs": runs, "skipped": skipped,
            "families": [{"name": fam.name, "type": fam.type, "unit": fam.unit or None, "help": fam.help,
                          "samples": [{"name": fam.name + ("_total" if fam.type == "counter" else ""),
                                       "labels": labels, "value": v} for labels, v in fam.samples]}
                         for fam in families]}


def load_facts(runs: list[Path], *, strict: bool) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Facts of each run; unreadable runs raise (``strict``) or are returned as skipped."""
    from ariadne.features._run_present_data import display_path, facts, load_view, scrub

    out: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for run in runs:
        try:
            out.append(facts(load_view(run)))
        except (ValueError, OSError) as e:
            if strict:
                raise
            skipped.append({"run": display_path(run), "error": scrub(e, 200)})
    return out, skipped


def discover(root: Path) -> list[Path]:
    from ariadne.features.runs_list import collect

    return [Path(r.path) for r in collect(root)]


def cmd_metrics(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.features._run_present_data import check_out
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    conf = feature_config(cfg, "metrics", DEFAULTS)
    fmt = args.format or str(conf["format"])
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}, got {fmt!r}")
    if args.run and args.dir:
        raise ValueError("give --run or --dir, not both")
    if args.run:
        runs, strict = list(args.run), True
    else:
        root = (args.dir or out_dir(cfg)).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"run root not found: {root}")
        runs, strict = discover(root), False
        if not runs:
            raise ValueError(f"no runs found under {root}")
    out = check_out(args.out) if args.out and str(args.out) != "-" else None
    facts_list, skipped = load_facts(runs, strict=strict)
    for s in skipped:
        print(f"ariadne metrics: skipped {s['run']}: {s['error']}", file=sys.stderr)
    families = collect_families(facts_list, str(conf["prefix"]))
    if fmt == "json":
        text = json.dumps(render_json(families, sorted(f["run"] for f in facts_list), skipped), indent=2) + "\n"
    else:
        text = render_text(families, fmt)
    if out is None:
        print(text, end="")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(json.dumps({"written": str(out), "format": fmt, "content_type": CONTENT_TYPES[fmt],
                      "runs": len(facts_list), "skipped": len(skipped),
                      "samples": sum(len(f.samples) for f in families)}, indent=2))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("metrics", help="OpenMetrics / Prometheus text (or JSON) metrics of one or all runs",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, action="append", default=None,
                   help="run directory (repeatable; default: every run under --dir)")
    p.add_argument("--dir", type=Path, default=None, help="run root to scan (default: config report.out_dir)")
    p.add_argument("--format", choices=FORMATS, default=None, help="output format (default openmetrics)")
    p.add_argument("--out", type=Path, default=None, help="write here (default or '-': stdout)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_metrics)
