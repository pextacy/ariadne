"""Tests for the ``metrics`` feature (ariadne/features/metrics_export.py). Offline, tmp_path only."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import metrics_export as me

from _support import make_run, T0
FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"


_SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(?:[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\\n]|\\.)*",?)*\})? '
                     r'(-?[0-9.e+]+|[+-]Inf)$')


def _metrics(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    assert main(["metrics", *args]) == 0
    return capsys.readouterr().out


def _check_exposition(text: str, fmt: str) -> dict[str, str]:
    """Minimal format checker: returns family -> type; asserts structure."""
    types: dict[str, str] = {}
    done: set[str] = set()
    current = None
    lines = text.rstrip("\n").split("\n")
    if fmt == "openmetrics":
        assert lines[-1] == "# EOF" and lines.count("# EOF") == 1
        lines = lines[:-1]
    for line in lines:
        if line.startswith("# "):
            kind, name = line.split(" ")[1:3]
            assert kind in ("HELP", "TYPE", "UNIT")
            if name != current:
                assert name not in done, f"family {name} not contiguous"
                if current:
                    done.add(current)
                current = name
            if kind == "TYPE":
                types[name] = line.split(" ")[3]
            continue
        m = _SAMPLE.match(line)
        assert m, f"bad sample line: {line!r}"
        sample = m.group(1)
        assert current is not None and sample.startswith(current)
        if types[current] == "counter":
            assert sample.endswith("_total")
            if fmt == "prometheus":
                assert sample == current
            else:
                assert sample == current + "_total"
    return types


def test_openmetrics_structure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = _metrics(capsys, "--run", str(make_run(tmp_path, blocked=2)))
    types = _check_exposition(text, "openmetrics")
    assert types["ariadne_run_batches"] == "counter" and types["ariadne_run_sites"] == "gauge"
    assert "# UNIT ariadne_run_stage_seconds seconds" in text
    assert "# UNIT ariadne_run_recall_ratio ratio" in text


def test_prometheus_structure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = _metrics(capsys, "--run", str(make_run(tmp_path)), "--format", "prometheus")
    types = _check_exposition(text, "prometheus")
    assert types["ariadne_run_batches_total"] == "counter"
    assert "# EOF" not in text and "# UNIT" not in text


def test_values(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = _metrics(capsys, "--run", str(make_run(tmp_path, blocked=2)))
    base = 'run="run-a",spec="a-to-b"'
    for line in (f'ariadne_run_sites{{{base},status="applied"}} 1',
                 f'ariadne_run_sites{{{base},status="skipped"}} 2',
                 f'ariadne_run_sites_by_risk{{{base},risk="high"}} 2',
                 f'ariadne_run_batches_total{{{base},outcome="kept"}} 1',
                 f'ariadne_run_batches_total{{{base},outcome="rolled_back"}} 1',
                 f'ariadne_run_recall_ratio{{{base},scope="sites"}} 0.9',
                 f'ariadne_run_precision_ratio{{{base},scope="retrieval"}} 0.5',
                 f'ariadne_run_stage_seconds{{{base},stage="act"}} 2.8',
                 f'ariadne_run_duration_seconds{{{base}}} 4.1',
                 f'ariadne_run_test_runs_total{{{base},result="passed"}} 2',
                 f'ariadne_run_test_runs_total{{{base},result="failed"}} 1',
                 f'ariadne_run_guard_decisions_total{{{base},verdict="blocked"}} 2',
                 f'ariadne_run_guard_blocks_total{{{base}}} 2',
                 f'ariadne_run_start_timestamp_seconds{{{base}}} {int(T0)}'):
        assert line in text.splitlines(), line
    assert ('ariadne_run_info{run="run-a",spec="a-to-b",planner="offline-rules",sie_mode="offline",'
            'kind="migrate",status="ok"} 1') in text


def test_unknown_values_are_omitted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = _metrics(capsys, "--run", str(make_run(tmp_path, recall=None, dry_run=True)))
    assert "ariadne_run_recall_ratio{" not in text and "ariadne_run_precision_ratio{" not in text
    assert "# TYPE ariadne_run_recall_ratio gauge" in text  # family header still present
    assert "ariadne_run_test_runs_total{" not in text
    assert 'kind="plan"' in text


def test_label_escaping() -> None:
    assert me.escape_label('a\\b"c\nd') == 'a\\\\b\\"c\\nd'
    assert me._labels({"x": 'q"'}) == '{x="q\\""}'
    with pytest.raises(ValueError):
        me._labels({"bad-name": "v"})
    with pytest.raises(ValueError):
        me._labels({"__reserved": "v"})


def test_help_escaping() -> None:
    assert me.escape_help('a\\b\n"c"', "prometheus") == 'a\\\\b\\n"c"'
    assert me.escape_help('a\\b\n"c"', "openmetrics") == 'a\\\\b\\n\\"c\\"'


def test_weird_run_name_is_escaped(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path, name='we"ird\\name')
    text = _metrics(capsys, "--run", str(run))
    assert 'run="we\\"ird\\\\name"' in text
    _check_exposition(text, "openmetrics")


def test_format_value() -> None:
    assert me.format_value(3.0) == "3"
    assert me.format_value(0.25) == "0.25"
    assert me.format_value(float("inf")) == "+Inf"
    assert me.format_value(-float("inf")) == "-Inf"


def test_all_runs_in_dir_and_skips_broken(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "runs"
    make_run(root, "r1")
    make_run(root, "r2", dry_run=True)
    broken = make_run(root, "r3")
    (broken / "sites.json").write_text("{not json")
    assert main(["metrics", "--dir", str(root)]) == 0
    cap = capsys.readouterr()
    assert 'run="r1"' in cap.out and 'run="r2"' in cap.out and 'run="r3"' not in cap.out
    assert "skipped" in cap.err and "r3" in cap.err
    _check_exposition(cap.out, "openmetrics")


def test_json_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = json.loads(_metrics(capsys, "--run", str(make_run(tmp_path)), "--format", "json"))
    assert doc["runs"] == ["run-a"] and doc["skipped"] == []
    fams = {f["name"]: f for f in doc["families"]}
    batches = fams["ariadne_run_batches"]
    assert batches["type"] == "counter" and all(s["name"] == "ariadne_run_batches_total" for s in batches["samples"])
    assert fams["ariadne_run_stage_seconds"]["unit"] == "seconds"
    kept = [s for s in batches["samples"] if s["labels"]["outcome"] == "kept"]
    assert kept[0]["value"] == 1


def test_duplicate_run_names_get_distinct_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = make_run(tmp_path / "x", "same")
    b = make_run(tmp_path / "y", "same")
    text = _metrics(capsys, "--run", str(a), "--run", str(b), "--run", str(a))
    info = [ln for ln in text.splitlines() if ln.startswith("ariadne_run_info{")]
    assert len(info) == 2 and len(set(info)) == 2
    assert 'run="same"' not in text


def test_secret_in_labels_redacted(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = _metrics(capsys, "--run", str(make_run(tmp_path, spec_id=f"spec-{FAKE_KEY}")))
    assert FAKE_KEY not in text


def test_bad_inputs(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    assert main(["metrics", "--run", str(tmp_path / "missing")]) == 2
    assert main(["metrics", "--run", str(run), "--dir", str(tmp_path)]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["metrics", "--dir", str(empty)]) == 2
    assert main(["metrics", "--dir", str(tmp_path / "nope")]) == 2
    assert main(["metrics", "--run", str(run), "--set", 'features.metrics.prefix="9bad"']) == 2
    assert main(["metrics", "--run", str(run), "--set", 'features.metrics.format="xml"']) == 2


def test_custom_prefix(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = _metrics(capsys, "--run", str(make_run(tmp_path)), "--set", 'features.metrics.prefix="mig"')
    assert "# TYPE mig_sites gauge" in text and "ariadne_run_" not in text


def test_out_writes_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "m" / "ariadne.prom"
    assert main(["metrics", "--run", str(make_run(tmp_path)), "--format", "prometheus", "--out", str(out)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["runs"] == 1 and info["content_type"].startswith("text/plain; version=0.0.4")
    _check_exposition(out.read_text(), "prometheus")


def test_deterministic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    assert _metrics(capsys, "--run", str(run)) == _metrics(capsys, "--run", str(run))


def test_incomplete_run_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = _metrics(capsys, "--run", str(make_run(tmp_path, finished=False, summary=False)))
    assert 'status="incomplete"' in text


def test_non_finite_run_values_are_omitted_and_json_stays_valid(tmp_path: Path,
                                                                capsys: pytest.CaptureFixture[str]) -> None:
    run = make_run(tmp_path)
    s = json.loads((run / "summary.json").read_text())
    s["total_s"] = float("inf")
    (run / "summary.json").write_text(json.dumps(s))  # Python writes Infinity, and json.loads reads it back
    out = _metrics(capsys, "--run", str(run), "--format", "json")
    assert "Infinity" not in out
    doc = json.loads(out, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))
    # An unusable total falls back to the sum of the stage timings instead of reporting infinity.
    samples = next(f for f in doc["families"] if f["name"] == "ariadne_run_duration_seconds")["samples"]
    assert all(math.isfinite(x["value"]) for x in samples)
