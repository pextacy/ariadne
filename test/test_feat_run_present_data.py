"""Regression tests for the shared presentation facts helper (``_run_present_data``)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.features import _run_present_data as rp


def test_fmt_seconds_and_pct_non_finite() -> None:
    assert rp.fmt_seconds(float("nan")) == "n/a"
    assert rp.fmt_seconds(float("inf")) == "n/a"
    assert rp.pct(float("nan")) == "n/a"
    assert rp.fmt_seconds(366.6) == "6m 07s"


def test_scrub_root_prefix_of_sibling_dir_is_not_rewritten() -> None:
    root = str(rp.ARIADNE_ROOT)
    assert rp.scrub(f"{root}/ariadne/cli.py") == "ariadne/cli.py"
    assert rp.scrub(root) == "."
    assert ".2" not in rp.scrub(f"{root}2/x.py")


def test_check_out_refuses_run_artifact_without_run_dir(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "events.jsonl").write_text("")
    with pytest.raises(ValueError):
        rp.check_out(run / "plan.json")
    assert rp.check_out(run / "slides.md") == (run / "slides.md").resolve()


def test_facts_tolerates_malformed_list_fields(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan.json").write_text(json.dumps({"spec": {"id": "x", "source_api": 5, "target_api": {"a": 1}},
                                               "batches": []}))
    (run / "report.json").write_text(json.dumps({"guard_blocks": 3}))
    f = rp.facts(rp.load_view(run))
    assert f["spec"]["source_api"] == [] and f["spec"]["target_api"] == [] and f["guard"]["blocked"] == 0
