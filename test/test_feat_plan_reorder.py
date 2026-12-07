"""Tests for the ``plan-reorder`` feature (ariadne/features/plan_reorder.py). Hermetic: tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import plan_reorder as pr

from _support import _batch, _edit, batch_ids as _ids, load_like_apply, make_plan, SPEC, write_run


def test_risk_order_is_stable() -> None:
    new, rep = pr.reorder(make_plan(), "risk")
    assert _ids(new) == ["b01", "b03", "b02", "b05", "b04"]
    assert rep["risk_inversions"] == {"before": 2, "after": 0} and rep["changed"]
    again, rep2 = pr.reorder(new, "risk")
    assert _ids(again) == _ids(new) and not rep2["changed"] and rep2["moves"] == []


def test_size_order_and_descending() -> None:
    assert _ids(pr.reorder(make_plan(), "size")[0]) == ["b04", "b01", "b05", "b03", "b02"]
    assert _ids(pr.reorder(make_plan(), "size", descending=True)[0]) == ["b02", "b03", "b01", "b05", "b04"]


def test_file_locality_puts_shared_files_together() -> None:
    doc = make_plan()
    order = _ids(pr.reorder(doc, "file-locality")[0])
    assert order[0] == "b01"
    assert order.index("b03") == order.index("b02") + 1  # both edit pkg/util.py
    assert order.index("b05") == order.index("b04") + 1 or order.index("b04") == order.index("b05") + 1


def test_explicit_order_and_strict() -> None:
    new, rep = pr.reorder(make_plan(), "explicit", order=["b03", "b01"])
    assert _ids(new) == ["b03", "b01", "b02", "b04", "b05"]
    assert {"batch": "b03", "from": 3, "to": 1} in rep["moves"]
    with pytest.raises(ValueError):
        pr.reorder(make_plan(), "explicit", order=["b09"])
    with pytest.raises(ValueError):
        pr.reorder(make_plan(), "explicit", order=["b02"], strict=True)
    with pytest.raises(ValueError):
        pr.reorder(make_plan(), "explicit", order=[])


def test_moves_and_inversions_helpers() -> None:
    assert pr.moves(["a", "b", "c"], ["a", "c", "b"]) == [{"batch": "c", "from": 3, "to": 2},
                                                         {"batch": "b", "from": 2, "to": 3}]
    assert pr.risk_inversions([{"risk": "high"}, {"risk": "low"}, {"risk": "medium"}]) == 2


def test_module_of_and_text_imports(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    assert pr.module_of("pkg/util.py", tmp_path) == "pkg.util"
    assert pr.module_of("pkg/__init__.py", tmp_path) == "pkg"
    assert pr.module_of("src/pkg/util.py", None) == "pkg.util"
    found = pr._imports_from_text("from .util import a, b as c\nimport os, json\nfrom pkg import x", "pkg.client")
    assert {"pkg.util.a", "pkg.util.b", "os", "json", "pkg.x"} <= found


def _dep_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "util.py").write_text("import requests\n")
    (repo / "pkg" / "client.py").write_text("from .util import helper\nimport requests\n")
    (repo / "pkg" / "a.py").write_text("from pkg import b\n")
    (repo / "pkg" / "b.py").write_text("from pkg import a\n")
    return repo


def _dep_plan() -> dict:
    def b(bid: str, path: str) -> dict:
        return _batch(bid, "low", [f"{path}::m::1#1"], [_edit(path, 1, "import requests", "import httpx", [f"{path}::m::1#1"])])
    plan = make_plan()
    plan["batches"] = [b("b01", "pkg/client.py"), b("b02", "pkg/util.py"), b("b03", "pkg/a.py"), b("b04", "pkg/b.py")]
    return plan


def test_dependency_with_repo_and_cycle(tmp_path: Path) -> None:
    repo = _dep_repo(tmp_path)
    new, rep = pr.reorder(_dep_plan(), "dependency", repo=repo)
    order = _ids(new)
    assert order.index("b02") < order.index("b01")
    assert {"before": "b02", "after": "b01", "module": "pkg.util"} in rep["edges"]
    assert rep["cycles_broken_at"] == ["b03"] and rep["import_sources"]["repo"] == 4


def test_dependency_without_repo_uses_edit_text() -> None:
    plan = make_plan()
    plan["batches"] = [
        _batch("b01", "low", ["s1"], [_edit("pkg/client.py", 1, "import requests", "from pkg.util import h", ["s1"])]),
        _batch("b02", "low", ["s2"], [_edit("pkg/util.py", 1, "import requests", "import httpx", ["s2"])]),
    ]
    new, rep = pr.reorder(plan, "dependency", repo=None)
    assert _ids(new) == ["b02", "b01"] and rep["import_sources"]["edits"] == 2


def test_cli_report_only_and_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-reorder", "--run", str(run)]) == 0  # default strategy from config: risk
    rep = json.loads(capsys.readouterr().out)
    assert rep["strategy"] == "risk" and "out" not in rep
    out = tmp_path / "o" / "plan.json"
    assert main(["plan-reorder", "--run", str(run), "--order", "b05", "--out", str(out)]) == 0
    capsys.readouterr()
    plan = load_like_apply(out)
    assert [b.id for b in plan.batches][0] == "b05"
    raw = json.loads(out.read_text())
    assert raw["provenance"][-1]["strategy"] == "explicit" and raw["spec"] == SPEC


def test_cli_exit_code_and_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = write_run(tmp_path)
    assert main(["plan-reorder", "--run", str(run), "--strategy", "risk", "--exit-code", "--format", "text"]) == 1
    assert "risk inversions 2 -> 0" in capsys.readouterr().out
    assert main(["plan-reorder", "--run", str(run), "--strategy", "risk", "--format", "md"]) == 0
    assert capsys.readouterr().out.startswith("## Plan reorder (risk)")
    out = tmp_path / "sorted.json"
    assert main(["plan-reorder", "--run", str(run), "--out", str(out)]) == 0
    assert main(["plan-reorder", "--plan", str(out), "--exit-code"]) == 0  # already sorted


def test_cli_refusals(tmp_path: Path) -> None:
    run = write_run(tmp_path)
    assert main(["plan-reorder", "--run", str(run), "--out", str(run / "plan.json")]) == 2
    assert main(["plan-reorder", "--run", str(run), "--out", str(run / "new.json")]) == 2  # inside run dir
    out = tmp_path / "x.json"
    out.write_text("{}")
    assert main(["plan-reorder", "--run", str(run), "--out", str(out)]) == 2
    assert main(["plan-reorder", "--run", str(run), "--out", str(out), "--force"]) == 0
    assert main(["plan-reorder", "--run", str(run), "--strategy", "size", "--order", "b01"]) == 2
    assert main(["plan-reorder", "--run", str(run), "--strategy", "dependency", "--repo", str(tmp_path / "no")]) == 2


def test_cli_dependency_reads_summary_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _dep_repo(tmp_path)
    run = write_run(tmp_path, plan=_dep_plan(), sites=False)
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    assert main(["plan-reorder", "--run", str(run), "--strategy", "dependency"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["repo"] == str(repo.resolve()) and rep["order_after"].index("b02") < rep["order_after"].index("b01")
