"""Tests for the complexity feature (ariadne/features/complexity.py); offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import complexity as cx
from ariadne.features._complexity_metrics import innermost, measure_source

SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"

SIMPLE = '''import requests


def fetch(url):
    return requests.get(url)
'''

COMPLEX = '''import requests


class Client:
    def busy(self, a, b, c, *args, flag=False, **kw):
        for x in a:
            if x and b or c:
                while x:
                    try:
                        with open(x) as f:
                            if f:
                                requests.post(x)
                    except ValueError:
                        pass
                    except KeyError:
                        x = None
        if a:
            pass
        elif b:
            pass
        elif c:
            pass
        return [y for y in a if y]

    def plain(self):
        def inner(z):
            if z:
                return requests.get(z)
            return None
        return inner


TOKEN = "''' + SECRET + '''"
requests.get("https://x")
'''

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.post"], "target_api": ["httpx.get", "httpx.post"]}


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "simple.py").write_text(SIMPLE)
    (repo / "pkg" / "core.py").write_text(COMPLEX)
    (repo / "pkg" / "broken.py").write_text("def oops(:\n    requests.get(1)\n")
    (repo / "pyproject.toml").write_text('dependencies = ["requests>=2"]\n')
    return repo


def _line(repo: Path, rel: str, needle: str) -> int:
    lines = (repo / rel).read_text().splitlines()
    return next(i for i, ln in enumerate(lines, 1) if needle in ln)


def _site(repo: Path, rel: str, needle: str, risk: str = "low", **extra: Any) -> dict[str, Any]:
    line = _line(repo, rel, needle)
    snippet = (repo / rel).read_text().splitlines()[line - 1].strip()
    return {"id": f"{rel}#{line}", "path": rel, "line": line, "snippet": snippet, "risk": risk,
            "status": "pending", **extra}


def _run_dir(tmp_path: Path, repo: Path, sites: list[dict[str, Any]], *, with_repo: bool = True) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    if with_repo:
        (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def _cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = main(["complexity", *argv])
    return rc, capsys.readouterr().out


def test_metrics_of_a_complex_method() -> None:
    funcs = {f.qualname: f for f in measure_source(COMPLEX)}
    busy = funcs["Client.busy"]
    # for, if, and/or (+2), while, 2 except, if, if, elif, elif, comprehension for + if (+2)
    assert busy.cyclomatic == 1 + 1 + 1 + 2 + 1 + 2 + 1 + 1 + 2 + 2
    assert busy.nesting == 6  # for > if > while > try > with > if
    assert busy.params == 6   # a, b, c, *args, flag, **kw (self excluded)
    assert (busy.n_try, busy.n_except, busy.n_returns) == (1, 2, 1)
    assert busy.kind == "method" and busy.length == busy.end_line - busy.start_line + 1


def test_nested_function_measured_separately() -> None:
    funcs = {f.qualname: f for f in measure_source(COMPLEX)}
    assert funcs["Client.plain"].cyclomatic == 1  # inner's `if` does not count for plain
    inner = funcs["Client.plain.inner"]
    assert inner.cyclomatic == 2 and inner.kind == "function" and inner.params == 1
    line = inner.start_line + 2
    assert innermost(list(funcs.values()), line).qualname == "Client.plain.inner"
    assert innermost(list(funcs.values()), 1) is None


def test_elif_chain_is_one_level_and_match_wildcard_free() -> None:
    src = ("def f(x):\n    if x == 1:\n        pass\n    elif x == 2:\n        pass\n    else:\n        pass\n"
           "    match x:\n        case 1:\n            pass\n        case _:\n            pass\n")
    (f,) = measure_source(src)
    assert f.nesting == 1
    assert f.cyclomatic == 1 + 2 + 1  # if, elif, case 1 (bare `case _` adds nothing)


def test_grade_and_assess_levels() -> None:
    assert [cx.grade(n) for n in (1, 5, 6, 11, 25, 35, 99)] == ["A", "A", "B", "C", "D", "E", "F"]
    opts = cx.options(None)
    funcs = {f.qualname: f for f in measure_source(COMPLEX)}
    level, reasons = cx.assess(funcs["Client.busy"], opts)
    assert level == "high" and any(r.startswith("nesting 6 >= 6") for r in reasons)
    assert cx.assess(funcs["Client.plain"], opts) == ("low", [])
    opts2 = cx.options({"features": {"complexity": {"thresholds": {"params": [1, 50]},
                                                    "medium_signals_for_high": 1}}})
    assert opts2["thresholds"]["cyclomatic"] == [10, 20]  # partial override keeps the other metrics
    assert cx.assess(funcs["Client.plain.inner"], opts2)[0] == "high"


@pytest.mark.parametrize("bad", [{"thresholds": {"params": [9, 3]}}, {"thresholds": {"bogus": [1, 2]}},
                                 {"thresholds": {"length": "x"}}, {"top": -1}])
def test_invalid_config_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        cx.options({"features": {"complexity": bad}})


def test_analyze_escalates_complex_sites_and_lists_hotspots(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    sites = [_site(repo, "pkg/core.py", "requests.post(x)", risk="low"),
             _site(repo, "pkg/core.py", "return requests.get(z)", risk="low"),
             _site(repo, "pkg/simple.py", "requests.get(url)", risk="high"),
             _site(repo, "pkg/core.py", 'requests.get("https://x")'),
             _site(repo, "pyproject.toml", "requests>=2")]
    report = cx.analyze(repo, sites, cx.options(None))
    by_id = {r["id"]: r for r in report["sites"]}
    busy = by_id[sites[0]["id"]]
    assert busy["escalate"] and busy["suggested_risk"] == "high" and busy["function"]["qualname"] == "Client.busy"
    assert not by_id[sites[1]["id"]]["escalate"]                    # inner is simple
    assert by_id[sites[2]["id"]]["suggested_risk"] == "high"        # never lowered
    assert by_id[sites[3]["id"]]["scope"] == "module"
    assert by_id[sites[4]["id"]]["scope"] == "non-python"
    assert report["sites"][0]["id"] == sites[0]["id"]               # escalations first
    assert [e["id"] for e in report["escalations"]] == [sites[0]["id"]]
    assert report["hotspots"][0]["qualname"] == "Client.busy" and report["hotspots"][0]["n_sites"] == 1
    assert any(h["n_sites"] == 0 for h in report["hotspots"])       # Client.plain has no site
    assert report["summary"]["n_escalations"] == 1 and report["summary"]["scopes"]["non-python"] == 1


def test_relocates_shifted_site_and_reports_broken_file(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    site = _site(repo, "pkg/core.py", "requests.post(x)")
    site["line"] -= 3  # the file changed since the run
    broken = {"id": "b", "path": "pkg/broken.py", "line": 2, "snippet": "requests.get(1)"}
    missing = {"id": "m", "path": "pkg/gone.py", "line": 1, "snippet": "x"}
    report = cx.analyze(repo, [site, broken, missing], cx.options(None))
    rec = next(r for r in report["sites"] if r["id"] == site["id"])
    assert rec["located"] == "shifted" and rec["line"] == site["line"] + 3
    assert {e["path"] for e in report["errors"]} == {"pkg/broken.py", "pkg/gone.py"}
    assert report["summary"]["scopes"]["unmeasured"] == 2


def test_site_line_matches_ast_numbering_with_form_feed(tmp_path: Path) -> None:
    (tmp_path / "m.py").write_text("X = 1\x0c\n\ndef f():\n    return 2\n", encoding="utf-8")
    site = {"id": "s", "path": "m.py", "line": 4, "snippet": "return 2"}
    rec = cx.analyze(tmp_path, [site], cx.options(None))["sites"][0]
    assert (rec["located"], rec["line"], rec["function"]["qualname"]) == ("exact", 4, "f")


def test_snippets_are_redacted(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    site = _site(repo, "pkg/core.py", "TOKEN =")
    report = cx.analyze(repo, [site], cx.options(None))
    assert SECRET not in json.dumps(report)


def test_cli_run_dir_json_and_fail_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    run = _run_dir(tmp_path, repo, [_site(repo, "pkg/core.py", "requests.post(x)"),
                                    _site(repo, "pkg/simple.py", "requests.get(url)")])
    rc, out = _cli(capsys, "--run", str(run), "--top", "2")
    doc = json.loads(out)
    assert rc == 0 and doc["source"].startswith("run:") and len(doc["hotspots"]) == 2
    rc, out = _cli(capsys, "--run", str(run), "--fail-on-escalation")
    assert rc == 1 and json.loads(out)["check"]["escalations"] == 1
    rc, out = _cli(capsys, "--run", str(run), "--fail-above", "100")
    assert rc == 0 and json.loads(out)["check"]["n_over"] == 0
    rc, out = _cli(capsys, "--run", str(run), "--path", "pkg/simple.py", "--fail-on-escalation")
    assert rc == 0 and json.loads(out)["summary"]["n_sites"] == 1


def test_cli_spec_mode_markdown_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    out_file = tmp_path / "out" / "c.md"
    rc, out = _cli(capsys, "--repo", str(repo), "--spec", str(spec), "--format", "md", "--out", str(out_file))
    assert rc == 0 and out.startswith("# Complexity around migration sites")
    assert "`Client.busy`" in out and "medium -> high" in out  # spec sites default to medium
    assert out_file.read_text().strip() == out.strip()


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    assert main(["complexity"]) == 2
    assert main(["complexity", "--spec", str(tmp_path / "x.json")]) == 2          # --spec without --repo
    assert main(["complexity", "--run", str(tmp_path / "nope")]) == 2
    run = _run_dir(tmp_path, repo, [], with_repo=False)
    assert main(["complexity", "--run", str(run)]) == 2                            # no repo recorded
    (run / "sites.json").write_text("{not json")
    assert main(["complexity", "--run", str(run), "--repo", str(repo)]) == 2
    assert main(["complexity", "--run", str(run), "--repo", str(repo), "--top", "-1"]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_empty_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    run = _run_dir(tmp_path, repo, [])
    rc, out = _cli(capsys, "--run", str(run), "--fail-on-escalation")
    doc = json.loads(out)
    assert rc == 0 and doc["summary"]["n_sites"] == 0 and doc["hotspots"] == []
