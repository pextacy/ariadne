"""Tests for the gate-strength feature (ariadne/features/gate_strength.py)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import gate_strength as gs
from ariadne.features._gate_strength_mutate import RAISE_TEXT, Mutant, Skip, build_mutant

CORE = '''\
import json


def fetch(url):
    return json.dumps({"url": url})


def untested(x):
    return json.loads(x)


class Client:
    def get(self, u):
        try:
            return fetch(u)
        except ValueError:
            return None
'''

TESTS = '''\
from pkg.core import Client, fetch


def test_fetch():
    assert "a" in fetch("a")


def test_client():
    assert Client().get("b") is not None
'''

TEST_CMD = json.dumps([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"])


def _site(path: str, line: int, snippet: str, risk: str = "medium") -> dict:
    return {"id": f"{path}#{line}", "chunk_id": "", "path": path, "line": line, "snippet": snippet,
            "risk": risk, "tags": [], "status": "pending"}


def _repo(tmp_path: Path, tests: str = TESTS) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "core.py").write_text(CORE)
    (repo / "tests" / "test_core.py").write_text(tests)
    (repo / "pyproject.toml").write_text('[project]\nname = "pkg"\ndependencies = ["requests>=2"]\n')
    return repo


SITES = [
    _site("pkg/core.py", 5, 'return json.dumps({"url": url})', "high"),   # tested -> caught
    _site("pkg/core.py", 9, "return json.loads(x)", "high"),              # untested -> survived (weak)
    _site("pkg/core.py", 1, "import json", "low"),                        # module import -> caught
    _site("tests/test_core.py", 1, "from pkg.core import Client, fetch"),  # test code -> skipped
    _site("pyproject.toml", 3, 'dependencies = ["requests>=2"]'),         # not python -> skipped
    _site("pkg/core.py", 40, "requests.get(u)"),                          # stale -> skipped
]


def _run_dir(tmp_path: Path, repo: Path, sites: list[dict] = SITES) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    return run


def _cli(capsys, *argv: str) -> tuple[int, dict]:
    rc = main(["gate-strength", "--offline", "--set", f"act.test_command={TEST_CMD}", *argv])
    out = capsys.readouterr().out
    return rc, json.loads(out) if out.strip().startswith("{") else {"_text": out}


def _digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(root)).encode() + p.read_bytes())
    return h.hexdigest()


def test_simple_statement_is_replaced_by_raise():
    m = build_mutant("pkg/core.py", CORE, 5, "return json.dumps")
    assert isinstance(m, Mutant)
    assert m.kind == "replace-statement" and m.scope == "function"
    lines = m.source.splitlines()
    assert lines[4] == f"    {RAISE_TEXT}"
    assert len(lines) == len(CORE.splitlines())


def test_headers_raise_in_body_or_before():
    src = ("import requests\n\n\ndef f(a,\n      s=requests.Session()):\n    '''doc'''\n    return s\n\n\n"
           "def g(x):\n    if x:\n        return 1\n    elif requests.get(x):\n        return 2\n"
           "    try:\n        pass\n    except requests.Timeout:\n        return 3\n")
    sig = build_mutant("m.py", src, 5, "s=requests.Session()")
    assert isinstance(sig, Mutant) and sig.kind == "raise-in-body" and sig.start_line == 4
    assert sig.source.splitlines()[5] == f"    {RAISE_TEXT}"
    elif_m = build_mutant("m.py", src, 13, "elif requests.get(x):")
    assert isinstance(elif_m, Mutant) and elif_m.kind == "raise-in-body"
    assert elif_m.source.splitlines()[13] == f"        {RAISE_TEXT}"
    exc = build_mutant("m.py", src, 17, "except requests.Timeout:")
    assert isinstance(exc, Mutant) and exc.kind == "raise-in-body" and "except clause" in exc.description
    imp = build_mutant("m.py", src, 1, "import requests")
    assert isinstance(imp, Mutant) and imp.scope == "module"


def test_compound_statement_gets_raise_before():
    src = "def f(u):\n    with open(u) as fh:\n        return fh.read()\n"
    m = build_mutant("m.py", src, 2, "with open(u) as fh:")
    assert isinstance(m, Mutant) and m.kind == "raise-before"
    assert m.source.splitlines()[1] == f"    {RAISE_TEXT}"


def test_none_operator_replaces_outermost_call_and_falls_back():
    src = "import requests\n\n\ndef f(u):\n    data = requests.get(u).json()\n    return data\n"
    m = build_mutant("m.py", src, 5, "data = requests.get(u).json()", operator="none")
    assert isinstance(m, Mutant) and m.kind == "call-to-none"
    assert m.source.splitlines()[4] == "    data = None"
    fallback = build_mutant("m.py", src, 1, "import requests", operator="none")
    assert isinstance(fallback, Mutant) and fallback.operator == "raise"
    with pytest.raises(ValueError):
        build_mutant("m.py", src, 1, "", operator="delete")


def test_skips_and_relocation():
    assert isinstance(build_mutant("m.py", "def f(:\n", 1), Skip)
    comment = build_mutant("m.py", "x = 1\n# requests here\ny = 2\n", 2, "# requests here")
    assert isinstance(comment, Skip) and "no statement" in comment.reason
    stale = build_mutant("m.py", CORE, 5, "requests.post(url)")
    assert isinstance(stale, Skip) and "stale" in stale.reason
    one_line = build_mutant("m.py", "try:\n    pass\nexcept ValueError: pass\n", 3, "except ValueError")
    assert isinstance(one_line, Skip) and "one-line" in one_line.reason
    moved = build_mutant("pkg/core.py", "\n\n" + CORE, 5, 'return json.dumps({"url": url})')
    assert isinstance(moved, Mutant) and moved.line == 7


def test_semicolon_statement_breaks_enclosing_block():
    src = "def f(x):\n    if x: y = len(x)\n    return 0\n"
    m = build_mutant("m.py", src, 2, "if x: y = len(x)")
    assert isinstance(m, Mutant) and m.kind == "raise-before"
    compile(m.source, "m.py", "exec")


def test_plan_orders_by_risk_and_caps(tmp_path):
    repo = _repo(tmp_path)
    plan = gs.plan_mutants(repo, SITES, dict(gs.DEFAULTS), operator="raise", max_sites=2, min_risk="low",
                           include_tests=False)
    assert [r["risk"] for r, _, _ in plan["planned"]] == ["high", "high"]
    assert plan["not_selected"] == ["pkg/core.py#1"]
    reasons = {s["id"]: s["reason"] for s in plan["skipped"]}
    assert "test code" in reasons["tests/test_core.py#1"]
    assert reasons["pyproject.toml#3"] == "not a Python source file"
    assert "stale" in reasons["pkg/core.py#40"]
    high_only = gs.plan_mutants(repo, SITES, dict(gs.DEFAULTS), operator="raise", max_sites=9,
                                min_risk="high", include_tests=True)
    assert len(high_only["planned"]) == 2 and not high_only["skipped"]


def test_summarize_strength_and_weak_sites():
    rows = [{"id": "a", "path": "p.py", "line": 1, "risk": "high", "snippet": "x", "status": "caught"},
            {"id": "b", "path": "p.py", "line": 2, "risk": "high", "snippet": "y", "status": "survived"},
            {"id": "c", "path": "p.py", "line": 3, "risk": "low", "snippet": "z", "status": "timeout"},
            {"id": "d", "path": "p.py", "line": 4, "risk": "low", "snippet": "w", "status": "error"},
            {"id": "e", "path": "q.toml", "line": 1, "risk": "low", "snippet": "", "status": "skipped"}]
    s = gs.summarize(rows, 6, ["f"])
    assert s["gate_strength_pct"] == pytest.approx(66.7)
    assert s["by_risk"]["high"] == {"caught": 1, "survived": 1, "strength_pct": 50.0}
    assert s["by_risk"]["medium"]["strength_pct"] is None
    assert [w["id"] for w in s["weak_high_risk"]] == ["b"]
    assert s["totals"]["not_selected"] == 1 and s["totals"]["n_mutated"] == 4
    assert gs.summarize([], 0, [])["gate_strength_pct"] is None


def test_cli_end_to_end_never_touches_original(tmp_path, capsys):
    repo = _repo(tmp_path)
    before = _digest(repo)
    run = _run_dir(tmp_path, repo)
    rc, out = _cli(capsys, "--run", str(run), "--timeout", "60", "--workdir", str(tmp_path / "work"))
    assert rc == 1  # a high-risk mutant survived
    status = {r["id"]: r["status"] for r in out["sites"]}
    assert status["pkg/core.py#5"] == "caught"
    assert status["pkg/core.py#9"] == "survived"
    assert status["pkg/core.py#1"] == "caught"
    assert status["pyproject.toml#3"] == "skipped"
    assert out["gate_strength_pct"] == pytest.approx(66.7)
    assert [w["id"] for w in out["weak_high_risk"]] == ["pkg/core.py#9"]
    assert out["baseline"]["passed"] is True
    caught = next(r for r in out["sites"] if r["id"] == "pkg/core.py#5")
    assert caught["tests"]["failures"] and RAISE_TEXT in caught["mutant"]["diff"]
    assert _digest(repo) == before
    assert not any((tmp_path / "work").iterdir())  # temp copy removed


def test_cli_red_baseline_counts_only_new_failures(tmp_path, capsys):
    tests = TESTS + "\n\ndef test_broken():\n    assert False\n"
    repo = _repo(tmp_path, tests)
    run = _run_dir(tmp_path, repo, [SITES[0], SITES[1]])
    rc, out = _cli(capsys, "--run", str(run), "--workdir", str(tmp_path / "work"), "--fail-under", "40")
    assert out["baseline"]["passed"] is False and out["baseline"]["n_failing"] == 1
    assert {r["id"]: r["status"] for r in out["sites"]} == {"pkg/core.py#5": "caught", "pkg/core.py#9": "survived"}
    assert any("baseline is red" in w for w in out["warnings"])
    assert rc == 1


def test_cli_dry_run_spec_mode_and_markdown(tmp_path, capsys):
    repo = _repo(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"id": "json-swap", "title": "t", "description": "d",
                                "source_api": ["json.dumps", "json.loads"], "target_api": ["x.a", "x.b"]}))
    rc, out = _cli(capsys, "--spec", str(spec), "--repo", str(repo), "--dry-run")
    assert rc == 0 and out["dry_run"] is True and out["baseline"] is None
    assert {r["status"] for r in out["sites"]} == {"planned"}
    assert {r["line"] for r in out["sites"]} == {1, 5, 9}
    md = tmp_path / "gate.md"
    rc, out = _cli(capsys, "--spec", str(spec), "--repo", str(repo), "--dry-run", "--format", "markdown",
                   "--out", str(md))
    assert rc == 0 and out["out"] == str(md)
    assert md.read_text().startswith("# Test gate strength: n/a")


@pytest.mark.parametrize("argv", [
    ["--run", "does/not/exist"],
    ["--spec", "specs/requests-to-httpx.json"],          # --spec needs --repo
    ["--run", "{run}", "--max-sites", "0"],
    ["--run", "{run}", "--tests=--co"],
])
def test_cli_bad_input_exit_2(tmp_path, capsys, argv):
    repo = _repo(tmp_path)
    run = _run_dir(tmp_path, repo)
    rc = main(["gate-strength", "--offline", *[a.replace("{run}", str(run)) for a in argv]])
    assert rc == 2
    assert "error" in capsys.readouterr().err


def test_cli_no_tests_collected_is_unusable_baseline(tmp_path, capsys):
    repo = _repo(tmp_path, tests="")
    run = _run_dir(tmp_path, repo, [SITES[0]])
    rc = main(["gate-strength", "--offline", "--set", f"act.test_command={TEST_CMD}", "--run", str(run),
               "--workdir", str(tmp_path / "work")])
    assert rc == 2
    assert "collected no tests" in capsys.readouterr().err
