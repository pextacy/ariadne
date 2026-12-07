"""Helpers shared by several test modules (not collected: the name does not start with test_)."""
from __future__ import annotations

import json
import sys
import textwrap
import types
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.core.config import load_config


def run_cli_text(capsys, *argv: str) -> tuple[int, str]:
    rc = main(list(argv))
    return rc, capsys.readouterr().out


def run_cli_json(argv: list[str], capsys) -> tuple[int, dict]:
    rc = main(argv)
    return rc, json.loads(capsys.readouterr().out)


def write_file(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def run_cli_json_rc(capsys, argv: list[str], rc: int = 0) -> dict:
    assert main(argv) == rc
    return json.loads(capsys.readouterr().out)


def make_repo_dir(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return repo


def make_repo_files(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path


def batch_ids(doc: dict) -> list[str]:
    return [b["id"] for b in doc["batches"]]


def index_cfg(tmp_path: Path) -> dict:
    cfg = load_config(None)
    cfg["index"]["cache_dir"] = str(tmp_path / "idx")
    return cfg


def dedent(text: str) -> str:
    return textwrap.dedent(text).strip("\n")


def make_package_repo(root: Path, files: dict[str, str]) -> Path:
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(body).lstrip("\n"))
        (path.parent / "__init__.py").touch()
    return root


def planned_texts(run_dir: Path, repo: Path) -> dict[str, str]:
    by_path: dict[str, list[dict[str, Any]]] = {}
    for batch in json.loads((run_dir / "plan.json").read_text())["batches"]:
        for edit in batch["edits"]:
            by_path.setdefault(edit["path"], []).append(edit)
    out: dict[str, str] = {}
    for rel, edits in by_path.items():
        lines = (repo / rel).read_text().split("\n")
        for e in sorted(edits, key=lambda e: e["start_line"], reverse=True):
            assert "\n".join(lines[e["start_line"] - 1 : e["end_line"]]) == e["old_text"]
            lines[e["start_line"] - 1 : e["end_line"]] = e["new_text"].split("\n")
        out[rel] = "\n".join(lines)
    return out


def exec_module_isolated(text: str, monkeypatch: pytest.MonkeyPatch, name: str) -> dict[str, Any]:
    mod = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, mod)
    exec(compile(text, f"<planned {name}>", "exec", dont_inherit=True), mod.__dict__)  # noqa: S102 - our own fixture code
    return mod.__dict__


def sites_by_line(run_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    return {(s["path"], s["line"]): s for s in json.loads((run_dir / "sites.json").read_text())}


def exec_module(text: str, monkeypatch: pytest.MonkeyPatch, name: str) -> dict[str, Any]:
    mod = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, mod)
    exec(compile(text, f"<planned {name}>", "exec"), mod.__dict__)  # noqa: S102 - our own fixture code
    return mod.__dict__


T0 = 1796338187.0


def make_run(root: Path, name: str = "run-a", *, dry_run: bool = False, spec_id: str = "a-to-b",
             title: str = "Migrate a to b", description: str = "Replace a with b. Everything else stays.",
             recall: float | None = 0.9, precision: float | None = 0.8, blocked: int = 0, finished: bool = True,
             summary: bool = True, extra_reason: str = "", repo: str = "/Users/someone/src/target") -> Path:
    """A small but complete run directory: 4 sites, 3 batches (kept, rolled back, skipped)."""
    run = root / name
    run.mkdir(parents=True)
    st = (lambda s: "pending") if dry_run else (lambda s: s)
    sites = [
        {"id": "m.py::f::1#3", "path": "m.py", "line": 3, "risk": "low", "risk_score": 0.2, "tags": ["pure-refactor"],
         "status": st("applied"), "skip_reason": ""},
        {"id": "m.py::g::5#7", "path": "m.py", "line": 7, "risk": "medium", "risk_score": 0.5, "tags": ["touches-io"],
         "status": st("rolled_back"), "skip_reason": "tests failed after batch: new failures: t::x" + extra_reason},
        {"id": "n.py::h::1#2", "path": "n.py", "line": 2, "risk": "high", "risk_score": 0.9, "tags": ["touches-auth"],
         "status": st("skipped"), "skip_reason": "type follows value: 2 call sites still use a (n.py:9)"},
        {"id": "n.py::k::1#9", "path": "n.py", "line": 9, "risk": "high", "risk_score": 0.8, "tags": [],
         "status": st("skipped"), "skip_reason": "type follows value: 1 call site still uses a (n.py:2)"},
    ]
    gate = {"passed": True, "summary": "12 passed, 1 skipped in 0.5s", "gate": "green"}
    batches = [
        {"id": "b01", "risk": "low", "site_ids": [sites[0]["id"]], "status": "pending" if dry_run else "kept",
         "test_result": {} if dry_run else gate, "edits": []},
        {"id": "b02", "risk": "medium", "site_ids": [sites[1]["id"]], "status": "pending" if dry_run else "rolled_back",
         "edits": []},
        {"id": "b03", "risk": "high", "site_ids": [s["id"] for s in sites[2:]],
         "status": "pending" if dry_run else "skipped", "edits": []},
    ]
    spec = {"id": spec_id, "title": title, "description": description, "source_api": ["a.get", "a.Session"],
            "target_api": ["b.get", "b.Client"]}
    (run / "plan.json").write_text(json.dumps({"spec": spec, "batches": batches, "planner": "offline-rules"}))
    (run / "sites.json").write_text(json.dumps(sites))
    ev_eval: dict = {}
    if recall is not None:
        ev_eval = {"sites": {"recall": recall, "precision": precision},
                   "retrieval": {"recall": 1.0, "precision": 0.5}}
    (run / "eval.json").write_text(json.dumps(ev_eval))
    events = [{"ts": T0, "event": "pipeline.start", "repo": repo, "spec": spec_id, "dry_run": dry_run,
               "run_dir": str(run)},
              {"ts": T0, "event": "sie.mode", "mode": "offline"},
              {"ts": T0 + 0.1, "event": "pipeline.stage.start", "stage": "index"},
              {"ts": T0 + 0.2, "event": "sie.encode", "mode": "offline", "n": 4, "ms": 3.5, "kinds": ["dense"]},
              {"ts": T0 + 1.1, "event": "pipeline.stage", "stage": "index", "seconds": 1.0, "ok": True,
               "n_chunks": 10}]
    if not dry_run:
        events += [{"ts": T0 + 1.2, "event": "pipeline.stage.start", "stage": "act"},
                   {"ts": T0 + 1.3, "event": "guard.decision", "kind": "command", "allowed": True,
                    "subject": "git checkout -b x", "reasons": ["allow-list"]}]
        events += [{"ts": T0 + 1.31 + i / 100, "event": "guard.decision", "kind": "command", "allowed": False,
                    "subject": "git push origin main", "reasons": ["deny"]} for i in range(blocked)]
        events += [{"ts": T0 + 1.4, "event": "act.tests", "passed": True, "summary": "12 passed", "duration_s": 0.5},
                   {"ts": T0 + 2.0, "event": "act.batch.start", "batch": "b01", "risk": "low", "n_sites": 1},
                   {"ts": T0 + 2.5, "event": "act.tests", "passed": True, "summary": "12 passed", "duration_s": 0.4},
                   {"ts": T0 + 2.6, "event": "act.batch.kept", "batch": "b01", "gate": "green"},
                   {"ts": T0 + 3.0, "event": "act.batch.start", "batch": "b02", "risk": "medium", "n_sites": 1},
                   {"ts": T0 + 3.5, "event": "act.tests", "passed": False, "summary": "1 failed, 11 passed",
                    "duration_s": 0.4},
                   {"ts": T0 + 3.6, "event": "act.batch.rolled_back", "batch": "b02",
                    "reason": f"tests failed after batch: new failures: t::x {extra_reason}"},
                   {"ts": T0 + 3.7, "event": "act.batch.start", "batch": "b03", "risk": "high", "n_sites": 2},
                   {"ts": T0 + 3.7, "event": "act.batch.skipped", "batch": "b03", "reason": "no edits"},
                   {"ts": T0 + 4.0, "event": "pipeline.stage", "stage": "act", "seconds": 2.8, "ok": True}]
    if finished:
        events.append({"ts": T0 + 4.1, "event": "pipeline.done", "total_s": 4.1, "ok": True, "dry_run": dry_run})
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    if summary:
        s = {"spec": spec_id, "repo": repo, "run_dir": str(run), "dry_run": dry_run, "sie_mode": "offline",
             "planner": "offline-rules", "n_candidates": 6, "total_s": 4.1,
             "timings": {"index": 1.0} if dry_run else {"index": 1.0, "act": 2.8},
             "branch": "ariadne/a-to-b-1"}
        if recall is not None:
            s["eval"] = {"sites": {"recall": recall, "precision": precision}}
        (run / "summary.json").write_text(json.dumps(s))
    return run


SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d", "source_api": ["requests"],
        "target_api": ["httpx"], "rules": [], "queries": []}


def _edit(path, line, old, new, sites, end=None):
    return {"path": path, "start_line": line, "end_line": end or line, "old_text": old, "new_text": new,
            "site_ids": sites, "rationale": "r"}


def _batch(bid, risk, sites, edits, status="pending", passed=None):
    return {"id": bid, "risk": risk, "site_ids": sites, "edits": edits, "status": status,
            "test_result": {} if passed is None else {"passed": passed}, "notes": ""}


S_DEP, S_IMP, S_GET = "setup.cfg::deps::1#2", "pkg/client.py::<module>::1#1", "pkg/client.py::fetch::4#5"


S_UTIL, S_U2, S_U3 = "pkg/util.py::<module>::1#3", "pkg/util.py::g::9#10", "pkg/util.py::g::9#12"


S_T1, S_T2 = "tests/test_client.py::t::1#2", "tests/test_client.py::t::1#4"


def make_plan():
    return {"spec": dict(SPEC), "planner": "offline-rules", "notes": "base notes", "batches": [
        _batch("b01", "low", [S_DEP], [_edit("setup.cfg", 2, '    "requests",', '    "requests",\n    "httpx",', [S_DEP])],
               "kept", True),
        _batch("b02", "medium", [S_IMP, S_GET, S_UTIL], [
            _edit("pkg/client.py", 1, "import requests", "import httpx", [S_IMP]),
            _edit("pkg/client.py", 5, "    return requests.get(u)", "    return httpx.get(u)", [S_GET]),
            _edit("pkg/util.py", 3, "import requests", "import httpx", [S_UTIL])], "rolled_back", False),
        _batch("b03", "low", [S_U2, S_U3], [_edit("pkg/util.py", 10, "x = requests.get", "x = httpx.get", [S_U2])]),
        _batch("b04", "high", [S_T1], [], "skipped"),
        _batch("b05", "medium", [S_T2], [_edit("tests/test_client.py", 4, "requests.get()", "httpx.get()", [S_T2])]),
    ]}


def make_sites():
    def site(sid, risk, tags):
        path, line = sid.split("::")[0], int(sid.rsplit("#", 1)[1])
        return {"id": sid, "chunk_id": sid.split("#")[0], "path": path, "line": line, "snippet": "", "risk": risk,
                "tags": tags, "status": "pending"}
    return [site(S_DEP, "low", ["pure-refactor"]), site(S_IMP, "low", ["pure-refactor"]),
            site(S_GET, "medium", ["touches-io"]), site(S_UTIL, "medium", ["touches-io"]),
            site(S_U2, "high", ["touches-auth"]), site(S_U3, "low", []), site(S_T1, "high", ["touches-tests"]),
            site(S_T2, "medium", ["touches-tests", "touches-auth"])]


def write_run(root, plan=None, sites=True, run_markers=True):
    run = root / "run"
    run.mkdir(parents=True)
    (run / "plan.json").write_text(json.dumps(plan or make_plan()))
    if sites:
        (run / "sites.json").write_text(json.dumps(make_sites()))
    if run_markers:
        (run / "events.jsonl").write_text("")
    return run


def load_like_apply(path):
    from ariadne.features.apply_plan import load_plan
    return load_plan(path)


def sites_by_id() -> dict:
    return {s["id"]: s for s in make_sites()}
