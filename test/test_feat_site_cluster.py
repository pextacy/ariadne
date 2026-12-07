"""Tests for the cluster feature (ariadne/features/site_cluster.py); offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import site_cluster as sc
from ariadne.features._site_cluster_shape import jaccard, normalise

SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
KNOWN = frozenset({"requests"})


def _site(n: int, snippet: str, *, path: str = "pkg/a.py", risk: str = "low", status: str = "pending") -> dict[str, Any]:
    return {"id": f"{path}::f::1#{n}", "chunk_id": f"{path}::f::1", "path": path, "line": n, "snippet": snippet,
            "facts": {"ast_api": "requests.get"}, "risk": risk, "status": status}


def _make_run(root: Path, sites: list[dict[str, Any]], batches: list[list[str]] | None = None) -> Path:
    run = root / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    if batches is not None:
        plan = {"spec": {"source_api": ["requests.get"], "target_api": ["httpx.get"]},
                "batches": [{"id": f"b{i + 1:02d}", "risk": "low", "site_ids": ids} for i, ids in enumerate(batches)]}
        (run / "plan.json").write_text(json.dumps(plan))
    return run


def _sample_sites() -> list[dict[str, Any]]:
    return [
        _site(1, "r = requests.get(url, timeout=10)", path="pkg/a.py"),
        _site(2, "resp = requests.get('https://x', timeout=5)", path="pkg/b.py", risk="medium"),
        _site(3, "    data = requests.get(u, timeout=t)", path="pkg/b.py"),
        _site(4, "import requests", path="pkg/a.py"),
        _site(5, "import requests", path="pkg/b.py"),
        _site(6, "s = requests.Session()", path="pkg/c.py", risk="high"),
    ]


def _run_cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any]]:
    rc = main(["cluster", *argv])
    return rc, json.loads(capsys.readouterr().out)


def test_literals_and_variables_are_masked_but_callee_and_keywords_kept() -> None:
    a = normalise("resp = requests.get(url, timeout=10, headers=h)", KNOWN)
    b = normalise("r2 = requests.get('https://x', headers=hh, timeout=3.5)", KNOWN)
    assert a.parsed and b.parsed
    assert a.calls[0].callee == "requests.get" and a.calls[0].n_args == 1
    assert a.calls[0].keywords == ["headers", "timeout"]          # sorted
    assert "url" not in a.key and "10" not in a.key
    assert normalise("y = requests.get('lit', timeout=n)", KNOWN).key == normalise("z = requests.get(v, timeout=2)", KNOWN).key
    assert normalise("x = requests.get(u, timeout=1, verify=False)", KNOWN).key != a.key


def test_partial_lines_are_repaired() -> None:
    assert normalise("session: Optional[requests.Session] = None,", KNOWN).key == "_: Optional[requests.Session] = _"
    assert normalise("session=requests.Session(),", KNOWN).kind == "Fragment"
    sig = normalise(") -> requests.Response:", KNOWN)
    assert sig.parsed and sig.kind == "Signature"
    exc = normalise("except requests.exceptions.Timeout as err:", KNOWN)
    assert exc.parsed and "err" not in exc.key
    assert normalise("requests.get(url,", KNOWN).calls[0].callee == "requests.get"


def test_unparseable_and_non_python_use_token_fallback() -> None:
    shape = normalise('"requests>=2.22.0",', KNOWN, python=False)
    assert not shape.parsed and shape.key == "~ _ ,"
    garbage = normalise(")))( foo bar", KNOWN)
    assert not garbage.parsed and "foo" not in garbage.key


def test_jaccard_bounds() -> None:
    assert jaccard(frozenset(), frozenset()) == 1.0
    assert jaccard(frozenset({"a"}), frozenset({"b"})) == 0.0
    assert jaccard(frozenset({"a", "b"}), frozenset({"a"})) == 0.5


def test_cluster_run_groups_and_describes(tmp_path: Path) -> None:
    run = _make_run(tmp_path, _sample_sites())
    res = sc.cluster_run(run, threshold=1.0, batch_size=5)
    assert res["n_sites"] == 6 and res["plan_comparison"] is None
    top = res["clusters"][0]
    assert top["n_sites"] == 3 and top["callees"][0]["callee"] == "requests.get"
    assert top["keywords"] == {"timeout": 3}
    assert top["risk"] == {"low": 2, "medium": 1, "high": 0} and top["worst_risk"] == "medium"
    assert {f["path"] for f in top["files"]} == {"pkg/a.py", "pkg/b.py"}
    assert sum(c["n_sites"] for c in res["clusters"]) == 6


def test_threshold_merges_near_identical_shapes(tmp_path: Path) -> None:
    sites = [_site(1, "r = requests.get(u, timeout=1)"), _site(2, "r = requests.get(u, timeout=1, verify=False)")]
    run = _make_run(tmp_path, sites)
    assert sc.cluster_run(run, threshold=1.0, batch_size=5)["n_clusters"] == 2
    merged = sc.cluster_run(run, threshold=0.6, batch_size=5)
    assert merged["n_clusters"] == 1 and len(merged["clusters"][0]["shapes"]) == 2
    assert sc.cluster_run(run, threshold=0.0, batch_size=5)["n_clusters"] == 1


def test_suggested_batches_never_split_a_cluster(tmp_path: Path) -> None:
    sites = [_site(i, f"x{i} = requests.get(u{i})") for i in range(7)] + [_site(10, "import requests"),
                                                                          _site(11, "s = requests.Session()", risk="high"),
                                                                          _site(12, "t = requests.post(u)", risk="high")]
    res = sc.cluster_run(_make_run(tmp_path, sites), threshold=1.0, batch_size=3)
    batches = res["suggested_batches"]
    seen = [sid for b in batches for sid in b["site_ids"]]
    assert sorted(seen) == sorted(s["id"] for s in sites)          # every site exactly once
    for c in res["clusters"]:
        assert sum(set(c["site_ids"]) <= set(b["site_ids"]) for b in batches) == 1
    big = next(b for b in batches if b["n_sites"] == 7)
    assert big["oversized"] and big["risk"] == "low"
    assert [b["risk"] for b in batches] == sorted((b["risk"] for b in batches), key=sc.RISK_ORDER.get)
    assert sum(b["risk"] == "high" for b in batches) == 2            # high_risk_solo


def test_plan_comparison_detects_split_clusters(tmp_path: Path) -> None:
    sites = _sample_sites()
    ids = [s["id"] for s in sites]
    run = _make_run(tmp_path, sites, batches=[ids[:2], ids[2:]])
    res = sc.cluster_run(run, threshold=1.0, batch_size=5)
    comp = res["plan_comparison"]
    assert comp["n_current_batches"] == 2 and comp["sites_not_in_plan"] == 0
    assert res["clusters"][0]["id"] in comp["split_clusters"]
    assert res["clusters"][0]["current_batches"] == ["b01", "b02"]


def test_representative_is_redacted(tmp_path: Path) -> None:
    run = _make_run(tmp_path, [_site(1, f'requests.get(u, headers={{"Authorization": "{SECRET}"}})')])
    res = sc.cluster_run(run, threshold=0.8, batch_size=5)
    assert SECRET not in json.dumps(res)


@pytest.mark.parametrize("setup,match", [
    (lambda p: p, "no sites.json"),
    (lambda p: p / "missing", "not found"),
    (lambda p: (p / "sites.json").write_text("{broken") and p, "not valid JSON"),
    (lambda p: (p / "sites.json").write_text('[{"snippet": "x"}]') and p, "'id'"),
])
def test_bad_run_dirs_raise_value_error(tmp_path: Path, setup: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        sc.cluster_run(setup(tmp_path), threshold=0.8, batch_size=5)


def test_bad_parameters_raise(tmp_path: Path) -> None:
    run = _make_run(tmp_path, _sample_sites())
    with pytest.raises(ValueError, match="threshold"):
        sc.cluster_run(run, threshold=1.5, batch_size=5)
    with pytest.raises(ValueError, match="batch-size"):
        sc.cluster_run(run, threshold=0.5, batch_size=0)


def test_empty_sites_file(tmp_path: Path) -> None:
    res = sc.cluster_run(_make_run(tmp_path, []), threshold=0.8, batch_size=5)
    assert res["n_clusters"] == 0 and res["suggested_batches"] == []


def test_cli_prints_json_and_writes_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _make_run(tmp_path, _sample_sites())
    out = tmp_path / "o" / "clusters.json"
    rc, data = _run_cli(capsys, "--run", str(run), "--threshold", "1", "--batch-size", "4",
                        "--top", "1", "--out", str(out))
    assert rc == 0 and data["batch_size"] == 4 and len(data["clusters"]) == 1
    assert data["clusters_truncated"] == data["n_clusters"] - 1 and "site_ids" not in data["clusters"][0]
    full = json.loads(out.read_text())
    assert len(full["clusters"]) == full["n_clusters"] and "site_ids" in full["clusters"][0]


def test_cli_check_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sites = _sample_sites()
    ids = [s["id"] for s in sites]
    split_run = _make_run(tmp_path, sites, batches=[ids[:2], ids[2:]])
    rc, _ = _run_cli(capsys, "--run", str(split_run), "--threshold", "1", "--check")
    assert rc == 1
    whole = tmp_path / "whole"
    whole.mkdir()
    ok_run = _make_run(whole, sites, batches=[ids])
    rc, data = _run_cli(capsys, "--run", str(ok_run), "--check")
    assert rc == 0 and data["plan_comparison"]["n_split_clusters"] == 0


def test_cli_bad_input_returns_2(tmp_path: Path) -> None:
    assert main(["cluster", "--run", str(tmp_path / "nope")]) == 2


def test_unknown_risk_sites_still_get_a_batch(tmp_path: Path) -> None:
    # Regression: a cluster whose worst risk was not low/medium/high (None, "critical") was
    # silently dropped from suggested_batches.
    sites = [_site(1, "requests.get(u)"), {**_site(2, "requests.post(u)"), "risk": None},
             {**_site(3, "x = 1"), "risk": "critical"}]
    res = sc.cluster_run(_make_run(tmp_path, sites), threshold=1.0, batch_size=5)
    batched = {sid for b in res["suggested_batches"] for sid in b["site_ids"]}
    assert batched == {s["id"] for s in sites}


def test_explicit_zero_batch_size_is_rejected(tmp_path: Path) -> None:
    # Regression: --batch-size 0 was treated as "unset" and silently fell back to the default.
    run = _make_run(tmp_path, [_site(1, "requests.get(u)")])
    assert main(["cluster", "--run", str(run), "--batch-size", "0"]) == 2
