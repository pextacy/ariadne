"""Tests for ariadne.features.bench (``ariadne bench``). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import bench
from ariadne.features._bench_render import aggregate, f1, rank_rows, render_markdown

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"

SPEC = {
    "id": "requests-to-httpx",
    "title": "requests to httpx",
    "description": "Replace requests with httpx.",
    "source_api": ["requests.get", "requests.post", "requests.Session"],
    "target_api": ["httpx.get", "httpx.post", "httpx.Client"],
}


def make_repo(root: Path, name: str = "tiny") -> Path:
    repo = root / name
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "api.py").write_text(
        "import requests\n\n\n"
        "def fetch(url):\n"
        "    return requests.get(url, timeout=5)\n\n\n"
        "def send(url, data):\n"
        "    s = requests.Session()\n"
        "    return s.post(url, json=data)\n"
    )
    (repo / "pkg" / "util.py").write_text("def add(a, b):\n    return a + b\n")
    return repo


def write_spec(root: Path, data: dict[str, Any] | None = None, name: str = "spec.json") -> Path:
    p = root / name
    p.write_text(json.dumps(data or SPEC))
    return p


def write_matrix(root: Path, entries: Any) -> Path:
    p = root / "matrix.json"
    p.write_text(json.dumps(entries))
    return p


@pytest.fixture()
def setup(tmp_path: Path) -> dict[str, Path]:
    repo = make_repo(tmp_path)
    spec = write_spec(tmp_path)
    return {"root": tmp_path, "repo": repo, "spec": spec, "out": tmp_path / "out"}


def run_cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any]]:
    code = main(["bench", *argv])
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else {}


def test_run_matrix_happy_path_writes_leaderboard(setup: dict[str, Path]) -> None:
    matrix = write_matrix(setup["root"], [{"repo": "tiny", "spec": "spec.json", "label": "tiny/httpx"}])
    board = bench.run_matrix(matrix, {}, setup["out"])
    (row,) = board["leaderboard"]
    assert row["status"] == "ok" and row["rank"] == 1 and row["label"] == "tiny/httpx"
    assert row["n_truth"] >= 2 and row["n_sites"] >= 2
    assert row["sites_recall"] == 1.0 and row["retrieval_recall"] == 1.0
    assert row["sites_f1"] == f1(row["sites_recall"], row["sites_precision"])
    assert set(row["timings"]) == {"index", "search", "extract", "eval"}
    assert (setup["out"] / "leaderboard.json").is_file()
    md = (setup["out"] / "leaderboard.md").read_text()
    assert "| 1 | tiny/httpx | requests-to-httpx | ok |" in md
    detail = json.loads(Path(row["detail"]).read_text())
    assert "sites" in detail["eval"] and detail["sie_mode"] == "offline"
    # index cache lives under --out, never in runs/
    assert (setup["out"] / ".index").is_dir()


def test_failing_entry_is_recorded_and_run_continues(setup: dict[str, Path]) -> None:
    matrix = write_matrix(setup["root"], [
        {"repo": "missing-repo", "spec": "spec.json", "label": "bad"},
        {"repo": "tiny", "spec": "nope.json", "label": "nospec"},
        {"repo": "tiny", "spec": "spec.json", "label": "good"},
    ])
    board = bench.run_matrix(matrix, {}, setup["out"])
    by_label = {r["label"]: r for r in board["leaderboard"]}
    assert by_label["good"]["status"] == "ok" and by_label["good"]["rank"] == 1
    assert by_label["bad"]["status"] == "error" and "not a directory" in by_label["bad"]["error"]
    assert by_label["nospec"]["status"] == "error" and "spec file not found" in by_label["nospec"]["error"]
    assert board["leaderboard"][0]["label"] == "good"  # errors sink to the bottom
    assert board["aggregate"]["n_failed"] == 2 and board["aggregate"]["n_ok"] == 1
    assert "## Failures" in (setup["out"] / "leaderboard.md").read_text()


def test_defaults_labels_duplicates_and_queries(setup: dict[str, Path]) -> None:
    matrix = write_matrix(setup["root"], {
        "defaults": {"spec": "spec.json"},
        "entries": [{"repo": "tiny"}, {"repo": "tiny", "queries": ["requests get call"]}],
    })
    board = bench.run_matrix(matrix, {}, setup["out"])
    labels = sorted(r["label"] for r in board["leaderboard"])
    assert labels == ["tiny/spec", "tiny/spec#2"]
    by_label = {r["label"]: r for r in board["leaderboard"]}
    assert by_label["tiny/spec#2"]["n_queries"] == 1
    assert all(r["status"] == "ok" for r in board["leaderboard"])


def test_entry_overrides_and_unknown_keys(setup: dict[str, Path]) -> None:
    matrix = write_matrix(setup["root"], [
        {"repo": "tiny", "spec": "spec.json", "label": "badset", "set": "nope"},
        {"repo": "tiny", "spec": "spec.json", "label": "typo", "rpeo": "x"},
        {"repo": "tiny", "spec": "spec.json", "label": "ok", "set": ["search.rerank_threshold=0.0"]},
    ])
    board = bench.run_matrix(matrix, {}, setup["out"])
    by_label = {r["label"]: r for r in board["leaderboard"]}
    assert "'set' must be a list" in by_label["badset"]["error"]
    assert "unknown entry key" in by_label["typo"]["error"]
    assert by_label["ok"]["status"] == "ok"


def test_only_filter_and_repeat(setup: dict[str, Path]) -> None:
    matrix = write_matrix(setup["root"], [{"repo": "tiny", "spec": "spec.json", "label": "a"},
                                          {"repo": "missing", "spec": "spec.json", "label": "b"}])
    board = bench.run_matrix(matrix, {}, setup["out"], only=["a"], repeat=2)
    assert [r["label"] for r in board["leaderboard"]] == ["a"]
    detail = json.loads(Path(board["leaderboard"][0]["detail"]).read_text())
    assert len(detail["total_s_runs"]) == 2
    with pytest.raises(ValueError, match="matched no entry"):
        bench.run_matrix(matrix, {}, setup["out"], only=["zzz"])
    with pytest.raises(ValueError, match="repeat"):
        bench.run_matrix(matrix, {}, setup["out"], repeat=0)


@pytest.mark.parametrize("content, match", [
    ("not json", "not valid JSON"),
    ("[]", "non-empty list"),
    ('{"entries": {}}', "non-empty list"),
    ('{"entries": [{}], "defaults": []}', "'defaults' must be an object"),
])
def test_load_matrix_rejects_bad_files(tmp_path: Path, content: str, match: str) -> None:
    p = tmp_path / "m.json"
    p.write_text(content)
    with pytest.raises(ValueError, match=match):
        bench.load_matrix(p)
    with pytest.raises(ValueError, match="not found"):
        bench.load_matrix(tmp_path / "absent.json")


def test_rank_rows_sorting_and_rendering() -> None:
    rows = [
        {"label": "slow", "status": "ok", "sites_f1": 0.9, "retrieval_recall": 1.0, "total_s": 5.0},
        {"label": "err|pipe", "status": "error", "error": f"boom {FAKE_KEY}"},
        {"label": "best", "status": "ok", "sites_f1": 1.0, "retrieval_recall": 1.0, "total_s": 9.0},
        {"label": "fast", "status": "ok", "sites_f1": 0.5, "retrieval_recall": 0.5, "total_s": 0.1},
    ]
    assert [r["label"] for r in rank_rows(rows)] == ["best", "slow", "fast", "err|pipe"]
    by_time = rank_rows(rows, "total_s")
    assert [(r["label"], r["rank"]) for r in by_time] == [("fast", 1), ("slow", 2), ("best", 3), ("err|pipe", None)]
    with pytest.raises(ValueError):
        rank_rows(rows, "bogus")
    agg = aggregate(rows)
    assert agg["n_ok"] == 3 and agg["mean_sites_f1"] == 0.8
    md = render_markdown({"leaderboard": rank_rows(rows), "aggregate": agg, "matrix": "m.json",
                          "generated_at": "now", "mode": "offline", "sort_by": "sites_f1",
                          "gate": {"violations": ["x: sites_recall 0.5 < 0.9"]}})
    assert "err\\|pipe" in md and "## Threshold violations" in md
    assert f1(None, 1.0) is None and f1(0.0, 0.0) == 0.0 and f1(1.0, 0.5) == 0.6667


def test_error_text_is_redacted() -> None:
    text = bench._error_text(RuntimeError(f"auth failed with {FAKE_KEY}"))
    assert FAKE_KEY not in text and text.startswith("RuntimeError:")


def test_cli_ok_exit_zero(setup: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    matrix = write_matrix(setup["root"], [{"repo": str(setup["repo"]), "spec": str(setup["spec"]), "label": "t"}])
    code, out = run_cli(capsys, "--matrix", str(matrix), "--out", str(setup["out"]),
                        "--min-sites-recall", "0.9")
    assert code == 0
    assert out["aggregate"]["n_ok"] == 1 and out["leaderboard"][0]["label"] == "t"
    assert out["gate"]["violations"] == []
    assert Path(out["artifacts"]["markdown"]).is_file()


def test_cli_failure_and_threshold_exit_one(setup: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    matrix = write_matrix(setup["root"], [{"repo": "missing", "spec": "spec.json", "label": "x"}])
    code, out = run_cli(capsys, "--matrix", str(matrix), "--out", str(setup["out"]))
    assert code == 1 and out["aggregate"]["n_failed"] == 1

    other = write_spec(setup["root"], {**SPEC, "id": "nothing-here", "source_api": ["zzzmod.call"]}, "none.json")
    matrix = write_matrix(setup["root"], [{"repo": "tiny", "spec": str(other), "label": "y"}])
    # a spec with no usages has empty ground truth: recall is 1.0, so even a 1.0 floor passes
    code, out = run_cli(capsys, "--matrix", str(matrix), "--out", str(setup["out"] / "b"),
                        "--min-sites-recall", "1.0", "--sort-by", "total_s")
    assert code == 0 and out["sort_by"] == "total_s"


def test_cli_bad_input_exit_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["bench", "--matrix", str(tmp_path / "absent.json"), "--out", str(tmp_path / "o")])
    assert code == 2
    assert "matrix file not found" in capsys.readouterr().err
    m = write_matrix(tmp_path, [{"repo": "r", "spec": "s"}])
    assert main(["bench", "--matrix", str(m), "--out", str(tmp_path / "o"), "--min-sites-recall", "2"]) == 2
    # --repeat 0 is an error, not silently replaced by the default
    assert main(["bench", "--matrix", str(m), "--out", str(tmp_path / "o"), "--repeat", "0"]) == 2
    assert "repeat" in capsys.readouterr().err


def test_unique_label_never_collides_with_an_explicit_suffix() -> None:
    seen: dict[str, int] = {}
    labels = [bench._unique_label(x, seen) for x in ("a", "a", "a#2", "a")]
    assert labels == ["a", "a#2", "a#2#2", "a#3"] and len(set(labels)) == 4


def test_gate_flags_low_recall() -> None:
    rows = [{"label": "a", "status": "ok", "sites_recall": 0.5, "retrieval_recall": 1.0},
            {"label": "b", "status": "error"}]
    gate = bench._gate(rows, {"sites_recall": 0.9, "retrieval_recall": None})
    assert gate["thresholds"] == {"sites_recall": 0.9}
    assert gate["violations"] == ["a: sites_recall 0.5 < 0.9"]


def test_feature_registered(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert any(f["name"] == "bench" and f["commands"] == ["bench"] for f in cat["features"])
    assert "bench" not in cat["errors"]
