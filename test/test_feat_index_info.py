"""Tests for ``ariadne index-info`` (ariadne/features/index_info.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.core.config import load_config
from ariadne.features import _index_info_store as st
from ariadne.features import index_info as ii


def _cfg(cache: Path) -> dict[str, Any]:
    cfg = load_config()
    cfg.setdefault("index", {})["cache_dir"] = str(cache)
    return cfg


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "proj"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "client.py").write_text(
        "import requests\n\n\nclass Client:\n    def get(self, url):\n        return requests.get(url)\n\n"
        "    def post(self, url, data):\n        return requests.post(url, data=data)\n\n\n"
        "def helper():\n    return 1\n")
    (repo / "pyproject.toml").write_text("[project]\nname = 'proj'\n\n[tool.pytest.ini_options]\naddopts = '-q'\n")
    return repo


def _build(repo: Path, cache: Path) -> Path:
    from ariadne.core.log import EventLog
    from ariadne.core.sie import SIE
    from ariadne.pipeline import build_index, index_dir

    cfg = _cfg(cache)
    log = EventLog(None)
    sie = SIE(cfg, log, mode="offline")
    try:
        build_index(repo, cfg, sie, log)
    finally:
        sie.close()
    return index_dir(repo, cfg)


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any]:
    code = main(["index-info", *argv])
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else None


@pytest.fixture()
def built(tmp_path: Path) -> tuple[Path, Path, Path]:
    cache = tmp_path / "cache"
    repo = _repo(tmp_path)
    return repo, cache, _build(repo, cache)


def test_info_reports_stats_signature_and_fresh_cache(built, capsys) -> None:
    repo, cache, d = built
    code, out = _run(capsys, "--repo", str(repo), "--cache-root", str(cache), "--check", "--top", "2")
    assert code == 0
    assert out["cache_dir"] == str(d.resolve())
    assert out["status"] == "ok" and out["problems"] == []
    assert out["signature"]["mode"] == "offline"
    assert out["reusable_by"] == {"offline": True, "live": False}
    assert out["dense_shape"] == [out["stats"]["n_chunks"], out["dim"]]
    assert out["stats"]["by_kind"]["method"] == 2
    assert "toml" in out["stats"]["by_language"]
    assert len(out["stats"]["largest_chunks"]) == 2
    assert set(out["disk"]["files"]) == {"manifest.json", "chunks.json", "dense.npy", "sparse.json"}
    assert out["stale"]["checked"] and not out["stale"]["is_stale"]


def test_staleness_detects_changed_added_removed(built, capsys) -> None:
    repo, cache, _ = built
    (repo / "pkg" / "client.py").write_text("def helper():\n    return 2\n")
    (repo / "pkg" / "new.py").write_text("def fresh():\n    pass\n")
    (repo / "pyproject.toml").unlink()
    code, out = _run(capsys, "--repo", str(repo), "--cache-root", str(cache), "--check")
    assert code == 1
    stale = out["stale"]
    assert out["status"] == "stale" and stale["is_stale"]
    assert stale["changed"] == ["pkg/client.py"]
    assert stale["added"] == ["pkg/new.py"]
    assert stale["removed"] == ["pyproject.toml"]


def test_no_stale_skips_rechunking(built, capsys) -> None:
    repo, cache, _ = built
    (repo / "pkg" / "new.py").write_text("x = 1\n")
    code, out = _run(capsys, "--repo", str(repo), "--cache-root", str(cache), "--no-stale", "--check")
    assert code == 0 and out["stale"] == {"checked": False}


def test_missing_cache_and_check(tmp_path: Path, capsys) -> None:
    repo = _repo(tmp_path)
    code, out = _run(capsys, "--repo", str(repo), "--cache-root", str(tmp_path / "none"))
    assert code == 0 and out["status"] == "missing" and out["exists"] is False
    code, _ = _run(capsys, "--repo", str(repo), "--cache-root", str(tmp_path / "none"), "--check")
    assert code == 1


def test_broken_store_reports_problems(built, capsys) -> None:
    repo, cache, d = built
    manifest = json.loads((d / "manifest.json").read_text())
    manifest["n_chunks"] = 999
    manifest["dim"] = 7
    (d / "manifest.json").write_text(json.dumps(manifest))
    (d / "sparse.json").unlink()
    code, out = _run(capsys, "--name", d.name, "--cache-root", str(cache), "--check")
    assert code == 1 and out["status"] == "broken"
    text = " ".join(out["problems"])
    assert "n_chunks=999" in text and "dim=7" in text and "sparse.json missing" in text
    assert out["stale"] == {"checked": False}


def test_corrupt_manifest_does_not_crash(built) -> None:
    _, _, d = built
    (d / "manifest.json").write_text("{not json")
    report = ii.inspect(d, load_config(), repo=None, top=3, max_paths=5)
    assert report["status"] == "broken"
    assert report["signature"] is None and report["reusable_by"] is None
    assert any("manifest.json unreadable" in p for p in report["problems"])


def test_list_shows_caches_sizes_and_broken(built, capsys) -> None:
    _, cache, d = built
    (cache / "half-built").mkdir()
    (cache / "half-built" / "chunks.json").write_text("[]")
    (cache / "README.txt").write_text("stray")
    code, out = _run(capsys, "--list", "--cache-root", str(cache))
    assert code == 0
    assert out["n_caches"] == 2 and out["n_broken"] == 1
    by_name = {r["name"]: r for r in out["caches"]}
    assert by_name[d.name]["status"] == "ok" and by_name[d.name]["bytes"] > 0
    assert by_name["half-built"]["status"] == "broken"
    assert out["total_bytes"] == sum(r["bytes"] for r in out["caches"])
    assert out["stray_entries"] == ["README.txt"]


def test_list_missing_root(tmp_path: Path, capsys) -> None:
    code, out = _run(capsys, "--list", "--cache-root", str(tmp_path / "nope"))
    assert code == 0 and out["exists"] is False and out["caches"] == []


def test_clear_dry_run_then_yes(built, capsys) -> None:
    repo, cache, d = built
    code, out = _run(capsys, "--clear", "--repo", str(repo), "--cache-root", str(cache))
    assert code == 0 and out["dry_run"] and not out["deleted"] and d.is_dir()
    assert out["bytes"] > 0 and "manifest.json" in out["files"]
    code, out = _run(capsys, "--clear", "--repo", str(repo), "--cache-root", str(cache), "--yes")
    assert code == 0 and out["deleted"] and not d.exists()
    assert cache.is_dir()  # only the one cache dir goes
    code, out = _run(capsys, "--clear", "--repo", str(repo), "--cache-root", str(cache), "--yes")
    assert code == 0 and out["exists"] is False and not out["deleted"]


def test_clear_refuses_non_store_dirs(tmp_path: Path, capsys) -> None:
    cache = tmp_path / "cache"
    other = cache / "something"
    other.mkdir(parents=True)
    (other / "manifest.json").write_text("{}")
    (other / "precious.py").write_text("keep me")
    code = main(["index-info", "--clear", "--name", "something", "--cache-root", str(cache), "--yes"])
    assert code == 2 and (other / "precious.py").exists()
    assert "not a vector-store cache" in capsys.readouterr().err


def test_clear_refuses_symlink_and_bad_names(tmp_path: Path, capsys) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manifest.json").write_text("{}")
    (cache / "link").symlink_to(outside)
    assert _run(capsys, "--clear", "--name", "link", "--cache-root", str(cache), "--yes")[0] == 2
    assert (outside / "manifest.json").exists()
    for bad in ("..", "a/b", ""):
        assert _run(capsys, "--clear", "--name", bad, "--cache-root", str(cache), "--yes")[0] == 2
    with pytest.raises(ValueError, match="direct child"):
        ii.plan_clear(cache.resolve(), cache.resolve())


def test_bad_argument_combinations(tmp_path: Path, capsys) -> None:
    root = str(tmp_path / "c")
    assert _run(capsys, "--cache-root", root)[0] == 2
    assert _run(capsys, "--list", "--clear", "--cache-root", root)[0] == 2
    assert _run(capsys, "--clear", "--cache-root", root)[0] == 2
    assert _run(capsys, "--repo", str(tmp_path / "missing"), "--cache-root", root)[0] == 2
    with pytest.raises(SystemExit):
        main(["index-info", "--list", "--top", "0"])


def test_paths_are_redacted() -> None:
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    stats = ii._redact_stats(st.chunk_stats(
        [{"id": f"{secret}.py::f::1", "path": f"{secret}.py", "symbol": "f", "kind": "function",
          "language": "python", "start_line": 1, "end_line": 2, "text": "def f(): pass"}], top=5))
    assert secret not in json.dumps(stats)


def test_helpers_human_size_and_cache_root(tmp_path: Path) -> None:
    assert st.human_size(10) == "10 B"
    assert st.human_size(1536) == "1.5 KiB"
    assert st.human_size(3 * 1024 ** 3) == "3.0 GiB"
    assert st.iso_time("x") is None and st.iso_time(0).startswith("1970-01-01")
    assert ii.cache_root(_cfg(tmp_path / "idx")) == (tmp_path / "idx").resolve()
    assert ii.cache_root({}, tmp_path) == tmp_path.resolve()
    stats = st.chunk_stats([], top=3)
    assert stats["n_chunks"] == 0 and stats["chars"]["max"] == 0


def test_feature_is_registered(capsys) -> None:
    assert main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert "index_info" not in cat["errors"]
    assert any(f["name"] == "index-info" for f in cat["features"])


def test_malformed_manifest_file_hashes_is_a_problem_not_a_crash() -> None:
    problems: list[str] = []
    manifest = {"n_chunks": 1, "file_hashes": ["a.py"]}
    st.consistency(manifest, [{"id": "c1", "path": "a.py"}], None, problems)
    assert any("file_hashes covers 0 files" in p for p in problems)
    assert st.file_hashes(manifest) == {} and st.human_size(1536) == "1.5 KiB" and st.human_size(5) == "5 B"
