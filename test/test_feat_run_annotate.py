"""Tests for ariadne.features.run_annotate (`ariadne annotate`). Offline, tmp_path only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import run_annotate as an

FAKE_KEY = "sk-ant-" + "api03-" + "Zq7Rk2Lm9Xv4Tp8Wc1Nb6Hd3Fs5Gj0Ya"


def _run(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"spec": "demo"}))
    return d


def test_normalise_tag() -> None:
    assert an.normalise_tag("  Demo ") == "demo"
    assert an.normalise_tag("team:infra-2") == "team:infra-2"
    for bad in ("", "-x", "has space", "a/b", "x" * 65):
        with pytest.raises(ValueError, match="invalid tag"):
            an.normalise_tag(bad)


def test_apply_changes_adds_removes_and_dedupes() -> None:
    data, changed = an.apply_changes(an.empty(), notes=["first"], tags=["B", "a", "b"], untags=[],
                                     max_chars=100, now="T1")
    assert changed and data["tags"] == ["a", "b"] and data["notes"] == [{"ts": "T1", "text": "first"}]
    data2, changed2 = an.apply_changes(data, notes=[], tags=["a"], untags=["missing"], max_chars=100)
    assert not changed2 and data2 == data
    data3, changed3 = an.apply_changes(data, notes=[], tags=[], untags=["b"], max_chars=100)
    assert changed3 and data3["tags"] == ["a"]
    with pytest.raises(ValueError, match="both added and removed"):
        an.apply_changes(data, notes=[], tags=["x"], untags=["X"], max_chars=100)


def test_notes_are_redacted_and_validated() -> None:
    data, _ = an.apply_changes(an.empty(), notes=[f"key was {FAKE_KEY} oops"], tags=[], untags=[], max_chars=500)
    assert FAKE_KEY not in data["notes"][0]["text"] and "[REDACTED]" in data["notes"][0]["text"]
    with pytest.raises(ValueError, match="empty"):
        an.apply_changes(an.empty(), notes=["   "], tags=[], untags=[], max_chars=10)
    with pytest.raises(ValueError, match="limit"):
        an.apply_changes(an.empty(), notes=["x" * 11], tags=[], untags=[], max_chars=10)


def test_save_load_roundtrip_and_corrupt_file(tmp_path: Path) -> None:
    run = _run(tmp_path, "r1")
    assert an.load(run) == an.empty()
    data, _ = an.apply_changes(an.empty(), notes=["n"], tags=["t"], untags=[], max_chars=10, now="T")
    an.save(run, data)
    assert an.load(run) == data
    assert sorted(p.name for p in run.iterdir()) == ["notes.json", "summary.json"]  # no temp files left
    (run / "notes.json").write_text("{broken")
    with pytest.raises(ValueError, match="not valid JSON"):
        an.load(run)
    (run / "notes.json").write_text(json.dumps({"tags": "oops"}))
    with pytest.raises(ValueError, match="lists"):
        an.load(run)


def test_save_refuses_symlinked_notes(tmp_path: Path) -> None:
    run = _run(tmp_path, "r1")
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    (run / "notes.json").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        an.save(run, an.empty())
    with pytest.raises(ValueError, match="not a regular file"):
        an.load(run)
    assert target.read_text() == "{}"


def test_view_reredacts_hand_edited_notes(tmp_path: Path) -> None:
    run = _run(tmp_path, "r1")
    (run / "notes.json").write_text(json.dumps({"tags": ["x"], "notes": [{"ts": "T", "text": f"tok {FAKE_KEY}"}]}))
    shown = an.view(run, an.load(run))
    assert FAKE_KEY not in json.dumps(shown) and shown["n_notes"] == 1


def test_find_tag(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    a, b, _c = _run(root, "a"), _run(root, "b"), _run(root, "c")
    an.save(a, {"version": 1, "tags": ["demo"], "notes": []})
    an.save(b, {"version": 1, "tags": ["other"], "notes": []})
    (root / "not-a-run").mkdir()
    (root / "not-a-run" / "notes.json").write_text(json.dumps({"tags": ["demo"], "notes": []}))
    found = an.find_tag(root, "DEMO")
    assert [f["run"] for f in found] == ["a"]
    with pytest.raises(OSError):
        an.find_tag(tmp_path / "missing", "demo")


def test_cli_annotate_flow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "runs"
    run = _run(root, "r1")
    assert main(["annotate", "--run", str(run), "--add-note", "first", "--add-note", "second",
                 "--tag", "demo", "--tag", "review"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["changed"] and out["tags"] == ["demo", "review"] and [n["text"] for n in out["notes"]] == ["first", "second"]
    assert main(["annotate", "--run", str(run), "--untag", "review"]) == 0
    assert json.loads(capsys.readouterr().out)["tags"] == ["demo"]
    mtime = (run / "notes.json").stat().st_mtime_ns
    assert main(["annotate", "--run", str(run), "--show"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["changed"] is False and shown["n_notes"] == 2
    assert (run / "notes.json").stat().st_mtime_ns == mtime
    assert main(["annotate", "--find-tag", "demo", "--dir", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["run"] == "r1"
    assert main(["annotate", "--find-tag", "nothing", "--dir", str(root)]) == 1


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run(tmp_path, "r1")
    assert main(["annotate", "--run", str(run)]) == 2
    assert "nothing to do" in capsys.readouterr().err
    assert main(["annotate", "--show"]) == 2
    assert main(["annotate", "--find-tag", "x", "--run", str(run)]) == 2
    assert main(["annotate", "--run", str(run), "--tag", "bad tag"]) == 2
    (tmp_path / "empty").mkdir()
    assert main(["annotate", "--run", str(tmp_path / "empty"), "--show"]) == 2
    assert not (run / "notes.json").exists()
