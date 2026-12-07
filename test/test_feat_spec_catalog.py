"""Tests for the `ariadne specs` catalog feature (list / show / validate / search)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.features import spec_catalog as sc


def _spec(spec_id: str, **over: Any) -> dict[str, Any]:
    base = {
        "id": spec_id,
        "title": f"Migrate {spec_id}",
        "description": "Replace the old client with the new client everywhere.",
        "source_api": ["old.get", "old.Session"],
        "target_api": ["new.get", "new.Client"],
        "rules": [{"scope": "line", "match": r"\bold\.get\(", "replace": "new.get(", "note": "old.get -> new.get"},
                  {"scope": "keep", "file_match": r"import zeep", "note": "zeep needs old"}],
        "queries": ["calls to old.get"],
    }
    base.update(over)
    return base


def _write(d: Path, name: str, data: Any) -> Path:
    p = d / name
    p.write_text(data if isinstance(data, str) else json.dumps(data))
    return p


@pytest.fixture
def specs(tmp_path: Path) -> Path:
    d = tmp_path / "specs"
    d.mkdir()
    _write(d, "alpha.json", _spec("alpha"))
    _write(d, "beta.json", _spec("beta", title="Upgrade timeout handling",
                                 source_api=["lib.Timeout"], target_api=["lib2.TimeoutException"], rules=[],
                                 queries=["timeout exceptions"]))
    return d


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any]:
    code = main(list(argv))
    out = capsys.readouterr().out
    try:
        return code, json.loads(out)
    except json.JSONDecodeError:
        return code, out


def test_list_json(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _run(capsys, "specs", "list", "--dir", str(specs))
    assert code == 0
    assert out["n_specs"] == 2 and out["n_errors"] == 0
    alpha = out["specs"][0]
    assert (alpha["id"], alpha["n_symbols"], alpha["n_rules"], alpha["n_queries"]) == ("alpha", 2, 2, 1)
    assert alpha["file"].endswith("alpha.json")


def test_list_includes_broken_files_and_table(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(specs, "broken.json", "{not json")
    _write(specs, "partial.json", {"id": "partial"})
    _write(specs, "notes.txt", "ignored")
    code, out = _run(capsys, "specs", "list", "--dir", str(specs))
    assert code == 0 and out["n_specs"] == 4 and out["n_errors"] == 2
    errs = {r["file"].rsplit("/", 1)[-1]: r for r in out["specs"] if r["status"] == "error"}
    assert "not valid JSON" in errs["broken.json"]["error"]
    assert "missing required" in errs["partial.json"]["error"]
    code, text = _run(capsys, "specs", "list", "--dir", str(specs), "--format", "table")
    assert code == 0 and text.splitlines()[0].startswith("id") and "beta" in text


def test_show_by_id_stem_and_markdown(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(specs, "gamma-file.json", _spec("gamma"))
    code, out = _run(capsys, "specs", "show", "alpha", "--dir", str(specs))
    assert code == 0
    assert out["spec"]["id"] == "alpha"
    assert out["mapping"][1] == {"source": "old.Session", "target": "new.Client"}
    assert out["stats"]["rule_scopes"] == {"line": 1, "keep": 1}
    assert out["stats"]["source_modules"] == ["old"]
    code, out = _run(capsys, "specs", "show", "gamma-file", "--dir", str(specs))
    assert code == 0 and out["spec"]["id"] == "gamma"
    code, md = _run(capsys, "specs", "show", "alpha", "--dir", str(specs), "--format", "markdown")
    assert code == 0 and md.startswith("# Migrate alpha") and "| `old.get` | `new.get` |" in md


def test_show_unknown_and_broken(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["specs", "show", "nope", "--dir", str(specs)]) == 2
    assert "no spec 'nope'" in capsys.readouterr().err
    _write(specs, "bad.json", "[]")
    assert main(["specs", "show", "bad", "--dir", str(specs)]) == 2
    assert "does not load" in capsys.readouterr().err


def test_validate_ok(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _run(capsys, "specs", "validate", "--dir", str(specs))
    assert code == 0 and out["ok"] and out["n_ok"] == 2


def test_validate_finds_problems(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(specs, "dup.json", _spec("alpha"))
    _write(specs, "regex.json", _spec("regex", rules=[{"scope": "line", "match": "(unclosed", "replace": "x"}]))
    _write(specs, "badid.json", _spec("bad id!"))
    code, out = _run(capsys, "specs", "validate", "--dir", str(specs))
    assert code == 1 and not out["ok"]
    by = {r["file"].rsplit("/", 1)[-1]: r for r in out["results"]}
    assert any("duplicate id 'alpha'" in e for e in by["dup.json"]["errors"])
    assert any("duplicate id" in e for e in by["alpha.json"]["errors"])
    assert any("does not compile" in e for e in by["regex.json"]["errors"])
    assert any("must match" in e for e in by["badid.json"]["errors"])
    assert by["beta.json"]["ok"]
    assert any("differs from file name" in w for w in by["dup.json"]["warnings"])


def test_validate_strict_and_selection(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(specs, "renamed.json", _spec("other-id", target_api=["new.get"], queries=[]))
    code, out = _run(capsys, "specs", "validate", "renamed", "--dir", str(specs))
    assert code == 0 and out["n_specs"] == 1
    assert len(out["results"][0]["warnings"]) == 3
    code, out = _run(capsys, "specs", "validate", "other-id", "--strict", "--dir", str(specs))
    assert code == 1 and out["strict"]


def test_search_and_ranking(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _run(capsys, "specs", "search", "TIMEOUT", "--dir", str(specs))
    assert code == 0 and [m["id"] for m in out["matches"]] == ["beta"]
    assert "title" in out["matches"][0]["fields"]
    code, out = _run(capsys, "specs", "search", "client", "--dir", str(specs))
    assert [m["id"] for m in out["matches"]] == ["alpha", "beta"]  # alpha also matches target_api
    assert out["matches"][0]["score"] > out["matches"][1]["score"]
    code, out = _run(capsys, "specs", "search", "client", "zeep", "--dir", str(specs))
    assert [m["id"] for m in out["matches"]] == ["alpha"]
    code, out = _run(capsys, "specs", "search", "client", "--limit", "1", "--dir", str(specs))
    assert out["n_matches"] == 1


def test_search_regex_no_match_and_bad_regex(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _run(capsys, "specs", "search", r"Time\w+Exception", "--regex", "--dir", str(specs))
    assert code == 0 and out["matches"][0]["id"] == "beta"
    code, out = _run(capsys, "specs", "search", "kubernetes", "--dir", str(specs))
    assert code == 1 and out["n_matches"] == 0
    assert main(["specs", "search", "(", "--regex", "--dir", str(specs)]) == 2
    assert "bad search regex" in capsys.readouterr().err


def test_secrets_redacted(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    _write(specs, "leak.json", _spec("leak", description=f"use token {secret} for the client"))
    _, out = _run(capsys, "specs", "show", "leak", "--dir", str(specs))
    assert secret not in json.dumps(out)
    code, out = _run(capsys, "specs", "search", "token", "--dir", str(specs))
    assert code == 0 and secret not in json.dumps(out)


def test_missing_dir_and_empty_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["specs", "list", "--dir", str(tmp_path / "missing")]) == 2
    assert "spec directory not found" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out = _run(capsys, "specs", "list", "--dir", str(empty))
    assert code == 0 and out["n_specs"] == 0
    assert main(["specs", "validate", "--dir", str(empty)]) == 2


def test_ambiguous_lookup(tmp_path: Path) -> None:
    d = tmp_path / "s"
    d.mkdir()
    _write(d, "a.json", _spec("same"))
    _write(d, "b.json", _spec("same"))
    with pytest.raises(ValueError, match="ambiguous"):
        sc.find_entry(sc.load_catalog(d), "same")
    assert sc.find_entry(sc.load_catalog(d), "b").path.name == "b.json"


def test_config_dir_override(specs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _run(capsys, "specs", "list", "--set", f"features.specs.dir={json.dumps(str(specs))}")
    assert code == 0 and {r["id"] for r in out["specs"]} == {"alpha", "beta"}
