"""Tests for ``ariadne kwargs-migrate`` (ariadne/features/kwargs_migrate.py + _kwargs_migrate_ast.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _kwargs_migrate_ast as K
from ariadne.features import kwargs_migrate as KM

MAP = {"requests.get": {"allow_redirects": "follow_redirects", "verify_ssl": None, "x": None, "y": None}}


def _migrate(text: str, kwmap: dict | None = None) -> str:
    out, _ = K.migrate_text(text, kwmap or MAP)
    ast.parse(out)
    return out


def test_rename_through_alias_and_from_import() -> None:
    src = ("import requests as rq\nfrom requests import get as fetch\n"
           "rq.get(u, allow_redirects=False)\nfetch(u, allow_redirects=True)\n")
    out = _migrate(src)
    assert out == ("import requests as rq\nfrom requests import get as fetch\n"
                   "rq.get(u, follow_redirects=False)\nfetch(u, follow_redirects=True)\n")


def test_unresolved_calls_untouched() -> None:
    src = "import requests\nsession.get(u, allow_redirects=1)\nother.get(allow_redirects=1)\nrequests.post(allow_redirects=1)\n"
    assert _migrate(src) == src


def test_drop_preserves_formatting_and_comments() -> None:
    src = ("import requests\n"
           "requests.get(\n"
           "    u,\n"
           "    verify_ssl=True,  # old flag\n"
           "    allow_redirects=True,\n"
           ")\n"
           "requests.get(u,\n"
           "             x=1)\n"
           "requests.get(x=1)\n")
    assert _migrate(src) == ("import requests\n"
                             "requests.get(\n"
                             "    u,\n"
                             "    follow_redirects=True,\n"
                             ")\n"
                             "requests.get(u)\n"
                             "requests.get()\n")


def test_adjacent_drops_share_commas() -> None:
    src = "import requests\nrequests.get(u, allow_redirects=0, x=1, y=2)\nrequests.get(x=1, y=2, timeout=3)\n"
    assert _migrate(src) == "import requests\nrequests.get(u, follow_redirects=0)\nrequests.get(timeout=3)\n"


def test_duplicate_rename_skipped_and_kwargs_noted() -> None:
    src = "import requests\nrequests.get(u, allow_redirects=1, follow_redirects=2)\nrequests.get(u, x=1, **kw)\n"
    out, plan = K.migrate_text(src, MAP)
    assert "allow_redirects=1, follow_redirects=2" in out
    skipped = [c for c in plan.changes if c.skipped]
    assert len(skipped) == 1 and "duplicate" in skipped[0].skipped
    assert plan.notes and "**kwargs" in plan.notes[0]["note"]


def test_no_rename_chain() -> None:
    kwmap = {"requests.get": {"a": "b", "b": "c"}}
    assert _migrate("import requests\nrequests.get(a=1)\n", kwmap) == "import requests\nrequests.get(b=1)\n"


def test_non_ascii_columns_and_crlf() -> None:
    src = "import requests\r\nrequests.get('é€', allow_redirects=1)\r\n"
    assert _migrate(src) == "import requests\r\nrequests.get('é€', follow_redirects=1)\r\n"


def test_validate_map_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        KM.validate_map({"get": {"a": "b"}}, "t")
    with pytest.raises(ValueError):
        KM.validate_map({"requests.get": {"a": "not valid"}}, "t")
    with pytest.raises(ValueError):
        KM.validate_map({"requests.get": {"a": "a"}}, "t")
    with pytest.raises(ValueError):
        KM.validate_map([], "t")


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_bytes(b"\xef\xbb\xbfimport requests\nrequests.get(u, allow_redirects=True)\n")
    (repo / "pkg" / "b.py").write_text("x = 1\n")
    (repo / "pkg" / "broken.py").write_text("def (:\n")
    m = tmp_path / "map.json"
    m.write_text(json.dumps(MAP))
    return repo, m


def test_cli_dry_run_then_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, m = _repo(tmp_path)
    before = (repo / "pkg" / "a.py").read_bytes()
    assert main(["kwargs-migrate", "--repo", str(repo), "--map", str(m), "--format", "json"]) == 1  # broken.py
    data = json.loads(capsys.readouterr().out)
    assert data["dry_run"] and data["n_renamed"] == 1 and data["written"] == []
    assert [e["path"] for e in data["errors"]] == ["pkg/broken.py"]
    assert "+requests.get(u, follow_redirects=True)" in data["diff"]
    assert (repo / "pkg" / "a.py").read_bytes() == before
    (repo / "pkg" / "broken.py").unlink()
    assert main(["kwargs-migrate", "--repo", str(repo), "--map", str(m), "--write"]) == 0
    assert (repo / "pkg" / "a.py").read_bytes() == b"\xef\xbb\xbfimport requests\nrequests.get(u, follow_redirects=True)\n"
    assert main(["kwargs-migrate", "--repo", str(repo), "--map", str(m), "--check"]) == 0


def test_cli_check_and_spec_filter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, m = _repo(tmp_path)
    f = repo / "pkg" / "a.py"
    assert main(["kwargs-migrate", str(f), "--map", str(m), "--check"]) == 1
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"id": "s", "title": "t", "description": "d", "source_api": ["requests.post"],
                                "target_api": ["httpx.post"]}))
    capsys.readouterr()
    assert main(["kwargs-migrate", str(f), "--map", str(m), "--spec", str(spec)]) == 2
    assert "source_api" in capsys.readouterr().err


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, m = _repo(tmp_path)
    assert main(["kwargs-migrate", "--repo", str(repo)]) == 2           # no map
    assert main(["kwargs-migrate", "--map", str(m)]) == 2                # no target
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    assert main(["kwargs-migrate", "--repo", str(repo), "--map", str(bad)]) == 2
    assert "error" in capsys.readouterr().err


def test_two_renames_to_the_same_keyword_do_not_duplicate_it() -> None:
    kwmap = {"requests.get": {"a": "x", "b": "x"}}
    out = _migrate("import requests\nrequests.get(u, a=1, b=2)\n", kwmap)
    assert out == "import requests\nrequests.get(u, x=1, b=2)\n"     # was f(x=1, x=2): ast.parse accepts it
    plan = K.plan_source("import requests\nrequests.get(u, a=1, b=2)\n", kwmap)
    assert {c.old: bool(c.skipped) for c in plan.changes} == {"a": False, "b": True}


def test_write_keeps_file_mode_and_skips_symlinked_files(tmp_path: Path, capsys) -> None:
    import os
    import stat

    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "tool.py"
    script.write_text("import requests\nrequests.get(u, allow_redirects=True)\n")
    script.chmod(0o755)
    outside = tmp_path / "outside.py"
    outside.write_text("import requests\nrequests.get(u, allow_redirects=True)\n")
    (repo / "link.py").symlink_to(outside)
    mapf = tmp_path / "map.json"
    mapf.write_text(json.dumps(MAP))
    assert main(["kwargs-migrate", "--repo", str(repo), "--map", str(mapf), "--write"]) == 0
    capsys.readouterr()
    assert "follow_redirects=True" in script.read_text()
    assert stat.S_IMODE(os.stat(script).st_mode) == 0o755
    assert "allow_redirects" in outside.read_text() and (repo / "link.py").is_symlink()
    assert not [p for p in repo.iterdir() if p.name.endswith(".tmp")]
