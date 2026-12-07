"""Tests for the tidy-imports feature (ariadne/features/tidy_imports.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _tidy_imports_scan as scan
from ariadne.features import tidy_imports as ti

SRC, TGT = ["requests"], ["httpx"]


def _tidy(text: str, **kw: object) -> scan.TidyResult:
    return scan.tidy_source(text, SRC, TGT, **kw)  # type: ignore[arg-type]


def _spec(tmp_path: Path) -> Path:
    p = tmp_path / "spec.json"
    p.write_text(json.dumps({
        "id": "requests-to-httpx", "title": "t", "description": "requests to httpx",
        "source_api": ["requests.get", "requests.exceptions.Timeout"],
        "target_api": ["httpx.get", "httpx.TimeoutException"],
    }))
    return p


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    for rel, text in files.items():
        f = repo / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return repo


def _cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = main(["tidy-imports", *argv])
    return rc, capsys.readouterr().out


def test_replaces_unused_import_with_target_in_place() -> None:
    src = '"""Doc."""\nimport os\nimport requests\nimport sys\n\n\ndef f():\n    return httpx.get(os.sep, sys.argv)\n'
    res = _tidy(src)
    assert res.text == src.replace("import requests", "import httpx")
    assert [r["name"] for r in res.removed] == ["requests"]
    assert res.added == [{"statement": "import httpx", "line": 3, "how": "replaced unused source import"}]


def test_partial_from_import_keeps_used_aliases_and_layout() -> None:
    src = ("from requests import Session, Response  # keep me\n"
           "from requests.exceptions import (\n    Timeout,\n    HTTPError,\n    ConnectionError,\n)\n\n"
           "def f(r: Response) -> None:\n    raise Timeout\n")
    res = _tidy(src)
    assert res.text == ("from requests import Response  # keep me\n"
                        "from requests.exceptions import (\n    Timeout,\n)\n\n"
                        "def f(r: Response) -> None:\n    raise Timeout\n")
    assert sorted(r["name"] for r in res.removed) == ["ConnectionError", "HTTPError", "Session"]
    assert res.added == []


def test_last_alias_removed_on_single_line_and_plain_import_list() -> None:
    res = _tidy("import json, requests\nfrom requests import get, post\npost(json.dumps(1))\n")
    assert res.text == "import json\nfrom requests import post\npost(json.dumps(1))\n"


def test_type_checking_block_emptied_becomes_pass_and_string_annotations_count() -> None:
    src = ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from requests import Session\n"
           "    from requests import Response\n\ndef f(s: 'Session') -> None: ...\n")
    res = _tidy(src)
    assert res.text == src.replace("    from requests import Response\n", "")
    assert res.removed[0]["context"] == "TYPE_CHECKING"
    both_unused = _tidy("import typing\nif typing.TYPE_CHECKING:\n    import requests\n    from requests import X\nx = 1\n")
    assert both_unused.text == "import typing\nif typing.TYPE_CHECKING:\n    pass\nx = 1\n"
    ast.parse(both_unused.text)


def test_noqa_all_reexport_star_and_optional_imports_are_kept() -> None:
    src = ("import requests  # noqa: F401\nfrom requests import Session as Session\n"
           "from requests import Response\nfrom requests.adapters import *\n"
           "try:\n    from requests import Timeout\nexcept ImportError:\n    Timeout = None\n"
           "__all__ = ['Response']\n")
    res = _tidy(src)
    assert res.text == src and not res.changed
    assert {k["name"]: k["reason"] for k in res.kept} == {
        "requests": "noqa", "Session": "explicit-reexport", "*": "star-import", "Timeout": "optional-import"}


def test_noqa_with_other_code_does_not_protect() -> None:
    res = _tidy("import requests  # noqa: E501\nx = 1\n")
    assert res.text == "x = 1\n"


def test_init_reexports_respected_unless_disabled() -> None:
    src = "from requests import Session\n"
    assert not _tidy(src, is_init=True).changed
    assert _tidy(src, is_init=True).kept[0]["reason"] == "__init__-reexport"
    assert _tidy(src, is_init=True, init_reexports=False).text == ""


def test_target_inserted_after_docstring_or_kept_source_import() -> None:
    res = _tidy('"""Doc."""\nfrom __future__ import annotations\nx = httpx.Client()\n')
    assert res.text == '"""Doc."""\nfrom __future__ import annotations\n\nimport httpx\nx = httpx.Client()\n'
    res = _tidy("import os\n\nx = 1\nimport requests\nrequests.get(httpx)\n")
    assert res.text == "import os\n\nx = 1\nimport requests\nimport httpx\nrequests.get(httpx)\n"
    # a locally bound name is not an unbound package
    assert not _tidy("def f(httpx):\n    return httpx.get()\n").changed
    assert not _tidy("import httpx\nhttpx.get()\n", add_missing=True).changed
    assert not _tidy("x = httpx.get()\n", add_missing=False).changed


def test_semicolon_crlf_and_function_scope() -> None:
    res = _tidy("import requests; import os\r\nos.sep\r\n")
    assert res.text == "import os\r\nos.sep\r\n"
    res = _tidy("def f():\n    import requests\n    return 1\n")
    assert res.text == "def f():\n    return 1\n"
    assert res.removed[0]["context"] == "function"


def test_unparsable_source_raises() -> None:
    with pytest.raises(SyntaxError):
        _tidy("def broken(:\n")


def test_packages_from_spec_and_overrides(tmp_path: Path) -> None:
    from ariadne.pipeline import load_spec

    spec = load_spec(_spec(tmp_path))
    assert ti.packages_from_spec(spec) == (["requests"], ["httpx"])
    assert ti.packages_from_spec(spec, ["foo"], ["bar", "foo"]) == (["foo"], ["bar"])
    with pytest.raises(ValueError):
        ti.packages_from_spec(spec, ["foo-bar"])


def test_cli_dry_run_reports_diff_and_leaves_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path, {"pkg/api.py": "import requests\nhttpx.get('u')\n", "pkg/ok.py": "x = 1\n",
                            "pkg/bad.py": "def (:\n", ".venv/lib/x.py": "import requests\n"})
    rc, out = _cli(capsys, "--repo", str(repo), "--spec", str(_spec(tmp_path)))
    report = json.loads(out)
    assert rc == 0 and report["mode"] == "dry-run"
    assert report["n_files_scanned"] == 3 and report["n_files_changed"] == 1 and report["n_unparsable"] == 1
    assert "-import requests\n+import httpx\n" in report["diff"]
    assert (repo / "pkg/api.py").read_text() == "import requests\nhttpx.get('u')\n"
    rc, out = _cli(capsys, "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--check", "--format", "diff")
    assert rc == 1 and out.startswith("--- a/pkg/api.py\n+++ b/pkg/api.py\n")


def test_cli_write_applies_and_is_idempotent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path, {"a.py": "import os\nimport requests\nos.sep\n", "b.py": "from requests import get\nget()\n"})
    spec = str(_spec(tmp_path))
    rc, out = _cli(capsys, "--repo", str(repo), "--spec", spec, "--files", "a.py", "b.py", "--write")
    assert rc == 0 and json.loads(out)["written"] == ["a.py"]
    assert (repo / "a.py").read_text() == "import os\nos.sep\n"
    rc, out = _cli(capsys, "--repo", str(repo), "--spec", spec, "--check")
    assert rc == 0 and json.loads(out)["n_files_changed"] == 0


def test_cli_write_aborts_when_result_does_not_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path, {"a.py": "import requests\nx = 1\n", "b.py": "import requests\ny = 2\n"})
    real = scan.tidy_source

    def broken(text: str, *a: object, **kw: object) -> scan.TidyResult:
        res = real(text, *a, **kw)  # type: ignore[arg-type]
        if "y = 2" in text:
            res.text = "def (:\n"
        return res

    monkeypatch.setattr(scan, "tidy_source", broken)
    rc, out = _cli(capsys, "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--write")
    report = json.loads(out)
    assert rc == 1 and "nothing written" in report["aborted"] and report["written"] == []
    assert (repo / "a.py").read_text() == "import requests\nx = 1\n"


def test_write_all_restores_on_post_write_syntax_error(tmp_path: Path) -> None:
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("x = 1\n")
    b.write_text("y = 2\n")
    why = ti.write_all([(a, "x = 3\n", "x = 1\n"), (b, "def (:\n", "y = 2\n")])
    assert why and "restored" in why
    assert a.read_text() == "x = 1\n" and b.read_text() == "y = 2\n"


def test_run_dir_selects_patched_files_and_bad_inputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path, {"a.py": "import requests\n", "b.py": "import requests\n"})
    run = tmp_path / "run"
    run.mkdir()
    (run / "diff.patch").write_text("--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n--- a/x.toml\n+++ b/x.toml\n")
    rc, out = _cli(capsys, "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--run-dir", str(run))
    report = json.loads(out)
    assert rc == 0 and [f["path"] for f in report["files"]] == ["b.py"]
    assert main(["tidy-imports", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--files", "nope.py"]) == 2
    outside = tmp_path / "outside.py"
    outside.write_text("import requests\n")
    assert main(["tidy-imports", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--files", str(outside)]) == 2
    assert main(["tidy-imports", "--repo", str(tmp_path / "missing"), "--spec", str(_spec(tmp_path))]) == 2
    assert main(["tidy-imports", "--repo", str(repo), "--spec", str(tmp_path / "nospec.json")]) == 2


def test_symlinked_files_are_not_walked(tmp_path: Path) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("import requests\n")
    repo = _repo(tmp_path, {"pkg/a.py": "import requests\n"})
    (repo / "pkg" / "link.py").symlink_to(outside)
    paths = ti.select_files(repo.resolve(), None, dict(ti.DEFAULTS))
    assert [p.name for p in paths] == ["a.py"]


def test_write_all_restores_when_a_write_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("x = 1\n")
    b.write_text("y = 2\n")
    real = ti._atomic_write

    def flaky(path: Path, text: str) -> None:
        if path == b and text == "y = 3\n":
            raise PermissionError("read-only")
        real(path, text)

    monkeypatch.setattr(ti, "_atomic_write", flaky)
    why = ti.write_all([(a, "x = 3\n", "x = 1\n"), (b, "y = 3\n", "y = 2\n")])
    assert why and "PermissionError" in why
    assert a.read_text() == "x = 1\n" and b.read_text() == "y = 2\n"
