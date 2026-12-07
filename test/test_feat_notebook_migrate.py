"""Tests for the notebooks feature (ariadne/features/notebook_migrate.py and its _notebook_migrate_* helpers)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ariadne.cli import main
from ariadne.core.types import MigrationSpec
from ariadne.features._notebook_migrate_cells import mask_cell, scan_cell, source_modules
from ariadne.features._notebook_migrate_rewrite import compile_rules, fix_imports

MAGICS = frozenset({"time", "timeit", "capture"})
SOURCE = ["requests.get", "requests.post", "requests.Session", "requests.exceptions.Timeout",
          "requests.exceptions.ConnectionError"]
SPEC: dict[str, Any] = {
    "id": "requests-to-httpx", "title": "t", "description": "d",
    "source_api": SOURCE,
    "target_api": ["httpx.get", "httpx.post", "httpx.Client", "httpx.TimeoutException", "httpx.ConnectError"],
    "rules": [
        {"scope": "keep", "file_match": r"^\s*import\s+zeep\b", "note": "zeep needs requests"},
        {"scope": "line", "match": r"\brequests\.(get|post)\(", "replace": r"httpx.\1(", "note": "verb"},
        {"scope": "line", "match": r"\brequests\.Session\b", "replace": "httpx.Client", "note": "session"},
        {"scope": "line", "match": r"\brequests\.exceptions\.ConnectionError\b", "replace": "httpx.ConnectError",
         "note": "conn"},
        {"scope": "line", "match": r"\ballow_redirects(\s*)=", "replace": r"follow_redirects\1=", "note": "redir"},
        {"scope": "import", "match": r"^(\s*)import\s+requests\b(?!\.)", "replace": r"\1import httpx",
         "note": "import"},
    ],
}


def _code(src: str, outputs: list[Any] | None = None) -> dict[str, Any]:
    return {"cell_type": "code", "execution_count": 3, "id": f"c{len(src)}",
            "metadata": {}, "outputs": outputs or [], "source": src.splitlines(keepends=True)}


def _nb(*cells: dict[str, Any], language: str = "python") -> dict[str, Any]:
    return {"cells": list(cells), "metadata": {"kernelspec": {"display_name": "K", "language": language,
                                                               "name": "k"}},
            "nbformat": 4, "nbformat_minor": 5}


def _write_nb(path: Path, nb: dict[str, Any], *, indent: int | None = 1, newline: bool = True) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(nb, indent=indent, ensure_ascii=False) + ("\n" if newline else "")
    path.write_text(text, encoding="utf-8")
    return text


OUTPUT = {"output_type": "stream", "name": "stdout", "text": ["résumé ok\n"]}
DEMO = _nb(
    {"cell_type": "markdown", "metadata": {}, "source": ["uses requests.get\n"]},
    _code("!pip install requests\n%matplotlib inline\nimport requests"),
    _code("r = requests.get('u', allow_redirects=False)\nr?\ntry:\n    s = requests.Session()\n"
          "except requests.exceptions.ConnectionError:\n    pass", outputs=[OUTPUT]),
    _code("%%bash\ncurl requests.get"),
)


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    repo = tmp_path / "repo"
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    _write_nb(repo / "nb" / "demo.ipynb", DEMO)
    return {"repo": repo, "spec": spec, "nb": repo / "nb" / "demo.ipynb", "tmp": tmp_path}


def _run(env: dict[str, Path], capsys: pytest.CaptureFixture[str], *extra: str) -> tuple[int, Any]:
    rc = main(["notebooks", "--repo", str(env["repo"]), "--spec", str(env["spec"]), *extra])
    out = capsys.readouterr().out
    try:
        return rc, json.loads(out)
    except json.JSONDecodeError:
        return rc, out


def test_mask_cell_neutralises_ipython_syntax_and_keeps_line_numbers() -> None:
    text = "x = 1\n!ls \\\n  -la\nfiles = !ls\n%time f()\nobj?\n??obj\nif x:\n    %time g()\ny = x != 2"
    cell = mask_cell(text, MAGICS)
    assert cell.masked == {1, 2, 3, 4, 5, 6, 8}
    assert len(cell.code.split("\n")) == len(text.split("\n"))
    compile(cell.code, "<cell>", "exec")
    assert cell.code.split("\n")[8] == "    pass" and "y = x != 2" in cell.code

    bash = mask_cell("%%bash\nimport requests", MAGICS)
    assert not bash.python and bash.cell_magic == "bash"
    timed = mask_cell("%%time\nimport requests", MAGICS)
    assert timed.python and timed.masked == {0} and "import requests" in timed.code


def test_scan_cell_resolves_aliases_across_cells_and_classifies_kinds() -> None:
    entries, modules = set(SOURCE), source_modules(SOURCE)
    aliases: dict[str, str] = {}
    first = scan_cell(mask_cell("import requests as rq\nfrom requests import Session as S", MAGICS),
                      entries, modules, aliases)
    assert [(s.kind, s.api) for s in first.sites] == [("import", "requests"), ("import", "requests.Session")]
    assert first.import_spans == [(0, 0), (1, 1)]
    second = scan_cell(mask_cell("s = S()\ntry:\n    rq.get('u')\nexcept rq.exceptions.Timeout:\n    pass\nz = rq.other",
                                 MAGICS), entries, modules, aliases)
    assert [(s.line, s.kind, s.api) for s in second.sites] == [
        (1, "call", "requests.Session"), (3, "call", "requests.get"), (4, "except", "requests.exceptions.Timeout")]


def test_scan_cell_falls_back_to_text_for_unparsable_cells() -> None:
    scan = scan_cell(mask_cell("def f(:\n    requests.get('a')\n!echo requests.post", MAGICS),
                     set(SOURCE), source_modules(SOURCE), {})
    assert not scan.parsed and scan.error
    assert [(s.line, s.kind, s.confirmed_by) for s in scan.sites] == [(2, "regex", "regex")]


def test_fix_imports_adds_target_module_after_existing_imports() -> None:
    rules = compile_rules(MigrationSpec.from_dict(SPEC))
    texts = {0: "import os", 1: "r = httpx.get('u')"}
    out, notes = fix_imports(texts, {0: "import os", 1: "r = requests.get('u')"}, [1], rules, {"requests"}, MAGICS)
    assert out[0] == "import os\nimport httpx" and out[1] == texts[1]
    assert notes and "import httpx" in notes[0]


def test_dry_run_reports_sites_and_diff_without_writing(env: dict[str, Path], capsys) -> None:
    before = env["nb"].read_bytes()
    rc, report = _run(env, capsys)
    assert rc == 0 and report["mode"] == "dry-run"
    assert env["nb"].read_bytes() == before
    assert report["n_notebooks"] == 1 and report["n_notebooks_changed"] == 1
    sites = {(s["cell"], s["line"], s["kind"], s["api"]) for s in report["sites"]}
    assert sites == {(1, 3, "import", "requests"), (2, 1, "call", "requests.get"),
                     (2, 4, "call", "requests.Session"), (2, 5, "except", "requests.exceptions.ConnectionError")}
    assert all(s["rewritten"] for s in report["sites"])
    assert "+r = httpx.get('u', follow_redirects=False)" in report["diff"]
    assert "-!pip install requests" not in report["diff"]  # magic lines are context, never rewritten
    assert report["notebooks"][0]["cells_changed"] == [1, 2]


def test_write_preserves_outputs_layout_and_is_idempotent(env: dict[str, Path], capsys) -> None:
    rc, report = _run(env, capsys, "--write")
    assert rc == 0 and report["n_written"] == 1
    raw = env["nb"].read_text(encoding="utf-8")
    nb = json.loads(raw)
    assert raw.endswith("}\n") and raw.startswith('{\n "cells"') and "résumé" in raw
    assert raw == json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    assert nb["cells"][2]["outputs"] == [OUTPUT] and nb["cells"][2]["execution_count"] == 3
    assert nb["cells"][1]["source"] == ["!pip install requests\n", "%matplotlib inline\n", "import httpx"]
    assert nb["cells"][3] == DEMO["cells"][3] and nb["cells"][0] == DEMO["cells"][0]
    assert "    s = httpx.Client()\n" in nb["cells"][2]["source"]

    rc, again = _run(env, capsys, "--check")
    assert again["n_notebooks_changed"] == 0 and again["n_sites"] == 0 and rc == 0


def test_compact_layout_and_string_source_are_preserved(env: dict[str, Path], capsys) -> None:
    nb = _nb(_code("import requests\nrequests.post('u')"))
    nb["cells"][0]["source"] = "import requests\nrequests.post('u')"
    _write_nb(env["nb"], nb, indent=None, newline=False)
    rc, report = _run(env, capsys, "--yes")
    raw = env["nb"].read_text(encoding="utf-8")
    assert rc == 0 and report["notebooks"][0]["format_preserved"] is True
    assert "\n" not in raw.replace("\\n", "") and not raw.endswith("\n")
    assert json.loads(raw)["cells"][0]["source"] == "import httpx\nhttpx.post('u')"


def test_unparsable_cell_keeps_source_import(env: dict[str, Path], capsys) -> None:
    _write_nb(env["nb"], _nb(_code("import requests"), _code("def broken(:\n    requests.get('x')")))
    rc, report = _run(env, capsys, "--write")
    nb = json.loads(env["nb"].read_text())
    assert "".join(nb["cells"][0]["source"]) == "import httpx\nimport requests"
    assert any("does not parse" in w for w in report["notebooks"][0]["warnings"])
    assert {s["confirmed_by"] for s in report["sites"]} == {"ast", "regex"}


def test_keep_rule_non_python_and_invalid_notebooks(env: dict[str, Path], capsys) -> None:
    repo = env["repo"]
    _write_nb(repo / "keep.ipynb", _nb(_code("import zeep\nimport requests\nrequests.get('u')")))
    _write_nb(repo / "r.ipynb", _nb(_code("library(requests)"), language="R"))
    (repo / "bad.ipynb").write_text("{not json")
    _write_nb(repo / ".ipynb_checkpoints" / "demo-checkpoint.ipynb", DEMO)
    rc, report = _run(env, capsys, "--check")
    status = {n["path"]: (n["status"], n["reason"]) for n in report["notebooks"]}
    assert set(status) == {"keep.ipynb", "r.ipynb", "bad.ipynb", "nb/demo.ipynb"}
    assert status["keep.ipynb"][0] == "kept" and "zeep needs requests" in status["keep.ipynb"][1]
    assert status["r.ipynb"][0] == "skipped" and status["bad.ipynb"][0] == "error"
    assert rc == 1


def test_path_filter_diff_patch_and_out(env: dict[str, Path], capsys) -> None:
    _write_nb(env["repo"] / "other" / "x.ipynb", _nb(_code("import requests")))
    patch, out = env["tmp"] / "a" / "nb.patch", env["tmp"] / "a" / "report.json"
    rc, text = _run(env, capsys, "--path", "nb", "--diff", "--patch", str(patch), "--out", str(out))
    assert rc == 0 and isinstance(text, str) and text.startswith("--- a/nb/demo.ipynb [cell 1]")
    assert patch.read_text().startswith("--- a/nb/demo.ipynb\n+++ b/nb/demo.ipynb\n")
    assert json.loads(out.read_text())["n_notebooks"] == 1


def test_bad_input_exits_2(env: dict[str, Path], capsys) -> None:
    rc = main(["notebooks", "--repo", str(env["repo"]), "--spec", str(env["spec"]), "--path", "../outside"])
    assert rc == 2 and "outside the repo" in capsys.readouterr().err
    rc = main(["notebooks", "--repo", str(env["tmp"] / "missing"), "--spec", str(env["spec"])])
    assert rc == 2
    rc = main(["notebooks", "--repo", str(env["repo"]), "--spec", str(env["tmp"] / "nope.json")])
    assert rc == 2


def test_secrets_in_snippets_are_redacted(env: dict[str, Path], capsys) -> None:
    token = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    _write_nb(env["nb"], _nb(_code(f"import requests\nrequests.get('u', headers={{'t': '{token}'}})")))
    rc, report = _run(env, capsys)
    assert rc == 0 and token not in json.dumps(report)


def test_crlf_notebook_keeps_crlf_line_endings(env: dict[str, Path], capsys) -> None:
    text = json.dumps(DEMO, indent=1, ensure_ascii=False).replace("\n", "\r\n") + "\r\n"
    env["nb"].write_bytes(text.encode("utf-8"))
    rc, report = _run(env, capsys, "--write")
    assert rc == 0 and report["n_written"] == 1 and report["notebooks"][0]["format_preserved"]
    raw = env["nb"].read_bytes().decode("utf-8")
    assert raw.count("\r\n") == raw.count("\n")                # every line break is still CRLF
    assert "import httpx" in "".join(json.loads(raw)["cells"][1]["source"])


def test_symlinked_notebook_is_processed_once(env: dict[str, Path], capsys) -> None:
    (env["repo"] / "link.ipynb").symlink_to(env["nb"])
    rc, report = _run(env, capsys)
    assert rc == 0 and report["n_notebooks"] == 1
