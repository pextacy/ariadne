"""Tests for the ``mutable-defaults`` feature (ariadne/features/mutable_defaults.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import mutable_defaults as md
from ariadne.features._docstring_audit_files import collect

CODE = '''\
"""Mod."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


def add(item, bucket: list[int] = []):
    """Add."""
    bucket.append(item)
    return len(bucket)


def lookup(key, *, cache={}):
    cache[key] = 1


def harmless(opts=dict()):
    for k in opts:
        print(k)


def escapes(seen=set()):
    return seen


def oneline(x=[]): return x


class Box:
    def put(self, items=defaultdict(list),
            other=[i for i in range(3)]):
        items["a"].append(1)
        other += [4]


@dataclass
class Conf:
    tags: list = []
    meta: dict = field(default={"a": 1})
    size: int = 3


g = lambda z=[]: z
'''


def make_repo(root: Path, code: str = CODE) -> Path:
    repo = root / "repo"
    repo.mkdir()
    (repo / "mod.py").write_text(code)
    return repo


def findings(repo: Path) -> dict[tuple[str, str], dict]:
    rep = md.audit(collect(repo), dict(md.DEFAULTS), write=False)
    return {(f["owner"], f["name"]): f for f in rep["findings"]}


def test_mutable_type_detection() -> None:
    for src, kind in (("[]", "list"), ("{}", "dict"), ("{1}", "set"), ("[x for x in y]", "list-comprehension"),
                      ("{k: v for k, v in y}", "dict-comprehension"), ("list()", "list()"),
                      ("collections.OrderedDict()", "OrderedDict()"), ("deque()", "deque()")):
        assert md.mutable_type(ast.parse(src, mode="eval").body) == kind, src
    for src in ("None", "()", "frozenset()", "'x'", "1", "tuple()"):
        assert md.mutable_type(ast.parse(src, mode="eval").body) is None, src
    assert md.mutable_type(ast.parse("Bag()", mode="eval").body, {"Bag"}) == "Bag()"


def test_findings_and_mutation_analysis(tmp_path: Path) -> None:
    f = findings(make_repo(tmp_path))
    assert set(f) == {("add", "bucket"), ("lookup", "cache"), ("harmless", "opts"), ("escapes", "seen"),
                      ("oneline", "x"), ("Box.put", "items"), ("Box.put", "other"), ("Conf", "tags"),
                      ("Conf", "meta"), ("<lambda>", "z")}
    assert f[("add", "bucket")]["mutated"] and f[("add", "bucket")]["severity"] == "high"
    assert f[("lookup", "cache")]["mutated"]                         # item assignment
    assert not f[("harmless", "opts")]["mutated"] and f[("harmless", "opts")]["severity"] == "low"
    assert f[("escapes", "seen")]["escapes"] and f[("escapes", "seen")]["severity"] == "high"
    assert f[("Box.put", "other")]["mutated"]                        # augmented assignment
    assert f[("Conf", "tags")]["kind"] == "dataclass-field"


def test_unfixable_cases(tmp_path: Path) -> None:
    f = findings(make_repo(tmp_path))
    assert not f[("oneline", "x")]["fixable"] and "one-line" in f[("oneline", "x")]["note"]
    assert not f[("<lambda>", "z")]["fixable"]
    assert f[("add", "bucket")]["fixable"]


def test_fix_preview_content(tmp_path: Path) -> None:
    rep = md.audit(collect(make_repo(tmp_path)), dict(md.DEFAULTS), write=False)
    diff = rep["diff"]
    assert diff.startswith("--- a/mod.py\n+++ b/mod.py\n")
    assert "+def add(item, bucket: list[int] | None = None):" in diff     # future annotations -> widened
    assert '+    """Add."""' not in diff and "+    if bucket is None:\n+        bucket = []" in diff
    assert "+    def put(self, items=None,\n+            other=None):" in diff
    assert "+            other = [i for i in range(3)]" in diff
    assert "+    tags: list = field(default_factory=list)" in diff
    assert '+    meta: dict = field(default_factory=lambda: {"a": 1})' in diff
    assert "+from dataclasses import dataclass, field" in diff


def test_dry_run_does_not_write(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    code = main(["mutable-defaults", "--repo", str(repo)])
    data = json.loads(capsys.readouterr().out)
    assert code == 1 and data["mode"] == "dry-run" and data["remaining"] == 10
    assert (repo / "mod.py").read_text() == CODE


def test_write_applies_and_is_idempotent(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    main(["mutable-defaults", "--repo", str(repo), "--write"])
    data = json.loads(capsys.readouterr().out)
    assert data["files_changed"] == [{"path": "mod.py", "fixed": 8}] and data["remaining"] == 2
    new = (repo / "mod.py").read_text()
    ast.parse(new)
    ns: dict = {}
    exec(compile(new.replace("g = lambda z=[]: z", "g = None"), "mod.py", "exec"), ns)
    assert ns["add"](1) == 1 and ns["add"](2) == 1                  # no shared state any more
    assert ns["Conf"]().tags == [] and ns["Conf"]().meta == {"a": 1}
    main(["mutable-defaults", "--repo", str(repo), "--write"])
    again = json.loads(capsys.readouterr().out)
    assert again["files_changed"] == [] and (repo / "mod.py").read_text() == new
    assert again["counts"]["findings"] == 2                         # only the unfixable ones remain


def test_annotation_kept_without_future_import(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, "def f(x: list = []):\n    x.append(1)\n")
    rep = md.audit(collect(repo), dict(md.DEFAULTS), write=False)
    assert "+def f(x: list = None):" in rep["diff"]
    assert "annotation not widened" in rep["findings"][0]["note"]


def test_docstring_only_body_and_kwonly(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, 'def f(*, a=[]):\n    """Only a docstring."""\n')
    rep = md.audit(collect(repo), dict(md.DEFAULTS), write=True)
    text = (repo / "mod.py").read_text()
    assert text == 'def f(*, a=None):\n    """Only a docstring."""\n    if a is None:\n        a = []\n'
    assert rep["ok"]


def test_field_import_added_when_missing(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, "import dataclasses\n\n\n@dataclasses.dataclass\nclass A:\n    xs: list = []\n")
    rep = md.audit(collect(repo), dict(md.DEFAULTS), write=False)
    assert "+    xs: list = dataclasses.field(default_factory=list)" in rep["diff"]
    repo2 = tmp_path / "r2"
    repo2.mkdir()
    (repo2 / "m.py").write_text("import os\nfrom dataclasses import (\n    dataclass,\n)\n\n\n@dataclass\nclass A:\n"
                                "    xs: list = []\n")
    rep2 = md.audit(collect(repo2), dict(md.DEFAULTS), write=True)
    text = (repo2 / "m.py").read_text()
    assert "from dataclasses import field\n" in text and rep2["ok"]
    ast.parse(text)


def test_nested_rebind_not_fixed(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, "def f(a=[]):\n    def g(a=None):\n        return a\n    return g\n")
    f = md.audit(collect(repo), dict(md.DEFAULTS), write=False)["findings"][0]
    assert not f["fixable"] and "nested" in f["note"]


def test_classvar_and_non_dataclass_ignored(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, "from dataclasses import dataclass\nfrom typing import ClassVar\n\n\n@dataclass\n"
                               "class A:\n    reg: ClassVar[list] = []\n\n\nclass B:\n    xs: list = []\n")
    assert md.audit(collect(repo), dict(md.DEFAULTS), write=False)["findings"] == []


def test_cli_diff_and_md_formats(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path)
    main(["mutable-defaults", "--repo", str(repo), "--format", "diff"])
    assert capsys.readouterr().out.startswith("--- a/mod.py")
    main(["mutable-defaults", "--repo", str(repo), "--format", "md"])
    out = capsys.readouterr().out
    assert out.startswith("## Mutable defaults") and "```diff" in out and "| `mod.py:" in out


def test_cli_extra_factories_config(tmp_path: Path, capsys) -> None:
    repo = make_repo(tmp_path, "def f(a=Bag()):\n    return 1\n")
    assert main(["mutable-defaults", "--repo", str(repo)]) == 0
    capsys.readouterr()
    setting = 'features.mutable-defaults.extra_factories=["Bag"]'
    assert main(["mutable-defaults", "--repo", str(repo), "--set", setting]) == 1
    assert json.loads(capsys.readouterr().out)["counts"]["findings"] == 1


def test_cli_clean_repo_and_bad_input(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, "def f(a=None, b=(), c=frozenset()):\n    return a\n")
    assert main(["mutable-defaults", "--repo", str(repo)]) == 0
    assert main(["mutable-defaults"]) == 2
    assert main(["mutable-defaults", "--repo", str(repo), "--out", str(tmp_path / "diff.patch")]) == 2


def test_help_renders(capsys) -> None:
    with pytest.raises(SystemExit) as e:
        main(["mutable-defaults", "--help"])
    assert e.value.code == 0 and "--write" in capsys.readouterr().out


def test_write_keeps_crlf_bom_and_declared_encoding(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    crlf = "def f(x=[]):\r\n    x.append(1)\r\n    return x\r\n"
    (repo / "crlf.py").write_bytes(b"\xef\xbb\xbf" + crlf.encode())
    latin = "# -*- coding: latin-1 -*-\nS = 'caf\xe9'\n\n\ndef g(y={}):\n    y['k'] = S\n    return y\n"
    (repo / "latin.py").write_bytes(latin.encode("latin-1"))
    assert main(["mutable-defaults", "--repo", str(repo), "--write"]) == 0
    capsys.readouterr()
    new = (repo / "crlf.py").read_bytes()
    assert new.startswith(b"\xef\xbb\xbf") and b"if x is None:\r\n" in new and b"\n" not in new.replace(b"\r\n", b"")
    new_latin = (repo / "latin.py").read_bytes()
    assert b"caf\xe9" in new_latin and b"if y is None:" in new_latin   # still latin-1, not re-encoded as UTF-8


def test_fix_lines_up_with_form_feeds_and_decorated_first_statement(tmp_path: Path) -> None:
    code = ("\x0c\n# page break above\n"
            "def f(x=[]):\n"
            "    @staticmethod\n"
            "    def inner():\n"
            "        return 1\n"
            "    x.append(inner)\n"
            "    return x\n")
    repo = make_repo(tmp_path, code)
    rep = md.audit(collect(repo), dict(md.DEFAULTS), write=True)
    assert rep["fix_failures"] == [] and rep["files_changed"] == [{"path": "mod.py", "fixed": 1}]
    new = (repo / "mod.py").read_text()
    assert "def f(x=None):\n    if x is None:\n        x = []\n    @staticmethod\n" in new
    ast.parse(new)
