"""Tests for the ``typing-modernize`` feature (ariadne/features/typing_modernize.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import typing_modernize as tm

SRC = '''from typing import Dict, List, Optional, Union, Any
import typing

Alias = Optional[int]


def f(a: List[int], b: Optional[Dict[str, Union[int, str]]] = None) -> typing.Tuple[int, ...]:
    return (1,)


def g(c: Optional[Union[int, str]]) -> Any:
    return Optional[int].__args__
'''


def rw(src: str, target=(3, 10), keep: bool = False) -> tuple[str, list, list]:
    return tm.rewrite_source(src, ast.parse(src), target, keep)


def test_pep604_and_585_on_310() -> None:
    new, changes, _ = rw(SRC)
    assert "from typing import Any\n" in new and "import typing\n" not in new
    assert "Alias = int | None" in new
    assert "def f(a: list[int], b: dict[str, int | str] | None = None) -> tuple[int, ...]:" in new
    assert "def g(c: int | str | None) -> Any:" in new
    assert "return (int | None).__args__" in new
    assert any(c["kind"] == "import" for c in changes)
    ast.parse(new)


def test_target_39_only_pep585() -> None:
    new, _, skipped = rw(SRC, (3, 9))
    assert "a: list[int]" in new and "Optional[dict[str, Union[int, str]]]" in new
    assert "from typing import Optional, Union, Any" in new
    assert any("needs Python 3.10" in s["reason"] for s in skipped)


def test_target_38_without_future_changes_nothing() -> None:
    new, changes, skipped = rw(SRC, (3, 8))
    assert new == SRC and not changes and skipped


def test_future_annotations_allow_annotation_rewrites_only() -> None:
    src = "from __future__ import annotations\nfrom typing import List, Optional\n" \
          "X = Optional[int]\n\ndef f(a: List[int]) -> Optional[str]:\n    pass\n"
    new, _, _ = rw(src, (3, 7))
    assert "def f(a: list[int]) -> str | None:" in new
    assert "X = Optional[int]" in new and "from typing import Optional\n" in new
    kept, changes, _ = rw(src, (3, 7), keep=True)
    assert kept == src and not changes


def test_string_forward_ref_skipped_when_evaluated() -> None:
    src = "from typing import Optional\n\ndef f(a: Optional['Foo']) -> None:\n    pass\n"
    new, _, skipped = rw(src)
    assert new == src and "forward reference" in skipped[0]["reason"]
    fut = "from __future__ import annotations\n" + src
    new, _, _ = rw(fut, (3, 7))
    assert "def f(a: 'Foo' | None) -> None:" in new


def test_shadowed_builtin_skipped() -> None:
    src = "from typing import List, Dict\n\nclass M:\n    def list(self) -> List[int]:\n        pass\n" \
          "    def d(self) -> Dict[str, int]:\n        pass\n"
    new, _, skipped = rw(src, (3, 9))
    assert "-> List[int]" in new and "-> dict[str, int]" in new
    assert any("rebinds 'list'" in s["reason"] for s in skipped)
    assert "from typing import List\n" in new


def test_aliases_and_typing_module_alias() -> None:
    src = "import typing as t\nfrom typing import List as L\n\ndef f(a: L[int], b: t.Optional[t.Dict[str, int]]):\n" \
          "    pass\n"
    new, _, _ = rw(src)
    assert "def f(a: list[int], b: dict[str, int] | None):" in new
    assert "import typing as t" not in new and "List as L" not in new


def test_import_kept_when_still_used_or_exported() -> None:
    src = "from typing import List, Optional\n__all__ = ['Optional']\n\ndef f(a: List[int]) -> 'List[str]':\n" \
          "    pass\n"
    new, _, _ = rw(src)
    assert "from typing import List, Optional" in new          # string annotation + __all__ still use them
    assert "def f(a: list[int]) -> 'List[str]':" in new


def test_multiline_import_reformatted_in_parens() -> None:
    src = "from typing import (\n    Any,\n    List,\n    Optional,\n)\n\ndef f(a: List[Any]) -> Optional[int]:\n" \
          "    pass\n"
    new, _, _ = rw(src)
    assert new.startswith("from typing import (\n    Any,\n)\n")


def test_import_alone_in_block_not_removed() -> None:
    src = "try:\n    from typing import List\nexcept ImportError:\n    pass\n\ndef f(a: List[int]):\n    pass\n"
    new, changes, skipped = rw(src)
    assert "from typing import List" in new and "a: list[int]" in new
    assert any("alone in its block" in s["reason"] for s in skipped)


def test_comment_inside_union_skipped() -> None:
    src = "from typing import Union\n\ndef f(a: Union[\n    int,  # why\n    str,\n]):\n    pass\n"
    new, _, skipped = rw(src)
    assert new == src and "comment" in skipped[0]["reason"]


def test_no_typing_imports_is_noop() -> None:
    src = "def f(a: list[int]) -> None:\n    pass\n"
    assert rw(src) == (src, [], [])


def test_idempotent() -> None:
    new, _, _ = rw(SRC)
    again, changes, _ = rw(new)
    assert again == new and changes == []


def test_resolve_target_from_requires_python(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.10"\n')
    assert tm.resolve_target({}, None, tmp_path) == ((3, 10), "pyproject.toml")
    assert tm.resolve_target({"target_python": "3.9"}, None, tmp_path) == ((3, 9), "config")
    assert tm.resolve_target({}, "3.11", tmp_path) == ((3, 11), "--target-python")
    assert tm.resolve_target({}, None, tmp_path / "none")[1] == "default"


def test_cli_dry_run_check_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "m.py").write_text(SRC)
    assert main(["typing-modernize", "--repo", str(tmp_path), "--target-python", "3.10", "--check"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["target_python"] == "3.10" and rep["totals"]["changes"] >= 5
    assert (tmp_path / "m.py").read_text() == SRC
    assert main(["typing-modernize", "--repo", str(tmp_path), "--target-python", "3.10", "--write",
                 "--format", "diff"]) == 0
    assert "+Alias = int | None" in capsys.readouterr().out
    assert "Alias = int | None" in (tmp_path / "m.py").read_text()
    assert main(["typing-modernize", "--repo", str(tmp_path), "--target-python", "3.10", "--check",
                 "--format", "diff"]) == 0


def test_cli_md_out_and_bad_target(tmp_path: Path) -> None:
    (tmp_path / "m.py").write_text(SRC)
    out = tmp_path / "out" / "r.md"
    assert main(["typing-modernize", "--repo", str(tmp_path), "--target-python", "3.9", "--format", "md",
                 "--out", str(out)]) == 0
    assert "typing modernize (target Python 3.9)" in out.read_text()
    assert main(["typing-modernize", "--repo", str(tmp_path), "--target-python", "nine"]) == 2
