"""Tests for the collections.abc spec pack (collections aliases and typing ABC aliases): the specs
load and lint, every rule is exercised by before/after cases through the offline planner, and
planned code imports and behaves like the original."""
from __future__ import annotations

import collections.abc
import json
import re
from pathlib import Path
from typing import Any

import pytest

from ariadne import cli
from ariadne.features import spec_pack_collections_abc as pack
from ariadne.features.spec_test import Case, compile_indexed, run_cases
from ariadne.pipeline import load_spec

from _support import dedent as _d, exec_module_isolated as _exec, make_package_repo as _make_repo, planned_texts as _planned

ABC = ["Awaitable", "Coroutine", "AsyncIterable", "AsyncIterator", "AsyncGenerator", "Hashable", "Iterable",
       "Iterator", "Generator", "Reversible", "Sized", "Container", "Callable", "Collection", "Set", "MutableSet",
       "Mapping", "MutableMapping", "MappingView", "KeysView", "ItemsView", "ValuesView", "Sequence",
       "MutableSequence"]
TYPING_ABC = [n for n in ABC if n != "Set"]


COLLECTIONS_CASES: dict[str, tuple[str, str]] = {
    "attribute-and-import": ('''
        import collections

        def is_map(x):
            return isinstance(x, collections.Mapping) and not isinstance(x, collections.Sequence)
        ''', '''
        import collections.abc

        def is_map(x):
            return isinstance(x, collections.abc.Mapping) and not isinstance(x, collections.abc.Sequence)
        '''),
    "other-collections-names-untouched": ('''
        import collections
        d = collections.OrderedDict()
        ''', '''
        import collections
        d = collections.OrderedDict()
        '''),
    "missing-submodule-import-added": ('''
        import collections
        c = collections.abc.Mapping
        ''', '''
        import collections.abc
        c = collections.abc.Mapping
        '''),
    "import-collections-kept-when-abc-already-imported": ('''
        import collections
        import collections.abc
        x = collections.Iterable
        ''', '''
        import collections
        import collections.abc
        x = collections.abc.Iterable
        '''),
    "from-import-only-abcs": ('''
        from collections import Mapping, Sequence as Seq
        x = (Mapping, Seq)
        ''', '''
        from collections.abc import Mapping, Sequence as Seq
        x = (Mapping, Seq)
        '''),
    "from-import-parenthesised": ('''
        from collections import (
            OrderedDict,
            Mapping,
            defaultdict,
        )
        x = (OrderedDict, Mapping, defaultdict)
        ''', '''
        from collections import (
            OrderedDict,
            defaultdict,
        )
        from collections.abc import Mapping
        x = (OrderedDict, Mapping, defaultdict)
        '''),
    "from-import-several-mixed": ('''
        from collections import Mapping, OrderedDict, Callable as C
        x = (Mapping, OrderedDict, C)
        ''', '''
        from collections import OrderedDict
        from collections.abc import Callable as C
        from collections.abc import Mapping
        x = (Mapping, OrderedDict, C)
        '''),
    "bytestring-left-for-review": ('''
        import collections
        x = collections.ByteString
        ''', '''
        import collections
        x = collections.ByteString
        '''),
}
for _n in ABC:
    COLLECTIONS_CASES[f"mixed-{_n}"] = (f"from collections import OrderedDict, {_n}\nx = {_n}",
                                        f"from collections import OrderedDict\nfrom collections.abc import {_n}\nx = {_n}")

TYPING_CASES: dict[str, tuple[str, str]] = {
    "attributes-get-import-collections-abc": ('''
        import typing

        def f(x: typing.Mapping[str, int], s: typing.AbstractSet[int]) -> typing.Iterable[str]:
            return iter(x)
        ''', '''
        import typing
        import collections.abc

        def f(x: collections.abc.Mapping[str, int], s: collections.abc.Set[int]) -> collections.abc.Iterable[str]:
            return iter(x)
        '''),
    "existing-import-collections-upgraded": ('''
        import collections
        import typing

        Cb = typing.Callable[[int], str]
        d = collections.OrderedDict()
        ''', '''
        import collections.abc
        import typing

        Cb = collections.abc.Callable[[int], str]
        d = collections.OrderedDict()
        '''),
    "from-import-only-abcs": ('''
        from typing import Iterator, Sequence
        def f(x: Sequence[int]) -> Iterator[int]:
            return iter(x)
        ''', '''
        from collections.abc import Iterator, Sequence
        def f(x: Sequence[int]) -> Iterator[int]:
            return iter(x)
        '''),
    "backslash-continued-import": ('''
        from typing import Any, Iterable, List, Mapping, NamedTuple, \\
            Optional
        def f(a: Iterable[Any], m: Mapping[str, List[int]]) -> Optional[NamedTuple]:
            return None
        ''', '''
        from typing import Any, List, NamedTuple, \\
            Optional
        from collections.abc import Iterable
        from collections.abc import Mapping
        def f(a: Iterable[Any], m: Mapping[str, List[int]]) -> Optional[NamedTuple]:
            return None
        '''),
    "name-alone-on-a-continuation-line": ('''
        from typing import Any, Callable, Dict, \\
            MutableMapping, \\
            Optional, cast
        x: Optional[MutableMapping[str, Callable[..., Any]]] = cast(Dict, {})
        ''', '''
        from typing import Any, Dict, \\
            Optional, cast
        from collections.abc import Callable
        from collections.abc import MutableMapping
        x: Optional[MutableMapping[str, Callable[..., Any]]] = cast(Dict, {})
        '''),
    "parenthesised-one-per-line": ('''
        from typing import (
            Any,
            Iterable,
            Mapping,
            Optional,
        )
        x: Optional[Mapping[str, Iterable[Any]]] = None
        ''', '''
        from typing import (
            Any,
            Optional,
        )
        from collections.abc import Iterable
        from collections.abc import Mapping
        x: Optional[Mapping[str, Iterable[Any]]] = None
        '''),
    "last-name-after-backslash": ('''
        from typing import Any, \\
            Mapping
        x: Mapping[str, Any] = {}
        ''', '''
        from typing import Any
        from collections.abc import Mapping
        x: Mapping[str, Any] = {}
        '''),
    "builtin-aliases-untouched": ('''
        import typing
        a: typing.Set[int] = set()
        b: typing.List[int] = []
        c: typing.Dict[str, int] = {}
        ''', '''
        import typing
        a: typing.Set[int] = set()
        b: typing.List[int] = []
        c: typing.Dict[str, int] = {}
        '''),
    "keep-generic-subclass": ('''
        from typing import Mapping, TypeVar
        K = TypeVar("K")
        class Registry(Mapping[K, int]):
            pass
        ''', '''
        from typing import Mapping, TypeVar
        K = TypeVar("K")
        class Registry(Mapping[K, int]):
            pass
        '''),
}
for _n in TYPING_ABC:
    TYPING_CASES[f"mixed-{_n}"] = (f"from typing import Any, {_n}\nx: {_n}[Any]",
                                   f"from typing import Any\nfrom collections.abc import {_n}\nx: {_n}[Any]")

CASES = {"collections-abc": COLLECTIONS_CASES, "typing-abc-aliases": TYPING_CASES}
ALL = [(spec_id, name) for spec_id, cases in CASES.items() for name in sorted(cases)]


def _case(spec_id: str, name: str) -> Case:
    before, after = CASES[spec_id][name]
    return Case(name, _d(before), _d(after))


def _spec(spec_id: str) -> Any:
    return load_spec(pack.spec_dir() / f"{spec_id}.json")


REPO_FILES = {
    "lib/registry.py": '''
        """A registry written before Python 3.10."""
        import collections
        from collections import OrderedDict, MutableMapping


        class Registry(MutableMapping):
            def __init__(self):
                self._data = OrderedDict()

            def __getitem__(self, key):
                return self._data[key]

            def __setitem__(self, key, value):
                if not isinstance(value, collections.Callable):
                    raise TypeError("callable expected")
                self._data[key] = value

            def __delitem__(self, key):
                del self._data[key]

            def __iter__(self):
                return iter(self._data)

            def __len__(self):
                return len(self._data)


        def flatten(items):
            out = []
            for item in items:
                if isinstance(item, collections.Iterable) and not isinstance(item, str):
                    out.extend(flatten(item))
                else:
                    out.append(item)
            return out
        ''',
    "lib/typed.py": '''
        import typing
        from typing import Any, Dict, Iterator, Optional


        def keys(m: typing.Mapping[str, Any]) -> Iterator[str]:
            return iter(m)


        def first(xs: typing.Sequence[int]) -> Optional[int]:
            return xs[0] if xs else None


        def count(d: Dict[str, int]) -> int:
            return len(d)
        ''',
}


def _plan(tmp_path: Path, spec_id: str, repo: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    run_dir = tmp_path / f"run-{spec_id}"
    rc = cli.main(["plan", "--repo", str(repo), "--spec", str(pack.spec_dir() / f"{spec_id}.json"), "--offline",
                   "--run-dir", str(run_dir), "--set", f"report.out_dir={tmp_path / 'out'}"])
    assert rc == 0
    capsys.readouterr()
    return run_dir


def test_feature_contract_and_specs_load() -> None:
    assert pack.FEATURE["name"] == "spec-pack-collections-abc" and pack.FEATURE["commands"] == []
    pack.register(object())
    specs = pack.load_pack()
    assert [s.id + ".json" for s in specs] == pack.SPECS == ["collections-abc.json", "typing-abc-aliases.json"]
    assert all(p.is_file() for p in pack.spec_paths())


@pytest.mark.parametrize("spec_id", sorted(CASES))
def test_spec_shape_and_rules_compile(spec_id: str) -> None:
    spec = _spec(spec_id)
    assert len(spec.source_api) == len(spec.target_api) == len(set(spec.source_api))
    assert all(s != t for s, t in zip(spec.source_api, spec.target_api, strict=True))
    assert len(spec.queries) >= 5 and "SEMANTIC DIFFERENCES" in spec.description
    for rule in spec.rules:
        assert rule["scope"] in ("line", "import", "file", "keep") and rule["note"]
        re.compile(rule.get("match") or rule["file_match"], re.MULTILINE)
    assert len(compile_indexed(spec)) == len(spec.rules)


@pytest.mark.parametrize("spec_id", sorted(CASES))
def test_targets_are_the_same_objects_as_the_sources(spec_id: str) -> None:
    import typing

    spec = _spec(spec_id)
    for src, dst in zip(spec.source_api, spec.target_api, strict=True):
        target = getattr(collections.abc, dst.rsplit(".", 1)[1])
        if spec_id == "typing-abc-aliases":
            assert typing.get_origin(getattr(typing, src.rsplit(".", 1)[1])) is target
        else:
            assert isinstance(target, type)


@pytest.mark.parametrize("spec_id", sorted(CASES))
def test_spec_lint_strict_is_clean(spec_id: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["spec-lint", str(pack.spec_dir() / f"{spec_id}.json"), "--strict"]) == 0, \
        capsys.readouterr().out


def test_specs_validate_and_features_list_the_pack(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["specs", "validate"])
    report = json.loads(capsys.readouterr().out)
    mine = {r["id"]: r for r in report["results"] if r["id"] in CASES}
    assert set(mine) == set(CASES) and all(r["ok"] and not r["warnings"] for r in mine.values())
    assert cli.main(["features"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert {f["module"]: f for f in cat["features"]}["spec_pack_collections_abc"]["commands"] == []


@pytest.mark.parametrize(("spec_id", "name"), ALL)
def test_rule_case_through_the_offline_planner(spec_id: str, name: str) -> None:
    report = run_cases(_spec(spec_id), [_case(spec_id, name)], "planner")
    assert report["n_failed"] == 0, report["results"][0]["diff"]


@pytest.mark.parametrize("spec_id", sorted(CASES))
def test_every_rule_is_covered(spec_id: str) -> None:
    report = run_cases(_spec(spec_id), [_case(spec_id, n) for n in sorted(CASES[spec_id])], "rules")
    assert report["coverage"]["unmatched"] == [], report["coverage"]["unmatched"]


def test_generic_subclass_is_kept() -> None:
    report = run_cases(_spec("typing-abc-aliases"), [_case("typing-abc-aliases", "keep-generic-subclass")])
    assert report["results"][0]["kept"]


def test_collections_plan_rewrites_and_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _make_repo(tmp_path / "repo", REPO_FILES)
    run_dir = _plan(tmp_path, "collections-abc", repo, capsys)
    sites = {(s["path"], s["line"]) for s in json.loads((run_dir / "sites.json").read_text())}
    assert sites == {("lib/registry.py", n) for n in (2, 3, 6, 14, 31)}
    planned = _planned(run_dir, repo)
    assert set(planned) == {"lib/registry.py"}
    text = planned["lib/registry.py"]
    assert "import collections.abc\n" in text
    assert "from collections import OrderedDict\nfrom collections.abc import MutableMapping" in text
    assert "collections.Callable" not in text and "collections.abc.Iterable" in text
    ns = _exec(text, monkeypatch, "fixture_coll_registry")
    reg = ns["Registry"]()
    reg["a"] = len
    assert isinstance(reg, collections.abc.MutableMapping) and list(reg) == ["a"]
    with pytest.raises(TypeError):
        reg["b"] = 3
    assert ns["flatten"]([1, [2, (3, "ab")]]) == [1, 2, 3, "ab"]


def test_typing_plan_rewrites_and_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _make_repo(tmp_path / "repo", REPO_FILES)
    run_dir = _plan(tmp_path, "typing-abc-aliases", repo, capsys)
    sites = {(s["path"], s["line"]) for s in json.loads((run_dir / "sites.json").read_text())}
    assert sites == {("lib/typed.py", n) for n in (1, 2, 5, 9)}
    planned = _planned(run_dir, repo)
    text = planned["lib/typed.py"]
    assert "typing.Mapping" not in text and "typing.Sequence" not in text
    assert "import collections.abc" in text and "from collections.abc import Iterator" in text
    assert "from typing import Any, Dict, Optional" in text
    ns = _exec(text, monkeypatch, "fixture_typing_typed")
    assert list(ns["keys"]({"a": 1})) == ["a"] and ns["first"]([4]) == 4 and ns["count"]({"x": 1}) == 1
    assert ns["keys"].__annotations__["m"] == collections.abc.Mapping[str, Any]
    assert ns["keys"].__annotations__["return"] == collections.abc.Iterator[str]
