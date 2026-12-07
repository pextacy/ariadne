"""Spec pack: the collection ABCs -> ``collections.abc``.

This feature adds no CLI command. It ships two ready-to-run MigrationSpec files in ``specs/``
and exposes them to code (``SPECS``, ``spec_paths``, ``load_pack``):

``collections-abc.json``
    ``collections.Mapping``/``MutableMapping``/``Sequence``/``Iterable``/``Callable``/... (the
    aliases removed in Python 3.10) -> ``collections.abc.*``; ``from collections import
    Mapping`` -> ``from collections.abc import Mapping``, a mixed ``from collections import
    OrderedDict, Mapping`` keeps ``OrderedDict`` and moves each ABC to its own
    ``from collections.abc import ...`` line, and ``import collections`` becomes ``import
    collections.abc`` once the file uses the submodule. The classes are the same objects, so
    the rewrite is exact.
``typing-abc-aliases.json``
    The deprecated ``typing`` aliases (PEP 585) ``typing.Mapping``/``Iterable``/``Callable``/
    ``Sequence``/... -> ``collections.abc.*`` and ``typing.AbstractSet`` ->
    ``collections.abc.Set``, the same import handling for ``from typing import ...``
    (single-line, parenthesised or backslash-continued), and ``import collections.abc`` added
    when needed. ``typing.Set``/``FrozenSet`` (aliases of builtins, not ABCs) are not touched,
    and files whose classes inherit from a subscripted alias (``class C(Mapping[K, V])``) are
    kept for review because the abc base would not make the class generic.

Use them like any spec::

    ariadne plan      --repo <repo> --spec specs/collections-abc.json --offline
    ariadne migrate   --repo <repo> --spec specs/typing-abc-aliases.json
    ariadne spec-lint specs/typing-abc-aliases.json --strict
"""
from __future__ import annotations

from functools import partial

from ariadne.features import _spec_pack
from ariadne.features._spec_pack import register, spec_dir

__all__ = ["FEATURE", "SPECS", "load_pack", "register", "spec_dir", "spec_paths"]

FEATURE = {
    "name": "spec-pack-collections-abc",
    "summary": "spec pack: collections.Mapping/Sequence/Iterable/Callable/... -> collections.abc, typing ABC aliases -> collections.abc",
    "commands": [],
}

SPECS: list[str] = [
    "collections-abc.json",
    "typing-abc-aliases.json",
]


spec_paths = partial(_spec_pack.spec_paths, SPECS)  # absolute paths of the pack's spec files, in SPECS order
load_pack = partial(_spec_pack.load, SPECS)  # load and validate every spec of the pack; raises on a broken file
