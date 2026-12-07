"""Spec pack: migrations of Python *test* code (mock, deprecated unittest asserts, nose).

This feature adds no CLI command. It ships three MigrationSpec files under ``specs/``
that run through the normal pipeline (``ariadne plan`` / ``ariadne migrate``):

``mock-to-unittest-mock``
    The PyPI ``mock`` backport -> ``unittest.mock``. Only imports change:
    ``import mock [as m]`` -> ``from unittest import mock [as m]`` and
    ``from mock[.mock] import X`` -> ``from unittest.mock import X``, so every
    ``mock.patch`` / ``mock.MagicMock`` / ``mock.call`` usage keeps its name.

``unittest-deprecated-asserts``
    The ``TestCase`` aliases removed in Python 3.12 (``assertEquals``, ``assertNotEquals``,
    ``assertAlmostEquals``, ``assert_``, ``failUnless``, ``failIf``, ``assertRegexpMatches``,
    ``assertRaisesRegexp``, ...) -> their modern names. These are attribute calls on
    ``self`` that import analysis cannot resolve, so the files are found through their
    ``unittest`` import and renamed by whole-file (``scope="file"``) rules. In an offline
    *dry-run* plan the import line shows as skipped ("no rewrite rule") although the
    whole-file edit carries the renames; during ``migrate`` the edit's line range covers it.

``nose-to-pytest``
    ``nose.tools`` assertions -> plain ``assert`` statements (``assert_equal(a, b)`` ->
    ``assert a == b`` ...), ``assert_raises`` -> ``pytest.raises``, ``SkipTest`` ->
    ``unittest.SkipTest``, ``@attr('x')`` -> ``@pytest.mark.x``, ``set_trace()`` ->
    ``breakpoint()``; a ``from nose... import`` is dropped once its names are unused.
    Rewrites that could change precedence (arguments holding comparisons, ``and``/``or``,
    conditionals, lambdas, keyword arguments) and multi-line calls are left for review,
    as are ``@raises``, ``@with_setup`` and generator tests (the description says how).

Usage::

    ariadne plan --repo path/to/repo --spec specs/nose-to-pytest.json --offline
    ariadne migrate --repo path/to/repo --spec specs/mock-to-unittest-mock.json

From Python, ``spec_paths()`` lists the pack's files and ``load_specs()`` validates and
loads them with ``ariadne.pipeline.load_spec``.
"""
from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from ariadne.features import _spec_pack
from ariadne.features._spec_pack import register, spec_dir

if TYPE_CHECKING:
    from ariadne.core.types import MigrationSpec

__all__ = ["FEATURE", "SPECS", "load_specs", "register", "spec_dir", "spec_paths"]

FEATURE: dict[str, Any] = {
    "name": "spec-pack-testing",
    "summary": "spec pack: mock -> unittest.mock, deprecated unittest asserts, nose -> pytest",
    "commands": [],
}

SPECS: list[str] = [
    "mock-to-unittest-mock.json",
    "unittest-deprecated-asserts.json",
    "nose-to-pytest.json",
]


spec_paths = partial(_spec_pack.spec_paths, SPECS)  # absolute paths of the pack's spec files, in SPECS order


def load_specs() -> dict[str, MigrationSpec]:
    """Every spec of the pack, validated by ``pipeline.load_spec``, keyed by spec id.

    Raises ``PipelineError`` (a RuntimeError) when a file is missing or invalid.
    """
    return {s.id: s for s in _spec_pack.load(SPECS)}
