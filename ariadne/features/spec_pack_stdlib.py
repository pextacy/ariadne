"""Spec pack: Python standard-library deprecation migrations.

This feature adds no CLI command. It ships three ready-to-run MigrationSpec files in
``specs/`` and exposes them to code (``SPECS``, ``spec_paths``, ``load_pack``):

``datetime-utcnow.json``
    ``datetime.utcnow()`` / ``datetime.utcfromtimestamp(ts)`` (deprecated in 3.12, naive)
    -> ``datetime.now(timezone.utc)`` / ``datetime.fromtimestamp(ts, timezone.utc)`` (aware).
``pkg-resources-to-importlib.json``
    ``pkg_resources`` version lookups, entry points and package data
    -> ``importlib.metadata`` / ``importlib.resources``.
``distutils-removal.json``
    ``distutils`` helpers removed in 3.12 (``find_executable``, ``LooseVersion``/``StrictVersion``,
    ``copy_tree``, ``strtobool``) -> ``shutil.which``, ``packaging.version.Version``,
    ``shutil.copytree(..., dirs_exist_ok=True)`` and a local helper.

Each spec carries index-aligned ``source_api``/``target_api``, mechanical offline rules only
where the rewrite is behaviour-preserving for the matched shape, retrieval queries, and a
description listing the semantic differences a reviewer must check. Use them like any spec::

    ariadne plan    --repo <repo> --spec specs/datetime-utcnow.json --offline
    ariadne migrate --repo <repo> --spec specs/distutils-removal.json
    ariadne spec-lint specs/pkg-resources-to-importlib.json
"""
from __future__ import annotations

from functools import partial

from ariadne.features import _spec_pack
from ariadne.features._spec_pack import register, spec_dir

__all__ = ["FEATURE", "SPECS", "load_pack", "register", "spec_dir", "spec_paths"]

FEATURE = {
    "name": "spec-pack-stdlib",
    "summary": "spec pack: datetime.utcnow -> aware UTC, pkg_resources -> importlib.metadata/resources, distutils removal",
    "commands": [],
}

SPECS: list[str] = [
    "datetime-utcnow.json",
    "pkg-resources-to-importlib.json",
    "distutils-removal.json",
]


spec_paths = partial(_spec_pack.spec_paths, SPECS)  # absolute paths of the pack's spec files, in SPECS order
load_pack = partial(_spec_pack.load, SPECS)  # load and validate every spec of the pack; raises on a broken file
