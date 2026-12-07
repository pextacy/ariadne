"""Spec pack: Python 2 leftovers to plain Python 3.

This feature adds no CLI command. It ships three ready-to-run MigrationSpec files in
``specs/`` and exposes them to code (``SPECS``, ``spec_paths``, ``load_pack``):

``six-removal.json``
    ``six`` shims -> Python 3 builtins and stdlib: ``six.string_types``/``text_type`` -> ``str``,
    ``binary_type`` -> ``bytes``, ``integer_types`` -> ``int``, ``six.iteritems(d)`` -> ``d.items()``
    (keys/values/view* too), ``six.PY3``/``PY2`` -> ``True``/``False``,
    ``six.with_metaclass(Meta, Base)`` -> ``Base, metaclass=Meta``, ``six.u``/``six.b`` literals,
    ``six.moves`` builtins, and the ``six.moves.urllib.*`` / ``six.moves.<module>`` /
    ``from six import <alias>`` imports (``from builtins import str as string_types`` keeps the
    old name bound, so the usages through it migrate with the import).
``simplejson-to-json.json``
    ``simplejson`` -> stdlib ``json`` (``dumps``/``loads``/``dump``/``load``, ``JSONDecodeError`` from
    any simplejson submodule, encoder/decoder classes, ``use_decimal=True`` on loads ->
    ``parse_float=decimal.Decimal``, ``import simplejson as json`` -> ``import json``). Calls with
    simplejson-only keywords are left for review.
``imp-to-importlib.json``
    ``imp`` (removed in 3.12) -> ``importlib``: ``imp.reload``, ``mod = imp.load_source(name, path)``
    (spec_from_file_location + module_from_spec + ``sys.modules`` + exec_module), a bare
    ``imp.find_module(name[, path])`` existence check (``find_spec`` raising ``ImportError``),
    ``imp.new_module``, ``cache_from_source``/``source_from_cache``, ``get_magic``, ``get_tag``.

Each spec has index-aligned ``source_api``/``target_api``, offline rules only for shapes whose
rewrite keeps behaviour, retrieval queries, and a description listing what is left for a
reviewer (the sites offline-rules skips, with the reason in the plan). Use them like any spec::

    ariadne plan    --repo <repo> --spec specs/six-removal.json --offline
    ariadne migrate --repo <repo> --spec specs/imp-to-importlib.json
    ariadne spec-lint specs/simplejson-to-json.json
"""
from __future__ import annotations

from functools import partial

from ariadne.features import _spec_pack
from ariadne.features._spec_pack import register, spec_dir

__all__ = ["FEATURE", "SPECS", "load_pack", "register", "spec_dir", "spec_paths"]

FEATURE = {
    "name": "spec-pack-py2",
    "summary": "spec pack: six removal, simplejson -> json, imp -> importlib (Python 2 leftovers)",
    "commands": [],
}

SPECS: list[str] = [
    "six-removal.json",
    "simplejson-to-json.json",
    "imp-to-importlib.json",
]


spec_paths = partial(_spec_pack.spec_paths, SPECS)  # absolute paths of the pack's spec files, in SPECS order
load_pack = partial(_spec_pack.load, SPECS)  # load and validate every spec of the pack; raises on a broken file
