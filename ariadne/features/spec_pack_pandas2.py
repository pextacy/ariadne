"""Spec pack: pandas 2.x removals and deprecations.

This feature adds no CLI command. It ships one ready-to-run MigrationSpec file in ``specs/``
and exposes it to code (``SPECS``, ``spec_paths``, ``load_pack``):

``pandas2-deprecations.json``
    Only rewrites that keep the pandas 1.x behaviour under pandas 2 are rules (whole-file
    rules in files that import pandas, line rules on ``pd.*`` calls): ``.iteritems()`` ->
    ``.items()``, ``.is_monotonic`` -> ``.is_monotonic_increasing``, ``.applymap(f)`` ->
    ``.map(f)``, ``.fillna(method="ffill"/"bfill")`` -> ``.ffill()``/``.bfill()``,
    ``to_csv(line_terminator=)`` -> ``lineterminator=``, ``pd.read_csv(..., squeeze=True)`` ->
    ``pd.read_csv(...).squeeze("columns")``, ``error_bad_lines``/``warn_bad_lines`` ->
    ``on_bad_lines=``, ``infer_datetime_format=`` dropped, ``pd.Int64Index(x)`` ->
    ``pd.Index(x, dtype="int64")`` (UInt64/Float64 too), an explicit ``regex=True`` on
    ``.str.replace`` calls whose literal pattern holds regex metacharacters (the default
    flipped to ``False``), and ``pandas.util.testing`` assert imports -> ``pandas.testing``.
    Files that call ``.append()`` on a frame they built are kept for a manual
    ``pd.concat`` port (``scope="keep"``); ``mad``, ``lookup``, ``swapaxes``, ``date_parser=``,
    ``is_categorical_dtype`` and friends are found and left for review with the recipe in
    the description, which also lists the pandas 2 behaviour changes (numeric_only defaults,
    Copy-on-Write, strict datetime parsing).

Use it like any spec::

    ariadne plan      --repo <repo> --spec specs/pandas2-deprecations.json --offline
    ariadne migrate   --repo <repo> --spec specs/pandas2-deprecations.json
    ariadne spec-lint specs/pandas2-deprecations.json --strict
"""
from __future__ import annotations

from functools import partial

from ariadne.features import _spec_pack
from ariadne.features._spec_pack import register, spec_dir

__all__ = ["FEATURE", "SPECS", "load_pack", "register", "spec_dir", "spec_paths"]

FEATURE = {
    "name": "spec-pack-pandas2",
    "summary": "spec pack: pandas 2.x removals/deprecations (iteritems, squeeze=, error_bad_lines=, applymap, str.replace regex default ...)",
    "commands": [],
}

SPECS: list[str] = [
    "pandas2-deprecations.json",
]


spec_paths = partial(_spec_pack.spec_paths, SPECS)  # absolute paths of the pack's spec files, in SPECS order
load_pack = partial(_spec_pack.load, SPECS)  # load and validate every spec of the pack; raises on a broken file
