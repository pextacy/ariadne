"""Spec pack: the NumPy 2.0 namespace removals (NEP 52) -> their replacements.

This feature adds no CLI command. It ships one ready-to-run MigrationSpec file in ``specs/``
and exposes it to code (``SPECS``, ``spec_paths``, ``load_pack``):

``numpy2-removals.json``
    ``np.float_``/``complex_``/``cfloat``/``singlecomplex``/``longfloat``/``longcomplex``/
    ``clongfloat``/``string_``/``unicode_`` -> the canonical scalar types, ``np.NaN``/``NAN`` ->
    ``np.nan``, ``np.Inf``/``Infinity``/``PINF``/``infty`` -> ``np.inf``, ``np.NINF`` ->
    ``(-np.inf)``, ``np.PZERO``/``NZERO`` -> ``0.0``/``(-0.0)``, ``np.alltrue``/``sometrue``/
    ``product``/``cumproduct``/``row_stack``/``trapz``/``round_``/``mat`` -> ``all``/``any``/
    ``prod``/``cumprod``/``vstack``/``trapezoid``/``round``/``asmatrix``, ``np.byte_bounds`` ->
    ``np.lib.array_utils.byte_bounds``, and the calls ``np.cast[T](x)`` ->
    ``np.asarray(x).astype(T)``, ``np.in1d(a, b)`` -> ``np.isin(a, b).ravel()``,
    ``np.asfarray(a)`` -> ``np.asanyarray(a, dtype=np.float64)``, ``np.msort(a)`` ->
    ``np.sort(a, axis=0)``. ``from numpy import float_`` becomes ``from numpy import float64 as
    float_`` so the usages keep their name. Files that branch on ``np.__version__`` /
    ``NumpyVersion`` are kept for review; removals without an exact replacement
    (``find_common_type``, ``safe_eval``, ``recfromcsv`` ...) are found and left for review with
    the recipe in the description, which also lists the NEP 50 promotion changes.

Use it like any spec::

    ariadne plan      --repo <repo> --spec specs/numpy2-removals.json --offline
    ariadne migrate   --repo <repo> --spec specs/numpy2-removals.json
    ariadne spec-lint specs/numpy2-removals.json --strict
"""
from __future__ import annotations

from functools import partial

from ariadne.features import _spec_pack
from ariadne.features._spec_pack import register, spec_dir

__all__ = ["FEATURE", "SPECS", "load_pack", "register", "spec_dir", "spec_paths"]

FEATURE = {
    "name": "spec-pack-numpy2",
    "summary": "spec pack: NumPy 2.0 removals (np.float_, np.NaN/np.Inf, np.product, np.in1d, np.trapz, np.cast ...) -> replacements",
    "commands": [],
}

SPECS: list[str] = [
    "numpy2-removals.json",
]


spec_paths = partial(_spec_pack.spec_paths, SPECS)  # absolute paths of the pack's spec files, in SPECS order
load_pack = partial(_spec_pack.load, SPECS)  # load and validate every spec of the pack; raises on a broken file
