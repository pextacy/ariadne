"""Spec pack: pydantic v1 models -> the pydantic v2 API.

This feature adds no CLI command. It ships one ready-to-run MigrationSpec file in ``specs/``
and exposes it to code (``SPECS``, ``spec_paths``, ``load_pack``):

``pydantic-v1-to-v2.json``
    ``@validator`` -> ``@field_validator`` (``pre=True`` -> ``mode="before"``, ``allow_reuse=``
    dropped), ``@root_validator(pre=True)`` -> ``@model_validator(mode="before")``; in files that
    import pydantic: ``.dict()`` -> ``.model_dump()``, ``.json(<pydantic keyword>=...)`` ->
    ``.model_dump_json(...)``, ``.parse_obj``/``.from_orm`` -> ``.model_validate``,
    ``.copy(update=)`` -> ``.model_copy(update=)``, ``.construct`` -> ``.model_construct``,
    ``.update_forward_refs()`` -> ``.model_rebuild()``, ``__fields__``/``__fields_set__`` ->
    ``model_fields``/``model_fields_set``, ``Field(regex="^...")`` -> ``pattern="^..."``, and a
    simple inner ``class Config:`` -> ``model_config = pydantic.ConfigDict(...)`` with the v2
    key names. Files using ``pydantic.v1``, ``each_item=``/``always=`` validators, validators
    that take ``values``/``field``/``config`` or a ``__root__`` model stay on v1
    (``scope="keep"``) for a manual port. Post ``@root_validator``s, ``.json()`` without a
    pydantic keyword, plain ``.copy()``, ``parse_raw``, ``schema()`` and unanchored
    ``regex=`` patterns are left for review; the spec description lists the recipes and the
    v1/v2 behaviour differences.

Every rewrite equals what pydantic 2's deprecated v1 shim does, so code that already runs on
pydantic 2 behaves the same afterwards. Use it like any spec::

    ariadne plan      --repo <repo> --spec specs/pydantic-v1-to-v2.json --offline
    ariadne migrate   --repo <repo> --spec specs/pydantic-v1-to-v2.json
    ariadne spec-lint specs/pydantic-v1-to-v2.json --strict
"""
from __future__ import annotations

from functools import partial

from ariadne.features import _spec_pack
from ariadne.features._spec_pack import register, spec_dir

__all__ = ["FEATURE", "SPECS", "load_pack", "register", "spec_dir", "spec_paths"]

FEATURE = {
    "name": "spec-pack-pydantic",
    "summary": "spec pack: pydantic v1 -> v2 (validators, model_* methods, class Config -> ConfigDict, Field(regex=) -> pattern=)",
    "commands": [],
}

SPECS: list[str] = [
    "pydantic-v1-to-v2.json",
]


spec_paths = partial(_spec_pack.spec_paths, SPECS)  # absolute paths of the pack's spec files, in SPECS order
load_pack = partial(_spec_pack.load, SPECS)  # load and validate every spec of the pack; raises on a broken file
