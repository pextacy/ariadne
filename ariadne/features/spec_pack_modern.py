"""Spec pack: modernisation migrations for time zones, CLI parsing and asyncio entry points.

This feature adds no CLI command. It ships three ready-to-run MigrationSpec files in
``specs/`` and exposes them to code (``SPECS``, ``spec_paths``, ``load_pack``):

``pytz-to-zoneinfo.json``
    ``pytz.timezone``/``pytz.utc``/``UnknownTimeZoneError``/``all_timezones`` -> ``zoneinfo``
    (PEP 615). Files that use the pytz-only zone protocol (``localize``/``normalize`` on a zone,
    ``is_dst=``, ``.zone``) are pinned to pytz by a ``scope="keep"`` rule for a manual port.
``optparse-to-argparse.json``
    ``OptionParser(kw=...)``/``add_option``/``type="int"``/``%default``/``(options, args) =
    parser.parse_args()`` -> ``ArgumentParser``/``add_argument``/``type=int``/``%(default)s``/
    ``parse_known_args()``. Files using callbacks, groups, ``version=``, ``nargs=`` or parser
    introspection stay on optparse.
``asyncio-get-event-loop.json``
    ``asyncio.get_event_loop()`` inside coroutines -> ``asyncio.get_running_loop()``, and the
    script entry pattern ``loop = asyncio.get_event_loop(); loop.run_until_complete(main())``
    -> ``asyncio.run(main())`` where the file proves it safe; other uses are left for review
    with the ``new_event_loop``/``asyncio.Runner`` patterns in the description.

Each spec carries index-aligned ``source_api``/``target_api``, mechanical offline rules only
where the rewrite preserves behaviour for the matched shape, retrieval queries, and a
description listing the semantic differences a reviewer must check. Use them like any spec::

    ariadne plan    --repo <repo> --spec specs/pytz-to-zoneinfo.json --offline
    ariadne migrate --repo <repo> --spec specs/optparse-to-argparse.json
    ariadne spec-lint specs/asyncio-get-event-loop.json
"""
from __future__ import annotations

from functools import partial

from ariadne.features import _spec_pack
from ariadne.features._spec_pack import register, spec_dir

__all__ = ["FEATURE", "SPECS", "load_pack", "register", "spec_dir", "spec_paths"]

FEATURE = {
    "name": "spec-pack-modern",
    "summary": "spec pack: pytz -> zoneinfo, optparse -> argparse, deprecated asyncio.get_event_loop() -> "
               "asyncio.run / get_running_loop",
    "commands": [],
}

SPECS: list[str] = [
    "pytz-to-zoneinfo.json",
    "optparse-to-argparse.json",
    "asyncio-get-event-loop.json",
]


spec_paths = partial(_spec_pack.spec_paths, SPECS)  # absolute paths of the pack's spec files, in SPECS order
load_pack = partial(_spec_pack.load, SPECS)  # load and validate every spec of the pack; raises on a broken file
