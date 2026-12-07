"""Spec pack: miscellaneous standard-library removals not covered by the other packs.

This feature adds no CLI command. It ships two ready-to-run MigrationSpec files in ``specs/``
and exposes them to code (``SPECS``, ``spec_paths``, ``load_pack``):

``stdlib-removed-functions.json``
    Module-level functions removed in Python 3.8-3.13 with an exact replacement:
    ``cgi.escape(s)`` -> ``html.escape(s, quote=False)``, ``inspect.getargspec(f).args`` ->
    ``inspect.getfullargspec(f).args`` (``.keywords`` -> ``.varkw``),
    ``base64.encodestring``/``decodestring`` -> ``encodebytes``/``decodebytes``,
    ``logging.warn`` -> ``logging.warning``, ``threading.currentThread``/``activeCount`` ->
    ``current_thread``/``active_count``, ``locale.format`` -> ``locale.format_string``,
    ``pipes.quote`` -> ``shlex.quote``, ``configparser.SafeConfigParser`` -> ``ConfigParser``,
    ``xml.etree.cElementTree`` -> ``xml.etree.ElementTree``, with the imports to match.
    ``platform.linux_distribution``, ``ssl.wrap_socket``, ``time.clock``, ``fractions.gcd`` and
    friends are found and left for review (their replacements change behaviour; the
    description gives the recipes).
``stdlib-method-aliases.json``
    Instance methods, as whole-file rules limited to distinctive shapes: ``logger.warn(`` ->
    ``logger.warning(``, ``thread.isAlive()``/``isDaemon()``/``setDaemon(x)``/``getName()``/
    ``setName(x)`` -> ``is_alive()``/``.daemon``/``.name``, ``elem.getchildren()`` ->
    ``list(elem)``, ``elem.getiterator(tag)`` -> ``list(elem.iter(tag))``, ``arr.tostring()`` ->
    ``arr.tobytes()``, ``parser.readfp(fp)`` -> ``parser.read_file(fp)``,
    ``HTMLParser().unescape(s)`` -> ``html.unescape(s)``. Files that define a method with one
    of those names are kept for review.

What the existing packs already cover (``datetime.utcnow``, ``pkg_resources``, ``distutils``,
``imp``, ``asyncio.get_event_loop``, ``optparse``, the unittest aliases, ``six``) is not
repeated here. Use them like any spec::

    ariadne plan      --repo <repo> --spec specs/stdlib-removed-functions.json --offline
    ariadne migrate   --repo <repo> --spec specs/stdlib-method-aliases.json
    ariadne spec-lint specs/stdlib-method-aliases.json --strict
"""
from __future__ import annotations

from functools import partial

from ariadne.features import _spec_pack
from ariadne.features._spec_pack import register, spec_dir

__all__ = ["FEATURE", "SPECS", "load_pack", "register", "spec_dir", "spec_paths"]

FEATURE = {
    "name": "spec-pack-misc",
    "summary": "spec pack: misc stdlib removals (cgi.escape, getargspec, encodestring, logger.warn, Thread.isAlive/setDaemon, getchildren, tostring ...)",
    "commands": [],
}

SPECS: list[str] = [
    "stdlib-removed-functions.json",
    "stdlib-method-aliases.json",
]


spec_paths = partial(_spec_pack.spec_paths, SPECS)  # absolute paths of the pack's spec files, in SPECS order
load_pack = partial(_spec_pack.load, SPECS)  # load and validate every spec of the pack; raises on a broken file
