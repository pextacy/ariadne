"""Deprecated / removed standard-library modules and APIs for ``stdlib-removals``.

``(deprecated_in, removed_in, replacement)`` per name. ``removed_in`` is ``None`` when no removal is
scheduled. Versions are ``"3.X"`` strings. ``METHODS`` are attribute names matched on any receiver
(reported with ``confidence: heuristic`` unless the receiver is ``self``/``cls`` for test aliases).
"""
from __future__ import annotations

Row = tuple[str | None, str | None, str]

_DEAD_313 = "PEP 594 dead battery"
MODULES: dict[str, Row] = {
    # PEP 594, removed in 3.13
    "aifc": ("3.11", "3.13", f"{_DEAD_313}: third-party audio libraries"),
    "audioop": ("3.11", "3.13", f"{_DEAD_313}: audioop-lts / numpy"),
    "cgi": ("3.11", "3.13", f"{_DEAD_313}: urllib.parse.parse_qsl, email.message, multipart"),
    "cgitb": ("3.11", "3.13", f"{_DEAD_313}: traceback / logging"),
    "chunk": ("3.11", "3.13", f"{_DEAD_313}: manual struct parsing"),
    "crypt": ("3.11", "3.13", f"{_DEAD_313}: hashlib, passlib, bcrypt"),
    "imghdr": ("3.11", "3.13", f"{_DEAD_313}: filetype / puremagic / Pillow"),
    "mailcap": ("3.11", "3.13", f"{_DEAD_313}: mimetypes"),
    "msilib": ("3.11", "3.13", f"{_DEAD_313}: no stdlib replacement"),
    "nis": ("3.11", "3.13", f"{_DEAD_313}: no stdlib replacement"),
    "nntplib": ("3.11", "3.13", f"{_DEAD_313}: third-party NNTP clients"),
    "ossaudiodev": ("3.11", "3.13", f"{_DEAD_313}: no stdlib replacement"),
    "pipes": ("3.11", "3.13", f"{_DEAD_313}: subprocess, shlex.quote"),
    "sndhdr": ("3.11", "3.13", f"{_DEAD_313}: filetype / puremagic"),
    "spwd": ("3.11", "3.13", f"{_DEAD_313}: python-pam"),
    "sunau": ("3.11", "3.13", f"{_DEAD_313}: third-party audio libraries"),
    "telnetlib": ("3.11", "3.13", f"{_DEAD_313}: telnetlib3 / Exscript"),
    "uu": ("3.11", "3.13", f"{_DEAD_313}: base64 / binascii"),
    "xdrlib": ("3.11", "3.13", f"{_DEAD_313}: struct"),
    "lib2to3": ("3.11", "3.13", "ast / libcst / parso"),
    "tkinter.tix": ("3.6", "3.13", "tkinter.ttk"),
    # removed in 3.12
    "asynchat": ("3.6", "3.12", "asyncio streams"),
    "asyncore": ("3.6", "3.12", "asyncio"),
    "smtpd": ("3.6", "3.12", "aiosmtpd"),
    "imp": ("3.4", "3.12", "importlib"),
    "distutils": ("3.10", "3.12", "setuptools, packaging, shutil, sysconfig"),
    # older removals
    "binhex": ("3.9", "3.11", "base64 / binascii"),
    "formatter": ("3.4", "3.10", "no stdlib replacement"),
    "parser": ("3.9", "3.10", "ast"),
    "symbol": ("3.9", "3.10", "ast / token"),
    "macpath": ("3.7", "3.8", "posixpath"),
    "dummy_threading": ("3.7", "3.9", "threading"),
    "_dummy_thread": ("3.7", "3.9", "_thread"),
    # deprecated, no removal scheduled (or soft-deprecated)
    "sre_compile": ("3.11", None, "re"),
    "sre_constants": ("3.11", None, "re"),
    "sre_parse": ("3.11", None, "re"),
    "optparse": ("3.2", None, "argparse (soft-deprecated, still maintained)"),
    "getopt": ("3.13", None, "argparse (soft-deprecated, still maintained)"),
    "typing.io": ("3.8", "3.13", "typing (IO, TextIO, BinaryIO)"),
    "typing.re": ("3.8", "3.13", "typing (Pattern, Match) / re"),
    "pkg_resources": ("3.12", None, "importlib.metadata / importlib.resources (setuptools, not stdlib)"),
}

_ABC = "collections.abc.{}"
APIS: dict[str, Row] = {
    "asyncio.coroutine": ("3.8", "3.11", "async def"),
    "asyncio.get_event_loop": ("3.10", None, "asyncio.get_running_loop / asyncio.run"),
    "asyncio.set_event_loop_policy": ("3.14", "3.16", "asyncio.run(loop_factory=...)"),
    "inspect.getargspec": ("3.0", "3.11", "inspect.signature / inspect.getfullargspec"),
    "inspect.formatargspec": ("3.5", "3.11", "inspect.signature"),
    "inspect.getmoduleinfo": ("3.3", "3.6", "inspect.getmodulename"),
    "configparser.SafeConfigParser": ("3.2", "3.12", "configparser.ConfigParser"),
    "configparser.ParsingError.filename": ("3.2", "3.12", "ParsingError.source"),
    "datetime.datetime.utcnow": ("3.12", None, "datetime.datetime.now(datetime.timezone.utc)"),
    "datetime.datetime.utcfromtimestamp": ("3.12", None, "datetime.datetime.fromtimestamp(ts, datetime.timezone.utc)"),
    "time.clock": ("3.3", "3.8", "time.perf_counter / time.process_time"),
    "platform.linux_distribution": ("3.5", "3.8", "distro (third-party) / platform.freedesktop_os_release"),
    "platform.dist": ("3.5", "3.8", "distro (third-party) / platform.freedesktop_os_release"),
    "cgi.escape": ("3.2", "3.8", "html.escape"),
    "base64.encodestring": ("3.1", "3.9", "base64.encodebytes"),
    "base64.decodestring": ("3.1", "3.9", "base64.decodebytes"),
    "sys.setcheckinterval": ("3.2", "3.9", "sys.setswitchinterval"),
    "sys.getcheckinterval": ("3.2", "3.9", "sys.getswitchinterval"),
    "os.errno": ("3.7", "3.7", "errno"),
    "gettext.lgettext": ("3.8", "3.11", "gettext.gettext"),
    "gettext.ldgettext": ("3.8", "3.11", "gettext.dgettext"),
    "gettext.lngettext": ("3.8", "3.11", "gettext.ngettext"),
    "gettext.bind_textdomain_codeset": ("3.8", "3.11", "remove the call"),
    "binascii.b2a_hqx": ("3.9", "3.11", "no replacement"),
    "binascii.a2b_hqx": ("3.9", "3.11", "no replacement"),
    "locale.format": ("3.7", "3.12", "locale.format_string"),
    "locale.getdefaultlocale": ("3.11", "3.15", "locale.setlocale / locale.getlocale / locale.getencoding"),
    "ssl.wrap_socket": ("3.7", "3.12", "ssl.SSLContext.wrap_socket"),
    "ssl.match_hostname": ("3.7", "3.12", "SSLContext hostname checking"),
    "ssl.RAND_pseudo_bytes": ("3.6", "3.12", "ssl.RAND_bytes / os.urandom"),
    "importlib.find_loader": ("3.4", "3.12", "importlib.util.find_spec"),
    "pkgutil.ImpImporter": ("3.3", "3.12", "importlib"),
    "pkgutil.ImpLoader": ("3.3", "3.12", "importlib"),
    "unittest.findTestCases": ("3.11", "3.13", "unittest.TestLoader.loadTestsFromModule"),
    "unittest.makeSuite": ("3.11", "3.13", "unittest.TestLoader.loadTestsFromTestCase"),
    "unittest.getTestCaseNames": ("3.11", "3.13", "unittest.TestLoader.getTestCaseNames"),
    "typing.ByteString": ("3.9", "3.14", "collections.abc.Buffer / bytes | bytearray"),
    "typing.Text": ("3.11", None, "str"),
    "ast.Num": ("3.8", "3.14", "ast.Constant"),
    "ast.Str": ("3.8", "3.14", "ast.Constant"),
    "ast.Bytes": ("3.8", "3.14", "ast.Constant"),
    "ast.NameConstant": ("3.8", "3.14", "ast.Constant"),
    "ast.Ellipsis": ("3.8", "3.14", "ast.Constant"),
    "xml.etree.cElementTree": ("3.3", "3.9", "xml.etree.ElementTree"),
    "threading.currentThread": ("3.10", None, "threading.current_thread"),
    "threading.activeCount": ("3.10", None, "threading.active_count"),
    "html.parser.HTMLParser.unescape": ("3.4", "3.9", "html.unescape"),
    "codecs.open": ("3.14", None, "open()"),
    "logging.warn": ("3.3", "3.13", "logging.warning"),
    **{f"collections.{n}": ("3.3", "3.10", _ABC.format(n)) for n in (
        "Mapping", "MutableMapping", "Sequence", "MutableSequence", "Set", "MutableSet", "Iterable", "Iterator",
        "Callable", "Container", "Hashable", "Sized", "Generator", "Awaitable", "Coroutine", "AsyncIterable",
        "AsyncIterator", "ByteString", "ItemsView", "KeysView", "ValuesView", "MappingView", "Reversible",
        "AsyncGenerator", "Collection")},
}

# method names, matched on any receiver; ``test_alias`` ones are TestCase aliases
TEST_ALIASES: dict[str, str] = {
    "assertEquals": "assertEqual", "assertNotEquals": "assertNotEqual", "assertAlmostEquals": "assertAlmostEqual",
    "assertNotAlmostEquals": "assertNotAlmostEqual", "assert_": "assertTrue", "failUnless": "assertTrue",
    "failIf": "assertFalse", "failUnlessEqual": "assertEqual", "failIfEqual": "assertNotEqual",
    "failUnlessRaises": "assertRaises", "failUnlessAlmostEqual": "assertAlmostEqual",
    "failIfAlmostEqual": "assertNotAlmostEqual", "assertRegexpMatches": "assertRegex",
    "assertNotRegexpMatches": "assertNotRegex", "assertRaisesRegexp": "assertRaisesRegex",
    "assertDictContainsSubset": "assertLessEqual(subset.items(), d.items())",
}
METHODS: dict[str, tuple[str, Row]] = {
    **{name: (f"unittest.TestCase.{name}", ("3.2", "3.12", f"self.{new}")) for name, new in TEST_ALIASES.items()},
    "readfp": ("configparser.RawConfigParser.readfp", ("3.2", "3.12", "read_file")),
    "getchildren": ("xml.etree.ElementTree.Element.getchildren", ("3.2", "3.9", "list(elem)")),
    "getiterator": ("xml.etree.ElementTree.Element.getiterator", ("3.2", "3.9", "elem.iter()")),
    "isAlive": ("threading.Thread.isAlive", ("3.8", "3.9", "is_alive()")),
    "isSet": ("threading.Event.isSet", ("3.10", None, "is_set()")),
    "setDaemon": ("threading.Thread.setDaemon", ("3.10", None, "thread.daemon = True")),
    "warn": ("logging.Logger.warn", ("3.3", "3.13", "warning()")),
}
