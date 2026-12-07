"""Tests for the ``logging-audit`` feature (ariadne/features/logging_audit.py) and the shared
audit plumbing in ariadne/features/_logging_audit_common.py."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import _logging_audit_common as common
from ariadne.features import logging_audit as la

from _support import make_repo_files as make_repo

LIB = '''\
import logging
log = logging.getLogger(__name__)

def work(x, y):
    print("working", x)
    log.info(f"value {x!r} and {y:.2f} at 100%")
    log.debug("a %s" % (x,))
    log.warning("n={} m={}".format(x, y))
    log.info("x=" + str(x) + " done")
    log.info("lazy %s", x)
    try:
        x()
    except ValueError as e:
        log.error("failed: %s", e)
'''


def _scan(source: str, rel: str = "pkg/m.py", **kw):
    return la.scan_source(source, rel, **kw)


def _rules(source: str, rel: str = "pkg/m.py", **kw) -> list[str]:
    return [f.rule for f in _scan(source, rel, **kw)]


def test_library_file_rules() -> None:
    rules = _rules(LIB)
    assert rules.count("eager-format") == 4
    assert "print-call" in rules and "error-without-traceback" in rules
    assert "getlogger-name" not in rules  # __name__ is fine


def test_fstring_lazy_rewrite_suggestion() -> None:
    f = next(f for f in _scan(LIB) if f.line == 6)
    assert f.suggestion == "log.info('value %r and %.2f at 100%%', x, y)"


def test_percent_format_and_concat_rewrites() -> None:
    by_line = {f.line: f.suggestion for f in _scan(LIB) if f.rule == "eager-format"}
    assert by_line[7] == "log.debug('a %s', x)"
    assert by_line[8] == "log.warning('n=%s m=%s', x, y)"
    assert by_line[9] == "log.info('x=%s done', x)"


def test_lazy_call_is_not_a_finding() -> None:
    assert _rules("import logging\nlog = logging.getLogger(__name__)\nlog.info('x %s', 1)\n") == []


def test_named_format_fields_get_generic_tip() -> None:
    f = _scan("import logging\nlogger = logging.getLogger(__name__)\nlogger.info('{a}'.format(a=1))\n")[0]
    assert f.rule == "eager-format" and "pass values as arguments" in f.suggestion


def test_log_method_with_level() -> None:
    f = _scan("import logging\nlog = logging.getLogger(__name__)\nlog.log(logging.INFO, f'{x}', extra={'a': 1})\n")[0]
    assert f.suggestion == "log.log(logging.INFO, '%s', x, extra={'a': 1})"


def test_error_without_traceback_severity() -> None:
    src = ("import logging\nlog = logging.getLogger(__name__)\ntry:\n    pass\nexcept KeyError:\n    log.error('k')\n"
           "    raise\nexcept OSError:\n    log.error('o', exc_info=True)\nexcept ValueError:\n    log.critical('v')\n")
    found = [(f.line, f.severity, f.suggestion) for f in _scan(src) if f.rule == "error-without-traceback"]
    assert found == [(6, "low", "log.exception(...)"), (11, "medium", "log.critical(..., exc_info=True)")]


def test_error_in_def_nested_in_except_is_not_in_except() -> None:
    src = ("import logging\nlog = logging.getLogger(__name__)\ntry:\n    pass\nexcept Exception:\n"
           "    def cb():\n        log.error('later')\n")
    assert "error-without-traceback" not in _rules(src)


def test_exception_outside_except() -> None:
    src = "import logging\nlog = logging.getLogger(__name__)\ndef f():\n    log.exception('oops')\n"
    assert _rules(src) == ["exception-outside-except"]


def test_root_logger_and_from_import() -> None:
    src = "import logging\nfrom logging import info\nlogging.info('a')\ninfo('b')\nlogging.basicConfig()\n"
    found = [(f.rule, f.severity) for f in _scan(src)]
    assert found == [("root-logger", "low"), ("root-logger", "low")]


def test_root_logger_in_main_is_info() -> None:
    src = "import logging\ndef main():\n    logging.info('start')\n"
    assert [(f.rule, f.severity) for f in _scan(src)] == [("root-logger", "info")]


def test_deprecated_warn() -> None:
    src = "import logging\nlogger = logging.getLogger(__name__)\nlogger.warn('x')\nlogging.warn('y')\n"
    rules = _rules(src)
    assert rules.count("deprecated-warn") == 2


def test_getlogger_names() -> None:
    src = "import logging\na = logging.getLogger()\nb = logging.getLogger('app')\nc = logging.getLogger(f'{__name__}.x')\n"
    assert [f.line for f in _scan(src) if f.rule == "getlogger-name"] == [2, 3]


def test_print_allowed_in_entry_points() -> None:
    src = 'print("x")\ndef main():\n    print("y")\ndef cmd_run(a):\n    print("z")\nif __name__ == "__main__":\n    print(1)\n'
    assert [f.line for f in _scan(src)] == [1]
    assert _rules(src, "pkg/__main__.py") == []
    assert _rules(src, "scripts/tool.py") == []
    assert _rules(src, "pkg/m.py", in_test=True) == []


def test_custom_print_ok_glob_and_logger_name() -> None:
    assert _rules('print(1)\n', "tools2/x.py", opts={"print_ok_globs": ["tools2/*"]}) == []
    src = "import logging\nAUDIT.info(f'{x}')\n"
    assert _rules(src) == []
    assert _rules(src, opts={"logger_names": ["AUDIT"]}) == ["eager-format"]


def test_self_logger_attribute_and_inline_getlogger() -> None:
    src = ("import logging\nclass A:\n    def __init__(self):\n        self.lg = logging.getLogger(__name__)\n"
           "    def f(self, x):\n        self.lg.info(f'{x}')\n        logging.getLogger(__name__).debug('%s' % x)\n")
    assert _rules(src) == ["eager-format", "eager-format"]


def test_ignore_marker() -> None:
    kept = _scan('print("x")  # logging-audit: ignore\nprint("y")  # noqa\n')
    assert kept == []


def test_lazy_rewrite_none_for_complex_spec() -> None:
    node = ast.parse("f'{x:>{w}}'").body[0].value
    assert la.lazy_rewrite(node) is None


def test_mask_home_and_downgrade() -> None:
    assert common.mask_home("/Users/alice/x /home/bob/y") == "/Users/<user>/x /home/<user>/y"
    assert common.mask_home("C:\\Users\\carol\\d") == "C:\\Users\\<user>\\d"
    assert common.downgrade("high") == "medium" and common.downgrade("info") == "info"


def test_suppression_marker_uses_ast_line_numbers() -> None:
    # a form feed in a comment makes str.splitlines() count one extra line, so the marker on
    # line 3 used to hide nothing while a finding on line 4 got suppressed
    src = ("import logging\n# page\x0cbreak\nlogging.info(f'{1}')  # noqa\nlogging.info(f'{2}')\n")
    lines = [f.line for f in _scan(src) if f.rule != "root-logger"]
    assert 3 not in lines and 4 in lines


def test_string_build_kinds() -> None:
    def kind(src: str) -> str | None:
        return common.string_build(ast.parse(src).body[0].value)

    assert kind("f'a{b}'") == "fstring" and kind("f'abc'") is None
    assert kind("'a %s' % b") == "percent" and kind("'a {}'.format(b)") == "format"
    assert kind("'a' + b") == "concat" and kind("'a' + 'b'") is None and kind("a + b") is None


def test_cli_json_default_exit_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"pkg/m.py": LIB, "tests/test_m.py": 'print("t")\n'})
    assert main(["logging-audit", "--repo", str(repo)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["files_scanned"] == 2 and report["counts"]["by_rule"]["eager-format"] == 4
    assert report["stats"]["logger_calls"] == 6 and report["stats"]["files_logging"] == 1
    assert report["fail_on"] == "none" and report["ok"]
    assert {f["path"] for f in report["findings"]} == {"pkg/m.py"}


def test_cli_fail_on_and_min_severity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"pkg/m.py": LIB})
    assert main(["logging-audit", "--repo", str(repo), "--fail-on", "medium"]) == 1
    assert json.loads(capsys.readouterr().out)["failing"] == 1
    assert main(["logging-audit", "--repo", str(repo), "--fail-on", "high"]) == 0
    capsys.readouterr()
    main(["logging-audit", "--repo", str(repo), "--min-severity", "medium"])
    assert [f["rule"] for f in json.loads(capsys.readouterr().out)["findings"]] == ["error-without-traceback"]


def test_cli_text_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"pkg/m.py": LIB})
    main(["logging-audit", "--repo", str(repo), "--format", "text"])
    text = capsys.readouterr().out
    assert text.startswith("logging-audit: 6 finding(s)") and "pkg/m.py:6:5: low [eager-format]" in text
    assert "fix:  log.debug('a %s', x)" in text
    main(["logging-audit", "--repo", str(repo), "--format", "md"])
    md = capsys.readouterr().out
    assert md.startswith("# Logging audit") and "## Usage" in md and "| `eager-format` | 4 |" in md


def test_cli_disable_skip_tests_and_max(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"pkg/m.py": LIB, "tests/test_x.py": "import logging\nlogging.warn('x')\n"})
    main(["logging-audit", "--repo", str(repo), "--disable", "eager-format", "--skip-tests", "--max-findings", "1"])
    report = json.loads(capsys.readouterr().out)
    assert "eager-format" not in report["counts"]["by_rule"] and report["files_scanned"] == 1
    assert len(report["findings"]) == 1 and report["truncated"] == report["counts"]["total"] - 1


def test_cli_out_and_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": "x = 1\n", "bad.py": "def (:\n"})
    out = tmp_path / "log.md"
    assert main(["logging-audit", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    assert out.read_text().startswith("# Logging audit") and json.loads(capsys.readouterr().out)["ok"]
    main(["logging-audit", "--repo", str(repo)])
    assert json.loads(capsys.readouterr().out)["parse_errors"][0]["path"] == "bad.py"
    assert main(["logging-audit", "--repo", str(tmp_path / "nope")]) == 2
    assert main(["logging-audit", "--repo", str(repo), "--disable", "no-such-rule"]) == 2
    assert main(["logging-audit", "--repo", str(repo), "--set", 'features.logging-audit.fail_on="bogus"']) == 2


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["logging-audit", "--help"])
    assert e.value.code == 0 and "eager-format" in capsys.readouterr().out


def _rewrite(expr: str):
    return la.lazy_rewrite(ast.parse(expr, mode="eval").body)


def test_lazy_rewrite_keeps_conversions() -> None:
    assert _rewrite('f"x={x!a}"') == ("x=%a", ["x"])
    assert _rewrite('f"x={x!r:>10s}"') is None  # conversion plus spec has no %-form


def test_lazy_rewrite_refuses_escaped_closing_brace() -> None:
    assert _rewrite('"a {} }}".format(x)') is None


def test_lazy_rewrite_concat_with_placeholderless_fstring() -> None:
    assert _rewrite('f"value: " + str(x)') == ("value: %s", ["x"])
