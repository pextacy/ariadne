"""Tests for the ``raise-audit`` feature (ariadne/features/raise_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import raise_audit as rr

from _support import make_repo_files as make_repo

SAMPLE = '''\
def f(x):
    try:
        x()
    except KeyError as e:
        raise ValueError("bad")
    except OSError:
        raise RuntimeError("io")
    except TypeError:
        raise
    except AttributeError as e:
        raise e
    except IndexError as e:
        raise LookupError("x") from e
    except ZeroDivisionError:
        raise ArithmeticError("z") from None
'''


def _scan(source: str, **kw):
    return rr.scan_source(source, "pkg/m.py", **kw)


def _found(source: str, **kw) -> list[tuple[int, str, str]]:
    return [(f.line, f.rule, f.severity) for f in _scan(source, **kw)]


def test_raise_without_from() -> None:
    assert _found(SAMPLE) == [(5, "raise-without-from", "medium"), (7, "raise-without-from", "medium")]


def test_raise_without_from_suggestions() -> None:
    tips = [f.suggestion for f in _scan(SAMPLE)]
    assert tips[0].startswith("raise ValueError('bad') from e")
    assert tips[1].startswith("except OSError as err: ... raise RuntimeError('io') from err")


def test_raise_prebuilt_instance_and_type_of_caught_not_flagged() -> None:
    src = "try:\n    pass\nexcept Exception as e:\n    raise error\n"
    assert _found(src) == []


def test_bare_raise_outside_except() -> None:
    src = "def g():\n    raise\nclass C:\n    def __exit__(self, *a):\n        raise\n"
    assert _found(src) == [(2, "bare-raise-outside-except", "medium"), (5, "bare-raise-outside-except", "info")]


def test_bare_raise_in_def_nested_in_except_is_flagged() -> None:
    src = "try:\n    pass\nexcept Exception:\n    def later():\n        raise\n"
    assert [r for _, r, _ in _found(src)] == ["bare-raise-outside-except"]


def test_raise_non_exception() -> None:
    src = ("def a():\n    raise 'boom'\ndef b():\n    raise NotImplemented\ndef c(x):\n    raise f'bad {x}'\n"
           "def d():\n    raise 42\ndef e():\n    raise ('a', 'b')\ndef g():\n    raise NotImplemented('x')\n")
    found = _scan(src)
    assert [f.rule for f in found] == ["raise-non-exception"] * 6 and {f.severity for f in found} == {"high"}
    assert found[1].suggestion == "raise NotImplementedError(...)" and "NotImplementedError" in found[1].message
    assert found[0].suggestion == "raise ValueError('boom')" and "a int" in found[3].message


def test_raise_generic() -> None:
    src = "def a():\n    raise Exception('x')\ndef b():\n    raise BaseException\ndef c():\n    raise ValueError('ok')\n"
    assert _found(src) == [(2, "raise-generic", "low"), (4, "raise-generic", "low")]
    assert {f.severity for f in rr.scan_source(src, "tests/test_a.py", in_test=True)} == {"info"}


def test_swallowed_exceptions() -> None:
    src = ("try:\n    pass\nexcept:\n    pass\n"
           "try:\n    pass\nexcept Exception:\n    ...\n"
           "try:\n    pass\nexcept (BaseException, KeyError):\n    pass\n"
           "try:\n    pass\nexcept Exception:\n    log(1)\n")
    assert _found(src) == [(3, "swallowed-exception", "high"), (7, "swallowed-exception", "medium"),
                           (11, "swallowed-exception", "high")]


def test_suppress_idiom_and_continue() -> None:
    src = ("try:\n    pass\nexcept (KeyError, ValueError):\n    pass\n"
           "for i in x:\n    try:\n        pass\n    except ValueError:\n        continue\n")
    found = _scan(src)
    assert [(f.line, f.rule, f.severity) for f in found] == [(3, "suppress-idiom", "info")]
    assert found[0].suggestion == "with contextlib.suppress(KeyError, ValueError): ..."


def test_finally_swallow() -> None:
    src = ("def j():\n    try:\n        return 1\n    finally:\n        return 2\n"
           "def k(xs):\n    for x in xs:\n        try:\n            pass\n        finally:\n            break\n"
           "def l():\n    try:\n        pass\n    finally:\n        for y in range(3):\n            continue\n"
           "def m():\n    try:\n        pass\n    finally:\n        def inner():\n            return 1\n")
    assert _found(src) == [(5, "finally-swallow", "medium"), (11, "finally-swallow", "medium")]


def test_downgrade_in_tests_except_non_exception() -> None:
    src = "def a():\n    raise 'x'\ntry:\n    pass\nexcept:\n    pass\n"
    sev = {f.rule: f.severity for f in rr.scan_source(src, "tests/test_x.py", in_test=True)}
    assert sev == {"raise-non-exception": "high", "swallowed-exception": "medium"}


def test_ignore_marker_and_disabled_rule() -> None:
    assert _scan("def a():\n    raise Exception('x')  # raise-audit: ignore\n") == []
    assert _scan("def a():\n    raise Exception('x')\n", opts={"disabled_rules": ["raise-generic"]}) == []


def test_try_star_supported() -> None:
    src = "try:\n    pass\nexcept* ValueError:\n    raise RuntimeError('x')\n"
    assert [r for _, r, _ in _found(src)] == ["raise-without-from"]


def test_cli_stats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"pkg/m.py": SAMPLE})
    assert main(["raise-audit", "--repo", str(repo)]) == 0
    report = json.loads(capsys.readouterr().out)
    s = report["stats"]
    assert s["raises"] == 6 and s["handlers"] == 6 and s["chained_raises"] == 2 and s["unchained_raises"] == 2
    assert s["chaining_ratio"] == 0.5 and s["bare_raises"] == 1
    assert report["files"][0]["path"] == "pkg/m.py"


def test_cli_fail_on(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"pkg/m.py": SAMPLE})
    assert main(["raise-audit", "--repo", str(repo), "--fail-on", "medium"]) == 1
    capsys.readouterr()
    assert main(["raise-audit", "--repo", str(repo), "--fail-on", "high"]) == 0
    capsys.readouterr()
    assert main(["raise-audit", "--repo", str(repo), "--fail-on", "none"]) == 0


def test_cli_text_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"pkg/m.py": SAMPLE, "pkg/n.py": "def a():\n    raise 'x'\n"})
    main(["raise-audit", "--repo", str(repo), "--format", "text"])
    text = capsys.readouterr().out
    lines = text.splitlines()
    assert lines[0].startswith("raise-audit: 3 finding(s) in 2 file(s) (high 1, medium 2")
    assert any(line.startswith("pkg/n.py:2:5: high [raise-non-exception]") for line in lines)
    main(["raise-audit", "--repo", str(repo), "--format", "md"])
    md = capsys.readouterr().out
    assert md.startswith("# Raise / except audit") and "## Exception flow" in md and "**PASS**" not in md


def test_cli_include_exclude_and_tests(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"src/a.py": SAMPLE, "vendor/b.py": SAMPLE, "tests/test_c.py": SAMPLE})
    main(["raise-audit", "--repo", str(repo), "--exclude", "vendor/", "--skip-tests"])
    report = json.loads(capsys.readouterr().out)
    assert {f["path"] for f in report["findings"]} == {"src/a.py"} and report["files_scanned"] == 1


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["raise-audit", "--help"])
    out = capsys.readouterr().out
    assert e.value.code == 0 and "raise-without-from" in out and "exceptions" in out


def test_raise_set_suggestion_is_not_a_valueerror_of_the_set() -> None:
    f = next(f for f in _scan("raise {1, 2}\n") if f.rule == "raise-non-exception")
    assert "ValueError({1, 2})" not in f.suggestion and "a set" in f.message
