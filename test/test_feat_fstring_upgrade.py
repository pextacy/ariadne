"""Tests for the ``fstring-upgrade`` feature (ariadne/features/fstring_upgrade.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import fstring_upgrade as fu

SRC = '''a = "hello {} and {}".format(x, y.z)
b = 'v={0!r:>10} w={1}'.format(f(x), obj.attr)
c = "%s: %r %5.2f %-8s %x%%" % (name, val, num, label, n)
d = "{name} is {age}".format(name=p.name, age=p.age)
e = "%s" % name
'''


def rewrite(src: str) -> tuple[str, list, list]:
    return fu.rewrite_source(src, ast.parse(src))


def one(src: str) -> str:
    new, changes, skipped = rewrite(src)
    assert changes, skipped
    return new


@pytest.mark.parametrize("src,expected", [
    ('x = "hello {} and {}".format(a, b.c)\n', 'x = f"hello {a} and {b.c}"\n'),
    ("x = 'v={0!r:>10} w={1}'.format(f(a), o.attr)\n", "x = f'v={f(a)!r:>10} w={o.attr}'\n"),
    ('x = "{n} is {age}".format(n=p.name, age=p.age)\n', 'x = f"{p.name} is {p.age}"\n'),
    ('x = "{0.real} {1[2]}".format(a, b)\n', 'x = f"{a.real} {b[2]}"\n'),
    ('x = "{{literal}} {}".format(a)\n', 'x = f"{{literal}} {a}"\n'),
    ('x = r"\\d{}".format(a)\n', 'x = rf"\\d{a}"\n'),
    ('x = u"{}".format(a)\n', 'x = f"{a}"\n'),
    ('x = "{0}{0}".format(a)\n', 'x = f"{a}{a}"\n'),
    ('x = "%s: %r" % (a, b)\n', 'x = f"{a}: {b!r}"\n'),
    ('x = "%5.2f|%-8s|%x%%" % (a, b, c)\n', 'x = f"{a:5.2f}|{b!s:<8}|{c:x}%"\n'),
    ('x = "%+08.3e %#o %5s %.3s" % (a, b, c, d)\n', 'x = f"{a:+08.3e} {b:#o} {c!s:>5} {d!s:.3}"\n'),
])
def test_conversions(src: str, expected: str) -> None:
    new, _, _ = rewrite(src)
    assert new == expected
    assert ast.parse(new)


@pytest.mark.parametrize("src,why", [
    ('x = "%s" % name\n', "not a tuple literal"),
    ('x = "{0}{0}".format(f())\n', "duplicate side effects"),
    ('x = "{a[k]}".format(a=d)\n', "string key"),
    ('x = "{}".format("q")\n', "string literal argument"),
    ('x = "{:{w}}".format(a, w=3)\n', "nested replacement field"),
    ('x = "%d" % (n,)\n', "truncates floats"),
    ('x = "%(a)s" % {"a": 1}\n', "mapping"),
    ('x = "{} {}".format(a)\n', "no argument"),
    ('x = "{}".format(a, b)\n', "not used"),
    ('x = "{}".format(*args)\n', "*args"),
    ('x = "{}".format(a + b)\n', "too complex"),
    ('x = "{}".format(d["k"])\n', "too complex"),
    ('x = b"%s" % (a,)\n', "x"),
    ('x = ("a" "{}").format(a)\n', "concatenated"),
    ('x = "\\N{BULLET} {}".format(a)\n', "\\N{"),
    ('x = "%s %s" % (a,)\n', "number of conversions"),
    ('x = "{} {0}".format(a)\n', "mixes"),
    ('x = "{}".format(a,  # why\n)\n', "comment"),
    ('x = "%*d" % (3, a)\n', "*"),
    ('x = "{} 100%%" % ()\n', "no conversions"),
])
def test_skips_with_reason(src: str, why: str) -> None:
    new, changes, skipped = rewrite(src)
    assert new == src and not changes
    if src.startswith('x = b"'):
        assert not skipped            # bytes % is not even a candidate
    else:
        assert why in skipped[0]["reason"], skipped


def test_nested_candidate_inner_first_then_stable() -> None:
    src = 'x = "{} {}".format(a, "{}".format(b))\n'
    new = one(src)
    assert new == 'x = "{} {}".format(a, f"{b}")\n'
    again, changes, skipped = rewrite(new)
    assert again == new and not changes and skipped


def test_idempotent_on_mixed_file() -> None:
    new = one(SRC)
    again, changes, _ = rewrite(new)
    assert again == new and changes == []


def test_token_exact_edits_preserve_surroundings() -> None:
    src = 'def f(x):\n    # keep me\n    return "{}!".format(x)  # trailing\n'
    assert one(src) == 'def f(x):\n    # keep me\n    return f"{x}!"  # trailing\n'


def test_unicode_columns() -> None:
    src = 'x = ("é", "{}".format(a))\n'
    assert one(src) == 'x = ("é", f"{a}")\n'


def test_config_disables_percent() -> None:
    src = 'x = "%s" % (a,)\ny = "{}".format(b)\n'
    new, changes, _ = fu.rewrite_source(src, ast.parse(src), {"convert_percent": False, "convert_format": True})
    assert new == 'x = "%s" % (a,)\ny = f"{b}"\n' and len(changes) == 1


def test_cli_dry_run_json_does_not_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "m.py").write_text(SRC)
    assert main(["fstring-upgrade", "--repo", str(tmp_path)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["totals"]["changes"] == 4 and rep["totals"]["skipped"] == 1 and rep["written"] is False
    assert "+a = f\"hello {x} and {y.z}\"" in rep["diff"]
    assert (tmp_path / "m.py").read_text() == SRC


def test_cli_check_write_and_rerun(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "m.py").write_text(SRC)
    assert main(["fstring-upgrade", "--repo", str(tmp_path), "--check", "--format", "diff"]) == 1
    assert capsys.readouterr().out.startswith("--- a/m.py")
    assert main(["fstring-upgrade", "--repo", str(tmp_path), "--write"]) == 0
    capsys.readouterr()
    text = (tmp_path / "m.py").read_text()
    assert 'f"{p.name} is {p.age}"' in text and 'e = "%s" % name' in text
    assert main(["fstring-upgrade", "--repo", str(tmp_path), "--check", "--format", "diff"]) == 0
    assert capsys.readouterr().out == ""


def test_cli_md_and_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "a.py").write_text(SRC)
    (tmp_path / "b.py").write_text('y = "{}".format(q)\n')
    assert main(["fstring-upgrade", "--repo", str(tmp_path), "b.py", "--format", "md"]) == 0
    out = capsys.readouterr().out
    assert "## f-string upgrade" in out and "`b.py`" in out and "a.py" not in out


def test_cli_bad_path(tmp_path: Path) -> None:
    assert main(["fstring-upgrade", "--repo", str(tmp_path), "nope.py"]) == 2
