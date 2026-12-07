"""Tests for the ``sql-audit`` feature (ariadne/features/sql_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import sql_audit as sa

from _support import make_repo_files as make_repo

RISKY = '''\
import sqlite3

def find(cur, uid, name):
    cur.execute(f"SELECT * FROM users WHERE id = {uid} AND name = '{name}'")
    cur.execute("SELECT * FROM users WHERE id = %s" % uid)
    cur.execute("DELETE FROM t WHERE id = {}".format(uid))
    cur.execute("SELECT * FROM t WHERE n = '" + name + "'")
    cur.execute("SELECT * FROM t WHERE id = ?", (uid,))
    cur.execute("SELECT 1")
'''


def _scan(source: str, **kw):
    return sa.scan_source(source, "db.py", **kw)


def _by_line(source: str, **kw) -> dict[int, tuple[str, str]]:
    return {f.line: (f.rule, f.severity) for f in _scan(source, **kw)}


def test_four_dynamic_kinds_are_high() -> None:
    assert _by_line(RISKY) == {4: ("sql-fstring", "high"), 5: ("sql-percent-format", "high"),
                               6: ("sql-format", "high"), 7: ("sql-concat", "high")}


def test_parameterized_suggestions_sqlite_style() -> None:
    tips = {f.line: f.suggestion for f in _scan(RISKY)}
    assert tips[4] == "execute('SELECT * FROM users WHERE id = ? AND name = ?', (uid, name))"
    assert tips[5] == "execute('SELECT * FROM users WHERE id = ?', (uid,))"
    assert tips[6] == "execute('DELETE FROM t WHERE id = ?', (uid,))"
    assert tips[7] == "execute('SELECT * FROM t WHERE n = ?', (name,))"


def test_psycopg_placeholder_style() -> None:
    src = "import psycopg2\ndef f(cur, a):\n    cur.execute(f'UPDATE t SET a = {a}')\n"
    assert _scan(src)[0].suggestion == "execute('UPDATE t SET a = %s', (a,))"


def test_sqlalchemy_text_named_params() -> None:
    src = "from sqlalchemy import text\ndef f(conn, name):\n    conn.execute(text(f'select * from t where a = {name}'))\n"
    findings = _scan(src)
    assert len(findings) == 1 and findings[0].rule == "sql-fstring"
    assert findings[0].suggestion == "execute(text('select * from t where a = :name'), {'name': name})"


def test_text_with_bind_params_is_ok() -> None:
    src = "import sqlalchemy as sa\ndef f(conn, n):\n    conn.execute(sa.text('select * from t where a = :a'), {'a': n})\n"
    assert _scan(src) == []


def test_unimported_text_is_not_a_sink() -> None:
    assert _scan("def f(x):\n    text(f'select * from t where a = {x}')\n") == []


def test_identifier_kept_inline_with_allow_list_hint() -> None:
    src = "def f(cur, table, uid):\n    cur.execute(f'SELECT * FROM {table} WHERE id = {uid}')\n"
    f = _scan(src)[0]
    assert f.severity == "high" and f.suggestion.startswith("execute('SELECT * FROM {table} WHERE id = ?', (uid,))")
    assert "allow-list" in f.suggestion


def test_placeholder_join_and_constants_are_low() -> None:
    src = ("SCHEMA = 3\nTABLES = ('a', 'b')\ndef f(cur, ids):\n"
           "    cur.execute(f\"SELECT * FROM t WHERE id IN ({','.join('?' * len(ids))})\", ids)\n"
           "    cur.execute(f'PRAGMA user_version = {SCHEMA}')\n"
           "    for t in TABLES:\n        marks = ','.join('?' * 3)\n"
           "        cur.executemany(f'INSERT INTO {t} VALUES ({marks})', [])\n")
    assert {f.severity for f in _scan(src)} == {"low"} and len(_scan(src)) == 3


def test_tuple_unpacked_fragment_is_benign() -> None:
    src = ("TABLES = ('a',)\ndef f(con, rid):\n    where, args = (' WHERE r = ?', (rid,)) if rid else ('', ())\n"
           "    return [con.execute(f'SELECT count(*) FROM {t}{where}', args) for t in TABLES]\n")
    assert [f.severity for f in _scan(src)] == ["low"]


def test_indirect_through_variable() -> None:
    src = ("def f(cur, name):\n    q = f'UPDATE t SET a = {name}'\n    cur.execute(q)\n"
           "    s = 'SELECT * FROM t WHERE 1=1'\n    s += ' AND x = ' + name\n    cur.executemany(s, [])\n")
    found = _scan(src)
    assert [(f.line, f.rule, f.severity) for f in found] == [(3, "sql-indirect", "high"), (6, "sql-indirect", "high")]
    assert found[0].suggestion == "execute('UPDATE t SET a = ?', (name,))"
    assert "through variable 's'" in found[1].message


def test_non_sql_dynamic_string_is_ignored() -> None:
    assert _scan("def f(cur, x):\n    cur.execute(f'hello {x}')\n") == []


def test_django_raw_extra_and_rawsql() -> None:
    src = ("from django.db.models.expressions import RawSQL\ndef f(M, q):\n"
           "    M.objects.raw(f'SELECT * FROM app_m WHERE name = {q}')\n"
           "    M.objects.extra(where=[f\"name = '{q}'\"])\n"
           "    RawSQL('SELECT id FROM t WHERE a = %s' % q, ())\n")
    assert [f.line for f in _scan(src)] == [3, 4, 5]


def test_pandas_read_sql_and_keyword_sql() -> None:
    src = "import pandas as pd\ndef f(con, d):\n    pd.read_sql(sql=f'SELECT * FROM t WHERE d = {d}', con=con)\n"
    assert [f.rule for f in _scan(src)] == ["sql-fstring"]


def test_test_files_downgraded() -> None:
    assert {f.severity for f in sa.scan_source(RISKY, "tests/test_db.py", in_test=True)} == {"medium"}


def test_extra_sinks_and_ignore_markers() -> None:
    src = "def f(db, x):\n    db.run_query(f'SELECT * FROM t WHERE a = {x}')\n"
    assert _scan(src) == []
    assert len(_scan(src, opts={"extra_sinks": ["run_query"]})) == 1
    marked = "def f(c, x):\n    c.execute(f'SELECT * FROM t WHERE a = {x}')  # nosec\n"
    assert _scan(marked) == []


def test_looks_like_sql() -> None:
    assert sa.looks_like_sql("select a from b") and sa.looks_like_sql("  INSERT INTO t")
    assert sa.looks_like_sql(" WHERE x = ") and not sa.looks_like_sql("hello world")


def test_cli_stats_and_default_exit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"app/db.py": RISKY, "app/ok.py": "x = 1\n"})
    assert main(["sql-audit", "--repo", str(repo)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["stats"]["sql_calls"] == 6 and report["stats"]["parameterized"] == 1
    assert report["stats"]["literal"] == 1 and report["stats"]["dynamic"] == 4
    assert report["files"] == [{"path": "app/db.py", "sql_calls": 6, "parameterized": 1, "literal": 1, "dynamic": 4,
                                "unknown": 0}]


def test_cli_fail_on_high(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"db.py": RISKY})
    assert main(["sql-audit", "--repo", str(repo), "--fail-on", "high"]) == 1
    assert json.loads(capsys.readouterr().out)["failing"] == 4
    safe = make_repo(tmp_path / "s", {"db.py": "def f(c, x):\n    c.execute('SELECT 1 WHERE a = ?', (x,))\n"})
    assert main(["sql-audit", "--repo", str(safe), "--fail-on", "low"]) == 0


def test_cli_text_md_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"db.py": RISKY})
    main(["sql-audit", "--repo", str(repo), "--format", "text"])
    text = capsys.readouterr().out
    assert "db.py:4:5: high [sql-fstring]" in text and "sql calls: sql_calls 6" in text
    out = tmp_path / "sql.md"
    assert main(["sql-audit", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    md = out.read_text()
    assert md.startswith("# SQL injection audit") and "| parameterized | 1 |" in md
    assert json.loads(capsys.readouterr().out)["total"] == 4


def test_cli_sink_flag_and_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a/q.py": "def f(db, x):\n    db.q(f'DELETE FROM t WHERE a = {x}')\n",
                                      "b/q.py": RISKY})
    main(["sql-audit", "--repo", str(repo), "a", "--sink", "q"])
    report = json.loads(capsys.readouterr().out)
    assert report["files_scanned"] == 1 and report["counts"]["total"] == 1


def test_cli_bad_input(tmp_path: Path) -> None:
    assert main(["sql-audit"]) == 2
    assert main(["sql-audit", "--repo", str(tmp_path / "missing")]) == 2


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["sql-audit", "--help"])
    assert e.value.code == 0 and "parameterized" in capsys.readouterr().out


def test_looks_like_sql_is_linear_on_long_text() -> None:
    import time

    start = time.perf_counter()
    assert not sa.looks_like_sql("x" + "select " * 20000)
    assert time.perf_counter() - start < 1.0
    assert sa.looks_like_sql("x = 1; select a, b from t") and sa.looks_like_sql("SELECT *\nFROM t")
