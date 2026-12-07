"""Tests for the spec-from-notes feature (release notes -> draft MigrationSpec)."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

from ariadne.cli import main
from ariadne.features._spec_from_notes_parse import parse_notes, split_blocks
from ariadne.features.spec_from_notes import draft, qualify

NOTES_MD = """\
# Changelog

## 3.0.0 (2026-01-01)

### Breaking changes

- `Session.mount` is deprecated, use `Client.mount_transport` instead.
- Renamed `fetch_all()` to `fetch_many()`.
- The `allow_redirects` argument of `get` was renamed to `follow_redirects`.
- argument verify_ssl renamed to verify
- `utils.old_helper` -> `utils.new_helper`
- Removed `legacy_send`. Use `send` instead.
- Dropped support for Python 3.7.
- The `Timeout` exception has been replaced by `TimeoutError`.
- Use :func:`~mylib.connect` instead of :func:`mylib.open_connection`.

```python
old_api() -> new_api()
```

### Removed

- `ancient_function`

## 2.0.0

- `very_old` was renamed to `less_old`.
"""


def _pairs(findings) -> dict[str, tuple[str, str | None, int]]:
    return {f.source: (f.kind, f.target, f.line) for f in findings}


def _write(tmp_path: Path, text: str, name: str = "CHANGES.md") -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def test_parse_recognises_every_phrasing_with_line_numbers() -> None:
    got = _pairs(parse_notes(NOTES_MD))
    assert got["Session.mount"] == ("deprecated", "Client.mount_transport", 7)
    assert got["fetch_all"] == ("renamed", "fetch_many", 8)
    assert got["allow_redirects"] == ("kwarg-renamed", "follow_redirects", 9)
    assert got["verify_ssl"] == ("kwarg-renamed", "verify", 10)
    assert got["utils.old_helper"] == ("renamed", "utils.new_helper", 11)
    assert got["legacy_send"] == ("removed", "send", 12)
    assert got["Timeout"] == ("replaced", "TimeoutError", 14)
    assert got["mylib.open_connection"] == ("replaced", "mylib.connect", 15)
    assert got["ancient_function"] == ("removed", None, 23)
    assert got["very_old"] == ("renamed", "less_old", 27)
    # prose ("support for Python 3.7") and fenced code are not API changes
    assert "old_api" not in got and not any("Python" in s for s in got)


def test_kwarg_rename_keeps_owning_function() -> None:
    (f,) = [f for f in parse_notes(NOTES_MD) if f.source == "allow_redirects"]
    assert f.function == "get" and f.confidence == 0.9
    (g,) = [f for f in parse_notes(NOTES_MD) if f.source == "verify_ssl"]
    assert g.function is None and g.confidence < 0.9  # bare words get a lower confidence


def test_section_filter_and_code_blocks() -> None:
    only_v2 = _pairs(parse_notes(NOTES_MD, section=r"^2\.0"))
    assert set(only_v2) == {"very_old"}
    with_code = _pairs(parse_notes(NOTES_MD, include_code=True))
    assert with_code["old_api"][1] == "new_api"


def test_rst_headings_roles_and_literal_blocks() -> None:
    rst = """\
Release 4.0
===========

Deprecations
------------

* :meth:`Client.send_raw` is deprecated in favour of
  :meth:`Client.send`.

Example::

    renamed `inside_code` to `still_code`

* The ``timeout`` parameter of :func:`connect` was renamed to ``deadline``.
"""
    blocks = split_blocks(rst)
    assert blocks[0].headings == ("Release 4.0", "Deprecations")
    got = _pairs(parse_notes(rst))
    assert got["Client.send_raw"] == ("deprecated", "Client.send", 7)
    assert got["timeout"] == ("kwarg-renamed", "deadline", 14)
    assert "inside_code" not in got
    assert _pairs(parse_notes(rst, section="^release 4"))  # case-insensitive heading match


def test_prose_is_not_mistaken_for_apis() -> None:
    notes = ("- Removed support for Python 2.\n- Fixed a crash -> now handled.\n"
             "- The old behaviour was deprecated.\n- Removed the CSS warning.\n- Bumped 1.0 -> 2.0\n")
    assert parse_notes(notes) == []


def test_qualify_rules() -> None:
    assert qualify("Session.get", "mylib") == "mylib.Session.get"
    assert qualify("fetch", "mylib") == "mylib.fetch"
    assert qualify("mylib.fetch", "mylib") == "mylib.fetch"
    assert qualify("httpx.get", "mylib") == "httpx.get"
    assert qualify("fetch", None) == "fetch"


def test_draft_spec_is_loadable_and_rules_rewrite_code(tmp_path: Path) -> None:
    from ariadne.pipeline import load_spec
    from ariadne.plan.planner import _compile_rules

    result = draft(NOTES_MD, "CHANGES.md", package="mylib")
    spec = result["spec"]
    # pairs first (index-aligned), removed-without-replacement last
    assert spec["source_api"][-1] == "mylib.ancient_function"
    assert len(spec["target_api"]) == len(spec["source_api"]) - 1
    i = spec["source_api"].index("mylib.fetch_all")
    assert spec["target_api"][i] == "mylib.fetch_many"
    assert all(r["provenance"]["file"] == "CHANGES.md" and r["provenance"]["lines"] for r in spec["rules"])
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    loaded = load_spec(path)
    line_rules, import_rules = _compile_rules(loaded)
    assert line_rules and import_rules

    def apply(scope: str, text: str) -> str:
        for r in spec["rules"]:
            if r["scope"] == scope:
                text = re.sub(r["match"], r["replace"], text, flags=re.MULTILINE)
        return text

    assert apply("line", "r = mylib.get(u, allow_redirects=False)") == "r = mylib.get(u, follow_redirects=False)"
    assert apply("line", "x = mylib.fetch_all(1)") == "x = mylib.fetch_many(1)"
    assert apply("line", "foo(a, verify_ssl=True)") == "foo(a, verify=True)"
    assert apply("import", "from mylib import fetch_all, other") == "from mylib import fetch_many as fetch_all, other"
    assert apply("import", "from mylib import fetch_all as fa") == "from mylib import fetch_many as fa"
    assert any("mylib.get called with keyword argument allow_redirects=" in q for q in spec["queries"])
    assert result["stats"]["n_changes"] == 10 and result["warnings"] == []


def test_merge_conflicts_and_only_removed_warn() -> None:
    notes = "- `a_b` was renamed to `c_d`.\n- `a_b` -> `e_f`\n- `a_b` is deprecated.\n"
    result = draft(notes, "n.md")
    (change,) = result["changes"]
    assert change["target"] == "c_d" and change["lines"] == [1, 2, 3]
    assert any("conflicts" in w for w in result["warnings"])
    removed_only = draft("- Removed `gone_fn`.\n", "n.md", package="pkg")
    assert removed_only["spec"]["source_api"] == ["pkg.gone_fn"] and removed_only["spec"]["target_api"] == []
    assert any("target_api" in w for w in removed_only["warnings"])


def test_min_confidence_drops_findings() -> None:
    result = draft("- old_name_x -> new_name_y\n", "n.md", options={"min_confidence": 0.7})
    assert result["stats"]["n_changes"] == 0 and result["dropped"][0]["source"] == "old_name_x"


def test_cli_writes_spec_with_provenance(tmp_path: Path, capsys) -> None:
    notes = _write(tmp_path, NOTES_MD + "\n- `tok_old` renamed to `tok_new` (Bearer abcdEFGH1234ijklMNOP5678qrst)\n")
    out = tmp_path / "out" / "draft.json"
    rc = main(["spec-from-notes", "--notes", str(notes), "--package", "mylib", "--id", "my lib/3", "--out", str(out)])
    printed = json.loads(capsys.readouterr().out)
    assert rc == 0 and printed["out"] == str(out.resolve())
    doc = json.loads(out.read_text())
    assert doc["id"] == "my-lib-3"
    assert doc["x_provenance"]["notes"] == "CHANGES.md" and doc["x_provenance"]["changes"]
    assert "abcdEFGH1234ijklMNOP5678qrst" not in out.read_text()
    assert "abcdEFGH1234ijklMNOP5678qrst" not in json.dumps(printed)
    # refuses to overwrite without --force
    assert main(["spec-from-notes", "--notes", str(notes), "--out", str(out)]) == 2
    assert main(["spec-from-notes", "--notes", str(notes), "--out", str(out), "--force"]) == 0


def test_cli_exit_codes(tmp_path: Path, capsys) -> None:
    empty = _write(tmp_path, "# Changelog\n\n- Fixed typos.\n")
    assert main(["spec-from-notes", "--notes", str(empty)]) == 1
    assert json.loads(capsys.readouterr().out)["stats"]["n_changes"] == 0
    assert main(["spec-from-notes", "--notes", str(tmp_path / "missing.md")]) == 2
    assert main(["spec-from-notes", "--notes", str(empty), "--package", "not a module"]) == 2
    assert main(["spec-from-notes", "--notes", str(empty), "--section", "("]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_reads_stdin(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("- `old_fn` is deprecated; use `new_fn` instead.\n"))
    assert main(["spec-from-notes", "--notes", "-", "--package", "pkg", "--no-qualify"]) == 0
    spec = json.loads(capsys.readouterr().out)["spec"]
    assert spec["source_api"] == ["old_fn"] and spec["target_api"] == ["new_fn"]
    assert spec["id"] == "pkg-notes-migration"


def test_literal_placeholder_brackets_in_notes_do_not_crash() -> None:
    # Regression: notes containing "⟦7⟧" were parsed as code-token #7 and raised IndexError.
    found = parse_notes("- ⟦7⟧ was renamed to ⟦8⟧\n- `a.old` was renamed to `a.new`\n")
    assert [(f.source, f.target) for f in found] == [("a.old", "a.new")]
