"""Tests for extraction (schemas, confirm_sites, CODEOWNERS) and eval (ground truth, recall).

Everything runs offline: SIE is a deterministic in-process fake and repos are built in tmp_path.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ariadne.core.log import EventLog
from ariadne.core.types import Candidate, Chunk, MigrationSpec, Site
from ariadne.eval.groundtruth import TruthList, ast_ground_truth, ast_ground_truth_detail
from ariadne.eval.recall import recall_report
from ariadne.extract.extractor import codeowners, confirm_sites
from ariadne.extract.schemas import (
    CONFIG_SCHEMA,
    USAGE_SCHEMA,
    compile_owner_pattern,
    find_codeowners_file,
    normalize_config,
    normalize_usage,
    owners_for,
    parse_codeowners,
)

SPEC = MigrationSpec(
    id="requests-to-httpx",
    title="requests to httpx",
    description="Replace requests with httpx.",
    source_api=["requests.get", "requests.Session"],
    target_api=["httpx.get", "httpx.Client"],
)

APP_PY = '''\
import requests as rq
from requests import get as g, Session


def fetch(url):
    """Uses requests.get internally."""
    # requests.get here is only a comment
    r = rq.get(url, timeout=5)
    s = Session()
    return g(url), r, s


def twice(a, b):
    return rq.get(a) or rq.get(b)


def multi(url):
    resp = rq.get(
        url,
        timeout=3,
    )
    return resp
'''


class FakeSIE:
    """Deterministic stand-in for ariadne.core.sie.SIE.extract."""

    def __init__(self, mode: str = "live", data: Any = None, results: Any = None,
                 raises: Exception | None = None):
        self.mode = mode
        self._data = data if data is not None else {"uses_deprecated": "true", "api": "requests.get",
                                                    "call": "rq.get(url)", "args": "url, timeout",
                                                    "line_hint": "1", "context": "fetch a url"}
        self._results = results
        self._raises = raises
        self.calls: list[dict[str, Any]] = []

    def extract(self, texts: list[str], *, output_schema: dict | None = None, labels: list[str] | None = None,
                instruction: str | None = None) -> list[dict]:
        self.calls.append({"texts": texts, "output_schema": output_schema, "instruction": instruction})
        if self._raises is not None:
            raise self._raises
        if self._results is not None:
            return self._results(texts) if callable(self._results) else self._results
        return [{"data": dict(self._data), "entities": []} for _ in texts]


def chunk(path: str, symbol: str, start: int, end: int, text: str, *, kind: str = "function",
          language: str = "python") -> Chunk:
    return Chunk(id=f"{path}::{symbol}::{start}", path=path, language=language, kind=kind, symbol=symbol,
                 start_line=start, end_line=end, text=text)


def chunk_from_file(repo: Path, path: str, symbol: str, start: int, end: int, *, kind: str = "function") -> Chunk:
    lines = (repo / path).read_text().splitlines()
    return chunk(path, symbol, start, end, "\n".join(lines[start - 1:end]), kind=kind)


def cand(ch: Chunk) -> Candidate:
    return Candidate(chunk_id=ch.id, path=ch.path, start_line=ch.start_line, end_line=ch.end_line)


def make_store(chunks: list[Chunk], repo: Path | None = None) -> SimpleNamespace:
    ns = SimpleNamespace(chunks={c.id: c for c in chunks})
    if repo is not None:
        ns.repo = repo
    return ns


@pytest.fixture
def app_repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "app.py").write_text(APP_PY)
    return tmp_path


def app_chunks(repo: Path) -> list[Chunk]:
    return [
        chunk_from_file(repo, "pkg/app.py", "<module>", 1, 2, kind="import_block"),
        chunk_from_file(repo, "pkg/app.py", "fetch", 5, 10),
        chunk_from_file(repo, "pkg/app.py", "twice", 13, 14),
        chunk_from_file(repo, "pkg/app.py", "multi", 17, 22),
    ]


def test_usage_and_config_schemas_require_every_property() -> None:
    for schema in (USAGE_SCHEMA, CONFIG_SCHEMA):
        assert schema["type"] == "object"
        assert set(schema["required"]) == set(schema["properties"])
    assert USAGE_SCHEMA["properties"]["args"]["type"] == "array"
    assert USAGE_SCHEMA["properties"]["line_hint"]["type"] == "integer"


def test_normalize_usage_coerces_loose_model_output() -> None:
    out = normalize_usage({"uses_deprecated": "Yes", "api": None, "call": ["a", "b"],
                           "args": "url, timeout , ", "line_hint": "line 7", "context": "  x  "})
    assert out == {"uses_deprecated": True, "api": "", "call": "a, b", "args": ["url", "timeout"],
                   "line_hint": 7, "context": "x"}


@pytest.mark.parametrize("data", [None, {}, {"junk": 1}])
def test_normalize_usage_fills_defaults_for_missing_data(data: Any) -> None:
    assert normalize_usage(data) == {"uses_deprecated": False, "api": "", "call": "", "args": [],
                                     "line_hint": 0, "context": ""}


@pytest.mark.parametrize("raw,expected", [(True, True), (0, False), (2.5, True), ("false", False),
                                          ("T", True), ([1], False)])
def test_normalize_usage_bool_coercion(raw: Any, expected: bool) -> None:
    assert normalize_usage({"uses_deprecated": raw})["uses_deprecated"] is expected


@pytest.mark.parametrize("raw,expected", [(True, 0), (3.9, 3), ("abc", 0), ("-2", -2), ([4], 0)])
def test_normalize_usage_line_hint_coercion(raw: Any, expected: int) -> None:
    assert normalize_usage({"line_hint": raw})["line_hint"] == expected


def test_normalize_config_shape() -> None:
    out = normalize_config({"mentions_deprecated": 1, "package": "requests", "version_spec": None, "line_hint": 2.0})
    assert out == {"mentions_deprecated": True, "package": "requests", "version_spec": "", "setting": "",
                   "value": "", "line_hint": 2}


def test_confirm_sites_resolves_aliases_one_site_per_line(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    sie = FakeSIE(mode="live")
    log = EventLog()
    sites = confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), sie, SPEC, log)

    assert [(s.path, s.line) for s in sites] == [
        ("pkg/app.py", 1), ("pkg/app.py", 2), ("pkg/app.py", 8), ("pkg/app.py", 9),
        ("pkg/app.py", 10), ("pkg/app.py", 14), ("pkg/app.py", 18),
    ]
    by_line = {s.line: s for s in sites}
    assert by_line[8].facts["ast_api"] == "requests.get"
    assert by_line[8].facts["ast_qualified"] == "requests.get"
    assert by_line[8].facts["usage_kind"] == "call"
    assert by_line[9].facts["ast_api"] == "requests.Session"   # bare Session via from-import
    assert by_line[10].facts["ast_qualified"] == "requests.get"  # g -> requests.get
    assert by_line[2].facts["ast_apis"] == ["requests.Session", "requests.get"]
    assert by_line[2].facts["usage_kind"] == "import"
    # Docstring (line 6) and comment (line 7) mentions are not sites.
    assert 6 not in by_line and 7 not in by_line
    for s in sites:
        assert s.id == f"{s.chunk_id}#{s.line}"
        assert s.confirmed_by == ["ast", "sie-extract"]
        assert s.facts["extract_mode"] == "live"
        assert s.facts["uses_deprecated"] is True
        assert s.facts["args"] == ["url", "timeout"]
        assert s.status == "pending"
    assert by_line[8].chunk_id == "pkg/app.py::fetch::5"
    # Multi-line call: one site at the first line, snippet covers the whole call.
    assert by_line[18].snippet == "    resp = rq.get(\n        url,\n        timeout=3,\n    )"
    assert by_line[14].snippet == "    return rq.get(a) or rq.get(b)"
    confirm = log.of("extract.confirm")
    assert confirm and confirm[-1]["n_sites"] == 7 and confirm[-1]["n_sie"] == 7


def test_confirm_sites_passes_schema_and_instruction(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    sie = FakeSIE()
    confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), sie, SPEC)
    assert len(sie.calls) == 1
    call = sie.calls[0]
    assert call["output_schema"] is USAGE_SCHEMA
    assert "requests.get" in call["instruction"] and "httpx.Client" in call["instruction"]
    assert len(call["texts"]) == len(chunks)


def test_confirm_sites_offline_evidence_is_never_labelled_sie(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    sites = confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), FakeSIE(mode="offline"), SPEC)
    assert sites
    for s in sites:
        assert "sie-extract" not in s.confirmed_by
        assert s.confirmed_by == ["ast", "offline-extract"]
        assert s.facts["extract_mode"] == "offline"


def test_confirm_sites_live_mode_with_unchanged_usage_counter_is_offline(app_repo: Path) -> None:
    """The gateway may fall back per call while mode stays live; the live counter decides."""
    chunks = app_chunks(app_repo)
    sie = FakeSIE(mode="live")
    sie.usage = lambda: {"extract": {"live_calls": 0}}  # type: ignore[attr-defined]
    sites = confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), sie, SPEC)
    assert all("offline-extract" in s.confirmed_by and "sie-extract" not in s.confirmed_by for s in sites)


def test_confirm_sites_model_negative_keeps_ast_sites_only_ast_evidence(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    sie = FakeSIE(data={"uses_deprecated": False})
    sites = confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), sie, SPEC)
    assert len(sites) == 7
    assert all(s.confirmed_by == ["ast"] for s in sites)


def test_confirm_sites_alias_resolution_without_repo_uses_sibling_import_chunk(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    store = make_store(chunks)  # no repo attribute: imports come from the file's chunks
    fetch = chunks[1]
    sites = confirm_sites([cand(fetch)], store, FakeSIE(), SPEC)
    assert [s.line for s in sites] == [8, 9, 10]
    assert {s.facts["ast_api"] for s in sites} == {"requests.get", "requests.Session"}


def test_confirm_sites_stale_chunk_falls_back_to_fragment_parse(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    (app_repo / "pkg" / "app.py").write_text("# rewritten\n" + APP_PY)  # chunks now stale
    sites = confirm_sites([cand(chunks[1])], make_store(chunks, app_repo), FakeSIE(), SPEC)
    assert [s.line for s in sites] == [8, 9, 10]


def test_confirm_sites_dedupes_candidates_and_skips_missing_chunks(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    log = EventLog()
    ghost = Candidate(chunk_id="pkg/gone.py::f::1", path="pkg/gone.py", start_line=1, end_line=3)
    cands = [cand(chunks[2]), cand(chunks[2]), ghost]
    sites = confirm_sites(cands, make_store(chunks, app_repo), FakeSIE(), SPEC, log)
    assert [s.line for s in sites] == [14]
    assert [e["chunk_id"] for e in log.of("extract.missing_chunk")] == ["pkg/gone.py::f::1"]


def test_confirm_sites_overlapping_chunks_attribute_line_to_narrowest(tmp_path: Path) -> None:
    src = "import requests\n\n\nclass C:\n    def m(self):\n        return requests.get('x')\n"
    (tmp_path / "c.py").write_text(src)
    cls = chunk_from_file(tmp_path, "c.py", "C", 4, 6, kind="class")
    meth = chunk_from_file(tmp_path, "c.py", "C.m", 5, 6, kind="method")
    sites = confirm_sites([cand(cls), cand(meth)], make_store([cls, meth], tmp_path), FakeSIE(), SPEC)
    assert [(s.line, s.chunk_id) for s in sites] == [(6, "c.py::C.m::5")]


def test_confirm_sites_empty_source_api_raises() -> None:
    spec = MigrationSpec(id="x", title="x", description="", source_api=[], target_api=[])
    with pytest.raises(ValueError, match="no source_api"):
        confirm_sites([], make_store([]), FakeSIE(), spec)


def test_confirm_sites_no_candidates_returns_empty() -> None:
    assert confirm_sites([], make_store([]), FakeSIE(), SPEC) == []


BROKEN = "def broken(:\n    x = Session()\n    return requests.get(url)\n"
BROKEN_WEAK = "def broken(:\n    x = Session()\n    return x\n"


def test_unparseable_chunk_with_dotted_api_is_low_confidence_site() -> None:
    ch = chunk("bad.py", "broken", 10, 12, BROKEN)
    sites = confirm_sites([cand(ch)], make_store([ch]), FakeSIE(data={"uses_deprecated": False}), SPEC)
    # Model negative but a fully dotted API matched lexically: every lexical line kept.
    assert [s.line for s in sites] == [11, 12]
    for s in sites:
        assert s.facts["low_confidence"] is True
        assert s.facts["ast_parsed"] is False
        assert s.facts["usage_kind"] == "lexical"
        assert s.confirmed_by == ["lexical"]


def test_unparseable_chunk_model_positive_keeps_only_hinted_line() -> None:
    ch = chunk("bad.py", "broken", 10, 12, BROKEN)
    sie = FakeSIE(data={"uses_deprecated": True, "line_hint": 3})
    sites = confirm_sites([cand(ch)], make_store([ch]), sie, SPEC)
    assert [s.line for s in sites] == [12]
    assert sites[0].confirmed_by == ["lexical", "sie-extract"]
    assert sites[0].facts["low_confidence"] is True


def test_unparseable_chunk_out_of_range_hint_keeps_all_lexical_lines() -> None:
    ch = chunk("bad.py", "broken", 10, 12, BROKEN)
    sie = FakeSIE(data={"uses_deprecated": True, "line_hint": 99})
    assert [s.line for s in confirm_sites([cand(ch)], make_store([ch]), sie, SPEC)] == [11, 12]


def test_unparseable_weak_match_needs_model_agreement() -> None:
    ch = chunk("bad.py", "broken", 1, 3, BROKEN_WEAK)
    log = EventLog()
    assert confirm_sites([cand(ch)], make_store([ch]), FakeSIE(data={"uses_deprecated": False}), SPEC, log) == []
    assert log.of("extract.chunk")[-1]["outcome"] == "rejected"
    sites = confirm_sites([cand(ch)], make_store([ch]), FakeSIE(data={"uses_deprecated": True}), SPEC)
    assert [s.line for s in sites] == [2]
    assert sites[0].facts["low_confidence"] is True


def test_parseable_chunk_with_only_docstring_mention_is_rejected_even_if_model_positive() -> None:
    text = 'def f():\n    """Was requests.get, now httpx."""\n    # requests.Session\n    return 1\n'
    ch = chunk("doc.py", "f", 1, 4, text)
    sites = confirm_sites([cand(ch)], make_store([ch]), FakeSIE(data={"uses_deprecated": True}), SPEC)
    assert sites == []


def test_string_reference_to_dotted_api_is_a_site() -> None:
    text = 'def f():\n    mock.patch("requests.get")\n'
    ch = chunk("t.py", "f", 1, 2, text)
    sites = confirm_sites([cand(ch)], make_store([ch]), FakeSIE(), SPEC)
    assert [(s.line, s.facts["usage_kind"]) for s in sites] == [(2, "string-ref")]


def test_malformed_sie_items_are_normalized(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)

    def results(texts: list[str]) -> list[Any]:
        bad: list[Any] = [None, {"data": None}, {"data": {"uses_deprecated": "nope", "args": None}}, {}]
        return [bad[i % len(bad)] for i in range(len(texts))]

    sites = confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), FakeSIE(results=results), SPEC)
    assert len(sites) == 7
    for s in sites:
        assert s.confirmed_by == ["ast"]
        assert s.facts["uses_deprecated"] is False
        assert s.facts["args"] == []
        assert s.facts["line_hint"] == 0


def test_sie_result_count_mismatch_keeps_ast_sites(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    log = EventLog()
    sie = FakeSIE(results=[{"data": {"uses_deprecated": True}}])  # one result for four chunks
    sites = confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), sie, SPEC, log)
    assert len(sites) == 7
    for s in sites:
        assert s.confirmed_by == ["ast"]
        assert s.facts["extract_mode"] == "failed"
        assert "returned 1 results for 4 items" in s.facts["sie_error"]
    assert log.of("extract.sie_error")


def test_sie_exception_keeps_ast_sites(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    sie = FakeSIE(raises=RuntimeError("connection refused"))
    sites = confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), sie, SPEC)
    assert len(sites) == 7
    assert all(s.facts["sie_error"] == "RuntimeError: connection refused" for s in sites)
    assert all("sie-extract" not in s.confirmed_by for s in sites)


def test_sie_exception_on_unparseable_weak_chunk_yields_nothing() -> None:
    ch = chunk("bad.py", "broken", 1, 3, BROKEN_WEAK)
    assert confirm_sites([cand(ch)], make_store([ch]), FakeSIE(raises=TimeoutError("t")), SPEC) == []


def test_per_item_mode_overrides_call_mode(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    res = [{"data": {"uses_deprecated": True}, "mode": "offline"} for _ in chunks]
    sites = confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), FakeSIE(results=res), SPEC)
    assert all(s.confirmed_by == ["ast", "offline-extract"] for s in sites)


def test_config_chunk_matches_dependency_lines_only() -> None:
    text = "# handles requests\nrequests>=2.31\ntypes-requests==2.0\nhttpx\n\"requests[socks]\"\n"
    ch = chunk("requirements.txt", "<config>", 1, 5, text, kind="config", language="text")
    sie = FakeSIE(data={"mentions_deprecated": True, "package": "requests", "line_hint": 2})
    sites = confirm_sites([cand(ch)], make_store([ch]), sie, SPEC)
    assert [s.line for s in sites] == [2, 5]
    assert sie.calls[0]["output_schema"] is CONFIG_SCHEMA
    for s in sites:
        assert s.facts["usage_kind"] == "config"
        assert s.facts["package"] == "requests"
        assert s.confirmed_by == ["lexical", "sie-extract"]


def test_config_chunk_model_negative_is_lexical_only() -> None:
    ch = chunk("pyproject.toml", "deps", 3, 4, 'dependencies = [\n  "requests>=2",\n', kind="config",
               language="toml")
    sites = confirm_sites([cand(ch)], make_store([ch]), FakeSIE(data={"mentions_deprecated": False}), SPEC)
    assert [(s.line, s.confirmed_by) for s in sites] == [(4, ["lexical"])]


CODEOWNERS_TEXT = """\
# global
*                 @org/everyone
*.py              @py-team   # inline comment
/build/           @builders
docs/*            @docs
apps/**/tests     @qa
/vendor/
\\#hash.txt        @hash
/                 @bogus
"""


def test_parse_codeowners_skips_comments_and_invalid_lines() -> None:
    rules = parse_codeowners(CODEOWNERS_TEXT)
    assert [r.pattern for r in rules] == ["*", "*.py", "/build/", "docs/*", "apps/**/tests", "/vendor/", "#hash.txt"]
    assert rules[1].owners == ("@py-team",)
    assert rules[1].line == 3
    assert rules[5].owners == ()


@pytest.mark.parametrize("path,owners", [
    ("README.md", ["@org/everyone"]),
    ("src/deep/x.py", ["@py-team"]),          # unanchored: any depth
    ("build/out.bin", ["@builders"]),
    ("build/a/b.py", ["@builders"]),          # later rule wins over *.py
    ("src/build/x.txt", ["@org/everyone"]),   # /build/ is anchored
    ("docs/a.md", ["@docs"]),
    ("docs/sub/b.md", ["@org/everyone"]),     # docs/* is not recursive
    ("apps/tests/t.txt", ["@qa"]),
    ("apps/web/api/tests/t.txt", ["@qa"]),
    ("vendor/lib.py", []),                    # owner-less rule clears ownership
    ("#hash.txt", ["@hash"]),
])
def test_owners_for_last_match_wins(path: str, owners: list[str]) -> None:
    assert owners_for(path, parse_codeowners(CODEOWNERS_TEXT)) == owners


def test_compile_owner_pattern_globs() -> None:
    assert compile_owner_pattern("a?.py").match("x/ab.py")
    assert not compile_owner_pattern("a?.py").match("abc.py")
    assert compile_owner_pattern("/src").match("src/x/y.py")
    assert not compile_owner_pattern("/src").match("lib/src/y.py")
    assert not compile_owner_pattern("logs/").match("logs")
    with pytest.raises(ValueError):
        compile_owner_pattern("/")


def test_find_codeowners_file_lookup_order(tmp_path: Path) -> None:
    assert find_codeowners_file(tmp_path) is None
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "CODEOWNERS").write_text("* @docs\n")
    assert find_codeowners_file(tmp_path) == tmp_path / "docs" / "CODEOWNERS"
    (tmp_path / "CODEOWNERS").write_text("* @root\n")
    assert find_codeowners_file(tmp_path) == tmp_path / "CODEOWNERS"
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "CODEOWNERS").write_text("* @gh\n")
    assert find_codeowners_file(tmp_path) == tmp_path / ".github" / "CODEOWNERS"


def test_codeowners_maps_repo_files(tmp_path: Path) -> None:
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "CODEOWNERS").write_text("*.py @py\n/src/ @src @lead\n/src/legacy/ \n")
    for rel in ["src/a.py", "src/legacy/old.py", "tools/t.py", "README.md", ".git/config", "node_modules/m.py"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x\n")
    assert codeowners(tmp_path) == {
        "src/a.py": ["@src", "@lead"],
        "tools/t.py": ["@py"],
    }


def test_codeowners_without_file_and_missing_repo(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n")
    assert codeowners(tmp_path) == {}
    with pytest.raises(FileNotFoundError):
        codeowners(tmp_path / "nope")


def test_ast_ground_truth_resolves_aliases_and_spans(app_repo: Path) -> None:
    truth = ast_ground_truth(app_repo, SPEC)
    assert isinstance(truth, TruthList)
    assert list(truth) == [("pkg/app.py", ln) for ln in (1, 2, 8, 9, 10, 14, 18)]
    assert truth.spans[("pkg/app.py", 18)] == (18, 21)  # multi-line call statement
    assert truth.spans[("pkg/app.py", 1)] == (1, 1)


def test_ast_ground_truth_detail_import_forms_and_exclusions(tmp_path: Path) -> None:
    files = {
        "a.py": "import requests.adapters\nrequests.get('x')\nrequests.adapters.HTTPAdapter()\n",
        "b.py": "from requests import *\nget('x')\nSession()\n",
        "c.py": "from . import requests\nrequests.get('x')\n",                       # relative: skipped
        "d.py": "import os\nos.path.join('requests.get')\n",                          # unrelated
        "e.py": "def f(:\n",                                                         # syntax error
        "f.py": "def g():\n    from requests import Session as S\n    return S()\n",  # nested import
        ".venv/x.py": "import requests\nrequests.get('x')\n",
        "env/pyvenv.cfg": "home = /usr\n",
        "env/y.py": "import requests\nrequests.get('x')\n",
        "pkg.egg-info/z.py": "import requests\nrequests.get('x')\n",
    }
    for rel, src in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    gt = ast_ground_truth_detail(tmp_path, SPEC)
    assert gt.usages == [("a.py", 2), ("b.py", 2), ("b.py", 3), ("f.py", 3)]
    assert gt.symbols == {"requests.Session": [("b.py", 3), ("f.py", 3)],
                          "requests.get": [("a.py", 2), ("b.py", 2)]}
    assert gt.imports == [("a.py", 1), ("b.py", 1), ("f.py", 2)]
    assert [e["path"] for e in gt.parse_errors] == ["e.py"]
    assert gt.files_scanned == 6
    assert gt.files_with_usages == 3
    d = gt.to_dict()
    assert d["statement_spans"][0] == ["a.py", 2, 2, 2]
    truth = ast_ground_truth(tmp_path, SPEC)
    assert list(truth) == [("a.py", 1), ("a.py", 2), ("b.py", 1), ("b.py", 2), ("b.py", 3),
                           ("f.py", 2), ("f.py", 3)]


def test_ast_ground_truth_errors(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        ast_ground_truth(tmp_path / "missing", SPEC)
    spec = MigrationSpec(id="e", title="e", description="", source_api=[" "], target_api=[])
    with pytest.raises(ValueError, match="empty source_api"):
        ast_ground_truth(tmp_path, spec)


def test_confirm_sites_full_recall_against_ground_truth(app_repo: Path) -> None:
    chunks = app_chunks(app_repo)
    sites = confirm_sites([cand(c) for c in chunks], make_store(chunks, app_repo), FakeSIE(), SPEC)
    rep = recall_report(sites, ast_ground_truth(app_repo, SPEC))
    assert rep["recall"] == 1.0 and rep["precision"] == 1.0
    assert rep["missed"] == [] and rep["false_positives"] == []
    assert rep["unit"] == "line" and rep["statement_spans"] is True


def test_recall_report_missed_and_false_positives() -> None:
    truth = [("a.py", 3), ("a.py", 10), ("b.py", 1)]
    preds = [("a.py", 3), ("./a.py", 3), ("c.py", 5)]
    rep = recall_report(preds, truth)
    assert rep["tp"] == 1 and rep["fn"] == 2 and rep["fp"] == 1
    assert rep["n_predicted"] == 2  # "./a.py" normalised and deduplicated
    assert rep["recall"] == round(1 / 3, 4)
    assert rep["precision"] == 0.5
    assert rep["missed"] == [{"path": "a.py", "line": 10}, {"path": "b.py", "line": 1}]
    assert rep["false_positives"] == [{"path": "c.py", "start_line": 5, "end_line": 5}]
    assert rep["statement_spans"] is False


def test_recall_report_tolerance() -> None:
    truth = [("a.py", 10)]
    assert recall_report([("a.py", 12)], truth)["recall"] == 0.0
    assert recall_report([("a.py", 12)], truth, tolerance=2)["recall"] == 1.0
    with pytest.raises(ValueError, match="tolerance"):
        recall_report([], truth, tolerance=-1)


def test_recall_report_statement_span_matches_continuation_line(app_repo: Path) -> None:
    truth = ast_ground_truth(app_repo, SPEC)
    site = Site(id="x#20", chunk_id="x", path="pkg/app.py", line=20, snippet="")
    rep = recall_report([site], truth)
    assert rep["tp"] == 1 and rep["missed"][0] == {"path": "pkg/app.py", "line": 1}
    # Plain list truth has no spans: the same prediction misses unless repo widening is on.
    plain = [tuple(t) for t in truth]
    assert recall_report([site], plain)["tp"] == 0
    assert recall_report([site], plain, repo=app_repo)["tp"] == 1


def test_recall_report_candidates_and_mixed_units() -> None:
    truth = [("a.py", 5), ("a.py", 50)]
    c = Candidate(chunk_id="a", path="a.py", start_line=1, end_line=20)
    rep = recall_report([c], truth)
    assert rep["unit"] == "span" and rep["recall"] == 0.5 and rep["precision"] == 1.0
    rep = recall_report([c, {"path": "a.py", "line": 50}, {"path": "b.py", "start_line": 1, "end_line": 2},
                         ("z.py", 1, 3)], truth)
    assert rep["unit"] == "mixed" and rep["recall"] == 1.0 and rep["fp"] == 2


def test_recall_report_empty_inputs() -> None:
    assert recall_report([], [])["recall"] == 1.0
    assert recall_report([], [])["precision"] == 1.0
    rep = recall_report([], [("a.py", 1)])
    assert rep["recall"] == 0.0 and rep["precision"] == 0.0
    assert recall_report([("a.py", 1)], [])["precision"] == 0.0


def test_recall_report_rejects_bad_predictions() -> None:
    with pytest.raises(ValueError):
        recall_report([{"path": "a.py"}], [("a.py", 1)])
    with pytest.raises(TypeError):
        recall_report([42], [("a.py", 1)])
    with pytest.raises(TypeError):
        recall_report([("a.py",)], [("a.py", 1)])


def test_recall_report_accepts_generator_truth() -> None:
    rep = recall_report([("a.py", 1)], (t for t in [("a.py", 1), ("a.py", 2)]))
    assert rep["recall"] == 0.5


def test_files_with_a_utf8_bom_are_parsed_whole(tmp_path: Path) -> None:
    # The chunker strips the BOM; whole-file parsing must too, or ast.parse fails on U+FEFF
    # and alias resolution / statement spans silently degrade.
    from ariadne.extract.extractor import _FileContext, _Matcher

    (tmp_path / "a.py").write_bytes("﻿import requests as rq\nx = rq.get(\n    1,\n)\n".encode())
    ctx = _FileContext("a.py", make_store([], tmp_path), _Matcher(["requests.get"]))
    assert ctx.tree is not None and ctx.bindings == {"rq": "requests"}
    # Truth on the call's first line, prediction on its last line: same statement once the file parses.
    report = recall_report([("a.py", 4)], [("a.py", 2)], repo=tmp_path)
    assert report["recall"] == 1.0
