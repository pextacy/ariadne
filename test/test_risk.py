"""Risk classification, risk-ordered batching and offline-rules edit planning.

Everything here runs offline: SIE is either absent, forced offline, or a local
fake classifier; the planner is forced into ``offline-rules`` mode.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from ariadne.core.sie import SIE
from ariadne.core.types import Batch, Edit, MigrationSpec, Site
from ariadne.plan.planner import MODE_OFFLINE, Planner
from ariadne.plan.risk import DEFAULT_LEVEL_LABELS, classify_sites, keyword_signals, make_batches

TAGS = ["touches-auth", "touches-money", "pure-refactor", "touches-io", "touches-tests"]
LABEL_OF = {lvl: label for label, lvl in DEFAULT_LEVEL_LABELS.items()}


def _cfg(batch_size: int = 5) -> dict[str, Any]:
    return {"risk": {"tags": list(TAGS)}, "act": {"batch_size": batch_size}, "planner": {"mode": MODE_OFFLINE}}


def _site(path: str, line: int, snippet: str = "x = compute(1)", *, symbol: str = "helper",
          risk: str = "medium", status: str = "pending", **facts: Any) -> Site:
    chunk_id = f"{path}::{symbol}::1"
    return Site(id=f"{chunk_id}#{line}", chunk_id=chunk_id, path=path, line=line, snippet=snippet,
                facts=dict(facts), risk=risk, status=status)  # type: ignore[arg-type]


class FakeClassifier:
    """Live-mode stand-in for ``SIE.classify`` returning a fixed risk level for every text."""

    mode = "live"

    def __init__(self, level: str, *, tags: dict[str, float] | None = None, fail: bool = False,
                 short: bool = False, fallback_on_call: bool = False):
        self.level = level
        self.tags = tags or {}
        self.fail = fail
        self.short = short
        self.fallback_on_call = fallback_on_call
        self.calls: list[tuple[int, bool]] = []
        self._fallbacks = 0

    def classify(self, texts: list[str], labels: list[str], *, instruction: str | None = None,
                 multi_label: bool = False) -> list[dict[str, float]]:
        self.calls.append((len(texts), multi_label))
        if self.fail:
            raise ConnectionError("SIE unreachable")
        if self.fallback_on_call:
            self._fallbacks += 1
        n = len(texts) - 1 if self.short else len(texts)
        if multi_label:
            return [{label: self.tags.get(label, 0.0) for label in labels} for _ in range(n)]
        target = LABEL_OF[self.level]
        return [{label: (0.9 if label == target else 0.05) for label in labels} for _ in range(n)]

    def usage(self) -> dict[str, Any]:
        return {"classify": {"offline_calls": 0, "fallbacks": self._fallbacks}}


def test_offline_plain_site_is_low_pure_refactor() -> None:
    s = _site("app/util.py", 3, "value = helpers.normalise(x)")
    out = classify_sites([s], None, _cfg())
    assert out == [s]
    assert s.risk == "low"
    assert s.risk_source == "offline-heuristic"
    assert s.risk_score == pytest.approx(0.2)
    assert s.tags == ["pure-refactor"]
    assert s.facts["risk_evidence"]["signals"] == []


@pytest.mark.parametrize(
    ("path", "snippet", "level", "tag"),
    [
        ("app/auth.py", "r = requests.post(url, data=d)", "high", "touches-auth"),
        ("app/pay.py", "requests.post(BILLING_URL, json={'amount': 3})", "high", "touches-money"),
        ("app/net.py", "r = requests.get(url, verify=False)", "high", "touches-auth"),
        ("app/net.py", "r = requests.get(url, timeout=5)", "medium", "touches-io"),
        ("app/net.py", "for chunk in r.iter_content(1024):", "medium", "touches-io"),
    ],
)
def test_offline_keywords_set_level_and_tags(path: str, snippet: str, level: str, tag: str) -> None:
    s = _site(path, 1, snippet)
    classify_sites([s], None, _cfg())
    assert s.risk == level
    assert tag in s.tags
    assert "pure-refactor" not in s.tags
    assert s.risk_source == "offline-heuristic"
    assert s.risk_score >= {"medium": 0.5, "high": 0.85}[level]


def test_offline_false_friends_do_not_raise_risk() -> None:
    s = _site("docs/authors.py", 1, "author = tokenizer.tokenize(text)", symbol="upstream_author")
    level, _tags, hits = keyword_signals(s)
    assert level == "low", hits
    classify_sites([s], None, _cfg())
    assert s.risk == "low"


def test_test_paths_get_touches_tests_tag() -> None:
    s = _site("tests/test_client.py", 4, "resp = requests.get(url)")
    classify_sites([s], None, _cfg())
    assert "touches-tests" in s.tags
    assert "touches-io" in s.tags


def test_offline_sie_gateway_uses_heuristic_without_classify_calls() -> None:
    sie = SIE({"sie": {"base_url": "http://127.0.0.1:9"}}, mode="offline")
    s = _site("app/billing.py", 7, "invoice = client.charge(card)")
    classify_sites([s], sie, _cfg())
    assert s.risk == "high"
    assert s.risk_source == "offline-heuristic"
    assert sie.usage().get("classify", {}).get("calls", 0) == 0


def test_classify_empty_and_deterministic() -> None:
    assert classify_sites([], None, _cfg()) == []
    a = [_site("app/a.py", i, f"requests.get(u{i}, timeout=3)") for i in range(1, 4)]
    b = [_site("app/a.py", i, f"requests.get(u{i}, timeout=3)") for i in range(1, 4)]
    classify_sites(a, None, _cfg())
    classify_sites(b, None, _cfg())
    assert [s.to_dict() for s in a] == [s.to_dict() for s in b]


def test_only_configured_tags_are_kept() -> None:
    s = _site("app/auth.py", 1, "requests.post(url, timeout=2)")
    classify_sites([s], None, {"risk": {"tags": ["touches-io"]}})
    assert s.tags == ["touches-io"]
    assert s.risk == "high"


def test_bad_level_labels_rejected() -> None:
    cfg = {"risk": {"tags": TAGS, "level_labels": {"scary": "critical"}}}
    with pytest.raises(ValueError, match="unknown levels"):
        classify_sites([_site("a.py", 1)], None, cfg)


def test_live_model_level_and_tags_used() -> None:
    fake = FakeClassifier("medium", tags={"touches io": 0.8, "touches money": 0.1})
    s = _site("app/util.py", 1, "value = helpers.normalise(x)")
    classify_sites([s], fake, _cfg())
    assert s.risk_source == "sie-classify"
    assert s.risk == "medium"
    assert s.tags == ["touches-io"]
    assert s.facts["risk_evidence"]["model_level"] == "medium"
    assert "raised_by_signals" not in s.facts["risk_evidence"]
    assert fake.calls == [(1, False), (1, True)]


def test_keyword_raises_live_low_to_high() -> None:
    s = _site("app/auth.py", 2, "token = requests.post(LOGIN, data=creds).json()['token']")
    classify_sites([s], FakeClassifier("low"), _cfg())
    assert s.risk_source == "sie-classify"
    assert s.facts["risk_evidence"]["model_level"] == "low"
    assert s.risk == "high"
    assert s.facts["risk_evidence"]["raised_by_signals"] is True
    assert s.risk_score >= 0.85
    assert "pure-refactor" not in s.tags


def test_keyword_never_lowers_live_high() -> None:
    s = _site("app/util.py", 1, "value = helpers.normalise(x)")
    classify_sites([s], FakeClassifier("high"), _cfg())
    assert keyword_signals(s)[0] == "low"
    assert s.risk == "high"
    assert "pure-refactor" not in s.tags


def test_keyword_medium_does_not_lower_live_high() -> None:
    s = _site("app/net.py", 1, "requests.get(url, timeout=5)")
    classify_sites([s], FakeClassifier("high"), _cfg())
    assert keyword_signals(s)[0] == "medium"
    assert s.risk == "high"


@pytest.mark.parametrize("kwargs", [{"fail": True}, {"short": True}, {"fallback_on_call": True}])
def test_live_failure_falls_back_to_offline_heuristic(kwargs: dict[str, bool]) -> None:
    sites = [_site("app/util.py", 1, "value = helpers.normalise(x)"),
             _site("app/auth.py", 2, "requests.post(url)")]
    classify_sites(sites, FakeClassifier("high", **kwargs), _cfg())
    assert [s.risk_source for s in sites] == ["offline-heuristic"] * 2
    assert [s.risk for s in sites] == ["low", "high"]


def test_live_classify_respects_batch_size() -> None:
    fake = FakeClassifier("low")
    sites = [_site("app/util.py", i, f"v{i} = f()") for i in range(1, 6)]
    cfg = _cfg()
    cfg["risk"]["classify_batch"] = 2
    classify_sites(sites, fake, cfg)
    assert [n for n, multi in fake.calls if not multi] == [2, 2, 1]
    assert all(s.risk_source == "sie-classify" for s in sites)


def _ids(batches: list[Batch]) -> list[list[str]]:
    return [b.site_ids for b in batches]


def test_batches_ordered_low_medium_high() -> None:
    sites = [
        _site("z.py", 1, risk="high"),
        _site("a.py", 1, risk="medium"),
        _site("m.py", 1, risk="low"),
        _site("b.py", 9, risk="high"),
        _site("c.py", 3, risk="low"),
    ]
    batches = make_batches(sites, _cfg())
    assert [b.risk for b in batches] == ["low", "medium", "high", "high"]
    assert [b.id for b in batches] == ["b01", "b02", "b03", "b04"]
    assert batches[0].site_ids == [sites[4].id, sites[2].id]  # sorted by path within a level


def test_high_risk_sites_each_alone() -> None:
    sites = [_site("auth.py", i, risk="high") for i in range(1, 4)]
    batches = make_batches(sites, _cfg(batch_size=10))
    assert _ids(batches) == [[s.id] for s in sites]
    assert all(b.risk == "high" for b in batches)


def test_batch_size_cap_splits_large_file() -> None:
    sites = [_site("big.py", i, risk="low") for i in range(1, 8)]
    batches = make_batches(sites, _cfg(batch_size=3))
    assert [len(b.site_ids) for b in batches] == [3, 3, 1]
    assert [sid for b in batches for sid in b.site_ids] == [s.id for s in sites]


def test_files_packed_together_until_cap() -> None:
    a = [_site("a.py", i, risk="medium") for i in (1, 2)]
    b = [_site("b.py", i, risk="medium") for i in (1, 2)]
    c = [_site("c.py", i, risk="medium") for i in (1, 2)]
    batches = make_batches(a + b + c, _cfg(batch_size=4))
    assert _ids(batches) == [[s.id for s in a + b], [s.id for s in c]]  # a file is never split across batches


@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_every_site_batched_once_within_cap(size: int) -> None:
    sites = ([_site(f"f{i % 3}.py", i, risk="low") for i in range(1, 10)]
             + [_site(f"g{i % 2}.py", i, risk="medium") for i in range(1, 8)]
             + [_site("h.py", i, risk="high") for i in range(1, 3)])
    batches = make_batches(sites, _cfg(batch_size=size))
    flat = [sid for b in batches for sid in b.site_ids]
    assert sorted(flat) == sorted(s.id for s in sites)
    assert len(flat) == len(set(flat))
    assert all(len(b.site_ids) <= size for b in batches)
    by_id = {s.id: s for s in sites}
    assert all(by_id[sid].risk == b.risk for b in batches for sid in b.site_ids)


def test_skipped_sites_not_batched() -> None:
    keep = _site("a.py", 1, risk="low")
    drop = _site("a.py", 2, risk="low", status="skipped")
    assert _ids(make_batches([keep, drop], _cfg())) == [[keep.id]]


def test_make_batches_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        make_batches([_site("a.py", 1)], _cfg(batch_size=0))
    with pytest.raises(ValueError, match="unknown risk"):
        make_batches([_site("a.py", 1, risk="critical")], _cfg())


def test_classify_then_batch_end_to_end() -> None:
    sites = [
        _site("app/auth.py", 5, "requests.post(LOGIN, data=creds)"),
        _site("app/util.py", 2, "requests.get(url)"),
        _site("app/net.py", 8, "requests.get(url, timeout=2)"),
    ]
    classify_sites(sites, None, _cfg())
    batches = make_batches(sites, _cfg())
    assert [(b.risk, b.site_ids) for b in batches] == [
        ("low", [sites[1].id]), ("medium", [sites[2].id]), ("high", [sites[0].id])]


CLIENT_PY = '''"""Tiny HTTP client used by the fixture."""
import requests


def fetch(url):
    resp = requests.get(url, allow_redirects=True)
    return resp.text


def ping(url):
    return requests.head(url).status_code


def weird(url):
    return urlopen_custom(url)
'''

SPEC = MigrationSpec(
    id="requests-to-httpx",
    title="Migrate requests to httpx",
    description="Replace requests with httpx.",
    source_api=["requests.get", "requests.head"],
    target_api=["httpx.get", "httpx.head"],
    rules=[
        {"scope": "line", "match": r"\brequests\.(get|head)\(", "replace": r"httpx.\1(", "note": "verb"},
        {"scope": "line", "match": r"\ballow_redirects(\s*)=", "replace": r"follow_redirects\1=", "note": "kw"},
        {"scope": "import", "match": r"^(\s*)import requests$", "replace": r"\1import httpx", "note": "import"},
    ],
)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "client.py").write_text(CLIENT_PY, encoding="utf-8")
    return tmp_path


def _client_sites() -> list[Site]:
    return [
        _site("app/client.py", 2, "import requests", symbol="<module>", risk="low", usage_kind="import"),
        _site("app/client.py", 6, "    resp = requests.get(url, allow_redirects=True)", symbol="fetch",
              risk="low", usage_kind="call", api="requests.get"),
        _site("app/client.py", 11, "    return requests.head(url).status_code", symbol="ping",
              risk="low", usage_kind="call", api="requests.head"),
    ]


def _apply(text: str, edits: list[Edit]) -> str:
    lines = text.split("\n")
    for e in sorted(edits, key=lambda x: x.start_line, reverse=True):
        assert "\n".join(lines[e.start_line - 1 : e.end_line]) == e.old_text
        lines[e.start_line - 1 : e.end_line] = e.new_text.split("\n")
    return "\n".join(lines)


def test_planner_forced_offline() -> None:
    p = Planner(_cfg())
    assert p.mode == MODE_OFFLINE
    assert p.name == MODE_OFFLINE


def test_offline_rules_edits_rewrite_calls_and_import(repo: Path) -> None:
    sites = _client_sites()
    planner = Planner(_cfg(), mode=MODE_OFFLINE)
    batch = Batch(id="b01", risk="low", site_ids=[s.id for s in sites])
    edits = planner.edits_for_batch(batch, {s.id: s for s in sites}, repo, SPEC)

    by_line = {e.start_line: e for e in edits}
    assert set(by_line) == {2, 6, 11}
    assert by_line[2].old_text == "import requests" and by_line[2].new_text == "import httpx"
    assert by_line[6].new_text == "    resp = httpx.get(url, follow_redirects=True)"
    assert by_line[11].new_text == "    return httpx.head(url).status_code"
    assert all(e.rationale.startswith("offline-rules") for e in edits)
    assert sorted(sid for e in edits for sid in e.site_ids) == sorted(s.id for s in sites)
    assert all(s.status == "pending" for s in sites)

    new = _apply(CLIENT_PY, edits)
    ast.parse(new)
    assert "requests" not in new


def test_offline_rules_skip_site_without_matching_rule(repo: Path) -> None:
    odd = _site("app/client.py", 15, "    return urlopen_custom(url)", symbol="weird", risk="low",
                usage_kind="call", api="requests.get")
    planner = Planner(_cfg(), mode=MODE_OFFLINE)
    edits = planner.edits_for_batch(Batch(id="b01", risk="low", site_ids=[odd.id]), {odd.id: odd}, repo, SPEC)
    assert edits == []
    assert odd.status == "skipped"
    assert "no spec rule matches" in odd.skip_reason


def test_offline_rules_keep_rule_pins_file(repo: Path) -> None:
    spec = MigrationSpec.from_dict({**SPEC.to_dict(), "rules": [
        {"scope": "keep", "file_match": r"^def ping", "note": "ping must stay on requests"}, *SPEC.rules]})
    sites = _client_sites()
    planner = Planner(_cfg(), mode=MODE_OFFLINE)
    batch = Batch(id="b01", risk="low", site_ids=[s.id for s in sites])
    assert planner.edits_for_batch(batch, {s.id: s for s in sites}, repo, spec) == []
    assert all(s.status == "skipped" and "ping must stay on requests" in s.skip_reason for s in sites)


def test_offline_plan_with_edits_is_deterministic(repo: Path) -> None:
    def run() -> dict[str, Any]:
        sites = _client_sites()
        classify_sites(sites, None, _cfg())
        plan = Planner(_cfg(), mode=MODE_OFFLINE).plan(SPEC, sites, repo=repo)
        return plan.to_dict()

    first, second = run(), run()
    assert first == second
    assert first["planner"] == MODE_OFFLINE
    batches = first["batches"]
    assert batches and all(b["edits"] for b in batches)
    assert sorted(sid for b in batches for sid in b["site_ids"]) == sorted(s.id for s in _client_sites())
    assert (repo / "app" / "client.py").read_text(encoding="utf-8") == CLIENT_PY  # planning never writes
