"""Tests for the public-api feature (ariadne/features/public_api.py + _public_api_scan.py)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import public_api as pa
from ariadne.features._public_api_scan import Resolver, literal_all, resolve_relative

ENTRIES = ["requests.get", "requests.Session", "requests.Response", "requests.HTTPError",
           "requests.exceptions.Timeout", "requests.Timeout"]
TARGETS = ["httpx.get", "httpx.Client", "httpx.Response", "httpx.HTTPStatusError",
           "httpx.TimeoutException", "httpx.TimeoutException"]

CLIENT = '''"""Client module."""
import requests
from requests import Session as S
from typing import Optional

__all__ = ["Client", "fetch", "fetch_raw", "MyError", "DEFAULT"]

DEFAULT = requests.Session


class MyError(requests.HTTPError):
    """Raised on failures."""


class Client:
    """Wraps a requests.Session for pooling."""

    def __init__(self, session: Optional[S] = None, retries: int = 3) -> None:
        self.session = session or requests.Session()
        self._raw = None

    def get(self, url: str) -> "requests.Response":
        return self.session.get(url)

    def check(self, url):
        resp = self.session.get(url)
        resp.raise_for_status()
        return resp.json()

    def _private(self, s: requests.Session) -> None:
        pass


def fetch(url, timeout=requests.Timeout):
    try:
        resp = requests.get(url)
    except requests.exceptions.Timeout:
        raise
    if resp.status_code >= 400:
        raise requests.HTTPError("bad")
    return resp


def fetch_raw(url):
    return requests.get(url)


def not_exported(s: requests.Session) -> None:
    pass


def uses_adapter(a: "requests.adapters.HTTPAdapter") -> None:
    pass
'''

IMPL = '''import requests


def make(s: requests.Session) -> int:
    return 1


def _hidden(s: requests.Session) -> int:
    return 1
'''

INIT = '''from ._impl import make
from .client import Client
from requests import Session
'''

UTILS = '''"""No __all__ here: every non-underscore def is public."""
import requests


def clean(url: str) -> str:
    return url


def adapter(a: "requests.adapters.HTTPAdapter") -> None:
    """Mounts an adapter."""
'''

TEST_FILE = '''import requests


def helper(s: requests.Session) -> None:
    pass
'''


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    pkg = repo / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(INIT)
    (pkg / "client.py").write_text(CLIENT)
    (pkg / "_impl.py").write_text(IMPL)
    (pkg / "utils.py").write_text(UTILS)
    (pkg / "compat.py").write_text("from requests import Session as HttpSession\n__all__ = ['HttpSession']\n")
    (pkg / "broken.py").write_text("def oops(:\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_client.py").write_text(TEST_FILE)
    (repo / "setup.py").write_text("import requests\ndef s(x: requests.Session): pass\n")
    return repo


def _spec(tmp_path: Path) -> Path:
    data = {"id": "requests-to-httpx", "title": "requests to httpx", "description": "d",
            "source_api": ENTRIES, "target_api": TARGETS}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(data))
    return p


def _analyze(repo: Path, **cfg) -> dict:
    return pa.analyze(repo, ENTRIES, TARGETS, {**pa.DEFAULTS, **cfg})


def _by_symbol(report: dict) -> dict[str, dict]:
    return {i["symbol"]: i for i in report["items"]}


def _kinds(item: dict) -> set[tuple[str, str]]:
    return {(r["kind"], r["severity"]) for r in item["reasons"]}


def test_breaking_signatures_defaults_returns_and_raises(tmp_path: Path) -> None:
    items = _by_symbol(_analyze(_repo(tmp_path)))
    init = items["pkg.client.Client.__init__"]
    assert init["severity"] == "breaking"
    assert ("annotation", "breaking") in _kinds(init)  # aliased `S` resolves to requests.Session
    assert init["reasons"][0]["replacement"] == "httpx.Client"
    assert ("return-annotation", "breaking") in _kinds(items["pkg.client.Client.get"])  # string annotation
    fetch = _kinds(items["pkg.client.fetch"])
    assert {("default", "breaking"), ("raises", "breaking"), ("raises", "possibly-breaking"),
            ("returns-value", "possibly-breaking")} <= fetch
    assert ("base-class", "breaking") in _kinds(items["pkg.client.MyError"])
    assert ("attribute", "breaking") in _kinds(items["pkg.client.DEFAULT"])


def test_possibly_breaking_inferred_and_docs(tmp_path: Path) -> None:
    items = _by_symbol(_analyze(_repo(tmp_path)))
    assert items["pkg.client.fetch_raw"]["severity"] == "possibly-breaking"
    check = items["pkg.client.Client.check"]
    assert check["severity"] == "possibly-breaking"
    assert any("raise_for_status" in r["detail"] for r in check["reasons"])
    cls = _kinds(items["pkg.client.Client"])
    assert ("attribute", "possibly-breaking") in cls and ("docstring", "possibly-breaking") in cls


def test_all_privacy_and_test_files_are_honoured(tmp_path: Path) -> None:
    report = _analyze(_repo(tmp_path))
    syms = set(_by_symbol(report))
    assert "pkg.client.not_exported" not in syms           # not in __all__
    assert "pkg.client.uses_adapter" not in syms
    assert "pkg.client.Client._private" not in syms        # underscore method
    assert "pkg._impl._hidden" not in syms                 # private name in private module
    assert not any(s.startswith(("tests", "setup")) for s in syms)
    assert report["skipped"] and report["skipped"][0]["path"] == "pkg/broken.py"


def test_reexports_from_private_module_and_source_library(tmp_path: Path) -> None:
    items = _by_symbol(_analyze(_repo(tmp_path)))
    make = items["pkg._impl.make"]
    assert make["exported_as"] == ["pkg.make"]
    assert "pkg.Client.__init__" in items["pkg.client.Client.__init__"]["exported_as"]
    reexp = items["pkg.compat.HttpSession"]
    assert reexp["kind"] == "re-export" and reexp["severity"] == "breaking"
    assert reexp["signature"] == "from requests import Session as HttpSession"
    assert "pkg.Session" not in items  # no __all__ in the package: an import is not an export


def test_non_entry_library_reference_is_downgraded(tmp_path: Path) -> None:
    items = _by_symbol(_analyze(_repo(tmp_path)))
    adapter = items["pkg.utils.adapter"]
    assert adapter["severity"] == "possibly-breaking"
    assert adapter["reasons"][0]["entry"] == "requests" and adapter["reasons"][0]["replacement"] is None
    assert "pkg.utils.clean" not in items


def test_ignore_kinds_include_methods_and_max_items(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    no_docs = _analyze(repo, ignore_kinds=["docstring"])
    assert "docstring" not in no_docs["by_kind"]
    no_methods = _by_symbol(_analyze(repo, include_methods=False))
    assert not any(s.startswith("pkg.client.Client.") for s in no_methods)
    capped = _analyze(repo, max_items=2)
    assert capped["truncated"] and len(capped["items"]) == 2 and capped["n_affected"] > 2


def test_scan_helpers() -> None:
    tree = ast.parse("__all__ = ['a']\n__all__ += ('b',)\n__all__.extend(['c'])\n__all__.append('d')\n")
    assert literal_all(tree) == ["a", "b", "c", "d"]
    assert literal_all(ast.parse("x = 1\n")) is None
    assert resolve_relative("pkg.sub", "mod", 1) == "pkg.sub.mod"
    assert resolve_relative("pkg.sub", None, 2) == "pkg"
    assert resolve_relative("pkg", "x", 3) is None
    rs = Resolver(ast.parse("import requests as r\n"), ENTRIES, {})
    assert rs.dotted(ast.parse("r.Session", mode="eval").body) == "requests.Session"
    assert rs.mentions("Returns a `requests.Response`, see requests.") == ["requests.Response"]
    assert pa.module_name("src/pkg/__init__.py") == ("pkg", True)
    assert pa.replacement_map(["a"], ["b", "c"]) == {}


def test_redacts_secret_defaults(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    (repo / "api.py").write_text(f"import requests\n\ndef f(s: requests.Session, token='{secret}'):\n    pass\n")
    report = _analyze(repo)
    assert report["n_affected"] == 1
    assert secret not in json.dumps(report)


def test_empty_source_api_is_bad_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        pa.analyze(tmp_path, [" "], [], dict(pa.DEFAULTS))


def test_cli_json_and_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, spec = _repo(tmp_path), _spec(tmp_path)
    assert main(["public-api", "--repo", str(repo), "--spec", str(spec)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["spec"] == "requests-to-httpx" and report["by_severity"]["breaking"] > 0
    assert main(["public-api", "--repo", str(repo), "--spec", str(spec), "--fail-on", "never"]) == 0


def test_cli_clean_repo_and_possibly_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "clean"
    repo.mkdir()
    (repo / "mod.py").write_text("import requests\n\ndef f(url):\n    return requests.get(url)\n")
    spec = _spec(tmp_path)
    assert main(["public-api", "--repo", str(repo), "--spec", str(spec)]) == 0
    assert json.loads(capsys.readouterr().out)["by_severity"]["possibly-breaking"] == 1
    assert main(["public-api", "--repo", str(repo), "--spec", str(spec), "--fail-on", "possibly-breaking"]) == 1


def test_cli_markdown_to_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, spec = _repo(tmp_path), _spec(tmp_path)
    out = tmp_path / "out" / "notes.md"
    rc = main(["public-api", "--repo", str(repo), "--spec", str(spec), "--format", "md", "--out", str(out),
               "--ignore-kind", "docstring"])
    assert rc == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["format"] == "md" and Path(summary["out"]) == out.resolve()
    text = out.read_text()
    assert text.startswith("# Public API changes: requests to httpx")
    assert "## Breaking changes" in text and "## Possibly breaking" in text
    assert "becomes `httpx.Client`" in text and "pkg/broken.py" in text


def test_cli_markdown_no_findings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = tmp_path / "none"
    repo.mkdir()
    (repo / "m.py").write_text("def f(x: int) -> int:\n    return x\n")
    assert main(["public-api", "--repo", str(repo), "--spec", str(_spec(tmp_path)), "--format", "md"]) == 0
    assert "Users should not notice" in capsys.readouterr().out


def test_cli_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = _spec(tmp_path)
    assert main(["public-api", "--repo", str(tmp_path / "missing"), "--spec", str(spec)]) == 2
    assert main(["public-api", "--repo", str(tmp_path), "--spec", str(tmp_path / "nope.json")]) == 2
    assert main(["public-api", "--repo", str(tmp_path), "--spec", str(spec), "--set",
                 "features.public-api.fail_on=sometimes"]) == 2
    assert "error" in capsys.readouterr().err
