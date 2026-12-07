"""Tests for the ``tls-audit`` feature (ariadne/features/tls_audit.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import tls_audit as ta

from _support import make_repo_files as make_repo

OPTS = {"hints": True, "safe_hosts": []}

INSECURE = '''\
import ssl
import requests
import httpx
import urllib3
from ssl import CERT_NONE

requests.get("https://api.acme.io", verify=False)
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
mode = CERT_NONE
ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings()
c = httpx.Client(verify=VERIFY)
'''


def _scan(source: str, opts: dict | None = None, **kw):
    return ta.scan_source(source, "m.py", {**OPTS, **(opts or {})}, **kw)


def _rules(source: str) -> list[str]:
    return [f.rule for f in _scan(source)[0]]


def test_insecure_file_rules() -> None:
    rules = _rules(INSECURE)
    for r in ("verify-disabled", "check-hostname-off", "cert-none", "unverified-context", "warnings-silenced",
              "verify-variable"):
        assert r in rules, r
    assert rules.count("cert-none") == 2  # attribute and from-import name


def test_verify_true_and_ca_path_are_not_findings() -> None:
    findings, hints, _, _ = _scan("import requests\nrequests.get(u, verify=True)\nrequests.get(u, verify='/ca.pem')\n")
    assert findings == [] and [h.rule for h in hints] == ["verify-path"]


def test_session_dataflow_and_attribute() -> None:
    src = ("import requests\nclass A:\n    def __init__(self, s=None):\n        self.s = s or requests.Session()\n"
           "        self.s.verify = False\n    def f(self):\n        return self.s.post(u, verify=False)\n")
    findings, hints, _, _ = _scan(src)
    assert [(f.rule, f.line, f.severity) for f in findings] == [("verify-disabled", 5, "high"), ("verify-disabled", 7, "high")]
    assert {h.rule for h in hints} == {"session-verify-attribute", "verify-per-request"}


def test_httpx_per_request_verify_hint() -> None:
    src = "import httpx\nwith httpx.Client() as c:\n    c.get(u, verify=ctx, cert=('a', 'b'))\n"
    findings, hints, _, _ = _scan(src)
    assert [f.rule for f in findings] == ["verify-variable"]
    assert {h.rule for h in hints} == {"httpx-verify-per-request", "httpx-cert-per-request"}


def test_no_hints_option() -> None:
    _, hints, _, _ = _scan("import requests\nrequests.get(u, verify='/x', cert='c')\n", {"hints": False})
    assert hints == []


def test_aiohttp_ssl_false() -> None:
    src = "import aiohttp\nasync def f():\n    async with aiohttp.ClientSession() as s:\n        await s.get(u, ssl=False)\n"
    assert _rules(src) == ["verify-disabled"]


def test_plain_http_urls_and_safe_hosts() -> None:
    src = ('"""See http://docs.acme.io in the docstring."""\n'
           'A = "http://api.acme.io/v1"\nB = "http://localhost:8000/x"\nC = "http://127.0.0.1/"\n'
           'D = "http://example.com/a"\nE = f"http://{host}/x"\nF = f"http://files.acme.io/{name}"\n'
           'G = "https://secure.acme.io"\nH = "http://10.0.0.5/"\n')
    findings, _, _, _ = _scan(src)
    assert [(f.line, f.code) for f in findings] == [(2, "http://api.acme.io/v1"), (7, "http://files.acme.io/")]


def test_xml_namespaces_skipped() -> None:
    src = ('NS = {"mt": "http://soap.acme.com/2006/meta"}\n'
           'x = "{http://soap.acme.com/2006/meta}Binding"\n'
           'tpl = """<e xmlns:soap="http://schemas.acme.org/soap/"/>"""\n'
           'find(".//a", namespaces={"m": "http://ns.acme.com/"})\n')
    findings, _, _, ns = _scan(src)
    assert findings == [] and ns == 4


def test_extra_safe_host_glob() -> None:
    findings, _, _, _ = _scan('u = "http://intranet.corp/x"\n', {"safe_hosts": ["*.corp"]})
    assert findings == []


def test_test_files_downgrade_http() -> None:
    findings, _, _, _ = _scan('u = "http://api.acme.io"\n', in_test=True)
    assert findings[0].severity == "low"


def test_ignore_marker_and_ca_bundle_hint() -> None:
    findings, hints, hidden, _ = _scan('import requests\nrequests.get(u, verify=False)  # tls-audit: ignore\n'
                                       'os.environ["REQUESTS_CA_BUNDLE"]\n')
    assert findings == [] and hidden == 1 and [h.rule for h in hints] == ["ca-bundle-env"]


def test_warnings_filter() -> None:
    src = ("import warnings\nfrom urllib3.exceptions import InsecureRequestWarning\n"
           "warnings.filterwarnings('ignore', category=InsecureRequestWarning)\n"
           "import requests\nrequests.packages.urllib3.disable_warnings()\n")
    assert _rules(src) == ["warnings-silenced", "warnings-silenced"]


def test_is_safe_host() -> None:
    assert ta.is_safe_host("localhost", []) and ta.is_safe_host("192.168.1.2", []) and ta.is_safe_host("a.test", [])
    assert not ta.is_safe_host("api.github.com", []) and not ta.is_safe_host("172.40.0.1", [])


def test_cli_exit_codes_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": INSECURE, "b.py": 'u = "http://api.acme.io"\n'})
    assert main(["tls-audit", "--repo", str(repo)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["counts"]["plain_http_hosts"] == {"api.acme.io": 1} and not report["ok"]
    assert main(["tls-audit", "--repo", str(repo), "b.py"]) == 0
    capsys.readouterr()
    assert main(["tls-audit", "--repo", str(repo), "b.py", "--fail-on", "medium", "--format", "md"]) == 1
    md = capsys.readouterr().out
    assert "# TLS / transport audit" in md and "api.acme.io" in md


def test_cli_min_severity_include_exclude(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"src/a.py": INSECURE, "vendor/b.py": INSECURE})
    main(["tls-audit", "--repo", str(repo), "--exclude", "vendor/", "--min-severity", "high"])
    report = json.loads(capsys.readouterr().out)
    assert {f["path"] for f in report["findings"]} == {"src/a.py"}
    assert {f["severity"] for f in report["findings"]} == {"high"}


def test_cli_out_and_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": "x = 1\n"})
    out = tmp_path / "tls.md"
    assert main(["tls-audit", "--repo", str(repo), "--format", "md", "--out", str(out)]) == 0
    assert out.read_text().startswith("# TLS") and json.loads(capsys.readouterr().out)["ok"]
    assert main(["tls-audit", "--repo", str(tmp_path / "nope")]) == 2
    assert main(["tls-audit", "--repo", str(repo), "--set", "features.tls-audit.fail_on=\"bogus\""]) == 2


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["tls-audit", "--help"])
    assert e.value.code == 0 and "verify-disabled" in capsys.readouterr().out
