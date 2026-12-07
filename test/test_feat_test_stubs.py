"""Tests for the ``test-stubs`` feature (ariadne/features/test_stubs.py)."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import test_stubs as ts

API = '''\
import asyncio
import requests
from requests.exceptions import HTTPError

TIMEOUT = 5


def fetch(url, *, timeout=TIMEOUT):
    return requests.get(url, timeout=timeout).json()


def guarded(url):
    try:
        return fetch(url)
    except HTTPError:
        return None


async def afetch(url, retries=3):
    return requests.get(url)


def outer(x):
    def inner(y):
        return requests.post(y)
    return inner(x)


class Client:
    def __init__(self, base, session=None):
        self.session = session or requests.Session()

    def get(self, path, result, *args, **kwargs):
        return requests.get(self.base + path)

    @property
    def status(self):
        return requests.head(self.base)

    @classmethod
    def build(cls, base):
        return cls(base, requests.Session())

    @staticmethod
    def ping(lambda_, class_):
        return requests.get("x")
'''

SPEC = {"id": "requests-to-httpx", "title": "t", "description": "d",
        "source_api": ["requests.get", "requests.post", "requests.head", "requests.Session",
                       "requests.exceptions.HTTPError"],
        "target_api": ["httpx.get"]}


def _line(text: str, needle: str) -> int:
    return next(i for i, ln in enumerate(text.splitlines(), 1) if needle in ln)


def _site(path: str, text: str, needle: str, risk: str = "medium", status: str = "applied") -> dict:
    line = _line(text, needle)
    return {"id": f"{path}#{line}", "path": path, "line": line, "snippet": text.splitlines()[line - 1].strip(),
            "risk": risk, "status": status}


@pytest.fixture
def env(tmp_path: Path) -> dict:
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("")
    (repo / "src" / "pkg" / "api.py").write_text(API)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_api.py").write_text("import requests\n\ndef test_x():\n    requests.get('u')\n")
    (repo / "pyproject.toml").write_text('[project]\ndependencies = ["requests"]\n')
    rel = "src/pkg/api.py"
    sites = [
        _site(rel, API, "import requests", "low"),
        _site(rel, API, "return requests.get(url, timeout", "high"),
        _site(rel, API, "except HTTPError", "low"),
        _site(rel, API, "async def afetch", "medium"),
        _site(rel, API, "return requests.post(y)"),
        _site(rel, API, "self.session = session or"),
        _site(rel, API, 'return requests.get(self.base + path)'),
        _site(rel, API, "return requests.head"),
        _site(rel, API, "return cls(base"),
        _site(rel, API, 'return requests.get("x")'),
        {"id": "tests/test_api.py#4", "path": "tests/test_api.py", "line": 4, "snippet": "requests.get('u')",
         "risk": "low"},
        {"id": "pyproject.toml#2", "path": "pyproject.toml", "line": 2, "snippet": "requests", "risk": "low"},
    ]
    run = tmp_path / "run"
    run.mkdir()
    (run / "sites.json").write_text(json.dumps(sites))
    (run / "summary.json").write_text(json.dumps({"repo": str(repo)}))
    (run / "plan.json").write_text(json.dumps({"spec": SPEC, "batches": []}))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    return {"repo": repo, "run": run, "spec": spec, "tmp": tmp_path}


def _json(capsys, argv: list[str]) -> dict:
    assert main(argv) == 0
    return json.loads(capsys.readouterr().out)


def _by_func(data: dict) -> dict:
    return {f["function"]: f for f in data["functions"]}


def test_feature_registered():
    assert ts.FEATURE["commands"] == ["test-stubs"]
    assert ts.FEATURE["name"] == "test-stubs"


@pytest.mark.parametrize("rel,mod", [("src/pkg/api.py", "pkg.api"), ("pkg/__init__.py", "pkg"),
                                     ("a/b/c.py", "a.b.c"), ("lib/x.py", "x"), ("mod.py", "mod")])
def test_module_name(rel, mod):
    assert ts.module_name(rel) == mod


def test_run_mode_functions_and_kinds(env, capsys):
    data = _json(capsys, ["test-stubs", "--run", str(env["run"])])
    funcs = _by_func(data)
    assert funcs["fetch"]["kind"] == "function"
    assert funcs["afetch"]["async"] is True
    assert funcs["Client.__init__"]["kind"] == "constructor"
    assert funcs["Client.get"]["kind"] == "method"
    assert funcs["Client.status"]["kind"] == "property"
    assert funcs["Client.build"]["kind"] == "classmethod"
    assert funcs["Client.ping"]["kind"] == "staticmethod"
    assert data["summary"]["n_files"] == 1
    assert data["files"][0]["file"] == "test_pkg_api_characterization.py"
    assert data["source"] == "run" and data["spec"] == "requests-to-httpx"


def test_nested_function_attributed_to_outer(env, capsys):
    funcs = _by_func(_json(capsys, ["test-stubs", "--run", str(env["run"])]))
    assert "outer" in funcs and "outer.inner" not in funcs
    assert funcs["outer"]["via_nested"] == ["outer.inner"]


def test_skipped_reasons(env, capsys):
    data = _json(capsys, ["test-stubs", "--run", str(env["run"])])
    reasons = {s["path"] + ":" + str(s["line"]): s["reason"] for s in data["skipped"]}
    assert any("module-level" in r for r in reasons.values())
    assert reasons["tests/test_api.py:4"] == "site is inside a test file"
    assert reasons["pyproject.toml:2"] == "not a Python file"


def test_mock_suggestions(env, capsys):
    funcs = _by_func(_json(capsys, ["test-stubs", "--run", str(env["run"])]))
    m = funcs["fetch"]["mocks"]
    assert [x["target"] for x in m] == ["pkg.api.requests"]
    assert m[0]["apis"] == ["requests.get"] and m[0]["patch"] is True
    exc = funcs["guarded"]["mocks"]
    assert exc and exc[0]["target"] == "pkg.api.HTTPError" and exc[0]["patch"] is False
    assert "exception" in exc[0]["note"]


def test_generated_source_compiles_and_has_structure(env, capsys):
    data = _json(capsys, ["test-stubs", "--run", str(env["run"])])
    src = data["files"][0]["source"]
    tree = ast.parse(src)
    names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert "test_fetch_characterization" in names and len(names) == len(set(names))
    assert "from pkg.api import Client, afetch, fetch, guarded, outer" in src
    assert "from unittest import mock" in src and "import asyncio" in src
    assert '@mock.patch("pkg.api.requests")' in src
    assert "# Arrange" in src and "# Act" in src and "# Assert" in src
    assert "asyncio.run(afetch(url))" in src
    assert "result = fetch(url)" in src
    assert "obj.status\n" in src
    assert "Client.build(base)" in src
    assert "Client.ping(lambda_, class_)" in src
    assert '@pytest.mark.skip(reason="TODO' in src


def test_param_name_collisions_get_fresh_names(env, capsys):
    src = _json(capsys, ["test-stubs", "--run", str(env["run"])])["files"][0]["source"]
    # Client.get has a parameter called ``result``
    assert "result_ = obj.get(path, result)" in src
    assert "optional arguments: *args, **kwargs" in src


def test_optional_parameters_listed_not_passed(env, capsys):
    src = _json(capsys, ["test-stubs", "--run", str(env["run"])])["files"][0]["source"]
    assert "# optional arguments: timeout=TIMEOUT" in src
    assert "# optional Client() arguments: session=None" in src
    assert "obj = Client(init_base)" in src


def test_text_format_prints_sources(env, capsys):
    assert main(["test-stubs", "--run", str(env["run"]), "--format", "text"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# ===== test_pkg_api_characterization.py (src/pkg/api.py) =====")
    ast.parse(out)


def test_min_risk_filter(env, capsys):
    data = _json(capsys, ["test-stubs", "--run", str(env["run"]), "--min-risk", "high"])
    assert [f["function"] for f in data["functions"]] == ["fetch"]
    assert data["summary"]["n_sites"] == 1


def test_status_filter(env, capsys):
    data = _json(capsys, ["test-stubs", "--run", str(env["run"]), "--status", "rolled_back"])
    assert data["summary"]["n_sites"] == 0 and data["files"] == []


def test_out_writes_and_refuses_overwrite(env, capsys):
    out = env["tmp"] / "stubs"
    data = _json(capsys, ["test-stubs", "--run", str(env["run"]), "--out", str(out)])
    target = out / "test_pkg_api_characterization.py"
    assert data["written"] == [str(target.resolve())] and target.is_file()
    target.write_text("# edited by hand\n")
    assert main(["test-stubs", "--run", str(env["run"]), "--out", str(out)]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert target.read_text() == "# edited by hand\n"
    assert main(["test-stubs", "--run", str(env["run"]), "--out", str(out), "--force"]) == 0
    assert "def test_fetch_characterization" in target.read_text()


def test_out_inside_run_refused(env, capsys):
    assert main(["test-stubs", "--run", str(env["run"]), "--out", str(env["run"] / "stubs")]) == 2
    assert "run directory" in capsys.readouterr().err
    assert not (env["run"] / "stubs").exists()


def test_out_must_be_directory(env):
    f = env["tmp"] / "file.txt"
    f.write_text("x")
    assert main(["test-stubs", "--run", str(env["run"]), "--out", str(f)]) == 2


def test_spec_scan_mode(env, capsys):
    data = _json(capsys, ["test-stubs", "--repo", str(env["repo"]), "--spec", str(env["spec"])])
    assert data["source"] == "scan"
    funcs = _by_func(data)
    assert {"fetch", "afetch", "Client.get", "Client.ping"} <= set(funcs)
    # usages inside tests/ are skipped, not stubbed
    assert all(not f["path"].startswith("tests/") for f in data["functions"])


def test_skip_marker_configurable(env, capsys):
    data = _json(capsys, ["test-stubs", "--run", str(env["run"]), "--set", "features.test-stubs.skip_marker=false"])
    assert "pytest.mark.skip" not in data["files"][0]["source"]


def test_secret_in_snippet_redacted(env, capsys):
    sites = json.loads((env["run"] / "sites.json").read_text())
    sites[1]["snippet"] = "token = 'ghp_" + "a" * 36 + "'"
    (env["run"] / "sites.json").write_text(json.dumps(sites))
    src = _json(capsys, ["test-stubs", "--run", str(env["run"])])["files"][0]["source"]
    assert "ghp_" + "a" * 36 not in src


def test_missing_file_and_unparsable_file(env, capsys):
    (env["repo"] / "src" / "pkg" / "broken.py").write_text("def f(:\n")
    sites = [{"id": "a", "path": "src/pkg/gone.py", "line": 1, "risk": "low"},
             {"id": "b", "path": "src/pkg/broken.py", "line": 1, "risk": "low"}]
    (env["run"] / "sites.json").write_text(json.dumps(sites))
    data = _json(capsys, ["test-stubs", "--run", str(env["run"])])
    reasons = sorted(s["reason"] for s in data["skipped"])
    assert reasons[0].startswith("does not parse") and reasons[1] == "file not found in repo"


def test_bad_inputs(env):
    assert main(["test-stubs"]) == 2
    assert main(["test-stubs", "--run", str(env["tmp"] / "nope")]) == 2
    assert main(["test-stubs", "--run", str(env["run"]), "--spec", str(env["spec"])]) == 2


def test_build_direct_dedupes_test_names(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "m.py").write_text(textwrap.dedent('''\
        import requests
        class A_B:
            def c(self):
                return requests.get(1)
        class A:
            def b_c(self):
                return requests.get(2)
        '''))
    sites = [{"id": "1", "path": "m.py", "line": 4}, {"id": "2", "path": "m.py", "line": 7}]
    res = ts.build(repo, sites, ["requests.get"], dict(ts.DEFAULTS))
    assert res["files"][0]["tests"] == ["test_a_b_c_characterization", "test_a_b_c_characterization_2"]


def test_generated_file_collects_under_pytest(env, capsys):
    out = env["tmp"] / "gen"
    assert main(["test-stubs", "--run", str(env["run"]), "--out", str(out)]) == 0
    capsys.readouterr()
    fake = env["tmp"] / "fake" / "requests"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("def get(*a, **k): pass\npost = head = get\nclass Session: pass\n")
    (fake / "exceptions.py").write_text("class HTTPError(Exception): pass\n")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(out)],
                          capture_output=True, text=True, cwd=str(env["tmp"]),
                          env={"PYTHONPATH": f"{env['repo'] / 'src'}:{fake.parent}", "PYTHONDONTWRITEBYTECODE": "1",
                               "PATH": "/usr/bin:/bin"}, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "skipped" in proc.stdout and "error" not in proc.stdout.lower()


def test_site_risk_cannot_inject_code_into_generated_tests(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "m.py").write_text("import requests\n\ndef f():\n    return requests.get(1)\n")
    sites = [{"id": "1", "path": "m.py", "line": 4, "risk": "low]\nimport os; os.system('x')  # ["}]
    src = ts.build(repo, sites, ["requests.get"], dict(ts.DEFAULTS))["files"][0]["source"]
    tree = ast.parse(src)
    assert not any(isinstance(n, ast.Import) and n.names[0].name == "os" for n in ast.walk(tree))


def test_file_prefix_cannot_escape_out_dir(env, capsys):
    out = env["tmp"] / "stubs"
    rc = main(["test-stubs", "--run", str(env["run"]), "--out", str(out),
               "--set", "features.test-stubs.file_prefix=../escaped_"])
    assert rc == 2 and "leaves --out" in capsys.readouterr().err
    assert not list(env["tmp"].glob("escaped_*"))


def test_out_refuses_to_write_through_symlink(env):
    out = env["tmp"] / "stubs"
    out.mkdir()
    victim = env["tmp"] / "victim.py"
    victim.write_text("keep\n")
    (out / "test_pkg_api_characterization.py").symlink_to(victim)
    assert main(["test-stubs", "--run", str(env["run"]), "--out", str(out), "--force"]) == 2
    assert victim.read_text() == "keep\n"


def test_mock_args_are_unique():
    tree = ast.parse("import requests\nimport Requests\n\ndef f():\n    return requests.get(1), Requests.get(2)\n")
    fn = tree.body[-1]
    mocks = ts.suggest_mocks(fn, ts._bindings(tree), "m", ["requests.get", "Requests.get"])
    args = [m["arg"] for m in mocks]
    assert len(args) == 2 and len(set(args)) == 2
