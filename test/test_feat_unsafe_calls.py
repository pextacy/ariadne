"""Tests for the ``unsafe-calls`` feature (ariadne/features/unsafe_calls.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ariadne.cli import main
from ariadne.features import unsafe_calls as uc

from _support import make_repo_files as make_repo

BAD = '''\
import pickle as pk
import subprocess
import yaml
import hashlib
import random
import tempfile
import os
from subprocess import run as sh
import requests
import httpx

def load(blob, user_cmd, data):
    eval(data)
    exec(compile(data, "x", "exec"))
    pk.loads(blob)
    yaml.load(data)
    subprocess.call(user_cmd, shell=True)
    sh("ls -l", shell=True)
    os.system(user_cmd)
    name = tempfile.mktemp()
    digest = hashlib.md5(data).hexdigest()
    requests.get("https://x.org", verify=False)
    return name, digest

def make_token():
    token = random.choice("abcdef")
    return token

def check(user):
    assert user.is_admin
'''

SAFE = '''\
import yaml
import hashlib
import random
import subprocess
from yaml import SafeLoader

eval("1 + 2")
yaml.load(open("f"), Loader=yaml.SafeLoader)
yaml.load(open("f"), SafeLoader)
yaml.safe_load("a: 1")
hashlib.md5(b"x", usedforsecurity=False)
hashlib.sha256(b"x")
x = random.randint(1, 6)
subprocess.run(["ls", "-l"])
class Evaluator:
    def eval(self, x):
        return x
Evaluator().eval("x")
'''


def _rules(source: str, **kw) -> list[str]:
    found, _ = uc.scan_source(source, "m.py", **kw)
    return [f.rule for f in found]


def test_bad_file_hits_every_rule() -> None:
    found, _ = uc.scan_source(BAD, "m.py")
    rules = {f.rule for f in found}
    assert rules == {"eval-exec", "dynamic-compile", "unsafe-deserialize", "yaml-load", "shell-injection",
                     "insecure-tempfile", "weak-hash", "insecure-random", "assert-validation", "tls-verify-disabled"}
    assert all(f.cwe.startswith("CWE-") for f in found)


def test_safe_file_is_clean() -> None:
    assert _rules(SAFE) == []


def test_alias_resolution_and_lookalikes() -> None:
    src = "import marshal as m\nimport json as pickle\nm.loads(b)\npickle.loads(b)\n"
    found, _ = uc.scan_source(src, "m.py")
    assert [(f.rule, f.call) for f in found] == [("unsafe-deserialize", "marshal.loads")]


def test_from_import_alias() -> None:
    src = "from pickle import loads as L\nfrom os import system\nL(b)\nsystem('ls')\n"
    rules = _rules(src)
    assert rules == ["unsafe-deserialize", "shell-injection"]


def test_shell_severity_depends_on_literal() -> None:
    found, _ = uc.scan_source("import os\nos.system('ls')\nos.system(cmd)\n", "m.py")
    assert [f.severity for f in found] == ["medium", "high"]


def test_shell_false_and_list_args_not_flagged() -> None:
    assert _rules("import subprocess\nsubprocess.run(['a'], shell=False)\nsubprocess.Popen(cmd)\n") == []


def test_weak_hash_context_severity_and_hashlib_new() -> None:
    src = ("import hashlib\ndef hash_password(p):\n    return hashlib.sha1(p)\n"
           "checksum = hashlib.new('md5', data)\nok = hashlib.new('sha256')\n")
    found, _ = uc.scan_source(src, "m.py")
    assert [(f.rule, f.severity) for f in found] == [("weak-hash", "medium"), ("weak-hash", "low")]


def test_random_only_flagged_for_secrets() -> None:
    src = "import random\nroll = random.randint(1, 6)\napi_key = ''.join(random.choices('ab', k=8))\n"
    found, _ = uc.scan_source(src, "m.py")
    assert [(f.rule, f.line) for f in found] == [("insecure-random", 3)]


def test_yaml_variants() -> None:
    src = ("import yaml\nyaml.load(s, Loader=yaml.Loader)\nyaml.unsafe_load(s)\nyaml.full_load(s)\n"
           "yaml.load(s, Loader=yaml.CSafeLoader)\n")
    found, _ = uc.scan_source(src, "m.py")
    assert [(f.line, f.severity) for f in found] == [(2, "high"), (3, "high"), (4, "medium")]


def test_assert_in_tests_ignored_and_auth_assert_medium() -> None:
    assert _rules("assert x\n", in_test=True) == []
    found, _ = uc.scan_source("assert x > 0\nassert user.has_perm('a')\n", "m.py")
    assert [f.severity for f in found] == ["low", "medium"]


def test_verify_false_on_tracked_session_and_attribute() -> None:
    src = ("import requests\ns = requests.Session()\ns.verify = False\ns.get(u, verify=False)\n"
           "other.get(u, verify=False)\n")
    found, _ = uc.scan_source(src, "m.py")
    assert [(f.line, f.severity) for f in found] == [(3, "high"), (4, "high"), (5, "medium")]


def test_nosec_marker_suppresses() -> None:
    found, hidden = uc.scan_source("eval(x)  # nosec\nexec(y)  # unsafe-calls: ignore\neval(z)\n", "m.py")
    assert len(found) == 1 and hidden == 2


def test_cli_json_exit_code_and_min_severity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"pkg/a.py": BAD, "pkg/b.py": SAFE, ".venv/lib/x.py": "eval(x)\n"})
    rc = main(["unsafe-calls", "--repo", str(repo)])
    report = json.loads(capsys.readouterr().out)
    assert rc == 1 and report["files_scanned"] == 2
    assert report["counts"]["by_severity"]["high"] >= 5
    rc = main(["unsafe-calls", "--repo", str(repo), "--min-severity", "high"])
    report = json.loads(capsys.readouterr().out)
    assert {f["severity"] for f in report["findings"]} == {"high"}


def test_cli_fail_on_above_findings_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": "assert x\n"})
    assert main(["unsafe-calls", "--repo", str(repo), "--fail-on", "high"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["total"] == 1


def test_cli_include_exclude_and_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"src/a.py": "eval(x)\n", "tests/test_a.py": "eval(y)\n", "tools/t.py": "eval(z)\n"})
    main(["unsafe-calls", "--repo", str(repo), "--exclude", "tests/*", "--include", "*.py"])
    assert {f["path"] for f in json.loads(capsys.readouterr().out)["findings"]} == {"src/a.py", "tools/t.py"}
    main(["unsafe-calls", "--repo", str(repo), "src"])
    assert {f["path"] for f in json.loads(capsys.readouterr().out)["findings"]} == {"src/a.py"}
    main(["unsafe-calls", "--repo", str(repo), "--skip-tests"])
    assert "tests/test_a.py" not in {f["path"] for f in json.loads(capsys.readouterr().out)["findings"]}


def test_cli_sarif_and_md(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": BAD})
    main(["unsafe-calls", "--repo", str(repo), "--format", "sarif"])
    sarif = json.loads(capsys.readouterr().out)
    run = sarif["runs"][0]
    assert sarif["version"] == "2.1.0" and run["results"]
    ids = [r["id"] for r in run["tool"]["driver"]["rules"]]
    assert all(r["ruleId"] in ids and ids[r["ruleIndex"]] == r["ruleId"] for r in run["results"])
    assert run["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"] >= 1
    main(["unsafe-calls", "--repo", str(repo), "--format", "md"])
    md = capsys.readouterr().out
    assert md.startswith("# Unsafe calls") and "CWE-502" in md


def test_cli_out_and_run_artifact_guard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"a.py": "eval(x)\n"})
    out = tmp_path / "o" / "report.sarif"
    assert main(["unsafe-calls", "--repo", str(repo), "--format", "sarif", "--out", str(out)]) == 1
    assert json.loads(out.read_text())["runs"] and json.loads(capsys.readouterr().out)["out"] == str(out)
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan.json").write_text("{}")
    assert main(["unsafe-calls", "--repo", str(repo), "--out", str(run / "x.json")]) == 2
    assert main(["unsafe-calls", "--repo", str(repo), "--out", str(tmp_path / "summary.json")]) == 2


def test_parse_errors_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = make_repo(tmp_path / "r", {"bad.py": "def (:\n", "ok.py": "x = 1\n"})
    assert main(["unsafe-calls", "--repo", str(repo)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["parse_errors"][0]["path"] == "bad.py"


def test_bad_input(tmp_path: Path) -> None:
    assert main(["unsafe-calls", "--repo", str(tmp_path / "missing")]) == 2
    assert main(["unsafe-calls"]) == 2
    assert main(["unsafe-calls", "--repo", str(tmp_path), "--disable-rule", "nope"]) == 2


def test_disable_rule_and_redaction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    key = "sk-ant-" + "a1B2c3D4" * 6
    repo = make_repo(tmp_path / "r", {"a.py": f"eval('{key}' + x)\nassert y\n"})
    main(["unsafe-calls", "--repo", str(repo), "--disable-rule", "assert-validation"])
    out = capsys.readouterr().out
    report = json.loads(out)
    assert [f["rule"] for f in report["findings"]] == ["eval-exec"] and key not in out


def test_help_renders(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["unsafe-calls", "--help"])
    assert e.value.code == 0 and "CWE-502" in capsys.readouterr().out


def test_sarif_uri_is_percent_encoded() -> None:
    report = {"findings": [{"rule": "eval-exec", "severity": "high", "message": "m", "cwe": "CWE-95",
                            "path": "src/my file.py", "line": 1, "col": 1}]}
    loc = uc.render_sarif(report)["runs"][0]["results"][0]["locations"][0]
    assert loc["physicalLocation"]["artifactLocation"]["uri"] == "src/my%20file.py"


def test_out_symlink_to_a_run_artifact_is_refused(tmp_path: Path) -> None:
    from ariadne.features._unsafe_calls_common import check_out_path

    run = tmp_path / "run"
    run.mkdir()
    (run / "plan.json").write_text("{}")
    link = tmp_path / "report.out"
    link.symlink_to(run / "plan.json")
    with pytest.raises(ValueError):
        check_out_path(link)


def test_resolve_roots_without_repo_resolves_base_through_symlinks(tmp_path: Path) -> None:
    import argparse

    from ariadne.features._unsafe_calls_common import resolve_roots

    real = make_repo(tmp_path / "real", {"src/a.py": "eval(x)\n"})
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    base, roots = resolve_roots(argparse.Namespace(paths=[link / "src"], repo=None))
    assert base == base.resolve() == (real / "src").resolve()
    assert [r.relative_to(base).as_posix() or "." for r in roots] == ["."]
    # a symlink root itself stays a symlink (reported, never followed) and is still relative to a resolved base
    base, roots = resolve_roots(argparse.Namespace(paths=[link], repo=None))
    assert base == base.resolve() and roots[0].is_symlink() and roots[0].relative_to(base).as_posix() == "link"
