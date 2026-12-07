"""Tests for the ``docker-audit`` feature (ariadne/features/docker_audit.py)."""
from __future__ import annotations

import json

import pytest

from ariadne.cli import main
from ariadne.features import docker_audit as da

from _support import make_repo_dir as make_repo

GOOD = """\
FROM python:3.12-slim@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
RUN apt-get update && apt-get install -y --no-install-recommends curl \\
    && rm -rf /var/lib/apt/lists/*
COPY app.py /app/
USER 1000
HEALTHCHECK CMD curl -f http://localhost/ || exit 1
"""


def rules(text: str, dockerignore: bool = False) -> list[str]:
    found, _ = da.audit("Dockerfile", text, has_dockerignore=dockerignore)
    return sorted(f.rule for f in found)


def test_good_dockerfile_is_clean() -> None:
    assert rules(GOOD) == []


@pytest.mark.parametrize("name,ok", [("Dockerfile", True), ("Containerfile", True), ("Dockerfile.prod", True),
                                     ("api.Dockerfile", True), ("x.containerfile", True), ("Dockerfile.dockerignore",
                                                                                           False),
                                     ("docker-compose.yml", False), ("dockerfile_helper.py", False)])
def test_is_dockerfile(name: str, ok: bool) -> None:
    assert da.is_dockerfile(name) is ok


def test_parse_continuations_comments_and_heredoc() -> None:
    text = ("FROM a:1\nRUN echo 1 \\\n  # inner comment\n  && echo 2\nRUN <<EOF\nset -e\ncurl x | sh\nEOF\n"
            "CMD [\"x\"]\n")
    ins = da.parse(text)
    assert [(i.line, i.keyword) for i in ins] == [(1, "FROM"), (2, "RUN"), (5, "RUN"), (9, "CMD")]
    assert ins[1].args == "echo 1 && echo 2"
    assert "curl x | sh" in ins[2].args


def test_escape_directive_backtick() -> None:
    ins = da.parse("# escape=`\nFROM a:1\nRUN echo 1 `\n  echo 2\n")
    assert ins[1].args == "echo 1 echo 2"


@pytest.mark.parametrize("image,ref", [("python:3.12", ("python", "3.12", "")),
                                       ("localhost:5000/app", ("localhost:5000/app", "", "")),
                                       ("reg:5000/app:1.0@sha256:ab", ("reg:5000/app", "1.0", "sha256:ab")),
                                       ("ubuntu", ("ubuntu", "", ""))])
def test_image_ref(image: str, ref: tuple[str, str, str]) -> None:
    assert da.image_ref(image) == ref


def test_from_rules_and_stage_references() -> None:
    text = ("ARG BASE=python:3.12\nFROM golang:1.22 AS build\nFROM build AS second\nFROM scratch\nFROM ${BASE}\n"
            "FROM ubuntu\nFROM nginx:latest\nUSER app\nHEALTHCHECK NONE\n")
    found, _ = da.audit("Dockerfile", text, has_dockerignore=True)
    got = [(f.rule, f.line) for f in found]
    assert ("from-no-digest", 2) in got and ("from-variable", 5) in got
    assert ("from-untagged", 6) in got and ("from-latest", 7) in got
    assert not any(line in (3, 4) for _, line in got)
    var = next(f for f in found if f.rule == "from-variable")
    assert "python:3.12" in var.message


def test_root_user_rules() -> None:
    assert "root-user" in rules("FROM a:1@sha256:x\nHEALTHCHECK NONE\n")
    found, _ = da.audit("Dockerfile", "FROM a@sha256:x\nUSER app\nUSER root\nHEALTHCHECK NONE\n",
                        has_dockerignore=True)
    assert [(f.rule, f.severity, f.line) for f in found] == [("root-user", "high", 3)]
    # USER only in an earlier stage does not count
    assert "root-user" in rules("FROM a@sha256:x AS b\nUSER app\nFROM c@sha256:y\nHEALTHCHECK NONE\n")


def test_add_rules() -> None:
    r = rules("FROM a@sha256:x\nADD https://x.org/a.sh /a\nADD --checksum=sha256:ab https://x.org/b /b\n"
              "ADD app.py /app/\nADD vendor.tar.gz /v/\nUSER 1\nHEALTHCHECK NONE\n")
    assert r == ["add-local", "add-url", "add-url"]
    found, _ = da.audit("D", "FROM a@sha256:x\nADD --checksum=sha256:ab https://x.org/b /b\nUSER 1\nHEALTHCHECK NONE\n",
                        has_dockerignore=True)
    assert found[0].severity == "low"


@pytest.mark.parametrize("cmd", ["curl -fsSL https://x | sh", "wget -qO- https://x | sudo bash",
                                 "curl https://x | python3", "sh -c \"$(curl -fsSL https://x)\"",
                                 "bash <(curl -s https://x)", "curl -s https://x | /bin/bash -s --"])
def test_curl_pipe_shell(cmd: str) -> None:
    assert "curl-pipe-shell" in rules(f"FROM a@sha256:x\nRUN {cmd}\nUSER 1\nHEALTHCHECK NONE\n")


def test_curl_to_file_is_fine() -> None:
    assert rules("FROM a@sha256:x\nRUN curl -o /tmp/x https://x && sha256sum -c x.sha\nUSER 1\nHEALTHCHECK NONE\n") == []


def test_apt_and_apk_hygiene() -> None:
    r = rules("FROM a@sha256:x\nRUN apt-get update && apt-get install -y curl\nRUN apk add git\n"
              "RUN apk add --no-cache git\nUSER 1\nHEALTHCHECK NONE\n")
    assert r == ["apk-no-cache", "apt-no-cleanup", "apt-no-recommends"]
    assert rules("FROM a@sha256:x\nRUN --mount=type=cache,target=/var/cache/apt apt-get install -y "
                 "--no-install-recommends x\nUSER 1\nHEALTHCHECK NONE\n") == []


def test_secrets_in_env_and_arg_are_masked() -> None:
    text = ("FROM a@sha256:x\nENV API_TOKEN=s3cr3tValue99 PATH=/bin\nENV DB_PASSWORD_FILE=/run/secrets/db\n"
            "ARG NPM_TOKEN\nARG GH_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789\nENV TOKEN=$TOKEN\n"
            "USER 1\nHEALTHCHECK NONE\n")
    found, _ = da.audit("Dockerfile", text, has_dockerignore=True)
    got = [(f.rule, f.line, f.severity) for f in found]
    assert got == [("secret-in-env", 2, "high"), ("secret-in-arg", 4, "medium"), ("secret-in-arg", 5, "high")]
    blob = json.dumps([f.to_dict() for f in found])
    assert "s3cr3tValue99" not in blob and "ghp_abc" not in blob


def test_hardcoded_secret_in_run() -> None:
    found, _ = da.audit("Dockerfile", "FROM a@sha256:x\nRUN echo AKIAABCDEFGHIJKLMNOP > /k\nUSER 1\nHEALTHCHECK NONE\n",
                        has_dockerignore=True)
    assert [f.rule for f in found] == ["hardcoded-secret"]
    assert "AKIAABCDEFGHIJKLMNOP" not in found[0].code


def test_copy_all_needs_dockerignore(tmp_path, capsys) -> None:
    text = "FROM a@sha256:x\nCOPY . /app\nCOPY --from=b / /\nUSER 1\nHEALTHCHECK NONE\n"
    assert rules(text) == ["copy-all-no-dockerignore"]
    assert rules(text, dockerignore=True) == []
    repo = make_repo(tmp_path, {"svc/Dockerfile": text, "svc/.dockerignore": ".git\n", "other/Dockerfile": text})
    main(["docker-audit", "--repo", str(repo)])
    rep = json.loads(capsys.readouterr().out)
    assert [f["path"] for f in rep["findings"]] == ["other/Dockerfile"]


def test_chmod_and_healthcheck() -> None:
    assert rules("FROM a@sha256:x\nRUN chmod -R 777 /app\nUSER 1\n") == ["chmod-777", "missing-healthcheck"]


def test_ignore_comment() -> None:
    text = ("FROM a@sha256:x\n# docker-audit: ignore[chmod-777]\nRUN chmod 777 /x\n# docker-audit: ignore\n"
            "RUN curl x | sh\nUSER 1\nHEALTHCHECK NONE\n")
    found, hidden = da.audit("Dockerfile", text, has_dockerignore=True)
    assert found == [] and hidden == 2


def test_cli_end_to_end_formats(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"Dockerfile": "FROM ubuntu\nRUN curl x | sh\n", "api/Containerfile": GOOD})
    rc = main(["docker-audit", "--repo", str(repo)])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1 and rep["files_scanned"] == 2
    assert {f["path"] for f in rep["files"]} == {"Dockerfile", "api/Containerfile"}
    main(["docker-audit", "--repo", str(repo), "--format", "text", "--fail-on", "high"])
    out = capsys.readouterr().out
    assert "Dockerfile:2: high [curl-pipe-shell]" in out
    main(["docker-audit", "--repo", str(repo), "--format", "sarif"])
    sarif = json.loads(capsys.readouterr().out)
    assert {r["ruleId"] for r in sarif["runs"][0]["results"]} >= {"curl-pipe-shell", "from-untagged"}


def test_disable_rule_and_pass(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"Dockerfile": "FROM a@sha256:x\nUSER 1\n"})
    rc = main(["docker-audit", "--repo", str(repo), "--disable-rule", "missing-healthcheck"])
    assert rc == 0 and json.loads(capsys.readouterr().out)["findings"] == []


def test_explicit_odd_name(tmp_path, capsys) -> None:
    repo = make_repo(tmp_path, {"build/image.def": "FROM ubuntu\n"})
    main(["docker-audit", "--repo", str(repo), "build/image.def"])
    rep = json.loads(capsys.readouterr().out)
    assert rep["files_scanned"] == 1 and any(f["rule"] == "from-untagged" for f in rep["findings"])


def test_here_string_is_not_a_heredoc() -> None:
    ins = da.parse('FROM a:1\nRUN cat <<< "x"\nUSER root\nx\nUSER 1\n')
    assert [(i.line, i.keyword) for i in ins] == [(1, "FROM"), (2, "RUN"), (3, "USER"), (4, "X"), (5, "USER")]


def test_line_numbers_ignore_form_feed_and_line_separator() -> None:
    ins = da.parse("FROM a:1\nLABEL x=\"a\fb c\"\nRUN echo hi\n")
    assert [(i.line, i.keyword) for i in ins] == [(1, "FROM"), (2, "LABEL"), (3, "RUN")]


def test_add_url_credentials_redacted_in_message() -> None:
    token = "ghp_" + "A1b2C3d4E5" * 4
    found, _ = da.audit("D", f"FROM a@sha256:x\nADD https://u:{token}@github.com/o/r/x.sh /x\nUSER 1\n"
                             "HEALTHCHECK NONE\n", has_dockerignore=True)
    assert found and all(token not in f.message and token not in f.code for f in found)
