"""Hooks init: generate pre-commit hooks that run Ariadne's checks (printed or written, never installed).

Usage::

    python -m ariadne hooks-init --spec specs/requests-to-httpx.json             # .pre-commit-config.yaml to stdout
    python -m ariadne hooks-init --kind script --spec specs/x.json               # plain POSIX sh pre-commit script
    python -m ariadne hooks-init --kind both --spec S --out hooks/               # writes both files into hooks/
    python -m ariadne hooks-init --spec S --out .pre-commit-config.yaml --force  # overwrite an existing file
    python -m ariadne hooks-init --hooks spec-lint,scan-secrets --python .venv/bin/python

Hooks (``--hooks``, comma list; default all three):

* ``spec-lint``     ``ariadne spec-lint`` on staged MigrationSpec files (``--specs-dir``, default ``specs``);
* ``scan-secrets``  ``ariadne scan-secrets`` on the staged files (exit 1 on findings);
* ``residue``       ``ariadne residue --repo . --spec SPEC --offline`` when Python files are staged
                    (needs ``--spec``; without it the residue hook is left out and a note says so).

``--kind pre-commit`` (default) emits a ``repos: - repo: local`` block for the pre-commit framework
(``language: system``, so the hooks use the Ariadne installed in ``--python``'s environment);
``--kind script`` emits a POSIX ``sh`` script for ``.git/hooks/pre-commit`` that reads the staged file
list with the read-only ``git diff --cached --name-only``; ``--kind both`` emits both. Everything is
offline (no SIE, no API keys). Arguments are shell-quoted; the YAML is parsed back and checked, and
every ``python -m ariadne <cmd>`` it names must exist in this Ariadne.

Without ``--out`` the text is printed. ``--out`` is a file (``--kind pre-commit|script``) or a directory
(``--kind both``: ``.pre-commit-config.yaml`` and ``ariadne-pre-commit.sh``); existing files are not
replaced without ``--force``, and nothing is ever written inside a ``.git`` directory: install the script
yourself (copy it to ``.git/hooks/pre-commit`` and make it executable). Exit codes: 0 ok, 2 bad input.

Config (``features.hooks-init``, optional): ``python`` ("python"), ``specs_dir`` ("specs"),
``hooks`` (["spec-lint", "scan-secrets", "residue"]).
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
from pathlib import Path, PurePosixPath
from typing import Any

FEATURE = {
    "name": "hooks-init",
    "summary": "generate a .pre-commit-config.yaml local-hooks block and/or a POSIX pre-commit script running "
               "ariadne spec-lint / scan-secrets / residue; prints or writes --out, never installs into .git",
    "commands": ["hooks-init"],
}

HOOKS = ("spec-lint", "scan-secrets", "residue")
KINDS = ("pre-commit", "script", "both")
DEFAULTS: dict[str, Any] = {"python": "python", "specs_dir": "specs", "hooks": list(HOOKS)}
FILES = {"pre-commit": ".pre-commit-config.yaml", "script": "ariadne-pre-commit.sh"}
_PYTHON_RE = re.compile(r"^[A-Za-z0-9_.~/+-]+$")
_ARIADNE_CMD = re.compile(r"-m ariadne ([\w-]+)")


def rel_path(value: str, what: str) -> str:
    """A repo-relative POSIX path (no absolute paths, no ``..``)."""
    p = PurePosixPath(value.replace("\\", "/"))
    if not value.strip() or p.is_absolute() or ".." in p.parts or "\n" in value:
        raise ValueError(f"{what} must be a path relative to the repo root, got {value!r}")
    return p.as_posix()


def check_python(value: str) -> str:
    if not value or not _PYTHON_RE.match(value):
        raise ValueError(f"--python must be an interpreter command or path without spaces, got {value!r}")
    return value


def select_hooks(raw: str | list[str] | None, spec: str | None) -> tuple[list[str], list[str]]:
    """(hooks in canonical order, notes)."""
    explicit = raw is not None and not isinstance(raw, list)
    items = [h.strip() for h in (raw.split(",") if isinstance(raw, str) else raw or []) if h.strip()]
    bad = [h for h in items if h not in HOOKS]
    if bad or not items:
        raise ValueError(f"--hooks must be a comma list of {', '.join(HOOKS)}, got {raw!r}")
    notes = []
    if "residue" in items and spec is None:
        if explicit:
            raise ValueError("the residue hook needs --spec PATH (the migration spec, relative to the repo root)")
        items = [h for h in items if h != "residue"]
        notes.append("residue hook left out: pass --spec PATH to add it")
    if not items:
        raise ValueError("no hooks left to generate")
    return [h for h in HOOKS if h in items], notes


def _regex_dir(d: str) -> str:
    prefix = "" if d == "." else re.escape(d.rstrip("/") + "/")  # pre-commit paths have no "./" prefix
    return "^" + prefix + r".*\.json$"


def precommit_doc(hooks: list[str], *, python: str, spec: str | None, specs_dir: str) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    if "spec-lint" in hooks:
        entries.append({"id": "ariadne-spec-lint", "name": "ariadne spec-lint",
                        "entry": shlex.join([python, "-m", "ariadne", "spec-lint", "--format", "text"]),
                        "language": "system", "files": _regex_dir(specs_dir), "pass_filenames": True})
    if "scan-secrets" in hooks:
        entries.append({"id": "ariadne-scan-secrets", "name": "ariadne scan-secrets",
                        "entry": shlex.join([python, "-m", "ariadne", "scan-secrets", "--format", "text"]),
                        "language": "system", "types": ["text"], "pass_filenames": True})
    if "residue" in hooks:
        assert spec is not None
        entries.append({"id": "ariadne-residue", "name": "ariadne residue",
                        "entry": shlex.join([python, "-m", "ariadne", "residue", "--repo", ".", "--spec", spec,
                                             "--offline"]),
                        "language": "system", "files": r"\.py$", "pass_filenames": False})
    return {"repos": [{"repo": "local", "hooks": entries}]}


def render_precommit(hooks: list[str], *, python: str, spec: str | None, specs_dir: str) -> tuple[str, dict[str, Any]]:
    from ariadne.features._ci_init_yaml import dump

    doc = precommit_doc(hooks, python=python, spec=spec, specs_dir=specs_dir)
    header = ["Generated by `ariadne hooks-init`: Ariadne checks as local pre-commit hooks (offline).",
              "Merge this repos entry into an existing .pre-commit-config.yaml if you already have one;",
              "then run `pre-commit install` yourself (ariadne does not install hooks)."]
    return dump(doc, header), doc


def render_script(hooks: list[str], *, python: str, spec: str | None, specs_dir: str) -> str:
    q = shlex.quote
    lines = [
        "#!/bin/sh",
        "# Generated by `ariadne hooks-init`: Ariadne checks on the staged files (offline).",
        "# Install by hand: copy to .git/hooks/pre-commit and make it executable (chmod +x).",
        "# ariadne never writes into .git. Set ARIADNE_PYTHON to use another interpreter.",
        "set -u",
        f"PY=\"${{ARIADNE_PYTHON:-{python}}}\"",
        "status=0",
        "",
        "# staged (added/copied/modified/renamed) files matching a pathspec, NUL-separated (read-only git)",
        "staged() {",
        "    git diff --cached --name-only -z --diff-filter=ACMR -- \"$@\"",
        "}",
        "has_staged() {",
        "    [ -n \"$(git diff --cached --name-only --diff-filter=ACMR -- \"$@\")\" ]",
        "}",
    ]
    if "spec-lint" in hooks:
        d = specs_dir.rstrip("/")
        lines += ["", "# spec-lint: staged MigrationSpec files",
                  f"if has_staged {q(d + '/*.json')}; then",
                  f"    staged {q(d + '/*.json')} | xargs -0 \"$PY\" -m ariadne spec-lint --format text || status=1",
                  "fi"]
    if "scan-secrets" in hooks:
        lines += ["", "# scan-secrets: every staged file",
                  "if has_staged .; then",
                  "    staged . | xargs -0 \"$PY\" -m ariadne scan-secrets --format text || status=1",
                  "fi"]
    if "residue" in hooks:
        assert spec is not None
        lines += ["", "# residue: source-API references left in the repo (only when Python files are staged)",
                  f"SPEC={q(spec)}",
                  "if has_staged '*.py'; then",
                  "    \"$PY\" -m ariadne residue --repo . --spec \"$SPEC\" --offline >/dev/null || {",
                  "        echo \"ariadne residue: unexpected residue (run: $PY -m ariadne residue --repo . "
                  "--spec '$SPEC' --offline)\" >&2",
                  "        status=1",
                  "    }",
                  "fi"]
    lines += ["", "if [ \"$status\" -ne 0 ]; then",
              "    echo \"ariadne pre-commit checks failed; fix the findings above or bypass with --no-verify\" >&2",
              "fi", "exit \"$status\""]
    return "\n".join(lines) + "\n"


def validate_precommit(text: str, hooks: list[str]) -> list[str]:
    from ariadne.features._ci_init_yaml import YamlError, load

    try:
        doc = load(text)
    except YamlError as e:
        return [f"YAML does not parse: {e}"]
    repos = doc.get("repos") if isinstance(doc, dict) else None
    if not isinstance(repos, list) or len(repos) != 1 or not isinstance(repos[0], dict):
        return ["expected a single 'repos' entry"]
    local = repos[0]
    errs = [] if local.get("repo") == "local" else ["repo must be 'local'"]
    entries = local.get("hooks")
    if not isinstance(entries, list) or len(entries) != len(hooks):
        return [*errs, f"expected {len(hooks)} hook(s)"]
    for h in entries:
        missing = [k for k in ("id", "name", "entry", "language") if not h.get(k)]
        if missing:
            errs.append(f"hook {h.get('id')!r} lacks {missing}")
        if h.get("language") != "system":
            errs.append(f"hook {h.get('id')!r} must use language: system")
        if h.get("files"):
            try:
                re.compile(h["files"])
            except re.error as e:
                errs.append(f"hook {h.get('id')!r} files regex: {e}")
    return errs


def unknown_commands(text: str) -> list[str]:
    from ariadne.features.ci_init import known_commands

    known = known_commands() or set()
    return sorted(set(_ARIADNE_CMD.findall(text)) - known)


def generate(kind: str, hooks: list[str], *, python: str, spec: str | None, specs_dir: str) -> dict[str, str]:
    """{kind: text} for the requested kind(s); RuntimeError when a generated file fails its checks."""
    out: dict[str, str] = {}
    if kind in ("pre-commit", "both"):
        text, _ = render_precommit(hooks, python=python, spec=spec, specs_dir=specs_dir)
        problems = validate_precommit(text, hooks)
        if problems:
            raise RuntimeError(f"generated .pre-commit-config.yaml is invalid: {problems[:5]}")
        out["pre-commit"] = text
    if kind in ("script", "both"):
        out["script"] = render_script(hooks, python=python, spec=spec, specs_dir=specs_dir)
    missing = unknown_commands("".join(out.values()))
    if missing:
        raise RuntimeError(f"generated hooks call unknown ariadne command(s): {missing}")
    return out


def _outside_git(path: Path) -> Path:
    if path.is_symlink():  # a (dangling) link could lead the write into .git/hooks
        raise ValueError(f"refusing to write through the symlink {path}")
    if ".git" in path.resolve().parts:
        raise ValueError(f"refusing to write inside a .git directory ({path}); copy the hook there yourself")
    return path


def targets(kind: str, out: Path) -> dict[str, Path]:
    out = _outside_git(out.expanduser()).resolve()
    if kind == "both":
        if out.exists() and not out.is_dir():
            raise ValueError(f"--kind both needs --out to be a directory, {out} is a file")
        return {k: _outside_git(out / FILES[k]) for k in ("pre-commit", "script")}
    if out.is_dir():
        return {kind: _outside_git(out / FILES[kind])}
    return {kind: out}


def write(files: dict[str, str], paths: dict[str, Path], *, force: bool) -> list[str]:
    existing = [str(p) for p in paths.values() if p.exists()]
    if existing and not force:
        raise ValueError(f"{', '.join(existing)} already exist(s); pass --force to overwrite")
    written = []
    for kind, path in paths.items():
        if path.is_dir():
            raise ValueError(f"{path} is a directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(files[kind], encoding="utf-8")
        if kind == "script":
            path.chmod(0o755)
        written.append(str(path))
    return written


def cmd_hooks_init(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact

    opts = feature_config(_config(args), "hooks-init", DEFAULTS)
    python = check_python(args.python or str(opts["python"]))
    specs_dir = rel_path(args.specs_dir or str(opts["specs_dir"]), "--specs-dir")
    spec = rel_path(args.spec, "--spec") if args.spec is not None else None
    hooks, notes = select_hooks(args.hooks if args.hooks is not None else list(opts["hooks"]), spec)
    files = generate(args.kind, hooks, python=python, spec=spec, specs_dir=specs_dir)
    files = {k: redact(v) for k, v in files.items()}
    if args.out is None:
        if len(files) == 1:
            print(next(iter(files.values())), end="")
        else:
            print("\n".join(f"# ==> {FILES[k]} <==\n{v}" for k, v in files.items()), end="")
        for n in notes:
            print(f"# note: {n}")
        return 0
    written = write(files, targets(args.kind, args.out), force=args.force)
    print(json.dumps({"written": written, "kind": args.kind, "hooks": hooks, "python": python, "spec": spec,
                      "notes": notes, "installed": False,
                      "next": "pre-commit: `pre-commit install`; script: copy it to .git/hooks/pre-commit "
                              "and chmod +x (ariadne does neither)"}, indent=2))
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("hooks-init", help="generate pre-commit hooks (pre-commit config and/or sh script) running "
                                          "ariadne spec-lint/scan-secrets/residue; never installs them")
    p.add_argument("--kind", choices=KINDS, default="pre-commit",
                   help="pre-commit config (default), plain sh script, or both")
    p.add_argument("--hooks", default=None, help=f"comma list of {', '.join(HOOKS)} (default all)")
    p.add_argument("--spec", default=None, help="MigrationSpec path relative to the repo root (residue hook)")
    p.add_argument("--specs-dir", default=None, help="directory of spec files linted on commit (default specs)")
    p.add_argument("--python", default=None, help="interpreter running ariadne in the hooks (default python)")
    p.add_argument("--out", type=Path, default=None,
                   help="write here instead of printing (a file; a directory with --kind both)")
    p.add_argument("--force", action="store_true", help="overwrite existing files")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_hooks_init)
