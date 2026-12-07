"""Generate a CI workflow that runs Ariadne's checks on a target repo (GitHub Actions or GitLab CI).

Usage::

    python -m ariadne ci-init --spec specs/requests-to-httpx.json                      # print GitHub YAML
    python -m ariadne ci-init --provider gitlab --spec migrations/httpx.json --python 3.11
    python -m ariadne ci-init --spec S --write --repo path/to/repo          # .github/workflows/ariadne.yml
    python -m ariadne ci-init --provider gitlab --spec S --write --repo R --force   # overwrite .gitlab-ci.yml

The generated pipeline installs Ariadne (``--install``, a pip requirement; default ``ariadne``, set it to
e.g. a ``git+https://...`` URL or a wheel path) and then, all offline (no SIE, no API keys):

1. ``spec-lint`` the migration spec;
2. ``plan --offline`` a dry run into ``.ariadne/run`` (retrieve, confirm, classify, plan; repo untouched);
3. ``plan-check`` the plan against the checkout;
4. ``residue`` for what still references the source API (report only unless ``--residue-gate``);
5. reporting: GitHub gets ``gh-annotations`` (+ step summary) and a ``sarif`` upload to code scanning;
   GitLab gets a ``codequality`` report artifact (merge-request widget) and the SARIF file as an artifact.

The YAML is built from Python data by a small block-style emitter, parsed back by a stdlib parser and
checked for structure (GitHub: ``on``/``jobs``/``runs-on``/``steps`` each with ``uses`` xor ``run``;
GitLab: ``stages`` and every job's ``stage``/``script``) and for ``python -m ariadne <cmd>`` names that
this Ariadne does not have. Without ``--write`` the YAML is printed (dry run). ``--write`` needs
``--repo`` and refuses to replace an existing file unless ``--force``; it prints a JSON summary.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path, PurePosixPath
from typing import Any

FEATURE = {
    "name": "ci-init",
    "summary": "generate a GitHub Actions or GitLab CI workflow running spec-lint, plan, plan-check, residue "
               "and SARIF/Code Quality reporting (dry run unless --write)",
    "commands": ["ci-init"],
}

PROVIDERS = ("github", "gitlab")
TARGETS = {"github": ".github/workflows/ariadne.yml", "gitlab": ".gitlab-ci.yml"}
DEFAULTS: dict[str, Any] = {
    "install": "ariadne",
    "python": "3.12",
    "branch": "main",
    "run_dir": ".ariadne/run",
}
_GITLAB_RESERVED = {"stages", "variables", "default", "include", "workflow", "image", "services",
                    "before_script", "after_script", "cache"}
_ARIADNE_CMD = re.compile(r"python -m ariadne ([\w-]+)")


def _relative_path(value: str, what: str) -> str:
    p = PurePosixPath(value.replace("\\", "/"))
    if not value.strip() or p.is_absolute() or ".." in p.parts:
        raise ValueError(f"{what} must be a path relative to the repo root, got {value!r}")
    return p.as_posix()


def _check_python(version: str) -> str:
    if not re.fullmatch(r"3\.\d{1,2}", version):
        raise ValueError(f"--python must look like 3.12, got {version!r}")
    return version


def _check_branch(branch: str) -> str:
    # interpolated into a quoted GitLab rule expression: no quotes, spaces or other syntax
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", branch) or ".." in branch:
        raise ValueError(f"--branch must be a plain git branch name, got {branch!r}")
    return branch


def ariadne_steps(*, residue_gate: bool) -> dict[str, str]:
    """The shell lines of the shared checks, keyed by purpose (env vars are set by the workflow)."""
    residue = 'python -m ariadne residue --repo . --spec "$ARIADNE_SPEC" --run "$ARIADNE_RUN_DIR" --out ariadne-residue.json'
    return {
        "install": 'python -m pip install "$ARIADNE_INSTALL"',
        "spec_lint": 'python -m ariadne spec-lint "$ARIADNE_SPEC"',
        "plan": 'python -m ariadne plan --offline --repo . --spec "$ARIADNE_SPEC" --run-dir "$ARIADNE_RUN_DIR"',
        "plan_check": 'python -m ariadne plan-check --run "$ARIADNE_RUN_DIR" --repo .',
        "residue": residue if residue_gate else residue + " || true",
        "sarif": 'python -m ariadne sarif --run "$ARIADNE_RUN_DIR" --out ariadne.sarif',
    }


def github_workflow(spec: str, *, python: str, install: str, branch: str, run_dir: str,
                    residue_gate: bool) -> dict[str, Any]:
    """The GitHub Actions workflow as data."""
    s = ariadne_steps(residue_gate=residue_gate)
    always = "always()"
    return {
        "name": "ariadne",
        "on": {"pull_request": None, "push": {"branches": [branch]}, "workflow_dispatch": None},
        "permissions": {"contents": "read", "security-events": "write"},
        "env": {"ARIADNE_SPEC": spec, "ARIADNE_INSTALL": install, "ARIADNE_RUN_DIR": run_dir},
        "jobs": {"ariadne": {
            "runs-on": "ubuntu-latest",
            "timeout-minutes": 30,
            "steps": [
                {"name": "Check out", "uses": "actions/checkout@v4"},
                {"name": "Set up Python", "uses": "actions/setup-python@v5", "with": {"python-version": python}},
                {"name": "Install Ariadne", "run": s["install"]},
                {"name": "Lint the migration spec", "run": s["spec_lint"]},
                {"name": "Plan the migration (offline dry run)", "run": s["plan"]},
                {"name": "Check the plan against the checkout", "run": s["plan_check"]},
                {"name": "Residue scan", "run": s["residue"]},
                {"name": "Annotate sites", "if": always,
                 "run": 'python -m ariadne gh-annotations --run "$ARIADNE_RUN_DIR" --summary "$GITHUB_STEP_SUMMARY"'},
                {"name": "Export SARIF", "if": always, "run": s["sarif"]},
                {"name": "Upload SARIF to code scanning", "if": always, "uses": "github/codeql-action/upload-sarif@v3",
                 "with": {"sarif_file": "ariadne.sarif", "category": "ariadne"}},
                {"name": "Keep the run artifacts", "if": always, "uses": "actions/upload-artifact@v4",
                 "with": {"name": "ariadne-run", "path": run_dir, "if-no-files-found": "ignore"}},
            ],
        }},
    }


def gitlab_pipeline(spec: str, *, python: str, install: str, branch: str, run_dir: str,
                    residue_gate: bool) -> dict[str, Any]:
    """The GitLab CI pipeline as data."""
    s = ariadne_steps(residue_gate=residue_gate)
    rules = [{"if": "$CI_PIPELINE_SOURCE == 'merge_request_event'"},
             {"if": f"$CI_COMMIT_BRANCH == '{branch}'"}]
    return {
        "stages": ["lint", "plan", "report"],
        "variables": {"ARIADNE_SPEC": spec, "ARIADNE_INSTALL": install, "ARIADNE_RUN_DIR": run_dir},
        "default": {"image": f"python:{python}-slim", "before_script": [s["install"]]},
        "ariadne-spec-lint": {"stage": "lint", "rules": rules, "script": [s["spec_lint"]]},
        "ariadne-plan": {
            "stage": "plan", "rules": rules,
            "script": [s["plan"], s["plan_check"]],
            "artifacts": {"when": "always", "paths": [run_dir + "/"]},
        },
        "ariadne-report": {
            "stage": "report", "rules": rules, "needs": ["ariadne-plan"],
            "script": [s["residue"], s["sarif"],
                       'python -m ariadne codequality --run "$ARIADNE_RUN_DIR" --out gl-code-quality-report.json'],
            "artifacts": {"when": "always", "paths": ["ariadne.sarif", "ariadne-residue.json"],
                          "reports": {"codequality": "gl-code-quality-report.json"}},
        },
    }


def _github_problems(doc: dict[str, Any]) -> list[str]:
    errs = [f"missing top-level key {k!r}" for k in ("name", "on", "jobs") if k not in doc]
    jobs = doc.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        return errs + ["jobs must be a non-empty mapping"]
    for jid, job in jobs.items():
        if not isinstance(job, dict) or not isinstance(job.get("runs-on"), str):
            errs.append(f"jobs.{jid}: runs-on (string) is required")
            continue
        steps = job.get("steps")
        if not isinstance(steps, list) or not steps:
            errs.append(f"jobs.{jid}: steps must be a non-empty list")
            continue
        for i, step in enumerate(steps):
            if not isinstance(step, dict) or ("uses" in step) == ("run" in step):
                errs.append(f"jobs.{jid}.steps[{i}]: needs exactly one of 'uses' or 'run'")
            elif "with" in step and not isinstance(step["with"], dict):
                errs.append(f"jobs.{jid}.steps[{i}]: 'with' must be a mapping")
    return errs


def _gitlab_problems(doc: dict[str, Any]) -> list[str]:
    stages = doc.get("stages")
    if not isinstance(stages, list) or not all(isinstance(s, str) for s in stages):
        return ["stages must be a list of strings"]
    errs = []
    jobs = {k: v for k, v in doc.items() if k not in _GITLAB_RESERVED and not k.startswith(".")}
    if not jobs:
        errs.append("no jobs defined")
    for name, job in jobs.items():
        if not isinstance(job, dict):
            errs.append(f"{name}: a job must be a mapping")
            continue
        if job.get("stage") not in stages:
            errs.append(f"{name}: stage {job.get('stage')!r} is not in stages")
        script = job.get("script")
        if not isinstance(script, list) or not script or not all(isinstance(x, str) for x in script):
            errs.append(f"{name}: script must be a non-empty list of strings")
        for need in job.get("needs") or []:
            if need not in jobs:
                errs.append(f"{name}: needs unknown job {need!r}")
    return errs


def known_commands() -> set[str]:
    """Every subcommand name of this Ariadne CLI (core and features)."""
    from ariadne.cli import build_parser

    parser = build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices)
    return set()


def validate(text: str, provider: str, expected: Any = None) -> list[str]:
    """Problems with generated ``text``: unparsable, round-trip mismatch, structure, unknown commands."""
    from ariadne.features._ci_init_yaml import YamlError, load

    try:
        doc = load(text)
    except YamlError as e:
        return [f"YAML: {e}"]
    if not isinstance(doc, dict):
        return ["YAML: the document must be a mapping"]
    errs = []
    if expected is not None and doc != expected:
        errs.append("YAML: parsing the output does not give back the generated structure")
    errs += _github_problems(doc) if provider == "github" else _gitlab_problems(doc)
    missing = sorted(set(_ARIADNE_CMD.findall(text)) - known_commands())
    errs += [f"command 'ariadne {c}' does not exist in this Ariadne" for c in missing]
    return errs


def render(provider: str, spec: str, *, python: str, install: str, branch: str, run_dir: str,
           residue_gate: bool) -> tuple[str, dict[str, Any]]:
    """(YAML text, the structure it encodes) for ``provider``."""
    from ariadne.features._ci_init_yaml import dump

    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {PROVIDERS}")
    build = github_workflow if provider == "github" else gitlab_pipeline
    doc = build(_relative_path(spec, "--spec"), python=_check_python(python), install=install,
                branch=_check_branch(branch),
                run_dir=_relative_path(run_dir, "features.ci-init.run_dir"), residue_gate=residue_gate)
    header = [f"Generated by `ariadne ci-init --provider {provider}`: Ariadne migration checks (offline).",
              "ARIADNE_INSTALL is a pip requirement for Ariadne (package name, git URL or wheel path)."]
    return dump(doc, header), doc


def write(repo: Path, provider: str, text: str, *, force: bool) -> Path:
    """Write ``text`` to the provider's file in ``repo``; refuses to overwrite unless ``force``."""
    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise ValueError(f"--repo is not a directory: {repo}")
    from ariadne.guard.policy import repo_path_problems

    problems = repo_path_problems(repo, TARGETS[provider])
    if problems:
        raise ValueError(f"refusing to write {TARGETS[provider]}: {problems[0]}")
    target = repo / TARGETS[provider]
    if target.exists() and not force:
        raise ValueError(f"{target} already exists; pass --force to overwrite it")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def cmd_ci_init(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config
    from ariadne.guard.policy import redact

    opts = feature_config(_config(args), FEATURE["name"], DEFAULTS)
    text, doc = render(args.provider, args.spec, python=args.python or str(opts["python"]),
                       install=args.install or str(opts["install"]), branch=args.branch or str(opts["branch"]),
                       run_dir=str(opts["run_dir"]), residue_gate=args.residue_gate)
    clean = redact(text)
    problems = validate(clean, args.provider, doc if clean == text else None)
    if problems:
        raise RuntimeError(f"generated {args.provider} YAML is invalid: {problems[:5]}")
    text = clean
    if not args.write:
        if args.repo is not None:
            raise ValueError("--repo is only used with --write (without it the YAML is printed)")
        print(text, end="")
        return 0
    if args.repo is None:
        raise ValueError("--write needs --repo DIR")
    target = write(args.repo, args.provider, text, force=args.force)
    spec_found = (args.repo.expanduser().resolve() / args.spec).is_file()
    _emit({"written": str(target), "provider": args.provider, "spec": args.spec, "spec_found_in_repo": spec_found,
           "bytes": len(text.encode()), "commands": sorted(set(_ARIADNE_CMD.findall(text)))})
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("ci-init", help="generate a CI workflow (GitHub Actions or GitLab) running Ariadne's checks; "
                                       "prints it unless --write --repo DIR")
    p.add_argument("--provider", choices=PROVIDERS, default="github", help="CI system (default github)")
    p.add_argument("--spec", required=True, help="MigrationSpec path relative to the target repo root")
    p.add_argument("--python", default=None, help="Python version for the CI job (default 3.12)")
    p.add_argument("--install", default=None, help="pip requirement that installs Ariadne (default: ariadne)")
    p.add_argument("--branch", default=None, help="default branch that triggers the pipeline (default main)")
    p.add_argument("--residue-gate", action="store_true", help="fail the pipeline on unexpected residue "
                                                               "(default: report only)")
    p.add_argument("--write", action="store_true", help="write the file into --repo instead of printing it")
    p.add_argument("--repo", type=Path, default=None, help="target repo to write into (with --write)")
    p.add_argument("--force", action="store_true", help="overwrite an existing workflow file")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.set_defaults(func=cmd_ci_init)
