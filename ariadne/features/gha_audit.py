"""GitHub Actions workflow security audit (``ariadne gha-audit``).

Usage::

    python -m ariadne gha-audit --repo path/to/repo                       # JSON report on stdout
    python -m ariadne gha-audit --repo R --format text --fail-on high
    python -m ariadne gha-audit --repo R --trusted-owner my-org --format md
    python -m ariadne gha-audit --repo R .github/workflows/release.yml --format sarif --out gha.sarif

Workflows are ``.github/workflows/*.yml|yaml`` (or files named as paths), loaded with a PyYAML
``SafeLoader`` subclass that only records line numbers (``on:`` parsed as YAML 1.1 ``True`` is
handled). Nothing is executed or fetched. Rules (default severity):

* ``unpinned-action``     ``uses: owner/repo@ref`` not pinned to a full 40-hex commit SHA: a branch
                          or missing ref is high, a tag medium, a tag of a trusted owner
                          (``actions``, ``github`` + ``--trusted-owner``) low; ``docker://`` without
                          ``@sha256:`` low                                                   medium
* ``untrusted-checkout``  ``pull_request_target`` / ``workflow_run`` workflow that checks out the
                          PR head (``ref: ${{ github.event.pull_request.head.sha }}``, ``head_ref``,
                          ``refs/pull/...``): attacker code runs with secrets and a write token  high
* ``script-injection``    ``${{ github.event.issue.title }}``-style attacker-controlled values
                          expanded inside ``run:`` (or ``actions/github-script`` ``script:``); other
                          ``github.event.*`` values medium, ``inputs.*`` low                  high
* ``missing-permissions`` no top-level ``permissions:`` and a job without its own: the token gets
                          the repository default (often read/write)                         medium
* ``write-all``           ``permissions: write-all``                                          high
* ``secrets-echo``        a secret (``${{ secrets.X }}``, an env var set from one, or
                          ``toJSON(secrets)``) echoed/printed in a step                      high
* ``self-hosted-public``  ``self-hosted`` runner on a workflow triggered by pull requests, issues
                          or comments: outsiders get code execution on your machine          high

``# gha-audit: ignore`` (optionally ``[rule,...]``) on the reported line silences it. Exit 1
when a finding at or above ``--fail-on`` (default medium) remains, 0 otherwise, 2 on bad input.
Config (``features.gha-audit``): trusted_owners, min_severity, fail_on, disabled_rules, include,
exclude, exclude_dirs, max_findings.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from ariadne.features._hash_audit_common import Finding, make

FEATURE = {
    "name": "gha-audit",
    "summary": "audit GitHub Actions workflows: actions not pinned to a SHA, pull_request_target checkout of PR "
               "head, ${{ github.event.* }} script injection, missing/write-all permissions, secret echo, "
               "self-hosted runners on public triggers",
    "commands": ["gha-audit"],
}

DEFAULTS: dict[str, Any] = {"trusted_owners": ["actions", "github"]}

RULES: dict[str, tuple[str, str, str]] = {
    "unpinned-action": ("medium", "CWE-829", "action not pinned to a full commit SHA"),
    "untrusted-checkout": ("high", "CWE-829", "privileged workflow checks out untrusted PR code"),
    "script-injection": ("high", "CWE-78", "untrusted expression expanded in a script"),
    "missing-permissions": ("medium", "CWE-250", "GITHUB_TOKEN permissions not restricted"),
    "write-all": ("high", "CWE-250", "permissions: write-all"),
    "secrets-echo": ("high", "CWE-532", "secret printed to the log"),
    "self-hosted-public": ("high", "CWE-284", "self-hosted runner on a public trigger"),
}

PUBLIC_TRIGGERS = frozenset({"pull_request", "pull_request_target", "issue_comment", "issues", "discussion",
                             "discussion_comment", "pull_request_review", "pull_request_review_comment", "fork",
                             "watch"})
PRIVILEGED_TRIGGERS = frozenset({"pull_request_target", "workflow_run"})
_UNTRUSTED = re.compile(
    r"github\.event\.(?:issue|pull_request|discussion)\.(?:title|body)\b"
    r"|github\.event\.(?:comment|review|review_comment)\.body\b"
    r"|github\.event\.pages\[[^\]]*\]\.page_name|github\.event\.pages\.\*\.page_name"
    r"|github\.event\.commits(?:\[[^\]]*\]|\.\*)\.(?:message|author\.(?:email|name))"
    r"|github\.event\.head_commit\.(?:message|author\.(?:email|name))"
    r"|github\.event\.pull_request\.head\.(?:ref|label|repo\.default_branch)"
    r"|github\.event\.workflow_run\.(?:head_branch|display_title|head_commit\.(?:message|author\.(?:email|name)))"
    r"|github\.head_ref\b")
_EXPR = re.compile(r"\$\{\{(.*?)\}\}", re.S)
_HEAD_REF = re.compile(r"github\.event\.pull_request\.head\.|github\.head_ref|refs/pull/|"
                       r"github\.event\.workflow_run\.head_|pull_request\.merge|github\.event\.number")
_PRINT = re.compile(r"\b(echo|printf|print|cat|tee|write-host|write-output|console\.log)\b", re.I)
_SHA = re.compile(r"^[0-9a-f]{40}$")
_VERSION = re.compile(r"^v?\d+(\.\d+)*([.-][A-Za-z0-9.]+)?$")


class LineDict(dict):
    """A mapping that remembers its own line, each key's line and each value's start line/style."""
    line: int = 0
    key_lines: dict[Any, int]
    value_lines: dict[Any, tuple[int, str | None]]


def load_yaml(text: str) -> Any:
    import yaml

    class _Loader(yaml.SafeLoader):
        pass

    def construct_mapping(loader: Any, node: Any) -> LineDict:
        loader.flatten_mapping(node)
        d = LineDict()
        d.line, d.key_lines, d.value_lines = node.start_mark.line + 1, {}, {}
        for k_node, v_node in node.value:
            key = loader.construct_object(k_node, deep=True)
            try:
                hash(key)
            except TypeError:
                key = str(key)
            d[key] = loader.construct_object(v_node, deep=True)
            d.key_lines[key] = k_node.start_mark.line + 1
            d.value_lines[key] = (v_node.start_mark.line + 1, getattr(v_node, "style", None))
        return d

    _Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
    return yaml.load(text, Loader=_Loader)  # noqa: S506 - a SafeLoader subclass (line numbers only)


def _key_line(d: Any, key: Any, default: int = 1) -> int:
    return getattr(d, "key_lines", {}).get(key, getattr(d, "line", default) or default)


def _text_line(d: Any, key: Any, text: str, needle: str) -> int:
    """Line of the first text line containing ``needle`` inside the string value ``d[key]``."""
    start, style = getattr(d, "value_lines", {}).get(key, (_key_line(d, key), None))
    offset = 1 if style in ("|", ">") else 0
    for i, line in enumerate(text.splitlines()):
        if needle in line:
            return start + offset + i
    return start


def triggers(wf: dict[Any, Any]) -> list[str]:
    on = wf.get("on", wf.get(True))
    if isinstance(on, str):
        return [on]
    if isinstance(on, (list, dict)):
        return [str(t) for t in on]
    return []


def _check_uses(uses: str, owners: set[str]) -> tuple[str, str] | None:
    """(severity, message) when ``uses`` is not pinned, else None."""
    uses = uses.strip()
    if uses.startswith("./") or not uses:
        return None
    if uses.startswith("docker://"):
        if "@sha256:" in uses:
            return None
        return "low", f"{uses} is a container action not pinned by @sha256 digest"
    if "@" not in uses:
        return "high", f"{uses} has no ref at all; pin it to a full commit SHA"
    target, ref = uses.rsplit("@", 1)
    if _SHA.match(ref):
        return None
    owner = target.split("/")[0].lower()
    if _VERSION.match(ref):
        if owner in owners:
            return "low", f"{uses} follows a tag of a trusted owner; tags can be moved, pin the commit SHA"
        return "medium", f"{uses} follows tag {ref!r}, which its owner (or an attacker) can move; pin the full SHA"
    return "high", f"{uses} follows branch {ref!r}; every push to it runs in your workflow - pin the full SHA"


def _env_secrets(*envs: Any) -> set[str]:
    names: set[str] = set()
    for env in envs:
        if isinstance(env, dict):
            for k, v in env.items():
                if isinstance(v, str) and re.search(r"\bsecrets\.", v):
                    names.add(str(k))
    return names


def audit_workflow(rel: str, text: str, owners: set[str]) -> tuple[list[Finding], dict[str, Any]]:
    from ariadne.features._hash_audit_common import ignored

    wf = load_yaml(text)
    if not isinstance(wf, dict):
        raise ValueError("workflow is not a mapping")
    found: list[Finding] = []
    on = triggers(wf)
    privileged = sorted(set(on) & PRIVILEGED_TRIGGERS)
    public = sorted(set(on) & PUBLIC_TRIGGERS)
    jobs = wf.get("jobs") if isinstance(wf.get("jobs"), dict) else {}

    def add(line: int, rule: str, msg: str, code: str, sev: str | None = None, **extra: Any) -> None:
        found.append(make(RULES, rel, line, rule, msg, code, severity=sev, **extra))

    top_perm = wf.get("permissions")
    if top_perm == "write-all":
        add(_key_line(wf, "permissions"), "write-all", "workflow token gets write access to everything; grant "
            "only the scopes each job needs", "permissions: write-all")
    if "permissions" not in wf:
        bare = [str(j) for j, spec in jobs.items() if not (isinstance(spec, dict) and "permissions" in spec)]
        if bare:
            add(_key_line(wf, "jobs"), "missing-permissions", "no top-level permissions and job(s) "
                f"{', '.join(bare[:5])}{' ...' if len(bare) > 5 else ''} set none: the GITHUB_TOKEN gets the "
                "repository default; add `permissions: contents: read` and widen per job", "jobs:", jobs=bare)
    if re.search(r"toJSON\(\s*secrets\s*\)", text, re.I):
        line = next((i for i, ln in enumerate(text.splitlines(), 1) if re.search(r"toJSON\(\s*secrets", ln, re.I)), 1)
        add(line, "secrets-echo", "toJSON(secrets) exposes every repository secret to the step",
            text.splitlines()[line - 1].strip())

    for job_id, job in jobs.items():
        if not isinstance(job, dict):
            continue
        if job.get("permissions") == "write-all":
            add(_key_line(job, "permissions"), "write-all", f"job {job_id} token gets write access to everything",
                "permissions: write-all", job=str(job_id))
        runs_on = job.get("runs-on")
        labels: list[str] = []
        if isinstance(runs_on, str):
            labels = [runs_on]
        elif isinstance(runs_on, list):
            labels = [str(x) for x in runs_on]
        elif isinstance(runs_on, dict):
            lab = runs_on.get("labels")
            labels = [lab] if isinstance(lab, str) else [str(x) for x in lab] if isinstance(lab, list) else []
            if runs_on.get("group"):
                labels.append("self-hosted")
        if any("self-hosted" in lab for lab in labels) and public:
            add(_key_line(job, "runs-on"), "self-hosted-public", f"job {job_id} runs on a self-hosted runner and "
                f"the workflow is triggered by {', '.join(public)}: anyone who can open a PR/issue can run code "
                "on it", f"runs-on: {runs_on}", job=str(job_id))
        if isinstance(job.get("uses"), str):
            hit = _check_uses(job["uses"], owners)
            if hit:
                add(_key_line(job, "uses"), "unpinned-action", hit[1], f"uses: {job['uses']}", sev=hit[0],
                    job=str(job_id))
        job_secret_env = _env_secrets(wf.get("env"), job.get("env"))
        steps = job.get("steps") if isinstance(job.get("steps"), list) else []
        for step in steps:
            if not isinstance(step, dict):
                continue
            _audit_step(step, str(job_id), add, owners, privileged, job_secret_env | _env_secrets(step.get("env")))

    kept: list[Finding] = []
    lines = text.splitlines()
    hidden = 0
    for f in found:
        line_text = lines[f.line - 1] if 0 < f.line <= len(lines) else ""
        if ignored(line_text, "gha-audit", f.rule):
            hidden += 1
        else:
            kept.append(f)
    info = {"path": rel, "name": wf.get("name"), "triggers": on, "jobs": len(jobs),
            "top_level_permissions": dict(top_perm) if isinstance(top_perm, dict) else
            top_perm if isinstance(top_perm, (str, type(None))) else str(top_perm),
            "suppressed": hidden}
    return kept, info


def _audit_step(step: dict[Any, Any], job_id: str, add: Any, owners: set[str], privileged: list[str],
                secret_env: set[str]) -> None:
    uses = step.get("uses")
    with_ = step.get("with") if isinstance(step.get("with"), dict) else {}
    if isinstance(uses, str):
        hit = _check_uses(uses, owners)
        if hit:
            add(_key_line(step, "uses"), "unpinned-action", hit[1], f"uses: {uses}", sev=hit[0], job=job_id)
        if privileged and uses.split("@")[0].lower() == "actions/checkout":
            ref = str(with_.get("ref", ""))
            repo = str(with_.get("repository", ""))
            if _HEAD_REF.search(ref) or "pull_request.head.repo" in repo:
                add(_key_line(with_, "ref") if "ref" in with_ else _key_line(step, "uses"), "untrusted-checkout",
                    f"{'/'.join(privileged)} runs with secrets and a write token, and this step checks out the "
                    "untrusted PR head; build untrusted code in a separate `pull_request` workflow",
                    f"ref: {ref}" if ref else f"repository: {repo}", job=job_id)
        if uses.split("@")[0].lower() == "actions/github-script" and isinstance(with_.get("script"), str):
            _check_script(with_, "script", with_["script"], job_id, add, secret_env, is_js=True)
    run = step.get("run")
    if isinstance(run, str):
        _check_script(step, "run", run, job_id, add, secret_env)


def _check_script(holder: Any, key: str, script: str, job_id: str, add: Any, secret_env: set[str],
                  is_js: bool = False) -> None:
    for m in _EXPR.finditer(script):
        expr = " ".join(m.group(1).split())
        line = _text_line(holder, key, script, m.group(0).split("\n")[0])
        code = next((ln.strip() for ln in script.splitlines() if m.group(0).split("\n")[0] in ln), m.group(0))
        if _UNTRUSTED.search(expr):
            add(line, "script-injection", f"`${{{{ {expr} }}}}` is attacker-controlled and is pasted into the "
                f"{'script' if is_js else 'shell script'} before it runs; pass it through `env:` and use the "
                "variable (quoted)", code, job=job_id, expression=expr)
        elif re.search(r"github\.event\.", expr) and not re.search(r"\.(?:number|id|sha|created_at)\b|"
                                                                    r"repository\.|\.action\b", expr):
            add(line, "script-injection", f"`${{{{ {expr} }}}}` comes from the event payload and may be "
                "user-controlled; pass it through `env:` instead of inlining it", code, sev="medium", job=job_id,
                expression=expr)
        elif re.search(r"^(?:github\.event\.)?inputs\.", expr):
            add(line, "script-injection", f"`${{{{ {expr} }}}}` is a workflow input inlined into the script; "
                "pass it through `env:`", code, sev="low", job=job_id, expression=expr)
    for raw in script.splitlines():
        if "::add-mask::" in raw or not _PRINT.search(raw):
            continue
        hit = re.search(r"\$\{\{\s*secrets\.([A-Za-z0-9_]+)", raw)
        var = next((v for v in sorted(secret_env) if re.search(rf"\$\{{?{re.escape(v)}\b|env\.{re.escape(v)}\b",
                                                                raw)), None)
        if hit or var:
            name = hit.group(1) if hit else var
            add(_text_line(holder, key, script, raw), "secrets-echo", f"secret {name} is printed by this step; "
                "GitHub masks exact matches only (encoded or partial values leak)", raw.strip(), job=job_id)


def is_workflow(rel: str) -> bool:
    return bool(re.search(r"(^|/)\.github/workflows/[^/]+\.ya?ml$", rel))


def scan(base: Path, roots: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    import yaml

    from ariadne.features._hash_audit_common import build_report, read_text
    from ariadne.features._unsafe_calls_common import iter_files, skip_dirs

    owners = {str(o).lower() for o in opts.get("trusted_owners") or []}
    explicit = {r for r in roots if r.is_file()}
    findings: list[Finding] = []
    errors: list[dict[str, str]] = []
    workflows: list[dict[str, Any]] = []
    n = suppressed = 0
    for path, rel in iter_files(base, roots, suffixes=(".yml", ".yaml"), include=opts["include"],
                                exclude=opts["exclude"], skip_dirs=skip_dirs(opts)):
        if not (is_workflow(rel) or path in explicit):
            continue
        n += 1
        try:
            found, info = audit_workflow(rel, read_text(path), owners)
        except (OSError, ValueError, yaml.YAMLError) as e:
            errors.append({"path": rel, "error": f"{type(e).__name__}: {(str(e).splitlines() or [''])[0]}"})
            continue
        suppressed += info.pop("suppressed")
        workflows.append(info)
        findings += found
    return build_report("gha-audit", base, findings, opts, files_scanned=n, errors=errors, suppressed=suppressed,
                        workflows=workflows)


def cmd_gha_audit(args: argparse.Namespace) -> int:
    from ariadne.features._hash_audit_common import emit, resolve_options, resolve_roots

    opts = resolve_options(args, "gha-audit", DEFAULTS, RULES)
    opts["trusted_owners"] = list(opts.get("trusted_owners") or []) + list(args.trusted_owner or [])
    base, roots = resolve_roots(args)
    report = scan(base, roots, opts)
    return emit(args, report, title="GitHub Actions audit", tool="gha-audit", rules=RULES)


def register(sub: Any) -> None:
    from ariadne.features._hash_audit_common import add_args

    p = sub.add_parser("gha-audit", help="audit GitHub Actions workflows: unpinned actions, pull_request_target "
                                         "checkout, script injection, permissions, secret echo, self-hosted runners",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p, RULES)
    p.add_argument("--trusted-owner", action="append", metavar="OWNER",
                   help="action owner whose tag pins are only low severity (repeatable; default actions, github)")
    p.set_defaults(func=cmd_gha_audit)
