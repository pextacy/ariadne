"""Make a share-safe copy of a run directory: secrets redacted, paths optionally anonymized.

``ariadne redact`` copies ``--run-dir`` to ``--out`` and scrubs every artifact on the way:

* **Text** (``report.md``, ``diff.patch``, snapshot files, ...): every span found by
  ``ariadne.guard.policy.find_secrets`` (API keys, tokens, high-entropy assignments,
  bearer tokens, values of secret environment variables) becomes ``[REDACTED]``.
* **JSON / JSONL** (``summary.json``, ``events.jsonl``, ...): parsed and walked. String
  values under secret-named fields (``api_key``, ``token``, ``password``,
  ``authorization``, ``cookie``, ...) are replaced whole, then every remaining string
  (keys included) gets the text redaction. Files that need no change are copied byte for
  byte; changed files keep their layout (indented or compact). A line or file that is
  not valid JSON falls back to text redaction.
* ``--anonymize-paths`` replaces the target repo root (read from ``summary.json`` /
  ``report.json`` / ``events.jsonl`` or given with ``--repo-root``), the run directory,
  the Ariadne install root and the home directory with ``<REPO>``, ``<RUN>``,
  ``<ARIADNE>`` and ``<HOME>``; any other ``/Users/<name>`` or ``/home/<name>`` path
  becomes ``/Users/<USER>``.
* ``--drop snapshots|events|patch|candidates`` (repeatable) and ``--exclude GLOB`` leave
  artifacts out. Binary files are dropped unless ``--keep-binary`` (they cannot be
  scanned); symlinks are never followed or copied.

The copy is built in a temporary sibling directory and renamed into place, then
re-scanned; ``<out>/manifest.json`` lists every file with what was done to it and the
counts (secret kinds, fields, paths) - never the secret values or original paths. The
source run is only read. ``--out`` must not exist, unless ``--force`` and it holds an
earlier ``ariadne redact`` copy.

Usage::

    ariadne redact --run-dir runs/<run> --out share/<run>
    ariadne redact --run-dir runs/<run> --out share/<run> --anonymize-paths --drop snapshots
    ariadne redact --run-dir runs/<run> --out share/<run> --force --exclude 'candidates.json'

Exit codes: 0 copy written and clean, 1 the re-scan still found secrets (or home paths
with ``--anonymize-paths``) in the copy, 2 bad input.

Config (``features.redact``, optional): ``extra_keys`` (more secret field names, regexes
matched against the whole lower-cased key), ``max_text_bytes`` (larger files are treated
as binary), ``keep_binary`` (default for ``--keep-binary``).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FEATURE = {
    "name": "redact",
    "summary": "make a share-safe copy of a run dir: secrets redacted, paths anonymized, manifest of changes",
    "commands": ["redact"],
}

DEFAULTS: dict[str, Any] = {"extra_keys": [], "max_text_bytes": 50_000_000, "keep_binary": False}
DROP_GROUPS: dict[str, tuple[str, ...]] = {
    "snapshots": ("snapshots/*", "baseline/*"),
    "events": ("events.jsonl",),
    "patch": ("diff.patch", "*.patch"),
    "candidates": ("candidates.json",),
}
MANIFEST = "manifest.json"
TOOL = "ariadne redact"
REDACTED = "[REDACTED]"
_RUN_MARKERS = ("events.jsonl", "summary.json", "report.json", "plan.json", "sites.json")
_SECRET_KEY_RE = re.compile(
    r"^(?:.*[_.])?(?:api_?key|apikey|secret|secret_key|client_secret|token|access_token|refresh_token|id_token|"
    r"auth_token|bearer|password|passwd|pwd|passphrase|credentials?|authorization|proxy_authorization|cookie|"
    r"set_cookie|session_?id|private_key|access_key|access_key_id|secret_access_key|signature|dsn)$"
)
_ALREADY_REDACTED = {"", REDACTED.lower(), "***", "<redacted>"}
_USER_PATH_RE = re.compile(r"(?<![\w.-])(/Users|/home)/(?!<USER>)[A-Za-z0-9._-]+")
_WIN_USER_PATH_RE = re.compile(r"(?i)\b([A-Z]:\\{1,2}Users\\{1,2})(?!<USER>)[^\\\s\"'<>|]+")


# Per-file accounting

@dataclass
class FileReport:
    """What happened to one artifact (counts only, never values)."""
    path: str
    action: str  # copied | redacted | dropped | skipped
    kind: str = "text"  # text | json | jsonl | binary | symlink | special
    reason: str = ""
    secrets: Counter = field(default_factory=Counter)
    fields: int = 0
    paths: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.path, "action": self.action, "kind": self.kind}
        if self.reason:
            out["reason"] = self.reason
        if self.secrets:
            out["secrets"] = dict(sorted(self.secrets.items()))
        if self.fields:
            out["fields"] = self.fields
        if self.paths:
            out["paths"] = self.paths
        return out


# Redaction engine

class Redactor:
    """Secret and path scrubbing for strings and decoded JSON, counting into a FileReport."""

    def __init__(self, path_rules: list[tuple[re.Pattern[str], str]], extra_keys: list[str]):
        self.path_rules = path_rules
        self.key_res = [_SECRET_KEY_RE, *(re.compile(k) for k in extra_keys)]

    def is_secret_key(self, key: str) -> bool:
        norm = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).lower().replace("-", "_").strip()
        return len(norm) <= 64 and any(r.fullmatch(norm) for r in self.key_res)

    def text(self, s: str, rep: FileReport) -> str:
        from ariadne.guard.policy import find_secrets, redact

        spans = sorted(find_secrets(s), key=lambda t: t[1])
        if spans:
            pos = 0
            for kind, _start, end in spans:  # same overlap rule as guard.redact
                if end <= pos:
                    continue
                rep.secrets[kind] += 1
                pos = end
            s = redact(s)
        for pat, repl in self.path_rules:
            s, n = pat.subn(repl, s)
            rep.paths += n
        return s

    def json(self, obj: Any, rep: FileReport) -> Any:
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                key = self.text(k, rep) if isinstance(k, str) else k
                if isinstance(k, str) and isinstance(v, str) and self.is_secret_key(k) \
                        and v.strip().lower() not in _ALREADY_REDACTED:
                    rep.fields += 1
                    out[key] = REDACTED
                else:
                    out[key] = self.json(v, rep)
            return out
        if isinstance(obj, list):
            return [self.json(v, rep) for v in obj]
        if isinstance(obj, str):
            return self.text(obj, rep)
        return obj


def _literal_rule(path: str, placeholder: str) -> tuple[re.Pattern[str], str]:
    return re.compile(re.escape(path.rstrip("/")) + r"(?![\w.-])"), placeholder


def path_rules(literals: dict[str, str]) -> list[tuple[re.Pattern[str], str]]:
    """Rules for ``--anonymize-paths``: literal paths (longest first), then generic user dirs."""
    seen: dict[str, str] = {}
    for path, placeholder in literals.items():
        for variant in {path, os.path.realpath(path)}:
            variant = variant.rstrip("/")
            if variant.count("/") >= 2 and variant not in seen:  # never anonymize "/" or "/Users"
                seen[variant] = placeholder
    rules = [_literal_rule(p, seen[p]) for p in sorted(seen, key=len, reverse=True)]
    rules.append((_USER_PATH_RE, r"\1/<USER>"))
    rules.append((_WIN_USER_PATH_RE, r"\1<USER>"))
    return rules


def _recorded_paths(run: Path) -> tuple[set[str], set[str]]:
    """(repo roots, run dirs) recorded in the run's own artifacts."""
    repos: set[str] = set()
    runs: set[str] = set()
    for name in ("summary.json", "report.json"):
        try:
            data = json.loads((run / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            repos.update(v for v in [data.get("repo")] if isinstance(v, str))
            runs.update(v for v in [data.get("run_dir")] if isinstance(v, str))
    try:
        with (run / "events.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if '"pipeline.start"' not in line:
                    continue
                ev = json.loads(line)
                repos.update(v for v in [ev.get("repo")] if isinstance(v, str))
                runs.update(v for v in [ev.get("run_dir")] if isinstance(v, str))
    except (OSError, ValueError):
        pass
    return {p for p in repos if p.startswith("/")}, {p for p in runs if p.startswith("/")}


def anonymize_literals(run: Path, extra_repos: list[Path]) -> dict[str, str]:
    """Absolute path -> placeholder for the run, its repo, the Ariadne root and home."""
    repos, runs = _recorded_paths(run)
    out: dict[str, str] = {str(Path.home()): "<HOME>", str(Path(__file__).resolve().parents[2]): "<ARIADNE>"}
    out.update({p: "<RUN>" for p in runs | {str(run.resolve())}})
    out.update({p: "<REPO>" for p in repos | {str(r.expanduser().resolve()) for r in extra_repos}})
    return out


# File handling

def _decode(data: bytes, max_bytes: int) -> str | None:
    if len(data) > max_bytes or b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _dump_like(obj: Any, original: str) -> str:
    """Serialize ``obj`` with the original file's layout (indented or compact)."""
    stripped = original.lstrip()
    indented = "\n" in stripped.rstrip()
    text = json.dumps(obj, indent=2 if indented else None, ensure_ascii=False)
    return text + ("\n" if original.endswith("\n") else "")


def scrub(rel: str, text: str, red: Redactor, rep: FileReport) -> str:
    """Redact one decoded artifact; JSON-aware for ``.json`` / ``.jsonl``."""
    if rel.endswith(".jsonl"):
        rep.kind = "jsonl"
        lines = []
        for line in text.splitlines(keepends=True):
            body = line.rstrip("\r\n")
            try:
                obj = json.loads(body) if body.strip() else None
            except ValueError:
                obj = None
            if obj is None or not body.strip():
                lines.append(red.text(line, rep))
                continue
            before = (sum(rep.secrets.values()), rep.fields, rep.paths)
            new = red.json(obj, rep)
            changed = before != (sum(rep.secrets.values()), rep.fields, rep.paths)
            lines.append(json.dumps(new, ensure_ascii=False) + line[len(body):] if changed else line)
        return "".join(lines)
    if rel.endswith(".json"):
        try:
            obj = json.loads(text)
        except ValueError:
            return red.text(text, rep)
        rep.kind = "json"
        before = (sum(rep.secrets.values()), rep.fields, rep.paths)
        new = red.json(obj, rep)
        return _dump_like(new, text) if before != (sum(rep.secrets.values()), rep.fields, rep.paths) else text
    return red.text(text, rep)


def _drop_reason(rel: str, drops: list[str], excludes: list[str]) -> str:
    for group in drops:
        if any(fnmatch.fnmatch(rel, pat) for pat in DROP_GROUPS[group]):
            return f"--drop {group}"
    for pat in excludes:
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(Path(rel).name, pat):
            return f"--exclude {pat}"
    return ""


def _walk(run: Path) -> list[Path]:
    out: list[Path] = []
    for root, dirs, files in os.walk(run, followlinks=False):
        dirs.sort()
        out.extend(Path(root) / name for name in sorted(files))
        out.extend(Path(root) / d for d in dirs if (Path(root) / d).is_symlink())
    return out


@dataclass
class Options:
    run: Path
    out: Path
    anonymize: bool
    drops: list[str]
    excludes: list[str]
    keep_binary: bool
    max_text_bytes: int


def copy_redacted(opts: Options, red: Redactor, dest: Path) -> list[FileReport]:
    """Write the scrubbed copy of ``opts.run`` into ``dest``; returns one report per entry."""
    reports: list[FileReport] = []
    for src in _walk(opts.run):
        rel = src.relative_to(opts.run).as_posix()
        rel_out = red.text(rel, FileReport(rel, "")) if opts.anonymize else rel
        rep = FileReport(rel_out, "copied")
        reports.append(rep)
        if src.is_symlink():
            rep.action, rep.kind, rep.reason = "skipped", "symlink", "symlinks are not copied"
            continue
        reason = _drop_reason(rel, opts.drops, opts.excludes)
        if reason:
            rep.action, rep.reason = "dropped", reason
            continue
        if not src.is_file():  # FIFO, socket, device: reading could block or leak
            rep.action, rep.kind, rep.reason = "skipped", "special", "not a regular file"
            continue
        data = src.read_bytes()
        text = _decode(data, opts.max_text_bytes)
        target = dest / rel_out
        target.parent.mkdir(parents=True, exist_ok=True)
        if text is None:
            rep.kind = "binary"
            if not opts.keep_binary:
                rep.action, rep.reason = "dropped", "binary or oversized file cannot be scanned"
                continue
            target.write_bytes(data)
            continue
        new = scrub(rel, text, red, rep)
        if new != text:
            rep.action = "redacted"
            target.write_text(new, encoding="utf-8")
        else:
            target.write_bytes(data)
    return reports


def rescan(out: Path, anonymize: bool) -> dict[str, Any]:
    """Count secrets (and, when anonymizing, user-home paths) still present in the copy."""
    from ariadne.guard.policy import find_secrets

    secrets: Counter = Counter()
    files: list[str] = []
    home = str(Path.home())
    for path in sorted(p for p in out.rglob("*") if p.is_file() and not p.is_symlink()):
        rel = path.relative_to(out).as_posix()
        if rel == MANIFEST:
            continue
        text = _decode(path.read_bytes(), 1 << 62)
        if text is None:
            continue
        found = Counter(kind for kind, _, _ in find_secrets(text))
        if anonymize and (home in text or _USER_PATH_RE.search(text)):
            found["user-path"] += 1
        if found:
            secrets.update(found)
            files.append(rel)
    return {"clean": not secrets, "findings": dict(sorted(secrets.items())), "files": files}


# Orchestration

def _validate(run: Path, out: Path, force: bool) -> tuple[Path, Path]:
    run, out = run.expanduser().resolve(), out.expanduser().resolve()
    if not run.is_dir():
        raise ValueError(f"run dir not found: {run}")
    if not any((run / m).exists() for m in _RUN_MARKERS):
        raise ValueError(f"{run} does not look like an Ariadne run (none of {', '.join(_RUN_MARKERS)})")
    if out == run or out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError("--out must be outside the run dir (and must not contain it)")
    if out.exists() or out.is_symlink():
        if not force:
            raise ValueError(f"--out already exists: {out} (use --force to replace an earlier redact copy)")
        if not _is_redact_copy(out):
            raise ValueError(f"refusing to replace {out}: it is not an earlier `ariadne redact` copy")
    return run, out


def _is_redact_copy(path: Path) -> bool:
    if path.is_symlink() or not path.is_dir():
        return False
    try:
        return json.loads((path / MANIFEST).read_text(encoding="utf-8")).get("tool") == TOOL
    except (OSError, ValueError, AttributeError):
        return False


def _totals(reports: list[FileReport]) -> dict[str, Any]:
    secrets: Counter = Counter()
    for r in reports:
        secrets.update(r.secrets)
    actions = Counter(r.action for r in reports)
    return {
        "files": len(reports),
        **{a: actions.get(a, 0) for a in ("copied", "redacted", "dropped", "skipped")},
        "secrets": sum(secrets.values()),
        "secrets_by_kind": dict(sorted(secrets.items())),
        "fields": sum(r.fields for r in reports),
        "paths": sum(r.paths for r in reports),
    }


def build_manifest(opts: Options, reports: list[FileReport], placeholders: list[str]) -> dict[str, Any]:
    return {
        "tool": TOOL,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_run": opts.run.name,
        "options": {"anonymize_paths": opts.anonymize, "drop": opts.drops, "exclude": opts.excludes,
                    "keep_binary": opts.keep_binary},
        "placeholders": placeholders,
        "totals": _totals(reports),
        "files": [r.to_dict() for r in reports],
    }


def redact_run(opts: Options, extra_keys: list[str], repo_roots: list[Path], force: bool) -> dict[str, Any]:
    """Build the share-safe copy and its manifest; returns the manifest plus the re-scan."""
    opts.run, opts.out = _validate(opts.run, opts.out, force)
    literals = anonymize_literals(opts.run, repo_roots) if opts.anonymize else {}
    red = Redactor(path_rules(literals) if opts.anonymize else [], extra_keys)
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{opts.out.name}.redact-", dir=opts.out.parent))
    try:
        reports = copy_redacted(opts, red, tmp)
        manifest = build_manifest(opts, reports, sorted(set(literals.values())) + (["<USER>"] if opts.anonymize else []))
        manifest["rescan"] = rescan(tmp, opts.anonymize)
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if opts.out.exists():
            shutil.rmtree(opts.out)
        tmp.rename(opts.out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return manifest


# CLI

def _cmd_redact(args: argparse.Namespace) -> int:
    from ariadne.cli import _config, _emit
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "redact", DEFAULTS)
    extra_keys = list(conf.get("extra_keys") or [])
    for k in extra_keys:
        try:
            re.compile(k)
        except re.error as e:
            raise ValueError(f"features.redact.extra_keys: bad regex {k!r}: {e}") from e
    max_bytes = int(conf.get("max_text_bytes") or DEFAULTS["max_text_bytes"])
    opts = Options(
        run=args.run_dir, out=args.out, anonymize=args.anonymize_paths,
        drops=sorted(set(args.drop or [])), excludes=list(args.exclude or []),
        keep_binary=bool(args.keep_binary or conf.get("keep_binary")), max_text_bytes=max_bytes,
    )
    manifest = redact_run(opts, extra_keys, list(args.repo_root or []), args.force)
    files = manifest["files"]
    _emit({
        "out": str(opts.out),
        "manifest": str(opts.out / MANIFEST),
        "totals": manifest["totals"],
        "rescan": manifest["rescan"],
        "changed": [f for f in files if f["action"] != "copied"][: args.limit],
    })
    return 0 if manifest["rescan"]["clean"] else 1


def register(sub: Any) -> None:
    from ariadne.cli import _common

    p = sub.add_parser("redact", help=FEATURE["summary"],
                       description="Copy a run dir to --out with secrets redacted (source is never modified).")
    _common(p, repo=False, spec=False)
    p.add_argument("--run-dir", type=Path, required=True, help="run directory to copy (read only)")
    p.add_argument("--out", type=Path, required=True, help="destination directory (must not exist unless --force)")
    p.add_argument("--anonymize-paths", action="store_true",
                   help="replace repo root, run dir, Ariadne root and home/user paths with placeholders")
    p.add_argument("--repo-root", type=Path, action="append",
                   help="extra repo root to replace with <REPO> (repeatable; recorded roots are found automatically)")
    p.add_argument("--drop", action="append", choices=sorted(DROP_GROUPS),
                   help="leave out an artifact group (repeatable)")
    p.add_argument("--exclude", action="append", metavar="GLOB", help="leave out matching files (repeatable)")
    p.add_argument("--keep-binary", action="store_true", help="copy unscannable binary files instead of dropping them")
    p.add_argument("--force", action="store_true", help="replace --out if it is an earlier redact copy")
    p.add_argument("--limit", type=int, default=50, help="max changed files listed on stdout (manifest has all)")
    p.set_defaults(func=_cmd_redact)

