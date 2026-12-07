"""Filesystem path audit (``ariadne path-audit``): os.path vs pathlib usage and fragile paths.

Usage::

    python -m ariadne path-audit --repo path/to/repo                       # JSON report on stdout
    python -m ariadne path-audit --repo R --format text --min-severity low   # hide the os.path inventory
    python -m ariadne path-audit --repo R --format md --out paths.md

Per file it counts ``os.path.*`` (and path-like ``os.*``/``glob``) calls against ``pathlib`` use and
labels the file ``pathlib`` / ``os.path`` / ``mixed`` / ``none`` (``files`` and ``stats.styles``).
Rules (rule id, default severity):

* ``os-path-call``      an ``os.path.*`` / ``os.getcwd`` / ``os.listdir`` / ``os.makedirs`` /
                        ``os.remove`` / ``glob.glob``... call with its pathlib equivalent    info
* ``home-dir-path``     a literal under ``/home/<user>``, ``/Users/<user>`` or ``C:\\Users\\<user>``
                        (the user name is masked in the output)                             medium
* ``absolute-path``     a literal absolute path under a system root (``/tmp``, ``/var``, ``/etc``,
                        ``/opt``, ``/usr``, ``/mnt``, ``/srv``, ``/data``...); ``/tmp`` suggests
                        ``tempfile``                                                         low
* ``windows-path``      a drive-letter path (``D:\\data``) or a backslash-separated file path
                        (``data\\in.csv``) that breaks on POSIX                              medium
* ``separator-in-join`` ``os.path.join(a, "sub/x.txt")``: a hard-coded separator inside a join
                        part                                                                 low
* ``open-concat-path``  ``open()`` / ``io.open`` / ``codecs.open`` with a path built by ``+``,
                        ``%``, ``.format()`` or an f-string with separators                 medium

Findings in test files are downgraded one level; docstrings are ignored. A line with
``# path-audit: ignore`` or ``# noqa`` is suppressed. Exit 1 only with ``--fail-on SEV`` (or
configured) and a finding at or above it; 2 on bad input. Formats: json (default), text, md.
Code goes through ``guard.policy.redact`` and home directories are masked. Read-only; ``--out`` is
the sole write. Config (``features.path-audit``): fail_on, min_severity, skip_tests,
disabled_rules, max_findings, system_roots, include, exclude, exclude_dirs.
"""
from __future__ import annotations

from functools import partial
import argparse
import ast
import re
from collections import Counter
from typing import Any

from ariadne.features._logging_audit_common import (
    AuditSpec, AuditVisitor, downgrade, register_audit, run_audit, scan_text, string_build,
)

FEATURE = {
    "name": "path-audit",
    "summary": "os.path vs pathlib usage per file (pathlib equivalents suggested), hard-coded absolute/home/"
               "Windows paths, separators inside joins, open() on concatenated paths",
    "commands": ["path-audit"],
}

RULES = ("os-path-call", "home-dir-path", "absolute-path", "windows-path", "separator-in-join", "open-concat-path")
DEFAULTS: dict[str, Any] = {
    "system_roots": ["tmp", "var", "etc", "opt", "usr", "mnt", "srv", "data", "root", "private", "Volumes",
                     "Library", "media", "workspace", "app"],
}
MARKERS = ("path-audit: ignore", "# noqa")

# os.path.X / os.X / glob.X -> pathlib equivalent (``p`` stands for the path argument)
PATHLIB: dict[str, str] = {
    "os.path.join": "Path(a) / b",
    "os.path.exists": "Path(p).exists()",
    "os.path.lexists": "Path(p).exists(follow_symlinks=False)",
    "os.path.isfile": "Path(p).is_file()",
    "os.path.isdir": "Path(p).is_dir()",
    "os.path.islink": "Path(p).is_symlink()",
    "os.path.ismount": "Path(p).is_mount()",
    "os.path.isabs": "Path(p).is_absolute()",
    "os.path.basename": "Path(p).name",
    "os.path.dirname": "Path(p).parent",
    "os.path.splitext": "Path(p).stem, Path(p).suffix (or p.with_suffix(...))",
    "os.path.split": "Path(p).parent, Path(p).name",
    "os.path.abspath": "Path(p).absolute() (or .resolve() to also follow symlinks)",
    "os.path.realpath": "Path(p).resolve()",
    "os.path.expanduser": "Path(p).expanduser()",
    "os.path.relpath": "Path(p).relative_to(base) (walk_up=True on 3.12+ for '..' parts)",
    "os.path.getsize": "Path(p).stat().st_size",
    "os.path.getmtime": "Path(p).stat().st_mtime",
    "os.path.getatime": "Path(p).stat().st_atime",
    "os.path.getctime": "Path(p).stat().st_ctime",
    "os.path.samefile": "Path(p).samefile(q)",
    "os.path.normpath": "Path(p) (normalises separators; use .resolve() for '..')",
    "os.path.expandvars": "no pathlib equivalent: keep os.path.expandvars(str(p))",
    "os.getcwd": "Path.cwd()",
    "os.listdir": "Path(d).iterdir()",
    "os.scandir": "Path(d).iterdir()",
    "os.makedirs": "Path(d).mkdir(parents=True, exist_ok=True)",
    "os.mkdir": "Path(d).mkdir()",
    "os.remove": "Path(p).unlink()",
    "os.unlink": "Path(p).unlink()",
    "os.rmdir": "Path(d).rmdir()",
    "os.rename": "Path(p).rename(target)",
    "os.replace": "Path(p).replace(target)",
    "os.stat": "Path(p).stat()",
    "os.lstat": "Path(p).lstat()",
    "os.chmod": "Path(p).chmod(mode)",
    "os.symlink": "Path(link).symlink_to(target)",
    "os.readlink": "Path(p).readlink()",
    "os.walk": "Path(d).walk() (3.12+) or Path(d).rglob('*')",
    "glob.glob": "Path(d).glob(pattern) (rglob for '**')",
    "glob.iglob": "Path(d).glob(pattern)",
}
OPENERS = {"open", "builtins.open", "io.open", "codecs.open"}
_HOME = re.compile(r"^(?:/(?:home|Users)/[^/\s]+|[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s]+|~[A-Za-z_][\w.-]*)(?:[\\/]|$)")
_DRIVE = re.compile(r"^[A-Za-z]:\\\\?[\w$ .-]+")
_BACKSLASH_FILE = re.compile(r"^(?:\.{1,2}\\)?(?:[\w.-]+\\)+[\w-]+\.[A-Za-z0-9]{1,5}$")
_SEPS = re.compile(r"[/\\]")


def concrete(name: str, node: ast.Call) -> str:
    """The pathlib template filled in with the call's own arguments where that is unambiguous."""
    tip = PATHLIB[name]
    args = [ast.unparse(a) for a in node.args]
    if any(isinstance(a, ast.Starred) for a in node.args) or len(args) > 60:
        return tip
    if name == "os.path.join" and len(args) >= 2 and not node.keywords:
        return " / ".join([f"Path({args[0]})", *args[1:]])
    if len(args) == 1 and ("Path(p)" in tip or "Path(d)" in tip) and not node.keywords:
        return tip.replace("Path(p)", f"Path({args[0]})").replace("Path(d)", f"Path({args[0]})")
    return tip


class _Visitor(AuditVisitor):
    def run(self, tree: ast.AST) -> None:
        roots = "|".join(re.escape(r) for r in self.opts.get("system_roots") or [])
        self.sys_re = re.compile(rf"^/(?:{roots})/[\w.@+-]" if roots else r"^\b$")
        self.joined: set[int] = set()
        super().run(tree)

    def _sev(self, sev: str) -> str:
        return downgrade(sev) if self.in_test else sev

    def visit_Call(self, node: ast.Call) -> None:
        name = self.call_name(node)
        if name in PATHLIB:
            self.stats["os_path_calls"] += 1
            self.add(node, "os-path-call", "info", f"{name}() has a pathlib equivalent", concrete(name, node))
            if name == "os.path.join":
                self._join_parts(node)
        elif name.startswith("os.path."):
            self.stats["os_path_calls"] += 1
        elif name.startswith("pathlib.") or name in ("Path", "PurePath"):
            self.stats["pathlib_calls"] += 1
        elif isinstance(node.func, ast.Attribute) and node.func.attr in _PATHLIB_METHODS and self.uses_pathlib:
            self.stats["pathlib_calls"] += 1
        if name in OPENERS and node.args:
            self._open_path(node, name, node.args[0])
        self.generic_visit(node)

    @property
    def uses_pathlib(self) -> bool:
        return any(v == "pathlib" or v.startswith("pathlib.") for v in self.aliases.values())

    def _join_parts(self, node: ast.Call) -> None:
        head = ast.unparse(node.args[0]) if node.args else "base"
        for arg in node.args[1:]:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and _SEPS.search(arg.value.strip("/\\")):
                self.joined.add(id(arg))
                parts = [p for p in _SEPS.split(arg.value) if p]
                self.add(arg, "separator-in-join", self._sev("low"), f"join part {arg.value!r} hard-codes a "
                         "separator: the join no longer abstracts the platform",
                         f"os.path.join({head}, " + ", ".join(repr(p) for p in parts) + f") or Path({head}).joinpath("
                         + ", ".join(repr(p) for p in parts) + ")")

    def _open_path(self, node: ast.Call, name: str, arg: ast.AST) -> None:
        kind = string_build(arg)
        if not kind:
            return
        from ariadne.features._logging_audit_common import literal_text

        text = literal_text(arg)
        if not (_SEPS.search(text) or kind == "concat" and text.strip() == "" or
                re.search(r"\.[A-Za-z0-9]{1,5}\b", text)):
            return
        self.add(node, "open-concat-path", self._sev("medium"), f"{name}() on a path built by string "
                 f"{'concatenation' if kind == 'concat' else 'formatting'}: separators and normalisation are manual",
                 "build it with pathlib: open(Path(base) / name) or (Path(base) / name).open() / .read_text()")

    def visit_Constant(self, node: ast.Constant) -> None:
        if not isinstance(node.value, str) or id(node) in self.docstrings or id(node) in self.joined:
            return
        text = node.value.strip()
        if not text or "\n" in text or len(text) > 260 or " " in text and not _HOME.match(text):
            return
        if _HOME.match(text):
            self.add(node, "home-dir-path", self._sev("medium"), "hard-coded home directory path: works only on "
                     "one user's machine", "Path.home() / ... , a config value or an environment variable")
        elif _DRIVE.match(text) or _BACKSLASH_FILE.match(text):
            parts = [p for p in re.split(r"[\\/]+", text) if p]
            tip = ("PurePosixPath/Path with '/' parts: Path(" + ", ".join(repr(p) for p in parts) + ")"
                   if not _DRIVE.match(text) else "a configurable base directory (config/env) joined with pathlib")
            self.add(node, "windows-path", self._sev("medium"), "Windows-style path literal breaks on POSIX "
                     "(backslash is not a separator there)", tip)
        elif self.sys_re.match(text) and not text.startswith(("/dev/", "/proc/", "/sys/")):
            if text.startswith("/tmp"):
                tip = "tempfile.mkdtemp() / tempfile.TemporaryDirectory() (or Path(tempfile.gettempdir()) / ...)"
            else:
                tip = "make it configurable (config/env) or derive it: Path(__file__).parent / ..., " \
                      "importlib.resources.files(pkg) / ..."
            self.add(node, "absolute-path", self._sev("low"), "hard-coded absolute path", tip)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        head = node.values[0] if node.values else None
        if isinstance(head, ast.Constant) and isinstance(head.value, str) and _HOME.match(head.value):
            self.add(node, "home-dir-path", self._sev("medium"), "hard-coded home directory path in an f-string",
                     "Path.home() / ... or a configurable base directory")
            return
        self.generic_visit(node)


_PATHLIB_METHODS = {"read_text", "write_text", "read_bytes", "write_bytes", "iterdir", "rglob", "mkdir", "unlink",
                    "with_suffix", "with_name", "relative_to", "resolve", "is_file", "is_dir", "joinpath",
                    "expanduser", "touch", "rmdir", "as_posix"}


def _style(os_calls: int, pathlib_calls: int, imports_pathlib: bool) -> str:
    pl = pathlib_calls or (1 if imports_pathlib else 0)
    if os_calls and pl:
        return "mixed"
    return "os.path" if os_calls else "pathlib" if pl else "none"


def _file_stats(v: AuditVisitor) -> dict[str, Any] | None:
    os_calls, pl = v.stats["os_path_calls"], v.stats["pathlib_calls"]
    style = _style(os_calls, pl, getattr(v, "uses_pathlib", False))
    if style == "none":
        return None
    return {"style": style, "os_path_calls": os_calls, "pathlib_calls": pl}


def _post(report: dict[str, Any]) -> None:
    styles = Counter(f["style"] for f in report["files"])
    report["stats"]["styles"] = {k: styles.get(k, 0) for k in ("pathlib", "os.path", "mixed")}
    report["files"].sort(key=lambda f: (-f["os_path_calls"], f["path"]))
    total = report["stats"].get("os_path_calls", 0) + report["stats"].get("pathlib_calls", 0)
    report["stats"]["pathlib_share"] = round(report["stats"].get("pathlib_calls", 0) / total, 3) if total else 0.0


def _md_extra(report: dict[str, Any]) -> list[str]:
    from ariadne.features._unsafe_calls_common import md_cell

    s = report["stats"]
    out = ["## os.path vs pathlib", "", f"- os.path-style calls: {s.get('os_path_calls', 0)}, pathlib calls: "
           f"{s.get('pathlib_calls', 0)} (pathlib share {s.get('pathlib_share', 0)})",
           "- Files by style: " + ", ".join(f"{k} {v}" for k, v in s.get("styles", {}).items()), ""]
    if report["files"]:
        out += ["| File | Style | os.path | pathlib |", "|---|---|--:|--:|"]
        out += [f"| `{md_cell(f['path'])}` | {f['style']} | {f['os_path_calls']} | {f['pathlib_calls']} |"
                for f in report["files"][:50]]
        out.append("")
    return out


def _text_extra(report: dict[str, Any]) -> list[str]:
    s = report["stats"]
    out = [f"usage: os.path calls {s.get('os_path_calls', 0)}, pathlib calls {s.get('pathlib_calls', 0)}; files "
           + ", ".join(f"{k} {v}" for k, v in s.get("styles", {}).items())]
    out += [f"  {f['style']:8} os.path={f['os_path_calls']:<4} pathlib={f['pathlib_calls']:<4} {f['path']}"
            for f in report["files"][:20]]
    return out


def _prepare(opts: dict[str, Any], args: argparse.Namespace) -> None:
    from ariadne.features._unsafe_calls_common import config_list

    opts["system_roots"] = config_list(opts, "system_roots")


SPEC = AuditSpec(command="path-audit", title="Path audit", visitor=_Visitor, rules=RULES, markers=MARKERS,
                 defaults=DEFAULTS, file_stats=_file_stats, prepare=_prepare, md_extra=_md_extra,
                 text_extra=_text_extra, post=_post)


scan_source = partial(scan_text, SPEC)
cmd_path_audit = partial(run_audit, spec=SPEC)


def register(sub: Any) -> None:
    register_audit(sub, SPEC, "audit filesystem paths: os.path vs pathlib per file (pathlib equivalents), hard-coded "
                   "absolute/home/Windows paths, open() on concatenated paths", __doc__)
