"""``ariadne serve``: a read-only local web app for browsing Ariadne run directories.

Usage::

    python -m ariadne serve                          # http://127.0.0.1:8765, runs from report.out_dir
    python -m ariadne serve --port 9000 --runs-dir /path/to/runs
    python -m ariadne serve --port 0                 # pick a free port (printed on stdout)

On start it prints one JSON line (``url``, ``host``, ``port``, ``runs_dir``) and then serves
until Ctrl-C (exit 0). Routes (GET/HEAD only, everything else is 405):

* ``/``, ``/runs/<name>/``      the web app shell (``_serve_web/index.html``); the browser
                                renders every view from the JSON API below
* ``/assets/<file>``            the app's static files (CSS, JS, icon) from ``_serve_web/``
* ``/runs/<name>/files/<path>`` raw file from inside that run directory (``?download=1`` for an
                                attachment); text is served as ``text/plain`` and secret-redacted
* ``/api/runs``                 JSON listing (same rows as ``ariadne runs``)
* ``/api/runs/<name>``          JSON detail of one run: row, summary, plan, eval, sites, file list

The server does only what has to stay on the server: find runs, read artifacts safely,
redact secrets and enforce size limits. Presentation (tables, charts, diff colouring and
stats, the event timeline, filtering and sorting) lives in the browser app.

Safety: the server binds to the loopback interface only (``--host`` accepts ``127.0.0.1`` or
``localhost``; anything else is refused) and rejects requests whose ``Host`` header is not a
loopback name (DNS-rebinding protection). It never writes anything. Run names must be plain
directory names directly under the runs root, and file paths are resolved and must stay
inside the run directory (``..``, absolute paths and symlinks that escape are refused).
Every string the API and the raw-file route return is passed through
``ariadne.guard.policy.redact``. The app builds its DOM with ``textContent`` only, and a strict
Content-Security-Policy allows scripts and styles from this server and nothing else.

Config (``features.serve`` in config/ariadne.json, all optional): ``port`` (8765),
``max_file_mb`` (20, largest raw file served), ``max_diff_lines`` (5000 rendered in the diff
view), ``max_sites`` (1000 sites in the API), ``max_files`` (2000 entries listed per run).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote, urlsplit

from ariadne.features._shared import read_json_or_none as read_json, redact_tree

if TYPE_CHECKING:
    from http.server import ThreadingHTTPServer

FEATURE = {
    "name": "serve",
    "summary": "read-only local web app for runs (overview, batches, sites, diff, events, files, JSON API)",
    "commands": ["serve"],
}

DEFAULTS: dict[str, Any] = {"port": 8765, "max_file_mb": 20, "max_diff_lines": 5000, "max_sites": 1000,
                            "max_files": 2000}
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})
BIND_ADDRESS = "127.0.0.1"
WEB_DIR = Path(__file__).with_name("_serve_web")
_RUN_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,200}$")
_TEXT_TYPES: dict[str, str] = {".json": "application/json", ".jsonl": "application/x-ndjson"}
_ASSET_TYPES: dict[str, str] = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                                ".svg": "image/svg+xml"}
SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
                               "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


@dataclass(frozen=True)
class Limits:
    """Output caps, from ``features.serve`` config."""

    max_file_bytes: int = 20 * 1024 * 1024
    max_diff_lines: int = 5000
    max_sites: int = 1000
    max_files: int = 2000

    @classmethod
    def from_config(cls, fc: dict[str, Any]) -> "Limits":
        def pos(key: str) -> int:
            value = fc.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"features.serve.{key} must be a positive number, got {value!r}")
            return int(value)

        return cls(max_file_bytes=int(pos("max_file_mb") * 1024 * 1024), max_diff_lines=pos("max_diff_lines"),
                   max_sites=pos("max_sites"), max_files=pos("max_files"))


def list_runs(root: Path) -> list[Any]:
    """Every run under ``root`` (``runs_list.RunRow``), newest first."""
    from ariadne.features.runs_list import Query, collect, select

    return select(collect(root), Query())


def resolve_run(root: Path, name: str) -> Path | None:
    """The run directory ``root/name`` if ``name`` is a plain child name holding run artifacts."""
    from ariadne.features.runs_list import is_run_dir

    if not _RUN_NAME.match(name) or name in (".", ".."):
        return None
    root_r = root.resolve()
    candidate = (root_r / name).resolve()
    if candidate.parent != root_r or not is_run_dir(candidate):
        return None
    return candidate


def safe_file(run_dir: Path, rel: str) -> Path | None:
    """``rel`` resolved inside ``run_dir`` if it is an existing regular file there, else None.

    Rejects empty paths, NUL bytes, absolute paths, ``..`` segments and symlinks resolving
    outside the run directory.
    """
    if not rel or "\x00" in rel or rel.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", rel):
        return None
    parts = [p for p in re.split(r"[\\/]", rel) if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    base = run_dir.resolve()
    try:
        candidate = base.joinpath(*parts).resolve()
    except (OSError, RuntimeError):
        return None
    if not candidate.is_relative_to(base) or not candidate.is_file():
        return None
    return candidate


def list_files(run_dir: Path, limit: int) -> tuple[list[dict[str, Any]], bool]:
    """Regular files under ``run_dir`` (relative POSIX path + size), sorted; True if truncated.

    Symlinks resolving outside the run directory are left out, like on the raw-file route.
    """
    base = run_dir.resolve()
    out: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        for fname in sorted(filenames):
            path = Path(dirpath) / fname
            if path.is_symlink() and not path.resolve().is_relative_to(base):
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if len(out) >= limit:
                return out, True
            out.append({"path": path.relative_to(base).as_posix(), "size": size})
    return out, False


def run_detail(run_dir: Path, limits: Limits) -> dict[str, Any]:
    """Everything the run views need, redacted: the ``ariadne runs`` row plus the JSON artifacts.

    Artifacts are read through ``safe_file``, so one symlinked outside the run directory is
    ignored exactly like on the raw-file route. Shapes pass through as-is (the app tolerates
    odd ones); only an artifact of the wrong top-level type is dropped and the sites list is
    capped. Large text artifacts (diff, events, report) are fetched by the app on demand.
    """
    from ariadne.features.runs_list import read_run

    def load(name: str, kind: type) -> Any:
        path = safe_file(run_dir, name)
        value = read_json(path) if path is not None else None
        return value if isinstance(value, kind) else None

    row = {k: v for k, v in asdict(read_run(run_dir)).items() if k != "ts"}
    sites = load("sites.json", list) or []
    files, files_truncated = list_files(run_dir, limits.max_files)
    return redact_tree({
        "name": run_dir.name, "row": row, "summary": load("summary.json", dict),
        "plan": load("plan.json", dict), "eval": load("eval.json", dict),
        "n_sites": len(sites), "sites": sites[: limits.max_sites], "sites_truncated": len(sites) > limits.max_sites,
        "files": files, "files_truncated": files_truncated,
        "limits": {"max_diff_lines": limits.max_diff_lines, "max_file_bytes": limits.max_file_bytes},
    })


class _Response:
    """A fully built response: status, content type, body and extra headers."""

    def __init__(self, status: int, ctype: str, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.status, self.ctype, self.body, self.headers = status, ctype, body, headers or {}


def _json_response(obj: Any, status: int = 200) -> _Response:
    return _Response(status, "application/json; charset=utf-8",
                     (json.dumps(obj, indent=2, default=str) + "\n").encode("utf-8"))


def _shell(status: int = 200) -> _Response:
    """The app shell. On an error status the app shows its not-found view after its API call."""
    return _Response(status, "text/html; charset=utf-8", (WEB_DIR / "index.html").read_bytes())


def _asset(name: str) -> _Response:
    """A static app file by plain name (no sub-paths, no dotfiles, known extensions only)."""
    ctype = _ASSET_TYPES.get(Path(name).suffix.lower())
    path = WEB_DIR / name
    if ctype is None or not _RUN_NAME.match(name) or not path.is_file():
        return _Response(404, "text/plain; charset=utf-8", b"not found")
    return _Response(200, ctype, path.read_bytes())


def _host_allowed(host_header: str | None) -> bool:
    """True for a loopback ``Host`` header (optionally with a port)."""
    if not host_header:
        return False
    name, sep, port = host_header.strip().lower().partition(":")
    if sep and not port.isdigit():
        return False
    return name in LOOPBACK_HOSTS


class RunBrowser:
    """Routes requests; holds the runs root and the output limits."""

    def __init__(self, root: Path, limits: Limits) -> None:
        self.root = root.resolve()
        self.limits = limits

    def handle(self, raw_path: str, host_header: str | None) -> _Response:
        if not _host_allowed(host_header):
            return _Response(403, "text/plain; charset=utf-8",
                             b"Forbidden: only loopback Host headers are accepted")
        url = urlsplit(raw_path)
        query = parse_qs(url.query)
        segments = [unquote(s) for s in url.path.split("/")][1:]
        api = segments[:1] == ["api"]
        try:
            return self._route(segments, query)
        except OSError as e:
            return self._error(500, f"cannot read runs: {type(e).__name__}", api=api)

    def _route(self, seg: list[str], query: dict[str, list[str]]) -> _Response:
        if seg in ([""], []):
            return _shell()
        if seg == ["favicon.ico"]:
            return _Response(301, "text/plain", b"", {"Location": "/assets/icon.svg"})
        if seg[:1] == ["assets"] and len(seg) == 2:
            return _asset(seg[1])
        if seg[:2] == ["api", "runs"]:
            return self._api(seg[2:])
        if seg[:1] == ["runs"] and len(seg) >= 2:
            run_dir = resolve_run(self.root, seg[1])
            if run_dir is None:
                return self._error(404, "no such run", api=False)
            if len(seg) == 2:
                return _Response(301, "text/plain", b"", {"Location": f"/runs/{seg[1]}/"})
            if seg[2:] == [""]:
                return _shell()
            if seg[2] == "files":
                return self._file(run_dir, "/".join(seg[3:]), download=query.get("download") == ["1"])
        return self._error(404, "not found", api=False)

    def _api(self, rest: list[str]) -> _Response:
        if rest in ([], [""]):
            from ariadne.features.runs_list import to_json

            rows = list_runs(self.root)
            return _json_response(redact_tree(to_json(self.root, len(rows), rows)))
        if len(rest) == 1 or (len(rest) == 2 and rest[1] == ""):
            run_dir = resolve_run(self.root, rest[0])
            if run_dir is None:
                return self._error(404, "no such run", api=True)
            return _json_response(run_detail(run_dir, self.limits))
        return self._error(404, "not found", api=True)

    def _file(self, run_dir: Path, rel: str, *, download: bool) -> _Response:
        from ariadne.guard.policy import redact

        path = safe_file(run_dir, rel)
        if path is None:
            return self._error(404, "no such file in this run", api=False)
        size = path.stat().st_size
        if size > self.limits.max_file_bytes:
            return _Response(413, "text/plain; charset=utf-8",
                             f"file is larger than {self.limits.max_file_bytes} bytes".encode())
        data = path.read_bytes()
        headers = {"Content-Disposition": f'{"attachment" if download else "inline"}; '
                                          f'filename="{_ascii_name(path.name)}"'}
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return _Response(200, "application/octet-stream", data, headers)
        ctype = _TEXT_TYPES.get(path.suffix.lower(), "text/plain")
        return _Response(200, f"{ctype}; charset=utf-8", redact(text).encode("utf-8"), headers)

    @staticmethod
    def _error(status: int, message: str, *, api: bool) -> _Response:
        if api:
            return _json_response({"error": message, "status": status}, status)
        return _shell(status)


def _ascii_name(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]', "_", name) or "file"


def make_server(root: Path, port: int, limits: Limits | None = None, host: str = BIND_ADDRESS,
                quiet: bool = False) -> "ThreadingHTTPServer":
    """A loopback-only threaded HTTP server for ``root`` (not yet serving; call ``serve_forever``)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"refusing to bind to {host!r}: serve only listens on 127.0.0.1 / localhost")
    if not 0 <= port <= 65535:
        raise ValueError(f"--port must be 0..65535, got {port}")
    if not root.is_dir():
        raise OSError(f"runs directory {root} does not exist or is not a directory")
    browser = RunBrowser(root, limits or Limits())

    class Handler(BaseHTTPRequestHandler):
        server_version = "ariadne-serve"
        sys_version = ""

        def _respond(self, head_only: bool) -> None:
            resp = browser.handle(self.path, self.headers.get("Host"))
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.ctype)
            self.send_header("Content-Length", str(len(resp.body)))
            for key, value in {**SECURITY_HEADERS, **resp.headers}.items():
                self.send_header(key, value)
            self.end_headers()
            if not head_only:
                self.wfile.write(resp.body)

        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            self._respond(head_only=False)

        def do_HEAD(self) -> None:  # noqa: N802
            self._respond(head_only=True)

        def _refuse(self) -> None:
            self.send_response(405)
            self.send_header("Allow", "GET, HEAD")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _refuse  # noqa: N815

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (stdlib signature)
            if not quiet:
                from ariadne.guard.policy import redact

                sys.stderr.write(redact(f"serve: {self.address_string()} {format % args}") + "\n")

    server = ThreadingHTTPServer((BIND_ADDRESS, port), Handler)
    server.daemon_threads = True
    return server


def cmd_serve(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config
    from ariadne.pipeline import out_dir

    cfg = _config(args)
    fc = feature_config(cfg, "serve", DEFAULTS)
    limits = Limits.from_config(fc)
    port = args.port if args.port is not None else int(fc.get("port", DEFAULTS["port"]))
    root = (args.runs_dir or out_dir(cfg)).resolve()
    server = make_server(root, port, limits, host=args.host, quiet=args.quiet)
    bound_port = server.server_address[1]
    print(json.dumps({"url": f"http://{BIND_ADDRESS}:{bound_port}/", "host": BIND_ADDRESS, "port": bound_port,
                      "runs_dir": str(root), "read_only": True}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def register(sub: Any) -> None:
    p = sub.add_parser("serve", help="read-only local web app for run directories (127.0.0.1 only)")
    p.add_argument("--config", type=Path, default=None, help="config JSON (default: config/ariadne.json)")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value (repeatable)")
    p.add_argument("--runs-dir", type=Path, default=None, help="run root to browse (default: config report.out_dir)")
    p.add_argument("--port", type=int, default=None, help="TCP port (default 8765; 0 = any free port)")
    p.add_argument("--host", default=BIND_ADDRESS, help="loopback host only: 127.0.0.1 or localhost (default)")
    p.add_argument("--quiet", action="store_true", help="do not log requests on stderr")
    p.set_defaults(func=cmd_serve)
