"""Test smells: static (``ast``) detection of habits that make tests slow, flaky or order dependent.

Usage::

    ariadne test-smells --repo path/to/clone                          # JSON on stdout
    ariadne test-smells --repo . --format md --out /tmp/smells.md
    ariadne test-smells --repo . --only sleep,network --fail-on network
    ariadne test-smells --repo . --max-test-lines 80 --max-smells 0  # gate: no smells at all

Smells, per test function (pytest-style discovery, see ``test-inventory``):

* ``sleep``             ``time.sleep(...)`` (also ``from time import sleep``) with a non-zero delay;
* ``print``             ``print``/``pprint`` calls (use assertions or ``caplog``/``capsys``);
* ``broad_except``      bare ``except:``, ``except Exception``/``BaseException`` (hides failures), and
                        ``except ...: pass`` that swallows errors;
* ``network``           ``requests``/``httpx``/``urllib``/``http.client``/``socket``/``aiohttp`` calls to a
                        non-localhost URL (or a URL that is not a literal) in a test with no mocking in
                        sight: no ``patch``/``mocker``/``monkeypatch``/``responses``/``requests_mock``/
                        ``respx``/``vcr`` on the test, its class or module-level ``pytestmark``;
* ``global_state``      a test that assigns a ``global`` name or mutates a module-level list/dict/set
                        (``X.append``, ``X[k] = v``, ``X.update``...): later tests depend on run order;
* ``unseeded_random``   ``random.*``/``numpy.random.*``/``default_rng()`` without a seed in the test, its
                        module or a visible conftest.py;
* ``absolute_path``     hard-coded absolute paths (``/home/..``, ``/Users/..``, ``/tmp/..``, ``C:\\..``);
* ``conditional_logic`` ``if``/``while``/``match`` inside a test body (the test checks different things on
                        different runs);
* ``long_test``         more than ``--max-test-lines`` lines (default 50).

Output: per-smell counts, per-file counts and every location (file, line, test, detail). Exit codes:
0 ok; 1 when a smell listed in ``--fail-on`` is found or the total exceeds ``--max-smells``; 2 bad input.

Config (``features.test-smells``, optional): ``test_patterns``, ``max_test_lines``, ``local_hosts``,
``disabled`` (smell names to skip).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from typing import Any

from ariadne.features import _test_inventory_common as tc

FEATURE = {
    "name": "test-smells",
    "summary": "static test smells: sleep, print, broad except, unmocked network, global state, unseeded random, "
               "absolute paths, conditional logic, long tests (json|md, --fail-on gate)",
    "commands": ["test-smells"],
}

SMELLS: tuple[str, ...] = ("sleep", "print", "broad_except", "network", "global_state", "unseeded_random",
                           "absolute_path", "conditional_logic", "long_test")
DEFAULTS: dict[str, Any] = {"test_patterns": list(tc.TEST_PATTERNS), "max_test_lines": 50,
                            "local_hosts": ["localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]", "testserver",
                                            "example.com", "example.org", "test", "local"],
                            "disabled": []}
FORMATS = tc.FORMATS_BASIC
NET_FUNCS = {"requests.get", "requests.post", "requests.put", "requests.delete", "requests.patch", "requests.head",
             "requests.options", "requests.request", "httpx.get", "httpx.post", "httpx.put", "httpx.delete",
             "httpx.patch", "httpx.head", "httpx.options", "httpx.request", "httpx.stream",
             "urllib.request.urlopen", "urllib.request.urlretrieve", "urllib2.urlopen",
             "http.client.HTTPConnection", "http.client.HTTPSConnection", "socket.create_connection",
             "aiohttp.request", "urllib3.request"}
NET_SESSION_METHODS = {"get", "post", "put", "delete", "patch", "head", "options", "request"}
NET_CLIENTS = {"requests.Session", "requests.session", "httpx.Client", "httpx.AsyncClient", "aiohttp.ClientSession",
               "urllib3.PoolManager"}
MOCK_HINTS = re.compile(r"patch|mock|responses|respx|vcr|cassette|httpretty|betamax|aioresponses|fake|stub",
                        re.IGNORECASE)
RANDOM_FUNCS = {"random", "randint", "randrange", "choice", "choices", "shuffle", "sample", "uniform", "gauss",
                "normalvariate", "getrandbits", "rand", "randn", "random_sample", "permutation", "normal",
                "integers", "binomial", "poisson"}
MUTATORS = {"append", "extend", "insert", "pop", "popitem", "remove", "clear", "update", "setdefault", "add",
            "discard", "sort", "reverse", "__setitem__"}
ABS_PATH = re.compile(r"^(?:/(?:home|Users|tmp|var|etc|opt|usr|root|private|mnt|srv|data|Volumes|media)/\S*"
                      r"|[A-Za-z]:\\\\?\S+|~/\S+)$")
URL_RE = re.compile(r"^(?:https?|wss?|ftp)://(?:[^@/]*@)?(\[[^\]]+\]|[^:/?#]+)", re.IGNORECASE)


def _module_mutables(tree: ast.Module) -> set[str]:
    out = set()
    for s in tree.body:
        if isinstance(s, (ast.Assign, ast.AnnAssign)) and s.value is not None:
            mutable = isinstance(s.value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)) or \
                (isinstance(s.value, ast.Call) and tc.call_name(s.value) in ("list", "dict", "set", "defaultdict",
                                                                             "collections.defaultdict", "Counter",
                                                                             "OrderedDict", "deque"))
            if mutable:
                targets = s.targets if isinstance(s, ast.Assign) else [s.target]
                out |= {t.id for t in targets if isinstance(t, ast.Name)}
    return out


def _seeds(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = tc.call_name(node) or ""
            if name.endswith(".seed") or name in ("seed", "set_seed") or name.endswith("manual_seed") \
                    or name.endswith("seed_everything"):
                return True
    return False


def _mock_context(decorators: list[ast.AST], tree: ast.Module, fn: ast.AST) -> bool:
    """Any sign the test fakes I/O: patch decorators, mock fixtures, patch context managers, mock imports."""
    for dec in decorators:
        if MOCK_HINTS.search(tc.call_name(dec) or ast.unparse(dec)):
            return True
    a = fn.args  # type: ignore[attr-defined]
    if any(MOCK_HINTS.search(p.arg) or p.arg in ("monkeypatch", "httpserver") for p in a.args + a.kwonlyargs):
        return True
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and MOCK_HINTS.search(tc.call_name(node) or ""):
            return True
    for s in tree.body:
        if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in s.targets) \
                and MOCK_HINTS.search(ast.unparse(s.value)):
            return True
    return False


class Scanner:
    def __init__(self, conf: dict[str, Any], enabled: set[str]) -> None:
        self.max_lines = int(conf["max_test_lines"])
        self.local_hosts = {h.lower() for h in conf["local_hosts"]}
        self.enabled = enabled
        self.found: list[dict[str, Any]] = []

    def hit(self, smell: str, rel: str, line: int, test: str, detail: str) -> None:
        if smell in self.enabled:
            from ariadne.guard.policy import redact

            self.found.append({"smell": smell, "file": rel, "line": line, "test": test, "detail": redact(detail)[:160]})

    def _url_is_local(self, node: ast.AST | None) -> bool | None:
        s = tc.str_const(node)
        if s is None:
            return None
        m = URL_RE.match(s.strip())
        if not m:
            return True  # relative path / not a URL: talks to a mounted app, not the network
        host = m.group(1).lower().strip("[]")
        return host in self.local_hosts or host.endswith(".local") or host.endswith(".test") \
            or host.endswith(".localhost") or host.endswith(".example")

    def scan_test(self, item: tc.TestItem, rel: str, tree: ast.Module, bindings: dict[str, str],
                  mutables: set[str], seeded: bool) -> None:
        fn, name = item.node, item.qualname
        mocked: bool | None = None
        globals_declared = {n for node in ast.walk(fn) if isinstance(node, ast.Global) for n in node.names}
        client_vars = self._client_vars(fn, bindings)
        if item.length > self.max_lines:
            self.hit("long_test", rel, fn.lineno, name, f"{item.length} lines (max {self.max_lines})")
        for node in tc.walk_no_nested(fn):
            if isinstance(node, (ast.If, ast.While, ast.Match)):
                self.hit("conditional_logic", rel, node.lineno, name, type(node).__name__.lower() +
                         (f" {ast.unparse(node.test)[:60]}" if hasattr(node, "test") else ""))
            elif isinstance(node, ast.ExceptHandler):
                tname = tc.dotted(node.type) if node.type is not None else None
                if node.type is None:
                    self.hit("broad_except", rel, node.lineno, name, "bare except:")
                elif tname in ("Exception", "BaseException"):
                    self.hit("broad_except", rel, node.lineno, name, f"except {tname}")
                elif len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    self.hit("broad_except", rel, node.lineno, name, f"except {ast.unparse(node.type)}: pass")
            elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name) and t.id in globals_declared:
                        self.hit("global_state", rel, node.lineno, name, f"assigns global {t.id}")
                    elif isinstance(t, (ast.Subscript, ast.Attribute)) and isinstance(t.value, ast.Name) \
                            and t.value.id in mutables:
                        self.hit("global_state", rel, node.lineno, name, f"mutates module-level {t.value.id}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and ABS_PATH.match(node.value):
                self.hit("absolute_path", rel, node.lineno, name, repr(node.value)[:80])
            if not isinstance(node, ast.Call):
                continue
            raw = tc.call_name(node) or ""
            full = tc.resolve_name(raw, bindings) or ""
            if full == "time.sleep":
                delay = node.args[0] if node.args else None
                if not (isinstance(delay, ast.Constant) and delay.value == 0):
                    self.hit("sleep", rel, node.lineno, name, f"{raw}({ast.unparse(delay) if delay else ''})")
            elif raw in ("print", "pprint", "pprint.pprint", "pp"):
                self.hit("print", rel, node.lineno, name, raw + "(...)")
            elif raw.split(".")[-1] in MUTATORS and raw.count(".") == 1 and raw.split(".")[0] in mutables:
                self.hit("global_state", rel, node.lineno, name, f"{raw}(...) on a module-level container")
            elif self._is_random(full, node) and not seeded and not _seeds(fn):
                self.hit("unseeded_random", rel, node.lineno, name, f"{raw}(...)")
            is_net = full in NET_FUNCS or (raw.count(".") == 1 and raw.split(".")[0] in client_vars
                                           and raw.split(".")[1] in NET_SESSION_METHODS)
            if is_net:
                url = node.args[0] if node.args else tc.kwarg(node, "url")
                if full.endswith(".request") and len(node.args) > 1:
                    url = node.args[1]
                if self._url_is_local(url):
                    continue
                if mocked is None:
                    mocked = _mock_context(item.decorators(), tree, fn)
                if not mocked:
                    shown = tc.str_const(url) if url is not None else None
                    self.hit("network", rel, node.lineno, name, f"{raw}({shown or (ast.unparse(url)[:40] if url else '')})"
                             " with no mocking")

    @staticmethod
    def _client_vars(fn: ast.AST, bindings: dict[str, str]) -> set[str]:
        """Names bound to an HTTP session/client (``s = requests.Session()``, ``with httpx.Client() as c``)."""
        out: set[str] = set()
        for node in tc.walk_no_nested(fn):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and \
                    tc.resolve_name(tc.call_name(node.value), bindings) in NET_CLIENTS:
                out |= {t.id for t in node.targets if isinstance(t, ast.Name)}
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for w in node.items:
                    if isinstance(w.context_expr, ast.Call) and isinstance(w.optional_vars, ast.Name) and \
                            tc.resolve_name(tc.call_name(w.context_expr), bindings) in NET_CLIENTS:
                        out.add(w.optional_vars.id)
        return out

    @staticmethod
    def _is_random(full: str, call: ast.Call) -> bool:
        parts = full.split(".")
        if full in ("numpy.random.default_rng", "random.Random", "numpy.random.RandomState"):
            return not call.args and not call.keywords
        if len(parts) >= 2 and parts[-2] == "random" and parts[0] in ("random", "numpy") and parts[-1] in RANDOM_FUNCS:
            return True
        return full in {f"random.{f}" for f in RANDOM_FUNCS}


def scan(suite: tc.Suite, conf: dict[str, Any], enabled: set[str]) -> dict[str, Any]:
    scanner = Scanner(conf, enabled)
    seeded_dirs = set()
    for c in suite.conftests:
        tree = suite.tree(c)
        if tree is not None and _seeds(tree):
            seeded_dirs.add(c.parent.resolve())
    n_tests = 0
    for path in suite.test_files:
        tree = suite.tree(path)
        if tree is None:
            continue
        rel = suite.rel(path)
        bindings = tc.import_bindings(tree)
        mutables = _module_mutables(tree)
        rp = path.resolve()
        module_seeded = any(_seeds(s) for s in tree.body if not isinstance(s, (ast.ClassDef,) + tc.FuncDef)) or \
            any(tc.fixture_autouse(s) and _seeds(s) for s in ast.walk(tree) if isinstance(s, tc.FuncDef)) or \
            any(d == rp.parent or d in rp.parents for d in seeded_dirs)
        for item in tc.iter_tests(path, tree):
            n_tests += 1
            scanner.scan_test(item, rel, tree, bindings, mutables, module_seeded)
    found = sorted(scanner.found, key=lambda f: (f["file"], f["line"], f["smell"]))
    by_smell = Counter(f["smell"] for f in found)
    by_file: dict[str, Counter[str]] = {}
    for f in found:
        by_file.setdefault(f["file"], Counter())[f["smell"]] += 1
    smelly_tests = {(f["file"], f["test"]) for f in found}
    return {**tc.suite_header(suite), "enabled": sorted(enabled, key=SMELLS.index),
            "totals": {"tests": n_tests, "smells": len(found), "smelly_tests": len(smelly_tests),
                       "by_smell": {s: by_smell[s] for s in SMELLS if s in enabled}},
            "by_file": [{"file": k, "total": sum(v.values()), **dict(v)} for k, v in
                        sorted(by_file.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))],
            "findings": found, "parse_errors": dict(suite.parse_errors)}


def render_md(rep: dict[str, Any]) -> str:
    t = rep["totals"]
    out = ["## Test smells", "", f"**{t['smells']} smells** in {t['smelly_tests']} of {t['tests']} tests.", "",
           "| Smell | Count |", "|---|--:|"] + [f"| {s} | {n} |" for s, n in t["by_smell"].items()]
    if rep["by_file"]:
        out += ["", "### By file", "", "| File | Total | Smells |", "|---|--:|---|"]
        out += [f"| `{tc.md_cell(r['file'])}` | {r['total']} | "
                f"{', '.join(f'{k} {v}' for k, v in r.items() if k not in ('file', 'total'))} |" for r in rep["by_file"]]
    for smell in rep["enabled"]:
        rows = [f for f in rep["findings"] if f["smell"] == smell]
        if rows:
            out += ["", f"### {smell} ({len(rows)})", ""]
            out += [f"- `{tc.md_cell(f['file'])}:{f['line']}` `{tc.md_cell(f['test'])}`: {tc.md_cell(f['detail'])}"
                    for f in rows[:200]]
            if len(rows) > 200:
                out.append(f"- ... {len(rows) - 200} more")
    return "\n".join(out) + "\n"


def _smell_list(text: str | None, what: str) -> set[str]:
    if not text:
        return set()
    names = {s.strip() for s in text.split(",") if s.strip()}
    bad = names - set(SMELLS)
    if bad:
        raise ValueError(f"{what}: unknown smell(s) {', '.join(sorted(bad))}; choose from {', '.join(SMELLS)}")
    return names


def cmd_test_smells(args: argparse.Namespace) -> int:
    from ariadne.cli import _config
    from ariadne.features import feature_config

    conf = feature_config(_config(args), "test-smells", DEFAULTS)
    if args.max_test_lines is not None:
        conf["max_test_lines"] = args.max_test_lines
    if int(conf["max_test_lines"]) < 1:
        raise ValueError("--max-test-lines must be >= 1")
    enabled = _smell_list(args.only, "--only") or set(SMELLS)
    enabled -= _smell_list(",".join(conf.get("disabled") or []), "config disabled") | _smell_list(args.skip, "--skip")
    fail_on = _smell_list(args.fail_on, "--fail-on")
    if fail_on - enabled:
        raise ValueError(f"--fail-on: smell(s) not checked (see --only/--skip/config disabled): "
                         f"{', '.join(sorted(fail_on - enabled))}")
    suite = tc.discover(args.repo, args.tests, conf["test_patterns"])
    rep = scan(suite, conf, enabled)
    rendered = render_md(rep) if args.format == "md" else json.dumps(rep, indent=2) + "\n"
    tc.emit(args, rendered, {"totals": rep["totals"]})
    by = rep["totals"]["by_smell"]
    failed = any(by.get(s) for s in fail_on) or (args.max_smells is not None and rep["totals"]["smells"] > args.max_smells)
    return 1 if failed else 0


def register(sub: Any) -> None:
    p = sub.add_parser("test-smells", help="static test smells (sleep, print, network, global state, random, ...)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tc.add_common_args(p, FORMATS)
    p.add_argument("--only", default=None, help=f"comma-separated smells to check ({', '.join(SMELLS)})")
    p.add_argument("--skip", default=None, help="comma-separated smells to leave out")
    p.add_argument("--max-test-lines", type=int, default=None, help="long_test threshold (default: config, 50)")
    p.add_argument("--fail-on", default=None, help="exit 1 when any of these comma-separated smells is found")
    p.add_argument("--max-smells", type=int, default=None, help="exit 1 when more smells than this are found")
    p.set_defaults(func=cmd_test_smells)
