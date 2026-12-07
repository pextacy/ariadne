"""Small helpers shared by several feature modules (private: not loaded as a feature)."""
from __future__ import annotations

import argparse
import ast
import difflib
import json
import math
import posixpath
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ariadne.eval.groundtruth import _read_source as read_source


def import_aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> fully dotted name for every absolute import in the file."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases[a.asname] = a.name
                else:
                    root = a.name.split(".")[0]
                    aliases[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                if a.name != "*":
                    aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    return aliases


def did_you_mean(name: str, known: list[str]) -> str:
    close = difflib.get_close_matches(name, known, n=1, cutoff=0.6)
    return f" (did you mean {close[0]!r}?)" if close else ""


def module_name(rel: str) -> str:
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or "__init__"


def is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e


def finite_number(value: Any) -> float | None:
    """A finite real number, else None (bools, strings, NaN and infinities are unknown)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def fence(text: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def dotted_name(node: ast.AST) -> str | None:
    """``x`` / ``self.x`` / ``a.b.c`` for assignment targets and receivers, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id, *reversed(parts)])
    return None


def read_json_utf8(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e


def resolve_run(p: Path) -> Path:
    from ariadne.pipeline import resolve_path

    cand = p.expanduser()
    if not cand.exists():
        cand = resolve_path(p)
    if not cand.is_dir():
        raise ValueError(f"run directory not found: {p}")
    return cand.resolve()


def read_json_named(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{what} is not valid JSON ({path}): {e}") from e


def load_spec_dict(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    from ariadne.pipeline import load_spec

    return load_spec(path).to_dict()


def parent_dir(path: str, depth: int) -> str:
    parent = posixpath.dirname(path) or "."
    if depth <= 0 or parent == ".":
        return parent
    return "/".join(parent.split("/")[:depth])


def one_line(text: Any, limit: int = 0) -> str:
    from ariadne.guard.policy import redact

    s = " ".join(redact(str(text or "")).split())
    return s if not limit or len(s) <= limit else s[:max(limit - 3, 1)].rstrip() + "..."


def subparser_map(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def fixture_scope_key(path: Path, cls: str | None) -> tuple[str, ...]:
    if path.name == "conftest.py":
        return ("dir", path.parent.resolve().as_posix())
    return ("class", path.resolve().as_posix(), cls) if cls else ("file", path.resolve().as_posix())


def events_file(run: Path) -> Path:
    path = run / "events.jsonl" if run.is_dir() else run
    if not path.is_file():
        raise OSError(f"no events.jsonl found at {path}")
    return path


def read_required_json(path: Path, what: str) -> Any:
    if not path.is_file():
        raise ValueError(f"{what} not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{what} {path} is not valid JSON: {e}") from e


def read_json_or_none(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None


def project_relpath(path: Path) -> str:
    """Path relative to the project root when inside it, else absolute."""
    from ariadne.core.config import ROOT

    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def redact_tree(value: Any) -> Any:
    """``value`` with every string (dict keys included) passed through ``redact``."""
    from ariadne.guard.policy import redact

    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {redact_tree(k) if isinstance(k, str) else k: redact_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_tree(v) for v in value]
    return value


def redact_str(text: Any) -> str:
    from ariadne.guard.policy import redact

    return redact(str(text))


def load_run_sites(run_dir: Path) -> tuple[list[dict[str, Any]], Path | None]:
    """Sites of a run directory and the repo its summary.json records (``None`` if absent)."""
    if not run_dir.is_dir():
        raise ValueError(f"run directory not found: {run_dir}")
    sites_path = run_dir / "sites.json"
    if not sites_path.is_file():
        raise ValueError(f"{run_dir} has no sites.json: not an Ariadne run (or planning never ran)")
    data = read_json(sites_path)
    if not isinstance(data, list):
        raise ValueError(f"{sites_path}: expected a JSON list of sites")
    repo: Path | None = None
    summary = run_dir / "summary.json"
    if summary.is_file():
        doc = read_json(summary)
        if isinstance(doc, dict) and doc.get("repo"):
            repo = Path(str(doc["repo"]))
    sites = [s for s in data if isinstance(s, dict) and s.get("path") and isinstance(s.get("line"), int)]
    return sites, repo


def canonical_dist_name(name: str) -> str:
    """PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def md_cell_plain(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("`", "'").replace("\n", " ")


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def decode_text(raw: bytes) -> str:
    return raw.decode("utf-8", "surrogateescape")


def encode_text(text: str) -> bytes:
    return text.encode("utf-8", "surrogateescape")


def md_cell_or_empty(text: Any) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ").replace("`", "'")


def md_cell_dash(text: Any) -> str:
    return ("-" if text in (None, "") else str(text)).replace("|", "\\|").replace("\n", " ")


def line_count(site: Any) -> str:
    return f"{site.path}:{site.line}"


def pct(num: int, den: int) -> float | None:
    return round(100.0 * num / den, 2) if den else None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def md_cell_str(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def md_cell_escape(text: Any) -> str:
    return str(text).replace("|", "\\|")


def md_cell_pipe(v: Any) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")
