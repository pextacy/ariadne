"""Notebook I/O and rule-based rewriting for the ``notebooks`` feature.

* ``read_notebook`` / ``dump_notebook``: JSON load and a write that reproduces the file's own
  layout (indent, ``ensure_ascii``, trailing newline); nbformat's ``indent=1`` + newline is the
  fallback when the original layout cannot be reproduced exactly.
* ``rewrite_cell``: applies the spec's mechanical rules the way the offline planner does:
  ``scope="line"`` rules to the lines holding a site, ``scope="import"`` rules (or the module
  rename implied by ``source_api``/``target_api``) to import statements of a source module, and
  ``scope="file"`` rules whose ``file_match`` matches the notebook path to every non-magic line
  run. Masked IPython lines are never touched; a cell that stops parsing is left unchanged.
* ``fix_imports``: notebook-wide import repair after the cells are rewritten (``import httpx``
  when a cell now uses it unbound; ``import requests`` kept when code still needs it).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ariadne.features._notebook_migrate_cells import (
    CellScan,
    MaskedCell,
    mask_cell,
    names_bound_and_loaded,
    top_level_import_end,
)

RuleList = list[tuple[re.Pattern[str], str, str]]


@dataclass
class Rules:
    """The spec's rules, compiled once per run."""
    line: RuleList
    imports: RuleList
    files: list[tuple[re.Pattern[str], re.Pattern[str], str, str]]
    keep: list[tuple[re.Pattern[str], str]]
    renames: dict[str, str]
    targets: list[str]


@dataclass
class CellRewrite:
    text: str
    notes: list[str] = field(default_factory=list)
    changed_lines: set[int] = field(default_factory=set)   # 0-based original line indices
    error: str = ""


@dataclass
class NotebookFormat:
    indent: int | None
    ensure_ascii: bool
    trailing_newline: bool
    exact: bool                                            # dump(original) reproduces the file byte for byte
    crlf: bool = False                                     # structural line breaks are CRLF


def compile_rules(spec: Any) -> Rules:
    """Validate and compile ``spec.rules`` with the planner's own rule parsers."""
    from ariadne.plan.planner import _compile_rules, _file_rules, _keep_rules, _module_renames, _target_modules

    line, imports = _compile_rules(spec)
    return Rules(line, imports, _file_rules(spec), _keep_rules(spec), _module_renames(spec), _target_modules(spec))


def read_notebook(path: Path, max_bytes: int) -> tuple[dict[str, Any], str]:
    """(parsed notebook, raw text); ValueError for oversize, undecodable or non-notebook JSON."""
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"{size} bytes exceeds max_notebook_bytes={max_bytes}")
    try:
        raw = path.read_bytes().decode("utf-8")  # no newline translation: CRLF files must round-trip
        nb = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"not valid notebook JSON: {e}") from e
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        if isinstance(nb, dict) and "worksheets" in nb:
            raise ValueError("nbformat 3 notebooks (worksheets) are not supported; convert with `jupyter nbconvert`")
        raise ValueError("not a notebook: missing a 'cells' list")
    return nb, raw


def notebook_language(nb: dict[str, Any]) -> str:
    """The kernel language from metadata, lower-case; ``python`` when unstated."""
    meta = nb.get("metadata") if isinstance(nb.get("metadata"), dict) else {}
    for key, sub in (("kernelspec", "language"), ("language_info", "name")):
        value = (meta.get(key) or {}).get(sub) if isinstance(meta.get(key), dict) else None
        if isinstance(value, str) and value:
            return value.lower()
    return "python"


def detect_format(nb: dict[str, Any], raw: str) -> NotebookFormat:
    """The JSON layout that reproduces ``raw``, else nbformat's default (indent=1, newline)."""
    m = re.match(r"\{\r?\n( *)\S", raw)
    indent = len(m.group(1)) if m else None
    newline = raw.endswith("\n")
    crlf = "\r\n" in raw
    for ensure_ascii in (False, True):
        fmt = NotebookFormat(indent, ensure_ascii, newline, exact=True, crlf=crlf)
        if dump_notebook(nb, fmt) == raw:
            return fmt
    return NotebookFormat(1, False, True, exact=False)


def dump_notebook(nb: dict[str, Any], fmt: NotebookFormat) -> str:
    text = json.dumps(nb, indent=fmt.indent, ensure_ascii=fmt.ensure_ascii)
    text = text + "\n" if fmt.trailing_newline else text
    return text.replace("\n", "\r\n") if fmt.crlf else text  # json.dumps escapes newlines inside strings


def cell_text(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def set_cell_text(cell: dict[str, Any], text: str) -> None:
    """Store ``text`` in the cell's own ``source`` shape (list of lines or one string)."""
    if isinstance(cell.get("source"), list):
        cell["source"] = re.findall(r"[^\n]*\n|[^\n]+", text)
    else:
        cell["source"] = text


def _apply(rules: RuleList, text: str) -> tuple[str, list[str]]:
    from ariadne.plan.planner import _apply_rules

    return _apply_rules(rules, text)


def _rewrite_import(text: str, rules: Rules) -> tuple[str, list[str]]:
    new, notes = _apply(rules.imports, text)
    if new == text and rules.renames:
        from ariadne.plan.planner import _rename_import

        new, note = _rename_import(text, rules.renames)
        notes = [note] if note else []
    return new, notes


def _segments(cell: MaskedCell) -> list[tuple[int, int]]:
    """0-based inclusive runs of unmasked lines."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i in range(len(cell.lines) + 1):
        live = i < len(cell.lines) and i not in cell.masked
        if live and start is None:
            start = i
        elif not live and start is not None:
            runs.append((start, i - 1))
            start = None
    return runs


def _parses(text: str, magics: frozenset[str]) -> bool:
    return names_bound_and_loaded(mask_cell(text, magics).code) is not None


def rewrite_cell(cell: MaskedCell, scan: CellScan, rules: Rules, path: str, magics: frozenset[str],
                 existing: frozenset[str] = frozenset()) -> CellRewrite:
    """Apply the spec rules to one cell (see the module docstring); never breaks a parsing cell.

    ``existing`` holds the stripped lines of the notebook's code cells: an import whose rewrite the
    notebook already contains (``import httpx`` next to a source import kept on purpose) stays as is,
    so a second run changes nothing.
    """
    original = "\n".join(cell.lines)
    if not cell.python or not scan.parsed:
        return CellRewrite(original)
    slots: list[str | None] = list(cell.lines)
    notes: list[str] = []
    in_import = {i for a, b in scan.import_spans for i in range(a, b + 1)}
    for i in sorted({s.line - 1 for s in scan.sites if s.kind != "import"} - in_import):
        new, fired = _apply(rules.line, slots[i] or "")
        if new != slots[i]:
            slots[i], notes = new, notes + fired
    for a, b in scan.import_spans:
        text = "\n".join(s for s in slots[a:b + 1] if s is not None)
        new, fired = _rewrite_import(text, rules)
        if new != text and not {ln.strip() for ln in new.split("\n") if ln.strip()} <= existing:
            slots[a:b + 1] = [new] + [None] * (b - a)
            notes += fired
    file_rules = [(rx, tpl, note) for path_rx, rx, tpl, note in rules.files if path_rx.search(path)]
    if file_rules:
        for a, b in _segments(cell):
            text = "\n".join(s for s in slots[a:b + 1] if s is not None)
            new, fired = _apply(file_rules, text)
            if new != text:
                slots[a:b + 1] = [new] + [None] * (b - a)
                notes += fired
    changed = {i for i, (old, new) in enumerate(zip(cell.lines, slots, strict=True)) if old != new}
    text = "\n".join(s for s in slots if s is not None)
    if not changed:
        return CellRewrite(original)
    if not _parses(text, magics):
        return CellRewrite(original, error="the rewritten cell no longer parses; left unchanged")
    return CellRewrite(text, list(dict.fromkeys(notes)), changed)


def fix_imports(texts: dict[int, str], originals: dict[int, str], changed: list[int], rules: Rules,
                modules: set[str], magics: frozenset[str],
                unparsed_uses: frozenset[str] = frozenset()) -> tuple[dict[int, str], list[str]]:
    """Add ``import M`` lines the rewritten notebook needs; returns (cell index -> text, notes).

    ``texts`` maps every Python code cell index to its (rewritten) text. A target module that is
    used but never imported is added; a source module that was imported, is still used and is no
    longer imported is imported again (code the rules did not migrate still needs it).
    ``unparsed_uses`` are modules used by cells that do not parse, which ``ast`` cannot see.
    """
    def usage(cells: dict[int, str]) -> tuple[set[str], set[str]]:
        bound: set[str] = set()
        loaded: set[str] = set()
        for t in cells.values():
            got = names_bound_and_loaded(mask_cell(t, magics).code)
            if got:
                bound |= got[0]
                loaded |= got[1]
        return bound, loaded

    bound, loaded = usage(texts)
    loaded |= unparsed_uses
    was_bound, _ = usage(originals)
    missing = [m for m in rules.targets if m in loaded and m not in bound]
    missing += [m for m in sorted(modules) if m in loaded and m not in bound and m in was_bound]
    if not missing or not changed:
        return texts, []
    anchor, at = changed[0], 0
    for idx in sorted(texts):
        end = top_level_import_end(mask_cell(texts[idx], magics).code)
        if end is not None:
            anchor, at = idx, end + 1
            break
    lines = texts[anchor].split("\n")
    if at == 0 and mask_cell(texts[anchor], magics).cell_magic:
        at = next(i for i, ln in enumerate(lines) if ln.strip()) + 1  # keep %%magic on the first line
    lines[at:at] = [f"import {m}" for m in missing]
    candidate = "\n".join(lines)
    if not _parses(candidate, magics):
        return texts, [f"could not add {', '.join(missing)} imports; add them by hand"]
    return {**texts, anchor: candidate}, [f"added `import {m}` to cell {anchor}: the notebook uses it" for m in missing]
