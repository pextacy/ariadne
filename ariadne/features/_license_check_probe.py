"""Read installed distributions' metadata in another interpreter and classify licenses.

Private helper of ``license_check`` (``ariadne licenses``) and ``sbom_gen`` (``ariadne sbom``).

:func:`probe` runs ``<python> -I -c <script>`` (isolated, no shell, a timeout, a neutral
working directory) that reads ``importlib.metadata`` for each requested distribution and
prints one JSON object: version, ``License-Expression``, ``License`` (first 2000 chars),
``License ::`` classifiers. Nothing is imported from the packages themselves.

:func:`classify` turns that metadata into a license family and a category:
``permissive`` < ``weak-copyleft`` < ``strong-copyleft``; ``unknown`` when nothing matches.
SPDX-style expressions are honoured: ``A OR B`` takes the least restrictive part,
``A AND B`` / ``A WITH exception`` the most restrictive.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

CATEGORIES = ("permissive", "weak-copyleft", "strong-copyleft", "unknown")
RANK = {"permissive": 0, "weak-copyleft": 1, "strong-copyleft": 2}

_SCRIPT = (
    "import json, sys\n"
    "from importlib import metadata\n"
    "out = {}\n"
    "for name in json.loads(sys.argv[1]):\n"
    "    try:\n"
    "        md = metadata.distribution(name).metadata\n"
    "    except metadata.PackageNotFoundError:\n"
    "        out[name] = {'found': False}\n"
    "        continue\n"
    "    out[name] = {'found': True, 'name': md.get('Name'), 'version': md.get('Version'),\n"
    "                 'license_expression': md.get('License-Expression'),\n"
    "                 'license': (md.get('License') or '')[:2000],\n"
    "                 'classifiers': [c for c in (md.get_all('Classifier') or []) if c.startswith('License ::')]}\n"
    "print(json.dumps(out))\n"
)

# (pattern, family, category); order matters: AGPL/LGPL before GPL, specific before generic.
_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = tuple((re.compile(p, re.I), fam, cat) for p, fam, cat in (
    (r"\bAGPL|Affero", "AGPL", "strong-copyleft"),
    (r"\bLGPL|Lesser General Public|Library General Public", "LGPL", "weak-copyleft"),
    (r"\bGPL|General Public License", "GPL", "strong-copyleft"),
    (r"\bSSPL|Server Side Public", "SSPL", "strong-copyleft"),
    (r"\bEUPL|European Union Public", "EUPL", "strong-copyleft"),
    (r"\bOSL-|Open Software License", "OSL", "strong-copyleft"),
    (r"\bMPL|Mozilla Public", "MPL", "weak-copyleft"),
    (r"\bEPL|Eclipse Public", "EPL", "weak-copyleft"),
    (r"\bCDDL|Common Development and Distribution", "CDDL", "weak-copyleft"),
    (r"\bApache\b", "Apache", "permissive"),
    (r"\bMIT\b|Permission is hereby granted, free of charge", "MIT", "permissive"),
    (r"\b0?BSD\b|Redistribution and use in source and binary forms", "BSD", "permissive"),
    (r"\bISC\b", "ISC", "permissive"),
    (r"\bPSF|Python Software Foundation|Python-2\.0", "PSF", "permissive"),
    (r"\bUnlicense\b", "Unlicense", "permissive"),
    (r"\bZlib\b|zlib/libpng", "Zlib", "permissive"),
    (r"\bCC0\b|Public Domain", "Public-Domain", "permissive"),
    (r"\bBSL-1\.0\b|Boost Software", "BSL-1.0", "permissive"),
    (r"\bHPND\b|Historical Permission Notice", "HPND", "permissive"),
    (r"\bWTFPL\b", "WTFPL", "permissive"),
))
# Strings that are valid SPDX license ids as written (used for CycloneDX license.id).
SPDX_IDS = frozenset({
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC", "PSF-2.0", "Python-2.0", "Unlicense",
    "Zlib", "CC0-1.0", "BSL-1.0", "HPND", "WTFPL", "MPL-2.0", "EPL-2.0", "LGPL-2.1-only", "LGPL-2.1-or-later",
    "LGPL-3.0-only", "LGPL-3.0-or-later", "GPL-2.0-only", "GPL-2.0-or-later", "GPL-3.0-only",
    "GPL-3.0-or-later", "AGPL-3.0-only", "AGPL-3.0-or-later",
})
_SPDX_OPERATOR = re.compile(r"\s(?:AND|OR|WITH)\s")
_TOKEN = re.compile(r"[()]|[^\s()]+")
_FREE_OR = re.compile(r"\s*/\s*|\s+or\s+")


def probe(python: Path, names: list[str], timeout: float) -> dict[str, dict[str, Any]]:
    """Metadata of each distribution in ``names`` as installed for ``python``."""
    if not names:
        return {}
    exe = Path(os.path.abspath(Path(python).expanduser()))  # absolute, symlinks kept (venvs)
    if not exe.is_file():
        raise ValueError(f"--python {python}: no such interpreter")
    with tempfile.TemporaryDirectory(prefix="ariadne-licenses-") as cwd:
        try:
            proc = subprocess.run([str(exe), "-I", "-c", _SCRIPT, json.dumps(sorted(set(names)))], cwd=cwd,
                                  capture_output=True, text=True, timeout=timeout, check=False, shell=False)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"--python {python}: metadata probe timed out after {timeout}s") from e
        except OSError as e:
            raise ValueError(f"--python {python}: cannot run interpreter: {e}") from e
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as e:
        raise RuntimeError(f"--python {python}: metadata probe failed (exit {proc.returncode})") from e
    if not isinstance(data, dict):
        raise RuntimeError(f"--python {python}: metadata probe returned {type(data).__name__}")
    return {n: data.get(n) or {"found": False} for n in names}


def _single(text: str) -> tuple[str, str]:
    """(family, category) of one license term."""
    for pat, family, category in _RULES:
        if pat.search(text):
            return family, category
    return "", "unknown"


def _combine(results: list[tuple[str, str]], *, least: bool) -> tuple[str, str]:
    """OR (``least``): least restrictive known term; AND: most restrictive, unknown if any term is."""
    known = [r for r in results if r[1] in RANK]
    if not known or (not least and len(known) < len(results)):
        return "", "unknown"
    pick = min if least else max
    return pick(known, key=lambda r: RANK[r[1]])


class _Expr:
    """Recursive-descent parser for SPDX expressions: ``or := and (OR and)*``,
    ``and := atom (AND atom)*``, ``atom := '(' or ')' | term [WITH exception]``."""

    def __init__(self, text: str):
        self.tokens = _TOKEN.findall(text)
        self.i = 0

    def _peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def _next(self) -> str:
        if self.i >= len(self.tokens):
            raise ValueError("unexpected end of expression")
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def parse(self) -> tuple[str, str]:
        result = self._or()
        if self._peek() is not None:
            raise ValueError(f"unexpected token {self._peek()!r}")
        return result

    def _or(self) -> tuple[str, str]:
        parts = [self._and()]
        while self._peek() == "OR":
            self._next()
            parts.append(self._and())
        return _combine(parts, least=True) if len(parts) > 1 else parts[0]

    def _and(self) -> tuple[str, str]:
        parts = [self._atom()]
        while self._peek() == "AND":
            self._next()
            parts.append(self._atom())
        return _combine(parts, least=False) if len(parts) > 1 else parts[0]

    def _atom(self) -> tuple[str, str]:
        tok = self._next()
        if tok == "(":
            inner = self._or()
            if self._next() != ")":
                raise ValueError("unbalanced parentheses")
            return inner
        if tok in ("AND", "OR", "WITH", ")"):
            raise ValueError(f"unexpected token {tok!r}")
        if self._peek() == "WITH":  # an exception adds permissions; the license still sets the category
            self._next()
            self._next()
        return _single(tok)


def classify_text(text: str) -> tuple[str, str]:
    """(family, category) of an SPDX expression (``OR`` = least, ``AND`` = most restrictive) or a
    free-text license name (``MIT or Apache``, ``BSD/MIT``: least restrictive alternative)."""
    text = text.strip()
    if not text:
        return "", "unknown"
    if _SPDX_OPERATOR.search(text):
        try:
            return _Expr(text).parse()
        except ValueError:
            pass
    alternatives = [a for a in _FREE_OR.split(text) if a.strip()]
    if len(alternatives) > 1:
        return _combine([_single(a) for a in alternatives], least=True)
    return _single(text)


def classify(meta: dict[str, Any]) -> dict[str, Any]:
    """License family, category and the evidence used, from probe metadata."""
    if not meta.get("found"):
        return {"license": None, "category": "unknown", "evidence": "not installed"}
    expr = (meta.get("license_expression") or "").strip()
    if expr:
        family, category = classify_text(expr)
        return {"license": expr, "family": family or None, "category": category, "evidence": "License-Expression"}
    classifiers = [c.split("::")[-1].strip() for c in meta.get("classifiers") or []]
    classifiers = [c for c in classifiers if c and c not in ("OSI Approved", "Other/Proprietary License")] or \
        [c.split("::")[-1].strip() for c in meta.get("classifiers") or []]
    if classifiers:
        family, category = classify_text(" OR ".join(classifiers))
        if category != "unknown":
            return {"license": "; ".join(classifiers), "family": family, "category": category,
                    "evidence": "classifier"}
    raw = (meta.get("license") or "").strip()
    if raw and raw.upper() not in ("UNKNOWN", "NONE"):
        family, category = classify_text(raw) if len(raw) < 120 else _single(raw)
        first = raw.splitlines()[0][:100]
        return {"license": first, "family": family or None, "category": category, "evidence": "License"}
    return {"license": None, "family": None, "category": "unknown", "evidence": "no license metadata"}
