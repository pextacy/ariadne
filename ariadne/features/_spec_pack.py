"""Shared plumbing of the ``spec_pack_*`` features: where the pack files live and how they load."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ariadne.core.types import MigrationSpec


def spec_dir() -> Path:
    """The project's ``specs/`` directory, where every pack's files live."""
    from ariadne.core.config import ROOT

    return Path(ROOT) / "specs"


def spec_paths(names: list[str]) -> list[Path]:
    """Absolute paths of ``names`` in ``specs/``, in the given order."""
    root = spec_dir()
    return [root / name for name in names]


def load(names: list[str]) -> list[MigrationSpec]:
    """Load and validate every named spec (``pipeline.load_spec``); raises on a broken file."""
    from ariadne.pipeline import load_spec

    return [load_spec(p) for p in spec_paths(names)]


def register(sub: Any) -> None:
    """A spec pack registers no subcommands; its specs are used through ``plan``/``migrate``."""
    del sub
