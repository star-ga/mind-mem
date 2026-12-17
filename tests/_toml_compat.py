# Copyright 2026 STARGA, Inc.
"""``tomllib`` compatibility for the tests, and the pyproject reader.

``tomllib`` is stdlib on every supported interpreter (``requires-python``
is ``>=3.11``). ``toml_available`` and ``load_pyproject`` keep their
contract so callers need no change.
"""

from __future__ import annotations

import pathlib
from typing import Any

import tomllib as _toml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

__all__ = ["declared_extras", "load_pyproject", "toml_available"]


def toml_available() -> bool:
    return _toml is not None


def load_pyproject() -> dict[str, Any] | None:
    """Parsed ``pyproject.toml``, or ``None`` when it cannot be read."""
    if _toml is None:
        return None
    path = _REPO_ROOT / "pyproject.toml"
    if not path.is_file():
        return None
    return _toml.loads(path.read_text(encoding="utf-8"))


def declared_extras() -> set[str] | None:
    """Names in ``[project.optional-dependencies]``, or ``None``."""
    data = load_pyproject()
    if data is None:
        return None
    return set(data.get("project", {}).get("optional-dependencies", {}))
