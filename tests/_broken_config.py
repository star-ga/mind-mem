# Copyright 2026 STARGA, Inc.
"""The three ways a ``mind-mem.json`` is there and cannot be used, for the cells of the doors that screen a text.

Each way keeps the file where the door reads it: the text cut in half (it no longer parses), mode 000 (it cannot
be read; not as root, who reads it anyway) and a folder in its place. The policy the file held before is a strict
one, so a door that reads the broken file as off stores the text that the operator asked to screen.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

BROKEN = ("cut in half", "mode 000", "a folder")


def break_config(folder: str | os.PathLike[str], how: str) -> Path:
    """Break the ``mind-mem.json`` of *folder* in the way *how*; returns its path. Skips mode 000 as root."""
    path = Path(folder, "mind-mem.json")
    if how == "cut in half":
        text = path.read_text(encoding="utf-8")
        path.write_text(text[: len(text) // 2], encoding="utf-8")
    elif how == "mode 000":
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            pytest.skip("root reads a file of mode 000; this cell runs as another user")
        if os.name == "nt":
            pytest.skip("a file mode does not stop a read on Windows")
        path.chmod(0)
    elif how == "a folder":
        path.unlink()
        path.mkdir()
    else:  # pragma: no cover - a cell names one of BROKEN
        raise ValueError(how)
    return path


def mend_config(path: Path) -> None:
    """Make the broken file removable again (a mode 000 file under a temporary folder, a folder in its place)."""
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.chmod(0o600)
