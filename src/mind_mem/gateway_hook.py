# Copyright 2026 STARGA, Inc.
"""The copy of the gateway hook in the folder of a gateway follows the installed package.

A gateway runs ``hooks/mind-mem/handler.js`` beside its config file. ``install.sh`` puts a copy there, and an update of
the package does not reach it. ``mm install`` and ``mm install-all`` replace the copy (:func:`refresh_copy`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .client_config_io import write_config
from .skill_bundle import shipped_dirs

__all__ = ["FILES", "refresh_copy"]

#: The files of the hook, the one that runs first.
FILES = ("handler.js", "HOOK.md")


def _text(path: Path) -> str | None:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None


def refresh_copy(config_path: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Replace the hook files beside *config_path* that differ from those of this package, and keep each old one as a backup.

    A gateway with no copy gets none. A folder or a file that is a link stays: it follows what it points at.

    Returns:
        What a result of the installer adds: ``hook_files`` (the replaced paths) and ``hook_backups``, ``error`` when this
        package has no hook files, and nothing when there is nothing to do.
    """
    folder = Path(os.path.dirname(config_path), "hooks", "mind-mem")
    if folder.is_symlink() or not (folder / FILES[0]).is_file():
        return {}
    shipped = next((d for d in shipped_dirs("hooks/openclaw/mind-mem") if all((d / name).is_file() for name in FILES)), None)
    if shipped is None:
        return {"error": f"this package has no hook files, so {folder} stays as it is: run install.sh of the repository"}
    fresh = {folder / name: (shipped / name).read_text(encoding="utf-8") for name in FILES}
    old = [path for path, text in fresh.items() if not path.is_symlink() and _text(path) != text]
    if not old:
        return {}
    backups = [] if dry_run else [write_config(str(path), fresh[path]) for path in old]
    return {"hook_files": [str(path) for path in old], "hook_backups": [b for b in backups if b is not None]}
