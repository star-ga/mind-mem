# Copyright 2026 STARGA, Inc.
"""Fixtures kept as parts of at most 400 lines: one folder of ``part<N>.json`` files, merged, a duplicate key is an error."""

from __future__ import annotations

import json
import os
from typing import Any

#: The longest fixture file a part may be (the repository's file-size rule).
MAX_LINES = 400


def _merge(into: dict[str, Any], part: dict[str, Any], where: str) -> None:
    for key, value in part.items():
        if key not in into:
            into[key] = value
        elif isinstance(into[key], dict) and isinstance(value, dict):
            _merge(into[key], value, f"{where}.{key}")
        elif isinstance(into[key], list) and isinstance(value, list):
            twice = sorted(set(map(str, into[key])) & set(map(str, value)))
            if twice:
                raise ValueError(f"fixture parts list {twice} twice under {where}.{key}")
            into[key] = into[key] + value
        else:
            raise ValueError(f"fixture parts define {where}.{key} twice")


def load_parts(folder: str) -> dict[str, Any]:
    """Merge every ``part*.json`` of *folder* in name order; raise ``ValueError`` on a key two parts define."""
    names = sorted(n for n in os.listdir(folder) if n.startswith("part") and n.endswith(".json"))
    if not names:
        raise ValueError(f"no fixture parts in {folder}")
    out: dict[str, Any] = {}
    for name in names:
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            _merge(out, json.load(handle), name)
    return out
