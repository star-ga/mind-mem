# Copyright 2026 STARGA, Inc.
"""Claim a trajectory id with an exclusive file create.

``generate_id`` reads the highest sequence number of a day from the file
names and adds one. Two writers can read the same number. The file is then
created exclusively (``open(path, "x")`` in ``write_trajectory``), so the
writer that loses gets ``FileExistsError`` and takes the next id; no
trajectory file is ever replaced. The written file is read back and
compared with the block before the path is returned.

:func:`write_once` writes the trajectory of one outcome report one time. The
file names its report (``Outcome_Id``) and its id holds the day of the report,
so the files of that day answer whether it is there.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import date
from typing import Any

_MAX_ROUNDS = 64


def write_claiming_id(workspace: str, on: date, result: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    """Build the trajectory of *result* under a free id, write it, and return the path."""
    from . import trajectory as traj

    for _ in range(_MAX_ROUNDS):
        block = traj.outcome_to_block(result, on=on, block_id=traj.generate_id(workspace, on=on))
        block["Reward"] = traj._reward_for(block["Outcome"], config)
        try:
            path = traj.write_trajectory(workspace, block)
        except FileExistsError:
            continue
        _read_back(path, block)
        return path
    raise OSError(f"no free trajectory id after {_MAX_ROUNDS} rounds")


def write_once(workspace: str, on: date, result: Mapping[str, Any], config: Mapping[str, Any]) -> str | None:
    """:func:`write_claiming_id`, or ``None`` when a whole trajectory of the report of *result* is stored."""
    from . import trajectory as traj
    from .mind_filelock import FileLock
    from .private_files import make_dirs

    folder = traj.trajectory_dir(workspace)
    make_dirs(folder)
    with FileLock(os.path.join(folder, "write")):  # the look and the write are one step: two reports at one time write one file
        if _is_stored(folder, on, str(result.get("outcome_id") or "")):
            return None
        return write_claiming_id(workspace, on, result, config)


def _is_stored(folder: str, on: date, outcome_id: str) -> bool:
    from . import trajectory as traj

    for name in sorted(os.listdir(folder)):
        if not (outcome_id and name.startswith(f"TRAJ-{on:%Y%m%d}-") and name.endswith(".md")):
            continue
        with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as handle:
            stored = traj.parse_trajectory_md(handle.read())
        if stored and stored.get("Outcome_Id") == outcome_id and not traj.validate_block(stored):
            return True
    return False


def _read_back(path: str, block: Mapping[str, Any]) -> str:
    """Parse the trajectory file *path* and compare it with *block*; return the record digest."""
    from . import trajectory as traj
    from .block_create import check_readback

    with open(path, encoding="utf-8") as handle:
        stored = traj.parse_trajectory_md(handle.read())
    return check_readback(str(block["_id"]), block, stored)
