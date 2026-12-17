# Copyright 2026 STARGA, Inc.
"""Claim a trajectory id with an exclusive file create.

``generate_id`` reads the highest sequence number of a day from the file
names and adds one. Two writers can read the same number. The file is then
created exclusively (``open(path, "x")`` in ``write_trajectory``), so the
writer that loses gets ``FileExistsError`` and takes the next id; no
trajectory file is ever replaced. The written file is read back and
compared with the block before the path is returned.
"""

from __future__ import annotations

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


def _read_back(path: str, block: Mapping[str, Any]) -> str:
    """Parse the trajectory file *path* and compare it with *block*; return the record digest."""
    from . import trajectory as traj
    from .block_create import check_readback

    with open(path, encoding="utf-8") as handle:
        stored = traj.parse_trajectory_md(handle.read())
    return check_readback(str(block["_id"]), block, stored)
