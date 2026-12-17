# Copyright 2026 STARGA, Inc.
"""Trajectory ids stay unique when several processes capture outcomes on one day.

N processes capture M outcomes each into ONE workspace folder. Afterwards
exactly N*M trajectory files exist, each holding the task its writer sent.
A trajectory that is already stored is never replaced by a write to its id.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import pytest

from mind_mem import trajectory as traj

_SPAWN = multiprocessing.get_context("spawn")
_DAY = "2026-02-21"


def capture_worker(args: tuple[str, str, int]) -> int:
    from mind_mem.trajectory import capture_from_outcome

    workspace, tag, writes = args
    done = 0
    for i in range(writes):
        result = {
            "outcome": "success",
            "task_id": f"task {tag}-{i}",
            "outcome_id": f"{tag}-{i}".ljust(16, "0"),
            "recorded_at": f"{_DAY}T09:00:00Z",
        }
        done += capture_from_outcome(workspace, result) is not None
    return done


def test_processes_capturing_one_day_get_distinct_trajectory_ids(tmp_path) -> None:
    workspace = str(tmp_path / "ws")
    os.makedirs(workspace)
    with ProcessPoolExecutor(max_workers=6, mp_context=_SPAWN) as pool:
        reported = sum(pool.map(capture_worker, [(workspace, f"w{n}", 8) for n in range(6)]))
    names = sorted(os.listdir(traj.trajectory_dir(workspace)))
    assert reported == 48 and len(names) == 48, f"{reported} captures reported, {len(names)} files stored"
    tasks = set()
    for name in names:
        with open(os.path.join(traj.trajectory_dir(workspace), name), encoding="utf-8") as handle:
            tasks.add(traj.parse_trajectory_md(handle.read())["Task"])
    assert tasks == {f"task w{n}-{i}" for n in range(6) for i in range(8)}


def test_a_stored_trajectory_is_never_replaced(tmp_path) -> None:
    workspace = str(tmp_path / "ws")
    block = {"_id": "TRAJ-20260221-001", "Task": "first", "Date": _DAY, "Status": "active", "Outcome": "SUCCESS", "Reward": 1.0}
    path = traj.write_trajectory(workspace, block)
    with pytest.raises(FileExistsError):
        traj.write_trajectory(workspace, dict(block, Task="second"))
    with open(path, encoding="utf-8") as handle:
        assert traj.parse_trajectory_md(handle.read())["Task"] == "first"
