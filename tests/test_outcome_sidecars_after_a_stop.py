# Copyright 2026 STARGA, Inc.
"""A repeated outcome report writes the profile and the trajectory that the first one did not write, each one time."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path

import pytest
from _ended import run_until

from mind_mem.init_workspace import init
from mind_mem.llm_noise_profile import profile_path
from mind_mem.mm_cli import config_set
from mind_mem.outcome_attribution import report_outcome

REPORT = {"tool_id": "tool-a", "task_id": "build", "recorded_at": "2026-04-02T09:00:00Z"}
STEP = (
    "from mind_mem.outcome_attribution import report_outcome\n"
    "report_outcome(sys.argv[1], ['D-20260401-001'], 'failure', tool_id='tool-a', task_id='build', recorded_at='2026-04-02T09:00:00Z')\n"
)


def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *flags: str) -> str:
    ws = str(tmp_path / "ws")
    os.makedirs(ws)
    init(ws)
    config = os.path.join(ws, "mind-mem.json")
    for flag in flags:
        config_set(config, f"v4.{flag}", {"enabled": True})
    monkeypatch.setenv("MIND_MEM_CONFIG", config)
    return ws


def _report(ws: str, **more: object) -> dict:
    return report_outcome(ws, ["D-20260401-001"], "failure", **{**REPORT, **more})


def _observed(ws: str) -> int:
    if not os.path.isfile(profile_path(ws)):
        return 0
    return json.loads(Path(profile_path(ws)).read_text(encoding="utf-8"))["profiles"]["tool-a"]["total_observations"]


def _trajectories(ws: str) -> list[str]:
    folder = Path(ws, "trajectories")
    return sorted(path.name for path in folder.glob("TRAJ-*.md")) if folder.is_dir() else []


@pytest.mark.parametrize(
    ("end", "before"),
    [("mind_mem.llm_noise_profile:record_report", 0), ("mind_mem.llm_noise_profile:LLMNoiseProfiler.get_reliability", 1)],
    ids=["before the profile", "behind the profile"],
)
def test_a_repeated_report_is_in_the_profile_one_time(tmp_path, monkeypatch, end: str, before: int) -> None:
    ws = _workspace(tmp_path, monkeypatch, "llm_noise_profile")
    run_until(end, STEP, ws)
    assert _observed(ws) == before
    assert _report(ws)["idempotent"] is True
    assert _observed(ws) == 1
    _report(ws)
    assert _observed(ws) == 1, "a third report counts nothing"
    _report(ws, task_id="another")
    assert _observed(ws) == 2


def test_a_profile_that_could_not_be_written_is_written_by_the_next_report(tmp_path, monkeypatch) -> None:
    from mind_mem import llm_noise_profile

    def full(*_args: object, **_kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    ws = _workspace(tmp_path, monkeypatch, "llm_noise_profile")
    with monkeypatch.context() as patch:
        patch.setattr(llm_noise_profile, "atomic_write", full)
        assert _report(ws)["recorded"] == 1
    assert _observed(ws) == 0
    _report(ws)
    _report(ws)
    assert _observed(ws) == 1


def test_two_reports_at_one_time_are_both_in_the_profile(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path, monkeypatch, "llm_noise_profile", "trajectory")
    calls = [threading.Thread(target=_report, args=(ws,), kwargs={"task_id": f"t{n}"}) for n in range(6)]
    for call in calls:
        call.start()
    for call in calls:
        call.join()
    assert _observed(ws) == 6 and len(_trajectories(ws)) == 6


def test_a_report_of_a_time_without_the_profile_is_not_counted_later(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path, monkeypatch)
    _report(ws)
    with sqlite3.connect(os.path.join(ws, ".mind-mem-index", "recall.db")) as conn:
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'outcome_open_folds'").fetchall(), "nothing of it while it is off"
    config_set(os.path.join(ws, "mind-mem.json"), "v4.llm_noise_profile", {"enabled": True})
    _report(ws)
    assert _observed(ws) == 0


def test_a_repeated_report_writes_the_trajectory_one_time(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path, monkeypatch, "trajectory")
    run_until("mind_mem.trajectory:capture_from_outcome", STEP, ws)
    assert _trajectories(ws) == []
    second = _report(ws)
    assert second["idempotent"] is True and _trajectories(ws) == ["TRAJ-20260402-001.md"]
    assert second["outcome_id"] in Path(ws, "trajectories", "TRAJ-20260402-001.md").read_text(encoding="utf-8")
    assert "trajectory" not in _report(ws) and len(_trajectories(ws)) == 1, "a third report writes nothing"


def test_a_trajectory_that_was_cut_does_not_count_as_there(tmp_path, monkeypatch) -> None:
    ws = _workspace(tmp_path, monkeypatch, "trajectory")
    run_until("mind_mem.trajectory:capture_from_outcome", STEP, ws)
    Path(ws, "trajectories").mkdir(exist_ok=True)
    Path(ws, "trajectories", "TRAJ-20260402-001.md").write_text("[TRAJ-20260402-001]\nTask: bu", encoding="utf-8")
    _report(ws)
    _report(ws)
    assert _trajectories(ws) == ["TRAJ-20260402-001.md", "TRAJ-20260402-002.md"]
