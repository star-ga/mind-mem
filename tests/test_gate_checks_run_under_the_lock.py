# Copyright 2026 STARGA, Inc.
"""Every check that can refuse an apply reads the state that the apply will change, and a check that cannot run refuses.

Two approvals that start together wait for the same lock. The second one must
see what the first one landed: the pause after an apply and the contradiction
check both read the corpus after the lock is held. A contradiction check that
raises proves nothing, so the apply is refused and nothing is written.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import threading
import time
from typing import Any

import pytest
from test_apply_rollback_rows import _propose_mode

from mind_mem import apply_engine
from mind_mem.apply_engine import apply_proposal, find_proposal, stage_supersede_decision
from mind_mem.block_create import create_block
from mind_mem.governance_gate import config_path_for, get_gate
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.storage import get_block_store

OLD = {"D-20261107-001": "The west tunnel door has a blue frame.", "D-20261108-001": "The east bridge lamp has a green shade."}
NEW = ("The west tunnel door closes at 6 hours every day", "The west tunnel door closes at 8 hours every day")


@pytest.fixture
def ws(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    _propose_mode(path)
    for bid, statement in OLD.items():
        fields = {"Date": bid[2:6] + "-11-07", "Status": "active", "Type": "decision", "Scope": "global", "Rationale": "seed"}
        with get_gate(path).admit_proposal(proposal_id="SEED", content="[]", actor="test"):
            create_block(
                get_block_store(path),
                {"_id": bid, "Statement": statement, **fields, "Supersedes": "none", "Tags": "seed", "Sources": ["seed"]},
            )
    return path


def _stage_pair(ws: str) -> list[str]:
    return [
        str(stage_supersede_decision(ws, target=target, statement=text, rationale="planned hours of the door", tags=["x"])["ProposalId"])
        for target, text in zip(OLD, NEW)
    ]


def _live(ws: str) -> list[str]:
    blocks = get_block_store(ws).get_all(active_only=False)
    return sorted(str(b["Statement"]) for b in blocks if str(b.get("Statement")) in NEW and b.get("Status") == "active")


def _forget_last_apply(ws: str) -> None:
    path = os.path.join(ws, "memory", "intel-state.json")
    with open(path, encoding="utf-8") as handle:
        state = json.load(handle)
    state.pop("last_apply_ts", None)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(state, handle)


def _quiet_apply(ws: str, pid: str, **kwargs: Any) -> tuple[bool, str]:
    with contextlib.redirect_stdout(io.StringIO()):
        return apply_proposal(ws, pid, **kwargs)


def _apply_both_at_once(ws: str, pids: list[str], monkeypatch: pytest.MonkeyPatch) -> list[tuple[bool, str]]:
    """Hold the apply lock until both approvals wait for it, then let them go."""
    lock_path, real = apply_engine._get_workspace_lock_path(os.path.realpath(ws)), apply_engine.FileLock
    waiting: list[str] = []

    class Counted(real):  # type: ignore[misc, valid-type]
        def acquire(self) -> Any:
            waiting.append(threading.current_thread().name)
            return super().acquire()

    monkeypatch.setattr(apply_engine, "FileLock", lambda path, **kw: (Counted if path == lock_path else real)(path, **kw))
    out: list[tuple[bool, str]] = []
    threads = [threading.Thread(target=lambda pid=pid: out.append(apply_proposal(ws, pid)), daemon=True) for pid in pids]
    with contextlib.redirect_stdout(io.StringIO()):
        with real(lock_path):
            for thread in threads:
                thread.start()
            deadline = time.monotonic() + 25
            while len(waiting) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(waiting) == 2, "the two approvals never waited for the lock together"
        for thread in threads:
            thread.join(120)
    return out


def test_two_approvals_at_once_keep_the_pause_after_an_apply(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    results = _apply_both_at_once(ws, _stage_pair(ws), monkeypatch)
    assert len(_live(ws)) == 1, results
    assert sorted(ok for ok, _ in results) == [False, True]
    assert "No-touch window" in next(message for ok, message in results if not ok)


def test_two_contradictory_approvals_at_once_land_one_decision(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(apply_engine, "check_no_touch_window", lambda _ws: (True, "test: no pause"))
    results = _apply_both_at_once(ws, _stage_pair(ws), monkeypatch)
    assert len(_live(ws)) == 1, results
    assert "contradictions detected" in next(message for ok, message in results if not ok)


def test_the_same_pair_in_series_is_refused(ws: str) -> None:
    """The control: the detector sees this pair."""
    first, second = _stage_pair(ws)
    assert _quiet_apply(ws, first)[0]
    _forget_last_apply(ws)
    assert _quiet_apply(ws, second) == (False, "Blocked: contradictions detected")


def test_a_proposal_that_changes_while_its_approval_waits_is_checked_again(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pid = _stage_pair(ws)[0]
    lock_path, real = apply_engine._get_workspace_lock_path(os.path.realpath(ws)), apply_engine.FileLock

    class Edited(real):  # type: ignore[misc, valid-type]
        def acquire(self) -> Any:
            _proposal, source = find_proposal(ws, pid)
            with open(source, encoding="utf-8") as handle:
                text = handle.read()
            with open(source, "w", encoding="utf-8") as handle:
                handle.write(text.replace(NEW[0], "The west tunnel door stays open"))
            return super().acquire()

    monkeypatch.setattr(apply_engine, "FileLock", lambda path, **kw: (Edited if path == lock_path else real)(path, **kw))
    ok, message = _quiet_apply(ws, pid)
    assert not ok and "Validation failed" in message
    assert get_block_store(ws).get_by_id("D-20261107-001")["Status"] == "active"


def _set_contradiction(ws: str, value: Any) -> None:
    config = config_path_for(ws)
    with open(config, encoding="utf-8") as handle:
        data = json.load(handle)
    data["contradiction"] = value
    with open(config, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    SpecBindingManager(config).rebind(config)


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_contradiction_check_that_raises_refuses_the_apply(ws: str, dry_run: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import contradiction_detector

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("planted")

    pid = _stage_pair(ws)[0]
    monkeypatch.setattr(contradiction_detector, "check_proposal_contradictions", broken)
    ok, message = _quiet_apply(ws, pid, dry_run=dry_run)
    assert not ok and "contradiction check could not run" in message
    assert _live(ws) == []


@pytest.mark.parametrize("value", [None, [], "off", {"block_on_detect": None}, {"block_on_detect": 0}, {"threshold": None}])
def test_a_bad_contradiction_setting_never_lets_a_contradiction_through(ws: str, value: Any) -> None:
    first, second = _stage_pair(ws)
    assert _quiet_apply(ws, first)[0]
    _forget_last_apply(ws)
    _set_contradiction(ws, value)
    ok, message = _quiet_apply(ws, second)
    assert not ok and _live(ws) == [NEW[0]], message


def test_the_documented_switch_still_lets_a_contradiction_through(ws: str) -> None:
    first, second = _stage_pair(ws)
    assert _quiet_apply(ws, first)[0]
    _forget_last_apply(ws)
    _set_contradiction(ws, {"block_on_detect": False})
    assert _quiet_apply(ws, second)[0]


def test_an_unreadable_corpus_file_refuses_the_apply(ws: str) -> None:
    from mind_mem.contradiction_detector import COMMITTED_CORPUS_FILES

    pid = _stage_pair(ws)[0]
    other = next(rel for rel in COMMITTED_CORPUS_FILES if not rel.startswith("decisions/"))
    os.makedirs(os.path.dirname(os.path.join(ws, other)), exist_ok=True)
    with open(os.path.join(ws, other), "wb") as handle:
        handle.write(b"[T-20261101-001]\nTitle: caf\xe9\n")
    ok, _message = _quiet_apply(ws, pid)
    assert not ok and _live(ws) == []
