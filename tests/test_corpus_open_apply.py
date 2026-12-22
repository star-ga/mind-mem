"""An apply writes a corpus file through the replace that waits through a Windows sharing violation.

No Windows host runs these cells, so each one refuses the replace of
decisions/DECISIONS.md with ``[Errno 13] Permission denied`` and makes the wait
apply, as it does on Windows. A refusal that ends inside the bound lets the
apply land. One that lasts past the bound fails the apply, and the rollback
leaves every corpus file byte-equal to what it was.
"""

from __future__ import annotations

import errno
import os

import pytest
from test_apply_rollback_rows import _apply, _corpus_bytes, _propose_mode, _seed, _stage

from mind_mem import corpus_open
from mind_mem.init_workspace import init


@pytest.fixture
def ws(tmp_path, monkeypatch) -> str:
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "a")
    os.makedirs(path)
    init(path)
    _propose_mode(path)
    _seed(path, [("D-20261201-001", "The alpha service uses plan 1."), ("D-20261201-002", "The bravo service uses plan 2.")])
    monkeypatch.setattr(corpus_open, "_waits", lambda: True)
    return path


def _refuse(monkeypatch, *, times: int | None) -> dict:
    """Refuse the replace of DECISIONS.md *times* times, or (None) until one replace gives up past the bound."""
    state = {"left": times, "on": True, "refused": 0}
    real_replace, real_through = os.replace, corpus_open._through_sharing

    def replace(src, dst):  # type: ignore[no-untyped-def]
        if str(dst).endswith("DECISIONS.md") and state["on"] and (state["left"] is None or state["left"] > 0):
            if state["left"] is not None:
                state["left"] -= 1
            state["refused"] += 1
            raise PermissionError(errno.EACCES, "Permission denied", str(dst))
        return real_replace(src, dst)

    def through(call):  # type: ignore[no-untyped-def]
        try:
            return real_through(call)
        except PermissionError:
            state["on"] = False  # the other process lets go: the rollback's own writes go through
            raise

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(corpus_open, "_through_sharing", through)
    return state


def test_an_apply_whose_replace_is_refused_two_times_lands(ws: str, monkeypatch) -> None:
    proposal_id, new_id = _stage(ws, "D-20261201-001", "alpha")
    state = _refuse(monkeypatch, times=2)
    ok, message = _apply(ws, proposal_id)
    assert ok, message
    assert state["refused"] == 2
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), encoding="utf-8") as handle:
        assert f"[{new_id}]" in handle.read()


def test_an_apply_whose_replace_stays_refused_is_rolled_back_byte_equal(ws: str, monkeypatch) -> None:
    proposal_id, new_id = _stage(ws, "D-20261201-001", "alpha")
    before = _corpus_bytes(ws)
    monkeypatch.setattr(corpus_open, "WAIT_BOUND", 0.05)
    state = _refuse(monkeypatch, times=None)
    ok, message = _apply(ws, proposal_id)
    assert not ok, message
    assert state["refused"] > 1 and not state["on"]
    assert _corpus_bytes(ws) == before
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), encoding="utf-8") as handle:
        assert f"[{new_id}]" not in handle.read()


def test_an_apply_whose_every_read_of_the_file_is_refused_once_lands(ws: str, monkeypatch) -> None:
    """Each open of DECISIONS.md on the apply's path (its own op read under the lock included) meets one refusal."""
    import builtins

    proposal_id, new_id = _stage(ws, "D-20261201-001", "alpha")
    real_open, seen = builtins.open, {"refused": 0, "passed": 0, "last": False}

    def opener(file, *args, **kwargs):  # type: ignore[no-untyped-def]
        mode = args[0] if args else kwargs.get("mode", "r")
        if isinstance(file, str) and file.endswith("DECISIONS.md") and "r" in mode and not any(c in mode for c in "wa+"):
            if not seen["last"]:
                seen["last"] = True
                seen["refused"] += 1
                raise PermissionError(errno.EACCES, "Permission denied", file)
            seen["last"] = False
            seen["passed"] += 1
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", opener)
    ok, message = _apply(ws, proposal_id)
    monkeypatch.undo()
    assert ok, message
    assert seen["refused"] >= 2 and seen["refused"] == seen["passed"], seen
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), encoding="utf-8") as handle:
        assert f"[{new_id}]" in handle.read()


def test_a_restore_whose_copy_onto_the_live_file_is_refused_two_times_ends_complete(ws: str, monkeypatch) -> None:
    """A rewind copies the snapshot back onto DECISIONS.md, which a reader holds for a moment."""
    import shutil

    from mind_mem.apply_engine import rewind_snapshot
    from mind_mem.rollback_rows import create_snapshot

    before = _corpus_bytes(ws)
    snap_dir = create_snapshot(ws, "20261201-120000", files_touched=None)
    live = os.path.join(ws, "decisions", "DECISIONS.md")
    with open(live, "a", encoding="utf-8") as handle:
        handle.write("\n[D-20261201-009]\nStatement: written after the snapshot\nStatus: active\n")
    real_copy, copies = shutil.copy2, {"left": 2, "refused": 0}

    def copy2(src, dst, **kwargs):  # type: ignore[no-untyped-def]
        if os.path.abspath(str(dst)) == os.path.abspath(live) and copies["left"] > 0:
            copies["left"] -= 1
            copies["refused"] += 1
            raise PermissionError(errno.EACCES, "Permission denied", str(dst))
        return real_copy(src, dst, **kwargs)

    monkeypatch.setattr(shutil, "copy2", copy2)
    rewind_snapshot(ws, snap_dir)
    assert copies["refused"] == 2
    assert _corpus_bytes(ws) == before
