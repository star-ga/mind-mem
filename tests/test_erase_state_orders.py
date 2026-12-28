# Copyright 2026 STARGA, Inc.
"""The state of a partial erase does not depend on which block comes first, and a batch that did a part is not finished."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _erase_doors import DER, LATE, SRC, TSK, blk, derived, make, planted, rest, status, write
from _erase_truth import KEY, follow

from mind_mem import block_cas, erase_door
from mind_mem.erase_door import EraseRequest, EraseState

FILES = {DER: "decisions/DECISIONS.md", TSK: "tasks/TASKS.md"}


@pytest.mark.parametrize("lost", [DER, TSK], ids=["first", "last"])
def test_one_live_block_that_lost_its_source_name_changes_the_advice(tmp_path: Path, lost: str) -> None:
    """The same call reaches the other live block only, whichever of the two comes first."""
    with pytest.MonkeyPatch.context() as base:
        ws = make(tmp_path, base)
        write(ws, FILES[DER], blk(SRC) + derived(DER) + derived("D-20260101-000"))
        real = block_cas.write_unchanged

        def write_unchanged(store: Any, block: dict[str, Any], seen: str) -> str:
            if block["_id"] == DER:  # the second write: D-20260101-000 is a tombstone by now
                path = Path(ws, FILES[lost])
                path.write_text(path.read_text(encoding="utf-8").replace(derived(lost), blk(lost)), encoding="utf-8")
                raise planted(ws)
            return real(store, block, seen)

        with pytest.MonkeyPatch.context() as broken:
            broken.setattr(block_cas, "write_unchanged", write_unchanged)
            body = rest(ws)[1]
        assert body[KEY] == {"source_removed": False, "tombstoned": ["D-20260101-000"], "still_live": [DER, TSK], "verified": True}, body
        assert "the same call again, then a delete of each id of still_live finishes the erase" in body["error"], body
        follow(ws, body, lambda: rest(ws)[1], (SRC, lost))
        assert status(ws, lost) is None and status(ws, SRC) is None


def test_a_batch_that_removed_one_source_and_withheld_a_block_is_not_finished(monkeypatch: pytest.MonkeyPatch) -> None:
    state = EraseState(False, (LATE,), (), True, (DER,))
    monkeypatch.setattr(erase_door, "_read_state", lambda *_args: state)
    assert EraseRequest(None, {SRC: None, DER: None}).unfinished("w") is state
