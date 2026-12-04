# Copyright 2026 STARGA, Inc.
"""A day with no free signal id left fails loudly; it never reports success for a signal it left out.

A signal id is ``SIG-<date>-NNN``, at most 999 a day. Up to the 5.0.4 review
the 1000th signal was planned out with no word: ``propose_update`` replied
``status: proposed`` with ``written: 0``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import pytest

from mind_mem.block_create import IdSpaceExhausted
from mind_mem.capture import _free_signal_ids, land_signals
from mind_mem.init_workspace import init


@pytest.fixture
def full_day(tmp_path, monkeypatch):
    """A Markdown workspace whose SIGNALS.md already holds today's id 999."""
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    today = datetime.now().strftime("%Y%m%d")
    with open(os.path.join(path, "intelligence", "SIGNALS.md"), "a", encoding="utf-8") as handle:
        handle.write(f"\n[SIG-{today}-999]\nStatement: The last signal id of the day.\nStatus: pending\n")
    return path


def _signals_bytes(path: str) -> bytes:
    with open(os.path.join(path, "intelligence", "SIGNALS.md"), "rb") as handle:
        return handle.read()


def test_landing_a_signal_on_a_full_day_raises_and_writes_nothing(full_day) -> None:
    before = _signals_bytes(full_day)
    signal = {"line": 1, "type": "decision", "text": "We decided one more thing today.", "pattern": ".*"}
    signal.update(confidence="high", priority="P1")
    with pytest.raises(IdSpaceExhausted, match="free of 999"):
        land_signals(full_day, [signal], datetime.now().strftime("%Y-%m-%d"))
    assert _signals_bytes(full_day) == before


def test_propose_update_on_a_full_day_never_says_proposed(full_day) -> None:
    import mind_mem.mcp.tools.governance as gov
    from mind_mem.mcp.infra.workspace import use_workspace

    with use_workspace(full_day):
        try:
            reply = json.loads(gov.propose_update(block_type="decision", statement="We decided one more thing today.", rationale="r" * 12))
        except IdSpaceExhausted:
            return  # loud: the caller sees the failure
    assert reply.get("status") != "proposed" and "error" in reply, reply


class _AllTaken:
    def get_by_id(self, block_id):
        return {"_id": block_id}


def test_a_store_with_every_id_taken_raises_instead_of_returning_fewer_ids() -> None:
    with pytest.raises(IdSpaceExhausted):
        _free_signal_ids(_AllTaken(), "20261204", 1, 1)
