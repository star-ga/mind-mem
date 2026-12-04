# Copyright 2026 STARGA, Inc.
"""The dream cycle never replaces an entity record that lands after its existence probe.

The door used to probe ``get_by_id`` and then ``write_block``, which replaces:
a hand-written entity that landed between the two was overwritten by the
auto-generated stub. The write is now create-only.
"""

from __future__ import annotations

import os

import pytest

from mind_mem import dream_cycle, storage
from mind_mem.dream_cycle import EntityProposal, _create_entity_block
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init

_PROPOSAL = EntityProposal(entity_type="person", slug="alice", source_pattern="p", excerpt="Alice said so.", source_file="log.md")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    return path


class _LateRival:
    """The store as the door sees it: the probe finds nothing, then a rival lands the id."""

    def __init__(self, store, workspace):
        self._store, self._workspace = store, workspace

    def get_by_id(self, block_id):
        found = self._store.get_by_id(block_id)
        if found is None:
            rival = {"_id": block_id, "Statement": "Alice, hand-written and enriched.", "Status": "active", "Type": "person"}
            with get_gate(self._workspace).admit_block(action="WRITE", block_id=block_id, content="rival", tier=dream_cycle._ENTITY_TIER):
                self._store.write_block({**rival, "Status": dream_cycle.ENTITY_STATUS.value})
        return None

    def __getattr__(self, name):
        return getattr(self._store, name)


def test_an_entity_landed_after_the_probe_is_kept_and_the_door_says_it_did_not_create(workspace, monkeypatch) -> None:
    real = storage.get_block_store
    monkeypatch.setattr(storage, "get_block_store", lambda ws: _LateRival(real(ws), ws))
    assert _create_entity_block(workspace, _PROPOSAL) is None
    stored = real(workspace).get_by_id("PER-alice")
    assert stored["Statement"] == "Alice, hand-written and enriched."


def test_a_free_entity_id_is_created_and_reads_back(workspace) -> None:
    assert _create_entity_block(workspace, _PROPOSAL) == "PER-alice"
    assert storage.get_block_store(workspace).get_by_id("PER-alice")["Excerpt"] == "Alice said so."
    assert _create_entity_block(workspace, _PROPOSAL) is None  # a second run keeps the first record
